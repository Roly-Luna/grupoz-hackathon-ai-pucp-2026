"""EOF-MLP: a small, strongly regularized regression in principal-component space (CPU, ~1 min).

Inputs  : full-domain GFS (17x13x4) at the context hours -> standardized -> top PCs, + hour of day.
Targets : (WRF - bilinear GFS - hourly mean residual) / RMSE_clim -> top EOFs, variance-weighted MSE.
It is a different model family from the U-Net (global, low-rank, no convolutions), so its errors are
only partly correlated with JADNet's and the two blend well (see `jadnet.cli ensemble`).
The run directory has the same layout as a JADNet run (predictions.npz, submission.csv, summary.json).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from jadnet import VARIABLES
from jadnet.config import DataConfig, RuntimeSettings
from jadnet.data.dataset import interpolate_gfs
from jadnet.data.io import load_static, load_test, load_train
from jadnet.data.preprocessing import (
    chronological_split,
    context_indices,
    evaluation_hour_mask,
    parse_times,
    to_channels_first,
)
from jadnet.evaluation.metrics import CLIMATOLOGY_RMSE, evaluate
from jadnet.evaluation.submission import write_submission
from jadnet.evaluation.visualize import learning_curves_figure, sample_figure
from jadnet.reproducibility import collect_environment
from jadnet.tracking import MLflowTracker, flatten

logger = logging.getLogger(__name__)


class EofMlpConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "eofmlp"
    experiment_name: str = "jadnet-cordillera-blanca"
    context_offsets: list[int] = Field(default_factory=lambda: [-2, -1, 0, 1, 2])
    val_days: int = 14
    embargo_hours: int = 24
    full_data: bool = False
    input_pcs: int = 256
    target_eofs: int = 128
    hidden: int = 256
    depth: int = 2
    dropout: float = 0.5
    weight_decay: float = 0.1
    max_lr: float = 2e-3
    epochs: int = 150
    batch_size: int = 64
    input_noise: float = 0.1
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])  # averaged (seconds of CPU each)
    eval_every: int = 10


def _hour_features(hours: np.ndarray) -> np.ndarray:
    angle = 2 * np.pi * hours / 24
    harmonics = np.stack([np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)], axis=1)
    return np.concatenate([harmonics, np.eye(24)[hours]], axis=1)


def _context_matrix(gfs: np.ndarray, times: np.ndarray, offsets: list[int]) -> np.ndarray:
    ctx = context_indices(parse_times(times), offsets)
    return gfs[ctx].reshape(len(gfs), -1).astype(np.float32)


def _mlp(in_dim: int, out_dim: int, cfg: EofMlpConfig) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(cfg.depth):
        layers += [nn.Linear(in_dim, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout)]
        in_dim = cfg.hidden
    return nn.Sequential(*layers, nn.Linear(in_dim, out_dim))


def run_eof_mlp(cfg: EofMlpConfig, settings: RuntimeSettings) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", force=True)
    t0 = time.perf_counter()
    data_cfg = DataConfig(context_offsets=cfg.context_offsets, val_days=cfg.val_days, embargo_hours=cfg.embargo_hours)
    settings.require_data_files(data_cfg)
    started_at = datetime.now(UTC)
    run_name = (
        f"{cfg.name}_k{len(cfg.context_offsets)}_pc{cfg.input_pcs}_eof{cfg.target_eofs}_h{cfg.hidden}"
        f"_x{len(cfg.seeds)}{'_full' if cfg.full_data else ''}_{started_at:%Y%m%d-%H%M%S}"
    )
    run_dir = settings.artifacts_dir / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    static = load_static(settings.data_dir, data_cfg)
    train = load_train(settings.data_dir, data_cfg)
    test = load_test(settings.data_dir, data_cfg)
    times = parse_times(train.times)
    hours = times.hour.to_numpy()
    if cfg.full_data:
        train_idx, val_idx = np.arange(len(times)), np.array([], dtype=np.int64)
    else:
        train_idx, val_idx = chronological_split(times, cfg.val_days, cfg.embargo_hours)
    val_eval_idx = val_idx[evaluation_hour_mask(times[val_idx])] if len(val_idx) else val_idx
    den = np.asarray(CLIMATOLOGY_RMSE, dtype=np.float32)[None, :, None, None]

    # ---- inputs: PCs of the standardized full-domain GFS context (statistics from the training partition only)
    feats = _context_matrix(train.gfs, train.times, cfg.context_offsets)
    mean, std = feats[train_idx].mean(0), feats[train_idx].std(0) + 1e-6
    _, _, vt = np.linalg.svd((feats[train_idx] - mean) / std, full_matrices=False)
    components = vt[: cfg.input_pcs]
    scale = float((((feats[train_idx] - mean) / std) @ components[0]).std())

    def inputs(gfs: np.ndarray, series_times: np.ndarray, feats_: np.ndarray | None = None) -> torch.Tensor:
        f = _context_matrix(gfs, series_times, cfg.context_offsets) if feats_ is None else feats_
        pcs = ((f - mean) / std) @ components.T / scale
        return torch.from_numpy(np.concatenate([pcs, _hour_features(parse_times(series_times).hour.to_numpy())], 1).astype(np.float32))

    z = inputs(train.gfs, train.times, feats)

    # ---- targets: EOFs of the residual over bilinear GFS, minus its hourly mean, in metric units
    base = interpolate_gfs(train, static)  # (N, 4, H, W)
    residual = to_channels_first(train.wrf) - base
    hourly_mean = np.stack([residual[train_idx][hours[train_idx] == h].mean(0) for h in range(24)])
    anomaly = ((residual - hourly_mean[hours]) / den).reshape(len(times), -1)
    _, _, vy = np.linalg.svd(anomaly[train_idx], full_matrices=False)
    eofs = vy[: cfg.target_eofs]
    coeffs = anomaly @ eofs.T
    coeff_std = coeffs[train_idx].std(0)
    y = torch.from_numpy((coeffs / coeff_std).astype(np.float32))
    weights = torch.from_numpy((coeff_std**2 / (coeff_std**2).sum()).astype(np.float32))  # = pixel-space MSE
    feature_std = z[train_idx].std(0, keepdim=True)

    def decode(pred_coeffs: np.ndarray, base_: np.ndarray, hours_: np.ndarray) -> torch.Tensor:
        fields = ((pred_coeffs * coeff_std) @ eofs).reshape(len(pred_coeffs), *base_.shape[1:])
        out = fields * den + hourly_mean[hours_] + base_
        out[:, 0] = out[:, 0].clip(0, 100)
        return torch.from_numpy(out.astype(np.float32))

    targets = torch.from_numpy(to_channels_first(train.wrf))
    train_eval_idx = train_idx[evaluation_hour_mask(times[train_idx])]
    train_eval_idx = train_eval_idx[np.linspace(0, len(train_eval_idx) - 1, 312).round().astype(int)]
    test_times = parse_times(test.times)
    test_eval_idx = np.flatnonzero(evaluation_hour_mask(test_times))
    z_test = inputs(test.gfs, test.times)[test_eval_idx]
    base_test = interpolate_gfs(test, static)[test_eval_idx]

    tracker = MLflowTracker(settings.tracking_uri, cfg.experiment_name, settings.artifacts_dir / "mlartifacts")
    description = (
        f"EOF-MLP · {cfg.input_pcs} GFS PCs (offsets {cfg.context_offsets}) -> {cfg.target_eofs} residual EOFs · "
        f"{len(cfg.seeds)} seeds averaged · "
        + ("trained on ALL train.npz hours (no validation)" if cfg.full_data else f"validation = last {cfg.val_days} days")
    )
    tags = {"model": "EOF-MLP", "mode": "full_data" if cfg.full_data else "validation"}
    idx_t = torch.from_numpy(train_idx)
    steps = cfg.epochs * -(-len(train_idx) // cfg.batch_size)
    with tracker.start_run(run_name, tags, description, False) as run_id:
        tracker.log_params(flatten(cfg.model_dump(mode="json")) | {"n_train": len(train_idx), "n_val_eval_hours": len(val_eval_idx)})
        (run_dir / "config_resolved.yaml").write_text(json.dumps(cfg.model_dump(mode="json"), indent=2))
        (run_dir / "environment.json").write_text(json.dumps(collect_environment(), indent=2))
        tracker.log_artifact(run_dir / "config_resolved.yaml")
        tracker.log_artifact(run_dir / "environment.json")
        train_source = str(settings.data_dir / data_cfg.train_file)
        tracker.log_dataset("train", train.gfs[train_idx], train.wrf[train_idx], train_source, "training")
        if len(val_idx):
            tracker.log_dataset("validation", train.gfs[val_idx], train.wrf[val_idx], train_source, "validation")

        history: list[dict[str, float]] = []
        member_coeffs: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
        for n_seed, seed in enumerate(cfg.seeds):
            torch.manual_seed(seed)
            net = _mlp(z.shape[1], cfg.target_eofs, cfg)
            opt = torch.optim.AdamW(net.parameters(), cfg.max_lr / 2, weight_decay=cfg.weight_decay)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.max_lr, total_steps=steps)

            def predict(features: torch.Tensor, net: nn.Module = net) -> np.ndarray:
                net.eval()
                with torch.no_grad():
                    return net(features).numpy()

            for epoch in range(1, cfg.epochs + 1):
                net.train()
                perm, total = idx_t[torch.randperm(len(idx_t))], 0.0
                for start in range(0, len(perm), cfg.batch_size):
                    batch = perm[start : start + cfg.batch_size]
                    xb = z[batch] + cfg.input_noise * torch.randn(len(batch), z.shape[1]) * feature_std
                    loss = (((net(xb) - y[batch]) ** 2) * weights).sum(1).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()
                    total += loss.item() * len(batch)
                if n_seed == 0:  # learning curves of the first member
                    row = {"epoch": epoch, "train/loss": total / len(perm), "lr": sched.get_last_lr()[0]}
                    if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
                        splits = [("train", train_eval_idx)] + ([("val", val_eval_idx)] if len(val_eval_idx) else [])
                        for split, idx in splits:
                            metrics = evaluate(decode(predict(z[idx]), base[idx], hours[idx]), targets[idx])
                            row |= {f"{split}/{k}": v for k, v in metrics.items()}
                        logger.info("seed %d epoch %3d | %s", seed, epoch, {k: round(v, 4) for k, v in row.items() if "skill" in k or "loss" in k})
                    tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
                    history.append(row)
            member_coeffs["train"].append(predict(z[train_eval_idx]))
            member_coeffs["test"].append(predict(z_test))
            if len(val_eval_idx):
                member_coeffs["val"].append(predict(z[val_eval_idx]))
        tracker.log_figure(learning_curves_figure(history), "figures/learning_curves.png")

        final: dict[str, float] = {}
        predictions: dict[str, np.ndarray] = {}
        train_pred = decode(np.mean(member_coeffs["train"], 0), base[train_eval_idx], hours[train_eval_idx])
        final |= {f"final/train_{k}": v for k, v in evaluate(train_pred, targets[train_eval_idx]).items()}
        plot_idx, plot_pred, split = train_eval_idx, train_pred, "train"
        if len(val_eval_idx):
            val_pred = decode(np.mean(member_coeffs["val"], 0), base[val_eval_idx], hours[val_eval_idx])
            final |= {f"final/{k}": v for k, v in evaluate(val_pred, targets[val_eval_idx]).items()}
            predictions |= {"val": val_pred.numpy(), "val_idx": val_eval_idx}
            plot_idx, plot_pred, split = val_eval_idx, val_pred, "validation"
        for i in (0, len(plot_idx) - 1):
            stamp = times[plot_idx[i]].strftime("%Y%m%d%H")
            fig = sample_figure(base[plot_idx[i]], plot_pred[i].numpy(), targets[plot_idx[i]].numpy(), f"{run_name} · {split} {stamp} UTC")
            tracker.log_figure(fig, f"figures/{split}_{stamp}.png")

        test_pred = decode(np.mean(member_coeffs["test"], 0), base_test, test_times.hour.to_numpy()[test_eval_idx])
        submission_path = run_dir / "submission.csv"
        write_submission(test_pred.numpy(), test.times[test_eval_idx], settings.data_dir / data_cfg.sample_submission_file, submission_path)
        predictions |= {"test": test_pred.numpy(), "test_times": test.times[test_eval_idx]}
        np.savez_compressed(run_dir / "predictions.npz", **predictions)
        for c, v in enumerate(VARIABLES):
            final[f"test_pred/mean_{v}"] = float(test_pred[:, c].mean())
            final[f"test_pred/std_{v}"] = float(test_pred[:, c].std())
        final["duration_min"] = (time.perf_counter() - t0) / 60
        tracker.log_dataset("test", test.gfs, None, str(settings.data_dir / data_cfg.test_file), "inference")
        tracker.log_artifact(submission_path, "submission")
        tracker.log_metrics(final)
        summary = {
            "run_name": run_name,
            "mlflow_run_id": run_id,
            "run_dir": str(run_dir),
            "mode": tags["mode"],
            "best_val_skill_score": final.get("final/skill_score"),
            "final": final,
            "submission": str(submission_path),
            "duration_min": final["duration_min"],
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        tracker.log_artifact(run_dir / "summary.json")
    logger.info("Done: %s", json.dumps(summary, indent=2))
    return summary
