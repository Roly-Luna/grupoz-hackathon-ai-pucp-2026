"""CorrDiff step 2: EDM diffusion of the residual around the regression mean.

    WRF = mu(x) + r        mu = regression U-Net (step 1, the JADNet already trained, with the global
                           residual connection of Sun et al. 2026: mu = bilinear(GFS) + F(x))
    r ~ p(r | x, mu)       learned here with an Elucidated Diffusion Model (Karras et al. 2022), as in
                           Mardani et al. 2025. The denoiser is the same U-Net, conditioned on [x, mu].

Small-data adaptation: the residuals used to TRAIN the diffusion are cross-fitted (each training hour is
predicted by a regression model that never saw it). In-sample residuals are far smaller than real ones
here (train skill ~0.77 vs validation ~0.47), so the papers' recipe would learn a meaningless spread.
The Kaggle metric is an RMSE, so the prediction is the ENSEMBLE MEAN of the generated members.
"""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from jadnet import VARIABLES
from jadnet.config import ExperimentConfig, RuntimeSettings
from jadnet.data.dataset import DownscalingDataset, PreparedSeries, prepare_test_data, prepare_training_data
from jadnet.data.io import load_static, load_test, load_train
from jadnet.evaluation.metrics import CLIMATOLOGY_RMSE, evaluate
from jadnet.evaluation.submission import write_submission
from jadnet.models.jadnet import JADNet, count_parameters
from jadnet.reproducibility import collect_environment, make_generator, resolve_device, seed_everything, seed_worker
from jadnet.tracking import MLflowTracker
from jadnet.training.optim import build_optimizer, build_scheduler
from jadnet.training.trainer import ModelEMA

logger = logging.getLogger(__name__)

SIGMA_DATA = 0.5  # EDM convention: residuals are scaled to this standard deviation
P_MEAN, P_STD = -1.2, 1.2  # log-normal training noise levels (EDM defaults)
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0


class NoiseEmbedding(nn.Module):
    def __init__(self, emb_dim: int, n_freqs: int = 16) -> None:
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(math.log(0.1), math.log(10.0), n_freqs)))
        self.mlp = nn.Sequential(nn.Linear(2 * n_freqs, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))

    def forward(self, log_sigma: torch.Tensor) -> torch.Tensor:
        angles = log_sigma.float()[:, None] * self.freqs
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=1))


class EDMDenoiser(nn.Module):
    """D(x; sigma) = c_skip x + c_out F(c_in x, cond; sigma) (EDM preconditioning)."""

    def __init__(self, net: JADNet, emb_dim: int) -> None:
        super().__init__()
        self.net = net
        self.noise = NoiseEmbedding(emb_dim)

    def forward(
        self, x: torch.Tensor, sigma: torch.Tensor, cond: torch.Tensor, time_features: torch.Tensor, coarse: torch.Tensor | None, amp: bool
    ) -> torch.Tensor:
        s = sigma.float().view(-1, 1, 1, 1)
        total = s**2 + SIGMA_DATA**2
        c_skip, c_out, c_in = SIGMA_DATA**2 / total, s * SIGMA_DATA / total.sqrt(), 1 / total.sqrt()
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp and x.device.type == "cuda"):
            f = self.net(torch.cat([c_in * x, cond], dim=1), time_features, coarse, self.noise(sigma.log()))
        return c_skip * x + c_out * f.float()


def edm_loss(denoiser: EDMDenoiser, batch: dict[str, torch.Tensor], device: torch.device, amp: bool, generator: torch.Generator | None = None) -> torch.Tensor:
    x0 = batch["x0"].to(device, non_blocking=True)
    cond = batch["cond"].to(device, non_blocking=True)
    coarse = batch["coarse"].to(device, non_blocking=True) if "coarse" in batch else None
    sigma = (torch.randn(x0.shape[0], device=device, generator=generator) * P_STD + P_MEAN).exp()
    noise = torch.randn(x0.shape, device=device, generator=generator) * sigma.view(-1, 1, 1, 1)
    denoised = denoiser(x0 + noise, sigma, cond, batch["time"].to(device, non_blocking=True), coarse, amp)
    weight = (sigma**2 + SIGMA_DATA**2) / (sigma * SIGMA_DATA) ** 2
    return (weight.view(-1, 1, 1, 1) * (denoised - x0) ** 2).mean()


@torch.no_grad()
def edm_sample(
    denoiser: EDMDenoiser, cond: torch.Tensor, time_features: torch.Tensor, coarse: torch.Tensor | None,
    steps: int, generator: torch.Generator, amp: bool, out_channels: int = len(VARIABLES),
) -> torch.Tensor:
    """Deterministic 2nd-order (Heun) EDM sampler; the randomness is the initial noise."""
    n, device = cond.shape[0], cond.device
    ramp = torch.arange(steps, device=device, dtype=torch.float64) / (steps - 1)
    t = (SIGMA_MAX ** (1 / RHO) + ramp * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
    t = torch.cat([t, torch.zeros(1, device=device, dtype=torch.float64)]).float()
    x = torch.randn((n, out_channels, *cond.shape[-2:]), device=device, generator=generator) * t[0]
    for k in range(steps):
        cur, nxt = t[k], t[k + 1]
        d = (x - denoiser(x, cur.expand(n), cond, time_features, coarse, amp)) / cur
        x_next = x + (nxt - cur) * d
        if nxt > 0:
            d2 = (x_next - denoiser(x_next, nxt.expand(n), cond, time_features, coarse, amp)) / nxt
            x_next = x + (nxt - cur) * 0.5 * (d + d2)
        x = x_next
    return x


class ResidualDataset(Dataset):
    """DownscalingDataset + the regression mean as conditioning and the scaled residual as diffusion target."""

    def __init__(self, series: PreparedSeries, indices: np.ndarray, mu_std: torch.Tensor, x0: torch.Tensor | None) -> None:
        self.base = DownscalingDataset(series, indices)
        self.mu_std, self.x0 = mu_std, x0  # aligned with `indices`

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        sample = self.base[item]
        sample.pop("y", None)
        sample["cond"] = torch.cat([sample.pop("x"), self.mu_std[item]], dim=0)
        if self.x0 is not None:
            sample["x0"] = self.x0[item]
        return sample


def _loader(dataset: Dataset, batch_size: int, shuffle: bool, cfg: ExperimentConfig, device: torch.device) -> DataLoader:
    workers = cfg.training.num_workers
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=device.type == "cuda",
        persistent_workers=workers > 0, worker_init_fn=seed_worker, generator=make_generator(cfg.training.seed),
    )


class Ensemble:
    """Generates members = mu + sampled residual, in physical units."""

    def __init__(self, denoiser: EDMDenoiser, cfg: ExperimentConfig, device: torch.device, residual_scale: torch.Tensor, normalizer: Any) -> None:
        self.denoiser, self.cfg, self.device = denoiser, cfg, device
        self.scale = residual_scale.view(1, 1, -1, 1, 1)  # physical std of the cross-fitted residual, per variable
        self.res_mean = torch.tensor(normalizer.residual_mean).view(1, -1, 1, 1)
        self.res_std = torch.tensor(normalizer.residual_std).view(1, -1, 1, 1)

    def standardize_mean(self, mu: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        return (mu - base - self.res_mean) / self.res_std

    @torch.no_grad()
    def generate(self, series: PreparedSeries, indices: np.ndarray, mu: torch.Tensor, members: int, steps: int, seed: int) -> torch.Tensor:
        """(len(indices), members, 4, H, W) on CPU. `mu` (physical units) is aligned with `indices`."""
        self.denoiser.eval()
        amp = self.cfg.training.amp
        generator = torch.Generator(device=self.device).manual_seed(seed)
        dataset = ResidualDataset(series, indices, self.standardize_mean(mu, series.base[indices]), None)
        out, offset = [], 0
        for batch in _loader(dataset, max(1, 256 // members), False, self.cfg, self.device):
            n = batch["cond"].shape[0]
            rep = lambda t: t.to(self.device).repeat_interleave(members, dim=0)  # noqa: E731
            coarse = rep(batch["coarse"]) if "coarse" in batch else None
            x0 = edm_sample(self.denoiser, rep(batch["cond"]), rep(batch["time"]), coarse, steps, generator, amp)
            residual = x0.view(n, members, *x0.shape[1:]).cpu() / SIGMA_DATA * self.scale
            pred = mu[offset : offset + n].unsqueeze(1) + residual
            if self.cfg.inference.clip_rh:
                pred[:, :, 0].clamp_(0.0, 100.0)
            out.append(pred)
            offset += n
        return torch.cat(out)


def ensemble_metrics(members: torch.Tensor, mu: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Deterministic (RMSE skill) and probabilistic (CRPS, spread/skill) scores of an ensemble vs the regression mean."""
    m = members.shape[1]
    mean = members.mean(1)
    out = {f"regression/{k}": v for k, v in evaluate(mu, target).items()}
    out |= {f"ensemble_mean/{k}": v for k, v in evaluate(mean, target).items()}
    singles = [evaluate(members[:, i], target) for i in range(m)]
    out |= {f"single_member/{k}": float(np.mean([s[k] for s in singles])) for k in singles[0]}
    abs_err = (members - target.unsqueeze(1)).abs().mean((0, 1, 3, 4))
    pair = torch.zeros(len(VARIABLES), dtype=torch.float64)
    for i in range(m):
        for j in range(i + 1, m):
            pair += (members[:, i] - members[:, j]).abs().mean((0, 2, 3)).double()
    crps = abs_err.double() - pair / (m * (m - 1) / 2) / 2  # fair CRPS: E|X-y| - 0.5 E|X-X'|
    mae_mu = (mu - target).abs().mean((0, 2, 3))
    spread = members.var(1, unbiased=True).mean((0, 2, 3)).sqrt() * math.sqrt((m + 1) / m)
    rmse_mean = (mean - target).pow(2).mean((0, 2, 3)).sqrt()
    for c, v in enumerate(VARIABLES):
        out |= {f"crps/{v}": float(crps[c]), f"regression_mae/{v}": float(mae_mu[c]), f"spread_skill_ratio/{v}": float(spread[c] / rmse_mean[c])}
    return out


def _curves_figure(history: list[dict[str, float]], reference: float) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    epochs = [h["epoch"] for h in history]
    axes[0].plot(epochs, [h["train/loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val/loss"] for h in history], label="validation")
    axes[0].set(title="EDM denoising loss", xlabel="epoch", yscale="log"); axes[0].legend()
    sampled = [h for h in history if "val/skill_score" in h]
    axes[1].plot([h["epoch"] for h in sampled], [h["val/skill_score"] for h in sampled], "o-", label="CorrDiff ensemble mean")
    axes[1].plot([h["epoch"] for h in sampled], [h["val/single_skill"] for h in sampled], "s--", label="CorrDiff single member")
    axes[1].axhline(reference, color="k", lw=1, label="regression mean (step 1)")
    axes[1].set(title="Validation skill (Kaggle metric)", xlabel="epoch"); axes[1].legend()
    fig.tight_layout()
    return fig


def _sample_figure(base: torch.Tensor, mu: torch.Tensor, members: torch.Tensor, target: torch.Tensor, title: str) -> plt.Figure:
    cols = ["bilinear GFS", "regression mean", "CorrDiff member", "CorrDiff ensemble mean", "WRF (target)", "ensemble spread"]
    fig, axes = plt.subplots(len(VARIABLES), len(cols), figsize=(13, 13))
    for c, v in enumerate(VARIABLES):
        fields = [base[c], mu[c], members[0, c], members[:, c].mean(0), target[c]]
        lo, hi = float(target[c].min()), float(target[c].max())
        for k, f in enumerate(fields):
            axes[c, k].imshow(f.numpy(), origin="lower", vmin=lo, vmax=hi, cmap="viridis")
        im = axes[c, 5].imshow(members[:, c].std(0).numpy(), origin="lower", cmap="magma")
        fig.colorbar(im, ax=axes[c, 5], fraction=0.08)
        axes[c, 0].set_ylabel(v)
    for k, name in enumerate(cols):
        axes[0, k].set_title(name, fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title); fig.tight_layout()
    return fig


def run_corrdiff(
    settings: RuntimeSettings, mean_run: str, fold_runs: list[str], name: str = "corrdiff", epochs: int = 50,
    members: int = 16, steps: int = 18, sample_every: int = 10, quick_members: int = 4, quick_steps: int = 10,
    make_submission: bool = True,
) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", force=True)
    runs = settings.artifacts_dir / "runs"
    cfg = ExperimentConfig.model_validate(yaml.safe_load((runs / mean_run / "config_resolved.yaml").read_text()))
    seed_everything(cfg.training.seed, cfg.training.deterministic)
    device = resolve_device(settings.device)
    amp = cfg.training.amp
    started = datetime.now(UTC)
    t0 = time.perf_counter()
    run_name = f"{name}_m{members}_st{steps}_ep{epochs}_{started:%Y%m%d-%H%M%S}"
    run_dir = runs / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- data: same split and normalizer as the regression run that provides mu on validation / test
    static = load_static(settings.data_dir, cfg.data)
    train = load_train(settings.data_dir, cfg.data)
    data = prepare_training_data(train, static, cfg.data)
    series = data.series
    n = len(series.times)
    mu = torch.full((n, *series.targets.shape[1:]), float("nan"))
    for fold in fold_runs:  # cross-fitted regression means for the training period
        with np.load(runs / fold / "predictions.npz") as p:
            mu[torch.from_numpy(p["val_all_idx"])] = torch.from_numpy(p["val_all"])
    covered = torch.isfinite(mu[data.train_idx]).flatten(1).all(1).numpy()
    train_idx = data.train_idx[covered]
    if covered.mean() < 0.95:
        raise ValueError(f"Cross-fitted means cover only {covered.mean():.1%} of the training hours")
    with np.load(runs / mean_run / "predictions.npz") as p:
        val_idx, mu_val = p["val_idx"], torch.from_numpy(p["val"])
        test_mu, test_times = (torch.from_numpy(p["test"]), p["test_times"]) if "test" in p else (None, None)
    if not np.isin(val_idx, data.val_idx).all():
        raise ValueError("The regression run was validated on a different period")
    mu[torch.from_numpy(val_idx)] = mu_val
    oof_eval = train_idx[series.eval_mask[train_idx]]
    oof = evaluate(mu[oof_eval], series.targets[oof_eval])
    residual = series.targets[train_idx] - mu[train_idx]
    scale = residual.pow(2).mean((0, 2, 3)).sqrt()
    val_scale = (series.targets[val_idx] - mu[val_idx]).pow(2).mean((0, 2, 3)).sqrt()
    logger.info("Cross-fitted regression: %d training hours, OOF skill %.4f | residual RMS train(OOF) %s vs validation %s",
                len(train_idx), oof["skill_score"], scale.tolist(), val_scale.tolist())

    net_cfg = cfg.model.model_copy(update={"architecture": "jadnet", "hourly_residual_prior": False})
    net = JADNet(series.num_input_channels + 2 * len(VARIABLES), len(VARIABLES), net_cfg, series.num_coarse_channels)
    denoiser = EDMDenoiser(net, net_cfg.emb_dim).to(device)
    helper = Ensemble(denoiser, cfg, device, scale, data.normalizer)

    def dataset(indices: np.ndarray) -> ResidualDataset:
        x0 = SIGMA_DATA * (series.targets[indices] - mu[indices]) / scale.view(1, -1, 1, 1)
        return ResidualDataset(series, indices, helper.standardize_mean(mu[indices], series.base[indices]), x0)

    train_loader = _loader(dataset(train_idx), cfg.training.batch_size, True, cfg, device)
    val_loader = _loader(dataset(val_idx), cfg.inference.batch_size, False, cfg, device)
    optimizer = build_optimizer(denoiser, cfg.optimizer)
    scheduler = build_scheduler(optimizer, cfg.scheduler, len(train_loader), epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    ema = ModelEMA(denoiser, cfg.training.ema_decay or 0.999)
    sampler = Ensemble(ema.module, cfg, device, scale, data.normalizer)
    target_val = series.targets[val_idx]
    reference = evaluate(mu[val_idx], target_val)["skill_score"]

    tracker = MLflowTracker(settings.tracking_uri, cfg.tracking.experiment_name, settings.artifacts_dir / "mlartifacts")
    params = {
        "mean_run": mean_run, "fold_runs": fold_runs, "epochs": epochs, "members": members, "steps": steps,
        "sigma_data": SIGMA_DATA, "P_mean": P_MEAN, "P_std": P_STD, "sigma_min": SIGMA_MIN, "sigma_max": SIGMA_MAX, "rho": RHO,
        "n_train": len(train_idx), "n_val_eval_hours": len(val_idx), "model_parameters": count_parameters(denoiser),
        "residual_scale": scale.tolist(), "optimizer": cfg.optimizer.model_dump(), "model": net_cfg.model_dump(),
    }
    description = ("CorrDiff step 2 (EDM residual diffusion) on top of the regression mean; diffusion trained on "
                   "cross-fitted residuals; prediction = ensemble mean")
    tags = {"model": "CorrDiff", "mode": "validation", "seed": str(cfg.training.seed)}
    history: list[dict[str, float]] = []
    last_quick = {"val/skill_score": math.nan, "val/single_skill": math.nan}
    with tracker.start_run(run_name, tags, description, cfg.tracking.log_system_metrics) as run_id:
        tracker.log_params(params)
        environment = collect_environment()
        (run_dir / "environment.json").write_text(json.dumps(environment, indent=2))
        tracker.log_artifact(run_dir / "environment.json")
        tracker.log_metrics({"oof/skill_score": oof["skill_score"], "regression/val_skill_score": reference})
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            denoiser.train()
            total = 0.0
            for batch in train_loader:
                loss = edm_loss(denoiser, batch, device, amp)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(denoiser.parameters(), cfg.training.grad_clip_norm or 1.0)
                scaler.step(optimizer); scaler.update(); scheduler.step(); ema.update(denoiser)
                total += loss.item()
            ema.module.eval()
            with torch.no_grad():  # same noise every epoch -> comparable validation loss
                gen = torch.Generator(device=device).manual_seed(1234)
                val_loss = float(np.mean([edm_loss(ema.module, b, device, amp, gen).item() for b in val_loader]))
            metrics = {"epoch": epoch, "train/loss": total / len(train_loader), "val/loss": val_loss, "lr": optimizer.param_groups[0]["lr"]}
            if not (math.isfinite(metrics["train/loss"]) and math.isfinite(val_loss)):
                raise FloatingPointError(f"epoch {epoch}: non-finite diffusion loss")
            if epoch % sample_every == 0 or epoch in (1, epochs):
                quick = sampler.generate(series, val_idx, mu[val_idx], quick_members, quick_steps, seed=epoch)
                last_quick = {
                    "val/skill_score": evaluate(quick.mean(1), target_val)["skill_score"],
                    "val/single_skill": float(np.mean([evaluate(quick[:, i], target_val)["skill_score"] for i in range(quick_members)])),
                }
                metrics |= last_quick
            metrics["epoch_time_s"] = time.perf_counter() - start
            history.append(metrics)
            tracker.log_metrics(metrics, epoch)
            logger.info(
                "epoch %3d | loss %.4f | val loss %.4f skill %.4f (ensemble mean, %d members; regression %.4f) | single member %.4f | %.1fs",
                epoch, metrics["train/loss"], val_loss, last_quick["val/skill_score"], quick_members, reference,
                last_quick["val/single_skill"], metrics["epoch_time_s"],
            )
            if epoch % sample_every == 0 or epoch == epochs:
                tracker.log_figure(_curves_figure(history, reference), "figures/learning_curves.png")

        # ---- final evaluation: full ensemble with the EMA weights
        val_members = sampler.generate(series, val_idx, mu[val_idx], members, steps, seed=cfg.training.seed)
        final = ensemble_metrics(val_members, mu[val_idx], target_val)
        k = len(val_idx) // 2
        tracker.log_figure(
            _sample_figure(series.base[val_idx[k]], mu[val_idx[k]], val_members[k], target_val[k],
                           f"{run_name} · validation {series.times[val_idx[k]]:%Y-%m-%d %H} UTC"),
            "figures/validation_sample.png",
        )
        torch.save({"model": ema.module.state_dict(), "residual_scale": scale, "params": params}, run_dir / "corrdiff.pt")
        predictions: dict[str, np.ndarray] = {"val": val_members.mean(1).numpy(), "val_idx": val_idx, "val_spread": val_members.std(1).numpy()}
        submission_path = None
        if make_submission and test_mu is not None:
            test = load_test(settings.data_dir, cfg.data)
            test_series = prepare_test_data(test, static, data.normalizer, cfg.data)
            test_idx = np.flatnonzero(test_series.eval_mask)
            if not np.array_equal(test.times[test_idx], test_times):
                raise ValueError("Regression test predictions are not aligned with the evaluated test hours")
            test_mean = torch.cat([
                sampler.generate(test_series, test_idx[s : s + 64], test_mu[s : s + 64], members, steps, seed=1000 + s).mean(1)
                for s in range(0, len(test_idx), 64)
            ])
            submission_path = run_dir / "submission.csv"
            write_submission(test_mean.numpy(), test.times[test_idx], settings.data_dir / cfg.data.sample_submission_file, submission_path)
            tracker.log_artifact(submission_path, "submission")
            predictions |= {"test": test_mean.numpy(), "test_times": test.times[test_idx]}
        np.savez_compressed(run_dir / "predictions.npz", **predictions)
        final["duration_min"] = (time.perf_counter() - t0) / 60
        tracker.log_metrics({f"final/{k}": v for k, v in final.items()} | {"final/oof_skill_score": oof["skill_score"]})
        summary = {
            "run_name": run_name, "mlflow_run_id": run_id, "run_dir": str(run_dir), "mode": "validation",
            "regression_val_skill": final["regression/skill_score"],
            "corrdiff_ensemble_mean_val_skill": final["ensemble_mean/skill_score"],
            "corrdiff_single_member_val_skill": final["single_member/skill_score"],
            "oof_regression_skill": oof["skill_score"], "final": final, "history": history,
            "climatology_rmse": list(CLIMATOLOGY_RMSE),
            "submission": str(submission_path) if submission_path else None,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        tracker.log_artifact(run_dir / "summary.json")
    logger.info("Done: %s", json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return summary
