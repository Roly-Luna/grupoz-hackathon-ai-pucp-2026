from __future__ import annotations

import csv
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src import VARIABLES
from src.config import ExperimentConfig, check_supported, dump_config
from src.data.dataset import (
    DownscalingDataset,
    PreparedSeries,
    TrainingData,
    prepare_test_data,
    prepare_training_data,
)
from src.data.io import Series, StaticFields
from src.evaluation.metrics import CLIMATOLOGY_RMSE
from src.evaluation.plots import learning_curves_figure, sample_figure, save_figure
from src.evaluation.predict import ResidualDecoder, forward_batch, predict_series
from src.models.jadnet import build_model, count_parameters
from src.reproducibility import collect_environment, make_generator, resolve_device, seed_everything, seed_worker
from src.training.checkpoint import load_checkpoint
from src.training.losses import build_loss
from src.training.optim import build_optimizer, build_scheduler
from src.training.trainer import Trainer

logger = logging.getLogger(__name__)

PREDICTIONS_FILE = "predictions.npz"
METRICS_FILE = "metrics.json"
TRAIN_LOG_FILE = "train_log.csv"
STEP_LOG_FILE = "steps.csv"
CONFIG_FILE = "config.yaml"
ENVIRONMENT_FILE = "environment.json"
SMOKE_TRAIN_BATCHES = 4
SMOKE_EVAL_SAMPLES = 16


@dataclass(frozen=True)
class SmokeSettings:
    """Short run that exercises every step (never a real member).

    Attributes:
        train_batches: Training batches of the single epoch.
        eval_samples: Training hours of the per-epoch evaluation.
    """

    train_batches: int = SMOKE_TRAIN_BATCHES
    eval_samples: int = SMOKE_EVAL_SAMPLES


def build_run_name(
    cfg: ExperimentConfig,
    started_at: datetime,
) -> str:
    """Run name in the original format, e.g. ``fm30d3_k5g_c64_bs16_lr0.0002_ep20_s42_full_20261127-223441`` (UTC).

    Args:
        cfg: Member config.
        started_at: Start time (UTC).

    Returns:
        The run name.
    """
    data = cfg.data
    return (
        f"{cfg.name}_k{len(data.context_offsets)}{'g' if data.use_coarse_gfs else ''}_c{cfg.model.base_channels}"
        f"_bs{cfg.training.batch_size}_lr{cfg.optimizer.lr:g}_ep{cfg.training.epochs}"
        f"_s{cfg.training.seed}{'_full' if cfg.training.full_data else ''}_{started_at:%Y%m%d-%H%M%S}"
    )


def make_loader(
    dataset: DownscalingDataset,
    batch_size: int,
    shuffle: bool,
    cfg: ExperimentConfig,
    device: torch.device,
) -> DataLoader:
    """DataLoader exactly as the original: fresh seeded generator, seeded workers, persistent workers.

    Args:
        dataset: The dataset.
        batch_size: Batch size.
        shuffle: Shuffle (training loader only).
        cfg: Member config (seed and worker count).
        device: Device (pinned memory on CUDA).

    Returns:
        The loader.
    """
    workers = cfg.training.num_workers
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=make_generator(cfg.training.seed),
    )


def spread(
    indices: np.ndarray,
    n: int,
) -> np.ndarray:
    """``n`` evenly spaced elements of ``indices`` (all of them if n >= len).

    Args:
        indices: Candidate rows.
        n: Number wanted.

    Returns:
        The selected rows.
    """
    if n >= len(indices):
        return indices
    return indices[np.linspace(0, len(indices) - 1, n).round().astype(int)]


def predict_indices(
    model: nn.Module,
    series: PreparedSeries,
    indices: np.ndarray,
    decoder: ResidualDecoder,
    cfg: ExperimentConfig,
    device: torch.device,
) -> torch.Tensor:
    """Physical-unit predictions (N, 4, H, W) on CPU, in the order of ``indices``.

    Args:
        model: The network.
        series: Prepared series.
        indices: Rows to predict.
        decoder: Residual decoder.
        cfg: Member config.
        device: Device.

    Returns:
        The predictions.

    Raises:
        RuntimeError: If the loader returned the rows in another order.
    """
    loader = make_loader(DownscalingDataset(series, indices), cfg.inference.batch_size, False, cfg, device)
    predictions, order = predict_series(model, loader, series, decoder, device, cfg.training.amp)
    if not torch.equal(order, torch.as_tensor(indices, dtype=torch.long)):
        raise RuntimeError("Prediction order does not match the requested indices")
    return predictions


@torch.no_grad()
def predict_overlapping(
    model: nn.Module,
    series: PreparedSeries,
    indices: np.ndarray,
    decoder: ResidualDecoder,
    cfg: ExperimentConfig,
    device: torch.device,
) -> torch.Tensor:
    """Multi-hour model (``model.out_offsets``): each hour is the mean of every window that contains it.

    The prediction of hour T made by the sample at hour T - o is its output slot ``o``. Only exact hours are used
    (no gap filling). With ``reinit_linear``, 00 UTC keeps its closed-form map (slot 0 of its own sample).

    Args:
        model: The network.
        series: Prepared series.
        indices: Rows to predict.
        decoder: Residual decoder.
        cfg: Member config.
        device: Device.

    Returns:
        (N, 4, H, W) physical predictions on CPU.
    """
    offsets = cfg.model.out_offsets
    n_vars = len(VARIABLES)
    abs_hours = ((series.times - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).tolist()
    position = {h: i for i, h in enumerate(abs_hours)}
    closed_form = cfg.model.reinit_linear & (series.times.hour.to_numpy() == 0)
    wanted: dict[int, list[tuple[int, int]]] = {}  # source sample -> [(row of `indices`, output slot)]
    for row, idx in enumerate(np.asarray(indices).tolist()):
        for slot, offset in enumerate(offsets):
            source = position.get(abs_hours[idx] - offset)
            if source is not None and not (closed_form[idx] and offset != 0):
                wanted.setdefault(source, []).append((row, slot))
    sources = np.array(sorted(wanted), dtype=np.int64)
    loader = make_loader(DownscalingDataset(series, sources), cfg.inference.batch_size, False, cfg, device)
    total = torch.zeros(len(indices), n_vars, *series.base.shape[-2:])
    count = torch.zeros(len(indices))
    model.eval()
    model.all_slots = True
    try:
        for batch in loader:
            output = forward_batch(model, batch, device, cfg.training.amp).float().cpu()
            for fields, source in zip(output, batch["index"].tolist(), strict=True):
                for row, slot in wanted[source]:
                    total[row] += fields[slot * n_vars : (slot + 1) * n_vars]
                    count[row] += 1
    finally:
        model.all_slots = False
    residual = total / count.view(-1, 1, 1, 1)
    return decoder(residual.to(device), series.base[torch.as_tensor(indices)].to(device)).cpu()


def fit_reinit_map(
    series: PreparedSeries,
    train_idx: np.ndarray,
    tau_days: float,
    ridge: float,
) -> torch.Tensor:
    """(4, 5, H, W) closed-form map for 00 UTC: standardized residual ~ bias + B . standardized bilinear GFS.

    Weighted (recency) ridge per pixel, fitted on the 00 UTC training hours only, in float64.

    Args:
        series: Prepared training series.
        train_idx: Training rows.
        tau_days: Recency time scale (days).
        ridge: Ridge penalty on standardized predictors.

    Returns:
        The map as float32 [bias, coefficients].

    Raises:
        ValueError: If fewer than 10 training hours are at 00 UTC.
    """
    idx = train_idx[series.times.hour.to_numpy()[train_idx] == 0]
    if len(idx) < 10:
        raise ValueError("Too few 00 UTC training hours to fit the re-initialization map")
    stamps = series.times[idx]
    age = torch.as_tensor(np.asarray((stamps.max() - stamps) / pd.Timedelta(days=1), dtype=np.float64))
    w = torch.exp(-age / tau_days)
    w = (w / w.sum()).view(-1, 1, 1, 1)
    x, y = series.inputs[idx].double(), series.residual_targets[idx].double()  # (n, 4, H, W)
    x_mean, y_mean = (w * x).sum(0), (w * y).sum(0)
    x_std = ((w * (x - x_mean) ** 2).sum(0)).sqrt() + 1e-6
    z = ((x - x_mean) / x_std).permute(0, 2, 3, 1)  # (n, H, W, 4)
    yc = (y - y_mean).permute(0, 2, 3, 1)
    wp = w.view(-1, 1, 1, 1, 1)
    gram = (wp * z.unsqueeze(-1) * z.unsqueeze(-2)).sum(0) + ridge * torch.eye(
        z.shape[-1], dtype=torch.float64
    )  # (H, W, 4, 4)
    cross = (wp * z.unsqueeze(-1) * yc.unsqueeze(-2)).sum(0)  # (H, W, in, out)
    coef = torch.linalg.solve(gram, cross).permute(3, 2, 0, 1) / x_std.unsqueeze(
        0
    )  # (out, in, H, W) on standardized inputs
    bias = y_mean - (coef * x_mean.unsqueeze(0)).sum(1)
    return torch.cat([bias.unsqueeze(1), coef], dim=1).float()


def write_train_log(
    path: Path,
    history: list[dict[str, float]],
) -> None:
    """Per-epoch metrics as CSV.

    Args:
        path: ``train_log.csv``.
        history: Per-epoch metric dicts.
    """
    keys: list[str] = []
    for row in history:
        keys += [k for k in row if k not in keys]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def write_step_log(
    path: Path,
    steps: list[dict[str, float]],
) -> None:
    """Per-step training loss as CSV.

    Args:
        path: ``steps.csv``.
        steps: Dicts with ``step``, ``loss``, ``lr``.
    """
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "loss", "lr"])
        writer.writeheader()
        writer.writerows(steps)


def epoch_logger(
    run_dir: Path,
) -> Callable[[list[dict[str, float]], list[dict[str, float]]], None]:
    """Callback that rewrites ``train_log.csv``, ``steps.csv`` and ``plots/learning_curves.png`` after each epoch.

    Args:
        run_dir: Run folder.

    Returns:
        The callback.
    """

    def on_epoch_end(
        history: list[dict[str, float]],
        steps: list[dict[str, float]],
    ) -> None:
        """Write the logs and the learning-curve plot.

        Args:
            history: Per-epoch metrics.
            steps: Per-step losses.
        """
        write_train_log(run_dir / TRAIN_LOG_FILE, history)
        write_step_log(run_dir / STEP_LOG_FILE, steps)
        save_figure(learning_curves_figure(history, steps), run_dir / "plots" / "learning_curves.png")

    return on_epoch_end


def run_member(
    cfg: ExperimentConfig,
    train: Series,
    test: Series,
    static: StaticFields,
    run_dir: Path,
    device_name: str = "auto",
    smoke: SmokeSettings | None = None,
    resume: bool = True,
    data_check: Callable[[TrainingData], None] | None = None,
) -> dict[str, Any]:
    """Train one member on all training hours and predict the 264 scored test hours.

    Args:
        cfg: Member config (``training.full_data`` must be true).
        train: Raw training series.
        test: Raw test series.
        static: Static grids.
        run_dir: Output folder (``runs/unets/<member>``).
        device_name: ``auto``, ``cuda`` or ``cpu``.
        smoke: Short-run settings (None = the real member).
        resume: Continue from ``checkpoints/resume.pt`` when it exists.
        data_check: Called with the prepared training data before the model is built (consistency asserts).

    Returns:
        The metrics written to ``metrics.json``.

    Raises:
        ValueError: If the config uses an option that is not ported, or the resume state belongs to another config.
    """
    check_supported(cfg)
    if smoke is not None:
        cfg = cfg.model_copy(update={"training": cfg.training.model_copy(update={"epochs": 1})})
    seed_everything(cfg.training.seed, cfg.training.deterministic)
    device = resolve_device(device_name)
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_path = run_dir / "checkpoints" / "resume.pt"
    resume_state = None
    if resume and resume_path.is_file():
        resume_state = load_checkpoint(resume_path, map_location="cpu", weights_only=False)
        if resume_state["config"] != cfg.model_dump(mode="json") or resume_state["smoke"] != (smoke is not None):
            raise ValueError(f"{resume_path} belongs to another config or mode: delete the run folder or use --force")
    run_name = resume_state["run_name"] if resume_state else build_run_name(cfg, started_at)
    previous_s = resume_state["elapsed_s"] if resume_state else 0.0
    logger.info("Run %s on %s (FULL DATA, no validation)%s", run_name, device, " [SMOKE]" if smoke else "")

    # ---- data
    data = prepare_training_data(train, static, cfg.data, out_offsets=cfg.model.out_offsets)
    if data_check is not None:
        data_check(data)
    series = data.series
    train_eval_idx = spread(data.train_idx[series.eval_mask[data.train_idx]], cfg.training.train_eval_samples)
    fit_idx = data.train_idx
    if smoke is not None:
        fit_idx = spread(data.train_idx, smoke.train_batches * cfg.training.batch_size)
        train_eval_idx = spread(train_eval_idx, smoke.eval_samples)
    multi_hour = len(cfg.model.out_offsets) > 1
    train_set = DownscalingDataset(
        series,
        fit_idx,
        cfg.training.mixup_alpha,
        cfg.training.mixup_extrapolate,
        cfg.training.mixup_max_days,
        cfg.training.mixup_hour_window,
        multi_target=multi_hour,
    )
    train_loader = make_loader(train_set, cfg.training.batch_size, True, cfg, device)
    train_eval_loader = (
        make_loader(DownscalingDataset(series, train_eval_idx), cfg.inference.batch_size, False, cfg, device)
        if len(train_eval_idx)
        else None
    )
    data_info = {
        "n_train": len(fit_idx),
        "n_train_eval": len(train_eval_idx),
        "n_val": 0,
        "train_period": f"{series.times[data.train_idx[0]]} -> {series.times[data.train_idx[-1]]}",
        "in_channels": series.num_input_channels,
        "coarse_channels": series.num_coarse_channels,
    }
    logger.info("Data: %s", data_info)

    # ---- model and optimization (same construction order as the original: the init consumes the torch RNG)
    model = build_model(series.num_input_channels, len(VARIABLES), cfg.model, series.num_coarse_channels).to(device)
    if cfg.model.reinit_linear:
        model.reinit_start.fill_(4 * cfg.data.context_offsets.index(0))
        model.reinit_coef.copy_(
            fit_reinit_map(series, data.train_idx, cfg.model.reinit_tau_days, cfg.model.reinit_ridge)
        )
    n_params = count_parameters(model)
    optimizer = build_optimizer(model, cfg.optimizer)
    steps_per_epoch = -(-len(train_loader) // cfg.training.grad_accum_steps)
    scheduler = build_scheduler(
        optimizer, cfg.scheduler, steps_per_epoch, cfg.training.schedule_epochs or cfg.training.epochs
    )
    loss_fn = build_loss(cfg.training.loss, data.normalizer.residual_std, CLIMATOLOGY_RMSE)
    config_dict = cfg.model_dump(mode="json")
    (run_dir / CONFIG_FILE).write_text(dump_config(cfg))
    (run_dir / ENVIRONMENT_FILE).write_text(json.dumps(collect_environment(), indent=2))
    logger.info(
        "Model: %s parameters, %d steps per epoch, %d epochs", f"{n_params:,}", steps_per_epoch, cfg.training.epochs
    )

    decoder = ResidualDecoder(data.normalizer, device, cfg.inference.clip_rh)
    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        decoder=decoder,
        series=series,
        cfg=cfg.training,
        device=device,
        checkpoint_dir=run_dir / "checkpoints",
        checkpoint_extra={
            "config": config_dict,
            "normalizer": data.normalizer.to_dict(),
            "in_channels": series.num_input_channels,
            "coarse_channels": series.num_coarse_channels,
            "run_name": run_name,
        },
        on_epoch_end=epoch_logger(run_dir),
        step_log_interval=cfg.tracking.step_log_interval,
    )

    def resume_extra() -> dict[str, Any]:
        """Entries stored in ``resume.pt`` besides the training state.

        Returns:
            Config, mode, run name and elapsed time.
        """
        return {
            "config": config_dict,
            "smoke": smoke is not None,
            "run_name": run_name,
            "elapsed_s": previous_s + time.perf_counter() - t0,
        }

    result = trainer.fit(train_loader, cfg.training.epochs, train_eval_loader, resume_state, resume_extra)

    # ---- final evaluation with best.pt (= last epoch, EMA weights)
    best_state = load_checkpoint(trainer.best_checkpoint, map_location=device)
    model.load_state_dict(best_state["model"])
    trainer.ema = None  # evaluate exactly the reloaded weights
    final: dict[str, float] = {}
    if train_eval_loader is not None:
        final |= {
            f"final/train_{k.removeprefix('train/')}": v
            for k, v in trainer.evaluate(train_eval_loader, "train").items()
        }
    final |= {"final/best_epoch": result.best_epoch, "final/epochs_run": result.epochs_run}

    if cfg.tracking.num_plot_samples and len(train_eval_idx):
        sample_idx = spread(train_eval_idx, cfg.tracking.num_plot_samples)
        sample_pred = predict_indices(model, series, sample_idx, decoder, cfg, device)
        for pred, idx in zip(sample_pred, sample_idx, strict=True):
            stamp = series.times[idx].strftime("%Y%m%d%H")
            fig = sample_figure(
                series.base[idx].numpy(), pred.numpy(), series.targets[idx].numpy(), f"{run_name} · train {stamp} UTC"
            )
            save_figure(fig, run_dir / "plots" / f"train_{stamp}.png")

    # ---- test predictions (test series alone, train normalizer)
    predictions: dict[str, np.ndarray] = {}
    test_series = prepare_test_data(test, static, data.normalizer, cfg.data, cfg.model.out_offsets)
    test_eval_idx = np.flatnonzero(test_series.eval_mask)
    test_pred = predict_indices(model, test_series, test_eval_idx, decoder, cfg, device)
    if multi_hour:
        predictions["test_mo"] = predict_overlapping(model, test_series, test_eval_idx, decoder, cfg, device).numpy()
    if not np.isfinite(test_pred.numpy()).all():
        raise FloatingPointError("Test predictions contain NaN or inf")
    predictions |= {"test": test_pred.numpy(), "test_times": test.times[test_eval_idx]}
    for c, v in enumerate(VARIABLES):
        final[f"test_pred/mean_{v}"] = float(test_pred[:, c].mean())
        final[f"test_pred/std_{v}"] = float(test_pred[:, c].std())
        final[f"train_target/mean_{v}"] = float(series.targets[data.train_idx, c].mean())
    np.savez_compressed(run_dir / PREDICTIONS_FILE, **predictions)
    duration_min = (previous_s + time.perf_counter() - t0) / 60
    final["duration_min"] = duration_min

    metrics = {
        "member": cfg.name,
        "run_name": run_name,
        "mode": "smoke" if smoke else "full_data",
        "smoke": smoke is not None,
        "device": str(device),
        "epochs": result.epochs_run,
        "best_epoch": result.best_epoch,
        "parameters": n_params,
        "data": data_info,
        "final": final,
        "duration_min": duration_min,
        "predictions": {key: list(value.shape) for key, value in predictions.items()},
    }
    (run_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2))
    logger.info(
        "Done %s in %.1f min | final train skill %.4f",
        run_name,
        duration_min,
        final.get("final/train_skill_score", float("nan")),
    )
    return metrics


def load_member_config(
    path: Path,
) -> ExperimentConfig:
    """Load a member YAML (comments allowed) and check that its options are ported.

    Args:
        path: ``configs/members/<member>.yaml``.

    Returns:
        The validated config.
    """
    cfg = ExperimentConfig.model_validate(yaml.safe_load(path.read_text()) or {})
    check_supported(cfg)
    return cfg
