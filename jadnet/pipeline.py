"""End-to-end pipelines: training (+ baselines, diagnostics, MLflow model, submission), checkpoint inference, ensembles."""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from jadnet import VARIABLES
from jadnet.config import ExperimentConfig, RuntimeSettings, dump_config
from jadnet.data.dataset import (
    DownscalingDataset,
    PreparedSeries,
    TrainingData,
    prepare_test_data,
    prepare_training_data,
)
from jadnet.data.io import Series, StaticFields, load_static, load_test, load_train
from jadnet.data.preprocessing import EVALUATION_HOURS, Normalizer, to_channels_first
from jadnet.evaluation.baselines import climatology_prediction, hourly_climatology
from jadnet.evaluation.metrics import CLIMATOLOGY_RMSE, evaluate
from jadnet.evaluation.predict import ResidualDecoder, predict_series
from jadnet.evaluation.submission import write_submission
from jadnet.evaluation.visualize import hourly_rmse_figure, learning_curves_figure, sample_figure, spatial_rmse_figure
from jadnet.models.jadnet import build_model, count_parameters
from jadnet.reproducibility import collect_environment, make_generator, resolve_device, seed_everything, seed_worker
from jadnet.tracking import MLflowTracker, build_run_name
from jadnet.training.checkpoint import load_checkpoint
from jadnet.training.early_stopping import EarlyStopping
from jadnet.training.losses import NormalizedResidualMSE, SkillScoreLoss
from jadnet.training.optim import build_optimizer, build_scheduler
from jadnet.training.trainer import Trainer

logger = logging.getLogger(__name__)

PREDICTIONS_FILE = "predictions.npz"


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", force=True
    )


def _loader(
    dataset: DownscalingDataset, batch_size: int, shuffle: bool, cfg: ExperimentConfig, device: torch.device, sampler: Any = None
) -> DataLoader:
    workers = cfg.training.num_workers
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=make_generator(cfg.training.seed),
    )


def _spread(indices: np.ndarray, n: int) -> np.ndarray:
    """`n` evenly spaced elements of `indices` (all of them if n >= len)."""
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
    """Physical-unit predictions (N, 4, H, W) on CPU, in the order of `indices`."""
    loader = _loader(DownscalingDataset(series, indices), cfg.inference.batch_size, False, cfg, device)
    predictions, order = predict_series(model, loader, series, decoder, device, cfg.training.amp)
    if not torch.equal(order, torch.as_tensor(indices, dtype=torch.long)):
        raise RuntimeError("Prediction order does not match the requested indices")
    return predictions


def _baseline_predictions(data: TrainingData, indices: np.ndarray) -> dict[str, torch.Tensor]:
    """Bilinear GFS and per-pixel hourly climatology (train-only statistics)."""
    series = data.series
    hours = series.times.hour.to_numpy()
    clim = hourly_climatology(series.targets[data.train_idx], hours[data.train_idx])
    return {
        "bilinear GFS": series.base[indices],
        "climatology": climatology_prediction(clim, hours[indices]),
    }


def _hourly_ratios(prediction: torch.Tensor, target: torch.Tensor, hours: np.ndarray) -> np.ndarray:
    """(len(EVALUATION_HOURS), 4) RMSE / RMSE_clim per UTC hour."""
    rows = []
    for hour in EVALUATION_HOURS:
        mask = torch.from_numpy(hours == hour)
        metrics = evaluate(prediction[mask], target[mask])
        rows.append([metrics[f"ratio_{v}"] for v in VARIABLES])
    return np.asarray(rows)


def _log_validation_diagnostics(
    tracker: MLflowTracker,
    prediction: torch.Tensor,
    baselines: dict[str, torch.Tensor],
    target: torch.Tensor,
    hours: np.ndarray,
    static: StaticFields,
    run_name: str,
) -> None:
    """Error by UTC hour (model vs baselines), spatial RMSE maps and the same numbers as an MLflow table."""
    ratios = {"JADNet": _hourly_ratios(prediction, target, hours)}
    ratios |= {name: _hourly_ratios(pred, target, hours) for name, pred in baselines.items()}
    hour_axis = np.asarray(EVALUATION_HOURS)
    tracker.log_figure(hourly_rmse_figure(hour_axis, ratios), "figures/val_error_by_hour.png")
    table: dict[str, list[Any]] = {"method": [], "hour_utc": []} | {f"ratio_{v}": [] for v in VARIABLES}
    for method, values in ratios.items():
        for hour, row in zip(EVALUATION_HOURS, values, strict=True):
            table["method"].append(method)
            table["hour_utc"].append(hour)
            for v, value in zip(VARIABLES, row, strict=True):
                table[f"ratio_{v}"].append(float(value))
    tracker.log_table(table, "tables/val_error_by_hour.json")

    rmse_maps = (prediction - target).pow(2).mean(dim=0).sqrt().numpy()
    tracker.log_figure(
        spatial_rmse_figure(rmse_maps, static.dem, f"{run_name} · validation RMSE per pixel"),
        "figures/val_rmse_maps.png",
    )


def fit_reinit_map(series: PreparedSeries, train_idx: np.ndarray, tau_days: float, ridge: float) -> torch.Tensor:
    """(4, 5, H, W) closed-form map for 00 UTC: standardized residual ~ bias + B . standardized bilinear GFS at that pixel.

    Weighted (recency) ridge per pixel, fitted on the 00 UTC training hours only.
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
    gram = (wp * z.unsqueeze(-1) * z.unsqueeze(-2)).sum(0) + ridge * torch.eye(z.shape[-1], dtype=torch.float64)  # (H, W, 4, 4)
    cross = (wp * z.unsqueeze(-1) * yc.unsqueeze(-2)).sum(0)  # (H, W, in, out)
    coef = torch.linalg.solve(gram, cross).permute(3, 2, 0, 1) / x_std.unsqueeze(0)  # (out, in, H, W) on standardized inputs
    bias = y_mean - (coef * x_mean.unsqueeze(0)).sum(1)
    return torch.cat([bias.unsqueeze(1), coef], dim=1).float()


def _context_gfs(series: Series, prepared: PreparedSeries, indices: np.ndarray) -> np.ndarray:
    """Raw GFS (B, k, 17, 13, 4) at the context hours of each index: the pyfunc model input."""
    return series.gfs[prepared.context[indices].numpy()]


def run_training(cfg: ExperimentConfig, settings: RuntimeSettings, config_source: str = "") -> dict[str, Any]:
    configure_logging()
    settings.require_data_files(cfg.data)
    seed_everything(cfg.training.seed, cfg.training.deterministic)
    device = resolve_device(settings.device)
    started_at = datetime.now(UTC)
    t0 = time.perf_counter()
    run_name = build_run_name(cfg, started_at)
    run_dir = settings.artifacts_dir / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    full_data = cfg.training.full_data
    logger.info("Run %s on %s (%s)", run_name, device, "FULL DATA, no validation" if full_data else "train/val")

    # ---- data
    static = load_static(settings.data_dir, cfg.data)
    train = load_train(settings.data_dir, cfg.data)
    data = prepare_training_data(train, static, cfg.data, full_data=full_data)
    series = data.series
    has_val = len(data.val_idx) > 0
    val_eval_idx = data.val_idx[series.eval_mask[data.val_idx]] if has_val else data.val_idx
    train_eval_idx = _spread(data.train_idx[series.eval_mask[data.train_idx]], cfg.training.train_eval_samples)
    sampler = None
    if cfg.training.recency_tau_days:
        stamps = series.times[data.train_idx]
        age_days = np.asarray((stamps.max() - stamps) / pd.Timedelta(days=1), dtype=np.float64)
        weights = torch.as_tensor(np.exp(-age_days / cfg.training.recency_tau_days))
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=make_generator(cfg.training.seed))
    train_loader = _loader(DownscalingDataset(series, data.train_idx), cfg.training.batch_size, True, cfg, device, sampler)
    val_loader = (
        _loader(DownscalingDataset(series, data.val_idx), cfg.inference.batch_size, False, cfg, device) if has_val else None
    )
    train_eval_loader = (
        _loader(DownscalingDataset(series, train_eval_idx), cfg.inference.batch_size, False, cfg, device)
        if len(train_eval_idx)
        else None
    )
    data_info = {
        "n_train": len(data.train_idx),
        "n_train_eval": len(train_eval_idx),
        "n_val": len(data.val_idx),
        "n_val_eval_hours": len(val_eval_idx),
        "train_period": f"{series.times[data.train_idx[0]]} -> {series.times[data.train_idx[-1]]}",
        "val_period": f"{series.times[data.val_idx[0]]} -> {series.times[data.val_idx[-1]]}" if has_val else "none",
        "in_channels": series.num_input_channels,
        "coarse_channels": series.num_coarse_channels,
    }
    logger.info("Data: %s", data_info)

    # ---- model and optimization
    model = build_model(series.num_input_channels, len(VARIABLES), cfg.model, series.num_coarse_channels).to(device)
    if cfg.model.hourly_residual_prior:
        fit_idx = data.train_idx
        utc = series.times.hour.to_numpy()[fit_idx]
        for hour in range(24):
            indices = fit_idx[utc == hour]
            if not len(indices):
                raise ValueError(f"Missing training samples for UTC hour {hour}")
            model.hourly_prior[hour].copy_(series.residual_targets[indices].mean(0))
    if cfg.model.reinit_linear:
        model.reinit_start.fill_(4 * cfg.data.context_offsets.index(0))
        model.reinit_coef.copy_(fit_reinit_map(series, data.train_idx, cfg.model.reinit_tau_days, cfg.model.reinit_ridge))
    n_params = count_parameters(model)
    optimizer = build_optimizer(model, cfg.optimizer)
    steps_per_epoch = -(-len(train_loader) // cfg.training.grad_accum_steps)
    scheduler = build_scheduler(optimizer, cfg.scheduler, steps_per_epoch, cfg.training.epochs)
    if cfg.training.loss == "skill":
        loss_fn: nn.Module = SkillScoreLoss(data.normalizer.residual_std, CLIMATOLOGY_RMSE)
    else:
        loss_fn = NormalizedResidualMSE(cfg.training.variable_loss_weights)
    config_dict = cfg.model_dump(mode="json")

    (run_dir / "config_resolved.yaml").write_text(dump_config(cfg))
    environment = collect_environment()
    (run_dir / "environment.json").write_text(json.dumps(environment, indent=2))

    tracker = MLflowTracker(settings.tracking_uri, cfg.tracking.experiment_name, settings.artifacts_dir / "mlartifacts")
    description = (
        f"JADNet · GFS context offsets {cfg.data.context_offsets} · full-domain GFS encoder: {cfg.data.use_coarse_gfs} · "
        f"loss {cfg.training.loss} · EMA {cfg.training.ema_decay} · "
        + ("trained on ALL train.npz hours (no validation)" if full_data else f"validation = last {cfg.data.val_days} days")
    )
    tags = {
        "model": "JADNet",
        "config_source": config_source,
        "mode": "full_data" if full_data else "validation",
        "seed": str(cfg.training.seed),
    }
    with tracker.start_run(run_name, tags, description, cfg.tracking.log_system_metrics) as run_id:
        tracker.log_params(config_dict)
        tracker.log_params({"data": data_info, "model_parameters": n_params, "device": str(device)})
        tracker.set_tags({f"env.{k}": v for k, v in environment.items()} | {"run_dir": str(run_dir)})
        tracker.log_artifact(run_dir / "config_resolved.yaml")
        tracker.log_artifact(run_dir / "environment.json")
        train_source = str(settings.data_dir / cfg.data.train_file)
        tracker.log_dataset("train", train.gfs[data.train_idx], train.wrf[data.train_idx], train_source, "training")
        val_dataset = (
            tracker.log_dataset("validation", train.gfs[data.val_idx], train.wrf[data.val_idx], train_source, "validation")
            if has_val
            else None
        )

        baselines: dict[str, float] = {}
        if has_val:
            target_val = series.targets[val_eval_idx]
            baseline_preds = _baseline_predictions(data, val_eval_idx)
            for name, key in [("bilinear GFS", "baseline_bilinear"), ("climatology", "baseline_climatology")]:
                baselines |= {f"{key}/{k}": v for k, v in evaluate(baseline_preds[name], target_val).items()}
            tracker.log_metrics(baselines)
            logger.info(
                "Validation baselines | bilinear skill %.4f | climatology skill %.4f",
                baselines["baseline_bilinear/skill_score"], baselines["baseline_climatology/skill_score"],
            )

        def on_epoch_end(history: list[dict[str, float]]) -> None:
            tracker.log_figure(learning_curves_figure(history, baselines), "figures/learning_curves.png")

        decoder = ResidualDecoder(data.normalizer, device, cfg.inference.clip_rh)
        trainer = Trainer(
            model=model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            decoder=decoder,
            series=series,
            cfg=cfg.training,
            early_stopping=EarlyStopping(cfg.early_stopping.patience, cfg.early_stopping.min_delta),
            device=device,
            checkpoint_dir=run_dir / "checkpoints",
            checkpoint_extra={
                "config": config_dict,
                "normalizer": data.normalizer.to_dict(),
                "in_channels": series.num_input_channels,
                "coarse_channels": series.num_coarse_channels,
                "run_name": run_name,
            },
            log_metrics=tracker.log_metrics,
            on_epoch_end=on_epoch_end,
            step_log_interval=cfg.tracking.step_log_interval,
        )
        result = trainer.fit(train_loader, val_loader, cfg.training.epochs, train_eval_loader)

        # ---- final evaluation with the best checkpoint (EMA weights when enabled)
        best_state = load_checkpoint(trainer.best_checkpoint, map_location=device)
        model.load_state_dict(best_state["model"])
        trainer.ema = None  # evaluate exactly the reloaded weights
        final: dict[str, float] = {}
        if train_eval_loader is not None:
            final |= {f"final/train_{k.removeprefix('train/')}": v for k, v in trainer.evaluate(train_eval_loader, "train").items()}
        if val_loader is not None:
            final |= {f"final/{k.removeprefix('val/')}": v for k, v in trainer.validate(val_loader).items()}
        duration_min = (time.perf_counter() - t0) / 60
        final |= {"final/best_epoch": result.best_epoch, "final/epochs_run": result.epochs_run, "duration_min": duration_min}

        predictions: dict[str, np.ndarray] = {}
        if has_val:
            val_pred = predict_indices(model, series, val_eval_idx, decoder, cfg, device)
            predictions |= {"val": val_pred.numpy(), "val_idx": val_eval_idx}
            if cfg.data.holdout is not None:  # cross-fitting needs every held-out hour, not only the scored ones
                val_all = predict_indices(model, series, data.val_idx, decoder, cfg, device)
                predictions |= {"val_all": val_all.numpy(), "val_all_idx": data.val_idx}
            _log_validation_diagnostics(
                tracker, val_pred, baseline_preds, target_val, series.times.hour.to_numpy()[val_eval_idx], static, run_name
            )
        plot_idx = val_eval_idx if has_val else train_eval_idx
        if cfg.tracking.num_plot_samples and len(plot_idx):
            sample_idx = _spread(plot_idx, cfg.tracking.num_plot_samples)
            sample_pred = predict_indices(model, series, sample_idx, decoder, cfg, device)
            split = "validation" if has_val else "train"
            for pred, idx in zip(sample_pred, sample_idx, strict=True):
                stamp = series.times[idx].strftime("%Y%m%d%H")
                tracker.log_figure(
                    sample_figure(series.base[idx].numpy(), pred.numpy(), series.targets[idx].numpy(), f"{run_name} · {split} {stamp} UTC"),
                    f"figures/{split}_{stamp}.png",
                )

        submission_path = None
        test = load_test(settings.data_dir, cfg.data)
        if cfg.inference.make_submission:
            test_series = prepare_test_data(test, static, data.normalizer, cfg.data, data.base_model)
            test_eval_idx = np.flatnonzero(test_series.eval_mask)
            test_pred = predict_indices(model, test_series, test_eval_idx, decoder, cfg, device)
            submission_path = run_dir / "submission.csv"
            write_submission(test_pred.numpy(), test.times[test_eval_idx], settings.data_dir / cfg.data.sample_submission_file, submission_path)
            logger.info("Submission written to %s (%d hours)", submission_path, len(test_eval_idx))
            predictions |= {"test": test_pred.numpy(), "test_times": test.times[test_eval_idx]}
            # Sanity check for distribution shift (test has no labels): predicted vs training-target statistics.
            for c, v in enumerate(VARIABLES):
                final[f"test_pred/mean_{v}"] = float(test_pred[:, c].mean())
                final[f"test_pred/std_{v}"] = float(test_pred[:, c].std())
                final[f"train_target/mean_{v}"] = float(series.targets[data.train_idx, c].mean())
            tracker.log_dataset("test", test.gfs, None, str(settings.data_dir / cfg.data.test_file), "inference")
            tracker.log_artifact(submission_path, "submission")
        np.savez_compressed(run_dir / PREDICTIONS_FILE, **predictions)

        model_id = None
        if cfg.tracking.log_model and cfg.data.base == "bilinear" and not cfg.data.terrain_features:  # the pyfunc wrapper only rebuilds the standard inputs
            example_idx = _spread(plot_idx, 2)
            example = {
                "gfs": _context_gfs(train, series, example_idx),
                "time": series.time_features[example_idx].numpy(),
            }
            output = predict_indices(model, series, example_idx, decoder, cfg, device).permute(0, 2, 3, 1).numpy()
            model_id = tracker.log_pyfunc_model(
                trainer.best_checkpoint,
                settings.data_dir / cfg.data.static_file,
                example,
                output,
                cfg.tracking.registered_model_name,
            )
        tracker.log_metrics(final, model_id=model_id, dataset=val_dataset)
        tracker.set_tags({"stopped_early": result.stopped_early})
        if cfg.tracking.log_checkpoints:
            tracker.log_artifact(trainer.best_checkpoint, "checkpoints")

        summary = {
            "run_name": run_name,
            "mlflow_run_id": run_id,
            "mlflow_model_id": model_id,
            "run_dir": str(run_dir),
            "mode": "full_data" if full_data else "validation",
            "best_epoch": result.best_epoch,
            "epochs_run": result.epochs_run,
            "stopped_early": result.stopped_early,
            "best_val_skill_score": result.best_score if has_val else None,
            "final": final,
            "baselines": {k: v for k, v in baselines.items() if k.endswith("skill_score")},
            "submission": str(submission_path) if submission_path else None,
            "duration_min": duration_min,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        tracker.log_artifact(run_dir / "summary.json")

    logger.info("Done: %s", json.dumps(summary, indent=2))
    return summary


def run_ensemble(run_dirs: list[Path], settings: RuntimeSettings, output_path: Path | None = None) -> dict[str, Any]:
    """Average the saved predictions of several runs (e.g. seeds) into one submission.

    When every member has validation predictions on the same hours, the ensemble is also scored
    on validation (honest estimate); full-data members only contribute to the test submission.
    """
    configure_logging()
    if len(run_dirs) < 2:
        raise ValueError("An ensemble needs at least two runs")
    cfg = ExperimentConfig.model_validate(yaml.safe_load((run_dirs[0] / "config_resolved.yaml").read_text()))
    members = [dict(np.load(d / PREDICTIONS_FILE, allow_pickle=False)) for d in run_dirs]
    test_times = members[0]["test_times"]
    if any(not np.array_equal(m["test_times"], test_times) for m in members):
        raise ValueError("Members were predicted on different test hours")
    test_mean = np.mean([m["test"] for m in members], axis=0)

    started_at = datetime.now(UTC)
    name = f"ensemble_{len(run_dirs)}x_{started_at:%Y%m%d-%H%M%S}"
    out_dir = settings.artifacts_dir / "runs" / name
    output_path = output_path or out_dir / "submission.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_submission(test_mean, test_times, settings.data_dir / cfg.data.sample_submission_file, output_path)

    metrics: dict[str, float] = {"ensemble/size": len(run_dirs)}
    member_table: dict[str, list[Any]] = {"run": [d.name for d in run_dirs], "val_skill_score": []}
    if all("val" in m for m in members) and all(np.array_equal(m["val_idx"], members[0]["val_idx"]) for m in members):
        train = load_train(settings.data_dir, cfg.data)
        target = torch.from_numpy(to_channels_first(train.wrf[members[0]["val_idx"]]))
        for m in members:
            member_table["val_skill_score"].append(evaluate(torch.from_numpy(m["val"]), target)["skill_score"])
        ensemble_val = evaluate(torch.from_numpy(np.mean([m["val"] for m in members], axis=0)), target)
        metrics |= {f"val/{k}": v for k, v in ensemble_val.items()}
        metrics["val/mean_member_skill_score"] = float(np.mean(member_table["val_skill_score"]))
        logger.info("Ensemble val skill %.4f (members %s)", ensemble_val["skill_score"], member_table["val_skill_score"])
    else:
        member_table["val_skill_score"] = [math.nan] * len(run_dirs)

    tracker = MLflowTracker(settings.tracking_uri, cfg.tracking.experiment_name, settings.artifacts_dir / "mlartifacts")
    with tracker.start_run(name, {"model": "JADNet-ensemble", "members": ",".join(d.name for d in run_dirs)}) as run_id:
        tracker.log_metrics(metrics)
        tracker.log_table(member_table, "tables/members.json")
        tracker.log_artifact(output_path, "submission")
    summary = {"run_name": name, "mlflow_run_id": run_id, "members": [d.name for d in run_dirs], "metrics": metrics, "submission": str(output_path)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Ensemble: %s", json.dumps(summary, indent=2))
    return summary


def run_inference(checkpoint_path: Path, settings: RuntimeSettings, output_path: Path | None = None) -> Path:
    """Re-create the model from a self-contained checkpoint and write a submission for test.npz."""
    configure_logging()
    device = resolve_device(settings.device)
    state = load_checkpoint(checkpoint_path, map_location=device)
    cfg = ExperimentConfig.model_validate(state["config"])
    if cfg.data.base != "bilinear":
        raise NotImplementedError("Checkpoint inference needs the ridge base fitted on train.npz: use the training run's submission")
    settings.require_data_files(cfg.data, include_train=False)
    normalizer = Normalizer.from_dict(state["normalizer"])

    model = build_model(state["in_channels"], len(VARIABLES), cfg.model, state.get("coarse_channels", 0)).to(device)
    model.load_state_dict(state["model"])
    static = load_static(settings.data_dir, cfg.data)
    test = load_test(settings.data_dir, cfg.data)
    test_series = prepare_test_data(test, static, normalizer, cfg.data)
    if test_series.num_input_channels != state["in_channels"]:
        raise ValueError("Checkpoint input channels do not match the prepared test inputs")

    output_path = output_path or checkpoint_path.parent.parent / f"submission_{checkpoint_path.stem}.csv"
    logger.info("Checkpoint %s (epoch %s, metrics %s)", checkpoint_path, state["epoch"], state["metrics"].get("val/skill_score"))
    decoder = ResidualDecoder(normalizer, device, cfg.inference.clip_rh)
    eval_idx = np.flatnonzero(test_series.eval_mask)
    predictions = predict_indices(model, test_series, eval_idx, decoder, cfg, device)
    write_submission(predictions.numpy(), test.times[eval_idx], settings.data_dir / cfg.data.sample_submission_file, output_path)
    logger.info("Submission written to %s (%d hours)", output_path, len(eval_idx))
    return output_path
