from __future__ import annotations

import copy
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from src import VARIABLES
from src.config import TrainingConfig
from src.data.dataset import PreparedSeries
from src.evaluation.metrics import RMSEAccumulator
from src.evaluation.predict import ResidualDecoder, forward_batch
from src.reproducibility import restore_rng, rng_snapshot
from src.training.checkpoint import save_checkpoint

logger = logging.getLogger(__name__)

EpochCallback = Callable[[list[dict[str, float]], list[dict[str, float]]], None]
BEST_CHECKPOINT = "best.pt"
RESUME_CHECKPOINT = "resume.pt"


@dataclass
class FitResult:
    """Outcome of :meth:`Trainer.fit`.

    Attributes:
        best_epoch: Last epoch (full-data fits keep the last weights).
        best_score: Training skill score of the last epoch (NaN without a train-eval loader).
        epochs_run: Number of epochs completed.
        history: Per-epoch metrics.
    """

    best_epoch: int
    best_score: float
    epochs_run: int
    history: list[dict[str, float]] = field(default_factory=list)


class ModelEMA:
    """Exponential moving average of the weights, with the usual warm-up (decay grows with the step count)."""

    def __init__(
        self,
        model: nn.Module,
        decay: float,
    ) -> None:
        """Copy the model.

        Args:
            model: The trained model.
            decay: Maximum decay.
        """
        self.decay = decay
        self.updates = 0
        self.module = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(
        self,
        model: nn.Module,
    ) -> None:
        """Move the average towards the current weights; buffers are copied.

        Args:
            model: The trained model.
        """
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for ema_param, param in zip(self.module.parameters(), model.parameters(), strict=True):
            ema_param.lerp_(param.detach(), 1 - decay)
        for ema_buffer, buffer in zip(self.module.buffers(), model.buffers(), strict=True):
            ema_buffer.copy_(buffer)


class Trainer:
    """Runs the epochs of a full-data fit and writes the per-epoch checkpoints."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        decoder: ResidualDecoder,
        series: PreparedSeries,
        cfg: TrainingConfig,
        device: torch.device,
        checkpoint_dir: Path,
        checkpoint_extra: dict[str, Any],
        on_epoch_end: EpochCallback | None = None,
        step_log_interval: int = 0,
    ) -> None:
        """Set up AMP, the EMA copy and the evaluation mask.

        Args:
            model: The network (already on ``device``).
            loss_fn: Training loss.
            optimizer: Optimizer.
            scheduler: Per-step learning-rate scheduler.
            decoder: Residual decoder (for the official metric).
            series: Training series (bases and targets for the metric).
            cfg: Training config.
            device: Device.
            checkpoint_dir: ``checkpoints/`` folder of the run.
            checkpoint_extra: Extra entries of ``best.pt`` (config, normalizer, channels, run name).
            on_epoch_end: Called with (history, step log) after every epoch (writes logs and plots).
            step_log_interval: Record the training loss every N optimizer steps (0 disables).
        """
        self.model = model
        self.loss_fn = loss_fn.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.decoder = decoder
        self.series = series
        self.cfg = cfg
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_extra = checkpoint_extra
        self.on_epoch_end = on_epoch_end or (lambda history, steps: None)
        self.step_log_interval = step_log_interval
        self.use_amp = cfg.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.eval_mask = torch.from_numpy(series.eval_mask)
        self.ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay else None
        self.global_step = 0
        self.step_log: list[dict[str, float]] = []

    @property
    def eval_model(self) -> nn.Module:
        """Weights used for evaluation, checkpoints and inference (EMA when enabled)."""
        return self.ema.module if self.ema else self.model

    @property
    def best_checkpoint(self) -> Path:
        """``checkpoints/best.pt``: EMA weights + metadata of the last epoch (the inference checkpoint)."""
        return self.checkpoint_dir / BEST_CHECKPOINT

    @property
    def resume_checkpoint(self) -> Path:
        """``checkpoints/resume.pt``: the full training state after the last completed epoch."""
        return self.checkpoint_dir / RESUME_CHECKPOINT

    def train_epoch(
        self,
        loader: DataLoader,
    ) -> dict[str, float]:
        """One pass over the training loader.

        Args:
            loader: Training loader.

        Returns:
            ``train/loss`` and ``train/mse_<v>`` averaged over batches.
        """
        self.model.train()
        accum = self.cfg.grad_accum_steps
        total, per_var, n_batches = 0.0, torch.zeros(len(VARIABLES)), 0
        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            output = forward_batch(self.model, batch, self.device, self.use_amp)
            loss, loss_per_var = self.loss_fn(output, batch["y"].to(self.device, non_blocking=True))
            self.scaler.scale(loss / accum).backward()
            if step % accum == 0 or step == len(loader):
                if self.cfg.grad_clip_norm:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                if self.ema:
                    self.ema.update(self.model)
                self.global_step += 1
                if self.step_log_interval and self.global_step % self.step_log_interval == 0:
                    self.step_log.append(
                        {"step": self.global_step, "loss": loss.item(), "lr": self.optimizer.param_groups[0]["lr"]}
                    )
            total += loss.item()
            per_var += loss_per_var.cpu()
            n_batches += 1
        metrics = {"train/loss": total / n_batches}
        metrics |= {f"train/mse_{v}": float(x) for v, x in zip(VARIABLES, per_var / n_batches, strict=True)}
        return metrics

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        prefix: str,
    ) -> dict[str, float]:
        """Loss on every hour of the loader; official skill score / RMSE on the scored hours only.

        Always runs the evaluation weights in eval mode (no dropout); it does not touch any RNG.

        Args:
            loader: Evaluation loader (no mixup).
            prefix: Metric prefix (``train``).

        Returns:
            ``<prefix>/eval_loss``, ``<prefix>/rmse_<v>``, ``<prefix>/ratio_<v>`` and ``<prefix>/skill_score``.
        """
        model = self.eval_model
        model.eval()
        total, n_batches = 0.0, 0
        rmse = RMSEAccumulator()
        for batch in loader:
            output = forward_batch(model, batch, self.device, self.use_amp)
            loss, _ = self.loss_fn(output, batch["y"].to(self.device, non_blocking=True))
            total += loss.item()
            n_batches += 1
            mask = self.eval_mask[batch["index"]]
            if mask.any():
                index = batch["index"][mask]
                base = self.series.base[index].to(self.device)
                prediction = self.decoder(output[mask.to(self.device)], base)
                rmse.update(prediction, self.series.targets[index].to(self.device))
        metrics = {f"{prefix}/eval_loss" if prefix == "train" else f"{prefix}/loss": total / n_batches}
        metrics |= {f"{prefix}/{k}": v for k, v in rmse.compute().items()}
        return metrics

    def _checkpoint_state(
        self,
        epoch: int,
        metrics: dict[str, float],
    ) -> dict[str, Any]:
        """Self-contained inference checkpoint, same keys as the original ``best.pt``.

        Args:
            epoch: Completed epoch.
            metrics: Metrics of the epoch.

        Returns:
            The checkpoint dict.
        """
        return {
            "model": self.eval_model.state_dict(),
            "epoch": epoch,
            "best_score": None,  # early-stopping best of the original; always None in full-data fits
            "metrics": metrics,
            "ema_decay": self.cfg.ema_decay,
            **self.checkpoint_extra,
        }

    def _resume_state(
        self,
        epoch: int,
        history: list[dict[str, float]],
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        """Everything needed to continue training exactly after ``epoch``.

        Args:
            epoch: Completed epoch.
            history: Per-epoch metrics so far.
            extra: Caller data (config, run name, elapsed time ...).

        Returns:
            The resume dict.
        """
        return {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "ema": None if self.ema is None else {"module": self.ema.module.state_dict(), "updates": self.ema.updates},
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "loss_fn": self.loss_fn.state_dict(),
            "global_step": self.global_step,
            "history": history,
            "step_log": self.step_log,
            "rng": rng_snapshot(),
            **extra,
        }

    def load_resume_state(
        self,
        state: dict[str, Any],
    ) -> tuple[int, list[dict[str, float]]]:
        """Restore the training state saved by :meth:`_resume_state` (RNG states are restored by :meth:`fit`).

        Args:
            state: The loaded resume dict.

        Returns:
            (completed epochs, history).
        """
        self.model.load_state_dict(state["model"])
        if self.ema is not None:
            self.ema.module.load_state_dict(state["ema"]["module"])
            self.ema.updates = state["ema"]["updates"]
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.loss_fn.load_state_dict(state["loss_fn"])
        self.global_step = state["global_step"]
        self.step_log = list(state["step_log"])
        return state["epoch"], list(state["history"])

    @staticmethod
    def fast_forward(
        loader: DataLoader,
        epochs: int,
    ) -> None:
        """Iterate the training loader ``epochs`` times without training.

        With persistent workers the shuffling generator and the workers' RNG (mixup partners and lambdas) continue
        across epochs and cannot be saved; replaying the completed epochs puts them in the exact state of an
        uninterrupted run.

        Args:
            loader: The training loader (fresh, created exactly as in the uninterrupted run).
            epochs: Completed epochs to replay.
        """
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            for _ in loader:
                pass
            logger.info("resume: replayed the data order of epoch %d (%.1fs)", epoch, time.perf_counter() - start)

    def fit(
        self,
        train_loader: DataLoader,
        epochs: int,
        train_eval_loader: DataLoader | None = None,
        resume: dict[str, Any] | None = None,
        resume_extra: Callable[[], dict[str, Any]] | None = None,
    ) -> FitResult:
        """Train for ``epochs`` epochs; ``resume.pt`` is written after every epoch, ``best.pt`` after the last one.

        Args:
            train_loader: Training loader (shuffled, mixup).
            epochs: Total epochs.
            train_eval_loader: Fixed training hours evaluated with the official metric.
            resume: Loaded ``resume.pt`` to continue from (None = fresh start).
            resume_extra: Returns extra entries stored in ``resume.pt`` (config, run name, elapsed time).

        Returns:
            The fit result.
        """
        history: list[dict[str, float]] = []
        first = 1
        if resume is not None:
            done, history = self.load_resume_state(resume)
            self.fast_forward(train_loader, done)
            restore_rng(resume["rng"])
            first = done + 1
            logger.info("resume: continuing at epoch %d of %d", first, epochs)
        epoch = first - 1
        for epoch in range(first, epochs + 1):
            start = time.perf_counter()
            metrics: dict[str, float] = {"epoch": epoch, **self.train_epoch(train_loader)}
            metrics["lr"] = self.optimizer.param_groups[0]["lr"]
            if train_eval_loader is not None:
                metrics |= self.evaluate(train_eval_loader, "train")
            metrics["epoch_time_s"] = time.perf_counter() - start

            if epoch == epochs:  # written before resume.pt, so a finished resume.pt implies a complete best.pt
                save_checkpoint(self.best_checkpoint, self._checkpoint_state(epoch, metrics))
            history.append(metrics)
            save_checkpoint(
                self.resume_checkpoint, self._resume_state(epoch, history, resume_extra() if resume_extra else {})
            )
            self.on_epoch_end(history, self.step_log)
            logger.info(
                "epoch %3d/%d | loss %.4f | train skill %.4f | lr %.3g | %.1fs (checkpoint saved)",
                epoch,
                epochs,
                metrics["train/loss"],
                metrics.get("train/skill_score", math.nan),
                metrics["lr"],
                metrics["epoch_time_s"],
            )
        best_score = history[-1].get("train/skill_score", math.nan) if history else math.nan
        return FitResult(best_epoch=epoch, best_score=best_score, epochs_run=epoch, history=history)
