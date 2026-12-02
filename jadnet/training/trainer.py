"""Training loop: AMP, gradient accumulation, EMA weights, official-metric evaluation on train and val, early stopping."""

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

from jadnet import VARIABLES
from jadnet.config import TrainingConfig
from jadnet.data.dataset import PreparedSeries
from jadnet.evaluation.metrics import RMSEAccumulator
from jadnet.evaluation.predict import ResidualDecoder, forward_batch
from jadnet.training.checkpoint import save_checkpoint
from jadnet.training.early_stopping import EarlyStopping

logger = logging.getLogger(__name__)

MetricsLogger = Callable[[dict[str, float], int], None]
EpochCallback = Callable[[list[dict[str, float]]], None]


@dataclass
class FitResult:
    best_epoch: int
    best_score: float
    epochs_run: int
    stopped_early: bool
    history: list[dict[str, float]] = field(default_factory=list)


class ModelEMA:
    """Exponential moving average of the weights, with the usual warm-up (decay grows with the step count)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.updates = 0
        self.module = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for ema_param, param in zip(self.module.parameters(), model.parameters(), strict=True):
            ema_param.lerp_(param.detach(), 1 - decay)
        for ema_buffer, buffer in zip(self.module.buffers(), model.buffers(), strict=True):
            ema_buffer.copy_(buffer)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        decoder: ResidualDecoder,
        series: PreparedSeries,
        cfg: TrainingConfig,
        early_stopping: EarlyStopping,
        device: torch.device,
        checkpoint_dir: Path,
        checkpoint_extra: dict[str, Any],
        log_metrics: MetricsLogger | None = None,
        on_epoch_end: EpochCallback | None = None,
        step_log_interval: int = 0,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.decoder = decoder
        self.series = series
        self.cfg = cfg
        self.early_stopping = early_stopping
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_extra = checkpoint_extra
        self.log_metrics = log_metrics or (lambda metrics, step: None)
        self.on_epoch_end = on_epoch_end or (lambda history: None)
        self.step_log_interval = step_log_interval
        self.use_amp = cfg.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.eval_mask = torch.from_numpy(series.eval_mask)
        self.ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay else None
        self.global_step = 0

    @property
    def eval_model(self) -> nn.Module:
        """Weights used for evaluation, checkpoints and inference (EMA when enabled)."""
        return self.ema.module if self.ema else self.model

    @property
    def best_checkpoint(self) -> Path:
        return self.checkpoint_dir / "best.pt"

    @property
    def last_checkpoint(self) -> Path:
        return self.checkpoint_dir / "last.pt"

    def train_epoch(self, loader: DataLoader) -> dict[str, float]:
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
                    self.log_metrics(
                        {"step/train_loss": loss.item(), "step/lr": self.optimizer.param_groups[0]["lr"]},
                        self.global_step,
                    )
            total += loss.item()
            per_var += loss_per_var.cpu()
            n_batches += 1
        metrics = {"train/loss": total / n_batches}
        metrics |= {f"train/mse_{v}": float(x) for v, x in zip(VARIABLES, per_var / n_batches, strict=True)}
        return metrics

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, prefix: str) -> dict[str, float]:
        """Loss on every hour of the loader; official skill score / RMSE on the evaluated hours only.

        Always runs the evaluation weights in eval mode (no dropout), so train and val numbers are comparable.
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

    def validate(self, loader: DataLoader) -> dict[str, float]:
        return self.evaluate(loader, "val")

    def _checkpoint_state(self, epoch: int, metrics: dict[str, float]) -> dict[str, Any]:
        """Self-contained inference checkpoint (evaluation weights + config + normalizer)."""
        return {
            "model": self.eval_model.state_dict(),
            "epoch": epoch,
            "best_score": self.early_stopping.best,
            "metrics": metrics,
            "ema_decay": self.cfg.ema_decay,
            **self.checkpoint_extra,
        }

    def fit(
        self, train_loader: DataLoader, val_loader: DataLoader | None, epochs: int, train_eval_loader: DataLoader | None = None
    ) -> FitResult:
        """Without `val_loader` (full-data fit) every epoch runs, and best.pt is the last epoch."""
        history: list[dict[str, float]] = []
        best_epoch = 0
        epoch = 0
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            metrics: dict[str, float] = {"epoch": epoch, **self.train_epoch(train_loader)}
            metrics["lr"] = self.optimizer.param_groups[0]["lr"]
            if train_eval_loader is not None:
                metrics |= self.evaluate(train_eval_loader, "train")
            if val_loader is not None:
                metrics |= self.validate(val_loader)
                for key in ("train/loss", "val/loss", "val/skill_score"):
                    if not math.isfinite(metrics[key]):
                        raise FloatingPointError(f"epoch {epoch}: {key}={metrics[key]}")
                improved = self.early_stopping.step(metrics["val/skill_score"])
                if self.cfg.fixed_epochs:
                    improved = True
            else:
                improved = True
            metrics["epoch_time_s"] = time.perf_counter() - start

            state = self._checkpoint_state(epoch, metrics)
            save_checkpoint(self.last_checkpoint, state)
            if improved:
                best_epoch = epoch
                save_checkpoint(self.best_checkpoint, state)
            if val_loader is not None:
                metrics["best/skill_score"] = self.early_stopping.best
                metrics["generalization_gap"] = metrics.get("train/skill_score", math.nan) - metrics["val/skill_score"]
            history.append(metrics)
            self.log_metrics({k: v for k, v in metrics.items() if not math.isnan(v)}, epoch)
            self.on_epoch_end(history)

            if val_loader is None:  # full-data fit: there is no validation set, so nothing to report for it
                logger.info(
                    "epoch %3d/%d | loss %.4f | train skill %.4f | no validation (full-data fit) | %.1fs",
                    epoch, epochs, metrics["train/loss"], metrics.get("train/skill_score", math.nan), metrics["epoch_time_s"],
                )
                continue
            logger.info(
                "epoch %3d | loss %.4f | train skill %.4f | val loss %.4f skill %.4f (best %.4f @%d) | "
                "val RMSE RH %.3f T %.3f U %.3f V %.3f | %.1fs%s",
                epoch, metrics["train/loss"], metrics.get("train/skill_score", math.nan),
                metrics["val/loss"], metrics["val/skill_score"],
                self.early_stopping.best, best_epoch,
                metrics["val/rmse_RH"], metrics["val/rmse_T"],
                metrics["val/rmse_U"], metrics["val/rmse_V"],
                metrics["epoch_time_s"], "  *" if improved else "",
            )
            if self.early_stopping.should_stop and not self.cfg.fixed_epochs:
                logger.info("Early stopping: %d epochs without improvement", self.early_stopping.patience)
                break

        if val_loader is None:
            best_score = history[-1].get("train/skill_score", math.nan)
        elif self.cfg.fixed_epochs:
            best_score = history[-1]["val/skill_score"]
        else:
            best_score = float(self.early_stopping.best)
        return FitResult(
            best_epoch=best_epoch,
            best_score=best_score,
            epochs_run=epoch,
            stopped_early=val_loader is not None and self.early_stopping.should_stop and not self.cfg.fixed_epochs,
            history=history,
        )
