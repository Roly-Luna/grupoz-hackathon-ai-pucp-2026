from __future__ import annotations

import math

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from src.config import OptimizerConfig, SchedulerConfig


def build_optimizer(
    model: nn.Module,
    cfg: OptimizerConfig,
) -> torch.optim.Optimizer:
    """AdamW (or Adam) over every parameter of the model.

    Args:
        model: The model.
        cfg: Optimizer config.

    Returns:
        The optimizer.
    """
    optimizer_cls = torch.optim.AdamW if cfg.name == "adamw" else torch.optim.Adam
    return optimizer_cls(model.parameters(), lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)


def lr_factor(
    step: int,
    cfg: SchedulerConfig,
    warmup_steps: int,
    total_steps: int,
) -> float:
    """Multiplier of the base learning rate at one optimizer step.

    Args:
        step: Optimizer step (0-based).
        cfg: Scheduler config.
        warmup_steps: Linear warm-up length.
        total_steps: Schedule length.

    Returns:
        The factor.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if cfg.name == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: SchedulerConfig,
    steps_per_epoch: int,
    epochs: int,
) -> LambdaLR:
    """Per-optimizer-step schedule: linear warm-up, then cosine decay (or constant).

    Warm-up is capped at 10% of the run so that very short runs still reach the target learning rate.

    Args:
        optimizer: The optimizer.
        cfg: Scheduler config.
        steps_per_epoch: Optimizer steps per epoch.
        epochs: Schedule length in epochs (``schedule_epochs`` or ``epochs``).

    Returns:
        The scheduler.
    """
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = min(int(cfg.warmup_epochs * steps_per_epoch), total_steps // 10)

    def factor(
        step: int,
    ) -> float:
        """LambdaLR callback.

        Args:
            step: Optimizer step.

        Returns:
            The factor.
        """
        return lr_factor(step, cfg, warmup_steps, total_steps)

    return LambdaLR(optimizer, factor)
