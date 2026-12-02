"""Early stopping on a metric to maximize (validation skill score)."""

from __future__ import annotations


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best: float | None = None
        self.epochs_without_improvement = 0

    def step(self, value: float) -> bool:
        """Register a new value; returns True when it is a real improvement."""
        if self.best is None or value > self.best + self.min_delta:
            self.best = value
            self.epochs_without_improvement = 0
            return True
        self.epochs_without_improvement += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience
