"""Official Kaggle metric: skill score vs. climatology, from per-variable RMSE over pixels and hours."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from jadnet import VARIABLES

# RMSE of the climatology on the full test set (Kaggle overview). Fixed denominators.
CLIMATOLOGY_RMSE: tuple[float, ...] = (25.360, 2.0652, 2.6776, 2.0876)


def skill_score(rmse: Sequence[float]) -> float:
    """score = 1 - mean_c(RMSE_c / RMSE_clim_c)."""
    return 1.0 - sum(r / c for r, c in zip(rmse, CLIMATOLOGY_RMSE, strict=True)) / len(CLIMATOLOGY_RMSE)


class RMSEAccumulator:
    """Streams squared errors per variable so predictions never need to be stored."""

    def __init__(self, num_variables: int = len(VARIABLES)) -> None:
        self.sum_sq = torch.zeros(num_variables, dtype=torch.float64)
        self.count = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        """prediction / target: (B, C, H, W) in physical units."""
        # Per-batch sum in float32 on device (MPS has no float64), accumulated in float64 on CPU.
        err = (prediction.float() - target.float()).pow(2).sum(dim=(0, 2, 3))
        self.sum_sq += err.cpu().double()
        self.count += prediction.shape[0] * prediction.shape[2] * prediction.shape[3]

    def compute(self) -> dict[str, float]:
        if self.count == 0:
            raise ValueError("No samples accumulated")
        rmse = (self.sum_sq / self.count).sqrt().tolist()
        metrics = {f"rmse_{name}": value for name, value in zip(VARIABLES, rmse, strict=True)}
        metrics |= {f"ratio_{name}": r / c for name, r, c in zip(VARIABLES, rmse, CLIMATOLOGY_RMSE, strict=True)}
        metrics["skill_score"] = skill_score(rmse)
        return metrics


def evaluate(prediction: torch.Tensor, target: torch.Tensor, chunk: int = 256) -> dict[str, float]:
    acc = RMSEAccumulator(prediction.shape[1])
    for start in range(0, prediction.shape[0], chunk):
        acc.update(prediction[start : start + chunk], target[start : start + chunk])
    return acc.compute()
