"""Multivariable loss on standardized residuals (JADNet Eq. 6)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class NormalizedResidualMSE(nn.Module):
    """Weighted mean of per-variable MSEs. Equal weights recover the paper's loss exactly."""

    def __init__(self, variable_weights: Sequence[float]) -> None:
        super().__init__()
        weights = torch.as_tensor(variable_weights, dtype=torch.float32)
        self.register_buffer("weights", weights / weights.sum())

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (scalar loss, per-variable MSE of shape (C,))."""
        per_variable = (prediction.float() - target.float()).pow(2).mean(dim=(0, 2, 3))
        return (per_variable * self.weights).sum(), per_variable.detach()


class SkillScoreLoss(nn.Module):
    """Batch surrogate of the Kaggle metric: mean_c RMSE_c / RMSE_clim_c, in physical units.

    Inputs are standardized residuals, so RMSE_c = sqrt(MSE_c) * sigma_res_c. Unlike the MSE,
    the square root down-weights variables that are already well predicted, as the metric does.
    """

    def __init__(self, residual_std: Sequence[float], climatology_rmse: Sequence[float]) -> None:
        super().__init__()
        scale = torch.as_tensor(residual_std, dtype=torch.float32) / torch.as_tensor(climatology_rmse, dtype=torch.float32)
        self.register_buffer("scale", scale)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        per_variable = (prediction.float() - target.float()).pow(2).mean(dim=(0, 2, 3))
        ratios = (per_variable + 1e-8).sqrt() * self.scale
        return ratios.mean(), per_variable.detach()
