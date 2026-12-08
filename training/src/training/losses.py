from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def per_variable_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    n_variables: int,
) -> torch.Tensor:
    """(n_variables,) MSE; channels may hold several hour slots per variable (slot-major order), pooled together.

    Args:
        prediction: (B, C, H, W) standardized residuals.
        target: (B, C, H, W) standardized residuals.
        n_variables: Number of variables (4).

    Returns:
        (n_variables,) mean squared errors.
    """
    squared = (prediction.float() - target.float()).pow(2)
    return squared.mean(dim=(0, 2, 3)).view(-1, n_variables).mean(0)


class SkillScoreLoss(nn.Module):
    """Batch surrogate of the Kaggle metric: mean_c RMSE_c / RMSE_clim_c, in physical units.

    Inputs are standardized residuals, so RMSE_c = sqrt(MSE_c) * sigma_res_c. Unlike the MSE,
    the square root down-weights variables that are already well predicted, as the metric does.
    """

    def __init__(
        self,
        residual_std: Sequence[float],
        climatology_rmse: Sequence[float],
    ) -> None:
        """Store the per-variable scale sigma_res / RMSE_clim.

        Args:
            residual_std: Residual standard deviation per variable.
            climatology_rmse: Metric denominators per variable.
        """
        super().__init__()
        scale = torch.as_tensor(residual_std, dtype=torch.float32) / torch.as_tensor(
            climatology_rmse, dtype=torch.float32
        )
        self.register_buffer("scale", scale)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the loss.

        Args:
            prediction: Network output.
            target: Standardized residual target.

        Returns:
            (scalar loss, per-variable MSE of shape (C,)).
        """
        per_variable = per_variable_mse(prediction, target, len(self.scale))
        ratios = (per_variable + 1e-8).sqrt() * self.scale
        return ratios.mean(), per_variable.detach()


class GlobalSkillLoss(nn.Module):
    """Kaggle metric with the RMSE taken over the whole stream of batches instead of per batch.

    d sqrt(MSE_global) = d MSE_batch / (2 sqrt(MSE_global)): each batch contributes its MSE, weighted by a running
    (exponential) estimate of the global RMSE per variable. Hard hours keep their full weight, as in the metric.
    The reported value is the running estimate of mean_c RMSE_c / RMSE_clim_c. The running statistics are buffers,
    so they are saved and restored with the training state on resume.
    """

    def __init__(
        self,
        residual_std: Sequence[float],
        climatology_rmse: Sequence[float],
        momentum: float = 0.98,
    ) -> None:
        """Store the scale and start the running statistics at zero.

        Args:
            residual_std: Residual standard deviation per variable.
            climatology_rmse: Metric denominators per variable.
            momentum: Decay of the running MSE.
        """
        super().__init__()
        scale = torch.as_tensor(residual_std, dtype=torch.float32) / torch.as_tensor(
            climatology_rmse, dtype=torch.float32
        )
        self.register_buffer("scale", scale)
        self.register_buffer("running_mse", torch.zeros(len(scale)))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))
        self.momentum = momentum

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the loss (training batches update the running MSE; evaluation leaves it untouched).

        Args:
            prediction: Network output.
            target: Standardized residual target.

        Returns:
            (scalar loss, per-variable MSE of shape (C,)).
        """
        per_variable = per_variable_mse(prediction, target, len(self.scale))
        if not prediction.requires_grad:  # evaluation: plain per-batch surrogate, running statistics untouched
            return ((per_variable + 1e-8).sqrt() * self.scale).mean(), per_variable.detach()
        with torch.no_grad():
            self.steps += 1
            momentum = min(self.momentum, 1 - 1 / float(self.steps))  # plain average during warm-up
            self.running_mse.mul_(momentum).add_(per_variable.detach(), alpha=1 - momentum)
            rmse = (self.running_mse + 1e-8).sqrt()
        ratios = (rmse + (per_variable - per_variable.detach()) / (2 * rmse)) * self.scale
        return ratios.mean(), per_variable.detach()


def build_loss(
    name: str,
    residual_std: Sequence[float],
    climatology_rmse: Sequence[float],
) -> nn.Module:
    """Loss of a member config.

    Args:
        name: ``skill`` or ``gskill``.
        residual_std: Residual standard deviation per variable.
        climatology_rmse: Metric denominators per variable.

    Returns:
        The loss module.

    Raises:
        ValueError: For any other loss name.
    """
    if name == "skill":
        return SkillScoreLoss(residual_std, climatology_rmse)
    if name == "gskill":
        return GlobalSkillLoss(residual_std, climatology_rmse)
    raise ValueError(f"Loss '{name}' is not ported (only 'skill' and 'gskill')")
