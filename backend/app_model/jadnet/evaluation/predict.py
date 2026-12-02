"""Inference helpers: residual prediction -> physical fields (JADNet Eq. 7-8)."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from jadnet.data.dataset import PreparedSeries
from jadnet.data.preprocessing import Normalizer


class ResidualDecoder:
    """Y_hat = IGFS + (F(x) * sigma_res + mu_res), optionally clipping RH to [0, 100]."""

    def __init__(self, normalizer: Normalizer, device: torch.device, clip_rh: bool) -> None:
        self.mean = torch.tensor(normalizer.residual_mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(normalizer.residual_std, device=device).view(1, -1, 1, 1)
        self.clip_rh = clip_rh

    def __call__(self, output: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        prediction = base + output.float() * self.std + self.mean
        if self.clip_rh:
            prediction[:, 0].clamp_(0.0, 100.0)
        return prediction


def forward_batch(model: nn.Module, batch: dict[str, torch.Tensor], device: torch.device, amp: bool) -> torch.Tensor:
    """Standardized residual prediction for one DownscalingDataset batch."""
    x = batch["x"].to(device, non_blocking=True)
    time_features = batch["time"].to(device, non_blocking=True)
    coarse = batch["coarse"].to(device, non_blocking=True) if "coarse" in batch else None
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        return model(x, time_features, coarse)


@torch.no_grad()
def predict_series(
    model: nn.Module,
    loader: DataLoader,
    series: PreparedSeries,
    decoder: ResidualDecoder,
    device: torch.device,
    amp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (predictions (N, 4, H, W) on CPU, series indices (N,))."""
    model.eval()
    predictions, indices = [], []
    for batch in loader:
        output = forward_batch(model, batch, device, amp)
        base = series.base[batch["index"]].to(device)
        predictions.append(decoder(output, base).cpu())
        indices.append(batch["index"])
    return torch.cat(predictions), torch.cat(indices)
