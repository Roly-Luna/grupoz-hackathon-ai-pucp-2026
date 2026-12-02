"""Reference baselines: bilinear interpolation of GFS and per-pixel hourly climatology."""

from __future__ import annotations

import numpy as np
import torch


def hourly_climatology(targets: torch.Tensor, hours: np.ndarray) -> torch.Tensor:
    """(24, C, H, W) mean WRF field per UTC hour, computed on the given (training) samples."""
    overall = targets.double().mean(dim=0)
    clim = overall.unsqueeze(0).repeat(24, 1, 1, 1)
    for hour in range(24):
        mask = torch.from_numpy(hours == hour)
        if mask.any():
            clim[hour] = targets[mask].double().mean(dim=0)
    return clim.float()


def climatology_prediction(clim: torch.Tensor, hours: np.ndarray) -> torch.Tensor:
    return clim[torch.from_numpy(hours.astype(np.int64))]
