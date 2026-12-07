"""Conditioning of the U-Net: calendar embedding and encoder of the full GFS domain."""

from __future__ import annotations

import math

import torch
from torch import nn


class TimeEmbedding(nn.Module):
    """Sin/cos encoding of day of year and hour of day followed by a two-layer MLP."""

    def __init__(self, emb_dim: int) -> None:
        """Create the MLP.

        Args:
            emb_dim: Size of the output vector.
        """
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """Embed the calendar position.

        Args:
            time: Shape (B, 2) with [day of year (1-366), hour of day (0-23)] in UTC.

        Returns:
            Embedding, shape (B, emb_dim).
        """
        day_angle = 2 * math.pi * (time[:, 0] - 1) / 365.25
        hour_angle = 2 * math.pi * time[:, 1] / 24
        features = [torch.sin(day_angle), torch.cos(day_angle), torch.sin(hour_angle), torch.cos(hour_angle)]
        return self.mlp(torch.stack(features, dim=1))


class CoarseGFSEncoder(nn.Module):
    """Encode the full 17 x 13 GFS domain into one vector that is added to the time embedding.

    Flattening the pooled map (instead of global pooling) keeps where each synoptic pattern is.
    """

    def __init__(self, in_channels: int, width: int, emb_dim: int, pooled: tuple[int, int] = (5, 4)) -> None:
        """Create the layers.

        Args:
            in_channels: Standardized GFS channels (4 per context hour).
            width: Channels of the convolutions.
            emb_dim: Size of the output vector.
            pooled: Spatial size after pooling (the identity for the 17 x 13 grid: 17x13 -> 9x7 -> 5x4).
        """
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(pooled),
        )
        # Index 1 held the training-time dropout; the identity keeps the parameter names of the checkpoints.
        self.mlp = nn.Sequential(
            nn.Flatten(), nn.Identity(), nn.Linear(width * pooled[0] * pooled[1], emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )

    def forward(self, coarse: torch.Tensor) -> torch.Tensor:
        """Encode the synoptic state.

        Args:
            coarse: Standardized GFS, shape (B, in_channels, 17, 13), row 0 north.

        Returns:
            Vector, shape (B, emb_dim).
        """
        return self.mlp(self.convs(coarse))
