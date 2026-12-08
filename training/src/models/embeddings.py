from __future__ import annotations

import math

import torch
from torch import nn


class TimeEmbedding(nn.Module):
    """Cyclic (sin/cos) encoding of day-of-year and hour-of-day followed by a learnable MLP.

    The sin/cos step keeps 23 h -> 0 h and 31 Dec -> 1 Jan continuous; the MLP is the
    learnable projection phi of the paper. With both flags disabled the embedding is zero.
    """

    def __init__(
        self,
        emb_dim: int,
        use_doy: bool = True,
        use_hod: bool = True,
    ) -> None:
        """Create the MLP.

        Args:
            emb_dim: Embedding size.
            use_doy: Encode the day of year.
            use_hod: Encode the hour of day.
        """
        super().__init__()
        self.emb_dim = emb_dim
        self.use_doy = use_doy
        self.use_hod = use_hod
        n_features = 2 * (int(use_doy) + int(use_hod))
        self.mlp = (
            nn.Sequential(nn.Linear(n_features, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
            if n_features
            else None
        )

    def forward(
        self,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """Embed the time features.

        Args:
            time: (B, 2) with [day_of_year, hour_of_day].

        Returns:
            (B, emb_dim) embedding.
        """
        if self.mlp is None:
            return time.new_zeros(time.shape[0], self.emb_dim)
        features = []
        if self.use_doy:
            angle = 2 * math.pi * (time[:, 0] - 1) / 365.25
            features += [torch.sin(angle), torch.cos(angle)]
        if self.use_hod:
            angle = 2 * math.pi * time[:, 1] / 24
            features += [torch.sin(angle), torch.cos(angle)]
        return self.mlp(torch.stack(features, dim=1))


class CoarseGFSEncoder(nn.Module):
    """Encodes the full 17x13 GFS domain (synoptic state around the WRF domain) into a vector.

    The vector is added to the time embedding, so every FiLM layer of the U-Net is conditioned
    on the large-scale flow (coast, Amazon margin) that the bilinear crop to the WRF domain drops.
    Flattening (instead of global pooling) keeps *where* each pattern is.
    """

    def __init__(
        self,
        in_channels: int,
        width: int,
        emb_dim: int,
        dropout: float,
        pooled: tuple[int, int] = (5, 4),
    ) -> None:
        """Create the layers.

        Args:
            in_channels: Input channels (k * 4).
            width: Convolution width.
            emb_dim: Output vector size.
            dropout: Dropout before the MLP.
            pooled: Spatial size after pooling (identity for the 17x13 grid: 17x13 -> 9x7 -> 5x4).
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
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * pooled[0] * pooled[1], emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(
        self,
        coarse: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the GFS domain.

        Args:
            coarse: (B, k*4, 17, 13) standardized GFS.

        Returns:
            (B, emb_dim) vector.
        """
        return self.mlp(self.convs(coarse))
