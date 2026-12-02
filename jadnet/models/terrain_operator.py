"""Fixed-domain, low-rank GFS-to-WRF operator. No pretrained weights or external maps."""

import math

import torch
from torch import nn

from jadnet.config import ModelConfig
from jadnet.models.embeddings import CoarseGFSEncoder, TimeEmbedding


class TerrainOperator(nn.Module):
    """Combine synoptic and locally interpolated weather coefficients with terrain basis maps."""

    def __init__(self, in_channels: int, out_channels: int, cfg: ModelConfig, coarse_channels: int):
        super().__init__()
        if not coarse_channels or in_channels != coarse_channels + 3:
            raise ValueError("terrain_operator requires full GFS and DEM/lat/lon")
        self.rank = 24
        self.nvar = out_channels
        size = out_channels * self.rank
        self.weather = CoarseGFSEncoder(coarse_channels, 32, 128, cfg.dropout)
        self.clock = TimeEmbedding(128, cfg.use_doy, cfg.use_hod)
        self.global_coeff = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Dropout(cfg.dropout), nn.Linear(128, size))
        self.local_coeff = nn.Sequential(nn.Conv2d(coarse_channels, 32, 1), nn.SiLU(), nn.Conv2d(32, size, 1))
        self.terrain = nn.Sequential(nn.Conv2d(3, 32, 5, padding=2, padding_mode="replicate"), nn.SiLU(),
                                     nn.Conv2d(32, 32, 3, padding=1, padding_mode="replicate"), nn.SiLU(), nn.Conv2d(32, size, 1))
        # Unresolved site effects on the fixed WRF grid; trainable, not a second forecast.
        self.site = nn.Parameter(torch.zeros(size, 70, 35))
        self.register_buffer("hourly_prior", torch.zeros(24, out_channels, 70, 35) if cfg.hourly_residual_prior else None)

    def forward(self, x: torch.Tensor, time: torch.Tensor, coarse: torch.Tensor | None = None) -> torch.Tensor:
        if coarse is None:
            raise ValueError("missing full-domain GFS")
        b = x.shape[0]
        coeff = self.global_coeff(torch.cat((self.weather(coarse), self.clock(time)), dim=1))
        coeff = coeff[:, :, None, None] + self.local_coeff(x[:, :-3])
        basis = self.terrain(x[:, -3:]) + self.site
        field = (coeff * basis).reshape(b, self.nvar, self.rank, 70, 35).sum(2) / math.sqrt(self.rank)
        return field if self.hourly_prior is None else field + self.hourly_prior[time[:, 1].long()]