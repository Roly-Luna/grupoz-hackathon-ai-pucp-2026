"""JADNet: residual U-Net with self-attention and FiLM conditioning, as trained for the competition (inference only).

Parameter and buffer names are identical to the training code (``jadnet/models/jadnet.py``), so the exported
state dicts load with ``strict=True``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from service.core.network.blocks import Downsample, ResAttnBlock, ResidualBlock, Upsample
from service.core.network.config import NetworkConfig
from service.core.network.embeddings import CoarseGFSEncoder, TimeEmbedding

WRF_HEIGHT, WRF_WIDTH = 70, 35


class JADNet(nn.Module):
    """Map standardized inputs (B, C_in, 70, 35) to standardized residuals (B, out_channels * slots, 70, 35).

    Inputs are replicate-padded to a multiple of ``2 ** (levels - 1)`` (70 x 35 -> 72 x 40) and the output is
    cropped back.
    """

    def __init__(self, cfg: NetworkConfig) -> None:
        """Build the layers.

        Args:
            cfg: Architecture of the exported network.
        """
        super().__init__()
        channels = [cfg.base_channels * m for m in cfg.channel_mults]
        levels = len(channels)
        emb, groups, heads = cfg.emb_dim, cfg.norm_groups, cfg.attention_heads
        self.pad_multiple = 2 ** (levels - 1)
        self.out_channels, self.slots, self.center = cfg.out_channels, len(cfg.out_offsets), cfg.out_offsets.index(0)

        def block(cin: int, cout: int, level: int) -> ResAttnBlock:
            """Create one block of a level (with attention on the attention levels).

            Args:
                cin: Input channels.
                cout: Output channels.
                level: U-Net level (0 = full resolution).

            Returns:
                The block.
            """
            return ResAttnBlock(cin, cout, emb, groups, level in cfg.attention_levels, heads)

        self.time_embedding = TimeEmbedding(emb)
        if cfg.initial_map:
            self.register_buffer("reinit_coef", torch.zeros(cfg.out_channels, cfg.out_channels + 1, WRF_HEIGHT, WRF_WIDTH))
            self.register_buffer("reinit_start", torch.zeros((), dtype=torch.long))
        else:
            self.reinit_coef = None
        self.coarse_encoder = CoarseGFSEncoder(cfg.coarse_in_channels, cfg.coarse_channels, emb)
        self.pos_embedding = nn.Parameter(torch.zeros(1, cfg.pos_channels, WRF_HEIGHT, WRF_WIDTH)) if cfg.pos_channels else None
        self.stem = nn.Conv2d(cfg.in_channels + cfg.pos_channels, channels[0], 3, padding=1)

        ch = channels[0]
        skip_channels = [ch]
        self.down_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        for level, out_ch in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(cfg.num_res_blocks):
                blocks.append(block(ch, out_ch, level))
                ch = out_ch
                skip_channels.append(ch)
            self.down_blocks.append(blocks)
            if level < levels - 1:
                self.downsamplers.append(Downsample(ch))
                skip_channels.append(ch)

        self.mid_attn = ResAttnBlock(ch, ch, emb, groups, attention=True, heads=heads)
        self.mid_res = ResidualBlock(ch, ch, emb, groups)

        self.up_blocks = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        for level in reversed(range(levels)):
            blocks = nn.ModuleList()
            for _ in range(cfg.num_res_blocks + 1):
                blocks.append(block(ch + skip_channels.pop(), channels[level], level))
                ch = channels[level]
            self.up_blocks.append(blocks)
            if level > 0:
                self.upsamplers.append(Upsample(ch))

        self.head = nn.Sequential(nn.GroupNorm(groups, ch), nn.SiLU(), nn.Conv2d(ch, cfg.out_channels * self.slots, 3, padding=1))
        self.pixel_weight = (
            nn.Parameter(torch.zeros(cfg.out_channels * self.slots, ch, WRF_HEIGHT, WRF_WIDTH)) if cfg.pixel_head else None
        )

    def forward(self, x: torch.Tensor, time: torch.Tensor, coarse: torch.Tensor, all_slots: bool = False) -> torch.Tensor:
        """Predict standardized residuals.

        Args:
            x: Fine inputs, shape (B, in_channels, 70, 35).
            time: Shape (B, 2) with [day of year, hour of day] (UTC).
            coarse: Standardized full-domain GFS, shape (B, coarse_in_channels, 17, 13).
            all_slots: For a multi-hour network, return every predicted hour (slot-major) instead of hour t only.

        Returns:
            Standardized residuals, shape (B, out_channels, 70, 35), or (B, out_channels * slots, 70, 35) with
            ``all_slots``. Rows at 00 UTC carry the closed-form map in the hour-t slot when the network has one.
        """
        height, width = x.shape[-2:]
        current = self._current_inputs(x)
        if self.pos_embedding is not None:
            x = torch.cat([x, self.pos_embedding.to(x.dtype).expand(x.shape[0], -1, -1, -1)], dim=1)
        x = F.pad(x, (0, -width % self.pad_multiple, 0, -height % self.pad_multiple), mode="replicate")
        emb = self.time_embedding(time) + self.coarse_encoder(coarse)
        residual = self._unet(x, emb)
        features = self.head[1](self.head[0](residual))
        out = self.head[2](features)[..., :height, :width]
        if self.pixel_weight is not None:
            out = out + torch.einsum("bchw,ochw->bohw", features[..., :height, :width], self.pixel_weight.to(features.dtype))
        lo, hi = self.center * self.out_channels, (self.center + 1) * self.out_channels
        center = out[:, lo:hi]
        if current is not None:
            center = apply_initial_map(center, current, time, self.reinit_coef)
        if self.slots == 1 or not all_slots:
            return center
        return torch.cat([out[:, :lo], center, out[:, hi:]], dim=1)

    def _current_inputs(self, x: torch.Tensor) -> torch.Tensor | None:
        """Standardized bilinear GFS at the target hour, the predictors of the 00 UTC map.

        Args:
            x: Fine inputs, shape (B, in_channels, 70, 35).

        Returns:
            Shape (B, out_channels, 70, 35), or None when the network has no 00 UTC map.
        """
        if self.reinit_coef is None:
            return None
        start = int(self.reinit_start)
        return x[:, start : start + self.reinit_coef.shape[0]]

    def _unet(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Run stem, encoder, bottleneck and decoder.

        Args:
            x: Padded inputs, shape (B, in_channels + pos_channels, 72, 40).
            emb: Conditioning vectors, shape (B, emb_dim).

        Returns:
            Last decoder feature map, shape (B, base_channels * channel_mults[0], 72, 40).
        """
        h = self.stem(x)
        skips = [h]
        for level, blocks in enumerate(self.down_blocks):
            for blk in blocks:
                h = blk(h, emb)
                skips.append(h)
            if level < len(self.downsamplers):
                h = self.downsamplers[level](h)
                skips.append(h)
        h = self.mid_res(self.mid_attn(h, emb), emb)
        for level, blocks in enumerate(self.up_blocks):
            for blk in blocks:
                h = blk(torch.cat([h, skips.pop()], dim=1), emb)
            if level < len(self.upsamplers):
                h = self.upsamplers[level](h)
        return h


class TowerJADNet(nn.Module):
    """One JADNet trunk per variable group: the trunks share the inputs but no parameters."""

    def __init__(self, cfg: NetworkConfig) -> None:
        """Build one trunk per group of ``cfg.towers``.

        Args:
            cfg: Architecture of the exported network (``towers`` set, single output slot).

        Raises:
            ValueError: If ``cfg.towers`` is not set.
        """
        super().__init__()
        if cfg.towers is None:
            raise ValueError("TowerJADNet needs cfg.towers")
        self.towers = nn.ModuleList(JADNet(cfg.trunk(len(group))) for group in cfg.towers)
        self.register_buffer("channel_order", torch.argsort(torch.tensor([c for group in cfg.towers for c in group])))
        if cfg.initial_map:
            self.register_buffer("reinit_coef", torch.zeros(cfg.out_channels, cfg.out_channels + 1, WRF_HEIGHT, WRF_WIDTH))
            self.register_buffer("reinit_start", torch.zeros((), dtype=torch.long))
        else:
            self.reinit_coef = None

    def forward(self, x: torch.Tensor, time: torch.Tensor, coarse: torch.Tensor, all_slots: bool = False) -> torch.Tensor:
        """Predict standardized residuals with every trunk and restore the variable order.

        Args:
            x: Fine inputs, shape (B, in_channels, 70, 35).
            time: Shape (B, 2) with [day of year, hour of day] (UTC).
            coarse: Standardized full-domain GFS, shape (B, coarse_in_channels, 17, 13).
            all_slots: Accepted for interface compatibility; tower networks predict hour t only.

        Returns:
            Standardized residuals, shape (B, out_channels, 70, 35).
        """
        residual = torch.cat([tower(x, time, coarse) for tower in self.towers], dim=1)[:, self.channel_order]
        if self.reinit_coef is None:
            return residual
        start = int(self.reinit_start)
        return apply_initial_map(residual, x[:, start : start + self.reinit_coef.shape[0]], time, self.reinit_coef)


def apply_initial_map(residual: torch.Tensor, current: torch.Tensor, time: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
    """Replace the 00 UTC rows by the closed-form map of the standardized bilinear GFS at the target hour.

    Args:
        residual: Standardized residuals of the network, shape (B, V, 70, 35).
        current: Standardized bilinear GFS at the target hour, shape (B, V, 70, 35).
        time: Shape (B, 2) with [day of year, hour of day].
        coef: Per-pixel map [bias, one coefficient per variable], shape (V, V + 1, 70, 35).

    Returns:
        The residuals with rows at hour 0 replaced, shape (B, V, 70, 35).
    """
    initial = coef[:, 0] + (coef[:, 1:] * current.float().unsqueeze(1)).sum(2)
    return torch.where((time[:, 1] == 0).view(-1, 1, 1, 1), initial.to(residual.dtype), residual)


def build_network(cfg: NetworkConfig) -> JADNet | TowerJADNet:
    """Create the network described by an exported configuration (weights still at their initial values).

    Args:
        cfg: Architecture of the exported network.

    Returns:
        A ``TowerJADNet`` when ``cfg.towers`` is set, else a ``JADNet``.
    """
    return TowerJADNet(cfg) if cfg.towers else JADNet(cfg)
