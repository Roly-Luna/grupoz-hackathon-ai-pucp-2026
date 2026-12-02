"""JADNet: residual U-Net with self-attention and FiLM temporal conditioning (Cui et al., 2026)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from jadnet.config import ModelConfig
from jadnet.models.blocks import Downsample, ResAttnBlock, ResidualBlock, Upsample, zero_init
from jadnet.models.embeddings import CoarseGFSEncoder, TimeEmbedding


class JADNet(nn.Module):
    """Maps standardized [IGFS, static] fields (B, C_in, H, W) to standardized residuals (B, C_out, H, W).

    H, W need not be powers of two: inputs are replicate-padded to a multiple of
    2**(levels-1) and the output is cropped back (70x35 -> 72x40 -> 70x35).
    """

    def __init__(self, in_channels: int, out_channels: int, cfg: ModelConfig, coarse_channels: int = 0) -> None:
        super().__init__()
        channels = [cfg.base_channels * m for m in cfg.channel_mults]
        levels = len(channels)
        self.pad_multiple = 2 ** (levels - 1)
        groups, dropout, heads, emb = cfg.norm_groups, cfg.dropout, cfg.attention_heads, cfg.emb_dim

        def block(cin: int, cout: int, level: int) -> ResAttnBlock:
            return ResAttnBlock(cin, cout, emb, groups, dropout, level in cfg.attention_levels, heads)

        self.time_embedding = TimeEmbedding(emb, cfg.use_doy, cfg.use_hod)
        # Fitted on training hours only, in standardized residual units, on the fixed WRF domain.
        self.register_buffer("hourly_prior", torch.zeros(24, out_channels, 70, 35) if cfg.hourly_residual_prior else None)
        # [bias, coefficient per current-hour GFS variable] of the 00 UTC map, in standardized units; set by the pipeline.
        self.register_buffer("reinit_coef", torch.zeros(out_channels, out_channels + 1, 70, 35) if cfg.reinit_linear else None)
        self.register_buffer("reinit_start", torch.zeros((), dtype=torch.long) if cfg.reinit_linear else None)
        self.coarse_encoder = (
            CoarseGFSEncoder(coarse_channels, cfg.coarse_channels, emb, dropout) if coarse_channels else None
        )
        self.stem = nn.Conv2d(in_channels, channels[0], 3, padding=1)

        # Encoder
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

        # Bottleneck
        self.mid_attn = ResAttnBlock(ch, ch, emb, groups, dropout, attention=True, heads=heads)
        self.mid_res = ResidualBlock(ch, ch, emb, groups, dropout)

        # Decoder (mirrors the encoder, concatenating skip connections)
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

        self.head = nn.Sequential(
            nn.GroupNorm(groups, ch), nn.SiLU(), zero_init(nn.Conv2d(ch, out_channels, 3, padding=1))
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming-uniform convolutions (as in the paper); zero-initialized layers are kept at zero."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d) and module.weight.abs().sum() > 0:
                nn.init.kaiming_uniform_(module.weight, nonlinearity="linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self, x: torch.Tensor, time: torch.Tensor, coarse: torch.Tensor | None = None, extra_emb: torch.Tensor | None = None
    ) -> torch.Tensor:
        height, width = x.shape[-2:]
        current = None
        if self.reinit_coef is not None:  # standardized bilinear GFS at the target hour, before padding
            start = int(self.reinit_start)
            current = x[:, start : start + self.reinit_coef.shape[0]]
        pad_h = -height % self.pad_multiple
        pad_w = -width % self.pad_multiple
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        emb = self.time_embedding(time)
        if extra_emb is not None:  # e.g. diffusion noise level (CorrDiff step 2)
            emb = emb + extra_emb
        if self.coarse_encoder is not None:
            if coarse is None:
                raise ValueError("This model was built with the full-domain GFS encoder: pass `coarse`")
            emb = emb + self.coarse_encoder(coarse)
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

        residual = self.head(h)[..., :height, :width]
        if self.hourly_prior is not None:
            residual = residual + self.hourly_prior[time[:, 1].long()]
        if current is not None:
            initial = self.reinit_coef[:, 0] + (self.reinit_coef[:, 1:] * current.float().unsqueeze(1)).sum(2)
            residual = torch.where((time[:, 1] == 0).view(-1, 1, 1, 1), initial.to(residual.dtype), residual)
        return residual


def build_model(in_channels: int, out_channels: int, cfg: ModelConfig, coarse_channels: int = 0):
    if cfg.architecture == "terrain_operator":
        from jadnet.models.terrain_operator import TerrainOperator

        return TerrainOperator(in_channels, out_channels, cfg, coarse_channels)
    return JADNet(in_channels, out_channels, cfg, coarse_channels)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
