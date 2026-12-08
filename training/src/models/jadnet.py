from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.config import ModelConfig
from src.models.blocks import Downsample, ResAttnBlock, ResidualBlock, Upsample, zero_init
from src.models.embeddings import CoarseGFSEncoder, TimeEmbedding


class JADNet(nn.Module):
    """Maps standardized [IGFS, static] fields (B, C_in, H, W) to standardized residuals (B, C_out, H, W).

    H, W need not be powers of two: inputs are replicate-padded to a multiple of
    2**(levels-1) and the output is cropped back (70x35 -> 72x40 -> 70x35).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cfg: ModelConfig,
        coarse_channels: int = 0,
    ) -> None:
        """Create the network.

        Args:
            in_channels: Channels of ``x``.
            out_channels: Predicted variables (4).
            cfg: Model config.
            coarse_channels: Channels of the full-domain GFS input (0 = no encoder).
        """
        super().__init__()
        channels = [cfg.base_channels * m for m in cfg.channel_mults]
        levels = len(channels)
        self.pad_multiple = 2 ** (levels - 1)
        # Multi-hour output: `slots` fields per variable (hours t + out_offsets); slot `center` is hour t.
        self.out_channels, self.slots, self.center = out_channels, len(cfg.out_offsets), cfg.out_offsets.index(0)
        self.all_slots = False  # eval mode returns only hour t unless this is set (overlapping-window inference)
        groups, dropout, heads, emb = cfg.norm_groups, cfg.dropout, cfg.attention_heads, cfg.emb_dim

        def block(
            cin: int,
            cout: int,
            level: int,
        ) -> ResAttnBlock:
            """Residual block of one level, with attention when the level asks for it.

            Args:
                cin: Input channels.
                cout: Output channels.
                level: U-Net level.

            Returns:
                The block.
            """
            return ResAttnBlock(cin, cout, emb, groups, dropout, level in cfg.attention_levels, heads)

        self.time_embedding = TimeEmbedding(emb, cfg.use_doy, cfg.use_hod)
        # [bias, coefficient per current-hour GFS variable] of the 00 UTC map, in standardized units;
        # set by the pipeline.
        self.register_buffer(
            "reinit_coef", torch.zeros(out_channels, out_channels + 1, 70, 35) if cfg.reinit_linear else None
        )
        self.register_buffer("reinit_start", torch.zeros((), dtype=torch.long) if cfg.reinit_linear else None)
        self.coarse_encoder = (
            CoarseGFSEncoder(coarse_channels, cfg.coarse_channels, emb, dropout) if coarse_channels else None
        )
        self.pos_embedding = nn.Parameter(torch.zeros(1, cfg.pos_channels, 70, 35)) if cfg.pos_channels else None
        self.stem = nn.Conv2d(in_channels + cfg.pos_channels, channels[0], 3, padding=1)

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
            nn.GroupNorm(groups, ch), nn.SiLU(), zero_init(nn.Conv2d(ch, out_channels * self.slots, 3, padding=1))
        )
        self.pixel_weight = nn.Parameter(torch.zeros(out_channels * self.slots, ch, 70, 35)) if cfg.pixel_head else None
        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming-uniform convolutions (as in the paper); zero-initialized layers are kept at zero."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d) and module.weight.abs().sum() > 0:
                nn.init.kaiming_uniform_(module.weight, nonlinearity="linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        coarse: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict standardized residuals.

        Args:
            x: (B, C_in, H, W) standardized inputs.
            time: (B, 2) [DoY, HoD].
            coarse: (B, k*4, 17, 13) standardized full-domain GFS (required when built with the encoder).

        Returns:
            (B, 4, H, W) residuals; (B, 4 * slots, H, W) for a multi-hour model in training or ``all_slots`` mode.

        Raises:
            ValueError: If the model has the GFS encoder and ``coarse`` is None.
        """
        height, width = x.shape[-2:]
        current = None
        if self.reinit_coef is not None:  # standardized bilinear GFS at the target hour, before padding
            start = int(self.reinit_start)
            current = x[:, start : start + self.reinit_coef.shape[0]]
        if self.pos_embedding is not None:
            x = torch.cat([x, self.pos_embedding.to(x.dtype).expand(x.shape[0], -1, -1, -1)], dim=1)
        pad_h = -height % self.pad_multiple
        pad_w = -width % self.pad_multiple
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        emb = self.time_embedding(time)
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

        features = self.head[1](self.head[0](h))
        residual = self.head[2](features)[..., :height, :width]
        if self.pixel_weight is not None:
            residual = residual + torch.einsum(
                "bchw,ochw->bohw", features[..., :height, :width], self.pixel_weight.to(features.dtype)
            )
        if self.slots == 1:
            if current is not None:
                residual = _initial_condition(residual, current, time, self.reinit_coef)
            return residual
        lo, hi = self.center * self.out_channels, (self.center + 1) * self.out_channels
        center = residual[:, lo:hi]
        if current is not None:  # only the hour-t slot has a closed form; the 00 UTC neighbours stay with the network
            center = _initial_condition(center, current, time, self.reinit_coef)
        if not (self.training or self.all_slots):
            return center
        return torch.cat([residual[:, :lo], center, residual[:, hi:]], dim=1)


def _initial_condition(
    residual: torch.Tensor,
    current: torch.Tensor,
    time: torch.Tensor,
    coef: torch.Tensor,
) -> torch.Tensor:
    """Replace the 00 UTC rows by the closed-form map of the standardized bilinear GFS at the target hour.

    Args:
        residual: (B, 4, H, W) network residuals.
        current: (B, 4, H, W) standardized bilinear GFS at the target hour.
        time: (B, 2) [DoY, HoD].
        coef: (4, 5, H, W) [bias, coefficients] of the 00 UTC map.

    Returns:
        Residuals with the 00 UTC rows replaced.
    """
    initial = coef[:, 0] + (coef[:, 1:] * current.float().unsqueeze(1)).sum(2)
    return torch.where((time[:, 1] == 0).view(-1, 1, 1, 1), initial.to(residual.dtype), residual)


class TowerJADNet(nn.Module):
    """One JADNet trunk per variable group (``cfg.towers``): the groups share inputs but no parameters."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cfg: ModelConfig,
        coarse_channels: int = 0,
    ) -> None:
        """Create one trunk per group.

        Args:
            in_channels: Channels of ``x``.
            out_channels: Predicted variables (4).
            cfg: Model config (with ``towers``).
            coarse_channels: Channels of the full-domain GFS input.
        """
        super().__init__()
        trunk_cfg = cfg.model_copy(update={"towers": None, "reinit_linear": False})
        self.towers = nn.ModuleList(JADNet(in_channels, len(group), trunk_cfg, coarse_channels) for group in cfg.towers)
        order = torch.tensor([c for group in cfg.towers for c in group])
        self.register_buffer("channel_order", torch.argsort(order))
        self.register_buffer(
            "reinit_coef", torch.zeros(out_channels, out_channels + 1, 70, 35) if cfg.reinit_linear else None
        )
        self.register_buffer("reinit_start", torch.zeros((), dtype=torch.long) if cfg.reinit_linear else None)

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        coarse: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict standardized residuals with every trunk.

        Args:
            x: (B, C_in, H, W) standardized inputs.
            time: (B, 2) [DoY, HoD].
            coarse: (B, k*4, 17, 13) standardized full-domain GFS.

        Returns:
            (B, 4, H, W) residuals in RH, T, U, V order.
        """
        residual = torch.cat([tower(x, time, coarse) for tower in self.towers], dim=1)[:, self.channel_order]
        if self.reinit_coef is not None:
            start = int(self.reinit_start)
            residual = _initial_condition(
                residual, x[:, start : start + self.reinit_coef.shape[0]], time, self.reinit_coef
            )
        return residual


def build_model(
    in_channels: int,
    out_channels: int,
    cfg: ModelConfig,
    coarse_channels: int = 0,
) -> nn.Module:
    """Build the network of a member (consumes the global torch RNG for the initialization).

    Args:
        in_channels: Channels of ``x``.
        out_channels: Predicted variables (4).
        cfg: Model config.
        coarse_channels: Channels of the full-domain GFS input.

    Returns:
        A :class:`TowerJADNet` when ``cfg.towers`` is set, else a :class:`JADNet`.

    Raises:
        ValueError: If the architecture is not ``jadnet``.
    """
    if cfg.architecture != "jadnet":
        raise ValueError(f"Architecture '{cfg.architecture}' is not ported (only 'jadnet')")
    if cfg.towers:
        return TowerJADNet(in_channels, out_channels, cfg, coarse_channels)
    return JADNet(in_channels, out_channels, cfg, coarse_channels)


def count_parameters(
    model: nn.Module,
) -> int:
    """Number of trainable parameters.

    Args:
        model: The model.

    Returns:
        The parameter count.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
