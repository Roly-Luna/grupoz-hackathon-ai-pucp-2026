from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def zero_init(
    module: nn.Module,
) -> nn.Module:
    """Set every parameter of a module to zero.

    Args:
        module: The module.

    Returns:
        The same module.
    """
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class ResidualBlock(nn.Module):
    """h_{l+1} = Conv2(SiLU(Norm(Conv1(h_l)) * (1 + gamma(e)) + beta(e))) + skip(h_l)  (JADNet Eq. 2).

    ``1 + gamma`` (instead of ``gamma``) makes the block start as an identity modulation.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        emb_dim: int,
        groups: int,
        dropout: float,
    ) -> None:
        """Create the layers.

        Args:
            in_ch: Input channels.
            out_ch: Output channels.
            emb_dim: Conditioning vector size.
            groups: GroupNorm groups.
            dropout: Dropout probability before the second convolution.
        """
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.film = nn.Linear(emb_dim, 2 * out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_init(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the block.

        Args:
            x: (B, in_ch, H, W) features.
            emb: (B, emb_dim) conditioning vector.

        Returns:
            (B, out_ch, H, W) features.
        """
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + gamma) + beta
        h = self.conv2(self.dropout(F.silu(h)))
        return self.skip(x) + h


class SelfAttention2d(nn.Module):
    """Multi-head self-attention over all spatial positions, with residual connection."""

    def __init__(
        self,
        channels: int,
        heads: int,
        groups: int,
    ) -> None:
        """Create the layers.

        Args:
            channels: Feature channels.
            heads: Attention heads.
            groups: GroupNorm groups.
        """
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = zero_init(nn.Conv2d(channels, channels, 1))

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Apply attention.

        Args:
            x: (B, C, H, W) features.

        Returns:
            (B, C, H, W) features.
        """
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w)
        q, k, v = qkv.transpose(-1, -2).unbind(dim=1)  # (B, heads, HW, d)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class ResAttnBlock(nn.Module):
    """Residual block optionally followed by self-attention (JADNet Fig. 1b / 1c)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        emb_dim: int,
        groups: int,
        dropout: float,
        attention: bool,
        heads: int,
    ) -> None:
        """Create the layers.

        Args:
            in_ch: Input channels.
            out_ch: Output channels.
            emb_dim: Conditioning vector size.
            groups: GroupNorm groups.
            dropout: Dropout probability.
            attention: Add self-attention after the residual block.
            heads: Attention heads.
        """
        super().__init__()
        self.res = ResidualBlock(in_ch, out_ch, emb_dim, groups, dropout)
        self.attn = SelfAttention2d(out_ch, heads, groups) if attention else None

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the block.

        Args:
            x: (B, in_ch, H, W) features.
            emb: (B, emb_dim) conditioning vector.

        Returns:
            (B, out_ch, H, W) features.
        """
        x = self.res(x, emb)
        return self.attn(x) if self.attn is not None else x


class Downsample(nn.Module):
    """Strided 3x3 convolution (halves H and W)."""

    def __init__(
        self,
        channels: int,
    ) -> None:
        """Create the layer.

        Args:
            channels: Feature channels.
        """
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Downsample.

        Args:
            x: (B, C, H, W) features.

        Returns:
            (B, C, H/2, W/2) features.
        """
        return self.conv(x)


class Upsample(nn.Module):
    """Nearest-neighbour x2 upsampling followed by a 3x3 convolution."""

    def __init__(
        self,
        channels: int,
    ) -> None:
        """Create the layer.

        Args:
            channels: Feature channels.
        """
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Upsample.

        Args:
            x: (B, C, H, W) features.

        Returns:
            (B, C, 2H, 2W) features.
        """
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))
