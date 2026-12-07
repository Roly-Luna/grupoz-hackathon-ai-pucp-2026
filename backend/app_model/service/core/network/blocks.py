"""Building blocks of the JADNet U-Net: FiLM residual block, self-attention and resampling (inference only)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ResidualBlock(nn.Module):
    """Residual block whose second normalization is modulated by the conditioning vector (FiLM).

    ``h = conv2(SiLU(norm2(conv1(SiLU(norm1(x)))) * (1 + gamma) + beta)) + skip(x)``, with ``gamma`` and ``beta``
    computed from the conditioning vector.
    """

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, groups: int) -> None:
        """Create the layers.

        Args:
            in_ch: Input channels.
            out_ch: Output channels.
            emb_dim: Size of the conditioning vector.
            groups: Groups of both GroupNorm layers.
        """
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.film = nn.Linear(emb_dim, 2 * out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x: Feature map, shape (B, in_ch, H, W).
            emb: Conditioning vectors, shape (B, emb_dim).

        Returns:
            Feature map, shape (B, out_ch, H, W).
        """
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + gamma) + beta
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


class SelfAttention2d(nn.Module):
    """Multi-head self-attention over all spatial positions, with a residual connection."""

    def __init__(self, channels: int, heads: int, groups: int) -> None:
        """Create the layers.

        Args:
            channels: Channels of the feature map (divisible by ``heads``).
            heads: Attention heads.
            groups: Groups of the GroupNorm.
        """
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention.

        Args:
            x: Feature map, shape (B, C, H, W).

        Returns:
            Feature map of the same shape.
        """
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w)
        q, k, v = qkv.transpose(-1, -2).unbind(dim=1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class ResAttnBlock(nn.Module):
    """Residual block optionally followed by self-attention."""

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, groups: int, attention: bool, heads: int) -> None:
        """Create the layers.

        Args:
            in_ch: Input channels.
            out_ch: Output channels.
            emb_dim: Size of the conditioning vector.
            groups: Groups of every GroupNorm.
            attention: Whether self-attention follows the residual block.
            heads: Attention heads (used only when ``attention`` is true).
        """
        super().__init__()
        self.res = ResidualBlock(in_ch, out_ch, emb_dim, groups)
        self.attn = SelfAttention2d(out_ch, heads, groups) if attention else None

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x: Feature map, shape (B, in_ch, H, W).
            emb: Conditioning vectors, shape (B, emb_dim).

        Returns:
            Feature map, shape (B, out_ch, H, W).
        """
        x = self.res(x, emb)
        return self.attn(x) if self.attn is not None else x


class Downsample(nn.Module):
    """Halve the resolution with a strided 3 x 3 convolution."""

    def __init__(self, channels: int) -> None:
        """Create the convolution.

        Args:
            channels: Input and output channels.
        """
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Downsample.

        Args:
            x: Feature map, shape (B, C, H, W).

        Returns:
            Feature map, shape (B, C, ceil(H / 2), ceil(W / 2)).
        """
        return self.conv(x)


class Upsample(nn.Module):
    """Double the resolution (nearest neighbour) and apply a 3 x 3 convolution."""

    def __init__(self, channels: int) -> None:
        """Create the convolution.

        Args:
            channels: Input and output channels.
        """
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample.

        Args:
            x: Feature map, shape (B, C, H, W).

        Returns:
            Feature map, shape (B, C, 2H, 2W).
        """
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))
