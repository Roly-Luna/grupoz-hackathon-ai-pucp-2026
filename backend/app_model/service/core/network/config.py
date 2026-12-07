"""Architecture settings of one exported U-Net (the subset of the training ``ModelConfig`` that inference needs)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class NetworkConfig:
    """Shape of a JADNet U-Net, enough to rebuild it and load its exported weights.

    Attributes:
        in_channels: Channels of the fine input stack (GFS context hours, static fields, extra fields).
        coarse_in_channels: Channels of the full-domain 17 x 13 GFS input of the synoptic encoder.
        out_channels: Predicted variables (RH, T, U, V).
        base_channels: Width of the first U-Net level.
        channel_mults: Width multiplier of every level, from full resolution down.
        num_res_blocks: Residual blocks per encoder level (the decoder has one more).
        attention_levels: Levels (0 = full resolution) whose blocks end with self-attention.
        attention_heads: Heads of every self-attention layer.
        emb_dim: Size of the conditioning vector fed to every FiLM layer.
        norm_groups: Groups of every GroupNorm.
        coarse_channels: Width of the convolutional encoder of the full GFS domain.
        towers: Variable groups predicted by separate trunks (e.g. [[0, 1], [2, 3]]), or None for one trunk.
        pos_channels: Learned per-pixel input maps concatenated to the input (0 = none).
        pixel_head: Whether a per-pixel linear readout is added to the convolutional head.
        out_offsets: Hours (relative to t) whose fields the network predicts; [0] = only hour t.
        initial_map: Whether 00 UTC is predicted by the stored closed-form linear map instead of the network.
    """

    in_channels: int
    coarse_in_channels: int
    out_channels: int
    base_channels: int
    channel_mults: tuple[int, ...]
    num_res_blocks: int
    attention_levels: tuple[int, ...]
    attention_heads: int
    emb_dim: int
    norm_groups: int
    coarse_channels: int
    towers: tuple[tuple[int, ...], ...] | None
    pos_channels: int
    pixel_head: bool
    out_offsets: tuple[int, ...]
    initial_map: bool

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> NetworkConfig:
        """Build the configuration from its JSON form (lists become tuples).

        Args:
            values: The ``network`` entry of a U-Net's metadata (lists where the attributes hold tuples).

        Returns:
            The configuration.
        """
        towers = values["towers"]
        return cls(
            **{
                **values,
                "channel_mults": tuple(values["channel_mults"]),
                "attention_levels": tuple(values["attention_levels"]),
                "out_offsets": tuple(values["out_offsets"]),
                "towers": None if towers is None else tuple(tuple(group) for group in towers),
            }
        )

    def trunk(self, out_channels: int) -> NetworkConfig:
        """Configuration of one trunk of a multi-tower network.

        Args:
            out_channels: Variables predicted by that trunk.

        Returns:
            The same architecture with a single trunk, ``out_channels`` outputs and no 00 UTC map
            (the tower wrapper applies it once to the joined output).
        """
        values = {**asdict(self), "out_channels": out_channels, "towers": None, "initial_map": False}
        return NetworkConfig(**values)
