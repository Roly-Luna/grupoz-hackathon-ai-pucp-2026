from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: Path,
    state: dict[str, Any],
) -> None:
    """Atomic write: tmp file + rename.

    Args:
        path: Destination.
        state: Object to save with ``torch.save``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: Path,
    map_location: str | torch.device = "cpu",
    weights_only: bool = True,
) -> dict[str, Any]:
    """Load a checkpoint.

    Args:
        path: Checkpoint file.
        map_location: Device for the tensors.
        weights_only: Refuse arbitrary pickled objects (inference checkpoints hold tensors and primitives only).

    Returns:
        The saved dict.
    """
    return torch.load(path, map_location=map_location, weights_only=weights_only)
