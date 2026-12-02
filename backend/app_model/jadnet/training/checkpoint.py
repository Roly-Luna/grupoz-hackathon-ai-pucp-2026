"""Checkpoint persistence. Checkpoints are self-contained: weights + config + normalizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Atomic write (tmp file + rename) so an interrupted run never leaves a corrupt file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    # weights_only=True: checkpoints only contain tensors and primitive types.
    return torch.load(path, map_location=map_location, weights_only=True)
