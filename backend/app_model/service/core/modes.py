"""Inference modes of the v10b forecaster: the full ensemble or a faster subset of its U-Nets.

``full`` (the default) runs the 28 U-Nets of the Kaggle submission. ``fast`` runs only the first
``FAST_UNETS_PER_FAMILY`` standard and the first ``FAST_UNETS_PER_FAMILY`` initial-condition U-Nets of
``unets/members.json``, with their weights renormalised inside each family so the 0.6 standard / 0.4 initial-condition
split of the U-Net mean is kept. Every other part of the v10b recipe (linear models, blend weights, RH rules and the
00 UTC map) is the same in both modes.
"""

from __future__ import annotations

from enum import StrEnum

FAST_UNETS_PER_FAMILY = 4


class ForecastMode(StrEnum):
    """How many U-Nets a forecast runs."""

    FULL = "full"
    FAST = "fast"


DEFAULT_MODE = ForecastMode.FULL
MODE_DESCRIPTIONS: dict[ForecastMode, str] = {
    ForecastMode.FULL: "All the U-Nets of the v10b Kaggle submission (default).",
    ForecastMode.FAST: (f"The first {FAST_UNETS_PER_FAMILY} standard and the first {FAST_UNETS_PER_FAMILY} "
                        f"initial-condition U-Nets of unets/members.json, weights renormalised inside each family "
                        f"(0.6 standard / 0.4 initial-condition kept); the rest of the v10b recipe is unchanged. "
                        f"Faster, and slightly different maps at 03-21 UTC; 00 UTC is identical."),
}
