"""The v10b forecaster: every component of the best Kaggle submission (public score 0.52618), blended in real time.

At 03-21 UTC (the hours the components were fitted on)::

    unet = 0.6 x mean(16 standard U-Nets) + 0.4 x mean(12 initial-condition U-Nets)
    r    = mean of the 3 kernel ridges                     m6 = mean of the 6 local MOS
    d    = day-view MOS                                    m  = (1 - b) m6 + b d
    lin  = a r + (1 - a) m
    out  = w unet + (1 - w) lin, RH clipped to 0-100, RH below 25 % lifted halfway to 25 %

with w = 0.65, a = 1/3 and b = 1/3. At 00 UTC, where the WRF run is re-initialised, the output is the "mix8" map
alone (RH clipped, no lift). The weights, names and input requirements are read from ``<bundle_dir>/manifest.json``;
the U-Net member weights come from ``<bundle_dir>/unets/members.json``. The error width used by the frost probability
product is read from ``<bundle_dir>/frost_sigma.json``.

The ``fast`` mode (``core.modes``) replaces the 28 U-Nets by the first 4 standard and the first 4 initial-condition
ones, renormalised inside each family; everything else is the same.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from service.core.day_mos import DayViewMos
from service.core.grid import RH_RANGE, StaticGrid
from service.core.kernel_ridge import KernelRidgeEnsemble
from service.core.modes import DEFAULT_MODE, FAST_UNETS_PER_FAMILY, MODE_DESCRIPTIONS, ForecastMode
from service.core.mos import MosEnsemble
from service.core.products import FROST_CALIBRATION_FILE, FrostCalibration
from service.core.timeline import GfsSeries
from service.core.unets import UNetEnsemble
from service.core.utc00_map import Utc00Map

MANIFEST_FILE = "manifest.json"
STATIC_FILE = "static.npz"


@dataclass(frozen=True)
class BlendRecipe:
    """Weights of the v10b blend.

    Attributes:
        unet_share: Weight w of the U-Net mean against the linear share.
        ridge_share: Weight a of the kernel ridges inside the linear share (the MOS get 1 - a).
        day_mos_share: Weight b of the day-view MOS inside the MOS average (the local MOS get 1 - b).
        low_rh_threshold: RH (%) below which the blended RH is lifted.
        low_rh_lift: Fraction of the gap to the threshold that a low RH value is moved up.
    """

    unet_share: float
    ridge_share: float
    day_mos_share: float
    low_rh_threshold: float
    low_rh_lift: float

    @classmethod
    def from_dict(cls, values: dict[str, float]) -> BlendRecipe:
        """Build the recipe from the ``recipe`` section of the manifest.

        Args:
            values: Mapping with one number per attribute.

        Returns:
            The recipe.

        Raises:
            ValueError: If a share lies outside [0, 1].
        """
        recipe = cls(**{name: float(values[name]) for name in cls.__dataclass_fields__})
        shares = (recipe.unet_share, recipe.ridge_share, recipe.day_mos_share, recipe.low_rh_lift)
        if not all(0.0 <= share <= 1.0 for share in shares):
            raise ValueError(f"Blend shares must lie in [0, 1], got {recipe}")
        return recipe

    def formula(self) -> str:
        """Describe the recipe as text for the model card.

        Returns:
            The formula with its numbers.
        """
        return (f"03-21 UTC: out = {self.unet_share:g} unet + {1 - self.unet_share:g} lin, "
                f"lin = {self.ridge_share:.4g} kernel_ridge + {1 - self.ridge_share:.4g} mos, "
                f"mos = {1 - self.day_mos_share:.4g} local_mos + {self.day_mos_share:.4g} day_mos; "
                f"RH clipped to 0-100 and RH below {self.low_rh_threshold:g} % moved {self.low_rh_lift:g} of the way "
                f"up to it. 00 UTC: out = utc00_map (RH clipped).")


@dataclass(frozen=True)
class BlendParts:
    """The blend of some 01-23 UTC frames and its two shares, as saved in the submission fields file.

    Attributes:
        unet: Weighted U-Net mean, shape (n, 4, 70, 35), float32.
        linear: Linear share ``lin``, shape (n, 4, 70, 35), float32.
        blend: Final maps, shape (n, 4, 70, 35), float32.
    """

    unet: np.ndarray
    linear: np.ndarray
    blend: np.ndarray


def clip_rh(maps: np.ndarray) -> np.ndarray:
    """Clip the RH channel to 0-100 %.

    Args:
        maps: Maps of shape (n, 4, 70, 35); channel 0 is RH.

    Returns:
        A float32 copy with the RH channel clipped.
    """
    out = maps.astype(np.float32, copy=True)
    out[:, 0] = out[:, 0].clip(*RH_RANGE)
    return out


def lift_low_rh(maps: np.ndarray, threshold: float, share: float) -> np.ndarray:
    """Move RH values below a threshold part of the way up to it (``jadnet.evaluation.recalibration.lift_low_end``).

    Args:
        maps: Maps of shape (n, 4, 70, 35); channel 0 is RH.
        threshold: RH (%) below which values are lifted.
        share: Fraction of the gap to the threshold that is closed.

    Returns:
        A copy where only the low RH values changed.
    """
    out = maps.copy()
    rh = out[:, 0]
    low = rh < threshold
    rh[low] += share * (threshold - rh[low])
    return out


class V10bForecaster:
    """Real-time v10b model: GFS series in, WRF-like maps of the three-hourly target hours out."""

    def __init__(
        self,
        grid: StaticGrid,
        manifest: dict[str, Any],
        unets: UNetEnsemble,
        kernel_ridge: KernelRidgeEnsemble,
        local_mos: MosEnsemble,
        day_mos: DayViewMos,
        utc00_map: Utc00Map,
        frost: FrostCalibration,
    ) -> None:
        """Assemble the forecaster from loaded components.

        Args:
            grid: Static fields of the domain.
            manifest: Content of ``manifest.json`` (name, version, Kaggle score, recipe, input requirements,
                component descriptions).
            unets: The 28 U-Nets (the ``full`` mode; the ``fast`` mode uses a subset of them).
            kernel_ridge: The 3 kernel ridges.
            local_mos: The 6 local MOS.
            day_mos: The day-view MOS.
            utc00_map: The 00 UTC map.
            frost: Width of the temperature error used to turn T into a frost probability.
        """
        self.grid = grid
        self.manifest = manifest
        self.recipe = BlendRecipe.from_dict(manifest["recipe"])
        self.target_hours = frozenset(manifest["input_requirements"]["target_hours_utc"])
        self.unets = unets
        self.unet_modes: dict[ForecastMode, UNetEnsemble] = {
            ForecastMode.FULL: unets,
            ForecastMode.FAST: unets.first_of_each_family(FAST_UNETS_PER_FAMILY),
        }
        self.kernel_ridge = kernel_ridge
        self.local_mos = local_mos
        self.day_mos = day_mos
        self.utc00_map = utc00_map
        self.frost = frost

    @classmethod
    def load(cls, bundle_dir: Path) -> V10bForecaster:
        """Load the static grid, the manifest, the five components and the frost calibration from a bundle folder.

        Args:
            bundle_dir: Folder with ``manifest.json``, ``static.npz``, ``frost_sigma.json``, ``unets/`` and
                ``linear/``.

        Returns:
            The ready forecaster.
        """
        grid = StaticGrid.load(bundle_dir / STATIC_FILE)
        manifest = json.loads((bundle_dir / MANIFEST_FILE).read_text())
        return cls(
            grid=grid,
            manifest=manifest,
            unets=UNetEnsemble.load(bundle_dir, grid),
            kernel_ridge=KernelRidgeEnsemble.load(bundle_dir, grid),
            local_mos=MosEnsemble.load(bundle_dir, grid),
            day_mos=DayViewMos.load(bundle_dir, grid),
            utc00_map=Utc00Map.load(bundle_dir, grid),
            frost=FrostCalibration.load(bundle_dir / FROST_CALIBRATION_FILE),
        )

    def model_card(self) -> dict[str, Any]:
        """Describe the model (validates as ``schemas.ModelDescription``).

        Returns:
            Name, version, description, Kaggle score, recipe, components with their effective weights, the
            inference modes with their U-Nets and the context each target hour needs.
        """
        manifest = self.manifest
        return {
            "name": manifest["name"],
            "version": manifest["version"],
            "description": manifest["description"],
            "kaggle_public_score": manifest["kaggle"]["public_score"],
            "recipe": self.recipe.formula(),
            "members": self._card_members(),
            "modes": self._card_modes(),
            "input_requirements": manifest["input_requirements"],
        }

    def predict(self, series: GfsSeries, targets: list[pd.Timestamp],
                mode: ForecastMode = DEFAULT_MODE) -> np.ndarray:
        """Predict the WRF-like maps of the target hours.

        Args:
            series: The hourly GFS frames sent by the client (the context hours of each target are read from it).
            targets: Valid times to predict (UTC, timezone-naive), all present in the series.
            mode: ``full`` (all U-Nets) or ``fast`` (a subset); 00 UTC targets do not use U-Nets in either mode.

        Returns:
            Maps of shape (len(targets), 4, 70, 35), float32: RH (%), T (K), U and V (m/s), row 0 = south.

        Raises:
            ValueError: If a target hour is not one of the model's target hours.
            KeyError: If a target is not a frame of the series.
        """
        rows = np.array([series.row_of(target) for target in targets], dtype=int)
        hours = series.hours[rows]
        unsupported = sorted(set(hours.tolist()) - self.target_hours)
        if unsupported:
            raise ValueError(f"UTC hours {unsupported} are not predicted; use {sorted(self.target_hours)}")
        out = np.empty((len(rows), 4, *self.grid.dem.shape), dtype=np.float32)
        initial = hours == 0
        if initial.any():
            out[initial] = clip_rh(self.utc00_map.predict(series, rows[initial]))
        if (~initial).any():
            out[~initial] = self.predict_parts(series, rows[~initial], mode).blend
        return out

    def predict_parts(self, series: GfsSeries, rows: np.ndarray, mode: ForecastMode = DEFAULT_MODE) -> BlendParts:
        """Run every 01-23 UTC component on some frames and blend them.

        Args:
            series: The hourly GFS series.
            rows: Frame indices to predict, none at 00 UTC.
            mode: Which U-Nets form the U-Net mean (``full``: all of them, ``fast``: a subset).

        Returns:
            The U-Net mean, the linear share and the final maps.

        Raises:
            ValueError: If a frame is at 00 UTC (served by the 00 UTC map only).
        """
        if (series.hours[rows] == 0).any():
            raise ValueError("00 UTC frames are served by the 00 UTC map, not by the blend")
        recipe = self.recipe
        unet = self.unet_modes[ForecastMode(mode)].predict(series, rows)
        ridge = self.kernel_ridge.predict(series, rows)
        mos = ((1 - recipe.day_mos_share) * self.local_mos.predict(series, rows)
               + recipe.day_mos_share * self.day_mos.predict(series, rows))
        linear = (recipe.ridge_share * ridge + (1 - recipe.ridge_share) * mos).astype(np.float32)
        blend = clip_rh(recipe.unet_share * unet + (1 - recipe.unet_share) * linear)
        blend = lift_low_rh(blend, recipe.low_rh_threshold, recipe.low_rh_lift)
        return BlendParts(unet=unet, linear=linear, blend=blend)

    def _card_members(self) -> list[dict[str, Any]]:
        """List the components with the models they average and their effective weight in the final maps.

        Returns:
            One dictionary per component (name, models, weight, hours_utc, description).
        """
        recipe, components = self.recipe, self.manifest["components"]
        linear = 1 - recipe.unet_share
        family_share = self.unets.family_shares()
        weights = {
            "unet_standard": recipe.unet_share * family_share["standard"],
            "unet_ic": recipe.unet_share * family_share["ic"],
            "kernel_ridge": linear * recipe.ridge_share,
            "local_mos": linear * (1 - recipe.ridge_share) * (1 - recipe.day_mos_share),
            "day_mos": linear * (1 - recipe.ridge_share) * recipe.day_mos_share,
            "utc00_map": 1.0,
        }
        return [{"name": name, "models": components[name]["models"], "weight": round(weight, 5),
                 "hours_utc": components[name]["hours_utc"], "description": components[name]["description"]}
                for name, weight in weights.items()]

    def _card_modes(self) -> list[dict[str, Any]]:
        """List the inference modes with the U-Nets each one runs and their weight in the U-Net mean.

        Returns:
            One dictionary per mode (name, default, description, unet_count, unets with name, family and weight).
        """
        return [{"name": mode.value, "default": mode is DEFAULT_MODE, "description": MODE_DESCRIPTIONS[mode],
                 "unet_count": len(ensemble.members),
                 "unets": [{"name": name, "family": family, "weight": round(float(weight), 5)}
                           for name, family, weight in zip(ensemble.names, ensemble.families, ensemble.weights,
                                                           strict=True)]}
                for mode, ensemble in self.unet_modes.items()]
