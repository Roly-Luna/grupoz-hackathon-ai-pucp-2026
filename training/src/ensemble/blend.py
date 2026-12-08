from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src import VARIABLES

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
DEFAULT_RECIPE = CONFIG_DIR / "ensemble.yaml"


@dataclass(frozen=True)
class UNetMember:
    """One U-Net of the ensemble.

    Attributes:
        name: Member name (also the name of its config in ``configs/members``).
        family: ``standard`` or ``ic`` (initial-condition U-Nets).
        weight: Weight of the member in the U-Net mean (family share / family size).
        output_key: Key of ``predictions.npz`` used by the blend (``test`` or ``test_mo``).
        source_run: Folder of the original run that produced the submitted member.
    """

    name: str
    family: str
    weight: float
    output_key: str
    source_run: str


@dataclass(frozen=True)
class Recipe:
    """The v10b recipe, read from ``configs/ensemble.yaml``.

    Attributes:
        name: Recipe name (``v10b``).
        unets: The 28 U-Nets in summation order (standard family first).
        family_shares: Share of each U-Net family in the U-Net mean.
        ridge_versions: Kernel ridge versions averaged into ``r``.
        mos_versions: Local MOS versions averaged into ``m6``.
        mos_local_share: Share of ``m6`` in ``m`` at 01-23 UTC (2/3).
        day_mos_share: Share of the day-view MOS in ``m`` at 01-23 UTC (1/3).
        ridge_share: Share of ``r`` in the linear part at 01-23 UTC (1/3).
        unet_share: Share of the U-Net mean in the blend (0.65).
        rh_clip: Lower and upper bound of RH in percent.
        lift_threshold: RH below this value is lifted.
        lift_share: Fraction of the distance to the threshold that is added.
        utc00_rh_clip: Whether the RH of the 00 UTC map is clipped.
        eval_hours: Scored UTC hours.
        reference_submission: File name of the original submission.
    """

    name: str
    unets: tuple[UNetMember, ...]
    family_shares: dict[str, float]
    ridge_versions: tuple[str, ...]
    mos_versions: tuple[str, ...]
    mos_local_share: float
    day_mos_share: float
    ridge_share: float
    unet_share: float
    rh_clip: tuple[float, float]
    lift_threshold: float
    lift_share: float
    utc00_rh_clip: bool
    eval_hours: tuple[int, ...]
    reference_submission: str


def parse_share(
    value: Any,
) -> float:
    """Convert a share written as a number or a fraction string ("1/3") into the double Python computes for it.

    Args:
        value: A number or a string such as ``"2/3"`` or ``"0.65"``.

    Returns:
        The share as a float (``"1/3"`` gives exactly ``1 / 3``).
    """
    return float(Fraction(str(value)))


def load_recipe(
    path: Path = DEFAULT_RECIPE,
) -> Recipe:
    """Read the ensemble recipe.

    Args:
        path: The YAML file (``configs/ensemble.yaml`` by default).

    Returns:
        The parsed recipe.

    Raises:
        ValueError: If the U-Net families or shares are inconsistent.
    """
    raw = yaml.safe_load(Path(path).read_text())
    unet = raw["unet"]
    shares = {family: parse_share(share) for family, share in unet["family_shares"].items()}
    if set(shares) != {"standard", "ic"}:
        raise ValueError(f"{path}: unet.family_shares must define 'standard' and 'ic', found {sorted(shares)}")
    output_keys = unet["output_key"]
    members = []
    for family in ("standard", "ic"):
        entries = unet[family]
        for entry in entries:
            key = output_keys.get(entry["name"], output_keys["default"])
            members.append(UNetMember(entry["name"], family, shares[family] / len(entries), key, entry["source_run"]))
    names = [member.name for member in members]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicated U-Net names")
    blend = raw["blend"]
    return Recipe(
        name=raw["name"],
        unets=tuple(members),
        family_shares=shares,
        ridge_versions=tuple(raw["linear"]["kernel_ridge"]["versions"]),
        mos_versions=tuple(raw["linear"]["mos"]["versions"]),
        mos_local_share=parse_share(blend["mos_local_share"]),
        day_mos_share=parse_share(blend["day_mos_share"]),
        ridge_share=parse_share(blend["ridge_share"]),
        unet_share=parse_share(blend["unet_share"]),
        rh_clip=(float(blend["rh_clip"][0]), float(blend["rh_clip"][1])),
        lift_threshold=float(blend["lift_low_end"]["threshold"]),
        lift_share=float(blend["lift_low_end"]["share"]),
        utc00_rh_clip=bool(blend["utc00"]["rh_clip"]),
        eval_hours=tuple(int(hour) for hour in raw["eval_hours_utc"]),
        reference_submission=raw["reference_submission"],
    )


def utc00_mask(
    times: Sequence[str],
) -> np.ndarray:
    """Mark the 00 UTC frames.

    Args:
        times: Valid times as ``YYYYMMDDHH`` strings.

    Returns:
        Boolean array, True where the hour is 00.
    """
    return np.array([str(time)[-2:] == "00" for time in times])


def unet_mean(
    predictions: Sequence[np.ndarray],
    weights: Sequence[float],
) -> np.ndarray:
    """Weighted mean of the U-Net predictions (``analysis/45_build_final_v6.py`` ``unet_mean``).

    Args:
        predictions: One (T, 4, H, W) prediction per member, in the recipe order.
        weights: Weight of every member (they sum to 1 for the full line-up).

    Returns:
        The weighted sum computed in float64 with ``np.tensordot`` and stored as float32.
    """
    stacked = np.empty((len(predictions), *predictions[0].shape), np.float64)  # = np.stack of float64 copies
    for index, prediction in enumerate(predictions):
        stacked[index] = prediction
    return np.tensordot(np.array(weights, dtype=np.float64), stacked, axes=1).astype(np.float32)


def linear_share(
    ridges: Sequence[np.ndarray],
    moss: Sequence[np.ndarray],
    day_mos: np.ndarray,
    recipe: Recipe,
) -> np.ndarray:
    """Linear part of the blend: kernel ridges, local MOS and day-view MOS (options B and C of v10).

    Args:
        ridges: Kernel ridge test predictions (float32), RH already clipped by each fit.
        moss: Local MOS test predictions (float32, NaN at 00 UTC).
        day_mos: Day-view MOS test prediction (float32, NaN at 00 UTC).
        recipe: The recipe (shares).

    Returns:
        ``lin`` (float32): 1/3 r + 2/3 (2/3 m6 + 1/3 d) at 01-23 UTC and r at 00 UTC.
    """
    r = np.mean(list(ridges), 0)
    m = np.mean(list(moss), 0)
    m = np.where(np.isnan(m), m, recipe.mos_local_share * m + recipe.day_mos_share * day_mos)
    a = recipe.ridge_share
    return np.where(np.isnan(m), r, a * r + (1 - a) * m).astype(np.float32)


def lift_low_end(
    prediction: np.ndarray,
    threshold: float,
    share: float,
) -> np.ndarray:
    """Move RH below ``threshold`` a ``share`` of the way up to it (``jadnet/evaluation/recalibration.py``).

    Args:
        prediction: Fields (n, 4, H, W); only channel 0 (RH) changes.
        threshold: RH threshold in percent (v10b: 25.0).
        share: Fraction of the gap to the threshold that is added (v10b: 0.5).

    Returns:
        A modified copy.
    """
    out = prediction.copy()
    rh = out[:, 0]
    low = rh < threshold
    rh[low] += share * (threshold - rh[low])
    return out


def apply_recipe(
    unet: np.ndarray,
    lin: np.ndarray,
    utc00_map: np.ndarray,
    times: Sequence[str],
    recipe: Recipe,
) -> np.ndarray:
    """Blend the U-Net mean with the linear part and put the 00 UTC map in the 00 UTC frames.

    Args:
        unet: U-Net mean (T, 4, H, W), float32.
        lin: Linear part (T, 4, H, W), float32.
        utc00_map: Prediction of the 00 UTC map (T, 4, H, W), float32 (only its 00 UTC frames are used).
        times: Valid times ``YYYYMMDDHH`` of the T frames.
        recipe: The recipe.

    Returns:
        The final fields (T, 4, H, W), float32.
    """
    low, high = recipe.rh_clip
    w = recipe.unet_share
    out = w * unet + (1 - w) * lin
    out[:, 0] = out[:, 0].clip(low, high)
    out = lift_low_end(out.astype(np.float32), recipe.lift_threshold, recipe.lift_share)
    zero = utc00_mask(times)
    out[zero] = lin[zero].astype(np.float32)
    new = utc00_map[zero]
    if recipe.utc00_rh_clip:
        new[:, 0] = new[:, 0].clip(low, high)
    out[zero] = new
    return out


def check_fields(
    out: np.ndarray,
    recipe: Recipe,
) -> None:
    """Fail if the blend is not finite or RH leaves its range.

    Args:
        out: Final fields (T, 4, H, W).
        recipe: The recipe (RH range).

    Raises:
        ValueError: If a value is NaN/inf or RH is outside the clip range.
    """
    low, high = recipe.rh_clip
    if not np.isfinite(out).all():
        raise ValueError("The blend contains NaN or inf: a member prediction is incomplete.")
    if not (low <= out[:, 0].min() and out[:, 0].max() <= high):
        raise ValueError(f"RH of the blend outside [{low}, {high}]: {out[:, 0].min()} .. {out[:, 0].max()}")


def file_md5(
    path: Path,
) -> str:
    """MD5 checksum of a file (to compare submissions byte for byte).

    Args:
        path: The file.

    Returns:
        Hex digest.
    """
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_submissions(
    path: Path,
    reference: Path,
) -> dict[str, Any]:
    """Compare two submission CSVs.

    Args:
        path: The new submission.
        reference: The original submission (e.g. ``final_blend_v10b_mix8_day_w13.csv``).

    Returns:
        ``ids_equal``, ``byte_identical``, md5 of both files and the max absolute difference per variable.
    """
    new, ref = pd.read_csv(path), pd.read_csv(reference)
    ids_equal = len(new) == len(ref) and bool((new["id"].to_numpy() == ref["id"].to_numpy()).all())
    diffs = {}
    if ids_equal:
        diffs = {var: float(np.abs(new[var].to_numpy() - ref[var].to_numpy()).max()) for var in VARIABLES}
    md5_new, md5_ref = file_md5(path), file_md5(reference)
    return {"reference": str(reference), "ids_equal": ids_equal, "byte_identical": md5_new == md5_ref,
            "md5": md5_new, "reference_md5": md5_ref, "max_abs_diff": diffs}


def compare_fields(
    fields: dict[str, np.ndarray],
    reference: Path,
) -> dict[str, Any]:
    """Compare the blend fields with an original ``*_fields.npz`` (keys blend, unet, ridge, times).

    Args:
        fields: The new arrays under the same keys.
        reference: The original fields file.

    Returns:
        Per key, the max absolute difference per variable (and whether the times are equal).
    """
    out: dict[str, Any] = {"reference": str(reference)}
    with np.load(reference) as ref:
        out["times_equal"] = bool(np.array_equal(ref["times"].astype(str), np.asarray(fields["times"]).astype(str)))
        for key in ("blend", "unet", "ridge"):
            if key in ref.files and key in fields:
                diff = np.abs(fields[key].astype(np.float64) - ref[key].astype(np.float64))
                out[key] = dict(zip(VARIABLES, (float(v) for v in np.nanmax(diff, axis=(0, 2, 3)))))
    return out


def field_stats(
    out: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Mean, min and max of every variable of the blend.

    Args:
        out: Final fields (T, 4, H, W).

    Returns:
        Variable -> {mean, min, max}.
    """
    return {var: {"mean": float(out[:, i].mean(dtype=np.float64)), "min": float(out[:, i].min()),
                  "max": float(out[:, i].max())} for i, var in enumerate(VARIABLES)}
