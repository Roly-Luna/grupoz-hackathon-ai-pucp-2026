from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from src import VARIABLES
from src.config import DataConfig, ExperimentConfig
from src.console import CLIError, configure_logging, run_cli
from src.data.dataset import (
    DERIVED_NAMES,
    DERIVED_SCALE,
    PreparedSeries,
    build_series,
    first_hour_of_day,
    fit_normalizer,
    interpolate_gfs,
    member_context,
)
from src.data.io import Series, StaticFields, load_series, load_static
from src.data.preprocessing import (
    EVALUATION_HOURS,
    Normalizer,
    chronological_split,
    context_indices,
    parse_times,
    static_channels,
)
from src.data.store import (
    NORMALIZER_RTOL,
    REFERENCE_NORMALIZER,
    SCHEMA_VERSION,
    describe_file,
    normalizer_relative_diff,
    reference_data_problems,
    sha256_array,
    sha256_file,
    time_summary,
)
from src.evaluation.metrics import CLIMATOLOGY_RMSE
from src.paths import (
    LINEAR_CONFIGS_DIR,
    OPTIONAL_RAW_FILES,
    RAW_FILES,
    WorkPaths,
    is_done,
    list_members,
    member_config_path,
    utc_now,
    work_paths,
    write_done,
)
from src.reproducibility import git_commit
from src.training.pipeline import spread

LOG = logging.getLogger("process")

DAY_ZERO = pd.Timestamp("2024-01-01")  # day numbers (dnum) of the linear members count from here
# Validation cuts shared by the linear members and the analysis (jadnet/kridge.py FORWARD_SETS):
# name -> (last training day or None, first validated day, last validated day).
FORWARD_SETS: dict[str, tuple[str | None, str, str]] = {
    "near": ("2024-06-15", "2024-06-17", "2024-06-30"),
    "far": ("2024-05-14", "2024-06-01", "2024-06-30"),
    "event": (None, "2024-06-01", "2024-06-08"),  # held out with a 1-day embargo, trained on both sides
    "w0420": ("2024-04-20", "2024-04-22", "2024-05-25"),
    "w0505": ("2024-05-05", "2024-05-07", "2024-06-09"),
    "w0518": ("2024-05-17", "2024-05-19", "2024-06-21"),
    "w0527": ("2024-05-26", "2024-05-28", "2024-06-30"),
}
# Validation modes of the U-Nets in the analysis (config overrides; v10b members are full-data fits).
UNET_VALIDATION_MODES: dict[str, dict[str, Any]] = {
    "near": {"data.val_days": 14, "data.embargo_hours": 24},
    "far": {"data.val_days": 30, "data.embargo_hours": 408},
    "event": {"data.holdout": ["2024-06-01", "2024-06-08"], "data.embargo_hours": 24},
}
TRAIN_EVAL_SAMPLES = 312


# ----------------------------------------------------------------------------- families
def offsets_label(
    offsets: list[int],
) -> str:
    """Short label of a context-offset set: ``k5`` for [-2..2], else ``k<n>w<max>`` (e.g. ``k9w6``, ``k9w12``).

    Args:
        offsets: Context offsets.

    Returns:
        The label.
    """
    reach = max(abs(o) for o in offsets)
    return f"k{len(offsets)}" if reach == 2 else f"k{len(offsets)}w{reach}"


def family_name(
    data: DataConfig,
) -> str:
    """Input family of a member (members of one family share every input tensor).

    Args:
        data: Data config.

    Returns:
        e.g. ``k5``, ``k5_ic``, ``k9w6_ic``, ``k9w6_ic_der``, ``k9w12_ic``.
    """
    return (
        offsets_label(data.context_offsets)
        + ("_ic" if data.initial_state else "")
        + ("_der" if data.derived_fields else "")
    )


def load_member_configs() -> dict[str, ExperimentConfig]:
    """Every member config of ``configs/members``.

    Returns:
        ``{member: config}``.

    Raises:
        CLIError: If the folder is empty.
    """
    members = list_members()
    if not members:
        raise CLIError("No member configs found in training/configs/members.")
    return {m: ExperimentConfig.model_validate(yaml.safe_load(member_config_path(m).read_text())) for m in members}


def channel_names(
    data: DataConfig,
) -> tuple[list[str], list[str]]:
    """Ordered channel names of the network input ``x`` and of the full-domain GFS input.

    Args:
        data: Data config.

    Returns:
        (x channel names, coarse channel names).
    """
    slots = [f"t{o:+d}" if o else "t" for o in data.context_offsets] + (
        ["ic(first hour of day)"] if data.initial_state else []
    )
    dynamic = [f"gfs_bilinear[{slot}].{v}_z" for slot in slots for v in VARIABLES]
    static = ["dem_z", "lat_unit", "lon_unit"] if data.use_static else []
    derived = [f"derived.{name}" for name in DERIVED_NAMES] if data.derived_fields else []
    coarse = [f"gfs_17x13[{slot}].{v}_z" for slot in slots for v in VARIABLES] if data.use_coarse_gfs else []
    return dynamic + static + derived, coarse


def features_document(
    configs: dict[str, ExperimentConfig],
) -> dict[str, Any]:
    """Content of ``features.json``.

    Args:
        configs: Member configs.

    Returns:
        The document.
    """
    families: dict[str, Any] = {}
    for member, cfg in configs.items():
        name = family_name(cfg.data)
        if name not in families:
            x_names, coarse_names = channel_names(cfg.data)
            families[name] = {
                "context_offsets": cfg.data.context_offsets,
                "initial_state": cfg.data.initial_state,
                "derived_fields": cfg.data.derived_fields,
                "use_coarse_gfs": cfg.data.use_coarse_gfs,
                "use_static": cfg.data.use_static,
                "coarse_window": cfg.data.coarse_window,
                "n_x": len(x_names),
                "n_coarse": len(coarse_names),
                "reinit_start": 4 * cfg.data.context_offsets.index(0),
                "x_channels": x_names,
                "coarse_channels": coarse_names,
                "members": [],
            }
        families[name]["members"].append(member)
    return {
        "variables": list(VARIABLES),
        "time_features": {
            "columns": ["day_of_year", "hour_utc"],
            "encoding": "sin/cos of 2*pi*(doy-1)/365.25 and 2*pi*hour/24, then an MLP (4 -> emb -> emb)",
        },
        "context_rule": "hour t+o looked up by clock; a missing hour falls back to the closest available hour "
        "between t+o and t",
        "initial_state_rule": "extra slot = first available hour of the same UTC day (00 UTC in every training day)",
        "derived_fields": {
            "names": list(DERIVED_NAMES),
            "fixed_scale": DERIVED_SCALE.tolist(),
            "note": "constant of the original code (training sd); never recomputed from data",
        },
        "static_channels": ["(dem - dem_mean) / dem_std", "latitude scaled to [-1, 1]", "longitude scaled to [-1, 1]"],
        "families": families,
        "member_family": {member: family_name(cfg.data) for member, cfg in configs.items()},
        "linear_configs": sorted(p.name for p in LINEAR_CONFIGS_DIR.glob("*.yaml")),
    }


# ----------------------------------------------------------------------------- splits
def day_numbers(
    dt: pd.DatetimeIndex,
) -> np.ndarray:
    """Days since 2024-01-01 (``dnum`` of the linear members).

    Args:
        dt: Datetime index.

    Returns:
        (N,) int64.
    """
    return np.asarray((dt.normalize() - DAY_ZERO) // pd.Timedelta(days=1), dtype=np.int64)


def forward_set_masks(
    dt: pd.DatetimeIndex,
) -> dict[str, dict[str, Any]]:
    """Scored rows, fit rows and training end of every validation cut (rule of jadnet/kridge.py and jadnet/mos.py).

    Args:
        dt: Training datetime index.

    Returns:
        ``{cut: {"idx": rows, "fit": mask, "train_end_dnum": int, ...}}``.
    """
    dnum = day_numbers(dt)
    scored = np.isin(dt.hour.to_numpy(), EVALUATION_HOURS)
    out: dict[str, dict[str, Any]] = {}
    for name, (end, lo, hi) in FORWARD_SETS.items():
        lo_d, hi_d = (pd.Timestamp(lo) - DAY_ZERO).days, (pd.Timestamp(hi) - DAY_ZERO).days
        idx = np.flatnonzero((dnum >= lo_d) & (dnum <= hi_d) & scored)
        if end:
            end_d = (pd.Timestamp(end) - DAY_ZERO).days
            fit, train_end = dnum <= end_d, end_d
        else:
            fit, train_end = (dnum < lo_d - 1) | (dnum > hi_d + 1), hi_d + 12
        out[name] = {
            "last_train_day": end,
            "first_day": lo,
            "last_day": hi,
            "idx": idx,
            "fit": fit,
            "train_end_dnum": int(train_end),
        }
    return out


def unet_validation_modes(
    dt: pd.DatetimeIndex,
) -> dict[str, Any]:
    """Train / validation periods of the U-Net validation modes (documentation; v10b uses full-data fits).

    Args:
        dt: Training datetime index.

    Returns:
        ``{mode: {overrides, train_period, val_period, n_train, n_val}}``.
    """
    out: dict[str, Any] = {}
    for name, overrides in UNET_VALIDATION_MODES.items():
        if "data.holdout" in overrides:
            start = pd.Timestamp(overrides["data.holdout"][0])
            stop = pd.Timestamp(overrides["data.holdout"][1]) + pd.Timedelta(days=1)
            gap = pd.Timedelta(hours=overrides["data.embargo_hours"])
            val_idx = np.flatnonzero((dt >= start) & (dt < stop))
            train_idx = np.flatnonzero((dt < start - gap) | (dt >= stop + gap))
        else:
            try:
                train_idx, val_idx = chronological_split(
                    dt, overrides["data.val_days"], overrides["data.embargo_hours"]
                )
            except ValueError:
                train_idx, val_idx = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        if not len(train_idx) or not len(val_idx):
            out[name] = {"overrides": overrides, "available": False, "note": "empty partition for this data"}
            continue
        out[name] = {
            "overrides": overrides,
            "train_period": f"{dt[train_idx[0]]} -> {dt[train_idx[-1]]}",
            "val_period": f"{dt[val_idx[0]]} -> {dt[val_idx[-1]]}",
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_val_scored": int(np.isin(dt.hour.to_numpy()[val_idx], EVALUATION_HOURS).sum()),
        }
    return out


def splits_document(
    train_dt: pd.DatetimeIndex,
    test_dt: pd.DatetimeIndex,
    train_eval_idx: np.ndarray,
) -> dict[str, Any]:
    """Content of ``splits.json``.

    Args:
        train_dt: Training datetime index.
        test_dt: Test datetime index.
        train_eval_idx: Rows of the per-epoch training evaluation.

    Returns:
        The document.
    """
    dnum = day_numbers(train_dt)
    cuts = forward_set_masks(train_dt)
    forward = {
        name: {
            "last_train_day": cut["last_train_day"],
            "first_day": cut["first_day"],
            "last_day": cut["last_day"],
            "n_scored_hours": int(len(cut["idx"])),
            "n_scored_days": int(len(np.unique(dnum[cut["idx"]]))),
            "n_fit_rows": int(cut["fit"].sum()),
            "train_end_dnum": cut["train_end_dnum"],
        }
        for name, cut in cuts.items()
    }
    test_scored = np.isin(test_dt.hour.to_numpy(), EVALUATION_HOURS)
    return {
        "full": {
            "description": "v10b: every U-Net and linear member is fitted on ALL training hours "
            "(no validation, no early stopping)",
            "train_rows": int(len(train_dt)),
            "val_rows": 0,
            "train_end_dnum": int(dnum.max()),
            "train_end_day": str(train_dt.max().normalize().date()),
            "test_scored_rows": int(test_scored.sum()),
            "submission_rows": int(test_scored.sum()) * 70 * 35,
        },
        "train_eval": {
            "description": "fixed training hours scored after every epoch (in-sample metric)",
            "n_rows": int(len(train_eval_idx)),
            "array": "arrays.npz:train_eval_idx",
        },
        "forward_sets": forward,
        "forward_set_rule": "scored = days in [first, last] at hours 00,03,..,21; fit = day <= last_train_day "
        "(event: day < first-1 or day > last+1); dnum = days since 2024-01-01",
        "unet_validation_modes": unet_validation_modes(train_dt),
        "eval_hours_utc": list(EVALUATION_HOURS),
    }


# ----------------------------------------------------------------------------- time index
def time_index_rows(
    split: str,
    dt: pd.DatetimeIndex,
    contexts: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """One row per hour of a series.

    Args:
        split: ``train`` or ``test``.
        dt: Datetime index.
        contexts: ``{family: (N, k) context rows}`` (IC column excluded from the fallback flag).

    Returns:
        The rows.
    """
    hours = np.asarray((dt - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1), dtype=np.int64)
    gap_before = np.concatenate([[0], np.diff(hours) - 1])
    first = first_hour_of_day(dt)
    dnum = day_numbers(dt)
    exact = {}
    for family, (offsets, context) in contexts.items():
        wanted = hours[:, None] + np.asarray(offsets)[None, :]
        exact[family] = (hours[context[:, : len(offsets)]] == wanted).all(axis=1)
    rows = []
    for i, stamp in enumerate(dt):
        row = {
            "row": i,
            "split": split,
            "time": stamp.strftime("%Y%m%d%H"),
            "hour_utc": int(stamp.hour),
            "doy": int(stamp.day_of_year),
            "dnum": int(dnum[i]),
            "is_eval": int(stamp.hour in EVALUATION_HOURS),
            "first_hour_row": int(first[i]),
            "gap_before_h": int(gap_before[i]),
        }
        row |= {f"fallback_{family}": int(not exact[family][i]) for family in contexts}
        rows.append(row)
    return rows


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write dict rows as CSV.

    Args:
        path: Output file.
        rows: Rows (same keys).
    """
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------------- tensors
def reference_series(
    train: Series,
    test: Series,
    static: StaticFields,
) -> tuple[Normalizer, PreparedSeries, PreparedSeries]:
    """Full-data normalizer and the family-independent tensors, built with the training functions.

    Args:
        train: Raw training series.
        test: Raw test series.
        static: Static grids.

    Returns:
        (normalizer, prepared train series, prepared test series), with coarse GFS and derived fields.
    """
    base = interpolate_gfs(train, static)
    train_idx = np.flatnonzero(np.ones(len(train.times), dtype=bool))
    normalizer = fit_normalizer(train, static, base, train_idx)
    cfg = DataConfig(context_offsets=[0], use_coarse_gfs=True, derived_fields=True)
    train_series = build_series(train, base, static, normalizer, cfg)
    test_series = build_series(test, interpolate_gfs(test, static), static, normalizer, cfg)
    return normalizer, train_series, test_series


def tensor_hashes(
    series: PreparedSeries,
) -> dict[str, str]:
    """SHA-256 of the family-independent tensors of a prepared series.

    Args:
        series: Prepared series.

    Returns:
        ``{tensor name: sha256}`` for base, inputs, coarse, derived and (train) residual targets.
    """
    out = {
        "base": sha256_array(series.base.numpy()),
        "inputs": sha256_array(series.inputs.numpy()),
        "static": sha256_array(series.static.numpy()),
        "time_features": sha256_array(series.time_features.numpy()),
    }
    if series.coarse is not None:
        out["coarse"] = sha256_array(series.coarse.numpy())
    if series.extra is not None:
        out["derived"] = sha256_array(series.extra.numpy())
    if series.residual_targets is not None:
        out["residual_targets"] = sha256_array(series.residual_targets.numpy())
    return out


def standardization_document(
    normalizer: Normalizer,
    static: StaticFields,
    n_rows: int,
) -> dict[str, Any]:
    """Content of ``standardization.json``.

    Args:
        normalizer: Full-data normalizer.
        static: Static grids.
        n_rows: Training rows used for the fit.

    Returns:
        The document.
    """
    values = normalizer.to_dict()
    diff = {
        key: float(np.max(np.abs(np.asarray(values[key]) - np.asarray(ref))))
        for key, ref in REFERENCE_NORMALIZER.items()
    }
    return {
        "normalizer": values,
        "fit_rows": f"all {n_rows} training rows (training.full_data = true)",
        "axes": "mean / std over time and pixels per variable, float64 accumulation; dem in float32",
        "reference_checkpoint_normalizer": REFERENCE_NORMALIZER,
        "matches_reference": values == REFERENCE_NORMALIZER,
        "max_abs_diff_vs_reference": diff,
        "max_relative_diff_vs_reference": normalizer_relative_diff(values),
        "constants": {
            "climatology_rmse": list(CLIMATOLOGY_RMSE),
            "derived_scale": DERIVED_SCALE.tolist(),
            "wrf_lat_range": [float(static.wrf_lats.min()), float(static.wrf_lats.max())],
            "wrf_lon_range": [float(static.wrf_lons.min()), float(static.wrf_lons.max())],
        },
    }


# ----------------------------------------------------------------------------- driver
def build_processed(
    paths: WorkPaths,
    force: bool = False,
    allow_other_data: bool = False,
) -> dict[str, Any]:
    """Write every file of ``processed/`` (skipped when ``processed/DONE`` exists, unless ``force``).

    Args:
        paths: Work-directory layout.
        force: Rebuild even if finished.
        allow_other_data: Accept raw files and a normalizer that differ from the competition reference.

    Returns:
        The manifest.

    Raises:
        CLIError: If the raw files are missing, or differ from the reference without ``allow_other_data``.
    """
    if is_done(paths.processed) and not force:
        LOG.info("processed/ already DONE in %s (use --force to rebuild)", paths.processed)
        return json.loads(paths.manifest.read_text())
    missing = [name for name in RAW_FILES if not paths.raw(name).is_file()]
    if missing:
        raise CLIError(f"Missing {missing} in {paths.data}. Run first: python -m src.check_data --work {paths.root}")
    if paths.processed.exists():
        shutil.rmtree(paths.processed)
    paths.processed.mkdir(parents=True)

    LOG.info("Hashing the raw files ...")
    raw_files = {
        name: describe_file(paths.raw(name), paths.root)
        for name in (*RAW_FILES, *OPTIONAL_RAW_FILES)
        if paths.raw(name).is_file()
    }
    mismatches = reference_data_problems(raw_files)
    if mismatches and not allow_other_data:
        raise CLIError(
            "The raw files are not the competition files:\n  " + "\n  ".join(mismatches)
            + f"\nPut the right files in {paths.data} and run python -m src.check_data, or pass --allow-other-data."
        )
    LOG.info("Raw files equal the competition files: %s", not mismatches)
    LOG.info("Loading train / test / static ...")
    train = load_series(paths.raw("train.npz"), with_target=True)
    test = load_series(paths.raw("test.npz"), with_target=False)
    static = load_static(paths.raw("static.npz"))
    train_dt, test_dt = parse_times(train.times), parse_times(test.times)

    LOG.info("Standardization (full-data fit) and reference tensors ...")
    normalizer, train_series, test_series = reference_series(train, test, static)
    standardization = standardization_document(normalizer, static, len(train.times))
    relative = standardization["max_relative_diff_vs_reference"]
    LOG.info(
        "Normalizer equals the reference values: %s (max relative difference %.3g)",
        standardization["matches_reference"],
        relative,
    )
    if relative > NORMALIZER_RTOL and not allow_other_data:
        raise CLIError(
            f"The fitted normalizer differs from the reference values (max relative difference {relative:.3g} > "
            f"{NORMALIZER_RTOL:g}): the training data is not the competition data. Pass --allow-other-data to go on."
        )
    hashes = {"train": tensor_hashes(train_series), "test": tensor_hashes(test_series)}
    del train_series, test_series

    configs = load_member_configs()
    features = features_document(configs)
    arrays: dict[str, np.ndarray] = {
        "first_hour_train": first_hour_of_day(train_dt),
        "first_hour_test": first_hour_of_day(test_dt),
    }
    contexts_train, contexts_test = {}, {}
    for family, spec in features["families"].items():
        data = DataConfig(context_offsets=spec["context_offsets"], initial_state=spec["initial_state"])
        arrays[f"context_{family}_train"] = member_context(train_dt, data)
        arrays[f"context_{family}_test"] = member_context(test_dt, data)
        contexts_train[family] = (spec["context_offsets"], arrays[f"context_{family}_train"])
        contexts_test[family] = (spec["context_offsets"], arrays[f"context_{family}_test"])
    for offsets in sorted({tuple(cfg.model.out_offsets) for cfg in configs.values() if len(cfg.model.out_offsets) > 1}):
        label = "_".join(f"{o:+d}" for o in offsets)
        arrays[f"target_context_{label}_train"] = context_indices(train_dt, list(offsets))
        arrays[f"target_context_{label}_test"] = context_indices(test_dt, list(offsets))
    scored_rows = np.flatnonzero(np.isin(train_dt.hour.to_numpy(), EVALUATION_HOURS))
    arrays["train_eval_idx"] = spread(scored_rows, TRAIN_EVAL_SAMPLES)
    arrays["static_channels"] = build_static(static, normalizer)

    files = {
        "standardization.json": standardization,
        "splits.json": splits_document(train_dt, test_dt, arrays["train_eval_idx"]),
        "features.json": features,
    }
    for name, document in files.items():
        (paths.processed / name).write_text(json.dumps(document, indent=2) + "\n")
    write_csv(
        paths.time_index,
        time_index_rows("train", train_dt, contexts_train) + time_index_rows("test", test_dt, contexts_test),
    )
    np.savez_compressed(paths.arrays, **arrays)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "git_commit": git_commit(),
        },
        "raw_files": raw_files,
        "time": {
            "train": time_summary(train.times),
            "test": time_summary(test.times),
            "eval_hours_utc": list(EVALUATION_HOURS),
        },
        "tensor_sha256": hashes,
        "artifacts": {path.name: sha256_file(path) for path in sorted(paths.processed.iterdir()) if path.is_file()},
    }
    paths.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    write_done(paths.processed, {"matches_reference": standardization["matches_reference"]})
    LOG.info("processed/ written to %s", paths.processed)
    return manifest


def build_static(
    static: StaticFields,
    normalizer: Normalizer,
) -> np.ndarray:
    """Static channels exactly as the training builds them.

    Args:
        static: Static grids.
        normalizer: Full-data normalizer.

    Returns:
        (3, 70, 35) float32.
    """
    return static_channels(static.dem, static.wrf_lats, static.wrf_lons, normalizer.dem_mean, normalizer.dem_std)


def main(
    argv: list[str] | None = None,
) -> int:
    """CLI entry point.

    Args:
        argv: Arguments (None = ``sys.argv[1:]``).

    Returns:
        Exit code.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.process",
        description="Build the processed/ folder of the work directory from the raw competition files."
    )
    parser.add_argument("--work", help="Work directory (default: $ANDES_WORK_DIR or /content/drive/MyDrive/andes3km)")
    parser.add_argument("--force", action="store_true", help="Rebuild processed/ even if it is DONE")
    parser.add_argument(
        "--allow-other-data", action="store_true", help="Accept raw files that differ from the competition files"
    )
    args = parser.parse_args(argv)
    configure_logging()
    manifest = build_processed(work_paths(args.work), force=args.force, allow_other_data=args.allow_other_data)
    LOG.info(
        "train %s -> %s (%d rows) | test %s -> %s (%d rows)",
        manifest["time"]["train"]["first"],
        manifest["time"]["train"]["last"],
        manifest["time"]["train"]["n_rows"],
        manifest["time"]["test"]["first"],
        manifest["time"]["test"]["last"],
        manifest["time"]["test"]["n_rows"],
    )
    return 0


if __name__ == "__main__":
    run_cli(main)
