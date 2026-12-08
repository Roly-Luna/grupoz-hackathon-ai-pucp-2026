from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.console import CLIError
from src.data.io import Series, StaticFields, load_series, load_static
from src.data.preprocessing import Normalizer, parse_times
from src.paths import RAW_FILES, WorkPaths

SCHEMA_VERSION = 1

# Expected content of the competition files (checked by src.check_data).
EXPECTED_KEYS: dict[str, tuple[str, ...]] = {
    "train.npz": ("X", "Y", "times"),
    "test.npz": ("X", "times"),
    "static.npz": ("dem", "wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons"),
}
EXPECTED_ROWS: dict[str, int] = {"train.npz": 2935, "test.npz": 792}
GFS_SHAPE: tuple[int, int, int] = (17, 13, 4)
WRF_SHAPE: tuple[int, int, int] = (70, 35, 4)

# SHA-256 of the competition files the models are trained on. src.check_data and src.process refuse other files
# unless --allow-other-data is given.
REFERENCE_SHA256: dict[str, str] = {
    "train.npz": "f5120b7a7cf5661e8e4143a726f2d22d13905d11d878afb60c8ff5cd02444844",
    "test.npz": "97894492e5caae72e45b09f0d4d8bd87e03c12e5029f33d276b353870aa5c0bd",
    "static.npz": "0e181ff372a9a33fdbbcede81da6ddd2da8208f15b94594d78d3f10464852165",
    "sample_submission.csv": "507d20c815b09f253b43696dc611312355672f1552d2b313e940b32f7f0ca6a7",
}
# Largest relative difference accepted between the fitted normalizer and REFERENCE_NORMALIZER (other numpy builds
# may differ in the last bits; different data differs by far more).
NORMALIZER_RTOL = 1e-9

# Normalizer stored in all 28 v10b checkpoints (checkpoint["normalizer"]); the full-data fit must reproduce it.
REFERENCE_NORMALIZER: dict[str, Any] = {
    "input_mean": [73.96624760286376, 282.7522235431791, -0.09089097211438583, -0.03859660507273493],
    "input_std": [15.710425231595867, 5.4980715997946135, 1.6954616123869857, 1.1524521555652842],
    "residual_mean": [-0.33738027323590597, 0.15996415682385737, -0.2133195337492635, -0.3174757942775655],
    "residual_std": [14.51468611745725, 3.518019089140547, 2.438260263412866, 2.3550575921653754],
    "dem_mean": 3457.23095703125,
    "dem_std": 1120.677978515625,
    "coarse_mean": [79.25449598001958, 288.37955083247687, -0.44062001942872414, 1.0601359218489481],
    "coarse_std": [15.791325984848061, 7.353560992748676, 1.8195605053625508, 2.4198523282949176],
}


def sha256_file(
    path: Path,
    chunk: int = 1 << 22,
) -> str:
    """SHA-256 of a file, read in chunks.

    Args:
        path: File.
        chunk: Read size in bytes.

    Returns:
        Hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(
    array: np.ndarray,
) -> str:
    """SHA-256 of an array's dtype, shape and C-order bytes.

    Args:
        array: The array.

    Returns:
        Hex digest.
    """
    digest = hashlib.sha256(f"{array.dtype.str}{array.shape}".encode())
    digest.update(np.ascontiguousarray(array).data)  # buffer view: no copy of large arrays
    return digest.hexdigest()


def npz_headers(
    path: Path,
) -> dict[str, dict[str, Any]]:
    """Shapes and dtypes of the arrays of an ``.npz`` file, read from the headers only (no data loaded).

    Args:
        path: The npz file.

    Returns:
        ``{key: {"shape": [...], "dtype": "..."}}``.

    Raises:
        CLIError: If the file is not a valid npz archive.
    """
    out: dict[str, dict[str, Any]] = {}
    try:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.endswith(".npy"):
                    continue
                with archive.open(name) as handle:
                    version = np.lib.format.read_magic(handle)
                    reader = (
                        np.lib.format.read_array_header_1_0
                        if version == (1, 0)
                        else np.lib.format.read_array_header_2_0
                    )
                    shape, _, dtype = reader(handle)
                out[name.removesuffix(".npy")] = {"shape": list(shape), "dtype": dtype.str}
    except (zipfile.BadZipFile, ValueError, OSError) as error:
        raise CLIError(
            f"{path} is not a valid .npz file ({error}). Download it again from the competition page."
        ) from error
    return out


def describe_file(
    path: Path,
    root: Path,
) -> dict[str, Any]:
    """Manifest entry of one raw file.

    Args:
        path: The file.
        root: Work directory (paths are stored relative to it).

    Returns:
        Relative path, size, SHA-256 and (for npz) array headers.
    """
    entry: dict[str, Any] = {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if path.suffix == ".npz":
        entry["arrays"] = npz_headers(path)
    return entry


def validate_raw_layout(
    name: str,
    arrays: dict[str, dict[str, Any]],
    strict_rows: bool = True,
) -> list[str]:
    """Check the keys and shapes of one raw npz against the competition format.

    Args:
        name: File name (``train.npz``, ``test.npz`` or ``static.npz``).
        arrays: Output of :func:`npz_headers`.
        strict_rows: Also require the known number of hours (2935 train, 792 test).

    Returns:
        Problems found (empty when valid).
    """
    problems = [f"{name}: missing key '{key}'" for key in EXPECTED_KEYS[name] if key not in arrays]
    if problems:
        return problems
    if name == "static.npz":
        expected = {"dem": [70, 35], "wrf_lats": [70], "wrf_lons": [35], "gfs_lats": [17], "gfs_lons": [13]}
        return [
            f"{name}: '{k}' has shape {arrays[k]['shape']}, expected {v}"
            for k, v in expected.items()
            if arrays[k]["shape"] != v
        ]
    rows = arrays["X"]["shape"][0]
    if arrays["X"]["shape"][1:] != list(GFS_SHAPE):
        problems.append(f"{name}: X has shape {arrays['X']['shape']}, expected (N, 17, 13, 4)")
    if arrays["times"]["shape"] != [rows]:
        problems.append(f"{name}: times has shape {arrays['times']['shape']}, expected ({rows},)")
    if "Y" in EXPECTED_KEYS[name] and arrays["Y"]["shape"] != [rows, *WRF_SHAPE]:
        problems.append(f"{name}: Y has shape {arrays['Y']['shape']}, expected ({rows}, 70, 35, 4)")
    if strict_rows and rows != EXPECTED_ROWS[name]:
        problems.append(
            f"{name}: {rows} hours, expected {EXPECTED_ROWS[name]} (pass --allow-other-data for other data)"
        )
    return problems


def reference_data_problems(
    files: dict[str, dict[str, Any]],
) -> list[str]:
    """Compare the SHA-256 of the raw files with :data:`REFERENCE_SHA256`.

    Args:
        files: ``{file name: entry}`` with a ``sha256`` key (see :func:`describe_file`); absent files are ignored.

    Returns:
        One message per file whose checksum differs (empty when every file is the reference one).
    """
    return [
        f"{name}: SHA-256 {entry['sha256'][:12]}..., expected {REFERENCE_SHA256[name][:12]}..."
        for name, entry in files.items()
        if name in REFERENCE_SHA256 and entry["sha256"] != REFERENCE_SHA256[name]
    ]


def normalizer_relative_diff(
    values: dict[str, Any],
) -> float:
    """Largest relative difference between a fitted normalizer and :data:`REFERENCE_NORMALIZER`.

    Args:
        values: ``Normalizer.to_dict()`` of the fit.

    Returns:
        max over every statistic of ``|value - reference| / |reference|``.
    """
    return max(
        float(np.max(np.abs(np.asarray(values[key], np.float64) - np.asarray(ref)) / np.abs(np.asarray(ref))))
        for key, ref in REFERENCE_NORMALIZER.items()
    )


def load_manifest(
    paths: WorkPaths,
) -> dict[str, Any]:
    """Read ``processed/manifest.json``.

    Args:
        paths: Work-directory layout.

    Returns:
        The manifest.

    Raises:
        CLIError: If it does not exist (with the command that creates it).
    """
    if not paths.manifest.is_file():
        raise CLIError(
            f"{paths.manifest} not found. Run first:\n  python -m src.check_data --work {paths.root}\n"
            f"  python -m src.process --work {paths.root}\n(or the notebook notebooks/processing.ipynb)."
        )
    return json.loads(paths.manifest.read_text())


def verify_raw_files(
    paths: WorkPaths,
    manifest: dict[str, Any],
    checksum: bool = True,
) -> None:
    """Check that the raw files still match the manifest (size, and SHA-256 when ``checksum``).

    Args:
        paths: Work-directory layout.
        manifest: Loaded manifest.
        checksum: Also recompute the SHA-256 (a few seconds on Drive).

    Raises:
        CLIError: If a file is missing or changed since ``src.process`` ran.
    """
    for name in RAW_FILES:
        entry = manifest["raw_files"][name]
        path = paths.root / entry["path"]
        if not path.is_file():
            raise CLIError(
                f"{path} is listed in the manifest but missing. Run python -m src.check_data --work {paths.root}."
            )
        if path.stat().st_size != entry["size_bytes"] or (checksum and sha256_file(path) != entry["sha256"]):
            raise CLIError(
                f"{path} changed since processed/ was built. Re-run python -m src.process --work {paths.root} --force."
            )


def load_raw_data(
    paths: WorkPaths,
    manifest: dict[str, Any],
) -> tuple[Series, Series, StaticFields]:
    """Load train, test and static through the manifest paths.

    Args:
        paths: Work-directory layout.
        manifest: Loaded manifest.

    Returns:
        (train series, test series, static fields).
    """
    raw = manifest["raw_files"]
    train = load_series(paths.root / raw["train.npz"]["path"], with_target=True)
    test = load_series(paths.root / raw["test.npz"]["path"], with_target=False)
    static = load_static(paths.root / raw["static.npz"]["path"])
    return train, test, static


def load_standardization(
    paths: WorkPaths,
) -> dict[str, Any]:
    """Read ``processed/standardization.json``.

    Args:
        paths: Work-directory layout.

    Returns:
        The stored standardization (``normalizer`` key holds the Normalizer dict).

    Raises:
        CLIError: If it is missing.
    """
    if not paths.standardization.is_file():
        raise CLIError(f"{paths.standardization} not found. Run python -m src.process --work {paths.root}.")
    return json.loads(paths.standardization.read_text())


def assert_normalizer_matches(
    normalizer: Normalizer,
    stored: dict[str, Any],
) -> None:
    """Exact equality of a recomputed normalizer and the stored one (read-only consistency check).

    Args:
        normalizer: Normalizer computed by the training.
        stored: ``standardization.json["normalizer"]``.

    Raises:
        CLIError: Listing the fields that differ.
    """
    computed = normalizer.to_dict()
    diff = [key for key in computed if computed[key] != stored.get(key)]
    if diff:
        raise CLIError(
            f"The standardization computed by the training differs from processed/standardization.json in {diff}. "
            "The raw data or the code changed: re-run python -m src.process --force."
        )


def time_summary(
    times: np.ndarray,
) -> dict[str, Any]:
    """First / last hour, row count, days and gaps of a time series.

    Args:
        times: ``YYYYMMDDHH`` strings.

    Returns:
        The summary.
    """
    dt = parse_times(times)
    hours = np.asarray((dt - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1), dtype=np.int64)
    steps = np.diff(hours)
    gaps = [
        {"after": dt[i].strftime("%Y%m%d%H"), "before": dt[i + 1].strftime("%Y%m%d%H"), "missing_hours": int(step - 1)}
        for i, step in enumerate(steps)
        if step > 1
    ]
    return {
        "first": dt[0].strftime("%Y%m%d%H"),
        "last": dt[-1].strftime("%Y%m%d%H"),
        "n_rows": int(len(dt)),
        "n_days": int(dt.normalize().nunique()),
        "monotonic": bool(dt.is_monotonic_increasing),
        "duplicates": int(dt.duplicated().sum()),
        "missing_hours": int(sum(g["missing_hours"] for g in gaps)),
        "gaps": gaps,
    }
