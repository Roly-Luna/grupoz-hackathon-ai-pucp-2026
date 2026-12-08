from __future__ import annotations

import json
import platform
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

import numpy as np
import pandas as pd
import scipy
import yaml

from src.console import CLIError
from src.data import store
from src.paths import LINEAR_CONFIGS_DIR, WorkPaths

PREDICTIONS_FILE = "predictions.npz"
FORWARD_FILE = "forward.npz"
BUNDLE_FILE = "bundle.npz"
METRICS_FILE = "metrics.json"
LOG_FILE = "log.txt"
MODELS: tuple[str, ...] = ("kernel_ridge", "mos", "day_mos", "utc00_mix8")
VERSIONED: tuple[str, ...] = ("kernel_ridge", "mos")


@dataclass(frozen=True)
class LinearData:
    """Raw competition arrays with their stored dtypes (the linear code never converts them).

    Attributes:
        train_cube: Training GFS, shape (2935, 17, 13, 4), float32.
        train_times: Training times, ``YYYYMMDDHH`` strings.
        train_truth: Training WRF, shape (2935, 70, 35, 4), float32.
        test_cube: Test GFS, shape (792, 17, 13, 4), float32.
        test_times: Test times, ``YYYYMMDDHH`` strings.
        static: ``static.npz`` as stored (float32 coordinates, as the original code read them).
    """

    train_cube: np.ndarray
    train_times: np.ndarray
    train_truth: np.ndarray
    test_cube: np.ndarray
    test_times: np.ndarray
    static: dict[str, np.ndarray]


def load_settings(
    model: str,
) -> dict[str, Any]:
    """Read ``configs/linear/<model>.yaml``.

    Args:
        model: Linear model name.

    Returns:
        The settings.

    Raises:
        CLIError: If the file is missing.
    """
    path = LINEAR_CONFIGS_DIR / f"{model}.yaml"
    if not path.is_file():
        raise CLIError(f"{path} not found: the training/ folder is incomplete (clone it again)")
    with path.open() as handle:
        return yaml.safe_load(handle)


def load_data(
    paths: WorkPaths,
) -> LinearData:
    """Read the raw arrays through the processed feature store (``processed/manifest.json`` must exist).

    The raw files are the ones listed in the manifest; their size and SHA-256 are checked, and the time ranges
    recomputed here must equal the ones the manifest records (read-only consistency).

    Args:
        paths: Work-directory layout.

    Returns:
        The arrays.

    Raises:
        CLIError: If the manifest is missing, a raw file changed, or the times differ from the manifest.
    """
    manifest = store.load_manifest(paths)
    store.verify_raw_files(paths, manifest)
    raw = {name: paths.root / entry["path"] for name, entry in manifest["raw_files"].items()}
    print(f"reading {raw['train.npz'].parent} (checked against {paths.manifest})", flush=True)
    with np.load(raw["train.npz"]) as train:
        train_cube, train_times, train_truth = train["X"], train["times"].astype(str), train["Y"]
    with np.load(raw["test.npz"]) as test:
        test_cube, test_times = test["X"], test["times"].astype(str)
    with np.load(raw["static.npz"]) as static_file:
        static = {key: static_file[key] for key in static_file.files}
    for split, times in (("train", train_times), ("test", test_times)):
        recorded = manifest.get("time", {}).get(split)
        if recorded is not None and store.time_summary(times) != recorded:
            raise CLIError(
                f"The {split} times differ from processed/manifest.json. Re-run python -m src.process "
                f"--work {paths.root} --force."
            )
    print(
        f"train {train_cube.shape} {train_times[0]}..{train_times[-1]}, test {test_cube.shape} "
        f"{test_times[0]}..{test_times[-1]}",
        flush=True,
    )
    return LinearData(train_cube, train_times, train_truth, test_cube, test_times, static)


def peak_ram_mib() -> float:
    """Peak resident memory of this process so far (``resource.getrusage``).

    Returns:
        Mebibytes (ru_maxrss is in KiB on Linux and in bytes on macOS).
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def environment() -> dict[str, str]:
    """Library versions of the run (the originals ran on Python 3.13, numpy 2.5.5, pandas 3.1.1).

    Returns:
        Mapping name -> version.
    """
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }


class Tee:
    """Copy everything printed to stdout into a log file while the context is open."""

    def __init__(
        self,
        path: Path,
    ) -> None:
        """Prepare the tee.

        Args:
            path: Log file (overwritten).
        """
        self.path = path
        self._file: TextIO | None = None
        self._stdout: TextIO | None = None

    def __enter__(self) -> Tee:
        """Start copying stdout.

        Returns:
            The tee.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w")
        self._stdout = sys.stdout
        sys.stdout = self  # type: ignore[assignment]
        return self

    def write(
        self,
        text: str,
    ) -> int:
        """Write to stdout and to the log.

        Args:
            text: Text to write.

        Returns:
            Number of characters written.
        """
        assert self._stdout is not None and self._file is not None
        self._stdout.write(text)
        self._file.write(text)
        return len(text)

    def flush(self) -> None:
        """Flush both streams."""
        assert self._stdout is not None and self._file is not None
        self._stdout.flush()
        self._file.flush()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Restore stdout and close the log.

        Args:
            exc_type: Exception type, if any.
            exc: Exception, if any.
            traceback: Traceback, if any.
        """
        sys.stdout = self._stdout  # type: ignore[assignment]
        assert self._file is not None
        self._file.close()


class Stopwatch:
    """Wall-clock timer."""

    def __init__(self) -> None:
        """Start the timer."""
        self.start = time.time()

    def seconds(self) -> float:
        """Elapsed time.

        Returns:
            Seconds since the start.
        """
        return round(time.time() - self.start, 1)


def save_predictions(
    folder: Path,
    test: np.ndarray,
    test_times: np.ndarray,
) -> Path:
    """Write ``predictions.npz`` in the format of the original runs.

    Args:
        folder: Run folder.
        test: Prediction, shape (264, 4, 70, 35).
        test_times: Valid times of the frames (strings).

    Returns:
        Path of the file.
    """
    path = folder / PREDICTIONS_FILE
    np.savez_compressed(path, test=test.astype(np.float32), test_times=np.asarray(test_times))
    return path


def save_bundle(
    folder: Path,
    arrays: dict[str, np.ndarray],
) -> Path:
    """Write the API-format coefficient file (``np.savez``, uncompressed, keys in the given order).

    Args:
        folder: Run folder.
        arrays: The arrays (``meta`` first).

    Returns:
        Path of the file.
    """
    path = folder / BUNDLE_FILE
    tmp = folder / (BUNDLE_FILE + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return path


def prediction_summary(
    test: np.ndarray,
) -> dict[str, Any]:
    """Summary numbers of a test prediction, printed and stored in ``metrics.json``.

    Args:
        test: Prediction, shape (n, 4, 70, 35), NaN on frames the model does not predict.

    Returns:
        Frame counts, mean per variable and the RH range over the predicted frames.
    """
    predicted = ~np.isnan(test[:, 0, 0, 0])
    values = test[predicted].astype(np.float64)
    return {
        "frames": int(len(test)),
        "predicted_frames": int(predicted.sum()),
        "mean_per_variable": [round(float(x), 5) for x in values.mean((0, 2, 3))] if len(values) else [],
        "rh_range": [round(float(values[:, 0].min()), 4), round(float(values[:, 0].max()), 4)] if len(values) else [],
        "all_finite_on_predicted_frames": bool(np.isfinite(values).all()),
    }


def write_metrics(
    folder: Path,
    metrics: dict[str, Any],
) -> Path:
    """Write ``metrics.json``.

    Args:
        folder: Run folder.
        metrics: JSON-serializable content.

    Returns:
        Path of the file.
    """
    path = folder / METRICS_FILE
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return path
