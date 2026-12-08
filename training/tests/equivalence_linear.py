from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING))

from src.linear.io import (  # noqa: E402
    BUNDLE_FILE,
    FORWARD_FILE,
    LOG_FILE,
    PREDICTIONS_FILE,
    LinearData,
    Tee,
    load_settings,
    peak_ram_mib,
)
from src.train_linear import Step, Trainer  # noqa: E402

VARIABLES = ("RH", "T", "U", "V")
# Largest accepted |difference| of the test predictions per variable (the exporters' check tolerances).
PREDICTION_TOLERANCE = np.array([1e-2, 1e-3, 1e-3, 1e-3])
API_FILES = {
    "kernel_ridge": "kernel_ridge.npz",
    "mos": "mos.npz",
    "day_mos": "day_mos.npz",
    "utc00_mix8": "utc00_mix8.npz",
}


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Refit the linear members and compare them with the original runs; writes a report.")
    parser.add_argument(
        "--data", default=os.environ.get("JADNET_DATA", "data"), help="Folder with train/test/static.npz"
    )
    parser.add_argument("--runs", default=os.environ.get("JADNET_RUNS_DIR"), help="Folder of the original runs")
    parser.add_argument(
        "--analysis",
        default=os.environ.get("JADNET_ANALYSIS"),
        help="Folder of the original analysis outputs (default: <runs>/../analysis)",
    )
    parser.add_argument(
        "--bundle",
        default=os.environ.get("API_BUNDLE_DIR", str(TRAINING.parent / "app_modelo" / "artifacts")),
        help="Reference API bundle (with linear/*.npz)",
    )
    parser.add_argument("--out", required=True, help="Output folder (refitted files and report.json)")
    parser.add_argument("--families", default="kernel_ridge,mos,day_mos,utc00_mix8")
    parser.add_argument("--versions", default="", help="Restrict the kernel ridge / MOS versions (comma list); the merged API file is then skipped")
    parser.add_argument("--forward", action="store_true", help="Also refit and compare the 7 forward cuts")
    parser.add_argument("--rtol", type=float, default=1e-5, help="Relative tolerance of the coefficient arrays")
    parser.add_argument(
        "--atol-scale",
        type=float,
        default=1e-6,
        help="Absolute tolerance of an array, as a fraction of its largest reference magnitude",
    )
    args = parser.parse_args()
    if not args.runs:
        parser.error("--runs (or $JADNET_RUNS_DIR) is required")
    args.analysis = args.analysis or str(Path(args.runs).parent / "analysis")
    return args


def load_raw(
    folder: Path,
) -> LinearData:
    """Read the raw arrays with their stored dtypes (as ``src.linear.io.load_data``, without the work directory).

    Args:
        folder: Folder with ``train.npz``, ``test.npz`` and ``static.npz``.

    Returns:
        The arrays.
    """
    with np.load(folder / "train.npz") as train:
        train_cube, train_times, train_truth = train["X"], train["times"].astype(str), train["Y"]
    with np.load(folder / "test.npz") as test:
        test_cube, test_times = test["X"], test["times"].astype(str)
    with np.load(folder / "static.npz") as static_file:
        static = {key: static_file[key] for key in static_file.files}
    return LinearData(train_cube, train_times, train_truth, test_cube, test_times, static)


def reference_folder(
    family: str,
    version: str | None,
    runs: Path,
    analysis: Path,
) -> Path:
    """Folder of the original run of a member.

    Args:
        family: Linear model name.
        version: Member version (None for day_mos and utc00_mix8).
        runs: Folder of the original runs.
        analysis: Folder of the original analysis outputs.

    Returns:
        The folder.

    Raises:
        FileNotFoundError: If no original run exists.
    """
    if family == "day_mos":
        return analysis / "iv9_j7day"
    if family == "utc00_mix8":
        return analysis / "utc00r2_p1mix8"
    prefix = {"kernel_ridge": "kridge", "mos": "mos"}[family]
    found = sorted(glob.glob(str(runs / f"{prefix}{version}_full_*" / PREDICTIONS_FILE)))
    if not found:
        raise FileNotFoundError(f"no {runs}/{prefix}{version}_full_*/predictions.npz")
    return Path(found[-1]).parent


def compare_maps(
    ours: np.ndarray,
    theirs: np.ndarray,
) -> dict[str, Any]:
    """Compare two stacks of maps (NaN where a model does not predict).

    Args:
        ours: Refitted maps, shape (n, 4, 70, 35).
        theirs: Original maps of the same shape.

    Returns:
        NaN-layout equality, max |diff| per variable, bit equality and pass flag.
    """
    same_nan = bool(np.array_equal(np.isnan(ours), np.isnan(theirs)))
    keep = ~np.isnan(theirs[:, 0, 0, 0])
    diff = np.abs(ours[keep].astype(np.float64) - theirs[keep].astype(np.float64))
    worst = diff.max((0, 2, 3)) if diff.size else np.zeros(4)
    return {
        "frames": int(keep.sum()),
        "same_nan_layout": same_nan,
        "bit_identical": bool(np.array_equal(ours, theirs, equal_nan=True)),
        "max_abs_diff": dict(zip(VARIABLES, [float(x) for x in worst])),
        "passed": bool(same_nan and np.isfinite(worst).all() and (worst <= PREDICTION_TOLERANCE).all()),
    }


def compare_predictions(
    folder: Path,
    reference: Path,
) -> dict[str, Any]:
    """Compare a refitted ``predictions.npz`` with the original one.

    Args:
        folder: Refitted run folder.
        reference: Original run folder.

    Returns:
        The comparison.
    """
    with np.load(folder / PREDICTIONS_FILE) as ours, np.load(reference / PREDICTIONS_FILE) as theirs:
        same_times = bool(np.array_equal(ours["test_times"].astype(str), theirs["test_times"].astype(str)))
        result = compare_maps(ours["test"], theirs["test"])
        result |= {
            "reference": str(reference / PREDICTIONS_FILE),
            "same_times": same_times,
            "same_dtype": ours["test"].dtype == theirs["test"].dtype,
        }
    result["passed"] = bool(result["passed"] and same_times and result["same_dtype"])
    return result


def compare_forward(
    folder: Path,
    reference: Path,
) -> dict[str, Any]:
    """Compare a refitted ``forward.npz`` with the original one (keys present in both).

    Args:
        folder: Refitted run folder.
        reference: Original run folder.

    Returns:
        Per-cut comparison.
    """
    if not (reference / FORWARD_FILE).is_file():
        return {"skipped": f"{reference / FORWARD_FILE} not found", "passed": True}
    out: dict[str, Any] = {"cuts": {}}
    with np.load(folder / FORWARD_FILE) as ours, np.load(reference / FORWARD_FILE) as theirs:
        for key in sorted(set(ours.files) & set(theirs.files)):
            if key.endswith("_pred"):
                same_idx = bool(np.array_equal(ours[key[:-5] + "_idx"], theirs[key[:-5] + "_idx"]))
                out["cuts"][key[:-5]] = compare_maps(ours[key], theirs[key]) | {"same_idx": same_idx}
    out["passed"] = bool(out["cuts"]) and all(c["passed"] and c["same_idx"] for c in out["cuts"].values())
    return out


def compare_bundle(
    path: Path,
    reference: Path,
    rtol: float,
    atol_scale: float,
) -> dict[str, Any]:
    """Compare a refitted API coefficient file with the reference bundle file.

    Args:
        path: Refitted ``bundle.npz``.
        reference: Reference ``linear/<file>.npz``.
        rtol: Relative tolerance.
        atol_scale: Absolute tolerance as a fraction of the array's largest reference magnitude.

    Returns:
        Key order, metadata equality and per-array differences.
    """
    result: dict[str, Any] = {"reference": str(reference), "arrays": {}}
    with np.load(path) as ours, np.load(reference) as theirs:
        result["same_keys_in_order"] = list(ours.files) == list(theirs.files)
        if not result["same_keys_in_order"]:
            result["keys_ours"], result["keys_reference"] = list(ours.files), list(theirs.files)
        meta_ours, meta_theirs = json.loads(str(ours["meta"])), json.loads(str(theirs["meta"]))
        result["same_meta"] = meta_ours == meta_theirs
        if not result["same_meta"]:
            result["meta_ours"], result["meta_reference"] = meta_ours, meta_theirs
        ok = result["same_keys_in_order"] and result["same_meta"]
        for key in theirs.files:
            if key == "meta" or key not in ours.files:
                ok = ok and key == "meta"
                continue
            a, b = ours[key], theirs[key]
            entry: dict[str, Any] = {"same_dtype": a.dtype == b.dtype, "same_shape": a.shape == b.shape}
            if entry["same_shape"]:
                a64, b64 = a.astype(np.float64), b.astype(np.float64)
                diff = np.abs(a64 - b64)
                scale = float(np.abs(b64).max()) if b64.size else 0.0
                entry |= {
                    "bit_identical": bool(np.array_equal(a, b)),
                    "max_abs_diff": float(diff.max()) if diff.size else 0.0,
                    "max_rel_diff": float((diff / np.maximum(np.abs(b64), 1e-30)).max()) if diff.size else 0.0,
                    "reference_max_abs": scale,
                    "allclose": bool(np.allclose(a64, b64, rtol=rtol, atol=atol_scale * scale)),
                }
            entry["passed"] = bool(entry["same_dtype"] and entry["same_shape"] and entry.get("allclose", False))
            result["arrays"][key] = entry
            ok = ok and entry["passed"]
    result["passed"] = bool(ok)
    return result


def main() -> int:
    """Refit, compare and write the report.

    Returns:
        0 when every comparison passed, 1 otherwise.
    """
    args = parse_args()
    out, runs, analysis, bundle = Path(args.out), Path(args.runs), Path(args.analysis), Path(args.bundle)
    out.mkdir(parents=True, exist_ok=True)
    data = load_raw(Path(args.data))
    wanted = {v for v in args.versions.split(",") if v}
    report: dict[str, Any] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}
    for family in [f for f in args.families.split(",") if f]:
        settings = load_settings(family)
        trainer = Trainer(family, settings, data, smoke=False, forward=args.forward)
        if family in ("kernel_ridge", "mos"):
            versions = [v for v in settings["versions"] if not wanted or v in wanted]
            steps = [Step(family, v, out / family / v) for v in versions]
            if not wanted:
                steps.append(Step(family, None, out / family))
        else:
            steps = [Step(family, None, out / family)]
        for step in steps:
            step.folder.mkdir(parents=True, exist_ok=True)
            start = time.time()
            with Tee(step.folder / LOG_FILE):
                print(f"=== {step.label}", flush=True)
                trainer.run(step)
            entry: dict[str, Any] = {
                "seconds": round(time.time() - start, 1),
                "peak_ram_mib_process": round(peak_ram_mib(), 1),
            }
            try:
                if step.version is not None or family in ("day_mos", "utc00_mix8"):
                    reference = reference_folder(family, step.version, runs, analysis)
                    entry["predictions"] = compare_predictions(step.folder, reference)
                    if args.forward:
                        entry["forward"] = compare_forward(step.folder, reference)
                if step.version is None:
                    entry["bundle"] = compare_bundle(
                        step.folder / BUNDLE_FILE, bundle / "linear" / API_FILES[family], args.rtol, args.atol_scale
                    )
            except (OSError, KeyError, ValueError) as error:  # a missing or unreadable reference is a failed comparison
                entry["error"] = {"message": f"{type(error).__name__}: {error}", "passed": False}
            entry["passed"] = all(v["passed"] for k, v in entry.items() if isinstance(v, dict))
            report["results"][step.label] = entry
            print(json.dumps({step.label: entry}, indent=1, default=str)[:6000], flush=True)
            (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    report["passed"] = all(e["passed"] for e in report["results"].values())
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print("EQUIVALENCE", "PASSED" if report["passed"] else "FAILED", f"-> {out / 'report.json'}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
