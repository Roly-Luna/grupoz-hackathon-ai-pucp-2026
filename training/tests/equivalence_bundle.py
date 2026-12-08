from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_ROOT.parent
sys.path.insert(0, str(TRAINING_ROOT))

from src import blend as blend_cli  # noqa: E402
from src import export_bundle as export_cli  # noqa: E402
from src.ensemble import export  # noqa: E402
from src.ensemble.blend import load_recipe  # noqa: E402
from src.ensemble.inputs import PREDICTIONS_FILE, linear_folder  # noqa: E402
from src.paths import RAW_FILES, WorkPaths, write_done  # noqa: E402

# One unit of the 4th decimal of the CSV; the slack absorbs the float error of parsing "x.xxxx" strings
# (a one-unit flip measures as 1.0000000000331966e-04).
CSV_TOLERANCE = 1e-4 + 1e-9
DAY_MOS_RUN = "iv9_j7day"
UTC00_RUN = "utc00r2_p1mix8"
LINEAR_PREFIX = {"kernel_ridge": "kridge", "mos": "mos"}


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        The parsed arguments.
    """
    env = os.environ.get
    submissions = REPO_ROOT / "submissions"
    parser = argparse.ArgumentParser(description="Equivalence test of the exported bundle against the reference submission.")
    parser.add_argument("--out", type=Path, required=True, help="Output folder (work dir + report)")
    parser.add_argument("--runs-dir", type=Path, default=Path(env("JADNET_RUNS_DIR", REPO_ROOT / "artifacts/modal_volume/runs")))
    parser.add_argument("--analysis-dir", type=Path,
                        default=Path(env("JADNET_ANALYSIS", REPO_ROOT / "artifacts/modal_volume/analysis")))
    parser.add_argument("--data-dir", type=Path, default=Path(env("JADNET_DATA", REPO_ROOT / "data")))
    parser.add_argument("--reference-csv", type=Path, default=submissions / "final_blend_v10b_mix8_day_w13.csv")
    parser.add_argument("--reference-fields", type=Path, default=submissions / "final_blend_v10b_mix8_day_w13_fields.npz")
    parser.add_argument("--reference-bundle", type=Path, default=Path(env("API_BUNDLE_DIR", REPO_ROOT / "app_modelo/artifacts")))
    parser.add_argument("--linear-bundle-dir", type=Path, default=None,
                        help="Folder with linear/{kernel_ridge,mos,day_mos,utc00_mix8}.npz to export (default: reference bundle)")
    return parser.parse_args()


def link(
    target: Path,
    link_path: Path,
) -> None:
    """Create (or replace) a symlink.

    Args:
        target: Existing file or folder.
        link_path: Symlink to create.

    Raises:
        FileNotFoundError: If the target does not exist.
    """
    if not target.exists():
        raise FileNotFoundError(target)
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    link_path.symlink_to(target.resolve())


def latest_run(
    runs_dir: Path,
    prefix: str,
) -> Path:
    """Latest ``<prefix>_full*`` run folder (``sorted(glob)[-1]``, as analysis/blend_common.py and 50_build_final_v10.py).

    Args:
        runs_dir: Folder of the original runs.
        prefix: Run prefix such as ``kridgev3pt3h`` or ``mosm3a``.

    Returns:
        The run folder.

    Raises:
        FileNotFoundError: If no run matches.
    """
    found = sorted(glob.glob(str(runs_dir / f"{prefix}_full*" / PREDICTIONS_FILE)))
    if not found:
        raise FileNotFoundError(f"no {prefix}_full* run in {runs_dir}")
    return Path(found[-1]).parent


def map_work_dir(
    args: argparse.Namespace,
    paths: WorkPaths,
) -> dict[str, Any]:
    """Build the work directory from the original runs.

    Args:
        args: Command-line arguments.
        paths: Layout of the temporary work directory.

    Returns:
        Description of every mapped input (for the report).
    """
    recipe = load_recipe()
    mapped: dict[str, Any] = {"unets": {}, "linear": {}}
    for name in (*RAW_FILES, "sample_submission.csv"):
        if (args.data_dir / name).is_file():
            link(args.data_dir / name, paths.raw(name))
    for member in recipe.unets:
        source = args.runs_dir / member.source_run
        folder = paths.unet_run(member.name)
        link(source / PREDICTIONS_FILE, folder / PREDICTIONS_FILE)
        link(source / "checkpoints", folder / "checkpoints")
        write_done(folder, {"mapped_from": str(source)})
        mapped["unets"][member.name] = str(source)
    linear_config = yaml.safe_load((TRAINING_ROOT / "configs" / "ensemble.yaml").read_text())["linear"]
    for model, versions in (("kernel_ridge", recipe.ridge_versions), ("mos", recipe.mos_versions)):
        for version, expected in zip(versions, linear_config[model]["source_runs"], strict=True):
            source = latest_run(args.runs_dir, f"{LINEAR_PREFIX[model]}{version}")
            if source.name != expected:
                print(f"WARNING: latest {model} {version} run is {source.name}, ensemble.yaml names {expected}", flush=True)
            folder = linear_folder(paths, model, version)
            link(source / PREDICTIONS_FILE, folder / PREDICTIONS_FILE)
            write_done(folder, {"mapped_from": str(source)})
            mapped["linear"][f"{model}/{version}"] = str(source)
    for model, run in (("day_mos", DAY_MOS_RUN), ("utc00_mix8", UTC00_RUN)):
        source = args.analysis_dir / run
        folder = linear_folder(paths, model, None)
        link(source / PREDICTIONS_FILE, folder / PREDICTIONS_FILE)
        mapped["linear"][model] = str(source)
    linear_bundle = args.linear_bundle_dir or args.reference_bundle
    for component, relative in export.LINEAR_FILES.items():
        target = export_cli.linear_source(paths, component)
        link(linear_bundle / relative, target)
        mapped["linear"][f"api:{component}"] = str(linear_bundle / relative)
    for model in ("day_mos", "utc00_mix8", "kernel_ridge", "mos"):
        write_done(paths.linear_run(model), {"mapped_from": "original runs"})
    mapped["linear_api_files_from"] = str(linear_bundle)
    return mapped


def count_differing_cells(
    path: Path,
    reference: Path,
) -> dict[str, int]:
    """Number of CSV values that differ from the reference, per variable (rows aligned by id).

    Args:
        path: New submission CSV.
        reference: Reference submission CSV.

    Returns:
        Mapping variable -> number of differing rows, plus ``rows``.
    """
    import pandas as pd

    new, ref = pd.read_csv(path), pd.read_csv(reference)
    counts = {var: int((new[var].to_numpy() != ref[var].to_numpy()).sum()) for var in new.columns if var != "id"}
    return counts | {"rows": len(ref)}


def main() -> int:
    """Run the equivalence test.

    Returns:
        Exit code: 0 if every check passes.
    """
    args = parse_args()
    start = time.time()
    paths = WorkPaths(args.out.resolve() / "work")
    report: dict[str, Any] = {"mapped": map_work_dir(args, paths)}
    blend_args = ["--work", str(paths.root), "--force"]
    if args.reference_csv.is_file():
        blend_args += ["--reference", str(args.reference_csv)]
    if args.reference_fields.is_file():
        blend_args += ["--reference-fields", str(args.reference_fields)]
    print("== blend", blend_args, flush=True)
    blend_cli.main(blend_args)
    blend_report = json.loads((paths.ensemble / blend_cli.REPORT).read_text())
    report["blend"] = blend_report
    submission = blend_report["comparisons"].get("submission")
    if submission and submission["ids_equal"]:
        submission["cells_differing"] = count_differing_cells(paths.ensemble / blend_cli.SUBMISSION, args.reference_csv)
    blend_ok = bool(submission) and submission["ids_equal"] and all(
        diff <= CSV_TOLERANCE for diff in submission["max_abs_diff"].values())
    print("== export_bundle", flush=True)
    export_code = export_cli.main(["--work", str(paths.root), "--force", "--reference-bundle", str(args.reference_bundle)])
    compare = json.loads((paths.ensemble / "export" / "compare_report.json").read_text())
    report["export"] = compare
    files_ok = all(result["passed"] for result in compare["files"].values())
    # frost_sigma.json is not a training product; a reference bundle written before it was added may lack it.
    extra_ok = set(compare["only_in_bundle"]) <= {export.FROST_FILE}
    report["checks"] = {"blend_submission_within_1e-4": blend_ok,
                        "blend_submission_byte_identical": bool(submission) and submission["byte_identical"],
                        "bundle_equal": files_ok and extra_ok and not compare["only_in_reference"],
                        "bundle_compare_exit_code": export_code}
    report["passed"] = report["checks"]["blend_submission_within_1e-4"] and report["checks"]["bundle_equal"]
    report["duration_s"] = round(time.time() - start, 1)
    out = args.out / "equivalence_bundle_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["checks"], indent=2))
    if submission:
        print("submission max |diff|:", submission["max_abs_diff"], "byte identical:", submission["byte_identical"],
              "differing values:", submission.get("cells_differing"))
    fields = blend_report["comparisons"].get("fields")
    if fields:
        print("fields max |diff|:", {k: fields[k] for k in ("blend", "unet", "ridge") if k in fields})
    failed = {name: result for name, result in compare["files"].items() if not result["passed"]}
    print("bundle files differing:", json.dumps(failed, indent=1) if failed else "none",
          "| only in bundle:", compare["only_in_bundle"], "| only in reference:", compare["only_in_reference"])
    print(f"{'PASSED' if report['passed'] else 'FAILED'} in {report['duration_s']} s; report {out}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
