from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

from src.console import CLIError, configure_logging, run_cli
from src.ensemble import export
from src.ensemble.blend import load_recipe
from src.ensemble.compare import compare_bundle
from src.ensemble.inputs import MemberRun, planned_runs, run_state
from src.linear.io import BUNDLE_FILE
from src.paths import CONFIGS_DIR, ENSEMBLE_CONFIG, WorkPaths, is_done, read_done, utc_now, work_paths, write_done

LOG = logging.getLogger("export_bundle")
FINAL_CHECKPOINT = Path("checkpoints") / "best.pt"
FROST_SOURCE = CONFIGS_DIR / export.FROST_FILE
PARTIAL_BUNDLE = "bundle_partial"


def parse_args(
    argv: list[str] | None,
) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments (None = ``sys.argv[1:]``).

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(prog="python -m src.export_bundle", description="Export the inference bundle of the ensemble (U-Nets, linear members and manifest) for the model API.")
    parser.add_argument("--work", default=None, help="Work directory (default $ANDES_WORK_DIR or /content/drive/MyDrive/andes3km)")
    parser.add_argument("--recipe", type=Path, default=ENSEMBLE_CONFIG, help="Ensemble recipe (default configs/ensemble.yaml)")
    parser.add_argument("--reference-bundle", type=Path, default=None,
                        help="Bundle to compare with, e.g. a copy of app_modelo/artifacts (report in ensemble/export/)")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Smoke test: export the available members (smoke runs included) into bundle_partial/")
    parser.add_argument("--force", action="store_true", help="Export again even if the bundle is DONE")
    return parser.parse_args(argv)


def linear_source(
    paths: WorkPaths,
    component: str,
) -> Path:
    """API-format file of one linear component, written by ``src.train_linear``.

    Args:
        paths: Work-directory layout.
        component: Manifest component name (``kernel_ridge``, ``local_mos``, ``day_mos``, ``utc00_map``).

    Returns:
        ``runs/linear/<model>/bundle.npz``.
    """
    return paths.linear_run(export.LINEAR_SOURCES[component]) / BUNDLE_FILE


def folder_state(
    folder: Path,
) -> str:
    """State of a run folder.

    Args:
        folder: Run folder.

    Returns:
        ``done``, ``smoke`` (finished smoke run), ``started`` or ``missing``.
    """
    done = read_done(folder)
    if done is not None:
        return "smoke" if done.get("smoke", False) else "done"
    return "started" if folder.exists() else "missing"


def available_inputs(
    paths: WorkPaths,
    unets: list[MemberRun],
    allow_missing: bool,
) -> tuple[list[MemberRun], list[str]]:
    """Check the inputs; fail with the commands that produce the missing ones (or skip them in smoke mode).

    Args:
        paths: Work-directory layout.
        unets: The 28 U-Net members.
        allow_missing: Smoke mode (smoke runs are accepted, missing members are skipped).

    Returns:
        The U-Nets and the linear components to export.

    Raises:
        CLIError: If an input is missing (without ``allow_missing``), or static.npz / frost_sigma.json is missing.
    """
    accepted = ("done", "smoke") if allow_missing else ("done",)
    problems, ready_unets, ready_linear = [], [], []
    for run in unets:
        state = run_state(run)
        if state in accepted and (run.folder / FINAL_CHECKPOINT).is_file():
            ready_unets.append(run)
        else:
            problems.append(f"U-Net {run.name}: {state} -> {run.command}")
    for component, model in export.LINEAR_SOURCES.items():
        source = linear_source(paths, component)
        if source.is_file() and folder_state(source.parent) in accepted:
            ready_linear.append(component)
        else:
            problems.append(f"{model}: {source} {folder_state(source.parent)} -> python -m src.train_linear --model {model}")
    fatal = []
    if not paths.raw("static.npz").is_file():
        fatal.append(f"{paths.raw('static.npz')} missing -> python -m src.check_data")
    if not FROST_SOURCE.is_file():
        fatal.append(f"{FROST_SOURCE} missing (it ships with training/configs) -> update the clone")
    if fatal or (problems and not allow_missing):
        problems = fatal + ([] if allow_missing else problems)
        raise CLIError("The bundle needs every member. Missing:\n  " + "\n  ".join(problems)
                       + "\nCheck the status with: python -m src.blend --status")
    for problem in problems:
        LOG.warning("smoke mode, skipped: %s", problem)
    if not ready_unets and not ready_linear:
        raise CLIError("Nothing to export: no U-Net or linear model is finished.")
    return ready_unets, ready_linear


def build_bundle(
    paths: WorkPaths,
    unets: list[MemberRun],
    linear: list[str],
    family: dict[str, str],
    target: Path,
) -> list[dict[str, Any]]:
    """Write the bundle files into ``target``.

    Args:
        paths: Work-directory layout.
        unets: U-Net members in blend order.
        linear: Linear components to copy (manifest component names).
        family: Member name -> family (``standard`` or ``ic``).
        target: Empty folder to fill.

    Returns:
        The entries of ``members.json``.
    """
    export.copy_file(paths.raw("static.npz"), target / "static.npz")
    unet_dir = target / export.UNETS_DIR
    unet_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for run in unets:
        member = export.ExportMember(run.name, family[run.name], float(run.weight), run.folder / FINAL_CHECKPOINT)
        entries.append(export.export_unet(member, unet_dir))
    export.write_members(entries, unet_dir)
    total = sum((unet_dir / entry["file"]).stat().st_size for entry in entries)
    LOG.info("%d U-Nets, %.1f MiB; weights sum %.12f", len(entries), total / 2**20, sum(e["weight"] for e in entries))
    for component in linear:
        source, relative = linear_source(paths, component), export.LINEAR_FILES[component]
        export.copy_file(source, target / relative)
        LOG.info("%-12s %s -> %s (%.1f MiB)", component, source, relative, (target / relative).stat().st_size / 2**20)
    if len(linear) == len(export.LINEAR_FILES):
        export.write_manifest(target)
    else:
        LOG.warning("smoke mode: manifest.json not written (it needs the four linear files)")
    export.copy_file(FROST_SOURCE, target / export.FROST_FILE)
    return entries


def main(
    argv: list[str] | None = None,
) -> int:
    """Export the bundle.

    Args:
        argv: Command-line arguments.

    Returns:
        Exit code (0 = success, 1 = the comparison with the reference bundle found differences).

    Raises:
        CLIError: If an input is missing.
    """
    args = parse_args(argv)
    configure_logging()
    paths = work_paths(args.work)
    recipe = load_recipe(args.recipe)
    marker_dir = paths.export_marker
    bundle = paths.root / PARTIAL_BUNDLE if args.allow_missing else paths.bundle
    if not args.force and not args.allow_missing and is_done(marker_dir) and bundle.is_dir():
        LOG.info("bundle already DONE in %s (use --force to export again)", bundle)
    else:
        unets = [run for run in planned_runs(paths, recipe) if run.component.startswith("unet_")]
        ready_unets, ready_linear = available_inputs(paths, unets, args.allow_missing)
        start = time.time()
        tmp = bundle.with_name(bundle.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        family = {member.name: member.family for member in recipe.unets}
        entries = build_bundle(paths, ready_unets, ready_linear, family, tmp)
        if bundle.exists():
            shutil.rmtree(bundle)
        tmp.rename(bundle)
        files = export.file_inventory(bundle)
        LOG.info("bundle written to %s: %d files, %.2f GiB, %.0f s", bundle, len(files),
                 sum(f["bytes"] for f in files) / 2**30, time.time() - start)
        if args.allow_missing:
            LOG.warning("PARTIAL bundle (smoke test): %s is NOT the v10b bundle", bundle)
        else:
            write_done(marker_dir, {"bundle": str(bundle), "members": len(entries)})
    code = 0
    if args.reference_bundle is not None:
        if not args.reference_bundle.is_dir():
            raise CLIError(f"Reference bundle {args.reference_bundle} not found.")
        LOG.info("comparing %s with %s", bundle, args.reference_bundle)
        report = compare_bundle(bundle, args.reference_bundle)
        report["created_utc"] = utc_now()
        marker_dir.mkdir(parents=True, exist_ok=True)
        (marker_dir / "compare_report.json").write_text(json.dumps(report, indent=2) + "\n")
        LOG.info("comparison ok=%s (details in %s)", report["ok"], marker_dir / "compare_report.json")
        code = 0 if report["ok"] else 1
    if not args.allow_missing:
        print(f"\nInstall it in the API (from the repository root, after downloading {bundle}):\n"
              "  mv app_modelo/artifacts app_modelo/artifacts_backup && cp -r <downloaded bundle> app_modelo/artifacts\n",
              flush=True)
    return code


if __name__ == "__main__":
    run_cli(main)
