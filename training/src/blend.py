from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.console import CLIError, configure_logging, run_cli
from src.ensemble import blend as recipe_ops
from src.ensemble.inputs import LINEAR_MODELS, MemberRun, done_info, load_prediction, planned_runs, run_state
from src.evaluation.submission import write_submission
from src.linear.io import BUNDLE_FILE
from src.paths import ENSEMBLE_CONFIG, WorkPaths, is_done, utc_now, work_paths, write_done

LOG = logging.getLogger("blend")
SUBMISSION = "submission_v10b.csv"
FIELDS = "fields.npz"
PARTIAL_SUBMISSION = "submission_v10b_partial.csv"
PARTIAL_FIELDS = "fields_partial.npz"
REPORT = "report.json"


def parse_args(
    argv: list[str] | None,
) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments (None = ``sys.argv[1:]``).

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(prog="python -m src.blend", description="Blend the ensemble members and write the submission, the fields and the report.")
    parser.add_argument("--work", default=None, help="Work directory (default $ANDES_WORK_DIR or /content/drive/MyDrive/andes3km)")
    parser.add_argument("--recipe", type=Path, default=ENSEMBLE_CONFIG, help="Ensemble recipe (default configs/ensemble.yaml)")
    parser.add_argument("--reference", type=Path, default=None, help="Another submission CSV to compare with")
    parser.add_argument("--reference-fields", type=Path, default=None, help="Another *_fields.npz to compare with")
    parser.add_argument("--skip-id-check", action="store_true",
                        help="Write the submission without sample_submission.csv (ids built from the test times)")
    parser.add_argument("--status", action="store_true", help="Only print the training status of every member")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Smoke test: blend the available members (smoke runs included); writes *_partial files")
    parser.add_argument("--force", action="store_true", help="Blend again even if ensemble/DONE exists")
    return parser.parse_args(argv)


def describe(
    run: MemberRun,
) -> tuple[str, str, str]:
    """Epochs and duration of a run, read from its ``DONE`` marker or metrics.

    Args:
        run: The member.

    Returns:
        (state, epochs, minutes) as display strings.
    """
    state = run_state(run)
    info = done_info(run)
    metrics_file = run.folder / "metrics.json"
    if not info and metrics_file.is_file():
        try:
            info = json.loads(metrics_file.read_text())
        except json.JSONDecodeError:
            info = {}
    epochs = info.get("epochs", info.get("epoch", ""))
    minutes = info.get("duration_min", "")
    if isinstance(minutes, float):
        minutes = f"{minutes:.1f}"
    log = run.folder / "train_log.csv"
    if state == "started" and log.is_file():
        epochs = f"{max(len(log.read_text().splitlines()) - 1, 0)} so far"
    return state, str(epochs), str(minutes)


def print_status(
    runs: list[MemberRun],
) -> int:
    """Print one line per member with its state.

    Args:
        runs: Every planned member.

    Returns:
        Number of members that are not finished (real runs only).
    """
    print(f"{'component':14s} {'member':12s} {'state':8s} {'epochs':>12s} {'minutes':>8s}  folder")
    pending = 0
    for run in runs:
        state, epochs, minutes = describe(run)
        pending += state != "done"
        print(f"{run.component:14s} {run.name:12s} {state:8s} {epochs:>12s} {minutes:>8s}  {run.folder}")
    finished = len(runs) - pending
    print(f"\n{finished}/{len(runs)} members finished (real runs).", flush=True)
    if pending:
        print("Train the missing ones with the commands of notebooks/model.ipynb (each skips what is already DONE).")
    return pending


def print_api_files(
    paths: WorkPaths,
) -> None:
    """Print the state of the linear coefficient files that ``src.export_bundle`` copies into the API bundle.

    Args:
        paths: Work-directory layout.
    """
    print("\nAPI coefficient files of the linear models (needed by python -m src.export_bundle):")
    for model in LINEAR_MODELS:
        folder = paths.linear_run(model)
        state = run_state(MemberRun(model, model, folder, "", None, ""))
        exists = (folder / BUNDLE_FILE).is_file()
        print(f"  {model:12s} {state if exists else 'missing':8s} {folder / BUNDLE_FILE}"
              + ("" if exists else f"  -> python -m src.train_linear --model {model}"))
    print(flush=True)


def load_component(
    runs: list[MemberRun],
    allow_missing: bool,
    times: np.ndarray | None,
) -> tuple[list[MemberRun], list[np.ndarray], np.ndarray | None]:
    """Load the predictions of the members of one component.

    Args:
        runs: Members of the component.
        allow_missing: Skip unfinished members instead of failing (smoke mode).
        times: Valid times every prediction must have (None = take them from the first one).

    Returns:
        The used members, their predictions and the valid times.

    Raises:
        CLIError: If a member is not finished (without ``allow_missing``) or the times differ.
    """
    used, arrays = [], []
    for run in runs:
        state = run_state(run)
        if state != "done" and not (allow_missing and state == "smoke"):
            if allow_missing:
                LOG.warning("skipping %s %s (%s)", run.component, run.name, state)
                continue
            raise CLIError(f"{run.component} member '{run.name}' is {state} ({run.folder}). Train it first: {run.command}\n"
                           "Or check everything with: python -m src.blend --status")
        prediction, member_times = load_prediction(run)
        if times is None:
            times = member_times
        if not np.array_equal(member_times, times):
            raise CLIError(f"{run.predictions}: test_times differ from the other members. Retrain it with: {run.command} --force")
        LOG.info("%-13s %-12s %s %s %s", run.component, run.name, state, prediction.dtype, run.predictions)
        used.append(run)
        arrays.append(prediction)
    return used, arrays, times


def substitute(
    name: str,
    template: np.ndarray,
    nan_at_00: bool,
    times: np.ndarray,
) -> np.ndarray:
    """Placeholder for a missing linear group in smoke mode (never used for the real submission).

    Args:
        name: Group name (for the log).
        template: Array to copy (the U-Net mean).
        nan_at_00: Put NaN in the 00 UTC frames, like the MOS predictions.
        times: Valid times.

    Returns:
        A float32 copy of the template.
    """
    LOG.warning("smoke mode: %s missing, replaced by the U-Net mean", name)
    out = template.astype(np.float32).copy()
    if nan_at_00:
        out[recipe_ops.utc00_mask(times)] = np.nan
    return out


def run_blend(
    paths: WorkPaths,
    recipe: recipe_ops.Recipe,
    allow_missing: bool,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load every member and apply the recipe.

    Args:
        paths: Work-directory layout.
        recipe: The ensemble recipe.
        allow_missing: Smoke mode (blend whatever is available).

    Returns:
        The fields (blend, unet, ridge, times) and the description of the members used.

    Raises:
        CLIError: If a member is missing (without ``allow_missing``) or no U-Net is available.
    """
    runs = planned_runs(paths, recipe)
    by_component: dict[str, list[MemberRun]] = {}
    for run in runs:
        by_component.setdefault(run.component, []).append(run)

    unet_runs, unet_preds, times = [], [], None
    for family in ("unet_standard", "unet_ic"):
        used, preds, times = load_component(by_component[family], allow_missing, times)
        unet_runs += used
        unet_preds += preds
    if not unet_runs:
        raise CLIError("No U-Net member is finished. Train at least one: python -m src.train_unet --member fm30d3")
    weights = [run.weight for run in unet_runs]
    if len(unet_runs) < len(recipe.unets):
        counts = {family: sum(run.component == f"unet_{family}" for run in unet_runs) for family in ("standard", "ic")}
        weights = [recipe.family_shares[run.component.removeprefix("unet_")] / counts[run.component.removeprefix("unet_")]
                   for run in unet_runs]
        total = sum(weights)
        weights = [weight / total for weight in weights]
        LOG.warning("smoke mode: %d of %d U-Nets, family counts %s, weights renormalised", len(unet_runs), len(recipe.unets), counts)
    LOG.info("U-Net mean of %d members (weights sum %.12f)", len(unet_runs), sum(weights))
    unet = recipe_ops.unet_mean(unet_preds, weights)
    del unet_preds

    ridge_runs, ridges, times = load_component(by_component["kernel_ridge"], allow_missing, times)
    mos_runs, moss, times = load_component(by_component["mos"], allow_missing, times)
    day_runs, days, times = load_component(by_component["day_mos"], allow_missing, times)
    map_runs, maps, times = load_component(by_component["utc00_mix8"], allow_missing, times)
    ridges = [p.astype(np.float32) for p in ridges] or [substitute("kernel_ridge", unet, False, times)]
    moss = [p.astype(np.float32) for p in moss] or [substitute("mos", unet, True, times)]
    day = days[0].astype(np.float32) if days else substitute("day_mos", unet, True, times)
    lin = recipe_ops.linear_share(ridges, moss, day, recipe)
    utc00_map = maps[0].astype(np.float32) if maps else lin.copy()
    if not maps:
        LOG.warning("smoke mode: utc00_mix8 missing, the 00 UTC frames keep the linear part")
    out = recipe_ops.apply_recipe(unet, lin, utc00_map, times, recipe)
    recipe_ops.check_fields(out, recipe)
    used = unet_runs + ridge_runs + mos_runs + day_runs + map_runs
    members = [{"component": run.component, "name": run.name, "state": run_state(run), "key": run.key,
                "weight": run.weight, "predictions": str(run.predictions)} for run in used]
    # Smoke runs never make a complete blend: it would be written as the real submission and marked DONE.
    complete = len(used) == len(runs) and all(member["state"] == "done" for member in members)
    return {"blend": out, "unet": unet, "ridge": lin, "times": times}, {"members": members, "complete": complete}


def main(
    argv: list[str] | None = None,
) -> int:
    """Blend the members, write the submission, the fields and the report.

    Args:
        argv: Command-line arguments.

    Returns:
        Exit code (0 = success).

    Raises:
        CLIError: If a member or the recipe is missing.
    """
    args = parse_args(argv)
    configure_logging()
    paths = work_paths(args.work)
    if not args.recipe.is_file():
        raise CLIError(f"Recipe {args.recipe} not found (run from the training/ folder).")
    recipe = recipe_ops.load_recipe(args.recipe)
    if args.status:
        print_status(planned_runs(paths, recipe))
        print_api_files(paths)
        return 0
    out_dir = paths.ensemble
    if not args.force and not args.allow_missing and is_done(out_dir):
        LOG.info("ensemble already DONE in %s (use --force to blend again)", out_dir)
        print_summary(json.loads((out_dir / REPORT).read_text()))
        return 0
    for reference in (args.reference, args.reference_fields):
        if reference is not None and not reference.is_file():
            raise CLIError(f"Reference file {reference} not found.")
    sample = paths.raw("sample_submission.csv")
    if not sample.is_file():
        if not (args.allow_missing or args.skip_id_check):
            raise CLIError(
                f"{sample} not found: it is needed to check the ids of the submission. Put sample_submission.csv "
                f"next to train.npz and run python -m src.check_data again, or pass --skip-id-check."
            )
        LOG.warning("%s not found: the submission ids are built from the test times and NOT checked", sample)
    start = time.time()
    LOG.info("work dir %s, recipe %s (%s)", paths.root, recipe.name, args.recipe)
    fields, used = run_blend(paths, recipe, args.allow_missing)
    complete = used["complete"]
    csv_path = out_dir / (SUBMISSION if complete else PARTIAL_SUBMISSION)
    fields_path = out_dir / (FIELDS if complete else PARTIAL_FIELDS)
    sample_path = sample if sample.is_file() else None
    LOG.info("writing %s (ids %s)", csv_path, f"checked against {sample}" if sample_path else "generated from the test times")
    write_submission(fields["blend"], fields["times"], sample_path, csv_path)
    np.savez_compressed(fields_path, **fields)
    report: dict[str, Any] = {
        "recipe": recipe.name, "created_utc": utc_now(), "complete": complete, "submission": str(csv_path),
        "submission_md5": recipe_ops.file_md5(csv_path), "fields": str(fields_path),
        "n_frames": int(len(fields["times"])), "n_00utc_frames": int(recipe_ops.utc00_mask(fields["times"]).sum()),
        "ids": "checked against sample_submission.csv" if sample_path else "generated from the test times",
        "ids_checked": sample_path is not None,
        "stats": recipe_ops.field_stats(fields["blend"]), **used, "comparisons": {},
    }
    if args.reference is not None:
        report["comparisons"]["submission"] = recipe_ops.compare_submissions(csv_path, args.reference)
    if args.reference_fields is not None:
        report["comparisons"]["fields"] = recipe_ops.compare_fields(fields, args.reference_fields)
    report["duration_s"] = round(time.time() - start, 1)
    (out_dir / REPORT).write_text(json.dumps(report, indent=2) + "\n")
    if complete:
        write_done(out_dir, {"submission": csv_path.name, "md5": report["submission_md5"]})
    else:
        LOG.warning("PARTIAL blend (smoke test): %s is NOT the v10b submission", csv_path)
    print_summary(report)
    return 0


def print_summary(
    report: dict[str, Any],
) -> None:
    """Print the main lines of a blend report.

    Args:
        report: Content of ``ensemble/report.json``.
    """
    print(f"\nsubmission: {report['submission']}  (md5 {report['submission_md5']}, complete={report['complete']})")
    for var, stats in report["stats"].items():
        print(f"  {var:2s} mean {stats['mean']:10.4f}  min {stats['min']:10.4f}  max {stats['max']:10.4f}")
    submission = report.get("comparisons", {}).get("submission")
    if submission:
        print(f"vs {submission['reference']}: byte_identical={submission['byte_identical']} ids_equal={submission['ids_equal']} "
              f"max |diff| {submission['max_abs_diff']}")
    fields = report.get("comparisons", {}).get("fields")
    if fields:
        print(f"vs {fields['reference']}: " + "; ".join(f"{k} {fields[k]}" for k in ("blend", "unet", "ridge") if k in fields))
    print(flush=True)


if __name__ == "__main__":
    run_cli(main)
