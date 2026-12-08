from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.config import ExperimentConfig
from src.console import CLIError, configure_logging, run_cli
from src.data.dataset import TrainingData, interpolate_gfs
from src.data.io import Series, StaticFields
from src.data.store import (
    assert_normalizer_matches,
    load_manifest,
    load_raw_data,
    load_standardization,
    sha256_array,
    verify_raw_files,
)
from src.paths import (
    WorkPaths,
    invalidate_downstream,
    is_done,
    list_members,
    member_config_path,
    read_done,
    work_paths,
    write_done,
)
from src.process import family_name
from src.training.pipeline import SmokeSettings, load_member_config, run_member, spread

LOG = logging.getLogger("train_unet")
MODE_FILE = "mode.json"


def prepare_run_dir(
    run_dir: Path,
    smoke: bool,
    force: bool,
) -> bool:
    """Decide whether the member must run, cleaning stale outputs.

    Args:
        run_dir: ``runs/unets/<member>``.
        smoke: Smoke mode requested.
        force: Discard any previous output.

    Returns:
        True when training must run, False when the member is already DONE.

    Raises:
        CLIError: If a smoke run would discard an unfinished real run.
    """
    if force and run_dir.exists():
        LOG.info("--force: removing %s", run_dir)
        shutil.rmtree(run_dir)
    if is_done(run_dir, smoke=smoke):
        done = read_done(run_dir) or {}
        LOG.info(
            "%s already DONE (%s run, %s epochs). Use --force to train again.",
            run_dir.name,
            "smoke" if done.get("smoke") else "real",
            done.get("epochs", "?"),
        )
        return False
    mode_file = run_dir / MODE_FILE
    previous_smoke = json.loads(mode_file.read_text()).get("smoke") if mode_file.is_file() else None
    if smoke and previous_smoke is False:
        raise CLIError(
            f"{run_dir} holds an unfinished real run; a smoke run would discard it. "
            "Finish it (repeat the command without --smoke) or pass --force."
        )
    if previous_smoke is True and not smoke:
        LOG.info("Removing the outputs of a previous smoke run in %s", run_dir)
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    mode_file.write_text(json.dumps({"smoke": smoke}) + "\n")
    if (run_dir / "checkpoints" / "resume.pt").is_file():
        LOG.info("Found checkpoints/resume.pt: the run continues after its last completed epoch")
    return True


def consistency_check(
    cfg: ExperimentConfig,
    manifest: dict[str, Any],
    standardization: dict[str, Any],
    arrays: dict[str, np.ndarray],
    test: Series,
    static: StaticFields,
) -> Callable[[TrainingData], None]:
    """Build the read-only check run on the prepared training data, before the model is built.

    Args:
        cfg: Member config.
        manifest: ``processed/manifest.json``.
        standardization: ``processed/standardization.json``.
        arrays: ``processed/arrays.npz`` content.
        test: Raw test series.
        static: Static grids.

    Returns:
        A callable ``check(data)`` that raises :class:`CLIError` on any mismatch.
    """

    def check(
        data: TrainingData,
    ) -> None:
        """Compare the recomputed training tensors with the ``processed/`` references.

        Args:
            data: Prepared training data.

        Raises:
            CLIError: On any difference.
        """
        assert_normalizer_matches(data.normalizer, standardization["normalizer"])
        series = data.series
        expected = manifest["tensor_sha256"]["train"]
        computed = {
            "base": series.base,
            "inputs": series.inputs,
            "residual_targets": series.residual_targets,
            "time_features": series.time_features,
            "static": series.static,
        }
        if series.coarse is not None:
            computed["coarse"] = series.coarse
        if series.extra is not None:
            computed["derived"] = series.extra
        bad = [name for name, tensor in computed.items() if sha256_array(tensor.numpy()) != expected[name]]
        if sha256_array(interpolate_gfs(test, static)) != manifest["tensor_sha256"]["test"]["base"]:
            bad.append("test base")
        family = family_name(cfg.data)
        if not np.array_equal(series.context.numpy(), arrays[f"context_{family}_train"]):
            bad.append(f"context rows ({family})")
        if len(cfg.model.out_offsets) > 1:
            label = "_".join(f"{o:+d}" for o in cfg.model.out_offsets)
            if not np.array_equal(series.target_context.numpy(), arrays[f"target_context_{label}_train"]):
                bad.append("multi-hour target rows")
        if cfg.training.train_eval_samples == len(arrays["train_eval_idx"]):
            eval_rows = spread(data.train_idx[series.eval_mask[data.train_idx]], cfg.training.train_eval_samples)
            if not np.array_equal(eval_rows, arrays["train_eval_idx"]):
                bad.append("train-eval rows")
        if bad:
            raise CLIError(
                f"Recomputed tensors differ from processed/ references: {bad}. Re-run python -m src.process --force."
            )
        LOG.info("Consistency: standardization, tensors (SHA-256) and index arrays equal the processed/ references")

    return check


def train_member(
    member: str,
    paths: WorkPaths,
    smoke: bool = False,
    force: bool = False,
    device: str = "auto",
) -> dict[str, Any] | None:
    """Train one member end to end (skips it when already DONE).

    Args:
        member: Member name.
        paths: Work-directory layout.
        smoke: One epoch on a few batches.
        force: Discard previous outputs.
        device: ``auto``, ``cuda`` or ``cpu``.

    Returns:
        The metrics, or None when skipped.

    Raises:
        CLIError: If the member is unknown or the data is not processed.
    """
    config_path = member_config_path(member)
    if not config_path.is_file():
        raise CLIError(f"Unknown member '{member}'. Available: {', '.join(list_members())}")
    cfg = load_member_config(config_path)
    run_dir = paths.unet_run(member)
    if not prepare_run_dir(run_dir, smoke, force):
        return None
    manifest = load_manifest(paths)
    LOG.info("Verifying the raw files against processed/manifest.json ...")
    verify_raw_files(paths, manifest, checksum=True)
    standardization = load_standardization(paths)
    with np.load(paths.arrays) as stored:
        arrays = {key: stored[key] for key in stored.files}
    train, test, static = load_raw_data(paths, manifest)
    metrics = run_member(
        cfg,
        train,
        test,
        static,
        run_dir,
        device_name=device,
        smoke=SmokeSettings() if smoke else None,
        data_check=consistency_check(cfg, manifest, standardization, arrays, test, static),
    )
    write_done(
        run_dir,
        {
            "member": member,
            "smoke": smoke,
            "epochs": metrics["epochs"],
            "run_name": metrics["run_name"],
            "duration_min": metrics["duration_min"],
            "checkpoint": "checkpoints/best.pt",
            "predictions": "predictions.npz",
        },
    )
    resume_file = run_dir / "checkpoints" / "resume.pt"
    if resume_file.is_file():
        resume_file.unlink()  # only needed to continue an unfinished run (~300 MB per member)
        LOG.info("Removed checkpoints/resume.pt (the member is DONE; best.pt is the final checkpoint)")
    if not smoke:
        for marker in invalidate_downstream(paths):
            LOG.info("Removed %s: src.blend and src.export_bundle will use the new weights", marker)
    return metrics


def main(
    argv: list[str] | None = None,
) -> int:
    """CLI entry point.

    Args:
        argv: Arguments (None = ``sys.argv[1:]``).

    Returns:
        Exit code.

    Raises:
        CLIError: If no member is given.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.train_unet", description="Train one U-Net member of the ensemble (configs/members/<member>.yaml)."
    )
    parser.add_argument("--member", help="Member name (configs/members/<member>.yaml)")
    parser.add_argument("--work", help="Work directory (default: $ANDES_WORK_DIR or /content/drive/MyDrive/andes3km)")
    parser.add_argument(
        "--smoke", action="store_true", help="Pipeline test: 1 epoch on 4 batches (never the real member)"
    )
    parser.add_argument("--force", action="store_true", help="Delete previous outputs of the member and train again")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Device (default: auto)")
    parser.add_argument("--list", action="store_true", help="List the members and their state, then exit")
    args = parser.parse_args(argv)
    configure_logging()
    paths = work_paths(args.work)
    if args.list:
        for member in list_members():
            done = read_done(paths.unet_run(member))
            state = "-" if done is None else ("smoke" if done.get("smoke") else "DONE")
            print(f"{member:14s} {state}")
        return 0
    if not args.member:
        raise CLIError("Pass --member NAME (see --list).")
    train_member(args.member, paths, smoke=args.smoke, force=args.force, device=args.device)
    return 0


if __name__ == "__main__":
    run_cli(main)
