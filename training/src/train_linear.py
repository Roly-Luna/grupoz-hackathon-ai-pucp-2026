from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.console import CLIError, run_cli
from src.data.preprocessing import parse_times, regrid_bilinear
from src.linear import day_mos, kernel_ridge, mos, utc00_mix8
from src.linear.common import (
    DEN,
    EVAL_HOURS,
    FORWARD_SETS,
    Timeline,
    day_numbers,
    day_of,
    forward_cut,
    join_timeline,
)
from src.linear.io import (
    FORWARD_FILE,
    LOG_FILE,
    MODELS,
    VERSIONED,
    LinearData,
    Stopwatch,
    Tee,
    environment,
    load_data,
    load_settings,
    peak_ram_mib,
    prediction_summary,
    save_bundle,
    save_predictions,
    write_metrics,
)
from src.paths import WorkPaths, invalidate_downstream, is_done, work_paths, write_done

SMOKE_DAYS = 14


@dataclass(frozen=True)
class Step:
    """One unit of work with its own run folder and DONE marker.

    Attributes:
        model: Linear model name.
        version: Member version (None for the family file or for models without versions).
        folder: Run folder.
    """

    model: str
    version: str | None
    folder: Path

    @property
    def label(self) -> str:
        """Readable name of the step.

        Returns:
            ``model/version``, ``model (API file)`` or ``model``.
        """
        return (
            f"{self.model}/{self.version}"
            if self.version
            else f"{self.model} (API file)"
            if self.model in VERSIONED
            else self.model
        )


def parse_args(
    argv: list[str] | None,
) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments (None = ``sys.argv[1:]``).

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(prog="python -m src.train_linear", description="Train the linear members of the ensemble (kernel ridge and MOS) and write their predictions.")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument(
        "--version", help="Member version (kernel_ridge: v3pt3h|v3pt3q|v3pt3e; mos: m3a|m4all|m4e|m3d|m4dir|m4l5)"
    )
    parser.add_argument("--work", help="Work directory (default $ANDES_WORK_DIR or /content/drive/MyDrive/andes3km)")
    parser.add_argument(
        "--smoke", action="store_true", help=f"Fit on the last {SMOKE_DAYS} training days only (quick test)"
    )
    parser.add_argument("--forward", action="store_true", help="Also score the 7 forward validation cuts (slower)")
    parser.add_argument("--force", action="store_true", help="Run again even if the step is DONE")
    return parser.parse_args(argv)


def plan_steps(
    paths: WorkPaths,
    model: str,
    version: str | None,
    settings: dict[str, Any],
) -> list[Step]:
    """The steps of one invocation, in order.

    Args:
        paths: Work-directory layout.
        model: Linear model name.
        version: Requested version or None.
        settings: Model settings (``configs/linear/<model>.yaml``).

    Returns:
        The steps.

    Raises:
        CLIError: If the version is unknown or given for a model without versions.
    """
    root = paths.linear_run(model)
    if model not in VERSIONED:
        if version:
            raise CLIError(f"--model {model} has no versions; drop --version {version}")
        return [Step(model, None, root)]
    versions = list(settings["versions"])
    if version:
        if version not in versions:
            raise CLIError(f"Unknown {model} version {version!r}; choose one of {versions}")
        return [Step(model, version, root / version)]
    return [Step(model, v, root / v) for v in versions] + [Step(model, None, root)]


def print_test(
    test: np.ndarray,
    test_times: np.ndarray,
) -> dict[str, Any]:
    """Print the summary line of a test prediction (as the original logs) and return it.

    Args:
        test: Prediction, shape (264, 4, 70, 35).
        test_times: Its valid times.

    Returns:
        The summary of ``prediction_summary``.
    """
    summary = prediction_summary(test)
    print(
        f"test: {test.shape} {test_times[0]}..{test_times[-1]}, {summary['predicted_frames']} predicted frames, "
        f"mean per var {summary['mean_per_variable']}, RH range {summary['rh_range']}",
        flush=True,
    )
    return summary


def score(
    name: str,
    prediction: np.ndarray,
    truth: np.ndarray,
) -> dict[str, Any]:
    """Skill of one forward cut on its predicted frames, printed like the original logs.

    Args:
        name: Cut name.
        prediction: Maps, shape (n, 4, 70, 35), NaN on frames the model does not predict.
        truth: WRF maps, shape (n, 4, 70, 35).

    Returns:
        ``{"frames", "skill", "ratios"}``.
    """
    keep = ~np.isnan(prediction[:, 0, 0, 0])
    ratios = np.sqrt(((prediction[keep].astype(np.float64) - truth[keep]) ** 2).mean((0, 2, 3))) / DEN
    result = {
        "frames": int(keep.sum()),
        "skill": round(float(1 - ratios.mean()), 6),
        "ratios": [round(float(r), 6) for r in ratios],
    }
    print(f"{name}: {result['frames']} frames, skill {result['skill']:.4f} ratios {np.round(ratios, 4)}", flush=True)
    return result


def run_forward(
    folder: Path,
    data: LinearData,
    predict: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
) -> dict[str, Any]:
    """Predict the 7 forward cuts with a member and write ``forward.npz`` (``<cut>_idx``, ``<cut>_pred``).

    Args:
        folder: Run folder.
        data: Raw arrays.
        predict: (rows, fit mask, train_end) -> prediction (len(rows), 4, 70, 35) on the training timeline.

    Returns:
        Skill per cut and their mean.
    """
    times = parse_times(data.train_times)
    days = day_numbers(times)
    scored = np.isin(times.hour.to_numpy(), EVAL_HOURS)
    out, scores = {}, {}
    for name in FORWARD_SETS:
        rows, fit, train_end = forward_cut(name, days, scored)
        prediction = predict(rows, fit, train_end).astype(np.float32)
        out[f"{name}_idx"], out[f"{name}_pred"] = rows, prediction
        scores[name] = score(name, prediction, data.train_truth[rows].transpose(0, 3, 1, 2))
    mean = round(float(np.mean([s["skill"] for s in scores.values()])), 6)
    print(f"mean over the {len(scores)} forward sets: {mean:.4f}", flush=True)
    np.savez_compressed(folder / FORWARD_FILE, **out)
    return {"cuts": scores, "mean_skill": mean}


class Trainer:
    """Runs the steps of one model with the data loaded once."""

    def __init__(
        self,
        model: str,
        settings: dict[str, Any],
        data: LinearData,
        smoke: bool,
        forward: bool,
    ) -> None:
        """Prepare the shared inputs.

        Args:
            model: Linear model name.
            settings: Model settings.
            data: Raw arrays.
            smoke: Fit on the last ``SMOKE_DAYS`` training days only.
            forward: Also score the forward cuts.
        """
        self.model, self.settings, self.data = model, settings, data
        self.smoke, self.forward = smoke, forward and not smoke
        self.smoke_days = SMOKE_DAYS if smoke else None
        self._timeline: Timeline | None = None

    @property
    def timeline(self) -> Timeline:
        """The joined train + test timeline (built on first use).

        Returns:
            The timeline (fit restricted to the smoke days in smoke mode).
        """
        if self._timeline is None:
            d = self.data
            self._timeline = join_timeline(
                d.train_cube, d.train_times, d.train_truth, d.test_cube, d.test_times, self.smoke_days
            )
            print(
                f"timeline: {len(self._timeline.times)} frames, {int(self._timeline.fit.sum())} fit rows, "
                f"{len(self._timeline.pred_idx)} scored test frames",
                flush=True,
            )
        return self._timeline

    def run(
        self,
        step: Step,
    ) -> dict[str, Any]:
        """Run one step and write its outputs (not the DONE marker).

        Args:
            step: The step.

        Returns:
            The metrics of the step.
        """
        if self.model in VERSIONED and step.version is None:
            return self.family_file(step.folder)
        return {
            "kernel_ridge": self.kernel_ridge,
            "mos": self.mos,
            "day_mos": self.day_mos,
            "utc00_mix8": self.utc00_mix8,
        }[self.model](step)

    # ------------------------------------------------------------ members

    def kernel_ridge(
        self,
        step: Step,
    ) -> dict[str, Any]:
        """One kernel ridge version (``python -m jadnet.kridge test``).

        Args:
            step: The step.

        Returns:
            The metrics.
        """
        cfg = kernel_ridge.build_versions(self.settings)[step.version]
        print(f"kernel ridge {step.version}: {len(cfg['per_target'][0]['blocks'])} predictor blocks", flush=True)
        tl, st = self.timeline, self.data.static
        test = kernel_ridge.fit_predict(tl.cube, tl.times, tl.truth, tl.fit, tl.pred_idx, st, None, cfg)
        save_predictions(step.folder, test, tl.test_times)
        metrics = {"test": print_test(test, tl.test_times)}
        if self.forward:
            times = parse_times(self.data.train_times)
            metrics["forward"] = run_forward(
                step.folder,
                self.data,
                lambda rows, fit, end: kernel_ridge.fit_predict(
                    self.data.train_cube, times, self.data.train_truth, fit, rows, st, end, cfg
                ),
            )
        return metrics

    def mos(
        self,
        step: Step,
    ) -> dict[str, Any]:
        """One local MOS version (``python -m jadnet.mos test``).

        Args:
            step: The step.

        Returns:
            The metrics.
        """
        cfg = mos.build_versions(self.settings)[step.version]
        print(f"MOS {step.version}", flush=True)
        tl, st = self.timeline, self.data.static
        test = mos.mos_fit_predict(tl.cube, tl.times, tl.truth, tl.fit, tl.pred_idx, st, None, cfg)
        save_predictions(step.folder, test, tl.test_times)
        metrics = {"test": print_test(test, tl.test_times)}
        if self.forward:
            d = self.data
            times = parse_times(d.train_times)
            base = regrid_bilinear(d.train_cube, st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"])
            metrics["forward"] = run_forward(
                step.folder,
                d,
                lambda rows, fit, end: mos.mos_fit_predict(
                    d.train_cube, times, d.train_truth, fit, rows, st, end, cfg, base=base
                ),
            )
        return metrics

    def day_mos(
        self,
        step: Step,
    ) -> dict[str, Any]:
        """The day-view MOS: test prediction (``j4_deliver.py`` test fit) and ``linear/day_mos.npz``.

        Args:
            step: The step.

        Returns:
            The metrics.
        """
        cfg = day_mos.build_config(self.settings)
        print(
            f"day-view MOS: view {self.settings['view']}, penalty multiplier {self.settings['penalty_multiplier']}",
            flush=True,
        )
        tl, st, d = self.timeline, self.data.static, self.data
        test = day_mos.view_fit_predict(tl.cube, tl.times, tl.truth, tl.fit, tl.pred_idx, st, None, cfg)
        save_predictions(step.folder, test, tl.test_times)
        metrics = {"test": print_test(test, tl.test_times)}
        rows = np.flatnonzero(tl.fit)  # training rows of the fit (all of them, or the smoke days)
        arrays = day_mos.export_arrays(
            d.train_cube[rows], parse_times(d.train_times[rows]), d.train_truth[rows], st, cfg, self.settings
        )
        metrics["bundle"] = describe_bundle(save_bundle(step.folder, arrays), arrays)
        if self.forward:
            times = parse_times(d.train_times)
            base = regrid_bilinear(d.train_cube, st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"]).astype(
                np.float32
            )
            metrics["forward"] = run_forward(
                step.folder,
                d,
                lambda rows_, fit, end: day_mos.view_fit_predict(
                    d.train_cube, times, d.train_truth, fit, rows_, st, end, cfg, base=base
                ),
            )
        return metrics

    def utc00_mix8(
        self,
        step: Step,
    ) -> dict[str, Any]:
        """The 00 UTC mix8 map: test prediction (``p1_produce.py``) and ``linear/utc00_mix8.npz``.

        Args:
            step: The step.

        Returns:
            The metrics.
        """
        members = utc00_mix8.build_members(self.settings)
        print("recipe:", self.settings["recipe"], {v: [m["name"] for m in ms] for v, ms in members.items()}, flush=True)
        tl, st = self.timeline, self.data.static
        data = utc00_mix8.Utc00Timeline(tl.cube, tl.times, tl.truth, tl.n_train, st)
        test, test_times = utc00_mix8.predict_test(data, members, self.data.test_times, self.smoke_days)
        save_predictions(step.folder, test, test_times)
        metrics = {"test": print_test(test, test_times)}
        arrays = utc00_mix8.export_arrays(data, members, self.settings["recipe"], self.smoke_days)
        metrics["bundle"] = describe_bundle(save_bundle(step.folder, arrays), arrays)
        if self.forward:
            metrics["forward"] = self.utc00_forward(step.folder, data, members)
        return metrics

    def utc00_forward(
        self,
        folder: Path,
        data: utc00_mix8.Utc00Timeline,
        members: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Score the mix8 map on the 00 UTC frames of the 7 forward cuts (``p1_produce.py`` forward part).

        Args:
            folder: Run folder.
            data: The joined 00 UTC timeline.
            members: Members per variable.

        Returns:
            Skill per cut (00 UTC frames only) and their mean.

        Raises:
            RuntimeError: If the 00 UTC rows of a cut differ from its scored rows.
        """
        times = parse_times(self.data.train_times)
        days, hours = day_numbers(times), times.hour.to_numpy()
        out, scores = {}, {}
        for name, (end, lo, hi) in FORWARD_SETS.items():
            rows, _, _ = forward_cut(name, days, np.isin(hours, EVAL_HOURS))
            d, train = data.day0, data.is_train
            fit = np.flatnonzero(train & ((d <= day_of(end)) if end else ((d < day_of(lo) - 1) | (d > day_of(hi) + 1))))
            pred = np.flatnonzero(train & (d >= day_of(lo)) & (d <= day_of(hi)))
            if not np.array_equal(data.rows0[pred], rows[hours[rows] == 0]):
                raise RuntimeError(f"{name}: the 00 UTC rows of the cut do not match its scored rows")
            maps = utc00_mix8.frames(data, members, fit, pred, day_of(end) if end else day_of(hi) + 12)
            prediction = np.full((len(rows), 4, 70, 35), np.nan, np.float32)
            prediction[hours[rows] == 0] = maps.astype(np.float32)
            out[f"{name}_idx"], out[f"{name}_pred"] = rows, prediction
            scores[name] = score(name, prediction, self.data.train_truth[rows].transpose(0, 3, 1, 2))
        mean = round(float(np.mean([s["skill"] for s in scores.values()])), 6)
        print(f"mean over the {len(scores)} forward sets (00 UTC only): {mean:.4f}", flush=True)
        np.savez_compressed(folder / FORWARD_FILE, **out)
        return {"cuts": scores, "mean_skill": mean}

    # ------------------------------------------------------------ family files

    def family_file(
        self,
        folder: Path,
    ) -> dict[str, Any]:
        """The merged API file of the kernel ridges or of the local MOS.

        Args:
            folder: The model folder.

        Returns:
            The metrics.
        """
        tl, st = self.timeline, self.data.static
        if self.model == "kernel_ridge":
            arrays = kernel_ridge.export_arrays(tl, kernel_ridge.build_versions(self.settings), st)
        else:
            arrays = mos.export_arrays(tl, mos.build_versions(self.settings), st)
        return {"bundle": describe_bundle(save_bundle(folder, arrays), arrays)}


def describe_bundle(
    path: Path,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Print and return the size and shapes of an API coefficient file.

    Args:
        path: The written file.
        arrays: Its arrays.

    Returns:
        File name, size in MiB and ``key -> [shape, dtype]``.
    """
    size = round(path.stat().st_size / 2**20, 1)
    print(f"wrote {path} ({size} MiB, {len(arrays)} arrays)", flush=True)
    return {"file": path.name, "mib": size, "arrays": {k: [list(v.shape), str(v.dtype)] for k, v in arrays.items()}}


def main(
    argv: list[str] | None = None,
) -> int:
    """Run the requested linear steps.

    Args:
        argv: Command-line arguments.

    Returns:
        Exit code 0.
    """
    args = parse_args(argv)
    paths = work_paths(args.work)
    settings = load_settings(args.model)
    steps = plan_steps(paths, args.model, args.version, settings)
    pending = []
    for step in steps:
        if not args.force and is_done(step.folder, args.smoke):
            print(f"{step.label}: DONE, skipped ({step.folder}; use --force to run it again)", flush=True)
        else:
            pending.append(step)
    if not pending:
        return 0
    trainer = Trainer(args.model, settings, load_data(paths), args.smoke, args.forward)
    for step in pending:
        step.folder.mkdir(parents=True, exist_ok=True)
        (step.folder / "DONE").unlink(missing_ok=True)
        clock = Stopwatch()
        with Tee(step.folder / LOG_FILE):
            mode = f" (smoke: last {SMOKE_DAYS} training days)" if args.smoke else ""
            print(f"=== {step.label}{mode} -> {step.folder}", flush=True)
            metrics = trainer.run(step)
            metrics |= {
                "model": step.model,
                "version": step.version,
                "smoke": args.smoke,
                "seconds": clock.seconds(),
                "peak_ram_mib": round(peak_ram_mib(), 1),
                "environment": environment(),
            }
            print(
                f"{step.label}: {metrics['seconds']} s, peak RAM of the process so far {metrics['peak_ram_mib']} MiB",
                flush=True,
            )
        write_metrics(step.folder, metrics)
        write_done(
            step.folder,
            {
                "model": step.model,
                "version": step.version,
                "smoke": args.smoke,
                "seconds": metrics["seconds"],
                "peak_ram_mib": metrics["peak_ram_mib"],
            },
        )
        if not args.smoke:
            for marker in invalidate_downstream(paths):
                print(f"{step.label}: removed {marker} (blend and bundle are rebuilt on their next run)", flush=True)
    return 0


if __name__ == "__main__":
    run_cli(main)
