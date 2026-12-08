from __future__ import annotations

import argparse
import contextlib
import gc
import json
import re
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# ----------------------------------------------------------------------------- setup
TRAIN_DEVICE = "cpu"  # device of the training checks c, e, s (--train-device); CPU is deterministic everywhere


def setup_paths(
    repo: Path,
) -> None:
    """Make ``jadnet`` (repo root) and ``src`` (``training/``) importable.

    Args:
        repo: Repository root.
    """
    for path in (repo, repo / "training"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def member_source(
    repo: Path,
    member: str,
) -> str:
    """Original run folder of a member: its ``source_run`` in ``configs/ensemble.yaml``.

    Args:
        repo: Repository root.
        member: Member name.

    Returns:
        The run folder name.

    Raises:
        ValueError: If the recipe does not list the member.
    """
    recipe = yaml.safe_load((repo / "training" / "configs" / "ensemble.yaml").read_text())
    for family in ("standard", "ic"):
        for entry in recipe["unet"][family]:
            if entry["name"] == member:
                return entry["source_run"]
    raise ValueError(f"{member}: not listed in configs/ensemble.yaml")


def header_parameters(
    repo: Path,
    member: str,
) -> int:
    """Parameter count of the original run, from the YAML header.

    Args:
        repo: Repository root.
        member: Member name.

    Returns:
        The count.
    """
    text = (repo / "training" / "configs" / "members" / f"{member}.yaml").read_text()
    return int(re.search(r"([\d,]+) parameters", text).group(1).replace(",", ""))


class Report:
    """Collects PASS / FAIL results and details."""

    def __init__(self) -> None:
        """Start empty."""
        self.results: list[dict[str, Any]] = []

    def add(
        self,
        check: str,
        name: str,
        ok: bool,
        **details: Any,
    ) -> None:
        """Record and print one result.

        Args:
            check: Check letter.
            name: Item (member, family ...).
            ok: Passed.
            **details: Extra values for the report.
        """
        self.results.append({"check": check, "item": name, "ok": bool(ok), **details})
        extra = ", ".join(f"{k}={v}" for k, v in details.items() if not isinstance(v, (list, dict)))
        print(f"[{check}] {'PASS' if ok else 'FAIL'} {name} {extra}", flush=True)

    def guard(
        self,
        check: str,
        name: str,
        fn: Callable[[], None],
    ) -> None:
        """Run one check item; an exception is a FAIL with its traceback.

        Args:
            check: Check letter.
            name: Item.
            fn: The check body (records its own results).
        """
        try:
            fn()
        except Exception as error:  # noqa: BLE001 - every failure must reach the report
            self.add(check, name, False, error=repr(error), traceback=traceback.format_exc())

    @property
    def ok(self) -> bool:
        """True when every result passed."""
        return all(r["ok"] for r in self.results)


def tensors_equal(
    a: dict[str, torch.Tensor],
    b: dict[str, torch.Tensor],
) -> tuple[bool, list[str]]:
    """Key order and bitwise equality of two tensor dicts.

    Args:
        a: First dict.
        b: Second dict.

    Returns:
        (equal, keys that differ).
    """
    if list(a) != list(b):
        return False, ["<key list differs>"]
    bad = [
        k for k in a if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype or not torch.equal(a[k].cpu(), b[k].cpu())
    ]
    return not bad, bad


# ----------------------------------------------------------------------------- (a) config
def check_config(
    report: Report,
    repo: Path,
    runs: Path,
    members: list[str],
) -> None:
    """(a) Member YAML == original config_resolved.yaml == best.pt config.

    Args:
        report: Report.
        repo: Repository root.
        runs: Original run folders.
        members: Members to check.
    """
    from jadnet.config import ExperimentConfig as OldConfig

    from src.config import load_config

    for member in members:

        def body(member: str = member) -> None:
            run = runs / member_source(repo, member)
            old = OldConfig.model_validate(yaml.safe_load((run / "config_resolved.yaml").read_text())).model_dump(
                mode="json"
            )
            new = load_config(repo / "training" / "configs" / "members" / f"{member}.yaml").model_dump(mode="json")
            same_ckpt = None
            ckpt = run / "checkpoints" / "best.pt"
            if ckpt.is_file():
                stored = torch.load(ckpt, map_location="cpu", weights_only=True)["config"]
                same_ckpt = OldConfig.model_validate(stored).model_dump(mode="json") == new
            report.add(
                "a",
                member,
                old == new and same_ckpt is not False,
                yaml_equals_resolved=old == new,
                yaml_equals_checkpoint=same_ckpt,
            )

        report.guard("a", member, body)


# ----------------------------------------------------------------------------- (b) model
def fixed_batch(
    in_ch: int,
    coarse_ch: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic input batch with 00 UTC and other hours.

    Args:
        in_ch: Channels of x.
        coarse_ch: Channels of the coarse input.

    Returns:
        (x, time, coarse).
    """
    gen = torch.Generator().manual_seed(1234)
    x = torch.randn(4, in_ch, 70, 35, generator=gen)
    time_features = torch.tensor([[183.0, 0.0], [183.0, 3.0], [200.0, 12.0], [215.0, 21.0]])
    coarse = torch.randn(4, coarse_ch, 17, 13, generator=gen)
    return x, time_features, coarse


def check_model(
    report: Report,
    repo: Path,
    runs: Path,
    members: list[str],
) -> None:
    """(b) Same construction, parameter count, strict checkpoint load and bitwise forward.

    Args:
        report: Report.
        repo: Repository root.
        runs: Original run folders.
        members: Members to check.
    """
    from jadnet.config import ExperimentConfig as OldConfig
    from jadnet.models.jadnet import build_model as old_build

    from src.config import load_config
    from src.models.jadnet import build_model as new_build
    from src.models.jadnet import count_parameters

    for member in members:

        def body(member: str = member) -> None:
            new_cfg = load_config(repo / "training" / "configs" / "members" / f"{member}.yaml")
            old_cfg = OldConfig.model_validate(new_cfg.model_dump(mode="json"))
            state = torch.load(
                runs / member_source(repo, member) / "checkpoints" / "best.pt", map_location="cpu", weights_only=True
            )
            in_ch, coarse_ch = int(state["in_channels"]), int(state["coarse_channels"])
            torch.manual_seed(7)
            old = old_build(in_ch, 4, old_cfg.model, coarse_ch)
            torch.manual_seed(7)
            new = new_build(in_ch, 4, new_cfg.model, coarse_ch)
            same_params = [n for n, _ in old.named_parameters()] == [n for n, _ in new.named_parameters()]
            same_init, bad_init = tensors_equal(old.state_dict(), new.state_dict())
            n_new = count_parameters(new)
            old.load_state_dict(state["model"], strict=True)
            new.load_state_dict(state["model"], strict=True)
            old.eval()
            new.eval()
            x, tf, coarse = fixed_batch(in_ch, coarse_ch)
            with torch.no_grad():
                same_forward = torch.equal(old(x, tf, coarse), new(x, tf, coarse))
                if len(new_cfg.model.out_offsets) > 1:
                    old.all_slots = new.all_slots = True
                    same_forward &= torch.equal(old(x, tf, coarse), new(x, tf, coarse))
            ok = same_params and same_init and n_new == header_parameters(repo, member) and same_forward
            report.add(
                "b",
                member,
                ok,
                parameters=n_new,
                same_param_order=same_params,
                same_init=same_init,
                bad_init_keys=bad_init[:5],
                same_forward=same_forward,
            )
            del old, new, state
            gc.collect()

        report.guard("b", member, body)


# ----------------------------------------------------------------------------- data helpers
def load_both(
    data_dir: Path,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Load train / test / static with the old and the new loaders.

    Args:
        data_dir: Folder with the competition files.

    Returns:
        (old train, old test, old static, new train, new test, new static).
    """
    from jadnet.config import DataConfig as OldData
    from jadnet.data import io as old_io

    from src.data import io as new_io

    cfg = OldData()
    old = (old_io.load_train(data_dir, cfg), old_io.load_test(data_dir, cfg), old_io.load_static(data_dir, cfg))
    new = (
        new_io.load_series(data_dir / "train.npz", True),
        new_io.load_series(data_dir / "test.npz", False),
        new_io.load_static(data_dir / "static.npz"),
    )
    return (*old, *new)


def subset(
    series: Any,
    rows: slice,
    cls: type,
) -> Any:
    """Rows of a Series (old or new class).

    Args:
        series: The series.
        rows: Row slice.
        cls: Series class to build.

    Returns:
        The subset.
    """
    return cls(gfs=series.gfs[rows], times=series.times[rows], wrf=None if series.wrf is None else series.wrf[rows])


def prepared_equal(
    old: Any,
    new: Any,
) -> list[str]:
    """Fields of two PreparedSeries that differ.

    Args:
        old: Old PreparedSeries.
        new: New PreparedSeries.

    Returns:
        Names of differing fields.
    """
    bad = [] if old.times.equals(new.times) else ["times"]
    for name in (
        "base",
        "inputs",
        "context",
        "time_features",
        "static",
        "coarse",
        "targets",
        "residual_targets",
        "extra",
        "target_context",
    ):
        a, b = getattr(old, name), getattr(new, name)
        if (a is None) != (b is None) or (a is not None and (a.dtype != b.dtype or not torch.equal(a, b))):
            bad.append(name)
    return bad


def family_members(
    repo: Path,
) -> dict[str, str]:
    """One representative member per input family (+ the multi-hour and hour-window variants).

    Args:
        repo: Repository root.

    Returns:
        ``{label: member}``.
    """
    return {
        "k5": "fm30d3",
        "k5_ic": "fic",
        "k9w6_ic": "ficctx",
        "k9w6_ic_der": "ficctxder",
        "k9w12_ic": "ficw12",
        "k5_multi_hour": "fmo3",
        "k5_hour_window2": "fhw2",
        "k5_hour_window1": "fhw1",
    }


# ----------------------------------------------------------------------------- (d) data
def check_data(
    report: Report,
    repo: Path,
    runs: Path,
    data_dir: Path,
) -> None:
    """(d) Prepared tensors, normalizer, 00 UTC map, test tensors and mixup samples, old vs new.

    Args:
        report: Report.
        repo: Repository root.
        runs: Original run folders.
        data_dir: Competition data folder.
    """
    from jadnet.data.dataset import DownscalingDataset as OldDataset
    from jadnet.data.dataset import prepare_test_data as old_test
    from jadnet.data.dataset import prepare_training_data as old_prepare
    from jadnet.pipeline import fit_reinit_map as old_reinit

    from src.config import load_config
    from src.data.dataset import DownscalingDataset as NewDataset
    from src.data.dataset import prepare_test_data as new_test
    from src.data.dataset import prepare_training_data as new_prepare
    from src.training.pipeline import fit_reinit_map as new_reinit

    otrain, otest, ostatic, ntrain, ntest, nstatic = load_both(data_dir)
    report.add(
        "d",
        "raw arrays",
        np.array_equal(otrain.gfs, ntrain.gfs)
        and np.array_equal(otrain.wrf, ntrain.wrf)
        and np.array_equal(otrain.times, ntrain.times)
        and np.array_equal(otest.gfs, ntest.gfs)
        and all(
            np.array_equal(getattr(ostatic, f), getattr(nstatic, f))
            for f in ("dem", "wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")
        ),
    )
    for label, member in family_members(repo).items():

        def body(label: str = label, member: str = member) -> None:
            cfg = load_config(repo / "training" / "configs" / "members" / f"{member}.yaml")
            from jadnet.config import ExperimentConfig as OldConfig

            ocfg = OldConfig.model_validate(cfg.model_dump(mode="json"))
            od = old_prepare(otrain, ostatic, ocfg.data, full_data=True, out_offsets=ocfg.model.out_offsets)
            nd = new_prepare(ntrain, nstatic, cfg.data, out_offsets=cfg.model.out_offsets)
            bad = prepared_equal(od.series, nd.series)
            same_idx = np.array_equal(od.train_idx, nd.train_idx) and np.array_equal(od.val_idx, nd.val_idx)
            same_norm = od.normalizer.to_dict() == nd.normalizer.to_dict()
            state = torch.load(
                runs / member_source(repo, member) / "checkpoints" / "best.pt", map_location="cpu", weights_only=True
            )
            norm_vs_ckpt = nd.normalizer.to_dict() == state["normalizer"]
            omap = old_reinit(od.series, od.train_idx, ocfg.model.reinit_tau_days, ocfg.model.reinit_ridge)
            nmap = new_reinit(nd.series, nd.train_idx, cfg.model.reinit_tau_days, cfg.model.reinit_ridge)
            key = (
                "reinit_coef"
                if "reinit_coef" in state["model"]
                else next(k for k in state["model"] if k.endswith("reinit_coef"))
            )
            map_vs_ckpt = torch.equal(nmap, state["model"][key])
            ots = old_test(otest, ostatic, od.normalizer, ocfg.data, None, ocfg.model.out_offsets)
            nts = new_test(ntest, nstatic, nd.normalizer, cfg.data, cfg.model.out_offsets)
            bad_test = prepared_equal(ots, nts)
            t = cfg.training
            multi = len(cfg.model.out_offsets) > 1
            ods = OldDataset(
                od.series,
                od.train_idx,
                t.mixup_alpha,
                t.mixup_extrapolate,
                t.mixup_max_days,
                t.mixup_hour_window,
                multi,
            )
            nds = NewDataset(
                nd.series,
                nd.train_idx,
                t.mixup_alpha,
                t.mixup_extrapolate,
                t.mixup_max_days,
                t.mixup_hour_window,
                multi,
            )
            items = np.linspace(0, len(ods) - 1, 40).astype(int).tolist()
            torch.manual_seed(99)
            osamples = [ods[i] for i in items]
            torch.manual_seed(99)
            nsamples = [nds[i] for i in items]
            same_samples = all(tensors_equal(a, b)[0] for a, b in zip(osamples, nsamples, strict=True))
            ok = (
                not bad
                and same_idx
                and same_norm
                and norm_vs_ckpt
                and torch.equal(omap, nmap)
                and map_vs_ckpt
                and not bad_test
                and same_samples
            )
            report.add(
                "d",
                f"{label} ({member})",
                ok,
                train_fields_differ=bad,
                test_fields_differ=bad_test,
                same_idx=same_idx,
                same_normalizer=same_norm,
                normalizer_equals_checkpoint=norm_vs_ckpt,
                reinit_map_equal=bool(torch.equal(omap, nmap)),
                reinit_map_equals_checkpoint=map_vs_ckpt,
                mixup_samples_equal=same_samples,
            )
            del od, nd, ots, nts, ods, nds, osamples, nsamples, state
            gc.collect()

        report.guard("d", label, body)


# ----------------------------------------------------------------------------- (c) training
def run_old(
    member_yaml: Path,
    data_dir: Path,
    work: Path,
    train_rows: slice,
    test_rows: slice,
    epochs: int,
    overrides: list[str] | None = None,
) -> Path:
    """Original ``run_training`` on a subset, CPU, MLflow in a temp sqlite store.

    Args:
        member_yaml: Member YAML (parsed by jadnet.config).
        data_dir: Competition data folder.
        work: Temporary artifacts folder.
        train_rows: Training rows.
        test_rows: Test rows.
        epochs: Epochs.
        overrides: Extra ``key=value`` config overrides.

    Returns:
        The run folder.
    """
    import jadnet.pipeline as old_pipeline
    from jadnet.config import RuntimeSettings, parse_config
    from jadnet.data.io import Series as OldSeries

    cfg = parse_config(member_yaml.read_text(), [f"training.epochs={epochs}", *(overrides or [])])
    full_train, full_test = old_pipeline.load_train, old_pipeline.load_test
    saved = (old_pipeline.load_train, old_pipeline.load_test, old_pipeline.write_submission)
    old_pipeline.load_train = lambda d, c: subset(full_train(d, c), train_rows, OldSeries)
    old_pipeline.load_test = lambda d, c: subset(full_test(d, c), test_rows, OldSeries)
    # The subset has fewer hours than sample_submission.csv: skip the id check, leave an empty file for MLflow.
    old_pipeline.write_submission = lambda predictions, times, sample, output: Path(output).write_text("")
    try:
        settings = RuntimeSettings(
            data_dir=data_dir, artifacts_dir=work, device=TRAIN_DEVICE, mlflow_tracking_uri=f"sqlite:///{work / 'mlflow.db'}"
        )
        summary = old_pipeline.run_training(cfg, settings, "equivalence")
    finally:
        old_pipeline.load_train, old_pipeline.load_test, old_pipeline.write_submission = saved
    return Path(summary["run_dir"])


def run_new(
    member_yaml: Path,
    data_dir: Path,
    run_dir: Path,
    train_rows: slice,
    test_rows: slice,
    epochs: int,
    interrupt_after: int | None = None,
    overrides: list[str] | None = None,
) -> Path:
    """New ``run_member`` on a subset, CPU (optionally interrupted after an epoch, then resumed).

    Args:
        member_yaml: Member YAML.
        data_dir: Competition data folder.
        run_dir: Output folder.
        train_rows: Training rows.
        test_rows: Test rows.
        epochs: Epochs.
        interrupt_after: Stop after this epoch, then resume in a second call.
        overrides: Extra ``key=value`` config overrides.

    Returns:
        The run folder.
    """
    from src.config import parse_config
    from src.data.io import Series, load_series, load_static
    from src.training import pipeline

    cfg = parse_config(member_yaml.read_text(), [f"training.epochs={epochs}", *(overrides or [])])
    train = subset(load_series(data_dir / "train.npz", True), train_rows, Series)
    test = subset(load_series(data_dir / "test.npz", False), test_rows, Series)
    static = load_static(data_dir / "static.npz")
    if interrupt_after is None:
        pipeline.run_member(cfg, train, test, static, run_dir, device_name=TRAIN_DEVICE)
        return run_dir
    original = pipeline.epoch_logger

    def interrupting(folder: Path) -> Callable[[list, list], None]:
        inner = original(folder)

        def callback(history: list, steps: list) -> None:
            inner(history, steps)
            if len(history) == interrupt_after:
                raise KeyboardInterrupt

        return callback

    pipeline.epoch_logger = interrupting
    try:
        with contextlib.suppress(KeyboardInterrupt):
            pipeline.run_member(cfg, train, test, static, run_dir, device_name=TRAIN_DEVICE)
    finally:
        pipeline.epoch_logger = original
    pipeline.run_member(cfg, train, test, static, run_dir, device_name=TRAIN_DEVICE)
    return run_dir


def compare_runs(
    a: Path,
    b: Path,
) -> dict[str, Any]:
    """Compare best.pt weights, epoch metrics and predictions of two run folders.

    Args:
        a: First run folder.
        b: Second run folder.

    Returns:
        Comparison details (``ok`` = everything bitwise equal).
    """
    ca = torch.load(a / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    cb = torch.load(b / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    same_weights, bad = tensors_equal(ca["model"], cb["model"])
    ma = {k: v for k, v in ca["metrics"].items() if k != "epoch_time_s"}
    mb = {k: v for k, v in cb["metrics"].items() if k != "epoch_time_s"}
    pa, pb = np.load(a / "predictions.npz"), np.load(b / "predictions.npz")
    same_pred = pa.files == pb.files and all(np.array_equal(pa[k], pb[k]) for k in pa.files)
    max_diff = (
        max(
            float(np.abs(pa[k].astype(np.float64) - pb[k].astype(np.float64)).max())
            for k in pa.files
            if k != "test_times"
        )
        if pa.files == pb.files
        else None
    )
    same_extra = (
        ca["normalizer"] == cb["normalizer"] and ca["epoch"] == cb["epoch"] and ca["in_channels"] == cb["in_channels"]
    )
    return {
        "ok": same_weights and ma == mb and same_pred and same_extra,
        "same_weights": same_weights,
        "differing_weights": bad[:5],
        "same_epoch_metrics": ma == mb,
        "metrics_a": ma,
        "metrics_b": mb,
        "same_predictions": same_pred,
        "prediction_keys": pa.files,
        "max_abs_pred_diff": max_diff,
        "same_checkpoint_metadata": same_extra,
    }


def check_training(
    report: Report,
    repo: Path,
    data_dir: Path,
    members: list[str],
    subset_days: int,
) -> None:
    """(c) One deterministic CPU epoch, original pipeline vs new pipeline.

    Args:
        report: Report.
        repo: Repository root.
        data_dir: Competition data folder.
        members: Members to train.
        subset_days: Training days of the subset.
    """
    train_rows, test_rows = slice(0, 24 * subset_days), slice(0, 72)
    for member in members:

        def body(member: str = member) -> None:
            member_yaml = repo / "training" / "configs" / "members" / f"{member}.yaml"
            with tempfile.TemporaryDirectory() as tmp:
                t0 = time.perf_counter()
                old_dir = run_old(member_yaml, data_dir, Path(tmp) / "old", train_rows, test_rows, 1)
                t1 = time.perf_counter()
                new_dir = run_new(member_yaml, data_dir, Path(tmp) / "new", train_rows, test_rows, 1)
                t2 = time.perf_counter()
                result = compare_runs(old_dir, new_dir)
            report.add("c", member, result.pop("ok"), old_s=round(t1 - t0, 1), new_s=round(t2 - t1, 1), **result)

        report.guard("c", member, body)


def check_resume(
    report: Report,
    repo: Path,
    data_dir: Path,
    member: str,
    subset_days: int,
) -> None:
    """(e) Interrupted + resumed run == uninterrupted run (new code, CPU, 2 workers).

    Args:
        report: Report.
        repo: Repository root.
        data_dir: Competition data folder.
        member: Member to train.
        subset_days: Training days of the subset.
    """
    train_rows, test_rows = slice(0, 24 * subset_days), slice(0, 72)

    def body() -> None:
        member_yaml = repo / "training" / "configs" / "members" / f"{member}.yaml"
        with tempfile.TemporaryDirectory() as tmp:
            full = run_new(member_yaml, data_dir, Path(tmp) / "full", train_rows, test_rows, 2)
            resumed = run_new(member_yaml, data_dir, Path(tmp) / "resumed", train_rows, test_rows, 2, interrupt_after=1)
            result = compare_runs(full, resumed)
        report.add("e", member, result.pop("ok"), **result)

    report.guard("e", member, body)


# ----------------------------------------------------------------------------- (s) synthetic training
TINY_OVERRIDES = [
    "model.base_channels=8",
    "model.channel_mults=[1,2]",
    "model.num_res_blocks=1",
    "model.attention_levels=[1]",
    "model.attention_heads=2",
    "model.emb_dim=16",
    "model.norm_groups=4",
    "model.coarse_channels=8",
    "training.train_eval_samples=24",
    "inference.batch_size=16",
]
SYNTHETIC_MEMBERS = "fm30d3,fic,ficctxder,ficw12,fmo3,fgsk,fhw2,fm30d2tw,fpix,fpos32"


def write_synthetic_data(
    folder: Path,
) -> Path:
    """Synthetic competition files (11 training days with a 3-hour gap, 3 test days, real grid shapes).

    Args:
        folder: Output folder.

    Returns:
        The folder.
    """
    import pandas as pd

    rng = np.random.default_rng(0)
    scale, mean = np.array([15.0, 5.0, 2.0, 2.0], np.float32), np.array([70.0, 285.0, 0.0, 0.0], np.float32)

    def series(start: str, days: int, target: bool, drop: tuple[int, ...]) -> dict[str, np.ndarray]:
        times = pd.date_range(start, periods=24 * days, freq="h").delete(list(drop))
        out = {
            "X": (rng.standard_normal((len(times), 17, 13, 4)) * scale + mean).astype(np.float32),
            "times": np.array(times.strftime("%Y%m%d%H"), dtype="<U10"),
        }
        if target:
            out["Y"] = (rng.standard_normal((len(times), 70, 35, 4)) * scale + mean).astype(np.float32)
        return out

    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "train.npz", **series("2024-02-18", 11, True, (30, 31, 32)))
    np.savez(folder / "test.npz", **series("2024-07-02", 3, False, ()))
    np.savez(
        folder / "static.npz",
        dem=rng.uniform(100, 5800, (70, 35)).astype(np.float32),
        wrf_lats=np.linspace(-10.2642, -8.4031, 70).astype(np.float32),
        wrf_lons=np.linspace(-78.033, -77.1036, 35).astype(np.float32),
        gfs_lats=np.linspace(-7.25, -11.25, 17).astype(np.float32),
        gfs_lons=np.linspace(-79.0, -76.0, 13).astype(np.float32),
    )
    (folder / "sample_submission.csv").write_text("id,RH,T,U,V\n")  # only its existence is checked
    return folder


def check_synthetic(
    report: Report,
    repo: Path,
    members: list[str],
) -> None:
    """(s) Original vs new pipeline, 2 epochs, tiny network, synthetic data (runs anywhere, no competition data).

    Same configs as the members except the network size, so every training branch (mixup and its hour window,
    initial state, derived fields, multi-hour head + test_mo, gskill, towers, pixel head, position channels) runs
    through both pipelines with the members' seed, workers (2), EMA and schedule.

    Args:
        report: Report.
        repo: Repository root.
        members: Members whose configs are used.
    """
    for member in members:

        def body(member: str = member) -> None:
            member_yaml = repo / "training" / "configs" / "members" / f"{member}.yaml"
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = write_synthetic_data(Path(tmp) / "data")
                rows = slice(None)
                old_dir = run_old(member_yaml, data_dir, Path(tmp) / "old", rows, rows, 2, TINY_OVERRIDES)
                new_dir = run_new(member_yaml, data_dir, Path(tmp) / "new", rows, rows, 2, None, TINY_OVERRIDES)
                result = compare_runs(old_dir, new_dir)
            report.add("s", member, result.pop("ok"), **result)

        report.guard("s", member, body)


# ----------------------------------------------------------------------------- (g) stored predictions
def check_predictions(
    report: Report,
    repo: Path,
    runs: Path,
    data_dir: Path,
    members: list[str],
    device_name: str,
) -> None:
    """(g) New inference on each original best.pt vs the stored predictions.npz.

    Args:
        report: Report.
        repo: Repository root.
        runs: Original run folders.
        data_dir: Competition data folder.
        members: Members to check.
        device_name: ``cuda`` reproduces the original AMP inference.
    """
    from src.config import load_config
    from src.data.dataset import prepare_test_data
    from src.data.io import load_series, load_static
    from src.data.preprocessing import Normalizer
    from src.evaluation.predict import ResidualDecoder
    from src.models.jadnet import build_model
    from src.reproducibility import resolve_device
    from src.training.pipeline import predict_indices, predict_overlapping

    device = resolve_device(device_name)
    test, static = load_series(data_dir / "test.npz", False), load_static(data_dir / "static.npz")
    for member in members:

        def body(member: str = member) -> None:
            cfg = load_config(repo / "training" / "configs" / "members" / f"{member}.yaml")
            run = runs / member_source(repo, member)
            state = torch.load(run / "checkpoints" / "best.pt", map_location=device, weights_only=True)
            normalizer = Normalizer.from_dict(state["normalizer"])
            model = build_model(state["in_channels"], 4, cfg.model, state["coarse_channels"]).to(device)
            model.load_state_dict(state["model"])
            series = prepare_test_data(test, static, normalizer, cfg.data, cfg.model.out_offsets)
            idx = np.flatnonzero(series.eval_mask)
            decoder = ResidualDecoder(normalizer, device, cfg.inference.clip_rh)
            ours = {"test": predict_indices(model, series, idx, decoder, cfg, device).numpy()}
            if len(cfg.model.out_offsets) > 1:
                ours["test_mo"] = predict_overlapping(model, series, idx, decoder, cfg, device).numpy()
            stored = np.load(run / "predictions.npz")
            diffs = {
                k: np.abs(ours[k].astype(np.float64) - stored[k]).max(axis=(0, 2, 3)).round(5).tolist() for k in ours
            }
            mean_diffs = {
                k: np.abs(ours[k].astype(np.float64) - stored[k]).mean(axis=(0, 2, 3)).round(6).tolist() for k in ours
            }
            bitwise = all(np.array_equal(ours[k], stored[k]) for k in ours)
            same_times = np.array_equal(test.times[idx], stored["test_times"])
            # On CUDA (fp16 autocast, as the original) the result must be bitwise; on CPU (fp32) only close.
            worst = max(max(v) for v in diffs.values())
            ok = same_times and (bitwise if device.type == "cuda" else worst < 0.25)
            report.add(
                "g",
                member,
                ok,
                device=str(device),
                bitwise=bitwise,
                max_abs_diff_per_var=diffs,
                mean_abs_diff_per_var=mean_diffs,
                same_times=same_times,
            )
            del model, state
            gc.collect()

        report.guard("g", member, body)


# ----------------------------------------------------------------------------- main
def main(
    argv: list[str] | None = None,
) -> int:
    """Run the selected checks and write the JSON report.

    Args:
        argv: Arguments (None = ``sys.argv[1:]``).

    Returns:
        0 when every check passed, else 1.
    """
    parser = argparse.ArgumentParser(description="Equivalence checks of the U-Net training code against the original runs; writes a JSON report.")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]), help="Repository root")
    parser.add_argument("--data-dir", default="data", help="Folder with train.npz, test.npz, static.npz")
    parser.add_argument(
        "--runs-dir", default="artifacts/modal_volume/runs", help="Folder with the original run folders"
    )
    parser.add_argument("--checks", default="a,b,c,d,e,s", help="Comma-separated subset of a,b,c,d,e,g,s")
    parser.add_argument("--synthetic-members", default=SYNTHETIC_MEMBERS, help="Member configs used in check s")
    parser.add_argument("--members", default="all", help="Members for a, b, g (comma-separated or 'all')")
    parser.add_argument("--train-members", default="fm30d3,fic", help="Members trained in check c")
    parser.add_argument("--resume-member", default="fm30d3", help="Member trained in check e")
    parser.add_argument("--subset-days", type=int, default=11, help="Training days of the subset in c and e")
    parser.add_argument("--device", default="auto", help="Device of check g")
    parser.add_argument("--train-device", default="cpu", help="Device of the training checks c, e, s (cpu or cuda)")
    parser.add_argument("--out", default="equivalence_unet.json", help="JSON report")
    args = parser.parse_args(argv)

    global TRAIN_DEVICE
    TRAIN_DEVICE = args.train_device
    repo = Path(args.repo).resolve()
    setup_paths(repo)
    from src.paths import list_members

    members = list_members() if args.members == "all" else args.members.split(",")
    checks = set(args.checks.split(","))
    data_dir, runs = Path(args.data_dir), Path(args.runs_dir)
    report = Report()
    started = time.perf_counter()
    if "a" in checks:
        check_config(report, repo, runs, members)
    if "b" in checks:
        check_model(report, repo, runs, members)
    if "d" in checks:
        report.guard("d", "data", lambda: check_data(report, repo, runs, data_dir))
    if "c" in checks:
        check_training(report, repo, data_dir, args.train_members.split(","), args.subset_days)
    if "e" in checks:
        check_resume(report, repo, data_dir, args.resume_member, args.subset_days)
    if "s" in checks:
        check_synthetic(report, repo, args.synthetic_members.split(","))
    if "g" in checks:
        check_predictions(report, repo, runs, data_dir, members, args.device)
    summary = {
        "ok": report.ok,
        "n_pass": sum(r["ok"] for r in report.results),
        "n_fail": sum(not r["ok"] for r in report.results),
        "minutes": round((time.perf_counter() - started) / 60, 2),
        "torch": torch.__version__,
        "results": report.results,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2, default=str))
    print(
        f"\n{'ALL PASS' if report.ok else 'SOME CHECKS FAILED'}: {summary['n_pass']} pass, {summary['n_fail']} fail "
        f"in {summary['minutes']} min -> {args.out}",
        flush=True,
    )
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
