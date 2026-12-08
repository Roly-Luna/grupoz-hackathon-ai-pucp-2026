from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import regrid_bilinear
from src.linear import common, day_mos, kernel_ridge, mos, utc00_mix8
from src.linear.io import load_settings

REPO = Path(__file__).resolve().parents[2]
HAS_REPO = (REPO / "jadnet" / "kridge.py").is_file() and (REPO / "analysis" / "v10").is_dir()
needs_repo = pytest.mark.skipif(not HAS_REPO, reason="the original code (jadnet/, analysis/) is not next to training/")


# ---------------------------------------------------------------- synthetic data


def synthetic_static() -> dict[str, np.ndarray]:
    """Static grid with the real coordinates layout (float32, GFS rows north to south).

    Returns:
        Mapping like ``static.npz``.
    """
    rng = np.random.default_rng(0)
    return {
        "dem": rng.uniform(100, 6000, (70, 35)).astype(np.float32),
        "wrf_lats": np.linspace(-10.2642, -8.4031, 70).astype(np.float32),
        "wrf_lons": np.linspace(-78.033, -77.1036, 35).astype(np.float32),
        "gfs_lats": np.arange(-7.25, -11.26, -0.25).astype(np.float32),
        "gfs_lons": np.arange(-79.0, -75.99, 0.25).astype(np.float32),
        "vars": np.array(["RH", "T", "U", "V"]),
    }


def synthetic_series(
    start: str,
    end: str,
    drop: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Hourly GFS-like cube with diurnal cycles and smooth noise.

    Args:
        start: First hour.
        end: Last hour.
        drop: Hours (or whole days ``YYYY-MM-DD``) to remove, to create gaps.
        seed: Random seed.

    Returns:
        Times as ``YYYYMMDDHH`` strings and the cube (n, 17, 13, 4) float32.
    """
    times = pd.date_range(start, end, freq="h")
    keep = np.ones(len(times), bool)
    for item in drop:
        keep &= ~(times.strftime("%Y-%m-%d") == item) if len(item) == 10 else ~(times == pd.Timestamp(item))
    times = times[keep]
    rng = np.random.default_rng(seed)
    n = len(times)
    hour = times.hour.to_numpy()[:, None, None]
    field = lambda: rng.normal(size=(n, 17, 13)).cumsum(1).cumsum(2) / 6  # noqa: E731
    rh = np.clip(65 + 20 * np.sin(2 * np.pi * hour / 24) + 6 * field(), 3, 100)
    temperature = 283 + 6 * np.cos(2 * np.pi * (hour - 15) / 24) + 2 * field()
    u, v = 2 + field(), -1 + field()
    cube = np.stack([rh, temperature, u, v], -1).astype(np.float32)
    return np.asarray(times.strftime("%Y%m%d%H")).astype(str), cube


@pytest.fixture(scope="module")
def synthetic() -> dict[str, Any]:
    """A small train + test set with the structure of the real one (gaps, a missing test day, saturated RH).

    Returns:
        Arrays and the joined timeline.
    """
    static = synthetic_static()
    train_times, train_cube = synthetic_series(
        "2024-06-12 00:00", "2024-06-30 23:00", ["2024-06-20 05:00", "2024-06-20 06:00"], 1
    )
    test_times, test_cube = synthetic_series("2024-07-02 00:00", "2024-07-05 23:00", ["2024-07-04"], 2)
    rng = np.random.default_rng(3)
    base = regrid_bilinear(train_cube, static["gfs_lats"], static["gfs_lons"], static["wrf_lats"], static["wrf_lons"])
    truth = base.transpose(0, 2, 3, 1) + rng.normal(0, [4.0, 0.8, 0.7, 0.7], base.transpose(0, 2, 3, 1).shape)
    truth[..., 0] = np.clip(truth[..., 0] + 5, 1, 100)
    truth = truth.astype(np.float32)
    timeline = common.join_timeline(train_cube, train_times, truth, test_cube, test_times)
    return {
        "static": static,
        "train_times": train_times,
        "train_cube": train_cube,
        "train_truth": truth,
        "test_times": test_times,
        "test_cube": test_cube,
        "timeline": timeline,
    }


def one_hour(
    timeline: common.Timeline,
    hours: tuple[int, ...],
) -> np.ndarray:
    """Scored test rows at some hours of the day (keeps the MOS tests fast).

    Args:
        timeline: The joined timeline.
        hours: Hours of the day to keep.

    Returns:
        Row indices.
    """
    return timeline.pred_idx[np.isin(timeline.times.hour.to_numpy()[timeline.pred_idx], hours)]


# ---------------------------------------------------------------- self-contained tests


def test_shift_rule_falls_back_towards_t() -> None:
    """Missing hours are replaced by the closest existing hour between t + o and t."""
    times = pd.DatetimeIndex(
        pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 03:00", "2024-01-01 04:00"])
    )
    shift = common.make_shift(times)
    assert shift(0).tolist() == [0, 1, 2, 3]
    assert shift(1).tolist() == [1, 1, 3, 3]  # 01 -> 02 missing -> 01 itself; 03 -> 04
    assert shift(-2).tolist() == [0, 0, 1, 2]  # 03 - 2 = 01; 01 - 2 missing, -1 = 00


def test_join_timeline_and_smoke(synthetic: dict[str, Any]) -> None:
    """The joined timeline fits on the training rows only and scores the test hours 00, 03, ..., 21."""
    tl = synthetic["timeline"]
    n_train = len(synthetic["train_times"])
    assert tl.fit.sum() == n_train and tl.fit[:n_train].all()
    assert set(tl.times.hour.to_numpy()[tl.pred_idx]) <= set(common.EVAL_HOURS)
    assert len(tl.pred_idx) == 3 * 8  # 4 test days, one missing
    smoke = common.join_timeline(
        synthetic["train_cube"],
        synthetic["train_times"],
        synthetic["train_truth"],
        synthetic["test_cube"],
        synthetic["test_times"],
        smoke_days=3,
    )
    days = common.day_numbers(smoke.times)[smoke.fit]
    assert set(days) == {179, 180, 181}


def test_configs_have_the_v10b_penalties() -> None:
    """The YAML settings rebuild the penalties written in the scout report and the bundle metadata."""
    ridge = kernel_ridge.build_versions(load_settings("kernel_ridge"))
    assert [ridge[v]["per_target"][0]["lams"][0] for v in ridge] == [32.0, 16.0, 8.0]
    assert [ridge[v]["per_target"][2]["lams"][2] for v in ridge] == [128.0, 64.0, 32.0]
    assert ridge["v3pt3h"]["per_target"][2] is ridge["v3pt3h"]["per_target"][3]
    members = mos.build_versions(load_settings("mos"))
    assert list(members) == ["m3a", "m4all", "m4e", "m3d", "m4dir", "m4l5"]
    assert members["m4all"]["per_target"][0]["pool"] == (0.5, 2.0)
    assert day_mos.build_config(load_settings("day_mos"))["per_target"][2]["lam_neff"] == 1.25
    mix8 = utc00_mix8.build_members(load_settings("utc00_mix8"))
    assert [len(mix8[v]) for v in ("T", "U", "V", "RH")] == [3, 4, 4, 8]


def test_kernel_ridge_outputs(synthetic: dict[str, Any]) -> None:
    """Kernel ridge: every scored frame is predicted (00 UTC by the stencil map), RH in 0-100, deterministic."""
    tl, st = synthetic["timeline"], synthetic["static"]
    cfg = kernel_ridge.build_versions(load_settings("kernel_ridge"))["v3pt3e"]
    first = kernel_ridge.fit_predict(tl.cube, tl.times, tl.truth, tl.fit, tl.pred_idx, st, None, cfg)
    second = kernel_ridge.fit_predict(tl.cube, tl.times, tl.truth, tl.fit, tl.pred_idx, st, None, cfg)
    assert first.shape == (len(tl.pred_idx), 4, 70, 35) and first.dtype == np.float32
    assert np.isfinite(first).all() and first[:, 0].min() >= 0 and first[:, 0].max() <= 100
    np.testing.assert_array_equal(first, second)


def test_day_mos_outputs(synthetic: dict[str, Any]) -> None:
    """Day-view MOS: NaN exactly at 00 UTC, finite elsewhere, RH in 0-100."""
    tl, st = synthetic["timeline"], synthetic["static"]
    cfg = day_mos.build_config(load_settings("day_mos"))
    test = day_mos.view_fit_predict(tl.cube, tl.times, tl.truth, tl.fit, tl.pred_idx, st, None, cfg)
    zero = tl.times.hour.to_numpy()[tl.pred_idx] == 0
    assert np.isnan(test[zero]).all() and np.isfinite(test[~zero]).all()
    assert test[~zero, 0].min() >= 0 and test[~zero, 0].max() <= 100


def test_mix8_outputs(synthetic: dict[str, Any]) -> None:
    """mix8: values only at 00 UTC; the 5 July 00 UTC lag window falls back to 3 July (4 July is missing)."""
    tl, st = synthetic["timeline"], synthetic["static"]
    data = utc00_mix8.Utc00Timeline(tl.cube, tl.times, tl.truth, tl.n_train, st)
    members = utc00_mix8.build_members(load_settings("utc00_mix8"))
    test, times = utc00_mix8.predict_test(data, members, synthetic["test_times"])
    zero = np.array([t.endswith("00") for t in times])
    assert np.isfinite(test[zero]).all() and np.isnan(test[~zero]).all()
    windows = data.window(-12, -1)
    last = windows[-1]
    assert tl.times[last[0]] == pd.Timestamp("2024-07-03 12:00") and tl.times[last[-1]] == pd.Timestamp(
        "2024-07-03 23:00"
    )
    arrays = utc00_mix8.export_arrays(data, members, load_settings("utc00_mix8")["recipe"])
    meta = json.loads(str(arrays["meta"]))
    assert meta["fit_rows"] == 19 and meta["train_end"] == "2024-06-30" and len(meta["members"]) == 19


def test_cli_smoke(tmp_path: Path, synthetic: dict[str, Any]) -> None:
    """The CLI writes predictions, the API file, metrics, log and a smoke DONE; a second call skips."""
    from src import train_linear

    (tmp_path / "data").mkdir()
    (tmp_path / "processed").mkdir()
    np.savez(
        tmp_path / "data" / "train.npz",
        X=synthetic["train_cube"],
        Y=synthetic["train_truth"],
        times=synthetic["train_times"],
    )
    np.savez(tmp_path / "data" / "test.npz", X=synthetic["test_cube"], times=synthetic["test_times"])
    np.savez(tmp_path / "data" / "static.npz", **synthetic["static"])
    from src.data import store

    manifest = {
        "raw_files": {
            name: store.describe_file(tmp_path / "data" / name, tmp_path)
            for name in ("train.npz", "test.npz", "static.npz")
        },
        "time": {
            "train": store.time_summary(synthetic["train_times"]),
            "test": store.time_summary(synthetic["test_times"]),
        },
    }
    (tmp_path / "processed" / "manifest.json").write_text(json.dumps(manifest))
    assert train_linear.main(["--model", "utc00_mix8", "--work", str(tmp_path), "--smoke"]) == 0
    folder = tmp_path / "runs" / "linear" / "utc00_mix8"
    for name in ("predictions.npz", "bundle.npz", "metrics.json", "log.txt", "DONE"):
        assert (folder / name).is_file(), name
    assert json.loads((folder / "DONE").read_text())["smoke"] is True
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["peak_ram_mib"] > 0 and metrics["test"]["predicted_frames"] == 3
    with np.load(folder / "predictions.npz") as saved:
        assert saved["test"].shape == (24, 4, 70, 35) and saved["test_times"].dtype.kind == "U"
    mtime = (folder / "DONE").stat().st_mtime
    assert train_linear.main(["--model", "utc00_mix8", "--work", str(tmp_path), "--smoke"]) == 0
    assert (folder / "DONE").stat().st_mtime == mtime
    with pytest.raises(Exception):
        train_linear.main(["--model", "day_mos", "--version", "x", "--work", str(tmp_path)])


def test_cli_requires_manifest(tmp_path: Path) -> None:
    """Without processed/manifest.json the CLI fails with an actionable message."""
    from src import train_linear
    from src.console import CLIError

    with pytest.raises(CLIError, match="src.process"):
        train_linear.main(["--model", "day_mos", "--work", str(tmp_path)])


# ---------------------------------------------------------------- equivalence with the original code


def _import_original(
    module: str,
    extra_path: Path | None = None,
) -> Any:
    """Import a module of the original repository.

    Args:
        module: Module name.
        extra_path: Folder to put first on ``sys.path`` (for the analysis scripts).

    Returns:
        The module.
    """
    for path in (extra_path, REPO, REPO / "app_modelo"):
        if path is not None and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    if module.startswith("scripts."):  # load by path: training/ also has a scripts/ folder
        name = module.rsplit(".", 1)[1]
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, REPO / (module.replace(".", "/") + ".py"))
            sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sys.modules[name])
        return sys.modules[name]
    return importlib.import_module(module)


DEAD_RIDGE_KEYS = ("inter", "kscale", "h0_k", "h0_alpha", "h0_offsets", "h0_stencil")


@needs_repo
def test_kernel_ridge_configs_equal_original() -> None:
    """Rebuilt v3pt3 configurations equal jadnet.kridge.VERSIONS (minus keys whose values make them dead code)."""
    kridge = _import_original("jadnet.kridge")
    ours = kernel_ridge.build_versions(load_settings("kernel_ridge"))
    for version, cfg in ours.items():
        original = kridge.VERSIONS[version]["per_target"]
        assert [id(c) for c in original].count(id(original[2])) == 2 and cfg["per_target"][2] is cfg["per_target"][3]
        for mine, theirs in zip(cfg["per_target"], original):
            assert theirs["inter"] is None and theirs["kscale"] == 1.0 and theirs["h0_stencil"] is True
            assert (
                not theirs.get("rbf")
                and not theirs.get("rh_log")
                and not any(b.get("colstd") for b in theirs["blocks"])
            )
            assert mine == {k: v for k, v in theirs.items() if k not in DEAD_RIDGE_KEYS}
    assert load_settings("kernel_ridge")["stencil_00utc"] == {"recency_days": 45.0, "ridge_t_u_v": 0.1, "ridge_rh": 0.3}


@needs_repo
def test_mos_configs_equal_original() -> None:
    """Rebuilt MOS versions equal jadnet.mos.VERSIONS, with the same sharing of sub-configurations."""
    jmos = _import_original("jadnet.mos")
    for version, cfg in mos.build_versions(load_settings("mos")).items():
        original = jmos.VERSIONS[version]
        assert cfg == original
        sharing = lambda c: [[id(x) for x in c["per_target"]].index(id(y)) for y in c["per_target"]]  # noqa: E731
        assert sharing(cfg) == sharing(original)


@needs_repo
def test_day_mos_config_equal_original() -> None:
    """Rebuilt day view equals ivmos.with_mult(VIEWS["day"], 0.125) (up to the unused rh_lapse=None)."""
    ivmos = _import_original("ivmos", REPO / "analysis" / "v10" / "day_mos")
    original = ivmos.with_mult(ivmos.VIEWS["day"], 0.125)
    ours = day_mos.build_config(load_settings("day_mos"))
    assert ours == original
    assert [id(c) for c in ours["per_target"]].count(id(ours["per_target"][0])) == 2


@needs_repo
def test_mix8_members_equal_original() -> None:
    """The members of RH=mix8, T=avg3uv, U=avg4, V=avg4 equal members.MEM / MENU."""
    members_module = _import_original("members", REPO / "analysis" / "v10" / "utc00")
    settings = load_settings("utc00_mix8")
    ours = utc00_mix8.build_members(settings)
    for variable, entry in settings["recipe"].items():
        names = members_module.MENU[variable][entry]
        assert [m["name"] for m in ours[variable]] == names
        for mine, name in zip(ours[variable], names):
            cfg = members_module.MEM[variable][name]
            spec = cfg[variable]
            assert mine["feats"] == list(spec["feats"]) and mine["ridge"] == spec["ridge"]
            assert mine["tau"] == spec.get("tau", cfg.get("tau", 45.0)) and "tau" not in spec
            if variable == "RH":
                assert mine["mode"] == spec.get("mode", "loge")


@needs_repo
def test_kernel_ridge_equal_original(synthetic: dict[str, Any]) -> None:
    """fit_predict (all hours, 00 UTC included) is bit-identical to jadnet.kridge.fit_predict."""
    kridge = _import_original("jadnet.kridge")
    tl, st = synthetic["timeline"], synthetic["static"]
    ours = kernel_ridge.fit_predict(
        tl.cube,
        tl.times,
        tl.truth,
        tl.fit,
        tl.pred_idx,
        st,
        None,
        kernel_ridge.build_versions(load_settings("kernel_ridge"))["v3pt3h"],
    )
    theirs = kridge.fit_predict(tl.cube, tl.times, tl.truth, tl.fit, tl.pred_idx, st, None, kridge.VERSIONS["v3pt3h"])
    np.testing.assert_array_equal(ours, theirs)


@needs_repo
def test_mos_equal_original(synthetic: dict[str, Any]) -> None:
    """mos_fit_predict of m4all (pooling + wind directions) is bit-identical to jadnet.mos (12 and 00 UTC rows)."""
    jmos = _import_original("jadnet.mos")
    tl, st = synthetic["timeline"], synthetic["static"]
    rows = one_hour(tl, (0, 12))
    ours = mos.mos_fit_predict(
        tl.cube, tl.times, tl.truth, tl.fit, rows, st, None, mos.build_versions(load_settings("mos"))["m4all"]
    )
    theirs = jmos.mos_fit_predict(tl.cube, tl.times, tl.truth, tl.fit, rows, st, None, jmos.VERSIONS["m4all"])
    np.testing.assert_array_equal(ours, theirs)


@needs_repo
def test_day_mos_equal_original(synthetic: dict[str, Any]) -> None:
    """view_fit_predict of the day view is bit-identical to ivmos.view_fit_predict."""
    ivmos = _import_original("ivmos", REPO / "analysis" / "v10" / "day_mos")
    tl, st = synthetic["timeline"], synthetic["static"]
    ours = day_mos.view_fit_predict(
        tl.cube, tl.times, tl.truth, tl.fit, tl.pred_idx, st, None, day_mos.build_config(load_settings("day_mos"))
    )
    theirs = ivmos.view_fit_predict(
        tl.cube, tl.times, tl.truth, tl.fit, tl.pred_idx, st, None, ivmos.with_mult(ivmos.VIEWS["day"], 0.125)
    )
    np.testing.assert_array_equal(ours, theirs)


@pytest.fixture()
def original_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synthetic: dict[str, Any]) -> Path:
    """Write the synthetic set as data/*.npz in a temporary folder, chdir there and set the exporters' variables.

    Args:
        tmp_path: Temporary folder.
        monkeypatch: Pytest monkeypatch.
        synthetic: The synthetic set.

    Returns:
        The temporary folder (also the bundle folder of the original exporters).
    """
    (tmp_path / "data").mkdir()
    np.savez(
        tmp_path / "data" / "train.npz",
        X=synthetic["train_cube"],
        Y=synthetic["train_truth"],
        times=synthetic["train_times"],
    )
    np.savez(tmp_path / "data" / "test.npz", X=synthetic["test_cube"], times=synthetic["test_times"])
    np.savez(tmp_path / "data" / "static.npz", **synthetic["static"])
    monkeypatch.chdir(tmp_path)
    for name in ("JADNET_RUNS_DIR", "JADNET_ANALYSIS", "API_BUNDLE_DIR"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("JADNET_DATA", str(tmp_path / "data"))
    return tmp_path


def assert_same_arrays(
    ours: dict[str, np.ndarray],
    path: Path,
) -> None:
    """Every key, dtype, shape and value of an exported file equals ours (same key order).

    Args:
        ours: Our arrays.
        path: The file written by the original exporter.
    """
    with np.load(path) as theirs:
        assert list(theirs.files) == list(ours)
        for key in theirs.files:
            assert theirs[key].dtype == ours[key].dtype and theirs[key].shape == ours[key].shape, key
            np.testing.assert_array_equal(theirs[key], ours[key], err_msg=key)


@needs_repo
def test_mix8_equal_original(original_data_dir: Path, synthetic: dict[str, Any]) -> None:
    """mix8 test frames equal p1_produce.py's test fit, and the API file equals export_day_mix8.export_mix8."""
    _import_original("members", REPO / "analysis" / "v10" / "utc00")
    lib2, members_module = importlib.import_module("lib2"), importlib.import_module("members")
    recipe = load_settings("utc00_mix8")["recipe"]
    data_original = lib2.Data(with_test=True)
    fit, pred = np.flatnonzero(data_original.istrain), np.flatnonzero(~data_original.istrain)
    end = data_original.d0[fit].max()
    menu = {v: [members_module.MEM[v][n] for n in members_module.MENU[v][recipe[v]]] for v in recipe}
    t_map = lib2.avg_var(data_original, menu["T"], "T", fit, pred, end)
    theirs = np.stack(
        [
            lib2.avg_rh(data_original, menu["RH"], fit, pred, end, t_map),
            t_map,
            lib2.avg_var(data_original, menu["U"], "U", fit, pred, end),
            lib2.avg_var(data_original, menu["V"], "V", fit, pred, end),
        ],
        1,
    ).astype(np.float32)
    tl = synthetic["timeline"]
    data = utc00_mix8.Utc00Timeline(tl.cube, tl.times, tl.truth, tl.n_train, synthetic["static"])
    members = utc00_mix8.build_members(load_settings("utc00_mix8"))
    test, times = utc00_mix8.predict_test(data, members, synthetic["test_times"])
    zero = np.array([t.endswith("00") for t in times])
    np.testing.assert_array_equal(test[zero], theirs)
    exporter = _import_original("scripts.api_bundle.export_day_mix8")
    (original_data_dir / "linear").mkdir()
    assert_same_arrays(utc00_mix8.export_arrays(data, members, recipe), exporter.export_mix8())


@needs_repo
def test_day_mos_export_equal_original(original_data_dir: Path, synthetic: dict[str, Any]) -> None:
    """The day-view API file equals export_day_mix8.export_day_mos."""
    exporter = _import_original("scripts.api_bundle.export_day_mix8")
    (original_data_dir / "linear").mkdir()
    times = pd.DatetimeIndex(pd.to_datetime(synthetic["train_times"], format="%Y%m%d%H"))
    path = exporter.export_day_mos(synthetic["train_cube"], times, synthetic["train_truth"], synthetic["static"])
    ours = day_mos.export_arrays(
        synthetic["train_cube"],
        times,
        synthetic["train_truth"],
        synthetic["static"],
        day_mos.build_config(load_settings("day_mos")),
        load_settings("day_mos"),
    )
    assert_same_arrays(ours, path)


@needs_repo
def test_kernel_ridge_export_equal_original(original_data_dir: Path, synthetic: dict[str, Any]) -> None:
    """The kernel ridge API file equals export_ridge_mos.export_kernel_ridge."""
    exporter = _import_original("scripts.api_bundle.export_ridge_mos")
    path, _ = exporter.export_kernel_ridge(exporter.load_timeline())
    ours = kernel_ridge.export_arrays(
        synthetic["timeline"], kernel_ridge.build_versions(load_settings("kernel_ridge")), synthetic["static"]
    )
    assert_same_arrays(ours, path)


@needs_repo
@pytest.mark.skipif(not os.environ.get("LINEAR_SLOW_TESTS"), reason="slow (about a minute): set LINEAR_SLOW_TESTS=1")
def test_mos_export_equal_original(original_data_dir: Path, synthetic: dict[str, Any]) -> None:
    """The MOS API file equals export_ridge_mos.export_mos."""
    exporter = _import_original("scripts.api_bundle.export_ridge_mos")
    path = exporter.export_mos(exporter.load_timeline())
    ours = mos.export_arrays(synthetic["timeline"], mos.build_versions(load_settings("mos")), synthetic["static"])
    assert_same_arrays(ours, path)
