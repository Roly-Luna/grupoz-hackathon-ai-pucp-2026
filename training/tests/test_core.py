from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.config import ExperimentConfig, check_supported, dump_config, load_config, parse_config
from src.console import CLIError
from src.data.dataset import DownscalingDataset, first_hour_of_day, prepare_training_data
from src.data.io import load_series, load_static
from src.data.preprocessing import Normalizer, context_indices, parse_times, regrid_bilinear
from src.data.store import npz_headers, time_summary, validate_raw_layout
from src.models.jadnet import build_model, count_parameters
from src.paths import (
    invalidate_downstream,
    is_done,
    list_members,
    member_config_path,
    read_done,
    resolve_work_dir,
    work_paths,
    write_done,
)
from src.training import pipeline
from src.training.checkpoint import load_checkpoint
from src.training.optim import build_scheduler

MEMBERS = list_members()


# ----------------------------------------------------------------------------- synthetic data
def synthetic_static(
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Static grids with the competition shapes and orientation (GFS north-first, WRF south-first).

    Args:
        seed: RNG seed.

    Returns:
        Arrays of ``static.npz``.
    """
    rng = np.random.default_rng(seed)
    return {
        "dem": rng.uniform(100, 5800, (70, 35)).astype(np.float32),
        "wrf_lats": np.linspace(-10.2642, -8.4031, 70).astype(np.float32),
        "wrf_lons": np.linspace(-78.033, -77.1036, 35).astype(np.float32),
        "gfs_lats": np.linspace(-7.25, -11.25, 17).astype(np.float32),
        "gfs_lons": np.linspace(-79.0, -76.0, 13).astype(np.float32),
        "vars": np.array(["RH", "T", "U", "V"]),
    }


def synthetic_series(
    start: str,
    days: int,
    with_target: bool,
    seed: int,
    drop: tuple[int, ...] = (),
) -> dict[str, np.ndarray]:
    """Hourly GFS (and WRF) fields with realistic magnitudes.

    Args:
        start: First day (YYYY-MM-DD).
        days: Number of days.
        with_target: Also create ``Y``.
        seed: RNG seed.
        drop: Rows to remove (gaps).

    Returns:
        Arrays of ``train.npz`` / ``test.npz``.
    """
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=24 * days, freq="h")
    keep = np.setdiff1d(np.arange(len(times)), drop)
    times = times[keep]
    scale = np.array([15.0, 5.0, 2.0, 2.0], dtype=np.float32)
    mean = np.array([70.0, 285.0, 0.0, 0.0], dtype=np.float32)
    x = (rng.standard_normal((len(times), 17, 13, 4)) * scale + mean).astype(np.float32)
    out = {"X": x, "times": np.array(times.strftime("%Y%m%d%H"), dtype="<U10")}
    if with_target:
        out["Y"] = (rng.standard_normal((len(times), 70, 35, 4)) * scale + mean).astype(np.float32)
    return out


@pytest.fixture(scope="module")
def raw_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Folder with synthetic train.npz (11 days, one gap), test.npz (3 days) and static.npz.

    Args:
        tmp_path_factory: pytest factory.

    Returns:
        The folder.
    """
    folder = tmp_path_factory.mktemp("raw")
    np.savez(folder / "train.npz", **synthetic_series("2024-02-18", 11, True, 1, drop=(30, 31, 32)))
    np.savez(folder / "test.npz", **synthetic_series("2024-07-02", 3, False, 2))
    np.savez(folder / "static.npz", **synthetic_static())
    return folder


def tiny_config(
    **updates: object,
) -> ExperimentConfig:
    """A member-like config with a tiny network (fast on CPU).

    Args:
        **updates: Dotted overrides, e.g. ``{"model.towers": [[0, 1], [2, 3]]}``.

    Returns:
        The config.
    """
    base = yaml.safe_load(member_config_path("fm30d3").read_text())
    overrides = [
        "name=tiny",
        "model.base_channels=8",
        "model.channel_mults=[1,2]",
        "model.num_res_blocks=1",
        "model.attention_levels=[1]",
        "model.attention_heads=2",
        "model.emb_dim=16",
        "model.norm_groups=4",
        "model.coarse_channels=8",
        "training.epochs=2",
        "training.num_workers=0",
        "training.train_eval_samples=24",
        "tracking.num_plot_samples=1",
        "inference.batch_size=16",
    ] + [f"{key}={json.dumps(value)}" for key, value in updates.items()]
    return parse_config(yaml.safe_dump(base), overrides)


# ----------------------------------------------------------------------------- config
@pytest.mark.parametrize("member", MEMBERS)
def test_member_config_parses_and_roundtrips(
    member: str,
) -> None:
    """Every member YAML parses, is supported, and dumps / parses back to the same values.

    Args:
        member: Member name.
    """
    cfg = load_config(member_config_path(member))
    check_supported(cfg)
    assert cfg.name == member
    assert cfg.training.full_data and cfg.model.reinit_linear and cfg.training.deterministic
    assert cfg.training.num_workers == 2 and cfg.training.schedule_epochs == 60
    assert parse_config(dump_config(cfg)).model_dump() == cfg.model_dump()


def test_there_are_28_members_in_two_families() -> None:
    """16 standard members and 12 initial-condition members."""
    configs = [load_config(member_config_path(m)) for m in MEMBERS]
    assert len(configs) == 28
    assert sum(c.data.initial_state for c in configs) == 12


def test_unsupported_option_is_rejected() -> None:
    """Options whose code was not ported fail before training."""
    with pytest.raises(ValueError, match="day_hours"):
        check_supported(tiny_config(**{"data.day_hours": [3]}))
    with pytest.raises(ValueError, match="full_data"):
        check_supported(tiny_config(**{"training.full_data": False}))


# ----------------------------------------------------------------------------- paths and markers
def test_work_dir_resolution_and_done_markers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--work beats $ANDES_WORK_DIR; a smoke DONE never satisfies a real run.

    Args:
        tmp_path: Temporary folder.
        monkeypatch: pytest monkeypatch.
    """
    monkeypatch.setenv("ANDES_WORK_DIR", str(tmp_path / "env"))
    assert resolve_work_dir(None) == (tmp_path / "env").resolve()
    assert resolve_work_dir(tmp_path / "arg") == (tmp_path / "arg").resolve()
    run = work_paths(tmp_path).unet_run("x")
    assert not is_done(run)
    write_done(run, {"smoke": True})
    assert is_done(run, smoke=True) and not is_done(run, smoke=False)
    write_done(run, {"epochs": 3})
    assert is_done(run) and read_done(run)["epochs"] == 3


def test_invalidate_downstream_removes_blend_and_export_markers(
    tmp_path: Path,
) -> None:
    """A retrained model removes ensemble/DONE and ensemble/export/DONE (and nothing else).

    Args:
        tmp_path: Temporary folder.
    """
    paths = work_paths(tmp_path)
    write_done(paths.ensemble, {})
    write_done(paths.export_marker, {})
    (paths.ensemble / "submission_v10b.csv").write_text("id\n")
    assert sorted(invalidate_downstream(paths)) == sorted([paths.ensemble / "DONE", paths.export_marker / "DONE"])
    assert not is_done(paths.ensemble) and not is_done(paths.export_marker)
    assert (paths.ensemble / "submission_v10b.csv").is_file()
    assert invalidate_downstream(paths) == []


# ----------------------------------------------------------------------------- preprocessing
def test_regrid_is_exact_for_linear_fields() -> None:
    """Bilinear interpolation reproduces a linear function of lat / lon (GFS rows are north-first)."""
    st = synthetic_static()
    glat, glon = st["gfs_lats"].astype(np.float64), st["gfs_lons"].astype(np.float64)
    field = (2.0 * glat[:, None] - 3.0 * glon[None, :])[None, :, :, None]
    out = regrid_bilinear(field, glat, glon, st["wrf_lats"].astype(np.float64), st["wrf_lons"].astype(np.float64))
    expected = 2.0 * st["wrf_lats"].astype(np.float64)[:, None] - 3.0 * st["wrf_lons"].astype(np.float64)[None, :]
    assert out.shape == (1, 1, 70, 35) and out.dtype == np.float32
    np.testing.assert_allclose(out[0, 0], expected, atol=1e-4)


def test_context_falls_back_to_the_closest_hour_towards_t() -> None:
    """A missing t+o is replaced by the closest existing hour between t+o and t."""
    dt = parse_times(["2024010100", "2024010101", "2024010104", "2024010105"])
    ctx = context_indices(dt, [-2, 0, 2])
    # hours 0, 1, 4, 5: e.g. at 04 UTC, t-2 and t-1 are missing -> t itself; t+2 is missing -> t+1 (row 3)
    assert ctx.tolist() == [[0, 0, 1], [0, 1, 1], [2, 2, 3], [2, 3, 3]]


def test_first_hour_of_day_and_normalizer_roundtrip(
    raw_dir: Path,
) -> None:
    """The IC slot points to 00 UTC; the normalizer survives to_dict / from_dict.

    Args:
        raw_dir: Synthetic raw folder.
    """
    train = load_series(raw_dir / "train.npz", with_target=True)
    dt = parse_times(train.times)
    first = first_hour_of_day(dt)
    assert (dt[first].hour == 0).all()
    data = prepare_training_data(train, load_static(raw_dir / "static.npz"), tiny_config().data)
    assert Normalizer.from_dict(data.normalizer.to_dict()) == data.normalizer
    assert len(data.train_idx) == len(train.times) and len(data.val_idx) == 0


def test_store_headers_layout_and_time_summary(
    raw_dir: Path,
) -> None:
    """Headers are read without loading data; the layout check flags wrong row counts.

    Args:
        raw_dir: Synthetic raw folder.
    """
    headers = npz_headers(raw_dir / "train.npz")
    assert headers["Y"]["shape"] == [261, 70, 35, 4]
    assert validate_raw_layout("train.npz", headers, strict_rows=False) == []
    assert any("expected 2935" in p for p in validate_raw_layout("train.npz", headers, strict_rows=True))
    summary = time_summary(load_series(raw_dir / "train.npz", with_target=False).times)
    assert summary["missing_hours"] == 3 and len(summary["gaps"]) == 1


# ----------------------------------------------------------------------------- dataset
def test_dataset_samples_and_mixup_pools(
    raw_dir: Path,
) -> None:
    """Input channels follow the family layout; mixup partners share the UTC hour.

    Args:
        raw_dir: Synthetic raw folder.
    """
    static = load_static(raw_dir / "static.npz")
    train = load_series(raw_dir / "train.npz", with_target=True)
    for updates, n_x, n_coarse in [
        ({}, 23, 20),
        ({"data.initial_state": True}, 27, 24),
        (
            {
                "data.initial_state": True,
                "data.derived_fields": True,
                "data.context_offsets": [-6, -3, -2, -1, 0, 1, 2, 3, 6],
            },
            48,
            40,
        ),
    ]:
        cfg = tiny_config(**updates)
        data = prepare_training_data(train, static, cfg.data)
        assert (data.series.num_input_channels, data.series.num_coarse_channels) == (n_x, n_coarse)
        ds = DownscalingDataset(data.series, data.train_idx, 1.0, 0.0, 30, 0)
        hours = data.series.times.hour.to_numpy()
        for h, pool in ds.same_hour.items():
            assert (hours[pool.numpy()] == h).all()
        sample = ds[5]
        assert sample["x"].shape == (n_x, 70, 35) and sample["coarse"].shape == (n_coarse, 17, 13)


# ----------------------------------------------------------------------------- model
def header_parameters(
    member: str,
) -> int:
    """Parameter count written in the header of a member YAML (from the original run).

    Args:
        member: Member name.

    Returns:
        The count.
    """
    match = re.search(r"([\d,]+) parameters", member_config_path(member).read_text())
    return int(match.group(1).replace(",", ""))


@pytest.mark.parametrize("member", ["fm30d3", "fm30d2tw", "fpos32", "fpix", "fmo3", "fic", "ficctx", "ficctxder"])
def test_member_networks_have_the_original_parameter_count(
    member: str,
) -> None:
    """The ported network of each architecture variant has the parameter count of the original run.

    Args:
        member: Member name.
    """
    cfg = load_config(member_config_path(member))
    n_ctx = len(cfg.data.context_offsets) + int(cfg.data.initial_state)
    in_ch = 4 * n_ctx + 3 + 5 * int(cfg.data.derived_fields)
    model = build_model(in_ch, 4, cfg.model, 4 * n_ctx)
    assert count_parameters(model) == header_parameters(member)


def test_tiny_network_variants_forward() -> None:
    """Single trunk, towers, multi-slot head, pixel head and position channels all produce (B, 4, 70, 35)."""
    x, time, coarse = torch.randn(2, 23, 70, 35), torch.tensor([[50.0, 0.0], [50.0, 3.0]]), torch.randn(2, 20, 17, 13)
    for updates in [
        {},
        {"model.towers": [[0, 1], [2, 3]]},
        {"model.out_offsets": [-1, 0, 1]},
        {"model.pixel_head": True},
        {"model.pos_channels": 4},
    ]:
        model = build_model(23, 4, tiny_config(**updates).model, 20).eval()
        assert model(x, time, coarse).shape == (2, 4, 70, 35)


def test_scheduler_matches_the_original_formula() -> None:
    """Warm-up of one epoch, then cosine over schedule_epochs (60) epochs."""
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    sched = build_scheduler(opt, tiny_config().scheduler, 184, 60)
    lrs = []
    for _ in range(400):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(2e-4 / 184) and lrs[183] == pytest.approx(2e-4)
    assert lrs[399] < lrs[184]


# ----------------------------------------------------------------------------- pipeline
def run_tiny(
    raw_dir: Path,
    run_dir: Path,
    cfg: ExperimentConfig,
) -> dict:
    """Train the tiny config end to end on CPU.

    Args:
        raw_dir: Synthetic raw folder.
        run_dir: Output folder.
        cfg: Config.

    Returns:
        The metrics.
    """
    train = load_series(raw_dir / "train.npz", with_target=True)
    test = load_series(raw_dir / "test.npz", with_target=False)
    static = load_static(raw_dir / "static.npz")
    return pipeline.run_member(cfg, train, test, static, run_dir, device_name="cpu")


def test_run_member_writes_the_original_outputs(
    raw_dir: Path,
    tmp_path: Path,
) -> None:
    """predictions.npz has the original keys / dtypes, best.pt the original keys, logs and plots exist.

    Args:
        raw_dir: Synthetic raw folder.
        tmp_path: Temporary folder.
    """
    cfg = tiny_config(**{"model.out_offsets": [-1, 0, 1]})
    metrics = run_tiny(raw_dir, tmp_path / "run", cfg)
    pred = np.load(tmp_path / "run" / "predictions.npz")
    assert pred.files == ["test_mo", "test", "test_times"]
    assert pred["test"].shape == (24, 4, 70, 35) and pred["test"].dtype == np.float32
    assert pred["test_times"].dtype == np.dtype("<U10")
    assert (pred["test"][:, 0] >= 0).all() and (pred["test"][:, 0] <= 100).all()
    best = load_checkpoint(tmp_path / "run" / "checkpoints" / "best.pt")
    assert set(best) == {
        "model",
        "epoch",
        "best_score",
        "metrics",
        "ema_decay",
        "config",
        "normalizer",
        "in_channels",
        "coarse_channels",
        "run_name",
    }
    assert best["epoch"] == 2 and best["best_score"] is None
    for name in ("train_log.csv", "steps.csv", "metrics.json", "config.yaml", "plots/learning_curves.png"):
        assert (tmp_path / "run" / name).is_file(), name
    assert metrics["epochs"] == 2


@pytest.mark.parametrize("workers", [0, 2])
def test_resume_is_bitwise_identical_to_an_uninterrupted_run(
    raw_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
) -> None:
    """Interrupt after epoch 1, resume, and get the same weights and predictions as without interruption.

    Args:
        raw_dir: Synthetic raw folder.
        tmp_path: Temporary folder.
        monkeypatch: pytest monkeypatch.
        workers: DataLoader workers (2 = the members' setting, mixup RNG inside the workers).
    """
    cfg = tiny_config(**{"training.num_workers": workers, "training.loss": "gskill"})
    run_tiny(raw_dir, tmp_path / "full", cfg)

    original = pipeline.epoch_logger

    def interrupting_logger(
        run_dir: Path,
    ):
        """Epoch callback that stops the run after epoch 1 (resume.pt is already saved).

        Args:
            run_dir: Run folder.

        Returns:
            The callback.
        """
        inner = original(run_dir)

        def callback(history, steps):
            inner(history, steps)
            if len(history) == 1:
                raise KeyboardInterrupt

        return callback

    monkeypatch.setattr(pipeline, "epoch_logger", interrupting_logger)
    with pytest.raises(KeyboardInterrupt):
        run_tiny(raw_dir, tmp_path / "resumed", cfg)
    monkeypatch.setattr(pipeline, "epoch_logger", original)
    run_tiny(raw_dir, tmp_path / "resumed", cfg)

    a = load_checkpoint(tmp_path / "full" / "checkpoints" / "best.pt")
    b = load_checkpoint(tmp_path / "resumed" / "checkpoints" / "best.pt")
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    pa, pb = np.load(tmp_path / "full" / "predictions.npz"), np.load(tmp_path / "resumed" / "predictions.npz")
    assert np.array_equal(pa["test"], pb["test"])


def test_cli_chain_check_process_train_smoke(
    raw_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """check_data -> process -> train_unet --smoke on synthetic data, then the skip-if-done behaviour.

    Args:
        raw_dir: Synthetic raw folder.
        tmp_path: Temporary folder.
        monkeypatch: pytest monkeypatch.
    """
    from src import check_data, process, train_unet

    work = tmp_path / "work"
    tiny_yaml = tmp_path / "tiny.yaml"
    tiny_yaml.write_text(dump_config(tiny_config()))
    monkeypatch.setattr(process, "load_member_configs", lambda: {"tiny": load_config(tiny_yaml)})
    monkeypatch.setattr(train_unet, "member_config_path", lambda member: tiny_yaml)

    with pytest.raises(CLIError, match="competition"):  # synthetic data: other sizes and checksums
        check_data.main(["--data-dir", str(raw_dir), "--work", str(work)])
    assert check_data.main(["--data-dir", str(raw_dir), "--work", str(work), "--allow-other-data"]) == 0
    with pytest.raises(CLIError, match="competition files"):
        process.main(["--work", str(work)])
    assert process.main(["--work", str(work), "--allow-other-data"]) == 0
    standardization = json.loads((work / "processed" / "standardization.json").read_text())
    assert standardization["matches_reference"] is False  # synthetic data, not the competition data
    paths = work_paths(work)
    metrics = train_unet.train_member("tiny", paths, smoke=True, device="cpu")
    assert metrics["smoke"] and read_done(paths.unet_run("tiny"))["smoke"] is True
    checkpoints = paths.unet_run("tiny") / "checkpoints"
    assert (checkpoints / "best.pt").is_file() and not (checkpoints / "resume.pt").exists()  # removed at DONE
    assert train_unet.train_member("tiny", paths, smoke=True, device="cpu") is None  # skipped: already DONE
