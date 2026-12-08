from __future__ import annotations

import glob
import shutil
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src import blend as blend_cli
from src import export_bundle as export_cli
from src.config import ExperimentConfig
from src.console import CLIError
from src.ensemble import blend as recipe_ops
from src.ensemble import export
from src.ensemble.compare import compare_bundle, compare_checkpoint
from src.ensemble.inputs import PREDICTIONS_FILE, planned_runs
from src.evaluation.submission import write_submission
from src.models.jadnet import build_model
from src.paths import WorkPaths, write_done

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "artifacts" / "modal_volume" / "runs"
ANALYSIS = REPO / "artifacts" / "modal_volume" / "analysis"
SUBMISSIONS = REPO / "submissions"
# The line-up of the original blend scripts (analysis/blend_common.py TEST_NONIC, TEST_IC; 45_build_final_v6.py NEW_IC).
TEST_NONIC = ["fm30d3", "fm30d3s7", "fm30d3s11", "fm30d3s23", "fm30d2", "fm30d2tw", "fm30", "fpos32", "fpix", "fhw1",
              "fm30d4", "fm30d4s7", "fgsk", "fgsks7", "fhw2", "fmo3"]
TEST_IC = ["fic", "fics7", "ficgsk", "ficd4", "ficctx", "ficctxs7", "ficctxgsk", "ficctxgsks7",
           "ficctxder", "ficctxders7", "ficw12", "ficw12s7"]
TIMES = np.array([f"20240702{h:02d}" for h in range(0, 24, 3)])


def original_v10b(
    unet: np.ndarray,
    ridges: list[np.ndarray],
    moss: list[np.ndarray],
    day: np.ndarray,
    mix8: np.ndarray,
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Literal copy of the arithmetic of analysis/50_build_final_v10.py with combo ABC (reference implementation).

    Args:
        unet: U-Net mean (float32).
        ridges: Kernel ridge predictions.
        moss: Local MOS predictions (NaN at 00 UTC).
        day: Day-view MOS prediction (NaN at 00 UTC).
        mix8: 00 UTC map prediction.
        times: Valid times.

    Returns:
        The blend and the linear part.
    """
    def lift_low_end(prediction, threshold, share):
        out = prediction.copy()
        rh = out[:, 0]
        low = rh < threshold
        rh[low] += share * (threshold - rh[low])
        return out

    def recipe(lin, w=0.65):
        out = w * unet + (1 - w) * lin
        out[:, 0] = out[:, 0].clip(0, 100)
        out = lift_low_end(out.astype(np.float32), 25.0, 0.5)
        zero = np.array([t[-2:] == "00" for t in times]); out[zero] = lin[zero].astype(np.float32)
        return out, zero

    r = np.mean(ridges, 0)
    m = np.mean(moss, 0)
    m = np.where(np.isnan(m), m, 2 / 3 * m + 1 / 3 * day)
    a = 1 / 3
    lin = np.where(np.isnan(m), r, a * r + (1 - a) * m).astype(np.float32)
    out, zero = recipe(lin)
    new = mix8[zero]; new[:, 0] = new[:, 0].clip(0, 100); out[zero] = new
    return out, lin


def synthetic_fields(
    rng: np.random.Generator,
    n: int,
    nan_at_00: bool = False,
) -> np.ndarray:
    """Random (n, 4, 70, 35) float32 fields with RH spanning -5..105 (to exercise the clip and the lift).

    Args:
        rng: Random generator.
        n: Number of frames.
        nan_at_00: Put NaN in the first frame (00 UTC), like the MOS predictions.

    Returns:
        The fields.
    """
    out = rng.normal(size=(n, 4, 70, 35)).astype(np.float32)
    out[:, 0] = rng.uniform(-5, 105, size=(n, 70, 35)).astype(np.float32)
    out[:, 1] += 280
    if nan_at_00:
        out[0] = np.nan
    return out


def test_recipe_values() -> None:
    """The YAML recipe holds the original line-up, weights and shares (as Python computes them)."""
    recipe = recipe_ops.load_recipe()
    assert [m.name for m in recipe.unets] == TEST_NONIC + TEST_IC
    assert [m.weight for m in recipe.unets] == [0.6 / 16] * 16 + [0.4 / 12] * 12
    assert {m.name: m.output_key for m in recipe.unets if m.output_key != "test"} == {"fmo3": "test_mo"}
    assert recipe.ridge_versions == ("v3pt3h", "v3pt3q", "v3pt3e")
    assert recipe.mos_versions == ("m3a", "m4all", "m4e", "m3d", "m4dir", "m4l5")
    assert (recipe.mos_local_share, recipe.day_mos_share, recipe.ridge_share) == (2 / 3, 1 / 3, 1 / 3)
    assert recipe.unet_share == 0.65 and 1 - recipe.unet_share == 1 - 0.65
    assert recipe.rh_clip == (0.0, 100.0) and (recipe.lift_threshold, recipe.lift_share) == (25.0, 0.5)
    assert recipe.utc00_rh_clip and recipe.eval_hours == (0, 3, 6, 9, 12, 15, 18, 21)
    assert abs(sum(m.weight for m in recipe.unets) - 1) < 1e-12


def test_recipe_matches_original_bitwise() -> None:
    """linear_share + apply_recipe give exactly the arrays of the original script."""
    rng = np.random.default_rng(0)
    n = len(TIMES)
    unet = synthetic_fields(rng, n)
    ridges = [synthetic_fields(rng, n) for _ in range(3)]
    moss = [synthetic_fields(rng, n, nan_at_00=True) for _ in range(6)]
    day = synthetic_fields(rng, n, nan_at_00=True)
    mix8 = synthetic_fields(rng, n)
    expected, expected_lin = original_v10b(unet, ridges, moss, day, mix8.copy(), TIMES)
    recipe = recipe_ops.load_recipe()
    lin = recipe_ops.linear_share(ridges, moss, day, recipe)
    out = recipe_ops.apply_recipe(unet, lin, mix8.copy(), TIMES, recipe)
    assert lin.dtype == np.float32 and out.dtype == np.float32
    np.testing.assert_array_equal(lin, expected_lin)
    np.testing.assert_array_equal(out, expected)
    recipe_ops.check_fields(out, recipe)
    assert out[0, 0].min() >= 0 and out[1:, 0].min() >= 12.5  # lifted half-way to 25 at 03-21 UTC


def test_unet_mean_is_tensordot() -> None:
    """The U-Net mean is the float64 tensordot of 45_build_final_v6.py, stored as float32."""
    rng = np.random.default_rng(1)
    preds = [rng.normal(size=(2, 4, 70, 35)).astype(np.float32) for _ in range(28)]
    weights = [0.6 / 16] * 16 + [0.4 / 12] * 12
    expected = np.tensordot(np.array(weights), np.stack([p.astype(np.float64) for p in preds]), axes=1).astype(np.float32)
    np.testing.assert_array_equal(recipe_ops.unet_mean(preds, weights), expected)


def test_lift_low_end() -> None:
    """RH below 25 moves half-way up; other variables and RH above 25 are unchanged; the input is not modified."""
    x = np.zeros((1, 4, 1, 3), np.float32)
    x[0, 0, 0] = [0.0, 20.0, 30.0]
    out = recipe_ops.lift_low_end(x, 25.0, 0.5)
    np.testing.assert_array_equal(out[0, 0, 0], [12.5, 22.5, 30.0])
    assert x[0, 0, 0, 0] == 0.0 and np.array_equal(out[0, 1:], x[0, 1:])


def make_work(
    tmp_path: Path,
    skip: tuple[str, ...] = (),
) -> WorkPaths:
    """Synthetic work directory with every member finished (8 frames of one test day).

    Args:
        tmp_path: pytest temporary folder.
        skip: Member names to leave out.

    Returns:
        The work-directory layout.
    """
    paths = WorkPaths(tmp_path / "work")
    rng = np.random.default_rng(2)
    for run in planned_runs(paths, recipe_ops.load_recipe()):
        if run.name in skip:
            continue
        nan00 = run.component in ("mos", "day_mos")
        arrays = {run.key: synthetic_fields(rng, len(TIMES), nan_at_00=nan00), "test_times": TIMES}
        run.folder.mkdir(parents=True, exist_ok=True)
        np.savez(run.predictions, **arrays)
        write_done(run.folder, {})
    paths.data.mkdir(parents=True, exist_ok=True)  # sample_submission.csv with the ids of the synthetic test day
    write_submission(np.zeros((len(TIMES), 4, 70, 35), np.float32), TIMES, None, paths.raw("sample_submission.csv"))
    return paths


def test_blend_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End to end on synthetic members: submission, fields, report, DONE, skip, status."""
    paths = make_work(tmp_path)
    assert blend_cli.main(["--work", str(paths.root)]) == 0
    csv = paths.ensemble / blend_cli.SUBMISSION
    lines = csv.read_text().splitlines()
    assert lines[0] == "id,RH,T,U,V" and len(lines) == 1 + len(TIMES) * 2450
    assert lines[1].startswith("2024070200_00_00,")
    report = json.loads((paths.ensemble / blend_cli.REPORT).read_text())
    assert report["complete"] and len(report["members"]) == 28 + 3 + 6 + 2 and report["ids_checked"]
    with np.load(paths.ensemble / blend_cli.FIELDS) as fields:
        assert set(fields.files) == {"blend", "unet", "ridge", "times"}
        assert np.isfinite(fields["blend"]).all()
    assert (paths.ensemble / "DONE").is_file()
    mtime = csv.stat().st_mtime_ns
    assert blend_cli.main(["--work", str(paths.root)]) == 0
    assert csv.stat().st_mtime_ns == mtime  # skipped: already DONE
    blend_cli.main(["--work", str(paths.root), "--reference", str(csv), "--force"])
    report = json.loads((paths.ensemble / blend_cli.REPORT).read_text())
    assert report["comparisons"]["submission"]["byte_identical"]
    capsys.readouterr()
    assert blend_cli.main(["--work", str(paths.root), "--status"]) == 0
    assert "39/39 members finished" in capsys.readouterr().out


def test_blend_cli_needs_sample_submission(
    tmp_path: Path,
) -> None:
    """Without sample_submission.csv the real blend stops, unless --skip-id-check."""
    paths = make_work(tmp_path)
    paths.raw("sample_submission.csv").unlink()
    with pytest.raises(CLIError, match="sample_submission.csv"):
        blend_cli.main(["--work", str(paths.root)])
    assert blend_cli.main(["--work", str(paths.root), "--skip-id-check"]) == 0
    report = json.loads((paths.ensemble / blend_cli.REPORT).read_text())
    assert report["complete"] and report["ids_checked"] is False


def test_blend_cli_missing_member(
    tmp_path: Path,
) -> None:
    """A missing member stops the real blend; --allow-missing writes the partial files only."""
    paths = make_work(tmp_path, skip=("fic", "m4e", "day_mos"))
    with pytest.raises(CLIError, match="fic"):
        blend_cli.main(["--work", str(paths.root)])
    assert blend_cli.main(["--work", str(paths.root), "--allow-missing"]) == 0
    assert (paths.ensemble / blend_cli.PARTIAL_SUBMISSION).is_file()
    assert not (paths.ensemble / blend_cli.SUBMISSION).exists() and not (paths.ensemble / "DONE").exists()
    report = json.loads((paths.ensemble / blend_cli.REPORT).read_text())
    assert not report["complete"] and len(report["members"]) == 39 - 3


def test_blend_cli_smoke_members(
    tmp_path: Path,
) -> None:
    """Smoke members never produce the real submission file or the DONE marker."""
    paths = make_work(tmp_path)
    for run in planned_runs(paths, recipe_ops.load_recipe()):
        write_done(run.folder, {"smoke": True})
    with pytest.raises(CLIError, match="smoke"):
        blend_cli.main(["--work", str(paths.root)])
    assert blend_cli.main(["--work", str(paths.root), "--allow-missing"]) == 0
    assert (paths.ensemble / blend_cli.PARTIAL_SUBMISSION).is_file()
    assert not (paths.ensemble / blend_cli.SUBMISSION).exists() and not (paths.ensemble / "DONE").exists()
    assert not json.loads((paths.ensemble / blend_cli.REPORT).read_text())["complete"]


def test_generated_ids_without_sample(
    tmp_path: Path,
) -> None:
    """Ids generated from the times equal those of a sample file written with the same layout."""
    fields = np.full((2, 4, 70, 35), 1.0, np.float32)
    first = tmp_path / "a.csv"
    write_submission(fields, TIMES[:2], None, first)
    write_submission(fields, TIMES[:2], first, tmp_path / "b.csv")  # validates the ids against the first file
    assert first.read_bytes() == (tmp_path / "b.csv").read_bytes()


def tiny_state(
    out_offsets: list[int],
    initial_state: bool,
) -> dict:
    """Training checkpoint of a tiny JADNet (same keys as the original ``best.pt``).

    Args:
        out_offsets: Output hours of the network.
        initial_state: Whether the member reads the 00 UTC GFS slot.

    Returns:
        The checkpoint dict.
    """
    config = ExperimentConfig.model_validate({
        "name": "tiny",
        "data": {"context_offsets": [-1, 0, 1], "initial_state": initial_state, "use_coarse_gfs": True, "use_static": True},
        "model": {"reinit_linear": True, "base_channels": 8, "channel_mults": [1, 2], "attention_levels": [1],
                  "attention_heads": 2, "emb_dim": 16, "norm_groups": 4, "coarse_channels": 8, "out_offsets": out_offsets},
        "training": {"full_data": True},
    })
    hours = 3 + int(initial_state)
    torch.manual_seed(0)
    model = build_model(4 * hours + 3, 4, config.model, 4 * hours)
    return {"model": model.state_dict(), "epoch": 2, "best_score": None, "metrics": {}, "ema_decay": 0.999,
            "config": config.model_dump(), "normalizer": {"input_mean": [1.0, 2.0, 3.0, 4.0]},
            "in_channels": 4 * hours + 3, "coarse_channels": 4 * hours, "run_name": "tiny_run"}


@pytest.mark.parametrize(("out_offsets", "initial_state", "output"), [([0], False, "test"), ([-1, 0, 1], True, "test_mo")])
def test_export_unet_tiny(
    tmp_path: Path,
    out_offsets: list[int],
    initial_state: bool,
    output: str,
) -> None:
    """Slim checkpoint format: keys, metadata, members.json entry, strict reload."""
    state = tiny_state(out_offsets, initial_state)
    checkpoint = tmp_path / "best.pt"
    torch.save(state, checkpoint)
    entry = export.export_unet(export.ExportMember("tiny", "ic", 0.25, checkpoint), tmp_path)
    slim = torch.load(tmp_path / "tiny.pt", map_location="cpu", weights_only=True)
    assert list(slim) == ["state_dict", "meta"]
    assert list(slim["meta"]) == ["name", "run_name", "epoch", "network", "inputs", "normalizer"]
    assert slim["meta"]["inputs"] == {"context_offsets": [-1, 0, 1], "initial_state": initial_state, "derived_fields": False}
    assert slim["meta"]["network"]["out_offsets"] == out_offsets and slim["meta"]["network"]["initial_map"] is True
    assert entry == {"name": "tiny", "file": "tiny.pt", "folder": "tiny_run", "family": "ic", "weight": 0.25,
                     "output": output, "epoch": 2, "parameters": entry["parameters"]}
    assert all(torch.equal(slim["state_dict"][k], v) for k, v in state["model"].items())
    assert compare_checkpoint(tmp_path / "tiny.pt", tmp_path / "tiny.pt")["archive_identical"]


def test_export_rejects_unsupported() -> None:
    """Options the API does not reproduce are refused, and channel counts must match the input recipe."""
    config = {"model": dict(export.REQUIRED_MODEL), "data": dict(export.REQUIRED_DATA), "inference": {"clip_rh": False}}
    with pytest.raises(ValueError, match="clip_rh"):
        export.check_supported(config, "x")
    with pytest.raises(ValueError, match="channels"):
        export.check_channels({"in_channels": 23, "coarse_in_channels": 24},
                              {"context_offsets": [-2, -1, 0, 1, 2], "initial_state": True, "derived_fields": False}, "x")
    export.check_channels({"in_channels": 48, "coarse_in_channels": 40},
                          {"context_offsets": [-6, -3, -2, -1, 0, 1, 2, 3, 6], "initial_state": True,
                           "derived_fields": True}, "x")


def fake_bundle(
    root: Path,
) -> Path:
    """Minimal bundle with the metadata the manifest reads.

    Args:
        root: Folder to create.

    Returns:
        The bundle folder.
    """
    (root / "unets").mkdir(parents=True)
    (root / "linear").mkdir()
    members = [{"name": n, "file": f"{n}.pt", "folder": f"{n}_run", "family": f, "weight": 0.5, "output": "test",
                "epoch": 1, "parameters": 10} for n, f in (("a", "standard"), ("b", "ic"))]
    export.write_members(members, root / "unets")
    metas = {"kernel_ridge": {"versions": ["v1"]}, "mos": {"members": ["m1"]}, "day_mos": {"penalty_multiplier": 0.125},
             "utc00_mix8": {"members": [{"target": "rh", "name": "l12"}]}}
    for name, meta in metas.items():
        np.savez(root / "linear" / f"{name}.npz", meta=np.array(json.dumps(meta)), coef=np.arange(6, dtype=np.float32))
    np.savez(root / "static.npz", dem=np.zeros((70, 35), np.float32))
    return root


def test_manifest_and_compare(
    tmp_path: Path,
) -> None:
    """The manifest lists the components and every file; a bundle equals itself and a changed npz is detected."""
    bundle = fake_bundle(tmp_path / "bundle")
    export.write_manifest(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["components"]["day_mos"]["models"] == ["day-view MOS (penalty x0.125)"]
    assert manifest["components"]["utc00_map"]["models"] == ["rh:l12"]
    assert manifest["components"]["unet_ic"]["models"] == ["b"]
    assert [f["path"] for f in manifest["files"]] == ["linear/day_mos.npz", "linear/kernel_ridge.npz", "linear/mos.npz",
                                                      "linear/utc00_mix8.npz", "static.npz", "unets/members.json"]
    reference = fake_bundle(tmp_path / "reference")
    export.write_manifest(reference)
    assert compare_bundle(bundle, reference)["ok"]
    np.savez(reference / "linear" / "mos.npz", meta=np.array(json.dumps({"members": ["m1"]})),
             coef=np.arange(6, dtype=np.float32) + 1)
    report = compare_bundle(bundle, reference)
    assert not report["ok"] and not report["files"]["linear/mos.npz"]["passed"]


def test_export_cli_reports_missing(
    tmp_path: Path,
) -> None:
    """Without trained members the export stops with the list of commands to run."""
    with pytest.raises(CLIError, match="python -m src.train_unet --member fm30d3"):
        export_cli.main(["--work", str(tmp_path / "empty")])


@pytest.mark.skipif(not (SUBMISSIONS / "final_blend_v10b_mix8_day_w13_fields.npz").is_file() or not RUNS.is_dir(),
                    reason="needs the saved v10b artifacts of the repository")
def test_rebuild_v10b_from_saved_linear_members(
    tmp_path: Path,
) -> None:
    """With the stored U-Net mean, the saved linear predictions rebuild the submitted fields and CSV exactly."""
    ref = np.load(SUBMISSIONS / "final_blend_v10b_mix8_day_w13_fields.npz")
    times = ref["times"].astype(str)
    recipe = recipe_ops.load_recipe()

    def load(path: str | Path) -> np.ndarray:
        with np.load(path) as saved:
            assert np.array_equal(saved["test_times"].astype(str), times)
            return saved["test"].astype(np.float32)

    ridges = [load(sorted(glob.glob(f"{RUNS}/kridge{v}_full*/{PREDICTIONS_FILE}"))[-1]) for v in recipe.ridge_versions]
    moss = [load(sorted(glob.glob(f"{RUNS}/mos{v}_full*/{PREDICTIONS_FILE}"))[-1]) for v in recipe.mos_versions]
    lin = recipe_ops.linear_share(ridges, moss, load(ANALYSIS / "iv9_j7day" / PREDICTIONS_FILE), recipe)
    out = recipe_ops.apply_recipe(ref["unet"], lin, load(ANALYSIS / "utc00r2_p1mix8" / PREDICTIONS_FILE), times, recipe)
    np.testing.assert_array_equal(lin, ref["ridge"])
    np.testing.assert_array_equal(out, ref["blend"])
    csv = tmp_path / "submission.csv"
    write_submission(out, times, None, csv)
    assert recipe_ops.file_md5(csv) == recipe_ops.file_md5(SUBMISSIONS / "final_blend_v10b_mix8_day_w13.csv")


ORIGINAL_FM30 = RUNS / "fm30_k5g_c64_bs16_lr0.0002_ep13_s42_full_20261127-224216" / "checkpoints" / "best.pt"


@pytest.mark.skipif(not ORIGINAL_FM30.is_file() or not (REPO / "app_modelo/artifacts/unets/fm30.pt").is_file(),
                    reason="needs the original fm30 checkpoint and the API bundle")
def test_export_original_checkpoint_matches_api_bundle(
    tmp_path: Path,
) -> None:
    """Exporting the original fm30 best.pt reproduces app_modelo/artifacts/unets/fm30.pt (all records but the random id)."""
    entry = export.export_unet(export.ExportMember("fm30", "standard", 0.6 / 16, ORIGINAL_FM30), tmp_path)
    result = compare_checkpoint(tmp_path / "fm30.pt", REPO / "app_modelo/artifacts/unets/fm30.pt")
    assert result["meta_equal"] and result["tensors_equal"] and result["archive_identical"] and result["same_size"]
    members = json.loads((REPO / "app_modelo/artifacts/unets/members.json").read_text())["members"]
    assert entry == next(m for m in members if m["name"] == "fm30")


def make_export_work(
    tmp_path: Path,
) -> WorkPaths:
    """Work directory with 28 tiny U-Net checkpoints, the four linear API files and static.npz.

    Args:
        tmp_path: pytest temporary folder.

    Returns:
        The work-directory layout.
    """
    paths = WorkPaths(tmp_path / "work")
    state = tiny_state([0], False)
    for run in planned_runs(paths, recipe_ops.load_recipe()):
        if run.component.startswith("unet_"):
            (run.folder / "checkpoints").mkdir(parents=True)
            torch.save({**state, "run_name": f"{run.name}_run"}, run.folder / export_cli.FINAL_CHECKPOINT)
            write_done(run.folder, {})
    linear = fake_bundle(tmp_path / "linear_source") / "linear"
    for component, relative in export.LINEAR_FILES.items():
        target = export_cli.linear_source(paths, component)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((linear.parent / relative).read_bytes())
        write_done(target.parent, {})
    paths.data.mkdir(parents=True)
    np.savez(paths.raw("static.npz"), dem=np.zeros((70, 35), np.float32))
    return paths


def test_export_cli(
    tmp_path: Path,
) -> None:
    """Full export: layout of the API bundle, members.json order and weights, manifest, DONE, self-comparison."""
    paths = make_export_work(tmp_path)
    assert export_cli.main(["--work", str(paths.root)]) == 0
    bundle = paths.bundle
    names = sorted(p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file())
    assert names == sorted([export.FROST_FILE, "manifest.json", "static.npz", "unets/members.json",
                            *export.LINEAR_FILES.values(), *[f"unets/{m.name}.pt" for m in recipe_ops.load_recipe().unets]])
    members = json.loads((bundle / "unets/members.json").read_text())
    assert [m["name"] for m in members["members"]] == TEST_NONIC + TEST_IC
    assert [m["weight"] for m in members["members"]] == [0.6 / 16] * 16 + [0.4 / 12] * 12
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert export.FROST_FILE not in [f["path"] for f in manifest["files"]]  # added after the manifest, as in the API
    assert (paths.ensemble / "export" / "DONE").is_file() and not (bundle.parent / "bundle.tmp").exists()
    reference = tmp_path / "reference"
    shutil.copytree(bundle, reference)
    assert export_cli.main(["--work", str(paths.root), "--force", "--reference-bundle", str(reference)]) == 0
    assert json.loads((paths.ensemble / "export" / "compare_report.json").read_text())["ok"]


def test_export_cli_partial(
    tmp_path: Path,
) -> None:
    """Smoke export: missing members are skipped into bundle_partial/ without manifest and without DONE."""
    paths = make_export_work(tmp_path)
    shutil.rmtree(paths.unet_run("fic"))
    export_cli.linear_source(paths, "day_mos").unlink()
    with pytest.raises(CLIError, match="fic"):
        export_cli.main(["--work", str(paths.root)])
    assert export_cli.main(["--work", str(paths.root), "--allow-missing"]) == 0
    partial = paths.root / export_cli.PARTIAL_BUNDLE
    assert (partial / "unets/fm30d3.pt").is_file() and not (partial / "unets/fic.pt").exists()
    assert not (partial / "manifest.json").exists() and not (paths.ensemble / "export" / "DONE").exists()
