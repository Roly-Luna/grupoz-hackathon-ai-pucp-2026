from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from jadnet.config import load_config
from jadnet.evaluation.metrics import CLIMATOLOGY_RMSE, evaluate, skill_score
from jadnet.evaluation.submission import build_submission_ids, write_submission
from jadnet.training.early_stopping import EarlyStopping
from jadnet.training.losses import SkillScoreLoss
from jadnet.training.trainer import ModelEMA


def test_skill_loss_matches_official_metric_in_physical_units():
    residual_std = [10.0, 1.5, 2.0, 2.5]
    loss_fn = SkillScoreLoss(residual_std, CLIMATOLOGY_RMSE)
    torch.manual_seed(0)
    pred, target = torch.randn(3, 4, 70, 35), torch.randn(3, 4, 70, 35)
    loss, per_var = loss_fn(pred, target)
    scale = torch.tensor(residual_std)[None, :, None, None]
    expected = 1 - evaluate(pred * scale, target * scale)["skill_score"]  # residual errors == field errors
    assert per_var.shape == (4,)
    assert loss.item() == pytest.approx(expected, rel=1e-4)


def test_model_ema_tracks_weights_with_warmup():
    model = torch.nn.Linear(2, 1)
    ema = ModelEMA(model, decay=0.9)
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model)  # warm-up decay = 2/11: ema = (w - 1) * 2/11 + w * 9/11
    torch.testing.assert_close(ema.module.weight, model.weight - 2 / 11)
    assert not any(p.requires_grad for p in ema.module.parameters())

ROOT = Path(__file__).resolve().parents[1]


def test_skill_score_reference_points():
    assert skill_score(CLIMATOLOGY_RMSE) == pytest.approx(0.0)
    assert skill_score([0, 0, 0, 0]) == pytest.approx(1.0)
    assert skill_score([c * 0.7 for c in CLIMATOLOGY_RMSE]) == pytest.approx(0.3)


def test_evaluate_matches_numpy_rmse():
    rng = np.random.default_rng(1)
    pred, target = rng.normal(size=(5, 4, 7, 3)), rng.normal(size=(5, 4, 7, 3))
    metrics = evaluate(torch.from_numpy(pred), torch.from_numpy(target), chunk=2)
    expected = np.sqrt(((pred - target) ** 2).mean(axis=(0, 2, 3)))
    assert metrics["rmse_T"] == pytest.approx(expected[1])
    assert metrics["skill_score"] == pytest.approx(skill_score(expected))


def test_submission_ids_order():
    ids = build_submission_ids(["2024070200", "2024070203"], n_rows=70, n_cols=35)
    assert len(ids) == 2 * 70 * 35
    assert ids[0] == "2024070200_00_00"
    assert ids[1] == "2024070200_00_01"
    assert ids[35] == "2024070200_01_00"
    assert ids[2450] == "2024070203_00_00"


def test_write_submission_validates_against_sample(tmp_path: Path):
    times = ["2024070200"]
    sample = tmp_path / "sample.csv"
    pd.DataFrame({"id": build_submission_ids(times, 2, 3), "RH": 0, "T": 0, "U": 0, "V": 0}).to_csv(sample, index=False)
    preds = np.arange(4 * 2 * 3, dtype=np.float32).reshape(1, 4, 2, 3)
    frame = write_submission(preds, times, sample, tmp_path / "sub.csv")
    assert frame.loc[1, "id"] == "2024070200_00_01"
    assert frame.loc[1, "T"] == preds[0, 1, 0, 1]
    with pytest.raises(ValueError):
        write_submission(preds, ["2024070203"], sample, tmp_path / "bad.csv")


def test_early_stopping_patience():
    es = EarlyStopping(patience=2, min_delta=0.01)
    assert es.step(0.10) and not es.should_stop
    assert not es.step(0.105)  # below min_delta
    assert not es.step(0.09) and es.should_stop


def test_project_config_is_valid_and_overridable():
    cfg = load_config(ROOT / "configs" / "jadnet.yaml", ["training.epochs=1", "data.context_offsets=[-2, -1, 0]"])
    assert cfg.training.epochs == 1 and cfg.data.context_offsets == [-2, -1, 0]
    for bad in ("[-1, 1]", "[1, 0]", "[0, 0]", "[0, 13]"):  # no t / unsorted / duplicated / too far
        with pytest.raises(ValueError):
            load_config(ROOT / "configs" / "jadnet.yaml", [f"data.context_offsets={bad}"])
    with pytest.raises(ValueError):
        load_config(ROOT / "configs" / "jadnet.yaml", ["training.unknown=1"])
