"""Local inference probe (no training): does averaging a U-Net's predictions of neighbouring hours help?

Loads a trained checkpoint, predicts EVERY validation hour and scores the evaluated hours 03-21 UTC after
smoothing the weather-dependent part of the prediction over t-1, t, t+1 (same WRF run; 00 UTC untouched).

    PYTHONPATH=. .venv/bin/python analysis/12_temporal_smoothing.py <run prefix> [<run prefix> ...]
"""
import glob
import sys

import numpy as np
import pandas as pd
import torch

from jadnet.config import ExperimentConfig, RuntimeSettings
from jadnet.data.dataset import DownscalingDataset, prepare_training_data
from jadnet.data.io import load_static, load_train
from jadnet.evaluation.predict import ResidualDecoder
from jadnet.models.jadnet import build_model
from jadnet.reproducibility import resolve_device
from jadnet.training.checkpoint import load_checkpoint

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
settings = RuntimeSettings(data_dir="data")
device = resolve_device("auto")


def predict_all(path: str):
    state = load_checkpoint(path, map_location=device)
    cfg = ExperimentConfig.model_validate(state["config"])
    static, train = load_static(settings.data_dir, cfg.data), load_train(settings.data_dir, cfg.data)
    data = prepare_training_data(train, static, cfg.data)
    series = data.series
    model = build_model(state["in_channels"], 4, cfg.model, state.get("coarse_channels", 0)).to(device).eval()
    model.load_state_dict(state["model"])
    decoder = ResidualDecoder(data.normalizer, device, cfg.inference.clip_rh)
    loader = torch.utils.data.DataLoader(DownscalingDataset(series, data.val_idx), batch_size=32)
    out = []
    with torch.no_grad():
        for b in loader:
            res = model(b["x"].to(device), b["time"].to(device), b["coarse"].to(device) if "coarse" in b else None)
            out.append(decoder(res, series.base[b["index"]].to(device)).cpu())
    return data, torch.cat(out).numpy()


for prefix in sys.argv[1:]:
    (path,) = glob.glob(f"/tmp/jadnet-artifacts/runs/{prefix}*/checkpoints/best.pt")
    data, pred = predict_all(path)
    se = data.series
    vi = data.val_idx
    hours = se.times.hour.to_numpy()
    Y, base = se.targets.numpy(), se.base.numpy()
    ti = data.train_idx
    hm = np.stack([(Y[ti][hours[ti] == h] - base[ti][hours[ti] == h]).mean(0) for h in range(24)])
    anom = pred - base[vi] - hm[hours[vi]]  # weather-dependent part
    ah = ((se.times[vi] - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy()
    pos = {h: i for i, h in enumerate(ah)}
    ev = np.flatnonzero(np.isin(hours[vi], [3, 6, 9, 12, 15, 18, 21]))
    saved = np.load(path.replace("checkpoints/best.pt", "predictions.npz"))
    same = np.isin(vi, saved["val_idx"])
    print(f"\n{prefix}: device {device}, {len(vi)} validation hours | max |local - Modal| on the saved hours: {np.abs(pred[same] - saved['val']).max():.4f}")

    def score(fields):
        r = np.sqrt(((fields - Y[vi][ev]) ** 2).mean((0, 2, 3))) / DEN
        return f"{1 - r.mean():.4f} {r}"

    for w in (0.0, 0.15, 0.25, 0.33):
        sm = np.stack([
            (1 - 2 * w) * anom[i] + w * anom[pos[ah[i] - 1]] + w * anom[pos[ah[i] + 1]] if (ah[i] - 1 in pos and ah[i] + 1 in pos) else anom[i]
            for i in ev
        ])
        fields = base[vi][ev] + hm[hours[vi][ev]] + sm
        fields[:, 0] = fields[:, 0].clip(0, 100)
        print(f"  neighbour weight {w:.2f}: 03-21 UTC skill {score(fields)}")
    np.savez_compressed(path.replace("checkpoints/best.pt", "val_all_local.npz"), val_all=pred, val_all_idx=vi)
