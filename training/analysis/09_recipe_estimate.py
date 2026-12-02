"""Local estimate of the candidate recipe on both folds, before the Modal runs finish:
U-Net (saved predictions) with 00 UTC replaced by the closed-form initial-condition map, averaged with the
tuned per-hour ridge (jadnet.ridge settings) for 03..21 UTC.

    PYTHONPATH=. .venv/bin/python analysis/09_recipe_estimate.py
"""
import glob

import numpy as np
import pandas as pd
import torch

from jadnet.config import RuntimeSettings, parse_config
from jadnet.data.dataset import prepare_training_data
from jadnet.data.io import load_static, load_train
from jadnet.data.preprocessing import EVALUATION_HOURS, regrid_bilinear, to_channels_first
from jadnet.pipeline import fit_reinit_map
from jadnet.ridge import RidgeConfig, _Features, _fit_predict

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
np.set_printoptions(precision=4, suppress=True, linewidth=200)
yaml_text = open("configs/jadnet.yaml").read()
settings = RuntimeSettings(data_dir="data")
rc = RidgeConfig()

for label, pattern, overrides in (("NEAR", "v2skill_", []), ("FAR ", "extrapv2_", ["data.val_days=30", "data.embargo_hours=408"])):
    cfg = parse_config(yaml_text, overrides)
    static, train = load_static(settings.data_dir, cfg.data), load_train(settings.data_dir, cfg.data)
    data = prepare_training_data(train, static, cfg.data); se = data.series
    p = np.load(glob.glob(f"/tmp/jadnet-artifacts/runs/{pattern}*/predictions.npz")[0]); idx, unet = p["val_idx"], p["val"].copy()
    hours = se.times.hour.to_numpy(); h = hours[idx]; Y = se.targets[idx].numpy(); base = se.base.numpy()
    # closed-form 00 UTC map
    coef = fit_reinit_map(se, data.train_idx, 45.0, 1.0)
    z = se.inputs[idx[h == 0]]
    res = coef[:, 0] + (coef[:, 1:] * z.unsqueeze(1)).sum(2)
    std, mean = torch.tensor(data.normalizer.residual_std).view(1, -1, 1, 1), torch.tensor(data.normalizer.residual_mean).view(1, -1, 1, 1)
    init = (se.base[idx[h == 0]] + res * std + mean).numpy(); init[:, 0] = init[:, 0].clip(0, 100)
    # tuned ridge
    feats = _Features(train.gfs[data.train_idx], rc)(train)
    residual = (to_channels_first(train.wrf) - base).reshape(len(hours), -1)
    stamps = se.times
    age = np.asarray((stamps[data.train_idx].max() - stamps) / pd.Timedelta(days=1), dtype=float); w = np.exp(-age / rc.recency_tau_days)
    in_train = np.zeros(len(hours), bool); in_train[data.train_idx] = True
    ridge = np.empty_like(unet)
    for hh in EVALUATION_HOURS:
        pool = [hh] if hh == 0 else [x for x in range(hh - rc.hour_pool, hh + rc.hour_pool + 1) if 1 <= x <= 23]
        fit = np.flatnonzero(in_train & np.isin(hours, pool)); m = h == hh
        (out,) = _fit_predict(feats[fit], residual[fit], w[fit], [feats[idx[m]]], rc.alpha)
        ridge[m] = out.reshape(-1, 4, 70, 35) + base[idx[m]]
    ridge[:, 0] = ridge[:, 0].clip(0, 100)

    def show(name, pred, mask=None):
        mask = np.ones(len(h), bool) if mask is None else mask
        r = np.sqrt(((pred[mask] - Y[mask]) ** 2).mean((0, 2, 3))) / DEN
        print(f"  {name:52s} skill {1 - r.mean():.4f} {r}")

    print(f"{label}: {len(idx)} evaluated hours")
    show("U-Net", unet); show("ridge (tuned)", ridge)
    show("00 UTC only: U-Net", unet, h == 0); show("00 UTC only: ridge", ridge, h == 0)
    fixed = unet.copy(); fixed[h == 0] = init
    show("00 UTC only: closed-form map", fixed, h == 0)
    show("U-Net + closed-form 00 UTC", fixed)
    for wgt in (0.5, 0.6, 0.7):
        mix = wgt * unet + (1 - wgt) * ridge; mix[h == 0] = init
        show(f"{wgt:.1f} U-Net + {1 - wgt:.1f} ridge (03-21) + closed-form 00", mix)
    for path in sorted(glob.glob("/tmp/jadnet-artifacts/runs/eofmlp*/predictions.npz")):
        q = np.load(path)
        if "val_idx" not in q.files or not np.array_equal(q["val_idx"], idx):
            continue
        mlp = q["val"]
        show("EOF-MLP", mlp)
        for wu, wr, wm in ((1 / 3, 1 / 3, 1 / 3), (0.4, 0.3, 0.3), (0.5, 0.25, 0.25), (0.5, 0.0, 0.5)):
            mix = wu * unet + wr * ridge + wm * mlp; mix[h == 0] = init
            show(f"{wu:.2f} U-Net + {wr:.2f} ridge + {wm:.2f} EOF-MLP + closed-form 00", mix)
        e = [(x - Y)[h != 0].reshape(-1) for x in (unet, ridge, mlp)]
        print("  error correlation (03-21 UTC): U-Net/ridge %.3f, U-Net/EOF-MLP %.3f, ridge/EOF-MLP %.3f" % tuple(
            float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b))) for a, b in ((e[0], e[1]), (e[0], e[2]), (e[1], e[2]))))
