"""Local probe: per-hour ridge vs U-Net on the SAME two folds, near (train<=15 Jun -> 17-30 Jun) and far
(train<=14 May -> 1-30 Jun), and what a 50/50 average of both would score.

    PYTHONPATH=. .venv/bin/python analysis/06_ridge_vs_unet.py
"""
import glob

import numpy as np
import pandas as pd

from jadnet.data.preprocessing import parse_times, regrid_bilinear

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
np.set_printoptions(precision=4, suppress=True, linewidth=200)
tr, st = np.load("data/train.npz"), np.load("data/static.npz")
t = parse_times(tr["times"]); N = len(t)
base = regrid_bilinear(tr["X"], st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"])
Yc = tr["Y"].transpose(0, 3, 1, 2)
R = (Yc - base).reshape(N, -1).astype(np.float32)
hour = t.hour.to_numpy()
abs_hour = ((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy(); pos = {h: i for i, h in enumerate(abs_hour)}
Xf = tr["X"].reshape(N, -1).astype(np.float64)
Z = (Xf - Xf.mean(0)) / np.tile(tr["X"].reshape(N, -1, 4).std((0, 1)), 17 * 13)
_, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
P = (Z - Z.mean(0)) @ Vt[:32].T
def at(o):
    out = np.empty_like(P)
    for i, h in enumerate(abs_hour):
        step = -1 if o > 0 else 1
        out[i] = P[next(pos[h + k] for k in range(o, step, step) if h + k in pos)]
    return out
F = np.hstack([P] + [at(o) for o in (-2, -1, 1, 2)])

def ridge_predict(train_mask, idx, tau=None, alpha=3.0):
    """Physical-unit prediction (len(idx),4,H,W) with one ridge per evaluated hour."""
    out = np.empty((len(idx), R.shape[1]), dtype=np.float32)
    last = t[train_mask].max()
    for h in np.unique(hour[idx]):
        pool = [h] if h == 0 else [h - 1, h, h + 1]
        a = np.flatnonzero(train_mask & np.isin(hour, pool)); sel = hour[idx] == h
        w = np.ones(len(a)) if tau is None else np.exp(-np.asarray((last - t[a]) / pd.Timedelta(days=1), dtype=float) / tau)
        w = w * len(w) / w.sum()
        m = (w[:, None] * F[a]).sum(0) / w.sum(); s = np.sqrt((w[:, None] * (F[a] - m) ** 2).sum(0) / w.sum()) + 1e-6
        ym = (w[:, None] * R[a]).sum(0) / w.sum()
        U, S, Wt = np.linalg.svd((F[a] - m) / s * np.sqrt(w)[:, None], full_matrices=False)
        W = Wt.T @ ((S / (S**2 + alpha * len(a)))[:, None] * (U.T @ ((R[a] - ym) * np.sqrt(w)[:, None])))
        out[sel] = ((F[idx[sel]] - m) / s) @ W + ym
    pred = out.reshape(len(idx), 4, 70, 35) + base[idx]
    pred[:, 0] = pred[:, 0].clip(0, 100)
    return pred

def score(pred, idx):
    r = np.sqrt(((pred - Yc[idx]) ** 2).mean((0, 2, 3))) / DEN
    return f"{1 - r.mean():.4f} {r}"

for label, pattern, cutoff in (("NEAR  train<=15 Jun -> 17-30 Jun", "v2skill_", "2024-06-16"), ("FAR   train<=14 May -> 1-30 Jun ", "extrapv2_", "2024-05-15")):
    p = np.load(glob.glob(f"/tmp/jadnet-artifacts/runs/{pattern}*/predictions.npz")[0])
    idx, unet = p["val_idx"], p["val"]
    mask = np.asarray(t < pd.Timestamp(cutoff))
    print(f"\n{label} ({len(idx)} evaluated hours)")
    print("  U-Net                 ", score(unet, idx))
    for name, tau in (("ridge (uniform)", None), ("ridge (recency tau=45)", 45.0)):
        rp = ridge_predict(mask, idx, tau)
        print(f"  {name:22s}", score(rp, idx))
        for w in (0.5, 0.7):
            print(f"    {w:.1f} U-Net + {1 - w:.1f} ridge ", score(w * unet + (1 - w) * rp, idx))
        e_u, e_r = (unet - Yc[idx]).reshape(len(idx), 4, -1), (rp - Yc[idx]).reshape(len(idx), 4, -1)
        corr = [(e_u[:, c] * e_r[:, c]).mean() / np.sqrt((e_u[:, c] ** 2).mean() * (e_r[:, c] ** 2).mean()) for c in range(4)]
        print("    error correlation U-Net vs ridge (RH,T,U,V):", np.array(corr))
