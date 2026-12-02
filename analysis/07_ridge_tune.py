"""Local probe: tune the per-hour ridge under FORWARD evaluation (fit <= D, score D+2..D+35; 4 origins).

    PYTHONPATH=. .venv/bin/python analysis/07_ridge_tune.py
"""
import itertools

import numpy as np
import pandas as pd

from jadnet.data.preprocessing import parse_times, regrid_bilinear

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
np.set_printoptions(precision=4, suppress=True, linewidth=200)
tr, st = np.load("data/train.npz"), np.load("data/static.npz")
t = parse_times(tr["times"]); N = len(t)
base = regrid_bilinear(tr["X"], st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"])
R = (tr["Y"].transpose(0, 3, 1, 2) - base).reshape(N, -1).astype(np.float32)
hour = t.hour.to_numpy()
dnum = ((t.normalize() - pd.Timestamp("2024-01-01")) // pd.Timedelta(days=1)).to_numpy()
abs_hour = ((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy(); pos = {h: i for i, h in enumerate(abs_hour)}
Xf = tr["X"].reshape(N, -1).astype(np.float64)
Z = (Xf - Xf.mean(0)) / np.tile(tr["X"].reshape(N, -1, 4).std((0, 1)), 17 * 13)
_, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
PALL = (Z - Z.mean(0)) @ Vt[:64].T
def at(P, o):
    out = np.empty_like(P)
    for i, h in enumerate(abs_hour):
        step = -1 if o > 0 else 1
        out[i] = P[next(pos[h + k] for k in range(o, step, step) if h + k in pos)]
    return out
SHIFT = {o: at(PALL, o) for o in (-6, -4, -2, -1, 1, 2, 4, 6)}
first = {d: PALL[dnum == d][np.argmin(hour[dnum == d])] for d in np.unique(dnum)}
IC = np.stack([first[d] for d in dnum])

def feats(k, kind):
    cols = [PALL[:, :k]]
    if kind != "cur":
        cols += [SHIFT[o][:, :k] for o in (-2, -1, 1, 2)]
    if kind == "rich":
        cols += [SHIFT[o][:, :k] for o in (-6, -4, 4, 6)] + [IC[:, :k]]
    return np.hstack(cols)

EVAL = (0, 3, 6, 9, 12, 15, 18, 21)
ORIGINS = [(pd.Timestamp(d) - pd.Timestamp("2024-01-01")).days for d in ("2024-04-20", "2024-05-05", "2024-05-18", "2024-05-27")]
ALPHAS = (0.3, 1.0, 3.0, 10.0)
rows = []
for k, kind, tau, pool_w in itertools.product((16, 32, 64), ("cur", "ctx", "rich"), (None, 45.0, 25.0), (1, 2)):
    F = feats(k, kind)
    sse = np.zeros((len(ALPHAS), len(ORIGINS), 4)); cnt = np.zeros(len(ORIGINS))
    for io, D in enumerate(ORIGINS):
        for h in EVAL:
            pool = [h] if h == 0 else [x for x in range(h - pool_w, h + pool_w + 1) if 1 <= x <= 23]
            a = np.flatnonzero((dnum <= D) & np.isin(hour, pool)); b = np.flatnonzero((dnum >= D + 2) & (dnum <= D + 35) & (hour == h))
            w = np.ones(len(a)) if tau is None else np.exp(-(D - dnum[a]) / tau)
            w = w * len(w) / w.sum()
            m = (w[:, None] * F[a]).sum(0) / w.sum(); s = np.sqrt((w[:, None] * (F[a] - m) ** 2).sum(0) / w.sum()) + 1e-6
            ym = (w[:, None] * R[a]).sum(0) / w.sum()
            U, S, Wt = np.linalg.svd((F[a] - m) / s * np.sqrt(w)[:, None], full_matrices=False)
            UtY = U.T @ ((R[a] - ym) * np.sqrt(w)[:, None]); Q = ((F[b] - m) / s) @ Wt.T
            if io == 0 and h == 0:
                pass
            cnt[io] += len(b) if h == EVAL[0] or True else 0
            for ia, al in enumerate(ALPHAS):
                e = (Q @ ((S / (S**2 + al * len(a)))[:, None] * UtY) + ym - R[b]).reshape(len(b), 4, -1)
                sse[ia, io] += (e**2).mean(2).sum(0)
    for ia, al in enumerate(ALPHAS):
        per = 1 - (np.sqrt(sse[ia] / cnt[:, None]) / DEN).mean(1)
        rows.append((1 - (np.sqrt(sse[ia].sum(0) / cnt.sum()) / DEN).mean(), k, kind, tau, pool_w, al, per))
    print(k, kind, tau, pool_w, "done", flush=True)
rows.sort(key=lambda r: -r[0])
print("\npooled skill | K | features | tau | hour pool +-| alpha | per-origin skill")
for r in rows[:12]:
    print(f"{r[0]:.4f} | {r[1]:2d} | {r[2]:4s} | {r[3]} | {r[4]} | {r[5]:<4} | {r[6]}")
ref = next(r for r in rows if r[1:6] == (32, "ctx", None, 1, 3.0))
print(f"reference (K=32, ctx, uniform, +-1, alpha=3): {ref[0]:.4f} {ref[6]}")
