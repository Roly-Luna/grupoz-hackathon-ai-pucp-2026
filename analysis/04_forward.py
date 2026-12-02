"""Local probe: the real test condition is FORWARD extrapolation (train ends 30 Jun, test = +2..+35 days).

Forward-chaining evaluation: fit on days <= D, evaluate on days D+2 .. D+35, for several origins D.
Compares how the training window / drift handling changes the per-hour ridge skill, by lead-time bin.

    PYTHONPATH=. .venv/bin/python analysis/04_forward.py
"""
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
dnum = ((t.normalize() - pd.Timestamp("2024-01-01")) // pd.Timedelta(days=1)).to_numpy()  # calendar day number
abs_hour = ((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy(); pos = {h: i for i, h in enumerate(abs_hour)}
EVAL = (0, 3, 6, 9, 12, 15, 18, 21)

Xf = tr["X"].reshape(N, -1).astype(np.float64)
Z = (Xf - Xf.mean(0)) / np.tile(tr["X"].reshape(N, -1, 4).std((0, 1)), 17 * 13)
_, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
P = Z @ Vt[:32].T
def at(o):
    out = np.empty_like(P)
    for i, h in enumerate(abs_hour):
        step = -1 if o > 0 else 1
        out[i] = P[next(pos[h + k] for k in range(o, step, step) if h + k in pos)]
    return out
F = np.hstack([P] + [at(o) for o in (-2, -1, 1, 2)])
# slow background state seen by GFS: trailing 10-day mean of the PCs (computable on test: inputs only)
udays = np.unique(dnum)
daymean = {d: P[dnum == d].mean(0) for d in udays}
slow = np.stack([np.mean([daymean[k] for k in udays if d - 10 <= k <= d], axis=0) for d in dnum])
DOY = ((dnum - dnum.mean()) / dnum.std())[:, None]


def ridge(Fa, Ya, Fb, w=None, alpha=3.0):
    w = np.ones(len(Fa)) if w is None else w * len(w) / w.sum()
    m = (w[:, None] * Fa).sum(0) / w.sum(); s = np.sqrt((w[:, None] * (Fa - m) ** 2).sum(0) / w.sum()) + 1e-6
    ym = (w[:, None] * Ya).sum(0) / w.sum()
    A = (Fa - m) / s * np.sqrt(w)[:, None]
    U, S, Wt = np.linalg.svd(A, full_matrices=False)
    W = Wt.T @ ((S / (S**2 + alpha * len(Fa)))[:, None] * (U.T @ ((Ya - ym) * np.sqrt(w)[:, None])))
    return lambda Q: ((Q - m) / s) @ W + ym


VARIANTS = ["all", "last60", "last30", "expw45", "expw25", "all+recentbias20", "all+doy", "all+slow", "last60+slow", "nomodel:recentmean20", "nomodel:allmean"]
ORIGINS = [pd.Timestamp(d) for d in ("2024-04-20", "2024-05-05", "2024-05-18", "2024-05-27")]
BINS = [(2, 12), (13, 23), (24, 35)]
sse = {v: np.zeros((len(ORIGINS), len(BINS), 4)) for v in VARIANTS}; cnt = np.zeros((len(ORIGINS), len(BINS)))
for io, origin in enumerate(ORIGINS):
    D = (origin - pd.Timestamp("2024-01-01")).days
    for h in EVAL:
        pool = [h] if h == 0 else [h - 1, h, h + 1]
        a = np.flatnonzero((dnum <= D) & np.isin(hour, pool))
        age = D - dnum[a]
        for ib, (l0, l1) in enumerate(BINS):
            b = np.flatnonzero((dnum >= D + l0) & (dnum <= D + l1) & (hour == h))
            if not len(b):
                continue
            cnt[io, ib] += len(b)
            Ya, Yb = R[a], R[b]
            preds = {
                "all": ridge(F[a], Ya, F[b]) if False else None,
            }
            def run(name, fa, fb, sel=None, w=None):
                sel = np.ones(len(a), bool) if sel is None else sel
                return ridge(fa[sel], Ya[sel], None, None if w is None else w[sel])(fb)
            out = {}
            out["all"] = run("all", F[a], F[b])
            out["last60"] = run("l60", F[a], F[b], age < 60)
            out["last30"] = run("l30", F[a], F[b], age < 30)
            out["expw45"] = run("e45", F[a], F[b], w=np.exp(-age / 45))
            out["expw25"] = run("e25", F[a], F[b], w=np.exp(-age / 25))
            fit_all = ridge(F[a], Ya, None)
            rec = age < 20
            out["all+recentbias20"] = fit_all(F[b]) + (Ya[rec] - fit_all(F[a][rec])).mean(0)
            out["all+doy"] = run("doy", np.hstack([F[a], DOY[a]]), np.hstack([F[b], DOY[b]]))
            out["all+slow"] = run("slow", np.hstack([F[a], slow[a]]), np.hstack([F[b], slow[b]]))
            out["last60+slow"] = run("slow60", np.hstack([F[a], slow[a]]), np.hstack([F[b], slow[b]]), age < 60)
            out["nomodel:recentmean20"] = np.broadcast_to(Ya[rec].mean(0), Yb.shape)
            out["nomodel:allmean"] = np.broadcast_to(Ya.mean(0), Yb.shape)
            for v in VARIANTS:
                sse[v][io, ib] += ((out[v] - Yb).reshape(len(b), 4, -1) ** 2).mean(2).sum(0)
    print("origin", origin.date(), "eval hours per bin", cnt[io], flush=True)

sk = lambda s, n: 1 - (np.sqrt(s / n) / DEN).mean()
print("\nvariant | pooled skill (all origins, all leads) | by lead bin +2..12, +13..23, +24..35 | per-origin | ratios RH T U V")
for v in VARIANTS:
    tot = sk(sse[v].sum((0, 1)), cnt.sum())
    bins = [sk(sse[v][:, ib].sum(0), cnt[:, ib].sum()) for ib in range(len(BINS))]
    orig = [sk(sse[v][io].sum(0), cnt[io].sum()) for io in range(len(ORIGINS))]
    print(f"{v:22s} | {tot:.4f} | {np.array(bins)} | {np.array(orig)} | {np.sqrt(sse[v].sum((0, 1)) / cnt.sum()) / DEN}")
