"""Local probe: (i) cost of NOT training on the last 15 days (validation-split models stop at 15 Jun),
(ii) how much of the forward loss is a drifting mean residual (oracle), (iii) how novel the test GFS regime is.

    PYTHONPATH=. .venv/bin/python analysis/05_recency.py
"""
import numpy as np
import pandas as pd

from jadnet.data.preprocessing import parse_times, regrid_bilinear

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
np.set_printoptions(precision=4, suppress=True, linewidth=200)
tr, te, st = np.load("data/train.npz"), np.load("data/test.npz"), np.load("data/static.npz")
t = parse_times(tr["times"]); N = len(t); tt = parse_times(te["times"])
base = regrid_bilinear(tr["X"], st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"])
R = (tr["Y"].transpose(0, 3, 1, 2) - base).reshape(N, -1).astype(np.float32)
hour = t.hour.to_numpy()
dnum = ((t.normalize() - pd.Timestamp("2024-01-01")) // pd.Timedelta(days=1)).to_numpy()
abs_hour = ((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy(); pos = {h: i for i, h in enumerate(abs_hour)}
EVAL = (0, 3, 6, 9, 12, 15, 18, 21)
Xf = tr["X"].reshape(N, -1).astype(np.float64)
mu = Xf.mean(0); sd = np.tile(tr["X"].reshape(N, -1, 4).std((0, 1)), 17 * 13)
Z = (Xf - mu) / sd
zc = Z.mean(0)
_, S, Vt = np.linalg.svd(Z - zc, full_matrices=False)
P = (Z - zc) @ Vt[:32].T
def at(o):
    out = np.empty_like(P)
    for i, h in enumerate(abs_hour):
        step = -1 if o > 0 else 1
        out[i] = P[next(pos[h + k] for k in range(o, step, step) if h + k in pos)]
    return out
F = np.hstack([P] + [at(o) for o in (-2, -1, 1, 2)])

def ridge(Fa, Ya, w=None, alpha=3.0):
    w = np.ones(len(Fa)) if w is None else w * len(w) / w.sum()
    m = (w[:, None] * Fa).sum(0) / w.sum(); s = np.sqrt((w[:, None] * (Fa - m) ** 2).sum(0) / w.sum()) + 1e-6
    ym = (w[:, None] * Ya).sum(0) / w.sum()
    U, Sv, Wt = np.linalg.svd((Fa - m) / s * np.sqrt(w)[:, None], full_matrices=False)
    W = Wt.T @ ((Sv / (Sv**2 + alpha * len(Fa)))[:, None] * (U.T @ ((Ya - ym) * np.sqrt(w)[:, None])))
    return lambda Q: ((Q - m) / s) @ W + ym

ORIGINS = [pd.Timestamp(d) for d in ("2024-04-20", "2024-05-05", "2024-05-18", "2024-05-27")]
names = ["train<=D (full fit)", "train<=D-15 (val-split fit)", "train<=D expw45", "train<=D + oracle mean-bias", "train<=D + oracle day-bias"]
sse = {n: np.zeros(4) for n in names}; cnt = 0
for origin in ORIGINS:
    D = (origin - pd.Timestamp("2024-01-01")).days
    for h in EVAL:
        pool = [h] if h == 0 else [h - 1, h, h + 1]
        a = np.flatnonzero((dnum <= D) & np.isin(hour, pool)); a15 = np.flatnonzero((dnum <= D - 15) & np.isin(hour, pool))
        b = np.flatnonzero((dnum >= D + 2) & (dnum <= D + 35) & (hour == h))
        cnt += len(b)
        full = ridge(F[a], R[a])(F[b]); gap = ridge(F[a15], R[a15])(F[b]); ew = ridge(F[a], R[a], np.exp(-(D - dnum[a]) / 45))(F[b])
        err = full - R[b]
        outs = {names[0]: full, names[1]: gap, names[2]: ew, names[3]: full - err.mean(0)}
        day_bias = np.zeros_like(err)
        for d in np.unique(dnum[b]):
            pass
        outs[names[4]] = full  # filled below with all hours of the day
        for n in names[:4]:
            sse[n] += ((outs[n] - R[b]).reshape(len(b), 4, -1) ** 2).mean(2).sum(0)
    # oracle day-bias: remove the day-mean error map over the 8 eval hours of each day
    errs = {}
    for h in EVAL:
        pool = [h] if h == 0 else [h - 1, h, h + 1]
        a = np.flatnonzero((dnum <= D) & np.isin(hour, pool)); b = np.flatnonzero((dnum >= D + 2) & (dnum <= D + 35) & (hour == h))
        e = ridge(F[a], R[a])(F[b]) - R[b]
        for j, i in enumerate(b):
            errs.setdefault(dnum[i], []).append(e[j])
    for d, lst in errs.items():
        E = np.stack(lst); E = E - E.mean(0)
        sse[names[4]] += (E.reshape(len(lst), 4, -1) ** 2).mean(2).sum(0)
    print("origin", origin.date(), flush=True)
print("\n[i/ii] forward evaluation D+2..D+35, pooled over 4 origins")
for n in names:
    r = np.sqrt(sse[n] / cnt) / DEN
    print(f"{n:30s} skill {1 - r.mean():.4f} ratios {r}")

print("\n[iii] novelty of the GFS regime (Mahalanobis distance in the first 32 train PCs, per hour)")
Zt = (te["X"].reshape(len(tt), -1).astype(np.float64) - mu) / sd
Pt = (Zt - zc) @ Vt[:32].T
scale = P.std(0)
md = lambda Q: np.sqrt(((Q / scale) ** 2).mean(1))
jun = (t.month == 6)
print("train all: median %.2f p90 %.2f | train June: median %.2f p90 %.2f | test: median %.2f p90 %.2f" % (
    np.median(md(P)), np.percentile(md(P), 90), np.median(md(P[jun])), np.percentile(md(P[jun]), 90), np.median(md(Pt)), np.percentile(md(Pt), 90)))
print("leading PCs mean (in train std units): June", (P[jun].mean(0) / scale)[:6], "| test", (Pt.mean(0) / scale)[:6])
print("fraction of test hours beyond the train p99 distance:", (md(Pt) > np.percentile(md(P), 99)).mean())
wk = pd.Series(md(Pt)).groupby(((tt - tt[0]).days // 7)).median()
print("test median distance by week:", wk.to_numpy())
# residual variance not captured by the 32 train PCs
rec = lambda Zc: ((Zc - zc) - ((Zc - zc) @ Vt[:32].T) @ Vt[:32]).var() / (Zc - zc).var()
print("GFS variance outside the 32 train PCs: train %.3f | test %.3f" % (rec(Z), rec(Zt)))
