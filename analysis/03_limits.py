"""Local probe: noise floor and data limitation.

1. Oracle bounds: how much of the held-out WRF residual lives in (a) the span of k training EOFs,
   (b) scales >= ~27 km (what a coarse-grid predictor could possibly determine).
2. Learning curve of the per-hour ridge (cur+ctx PCs) vs number of training days.
3. Day-to-day variability of skill (how noisy is a ~10-day public leaderboard / 14-day validation).

    PYTHONPATH=. .venv/bin/python analysis/03_limits.py
"""
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

from jadnet.data.preprocessing import parse_times, regrid_bilinear

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
tr, st = np.load("data/train.npz"), np.load("data/static.npz")
t = parse_times(tr["times"]); N = len(t)
base = regrid_bilinear(tr["X"], st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"])
R4 = tr["Y"].transpose(0, 3, 1, 2) - base  # (N,4,H,W)
hour, day = t.hour.to_numpy(), t.normalize()
days = day.unique(); day_id = np.searchsorted(days.values, day.values)
abs_hour = ((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy(); pos = {h: i for i, h in enumerate(abs_hour)}
EVAL = (0, 3, 6, 9, 12, 15, 18, 21)
NF = 8
fold_of_day = np.minimum(np.arange(len(days)) * NF // len(days), NF - 1)
skill = lambda sse, n: 1 - (np.sqrt(sse / n) / DEN).mean()

# GFS PCs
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

KS = (8, 32, 128)
o_eof = {k: np.zeros(4) for k in KS}; o_smooth = np.zeros(4); o_clim = np.zeros(4); n_tot = 0
NDAYS = (15, 30, 60, 90, 999)
lc = {n: np.zeros(4) for n in NDAYS}; lc_in = np.zeros(4); n_in = 0
per_day = {}
for f in range(NF):
    test_days = np.flatnonzero(fold_of_day == f)
    lo, hi = test_days.min() - 1, test_days.max() + 1
    te = np.isin(day_id, test_days); trm = (day_id < lo) | (day_id > hi)
    for h in EVAL:
        pool = [h] if h == 0 else [h - 1, h, h + 1]
        a = np.flatnonzero(trm & np.isin(hour, pool)); b = np.flatnonzero(te & (hour == h))
        if not len(b):
            continue
        ym = R4[a].mean(0)
        Ya = (R4[a] - ym).reshape(len(a), -1); Yb4 = R4[b] - ym; Yb = Yb4.reshape(len(b), -1)
        n_tot += len(b)
        o_clim += (Yb4**2).mean((2, 3)).sum(0)
        # (a) EOF oracle: project held-out anomalies on training EOFs
        _, _, E = np.linalg.svd(Ya, full_matrices=False)
        for k in KS:
            rec = (Yb @ E[:k].T) @ E[:k]
            o_eof[k] += ((rec - Yb).reshape(len(b), 4, -1) ** 2).mean(2).sum(0)
        # (b) scale oracle: perfect knowledge of the 9x9-px (~27 km) smoothed anomaly
        sm = uniform_filter(Yb4, size=(1, 1, 9, 9), mode="nearest")
        o_smooth += ((Yb4 - sm) ** 2).mean((2, 3)).sum(0)
        # learning curve: nearest n training days (by |day distance| to the fold)
        dist = np.minimum(np.abs(day_id[a] - lo), np.abs(day_id[a] - hi))
        for n in NDAYS:
            sel = dist < n
            Fa = F[a][sel]; m, s = Fa.mean(0), Fa.std(0) + 1e-6
            ymn = R4[a][sel].mean(0).reshape(-1)
            Yan = R4[a][sel].reshape(sel.sum(), -1) - ymn
            U, S, Wt = np.linalg.svd((Fa - m) / s, full_matrices=False)
            W = Wt.T @ ((S / (S**2 + 3.0 * sel.sum()))[:, None] * (U.T @ Yan))
            e = (((F[b] - m) / s) @ W + ymn - R4[b].reshape(len(b), -1)).reshape(len(b), 4, -1)
            lc[n] += (e**2).mean(2).sum(0)
            if n == 999:
                ein = ((((Fa - m) / s) @ W) - Yan).reshape(sel.sum(), 4, -1)
                lc_in += (ein**2).mean(2).sum(0); n_in += sel.sum()
                for j, i in enumerate(b):
                    d = str(day[i].date()); acc = per_day.setdefault(d, [np.zeros(4), 0])
                    acc[0] += (e[j] ** 2).mean(1); acc[1] += 1
    print("fold", f, flush=True)

print("\n[1] Oracle bounds, pooled over 8 blocked folds (skill if ONLY that part were predicted perfectly)")
print("hourly-mean residual only (no weather info):", skill(o_clim, n_tot), np.sqrt(o_clim / n_tot) / DEN)
for k in KS:
    print(f"perfect coefficients of {k:3d} training EOFs   :", round(skill(o_eof[k], n_tot), 4), np.sqrt(o_eof[k] / n_tot) / DEN)
print("perfect >=27 km anomaly, small scales = mean:", round(skill(o_smooth, n_tot), 4), np.sqrt(o_smooth / n_tot) / DEN)
print("\n[2] Ridge learning curve (nearest n training days) -> pooled CV skill, ratios")
for n in NDAYS:
    print(f"n_days<{n:4d}: {skill(lc[n], n_tot):.4f} {np.sqrt(lc[n] / n_tot) / DEN}")
print("in-sample (all days) skill:", round(skill(lc_in, n_in), 4), np.sqrt(lc_in / n_in) / DEN)
print("\n[3] Per-day skill of the ridge (complete days only)")
sk = pd.Series({d: 1 - (np.sqrt(v[0] / v[1]) / DEN).mean() for d, v in per_day.items() if v[1] == 8})
print(sk.describe())
rng = np.random.default_rng(0)
vals = sk.to_numpy()
# pooled skill of random 10-day subsets within a 33-day window (public LB ~30% of test days)
sse_day = np.stack([v[0] for d, v in per_day.items() if v[1] == 8])
sub = []
for _ in range(2000):
    start = rng.integers(0, len(vals) - 33); w = np.arange(start, start + 33)
    pick = rng.choice(w, 10, replace=False)
    sub.append((1 - (np.sqrt(sse_day[pick].sum(0) / (8 * 10)) / DEN).mean()) - (1 - (np.sqrt(sse_day[w].sum(0) / (8 * 33)) / DEN).mean()))
print("public(10 random days) - full(33 days) skill: std %.4f, 5%%..95%% [%.4f, %.4f]" % (np.std(sub), *np.percentile(sub, [5, 95])))
