"""Local probe: which GFS information explains WRF? Blocked CV over the whole training period (not one 14-day fold).

Per eval-hour ridge from GFS principal components to the per-pixel residual WRF - bilinear(GFS).
Feature sets differ only in the temporal context given to the model.

    PYTHONPATH=. .venv/bin/python analysis/02_info_probe.py
"""
import numpy as np
import pandas as pd

from jadnet.data.preprocessing import parse_times, regrid_bilinear

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
tr, st = np.load("data/train.npz"), np.load("data/static.npz")
X, t = tr["X"].astype(np.float64), parse_times(tr["times"])
N = len(t)
base = regrid_bilinear(tr["X"], st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"])
R = (tr["Y"].transpose(0, 3, 1, 2) - base).reshape(N, -1).astype(np.float32)  # residual target, (N, 4*H*W)
hour, day = t.hour.to_numpy(), t.normalize()
days = day.unique()
day_id = np.searchsorted(days.values, day.values)
abs_hour = ((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy()
pos = {h: i for i, h in enumerate(abs_hour)}

# ---- GFS principal components (inputs only)
Xf = X.reshape(N, -1)
mu, sd = Xf.mean(0), X.reshape(N, -1, 4).std((0, 1))
Z = (Xf - mu) / np.tile(sd, 17 * 13)
K = 32
_, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
P = Z @ Vt[:K].T  # (N, K)


def at(offset):  # PCs at t+offset, nearest available hour toward t
    out = np.empty_like(P)
    for i, h in enumerate(abs_hour):
        step = -1 if offset > 0 else 1
        out[i] = P[next(pos[h + o] for o in range(offset, step, step) if h + o in pos)] if offset else P[i]
    return out


def per_day(fn):  # day-level feature broadcast to its hours
    table = np.stack([fn(P[day_id == d], hour[day_id == d]) for d in range(len(days))])
    return table


def shift_day(table, k):  # feature of calendar day d+k (nearest existing day if missing)
    dates = days.values
    out = np.empty_like(table)
    for d in range(len(dates)):
        target = dates[d] + np.timedelta64(k, "D")
        j = np.argmin(np.abs(dates - target))
        out[d] = table[j]
    return out


first = per_day(lambda p, h: p[np.argmin(h)])  # 00 UTC state = WRF initial condition
mean = per_day(lambda p, h: p.mean(0))
night = per_day(lambda p, h: p[(h >= 6) & (h <= 11)].mean(0) if ((h >= 6) & (h <= 11)).any() else p.mean(0))
after = per_day(lambda p, h: p[(h >= 17) & (h <= 22)].mean(0) if ((h >= 17) & (h <= 22)).any() else p.mean(0))
B = {
    "cur": P,
    "ctx": np.hstack([at(o) for o in (-2, -1, 1, 2)]),
    "ic00": first[day_id],
    "daymean": mean[day_id],
    "dayamp": (after - night)[day_id],
    "night": night[day_id],
    "after": after[day_id],
    "prevday": shift_day(mean, -1)[day_id],
    "prevday2": shift_day(mean, -2)[day_id],
    "next00": shift_day(first, 1)[day_id],
    "wide": np.hstack([at(o) for o in (-6, -4, 4, 6)]),
}
SETS = {
    "A cur": ["cur"],
    "B cur+ctx(t±2)  [=v2 inputs]": ["cur", "ctx"],
    "C B+ic00": ["cur", "ctx", "ic00"],
    "D B+daymean+dayamp": ["cur", "ctx", "daymean", "dayamp"],
    "E B+ic00+night+after": ["cur", "ctx", "ic00", "night", "after"],
    "F E+prevday+prevday2": ["cur", "ctx", "ic00", "night", "after", "prevday", "prevday2"],
    "G E+next00": ["cur", "ctx", "ic00", "night", "after", "next00"],
    "H B+wide(t±4,6)": ["cur", "ctx", "wide"],
}
ALPHAS = [0.03, 0.1, 0.3, 1.0, 3.0]
EVAL = (0, 3, 6, 9, 12, 15, 18, 21)
NF = 8
fold_of_day = np.minimum(np.arange(len(days)) * NF // len(days), NF - 1)

# sse[set][alpha][fold] -> (4,) and counts
sse = {s: np.zeros((len(ALPHAS), NF, 4)) for s in SETS}
cnt = np.zeros(NF)
for f in range(NF):
    test_days = np.flatnonzero(fold_of_day == f)
    lo, hi = test_days.min() - 1, test_days.max() + 1  # 1-day embargo on both sides
    te_mask = np.isin(day_id, test_days)
    tr_mask = (day_id < lo) | (day_id > hi)
    for h in EVAL:
        pool = [h] if h == 0 else [h - 1, h, h + 1]
        a = np.flatnonzero(tr_mask & np.isin(hour, pool))
        b = np.flatnonzero(te_mask & (hour == h))
        if not len(b):
            continue
        ym = R[a].mean(0)
        Ya, Yb = R[a] - ym, R[b] - ym
        cnt[f] += len(b)
        for s, blocks in SETS.items():
            Fa = np.hstack([B[k][a] for k in blocks]); Fb = np.hstack([B[k][b] for k in blocks])
            m, sdv = Fa.mean(0), Fa.std(0) + 1e-6
            Fa, Fb = (Fa - m) / sdv, (Fb - m) / sdv
            U, S, Wt = np.linalg.svd(Fa, full_matrices=False)
            UtY = U.T @ Ya
            for ia, al in enumerate(ALPHAS):
                lam = al * len(a)
                pred = (Fb @ Wt.T) @ ((S / (S**2 + lam))[:, None] * UtY)
                e = (pred - Yb).reshape(len(b), 4, -1)
                sse[s][ia, f] += (e**2).mean(2).sum(0)
    print(f"fold {f}: days {days[test_days[0]].date()}..{days[test_days[-1]].date()} eval hours {int(cnt[f])}", flush=True)

zero = np.zeros((NF, 4))  # hourly-mean residual baseline is implicit (pred=0)
print("\nset | best alpha | pooled skill | per-variable ratio RH T U V | per-fold skill")
ref = None
for s in SETS:
    pooled = [1 - (np.sqrt(sse[s][ia].sum(0) / cnt.sum()) / DEN).mean() for ia in range(len(ALPHAS))]
    ia = int(np.argmax(pooled))
    ratios = np.sqrt(sse[s][ia].sum(0) / cnt.sum()) / DEN
    folds = 1 - (np.sqrt(sse[s][ia] / cnt[:, None]) / DEN).mean(1)
    if ref is None:
        pass
    if s.startswith("B"):
        ref = folds
    wins = "" if ref is None or s.startswith("B") else f" | folds better than B: {(folds > ref).sum()}/{NF}"
    print(f"{s:32s} | {ALPHAS[ia]:<5} | {pooled[ia]:.4f} | {ratios} | {folds}{wins}")
