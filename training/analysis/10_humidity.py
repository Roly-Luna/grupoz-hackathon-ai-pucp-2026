"""Local probe: is relative humidity better predicted through dewpoint (moisture) than directly?

Forward evaluation (fit <= D, score D+2..D+35; 4 origins) with the tuned per-hour ridge.
  direct : residual of RH                       (current approach)
  dewpt  : residual of dewpoint Td, then RH = e_s(Td_pred) / e_s(T_pred)

    PYTHONPATH=. .venv/bin/python analysis/10_humidity.py
"""
import numpy as np
import pandas as pd

from jadnet.data.io import Series
from jadnet.data.preprocessing import parse_times, regrid_bilinear
from jadnet.ridge import RidgeConfig, _Features, _fit_predict

np.set_printoptions(precision=4, suppress=True, linewidth=200)
tr, st = np.load("data/train.npz"), np.load("data/static.npz")
t = parse_times(tr["times"]); N = len(t); hour = t.hour.to_numpy()
dnum = ((t.normalize() - pd.Timestamp("2024-01-01")) // pd.Timedelta(days=1)).to_numpy()
base = regrid_bilinear(tr["X"], st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"])
Y = tr["Y"].transpose(0, 3, 1, 2)
es = lambda T: 6.112 * np.exp(17.62 * (T - 273.15) / (T - 30.03))  # Magnus, hPa (T in K)
def dewpoint(rh, T):
    g = np.log(np.clip(rh, 1.0, 100.0) / 100.0 * es(T) / 6.112)
    return 273.15 + 243.12 * g / (17.62 - g)
td_w, td_g = dewpoint(Y[:, 0], Y[:, 1]), dewpoint(base[:, 0], base[:, 1])
targets = {"RH": (Y[:, 0] - base[:, 0]).reshape(N, -1), "T": (Y[:, 1] - base[:, 1]).reshape(N, -1), "Td": (td_w - td_g).reshape(N, -1)}
rc = RidgeConfig(); series = Series(gfs=tr["X"], times=tr["times"])
sse = {"direct": 0.0, "dewpt": 0.0, "dewpt (true T)": 0.0}; cnt = 0; per = {k: [] for k in sse}
for origin in ("2024-04-20", "2024-05-05", "2024-05-18", "2024-05-27"):
    D = (pd.Timestamp(origin) - pd.Timestamp("2024-01-01")).days
    feats = _Features(tr["X"][dnum <= D], rc)(series)
    acc = {k: 0.0 for k in sse}; n = 0
    for h in (0, 3, 6, 9, 12, 15, 18, 21):
        pool = [h] if h == 0 else [x for x in range(h - rc.hour_pool, h + rc.hour_pool + 1) if 1 <= x <= 23]
        a = np.flatnonzero((dnum <= D) & np.isin(hour, pool)); b = np.flatnonzero((dnum >= D + 2) & (dnum <= D + 35) & (hour == h))
        w = np.exp(-(D - dnum[a]) / rc.recency_tau_days)
        pred = {k: _fit_predict(feats[a], v[a], w, [feats[b]], rc.alpha)[0] for k, v in targets.items()}
        truth = Y[b, 0].reshape(len(b), -1)
        rh_direct = np.clip(pred["RH"] + base[b, 0].reshape(len(b), -1), 0, 100)
        T_pred = pred["T"] + base[b, 1].reshape(len(b), -1); Td_pred = pred["Td"] + td_g[b].reshape(len(b), -1)
        rh_dew = np.clip(100 * es(Td_pred) / es(T_pred), 0, 100)
        rh_dew_true = np.clip(100 * es(Td_pred) / es(Y[b, 1].reshape(len(b), -1)), 0, 100)
        for k, p in (("direct", rh_direct), ("dewpt", rh_dew), ("dewpt (true T)", rh_dew_true)):
            acc[k] += ((p - truth) ** 2).mean(1).sum()
        n += len(b)
    for k in sse:
        sse[k] += acc[k]; per[k].append(np.sqrt(acc[k] / n) / 25.360)
    cnt += n
    print("origin", origin, flush=True)
print("\nRH ratio (RMSE / 25.36), forward evaluation | per origin")
for k in sse:
    print(f"{k:16s} {np.sqrt(sse[k] / cnt) / 25.360:.4f} | {np.array(per[k])}")
