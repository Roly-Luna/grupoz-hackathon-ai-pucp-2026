"""Local EDA: temporal structure of GFS (X) and WRF (Y), and structure of the v2skill validation errors.

    .venv/bin/python analysis/01_structure.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from jadnet.data.preprocessing import parse_times, regrid_bilinear

V = ["RH", "T", "U", "V"]
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
np.set_printoptions(precision=3, suppress=True, linewidth=160)

tr = np.load("data/train.npz")
te = np.load("data/test.npz")
st = np.load("data/static.npz")
X, Y, t = tr["X"], tr["Y"], parse_times(tr["times"])
Xt, tt = te["X"], parse_times(te["times"])
hour = t.hour.to_numpy()
day = t.normalize()
print("train", X.shape, Y.shape, t[0], t[-1], "| test", Xt.shape, tt[0], tt[-1])
print("hours per day (train) value counts:", pd.Series(day).value_counts().value_counts().to_dict())
print("hours per day (test)  value counts:", pd.Series(tt.normalize()).value_counts().value_counts().to_dict())

# ---- 1. hour-to-hour jumps (consecutive hours only)
consec = np.flatnonzero((t[1:] - t[:-1]) == pd.Timedelta(hours=1))
dY = np.abs(Y[consec + 1] - Y[consec]).mean((1, 2))
dX = np.abs(X[consec + 1] - X[consec]).mean((1, 2))
h1 = hour[consec + 1]
print("\n[1] mean |field(h) - field(h-1)| by arrival hour h (rows: hour; cols RH,T,U,V)")
print("hour |  WRF jump                      | GFS jump")
for h in range(24):
    m = h1 == h
    print(f"{h:4d} | {dY[m].mean(0)} | {dX[m].mean(0)}")

# ---- 2. WRF vs bilinear GFS by hour (all train): rmse ratio and pattern correlation of anomalies
base = regrid_bilinear(X, st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"])  # (N,4,H,W)
Yc = Y.transpose(0, 3, 1, 2)
print("\n[2] RMSE(WRF - bilinear GFS)/clim_den by hour")
for h in range(24):
    m = hour == h
    print(f"{h:4d} | {np.sqrt(((Yc[m] - base[m]) ** 2).mean((0, 2, 3))) / DEN}")

# ---- 3. how much of WRF variance (around hourly per-pixel climatology) is day-level vs within-day
clim = np.stack([Yc[hour == h].mean(0) for h in range(24)])
anom = Yc - clim[hour]
df = pd.DataFrame({"day": day})
full_days = [d for d, n in pd.Series(day).value_counts().items() if n == 24]
print(f"\n[3] WRF anomaly variance decomposition over {len(full_days)} complete days")
A = np.stack([anom[day == d] for d in full_days])  # (D,24,4,H,W)
tot = (A**2).mean((0, 1, 3, 4))
daymean = (A.mean(1) ** 2).mean((0, 2, 3))
print("total anomaly RMSE/den:", np.sqrt(tot) / DEN)
print("fraction of anomaly variance explained by the day-mean anomaly map:", daymean / tot)
# lag correlation of anomalies within the same WRF run vs across the 00 UTC re-init
def lagcorr(lag, same_run):
    num = np.zeros(4); den = np.zeros(4)
    for i in consec_all(lag):
        j = i + lag
        if (day[i] == day[j]) != same_run:
            continue
        num += (anom[i] * anom[j]).mean((1, 2)); den += np.sqrt((anom[i] ** 2).mean((1, 2)) * (anom[j] ** 2).mean((1, 2)))
    return num / den
def consec_all(lag):
    return np.flatnonzero((t[lag:] - t[:-lag]) == pd.Timedelta(hours=lag))
for lag in (1, 3, 6):
    print(f"lag {lag}h pattern corr same-day: {lagcorr(lag, True)} | across 00 UTC: {lagcorr(lag, False)}")

# ---- 4. structure of v2skill validation errors
run = next(Path("/tmp/jadnet-artifacts/runs").glob("v2skill_*"))
p = np.load(run / "predictions.npz")
idx, pred = p["val_idx"], p["val"]
err = pred - Yc[idx]
print("\n[4] v2skill val: ratios", np.sqrt((err**2).mean((0, 2, 3))) / DEN, "skill", 1 - (np.sqrt((err**2).mean((0, 2, 3))) / DEN).mean())
vd = day[idx]; vh = hour[idx]
days = [d for d in np.unique(vd) if (vd == d).sum() == 8]
E = np.stack([err[vd == d] for d in days])  # (D,8,4,H,W)
mse = (E**2).mean((0, 1, 3, 4))
print("fraction of MSE in: day-mean error map       :", (E.mean(1) ** 2).mean((0, 2, 3)) / mse)
print("                    hour-mean error map (bias):", (E.mean(0) ** 2).mean((0, 2, 3)) / mse)
print("                    spatial-mean per sample   :", (E.mean((3, 4)) ** 2).mean((0, 1)) / mse)
E_no0 = E[:, 1:]
mse0 = (E_no0**2).mean((0, 1, 3, 4))
print("excluding 00 UTC -> day-mean error map       :", (E_no0.mean(1) ** 2).mean((0, 2, 3)) / mse0)
# error pattern correlation between hours of the same day
c = np.zeros((8, 8, 4))
for a in range(8):
    for b in range(8):
        c[a, b] = ((E[:, a] * E[:, b]).mean((0, 2, 3))) / np.sqrt((E[:, a] ** 2).mean((0, 2, 3)) * (E[:, b] ** 2).mean((0, 2, 3)))
for k, v in enumerate(V):
    print(f"same-day error correlation between eval hours ({v}):\n{c[:, :, k]}")
# skill of the truth smoothed: how much error is fine-scale? remove 5x5-smoothed error
from scipy.ndimage import uniform_filter
sm = uniform_filter(err, size=(1, 1, 9, 9), mode="nearest")
print("fraction of MSE that is large-scale (9x9 px ~27 km smoothed error):", (sm**2).mean((0, 2, 3)) / (err**2).mean((0, 2, 3)))

# ---- 5. train vs test GFS shift (domain means by hour)
print("\n[5] GFS domain mean: train(all) / train(June) / test")
jun = t.month == 6
print(X.mean((0, 1, 2)), X[jun].mean((0, 1, 2)), Xt.mean((0, 1, 2)))
print("GFS domain std : train(all) / train(June) / test")
print(X.std((0, 1, 2)), X[jun].std((0, 1, 2)), Xt.std((0, 1, 2)))
