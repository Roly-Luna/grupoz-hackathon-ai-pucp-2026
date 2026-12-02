"""Build the blended submission from saved FULL-DATA submissions (no training, no test labels).

    PYTHONPATH=. .venv/bin/python analysis/11_build_submission.py <output name> <unet csv prefix> [<unet csv prefix> ...]

prediction = 0.6 * mean(U-Nets) + 0.4 * per-hour ridge (full data).
The first U-Net must have the closed-form 00 UTC branch (v3*); its 00 UTC rows replace those of every other U-Net.
"""
import glob
import sys

import numpy as np
import pandas as pd

COLS = ["RH", "T", "U", "V"]
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
W_UNET = 0.6
sample = pd.read_csv("data/sample_submission.csv", usecols=["id"])
is00 = sample.id.str[8:10].to_numpy() == "00"


def load(prefix: str) -> np.ndarray:
    (path,) = glob.glob(f"submissions/{prefix}*.csv")
    frame = pd.read_csv(path)
    assert (frame.id == sample.id).all(), path
    print("member", path)
    return frame[COLS].to_numpy(copy=True)


unets = [load(p) for p in sys.argv[2:]]
for u in unets[1:]:
    u[is00] = unets[0][is00]
ridge = load("ridge_full_")
blend = W_UNET * np.mean(unets, axis=0) + (1 - W_UNET) * ridge
blend[:, 0] = blend[:, 0].clip(0, 100)
assert np.isfinite(blend).all() and len(blend) == 646800
out = f"submissions/{sys.argv[1]}.csv"
frame = pd.DataFrame(blend, columns=COLS); frame.insert(0, "id", sample.id)
frame.to_csv(out, index=False, float_format="%.4f")
check = pd.read_csv(out)
print(f"written {out}: rows {len(check)}, ids ok {bool((check.id == sample.id).all())}, finite {bool(np.isfinite(check[COLS].to_numpy()).all())}, "
      f"RH [{check.RH.min()}, {check.RH.max()}]")
prev = pd.read_csv("submissions/final_hybrid_0.6v3full_0.4ridgefull.csv")[COLS].to_numpy()
print("RMS change vs the 0.50349 submission (metric units RH,T,U,V):", np.round(np.sqrt(((check[COLS].to_numpy() - prev) ** 2).mean(0)) / DEN, 3))
