"""Local analysis: score saved predictions of two runs and their average on the hours they share.

    PYTHONPATH=. .venv/bin/python analysis/08_hybrid_eval.py <unet_run_prefix> <ridge_run_prefix> [label]

Reports the official skill, per-variable ratios, the average for several weights, how many days improve,
and a day-bootstrap interval of the gain (days, not hours, are the independent unit).
"""
import glob
import sys

import numpy as np

from jadnet.data.preprocessing import parse_times

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
np.set_printoptions(precision=4, suppress=True, linewidth=200)
tr = np.load("data/train.npz"); t = parse_times(tr["times"])


def load(prefix):
    path = sorted(glob.glob(f"/tmp/jadnet-artifacts/runs/{prefix}*/predictions.npz"))[-1]
    p = np.load(path)
    return path.split("/")[-2], p["val_idx"], p["val"]


name_a, ia, pa = load(sys.argv[1]); name_b, ib, pb = load(sys.argv[2])
common = np.intersect1d(ia, ib)
pa, pb = pa[np.searchsorted(ia, common)], pb[np.searchsorted(ib, common)]
Y = tr["Y"][common].transpose(0, 3, 1, 2)
day = t[common].normalize(); days = day.unique()
print(f"{sys.argv[3] if len(sys.argv) > 3 else ''}\nA = {name_a}\nB = {name_b}\n{len(common)} evaluated hours, {len(days)} days: {days[0].date()} .. {days[-1].date()}")


def sse_by_day(pred):  # (D, 4) mean squared error per day and variable, and hours per day
    e = ((pred - Y) ** 2).mean((2, 3))
    return np.stack([e[day == d].sum(0) for d in days]), np.array([(day == d).sum() for d in days])


def skill(sse, n):
    return 1 - (np.sqrt(sse.sum(0) / n.sum()) / DEN).mean()


sa, n = sse_by_day(pa); sb, _ = sse_by_day(pb)
print(f"A      skill {skill(sa, n):.4f} ratios {np.sqrt(sa.sum(0) / n.sum()) / DEN}")
print(f"B      skill {skill(sb, n):.4f} ratios {np.sqrt(sb.sum(0) / n.sum()) / DEN}")
rng = np.random.default_rng(0)
for w in (0.3, 0.5, 0.7):
    sm, _ = sse_by_day(w * pa + (1 - w) * pb)
    daily = lambda s: 1 - (np.sqrt(s / n[:, None]) / DEN).mean(1)  # noqa: E731
    wins = int((daily(sm) > daily(sa)).sum())
    boots = []
    for _ in range(2000):
        k = rng.integers(0, len(days), len(days))
        boots.append(skill(sm[k], n[k]) - skill(sa[k], n[k]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"{w:.1f}A+{1 - w:.1f}B skill {skill(sm, n):.4f} ratios {np.sqrt(sm.sum(0) / n.sum()) / DEN} | gain over A {skill(sm, n) - skill(sa, n):+.4f} "
          f"(95% day-bootstrap [{lo:+.4f}, {hi:+.4f}]) | days better than A: {wins}/{len(days)}")
