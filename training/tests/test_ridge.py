"""Per-hour ridge: weighted closed-form fit and train-only feature fitting."""

import numpy as np

from jadnet.data.io import Series
from jadnet.ridge import RidgeConfig, _Features, _fit_predict


def test_weighted_ridge_recovers_a_linear_map_and_ignores_zero_weight_rows():
    rng = np.random.default_rng(0)
    feat = rng.normal(size=(200, 5))
    coef = rng.normal(size=(5, 3))
    target = feat @ coef + 2.0
    target[:50] += 100.0  # corrupted rows
    weights = np.r_[np.full(50, 1e-12), np.ones(150)]
    query = rng.normal(size=(7, 5))
    (pred,) = _fit_predict(feat, target, weights, [query], alpha=1e-8)
    np.testing.assert_allclose(pred, query @ coef + 2.0, atol=1e-3)


def test_features_use_context_and_first_hour_of_the_day():
    rng = np.random.default_rng(1)
    times = np.array([f"202403{d:02d}{h:02d}" for d in (1, 2) for h in range(24)])
    series = Series(gfs=rng.normal(size=(48, 17, 13, 4)).astype(np.float32), wrf=None, times=times)
    cfg = RidgeConfig(n_components=3, offsets=[-1, 0, 1])
    features = _Features(series.gfs, cfg)
    out = features(series)
    assert out.shape == (48, 3 * 4)  # 3 offsets + initial state, 3 PCs each
    np.testing.assert_allclose(out[30, 9:], out[24, 3:6])  # initial-state block of 06 UTC = current-hour block of 00 UTC
    np.testing.assert_allclose(out[30, :3], out[29, 3:6])  # t-1 block = current-hour block of the previous hour
