import numpy as np
import pandas as pd
import pytest

from jadnet.data.preprocessing import (
    Normalizer,
    chronological_split,
    context_indices,
    evaluation_hour_mask,
    parse_times,
    regrid_bilinear,
)

GFS_LATS = np.array([-7.25 - 0.25 * i for i in range(17)])  # north -> south, like static.npz
GFS_LONS = np.array([-79.0 + 0.25 * i for i in range(13)])
WRF_LATS = np.linspace(-10.2642, -8.4031, 70)  # south -> north
WRF_LONS = np.linspace(-78.033, -77.1036, 35)


def _linear_field(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    return 3.0 * lat_grid - 2.0 * lon_grid + 5.0


def test_regrid_is_exact_for_linear_fields_and_respects_orientation():
    gfs = np.stack([_linear_field(GFS_LATS, GFS_LONS)] * 4, axis=-1)[None]  # (1, 17, 13, 4)
    out = regrid_bilinear(gfs, GFS_LATS, GFS_LONS, WRF_LATS, WRF_LONS)
    assert out.shape == (1, 4, 70, 35)
    np.testing.assert_allclose(out[0, 0], _linear_field(WRF_LATS, WRF_LONS), atol=1e-4)
    # Field grows with latitude: WRF row 0 (south) must hold the smallest values.
    assert out[0, 0, 0, 0] < out[0, 0, -1, 0]


def test_regrid_rejects_out_of_domain_targets():
    gfs = np.zeros((1, 17, 13, 1), dtype=np.float32)
    with pytest.raises(ValueError):
        regrid_bilinear(gfs, GFS_LATS, GFS_LONS, np.array([-12.0]), WRF_LONS)


def test_context_indices_repeat_closest_available_hour():
    times = parse_times(["2024030100", "2024030101", "2024030103", "2024030104"])
    ctx = context_indices(times, [-2, -1, 0])
    assert ctx.shape == (4, 3)
    assert ctx[0].tolist() == [0, 0, 0]  # no history
    assert ctx[1].tolist() == [0, 0, 1]  # t-2 missing -> t-1
    assert ctx[2].tolist() == [1, 2, 2]  # t-1 (02h) missing -> t
    assert ctx[3].tolist() == [2, 2, 3]  # t-2 (02h) missing -> t-1
    assert context_indices(times, [0])[:, 0].tolist() == [0, 1, 2, 3]


def test_context_indices_future_offsets_fall_back_towards_t():
    times = parse_times(["2024030100", "2024030101", "2024030103", "2024030104"])
    ctx = context_indices(times, [0, 1, 2])
    assert ctx[0].tolist() == [0, 1, 1]  # t+2 (02h) missing -> t+1
    assert ctx[1].tolist() == [1, 1, 2]  # t+1 (02h) missing -> t
    assert ctx[3].tolist() == [3, 3, 3]  # no future hours at the end of the series


def test_chronological_split_with_embargo():
    times = pd.date_range("2024-06-01", "2024-06-30 23:00", freq="h")
    train_idx, val_idx = chronological_split(times, val_days=14, embargo_hours=24)
    assert times[val_idx[0]] == pd.Timestamp("2024-06-17 00:00")
    assert times[train_idx[-1]] < pd.Timestamp("2024-06-16 00:00")
    assert set(train_idx).isdisjoint(val_idx)


def test_normalizer_statistics_and_roundtrip():
    rng = np.random.default_rng(0)
    base = rng.normal(10, 2, size=(8, 4, 5, 6)).astype(np.float32)
    target = base + rng.normal(1, 0.5, size=base.shape).astype(np.float32)
    coarse = rng.normal(5, 3, size=(8, 4, 17, 13)).astype(np.float32)
    norm = Normalizer.fit(base, target, dem=rng.random((5, 6)), coarse=coarse)
    z = norm.normalize_residual(target - base)
    np.testing.assert_allclose(z.mean(axis=(0, 2, 3)), 0, atol=1e-5)
    np.testing.assert_allclose(z.std(axis=(0, 2, 3)), 1, atol=1e-4)
    zc = norm.normalize_coarse(coarse)
    np.testing.assert_allclose(zc.mean(axis=(0, 2, 3)), 0, atol=1e-5)
    np.testing.assert_allclose(zc.std(axis=(0, 2, 3)), 1, atol=1e-4)
    assert Normalizer.from_dict(norm.to_dict()) == norm


def test_evaluation_hours():
    times = parse_times([f"20240702{h:02d}" for h in range(24)])
    assert evaluation_hour_mask(times).sum() == 8
