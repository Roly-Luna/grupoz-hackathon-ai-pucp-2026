"""00 UTC closed-form branch (WRF initial condition) inside JADNet."""

import numpy as np
import pandas as pd
import torch

from jadnet.config import ModelConfig
from jadnet.data.dataset import PreparedSeries
from jadnet.models.jadnet import JADNet
from jadnet.pipeline import fit_reinit_map


def _series(n_days: int = 30, shape: tuple[int, int] = (70, 35)) -> PreparedSeries:
    rng = np.random.default_rng(0)
    times = pd.date_range("2024-03-01", periods=n_days * 24, freq="h")
    inputs = torch.from_numpy(rng.normal(size=(len(times), 4, *shape)).astype(np.float32))
    weights = torch.from_numpy(rng.normal(size=(4, 4)).astype(np.float32))
    residual = torch.einsum("oc,nchw->nohw", weights, inputs) + 0.5  # exact linear map of the local inputs
    return PreparedSeries(
        times=times, base=inputs, inputs=inputs, context=torch.arange(len(times))[:, None],
        time_features=torch.from_numpy(np.stack([times.day_of_year, times.hour], 1).astype(np.float32)),
        static=torch.zeros(3, *shape), residual_targets=residual,
    )


def test_reinit_map_recovers_a_local_linear_relation_and_only_acts_at_00_utc():
    series = _series()
    coef = fit_reinit_map(series, np.arange(len(series.times)), tau_days=45.0, ridge=0.0)
    cfg = ModelConfig(base_channels=8, norm_groups=4, attention_heads=2, emb_dim=16, channel_mults=[1, 2], attention_levels=[1], reinit_linear=True)
    model = JADNet(4 + 3, 4, cfg).eval()
    model.reinit_coef.copy_(coef)
    idx = torch.tensor([0, 24, 5])  # two 00 UTC hours and one 05 UTC hour
    x = torch.cat([series.inputs[idx], series.static.expand(3, -1, -1, -1)], dim=1)
    with torch.no_grad():
        out = model(x, series.time_features[idx])
    torch.testing.assert_close(out[:2], series.residual_targets[idx[:2]], atol=2e-3, rtol=0)
    assert out[2].abs().max() == 0  # zero-initialized head: the network output is untouched at other hours
