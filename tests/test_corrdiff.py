"""CorrDiff step 2 building blocks on a tiny CPU model: preconditioning, loss, sampler and ensemble scores."""

import torch

from jadnet.config import ModelConfig
from jadnet.corrdiff import SIGMA_DATA, EDMDenoiser, edm_loss, edm_sample, ensemble_metrics
from jadnet.models.jadnet import JADNet


def _denoiser() -> EDMDenoiser:
    cfg = ModelConfig(base_channels=8, norm_groups=4, attention_heads=2, emb_dim=16, channel_mults=[1, 2], attention_levels=[1], coarse_channels=8)
    return EDMDenoiser(JADNet(7 + 8, 4, cfg, coarse_channels=4), cfg.emb_dim)


def test_denoiser_starts_as_edm_skip_connection_and_trains():
    torch.manual_seed(0)
    denoiser = _denoiser()
    x, sigma = torch.randn(3, 4, 14, 7), torch.tensor([0.01, 0.5, 40.0])
    cond, time, coarse = torch.randn(3, 11, 14, 7), torch.tensor([[100.0, 3.0]] * 3), torch.randn(3, 4, 17, 13)
    out = denoiser(x, sigma, cond, time, coarse, amp=False)
    c_skip = SIGMA_DATA**2 / (sigma**2 + SIGMA_DATA**2)
    torch.testing.assert_close(out, c_skip.view(-1, 1, 1, 1) * x)  # zero-initialized head -> F = 0
    batch = {"x0": 0.5 * torch.randn(3, 4, 14, 7), "cond": cond, "time": time, "coarse": coarse}
    loss = edm_loss(denoiser, batch, torch.device("cpu"), amp=False)
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().sum() > 0 for p in denoiser.parameters())


def test_sampler_is_reproducible_and_finite():
    denoiser = _denoiser().eval()
    cond, time, coarse = torch.randn(2, 11, 14, 7), torch.tensor([[100.0, 3.0]] * 2), torch.randn(2, 4, 17, 13)
    a = edm_sample(denoiser, cond, time, coarse, 6, torch.Generator().manual_seed(1), amp=False)
    b = edm_sample(denoiser, cond, time, coarse, 6, torch.Generator().manual_seed(1), amp=False)
    assert a.shape == (2, 4, 14, 7) and torch.isfinite(a).all()
    torch.testing.assert_close(a, b)


def test_ensemble_metrics_of_a_perfect_and_a_noisy_ensemble():
    torch.manual_seed(0)
    target = torch.randn(5, 4, 6, 3)
    perfect = ensemble_metrics(target.unsqueeze(1).repeat(1, 4, 1, 1, 1), target, target)
    assert abs(perfect["ensemble_mean/skill_score"] - 1) < 1e-6 and abs(perfect["crps/RH"]) < 1e-6
    noisy = ensemble_metrics(target.unsqueeze(1) + torch.randn(5, 8, 4, 6, 3), target, target)
    assert noisy["single_member/skill_score"] < noisy["ensemble_mean/skill_score"] < 1  # averaging members reduces RMSE
    assert 0.8 < noisy["spread_skill_ratio/T"] / (8**0.5) < 1.3  # spread ~ member error = sqrt(M) x mean error
