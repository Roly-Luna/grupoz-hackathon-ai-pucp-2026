import pytest
import torch

from jadnet.config import ModelConfig
from jadnet.models.jadnet import JADNet

SMALL = ModelConfig(base_channels=16, channel_mults=[1, 2, 2, 4], attention_levels=[2, 3], norm_groups=8, emb_dim=32)


@pytest.mark.parametrize(("k", "coarse"), [(1, False), (3, False), (5, True)])
def test_forward_shape(k: int, coarse: bool):
    in_channels = 4 * k + 3
    model = JADNet(in_channels, 4, SMALL, coarse_channels=4 * k if coarse else 0)
    x = torch.randn(2, in_channels, 70, 35)
    time = torch.tensor([[180.0, 0.0], [200.0, 21.0]])
    out = model(x, time, torch.randn(2, 4 * k, 17, 13) if coarse else None)
    assert out.shape == (2, 4, 70, 35)


def test_coarse_encoder_is_required_when_configured():
    model = JADNet(7, 4, SMALL, coarse_channels=4)
    with pytest.raises(ValueError):
        model(torch.randn(1, 7, 70, 35), torch.tensor([[1.0, 0.0]]))


def test_initial_output_is_zero_residual():
    model = JADNet(7, 4, SMALL).eval()
    out = model(torch.randn(1, 7, 70, 35), torch.tensor([[100.0, 12.0]]))
    assert torch.count_nonzero(out) == 0  # zero-init head -> starts at IGFS + mean residual


def test_backward_updates_parameters():
    model = JADNet(7, 4, SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, time, y = torch.randn(2, 7, 70, 35), torch.tensor([[1.0, 0.0], [2.0, 3.0]]), torch.randn(2, 4, 70, 35)
    for _ in range(2):
        loss = (model(x, time) - y).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert torch.isfinite(loss)
    assert torch.count_nonzero(model.head[-1].weight) > 0


def test_time_embedding_ablation_without_time():
    cfg = SMALL.model_copy(update={"use_doy": False, "use_hod": False})
    out = JADNet(7, 4, cfg)(torch.randn(1, 7, 70, 35), torch.tensor([[1.0, 0.0]]))
    assert out.shape == (1, 4, 70, 35)


def test_invalid_model_config():
    with pytest.raises(ValueError):
        ModelConfig(base_channels=20, norm_groups=32)
    with pytest.raises(ValueError):
        ModelConfig(attention_levels=[7])
