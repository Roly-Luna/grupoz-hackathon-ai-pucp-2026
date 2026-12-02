"""CPU-compatible unit test; standalone invocation on Modal exercises CUDA."""

import torch

from jadnet.config import ModelConfig
from jadnet.models.jadnet import JADNet, build_model


def test_operator_roundtrip(device="cpu"):
    torch.manual_seed(42)
    cfg = ModelConfig(architecture="terrain_operator")
    net = build_model(23, 4, cfg, 20).to(device).eval()
    args = [t.to(device) for t in (torch.randn(2, 23, 70, 35), torch.tensor([[170., 0.], [171., 21.]]), torch.randn(2, 20, 17, 13))]
    pred = net(*args)
    assert pred.shape == (2, 4, 70, 35) and torch.isfinite(pred).all()
    pred.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    replica = build_model(23, 4, ModelConfig.model_validate(cfg.model_dump()), 20).to(device).eval()
    replica.load_state_dict(net.state_dict(), strict=True)
    torch.testing.assert_close(replica(*args), pred)
    assert isinstance(build_model(23, 4, ModelConfig(), 20), JADNet)


if __name__ == "__main__":
    test_operator_roundtrip("cuda")
    print("PASS: CUDA shape, finite gradients, strict reload, legacy model selection")