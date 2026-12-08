"""Tests for BaseMLP and multi-label losses (BCE, ASL, Soft-F1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rl_f1max.models.losses import build_loss
from rl_f1max.models.mlp import BaseMLP


@pytest.mark.parametrize("loss_name", ["bce", "asl", "soft_f1"])
def test_base_mlp_forward_and_backward_with_all_losses(loss_name: str) -> None:
    torch.manual_seed(0)
    model = BaseMLP(input_dim=16, output_dim=6, hidden_dims=(32, 16), dropout=0.1)
    weights = np.array([0.0, 1.0, 2.0, 3.0, 1.5, 2.5], dtype=np.float32)
    loss_fn = build_loss({"name": loss_name}, term_weights=weights)

    x = torch.randn(8, 16)
    y = (torch.rand(8, 6) < 0.3).float()
    logits = model(x)
    assert logits.shape == (8, 6)

    loss = loss_fn(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_checkpoint_save_and_load_round_trip(tmp_path: Path) -> None:
    from rl_f1max.training.checkpoints import load_checkpoint, save_checkpoint

    torch.manual_seed(0)
    m1 = BaseMLP(input_dim=8, output_dim=4, hidden_dims=(16,))
    m2 = BaseMLP(input_dim=8, output_dim=4, hidden_dims=(16,))
    ckpt = save_checkpoint(m1, tmp_path / "model.pt", metadata={"epoch": 3, "fmax": 0.42})
    meta = load_checkpoint(m2, ckpt)

    assert meta == {"epoch": 3, "fmax": 0.42}
    x = torch.randn(2, 8)
    m1.eval()
    m2.eval()
    torch.testing.assert_close(m1(x), m2(x))
