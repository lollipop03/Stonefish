"""Unit tests for differentiable REINFORCE squad selection."""

from __future__ import annotations

import torch

from src.squad_selector import SquadSelectorTransformer


def test_sequence_log_prob_and_entropy_gradients() -> None:
    torch.manual_seed(0)
    model = SquadSelectorTransformer()
    model.train()

    b, n_cand, n_en = 2, 24, 6
    sf = torch.randn((b, 19), dtype=torch.float32)
    ef = torch.randn((b, n_en, 14), dtype=torch.float32)
    ev = torch.ones((b, n_en), dtype=torch.bool)
    uf = torch.randn((b, n_cand, 26), dtype=torch.float32)
    # Two distinct loadouts per char_id for first few chars to verify dedup masking
    cid_codes = torch.tensor([i // 2 for i in range(n_cand)], dtype=torch.long)
    chosen = torch.tensor(
        [
            [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
            [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23],
        ],
        dtype=torch.long,
    )
    adv = torch.tensor([1.0, -0.5], dtype=torch.float32)

    lp, ent = model.sequence_log_prob_and_entropy(sf, ef, ev, uf, cid_codes, chosen)
    assert lp.shape == (b,)
    assert ent.shape == (b,)
    assert torch.all(torch.isfinite(lp))
    assert torch.all(torch.isfinite(ent))
    assert torch.all(lp < 0.0)
    assert torch.all(ent > 0.0)

    loss = -(adv * lp).mean() - 0.01 * ent.mean()
    loss.backward()
    assert model.query_proj[0].weight.grad is not None
    assert float(model.query_proj[0].weight.grad.abs().sum().item()) > 0.0
