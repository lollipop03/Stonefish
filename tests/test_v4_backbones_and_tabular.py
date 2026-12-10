"""Smoke tests for v4 non-Transformer backbones and zero-dependency tabular models."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.rl_env import ENEMY_DIM, META_DIM, TILE_DIM, UNIT_DIM
from src.rl_model import TacticalTransformer, TransformerConfig
from src.tabular_models import (
    ExtraTreesModel,
    GradientBoostedTreesModel,
    LinearRidgeModel,
    RandomForestModel,
    roc_auc_score,
)


def _fake_obs(b: int = 2, nt: int = 12, nu: int = 5, ne: int = 4) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "meta": torch.randn((b, META_DIM), generator=g),
        "tiles": torch.randn((b, nt, TILE_DIM), generator=g),
        "tile_valid": torch.ones((b, nt), dtype=torch.bool),
        "units": torch.randn((b, nu, UNIT_DIM), generator=g),
        "unit_valid": torch.ones((b, nu), dtype=torch.bool),
        "enemies": torch.randn((b, ne, ENEMY_DIM), generator=g),
        "enemy_valid": torch.ones((b, ne), dtype=torch.bool),
        "tile_adj_up": torch.eye(nt).expand(b, -1, -1).contiguous(),
        "tile_adj_dn": torch.eye(nt).expand(b, -1, -1).contiguous(),
    }


@pytest.mark.parametrize(
    "arch,kw",
    [
        ("mlp_fast", {}),
        ("deepsets", {}),
        ("gnn", {}),
        ("gnn_spatial", {}),
        ("hybrid_gnn_attn", {"n_layers": 3}),
        ("transformer", {"temporal_wave": True}),
    ],
)
def test_backbone_forward_and_checkpoint_roundtrip(arch: str, kw: dict, tmp_path) -> None:
    cfg = TransformerConfig(arch=arch, d_model=32, n_heads=4, n_layers=kw.pop("n_layers", 2), dim_ff=64, ffn_type="swiglu", **kw)
    model = TacticalTransformer(cfg).eval()
    o = _fake_obs()
    args = (o["meta"], o["tiles"], o["tile_valid"], o["units"], o["unit_valid"], o["enemies"], o["enemy_valid"])
    with torch.inference_mode():
        out = model.encode(*args, tile_adj_up=o["tile_adj_up"], tile_adj_dn=o["tile_adj_dn"])
    assert out[0].shape[0] == 2 and torch.isfinite(out[4]).all()

    p = tmp_path / f"{arch}.pt"
    model.save_checkpoint(p)
    m2, _ = TacticalTransformer.load_checkpoint(p)
    m2.eval()
    assert m2.cfg.arch == arch
    with torch.inference_mode():
        out2 = m2.encode(*args, tile_adj_up=o["tile_adj_up"], tile_adj_dn=o["tile_adj_dn"])
    assert torch.allclose(out[0], out2[0], atol=1e-5)


def _toy(n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 8)).astype(np.float32)
    y = ((x[:, 0] + 0.8 * x[:, 1] * x[:, 2]) > 0).astype(np.float32)
    return x, y


def test_tabular_models_learn_and_roundtrip(tmp_path) -> None:
    x, y = _toy()
    xtr, ytr, xte, yte = x[:220], y[:220], x[220:], y[220:]
    rf = RandomForestModel(n_estimators=25, max_depth=5, is_classifier=True, seed=0).fit(xtr, ytr)
    et = ExtraTreesModel(n_estimators=25, max_depth=5, is_classifier=True, seed=0).fit(xtr, ytr)
    gb = GradientBoostedTreesModel(n_estimators=30, max_depth=3, loss="logloss", seed=0).fit(xtr, ytr)
    lin = LinearRidgeModel(alpha=5.0, is_classifier=True).fit(xtr, ytr)
    for m in (rf, et, gb, lin):
        p = m.predict(xte)
        assert p.shape == (len(xte),) and np.all((p >= 0) & (p <= 1))
    assert roc_auc_score(yte, rf.predict(xte)) > 0.7
    assert roc_auc_score(yte, gb.predict(xte)) > 0.7

    mean, std = rf.predict_with_std(xte)
    assert mean.shape == std.shape and np.all(std >= 0)

    path = tmp_path / "rf.npz"
    rf.save(path)
    rf2 = RandomForestModel.load(path)
    assert np.allclose(rf.predict(xte), rf2.predict(xte), atol=1e-6)


def test_roc_auc_perfect_and_random() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.float32)
    assert roc_auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc_score(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
