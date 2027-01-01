"""Contract tests for the ported tactical RL policy transformer.

Two things are pinned here and must never drift:

1. **Parameter budgets / architecture seam** -- every preset and every `arch` value
   constructs deterministically (the lab trains on CPU with a 1-4 MB model budget).
2. **Checkpoint compatibility** (port rule R5) -- `TacticalTransformer` must keep the exact
   `state_dict` names and shapes of the lab checkpoints, so `v8_*.pt` files load unchanged.
   `tests/fixtures/port/rl_model_signatures.json` stores the signature (tensor names+shapes,
   parameter count, config) of three real lab checkpoints; regenerating it requires a retrain.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from src.ml.rl_model import (
    DIR_FEAT_DIM,
    ENEMY_DIM,
    META_DIM,
    PAIR_TILE_FEAT_DIM,
    TILE_DIM,
    UNIT_DIM,
    VALID_ARCHS,
    TacticalTransformer,
    TransformerConfig,
)

FIXTURE = Path(__file__).parent / "fixtures" / "port" / "rl_model_signatures.json"

# Parameter counts of the untouched lab `transformer` backbone on the ported model (lab main).
# Pinned so an accidental layer/head addition cannot silently change the CPU training budget.
LAB_PRESET_PARAMS = {
    "nano": 33_026,
    "micro": 62_800,
    "tiny": 88_792,
    "small": 154_216,
    "medium": 288_924,
    "large": 412_754,
}


def _signature(state: dict[str, torch.Tensor]) -> tuple[str, int, int]:
    text = "\n".join(f"{name}:{tuple(t.shape)}" for name, t in sorted(state.items()))
    return hashlib.sha256(text.encode()).hexdigest(), len(state), sum(t.numel() for t in state.values())


def _synthetic_obs(num_tiles: int = 9, num_units: int = 4, num_enemies: int = 5, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    tile_valid = torch.ones(num_tiles, dtype=torch.bool)
    unit_valid = torch.ones(num_units, dtype=torch.bool)
    enemy_valid = torch.ones(num_enemies, dtype=torch.bool)
    action_mask = torch.ones(3 * num_units + 2, dtype=torch.bool)
    tile_action_mask = torch.ones(num_units, num_tiles, dtype=torch.bool)
    return {
        "meta": torch.randn(META_DIM, generator=g),
        "tiles": torch.randn(num_tiles, TILE_DIM, generator=g),
        "tile_valid": tile_valid,
        "units": torch.randn(num_units, UNIT_DIM, generator=g),
        "unit_valid": unit_valid,
        "enemies": torch.randn(num_enemies, ENEMY_DIM, generator=g),
        "enemy_valid": enemy_valid,
        "action_mask": action_mask,
        "tile_action_mask": tile_action_mask,
    }


def test_presets_match_lab_parameter_counts() -> None:
    for preset, expected in LAB_PRESET_PARAMS.items():
        model = TacticalTransformer(TransformerConfig.from_preset(preset))
        assert model.num_parameters == expected, preset
    # SwiGLU FFNs must stay inside the same budget window as their GELU twin.
    swiglu = TacticalTransformer(TransformerConfig.from_preset("tiny", ffn_type="swiglu"))
    assert swiglu.num_parameters <= LAB_PRESET_PARAMS["tiny"] * 1.05


def test_architecture_seam_builds_every_backbone() -> None:
    for arch in VALID_ARCHS:
        model = TacticalTransformer(TransformerConfig.from_preset("nano", arch=arch))
        assert model.arch == arch
        assert model.num_parameters > 0
    with pytest.raises(ValueError):
        TacticalTransformer(TransformerConfig(arch="not-a-backbone"))


def test_spatial_bias_can_be_disabled() -> None:
    on = TacticalTransformer(TransformerConfig.from_preset("nano", spatial_bias=True))
    off = TacticalTransformer(TransformerConfig.from_preset("nano", spatial_bias=False))
    assert all(block.raw_slopes is not None for block in on.blocks)
    assert all(block.raw_slopes is None for block in off.blocks)


@pytest.mark.parametrize("name", ["v8_ctrl_xfmr_p1p2", "v8_sj_small_p1p2", "v8_hyb_gnn_p1p2"])
def test_checkpoint_signature_matches_lab(name: str) -> None:
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))[name]
    model = TacticalTransformer(TransformerConfig(**expected["config"]))
    digest, tensors, params = _signature(model.state_dict())
    assert params == expected["n_params"]
    assert tensors == expected["n_tensors"]
    assert digest == expected["signature_sha256"]


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    model = TacticalTransformer(TransformerConfig.from_preset("nano"))
    path = tmp_path / "m.pt"
    model.save_checkpoint(path, extra={"note": "round-trip"})
    reloaded, extra = TacticalTransformer.load_checkpoint(path)
    assert extra == {"note": "round-trip"}
    assert reloaded.num_parameters == model.num_parameters
    for (k1, v1), (k2, v2) in zip(model.state_dict().items(), reloaded.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2), k1


def test_batched_actions_and_evaluate_actions_agree() -> None:
    torch.manual_seed(0)
    model = TacticalTransformer(TransformerConfig.from_preset("nano"))
    model.eval()
    obs_list = [_synthetic_obs(seed=s) for s in (1, 2, 3)]

    def pair_feats(_u: int) -> torch.Tensor:
        return torch.zeros(obs_list[0]["tiles"].size(0), PAIR_TILE_FEAT_DIM)

    def dir_feats(_u: int, _t: int) -> torch.Tensor:
        return torch.zeros(4, DIR_FEAT_DIM)

    with torch.inference_mode():
        out = model.act_batch(obs_list, [pair_feats] * 3, [dir_feats] * 3, deterministic=True)
        assert len(out) == 3
        batch = {
            "meta": torch.stack([o["meta"] for o in obs_list]),
            "tiles": torch.stack([o["tiles"] for o in obs_list]),
            "tile_valid": torch.stack([o["tile_valid"] for o in obs_list]),
            "units": torch.stack([o["units"] for o in obs_list]),
            "unit_valid": torch.stack([o["unit_valid"] for o in obs_list]),
            "enemies": torch.stack([o["enemies"] for o in obs_list]),
            "enemy_valid": torch.stack([o["enemy_valid"] for o in obs_list]),
            "action_mask": torch.stack([o["action_mask"] for o in obs_list]),
            # `evaluate_actions` wants the tile mask of the *selected* unit only -> (B, Nt).
            "tile_action_mask": torch.stack(
                [
                    o["tile_action_mask"][int(row[0]) if int(row[0]) < o["units"].size(0) else 0]
                    for o, row in zip(obs_list, out)
                ]
            ),
            "act_id": torch.tensor([row[0] for row in out]),
            "t_act": torch.tensor([row[1] for row in out]),
            "d_act": torch.tensor([row[2] for row in out]),
            "tile_pair_feats": torch.stack([row[5] for row in out]),
            "dir_feats": torch.stack([row[6] for row in out]),
        }
        log_prob, entropy, value = model.evaluate_actions(batch)[:3]

    num_units = obs_list[0]["units"].size(0)
    for act_id, _tile, direction, lp, val, _pf, _df in out:
        assert 0 <= act_id < 3 * num_units + 2
        assert 0 <= direction < 4
        assert lp == pytest.approx(lp)  # not NaN
        assert val == pytest.approx(val)
    assert log_prob.shape == (3,)
    assert entropy.shape == (3,)
    assert value.shape == (3,)
    # Deterministic decoding must reproduce the sampled action's log-prob.
    for i, row in enumerate(out):
        assert float(log_prob[i]) == pytest.approx(row[3], abs=1e-4)


def test_lab_checkpoint_loads_when_available() -> None:
    lab_dir = Path.home() / "Stonefish" / "checkpoints"
    ckpt = lab_dir / "v8_sj_small_p1p2.best.pt"
    if not ckpt.exists():
        pytest.skip("lab checkpoint not present (expected outside the port worktree)")
    model, extra = TacticalTransformer.load_checkpoint(ckpt)
    digest, _tensors, params = _signature(model.state_dict())
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))["v8_sj_small_p1p2"]
    assert params == expected["n_params"]
    assert digest == expected["signature_sha256"]
    assert isinstance(extra, dict)
