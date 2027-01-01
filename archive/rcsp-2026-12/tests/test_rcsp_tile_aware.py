"""Tests for the RCSP tile-aware environment/model seam.

These target the first full-policy implementation step: real map tokens, real per-operator
legal tiles, correct static/dynamic unit columns, conditional pointer features, and action dispatch
through `NativeTacticalEnv.deploy_at`.
"""

from __future__ import annotations

from types import SimpleNamespace
from functools import lru_cache

import pytest
import torch

from src.ml.rcsp.tile_observation import (
    MAX_TILE_TOKENS,
    TileAwareObservationBuilder,
    dispatch_tile_aware_action,
)
from src.ml.rl_model import (
    DIR_FEAT_DIM,
    GRID_W,
    PAIR_TILE_FEAT_DIM,
    TILE_DIM,
    UNIT_STATIC_DIM,
    TacticalTransformer,
    TransformerConfig,
)
from src.ml.rl_train import ALLY_FLAT_DIM, ENEMY_FLAT_DIM, GLOBAL_FLAT_DIM, NUM_ENEMY_SPECS
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository


@lru_cache(maxsize=4)
def _stage_hints(stage_code: str = "main_00-01", squad: int = 3):
    from src.ml.rl_train import episode_hints

    stage = StageRepository().load_stage(stage_code)
    engine = LoadoutSimilarityEngine.from_artifacts()
    hints = episode_hints(stage, engine, squad, seed=13)
    return stage, hints


@lru_cache(maxsize=4)
def _builder(max_units: int = 12):
    stage, hints = _stage_hints()
    return TileAwareObservationBuilder(stage, hints, max_units=max_units)


def _flat_obs(builder: TileAwareObservationBuilder, *, deployed: dict[int, tuple[int, int]] | None = None):
    k = len(builder.hints)
    obs = [0.0] * (GLOBAL_FLAT_DIM + ALLY_FLAT_DIM * k + NUM_ENEMY_SPECS * ENEMY_FLAT_DIM)
    obs[1] = 0.5  # DP fraction
    obs[2] = 1.0  # LP ratio
    obs[3] = 0.0  # killed ratio
    obs[5] = 0.4  # native active deployment fraction
    for uid, rc in (deployed or {}).items():
        start = GLOBAL_FLAT_DIM + uid * ALLY_FLAT_DIM
        obs[start] = 1.0
        obs[start + 1] = 0.8
        obs[start + 2] = 0.4
        obs[start + 7] = rc[0] / max(1, builder.rows)
        obs[start + 8] = rc[1] / max(1, builder.cols)
        obs[start + 9] = 0.0
    mask = [False] * (1 + 3 * k)
    mask[0] = True
    # Action-mask is supplied per test; all three action families enabled.
    for u in range(k):
        mask[1 + u] = True
        mask[1 + k + u] = True
        mask[1 + 2 * k + u] = True
    return obs, mask


def test_builder_uses_real_map_and_fixed_ragged_shapes():
    stage, hints = _stage_hints()
    builder = _builder(12)
    obs, mask = _flat_obs(builder)
    tokens = builder.build(obs, mask)

    assert tokens.tiles.shape == (MAX_TILE_TOKENS, TILE_DIM)
    assert tokens.tile_valid.shape == (MAX_TILE_TOKENS,)
    assert tokens.units.shape == (12, 44)
    assert tokens.tile_action_mask.shape == (12, MAX_TILE_TOKENS)
    assert tokens.direction_action_mask.shape == (12, MAX_TILE_TOKENS, 4)
    assert tokens.pair_feats.shape == (12, MAX_TILE_TOKENS, PAIR_TILE_FEAT_DIM)
    assert tokens.dir_feats.shape == (12, MAX_TILE_TOKENS, 4, DIR_FEAT_DIM)
    assert int(tokens.tile_valid.sum()) == builder.rows * builder.cols
    assert tokens.tiles[0, 0] == pytest.approx(0.0)
    assert tokens.tiles[0, 1] == pytest.approx(0.0)
    assert bool(tokens.action_mask[3 * 12]), "WAIT is always available"
    assert tokens.meta[18] == pytest.approx(0.4)
    assert not bool(tokens.action_mask[3 * 12 + 1]), "untrained HOLD must not terminate at reset"
    assert all(int(tokens.tile_action_mask[u].sum()) > 0 for u in range(len(hints)))


def test_native_dynamic_fields_go_to_dynamic_unit_columns_not_static_prefix():
    stage, hints = _stage_hints()
    builder = _builder(12)
    row, col = builder.map_ctx.tactical_tiles[0]
    obs, mask = _flat_obs(builder, deployed={0: (row, col)})
    tokens = builder.build(obs, mask)
    unit = tokens.units[0]

    # The first 24 columns are loadout-static; the native 10-float state is mapped to named
    # dynamic slots starting at UNIT_STATIC_DIM. In particular, HP is not accidentally column 1.
    assert unit[8] == pytest.approx(float(hints[0].loadout.features["is_ranged"]))
    assert unit[UNIT_STATIC_DIM + 1] == pytest.approx(1.0)  # deployed
    assert unit[UNIT_STATIC_DIM + 6] == pytest.approx(0.8)  # HP ratio
    assert unit[UNIT_STATIC_DIM + 9] == pytest.approx(0.4)  # SP ratio
    assert torch.equal(unit[:UNIT_STATIC_DIM], builder.unit_static[0]), (
        "native HP must not overwrite any static operator feature"
    )


def test_deployed_occupancy_masks_tile_for_every_operator():
    stage, hints = _stage_hints()
    builder = _builder(12)
    row, col = builder.map_ctx.tactical_tiles[0]
    obs, mask = _flat_obs(builder, deployed={0: (row, col)})
    tokens = builder.build(obs, mask)
    occupied = row * GRID_W + col

    assert tokens.tiles[occupied, 13] == pytest.approx(1.0)
    assert not bool(tokens.tile_action_mask[:, occupied].any())
    # ALiBi unit coordinate normalization must match tile coordinate normalization.
    assert float(tokens.units[0, UNIT_STATIC_DIM + 15]) == pytest.approx(float(tokens.tiles[occupied, 0]), abs=1e-5)
    assert float(tokens.units[0, UNIT_STATIC_DIM + 16]) == pytest.approx(float(tokens.tiles[occupied, 1]), abs=1e-5)
    assert tokens.pair_feats.data_ptr() != builder.base_pair_feats.data_ptr()
    assert tokens.dir_feats.data_ptr() == builder.base_dir_feats.data_ptr()


def test_pair_and_direction_features_are_conditioned_on_unit_and_tile():
    stage, hints = _stage_hints()
    builder = _builder(12)
    # Pick a unit/tile with a legal candidate; every direction is enumerated by the placement
    # candidate generator and should receive a one-hot direction feature.
    u, tile = next((u, int(t)) for u in range(len(hints)) for t in builder.base_tile_legal[u].nonzero()[0])
    # col 11 is sustain_tile (0.5 normal legal, 1.0 buff/heal/defup/gazebo, 0.0 illegal).
    assert float(builder.base_pair_feats[u, tile, 11]) in (0.5, 1.0)
    assert builder.base_pair_feats[u, tile, :10].abs().sum() > 0
    # col 4 is exposure (aligned with TacticalTransformer.pair_gate.bias[4] = -0.10).
    r, c = divmod(tile, GRID_W)
    assert float(builder.base_pair_feats[u, tile, 4]) == pytest.approx(float(builder.map_ctx.danger_map.exposure_at(r, c)), abs=1e-5)
    for d in range(4):
        feats = builder.base_dir_feats[u, tile, d]
        assert feats[d] == pytest.approx(1.0)
        assert sum(float(feats[i]) for i in range(4)) == pytest.approx(1.0)


def test_dynamic_pair_feats_update_heal_ally_and_ready_bit():
    from src.ml.active_learner import create_manual_placement_hint

    stage = StageRepository().load_stage("main_00-01")
    engine = LoadoutSimilarityEngine.from_artifacts()
    healer_lo = next(lo for lo in engine.bundle.loadouts if float(lo.features.get("active_is_heal", 0.0)) >= 0.5 and lo.operator.rarity <= 4)
    melee_lo = next(lo for lo in engine.bundle.loadouts if float(lo.features.get("is_ranged", 0.0)) < 0.5 and lo.operator.char_id != healer_lo.operator.char_id and lo.operator.rarity <= 4)
    hints = [create_manual_placement_hint(stage, melee_lo, 0, 0, 0), create_manual_placement_hint(stage, healer_lo, 0, 0, 0)]
    builder = TileAwareObservationBuilder(stage, hints, max_units=8)
    # Place melee on a tile covered by at least one legal healer placement.
    h_tile = int(builder.base_tile_legal[1].nonzero()[0][0])
    cells = builder._best_base_cells[(1, h_tile)]
    covered_rc = next((rc for rc in cells if rc != divmod(h_tile, GRID_W)), cells[0])
    obs, mask = _flat_obs(builder, deployed={0: covered_rc})
    # Pass explicit ready mask differing from flat_obs chunk[9] (=0.0).
    tokens = builder.build(obs, mask, deploy_ready_mask=[False, True])
    assert float(tokens.units[1, UNIT_STATIC_DIM + 0]) == pytest.approx(1.0)
    assert float(tokens.units[0, UNIT_STATIC_DIM + 0]) == pytest.approx(0.0)
    assert float(tokens.pair_feats[1, h_tile, 3]) > 0.0


def test_episode_placements_deduplicates_char_id():
    from src.ml.rl_train import episode_placements

    stage = StageRepository().load_stage("main_00-01")
    engine = LoadoutSimilarityEngine.from_artifacts()
    for seed in range(5):
        hints = episode_placements(stage, engine, 6, seed=seed)
        cids = [h.loadout.operator.char_id for h in hints]
        assert len(cids) == len(set(cids))


def test_action_mask_only_enables_deploy_when_native_ready_and_legal_tiles_exist():
    stage, hints = _stage_hints()
    builder = _builder(12)
    obs, _mask = _flat_obs(builder)
    native_k = len(hints)
    flat_mask = [False] * (1 + 3 * native_k)
    flat_mask[0] = True
    # Make only native slot 1 ready.
    flat_mask[1 + 1] = True
    tokens = builder.build(obs, flat_mask)
    assert not bool(tokens.action_mask[0])
    assert bool(tokens.action_mask[1]) == bool(tokens.tile_action_mask[1].any())
    assert not bool(tokens.action_mask[2])
    # Native can_deploy_unit() can reject only the compiled template tile because it is
    # occupied; the tile-aware ready mask is deliberately tile-independent, and the separate
    # legal tile mask decides whether another free tile remains.
    ready = [True] * native_k
    ready_tokens = builder.build(obs, flat_mask, deploy_ready_mask=ready)
    assert bool(ready_tokens.action_mask[1]) == bool(ready_tokens.tile_action_mask[1].any())


def test_pointer_policy_samples_only_a_legal_tile_and_returns_joint_logprob():
    stage, hints = _stage_hints()
    builder = _builder(12)
    obs, mask = _flat_obs(builder)
    # Supply enough DP for the first operator and only make its native deploy bit valid.
    native_k = len(hints)
    mask = [False] * (1 + 3 * native_k)
    mask[0] = True
    mask[1] = True
    tokens = builder.build(obs, mask)
    model = TacticalTransformer(TransformerConfig.from_preset("nano"))
    # Force the only enabled primary action so this exercises the actual pointer heads.
    with torch.no_grad():
        model.wait_head.weight.zero_()
        model.wait_head.bias.fill_(-10.0)
        model.deploy_bias.fill_(10.0)
    out = model.act(
        tokens.obs_dict(),
        lambda u: tokens.pair_features_for(u),
        lambda u, t: tokens.direction_features_for(u, t),
        deterministic=True,
    )
    action, tile, direction, logprob, _value, pair, dir_feats = out
    assert action == 0
    assert bool(tokens.tile_action_mask[action, tile])
    assert bool(tokens.direction_action_mask[action, tile, direction])
    assert 0 <= direction < 4
    assert pair.shape == (MAX_TILE_TOKENS, PAIR_TILE_FEAT_DIM)
    assert dir_feats.shape == (4, DIR_FEAT_DIM)
    assert torch.isfinite(torch.tensor(logprob))


def test_tile_aware_batch_has_selected_action_mask_and_joint_features():
    from src.ml.rcsp.rl_v2 import Transition, _collate_tile_aware_batch, transitions_to_arrays

    stage, hints = _stage_hints()
    builder = _builder(12)
    obs, mask = _flat_obs(builder)
    mask[1] = True
    tokens = builder.build(obs, mask)
    model = TacticalTransformer(TransformerConfig.from_preset("nano"))
    with torch.no_grad():
        model.wait_head.weight.zero_()
        model.wait_head.bias.fill_(-10.0)
        model.deploy_bias.fill_(10.0)
    action, tile, direction, logprob, value, pf, df = model.act(
        tokens.obs_dict(),
        lambda u: tokens.pair_features_for(u),
        lambda u, t: tokens.direction_features_for(u, t),
        deterministic=True,
    )
    row = Transition(
        obs=obs, mask=mask, action=action, tile=tile, direction=direction,
        logprob=logprob, value=value, reward=0.0, done=False, star3=0.0,
        env_id=0, dt_sec=1.0, model_tokens=tokens,
        tile_pair_feats=pf, dir_feats=df,
    )
    arrays = transitions_to_arrays([row])
    batch = _collate_tile_aware_batch(arrays)
    assert batch["tiles"].shape == (1, MAX_TILE_TOKENS, TILE_DIM)
    assert batch["tile_mask_all"].shape == (1, 12, MAX_TILE_TOKENS)
    assert batch["direction_action_mask"].shape == (1, 4)
    assert batch["tile_action_mask"].shape == (1, MAX_TILE_TOKENS)
    assert batch["tile_action_mask"][0, tile]
    assert batch["direction_action_mask"][0, direction]
    assert batch["tile_pair_feats"].shape == (1, MAX_TILE_TOKENS, PAIR_TILE_FEAT_DIM)
    assert batch["dir_feats"].shape == (1, 4, DIR_FEAT_DIM)
    with torch.inference_mode():
        recomputed = model.evaluate_actions(batch)[0]
    assert float(recomputed[0]) == pytest.approx(float(logprob), abs=1e-5)


def test_deploy_dispatch_uses_policy_tile_coordinate_and_direction():
    calls = []

    class FakeStage:
        tiles = SimpleNamespace(rows=6, cols=9)

    class FakeEnv:
        stage = FakeStage()
        loadouts = [object(), object(), object()]

        class Raw:
            def current_time(self):
                return 3.0

        raw = Raw()

        def step_deploy(self, uid, row, col, direction):
            calls.append(("fixed", uid, row, col, direction))
            return SimpleNamespace(ok=True, obs=[1.0], reward=0.5, done=False, mask=[True])

        def step_deploy_until(self, uid, row, col, direction, *, max_ticks, event_mask):
            calls.append(("event", uid, row, col, direction, max_ticks, event_mask))
            self.raw.current_time = lambda: 4.5
            return SimpleNamespace(ok=True, obs=[1.0], reward=0.5, done=False, mask=[True], elapsed_ticks=6)

    env = FakeEnv()
    obs, reward, done, mask, dt_sec, valid = dispatch_tile_aware_action(
        env, action_id=1, tile_idx=2 * GRID_W + 5, direction=3,
        policy_units=8, native_units=3, event_mode=False, max_ticks=100, event_mask=63, dt=0.25,
    )
    assert calls == [("fixed", 1, 2, 5, 3)]
    assert (obs, reward, done, mask, dt_sec, valid) == ([1.0], 0.5, False, [True], 0.0, True)


def test_event_deploy_uses_native_until_and_real_elapsed_time():
    calls = []

    class FakeStage:
        tiles = SimpleNamespace(rows=6, cols=9)

    class FakeEnv:
        stage = FakeStage()
        loadouts = [object(), object(), object()]

        class Raw:
            now = 3.0
            def current_time(self): return self.now

        raw = Raw()

        def step_deploy_until(self, uid, row, col, direction, *, max_ticks, event_mask):
            calls.append((uid, row, col, direction, max_ticks, event_mask))
            self.raw.now = 3.5
            return SimpleNamespace(ok=True, obs=[1.0], reward=0.5, done=False, mask=[True], elapsed_ticks=2)

    env = FakeEnv()
    result = dispatch_tile_aware_action(
        env, action_id=1, tile_idx=2 * GRID_W + 5, direction=3,
        policy_units=8, native_units=3, event_mode=True, max_ticks=100, event_mask=63, dt=0.25,
    )
    assert calls == [(1, 2, 5, 3, 100, 63)]
    assert result[4] == pytest.approx(0.5)
    assert result[5] is True


def test_deploy_dispatch_rejects_padded_or_unmapped_operator_slots():
    class FakeEnv:
        stage = SimpleNamespace(tiles=SimpleNamespace(rows=6, cols=9))
        loadouts = [object()]
        raw = SimpleNamespace(current_time=lambda: 0.0)

    with pytest.raises(ValueError, match="unmapped slot"):
        dispatch_tile_aware_action(
            FakeEnv(), action_id=2, tile_idx=0, direction=0,
            policy_units=8, native_units=2, event_mode=True, max_ticks=10, event_mask=63, dt=0.25,
        )


def test_oversized_stage_and_unit_pool_fail_loudly():
    stage, hints = _stage_hints()
    with pytest.raises(ValueError, match="max_units"):
        TileAwareObservationBuilder(stage, hints, max_units=len(hints) - 1)
    # The static token grid is deliberately fixed to cover the existing model's 12x16 encoder.
    fake_stage = SimpleNamespace(tile_grid=[[None] * 17 for _ in range(1)], tiles=SimpleNamespace(rows=1, cols=17))
    with pytest.raises(ValueError, match="exceeds RL encoder grid"):
        TileAwareObservationBuilder(fake_stage, [], max_units=1)
