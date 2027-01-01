"""Small P3-style negative/precision check against the real Rust tile legality API.

This is not the full 95% failed-episode suite from upstream `todo.md`; it checks the most
important first invariant for the tile-pointer adapter: every Python pre-masked tile is accepted
by the same native legality predicate, and a clearly unbuildable tile is rejected by the kernel.
"""

from __future__ import annotations

import pytest

from src.ml.rcsp.tile_observation import GRID_W, TileAwareObservationBuilder
from src.ml.rl_train import episode_hints
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.native_rl_env import NativeTacticalEnv
from src.sim.stage import StageRepository


def test_native_tile_mask_soundness_and_rejection_smoke():
    pytest.importorskip("stonefish_sim")
    stage = StageRepository().load_stage("main_00-01")
    eng = LoadoutSimilarityEngine.from_artifacts()
    hints = episode_hints(stage, eng, 3, seed=31)
    env = NativeTacticalEnv(stage, hints, dt=1.0 / 30.0, ticks_per_step=15)
    builder = TileAwareObservationBuilder(stage, hints, max_units=8)
    obs, flat_mask = env.reset()

    # Wait to afford at least one hinted operator. Keep waits short so this stays a quick
    # simulator contract test rather than a policy rollout.
    ready = env.deploy_ready_mask()
    for _ in range(30):
        if any(ready[: len(hints)]):
            break
        obs, _reward, done, flat_mask = env.wait(ticks=15)
        if done:
            pytest.skip("stage ended before any deploy was affordable")
        ready = env.deploy_ready_mask()
    ready_units = [u for u in range(len(hints)) if ready[u]]
    if not ready_units:
        pytest.skip("no deployment became affordable in the bounded wait window")
    uid = ready_units[0]

    native_masks = [env.legal_deploy_tile_mask(u) for u in range(len(hints))]
    tokens = builder.build(
        obs,
        flat_mask,
        deploy_ready_mask=ready,
        legal_deploy_tile_masks=native_masks,
        current_time=env.current_time(),
    )
    native_flat = native_masks[uid]
    candidate_indices = builder.base_tile_legal[uid].nonzero().flatten().tolist()
    # Every tile exposed to the pointer must pass the simulator's tile-aware legality check.
    exposed = tokens.tile_action_mask[uid].nonzero().flatten().tolist()
    native_padded = set()
    for r in range(builder.rows):
        for c in range(builder.cols):
            raw_idx = r * builder.cols + c
            if raw_idx < len(native_flat) and native_flat[raw_idx]:
                native_padded.add(r * GRID_W + c)
    assert exposed, "a ready unit should have at least one legal placement on this clean stage"
    assert set(exposed) <= native_padded
    # On this clean tutorial map, the placement candidate enumerator and native legal-tile mask
    # agree for every ready unit. Track both precision and recall (avoid a safe-but-empty mask).
    tp = fp = fn = 0
    for u in ready_units:
        candidate = set(builder.base_tile_legal[u].nonzero().flatten().tolist())
        native = set()
        for r in range(builder.rows):
            for c in range(builder.cols):
                raw_idx = r * builder.cols + c
                if raw_idx < len(native_masks[u]) and native_masks[u][raw_idx]:
                    native.add(r * GRID_W + c)
        tp += len(candidate & native)
        fp += len(candidate - native)
        fn += len(native - candidate)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    assert precision >= 0.95
    assert recall >= 0.95

    # Negative control: a known non-buildable tile is rejected by Rust even when the operator
    # is DP/cooldown ready. max_ticks=1 prevents this deliberately invalid attempt from running
    # a meaningful portion of the battle.
    forbidden = next(
        ((r, c) for r in range(builder.rows) for c in range(builder.cols)
         if str(getattr(stage.tile_grid[r][c], "buildable_type", "NONE")) == "NONE"),
        None,
    )
    if forbidden is not None:
        forbidden_cells = [
            (r, c)
            for r in range(builder.rows)
            for c in range(builder.cols)
            if str(getattr(stage.tile_grid[r][c], "buildable_type", "NONE")) == "NONE"
        ][:6]
        rejected = 0
        for r, c in forbidden_cells:
            bad = env.step_deploy_until(uid, r, c, 0, max_ticks=1, event_mask=0)
            rejected += int(not bad.ok)
        assert rejected == len(forbidden_cells) and rejected > 0

    # Positive control: a candidate tile and a candidate facing are accepted by the Rust kernel.
    good_tile = exposed[0]
    row, col = divmod(good_tile, GRID_W)
    direction = int(tokens.direction_action_mask[uid, good_tile].nonzero()[0][0])
    good = env.step_deploy_until(uid, row, col, direction, max_ticks=1, event_mask=0)
    assert good.ok
    assert env.raw.result() is not None


def test_tile_aware_event_mask_fires_even_when_template_tile_is_occupied():
    """Bug 1 regression: unit B becoming DP-ready must wake RL_EVENT_MASK_CHANGE even if A sits on B's template tile."""
    pytest.importorskip("stonefish_sim")
    from src.ml.active_learner import create_manual_placement_hint

    stage = StageRepository().load_stage("main_00-01")
    eng = LoadoutSimilarityEngine.from_artifacts()
    low_ops = []
    seen = set()
    for lo in eng.bundle.loadouts:
        if lo.operator.rarity <= 3 and float(lo.features.get("is_ranged", 0.0)) < 0.5 and lo.operator.char_id not in seen:
            seen.add(lo.operator.char_id)
            low_ops.append(lo)
            if len(low_ops) == 2:
                break
    assert len(low_ops) == 2
    # Compile BOTH units on the SAME melee tile! Unit 0 occupies unit 1's template tile.
    builder_tmp = TileAwareObservationBuilder(
        stage, [create_manual_placement_hint(stage, low_ops[0], 0, 0, 0)], max_units=4
    )
    legal_rc = [divmod(int(t), GRID_W) for t in builder_tmp.base_tile_legal[0].nonzero().flatten().tolist()]
    r0, c0 = legal_rc[0]
    hints = [
        create_manual_placement_hint(stage, low_ops[0], r0, c0, 0),
        create_manual_placement_hint(stage, low_ops[1], r0, c0, 0),
    ]
    env = NativeTacticalEnv(stage, hints, dt=0.20, ticks_per_step=1)
    env.reset()
    for _ in range(150):
        if env.deploy_ready_mask()[0]:
            break
        env.wait(ticks=1)
    assert env.deploy_ready_mask()[0]
    call = env.step_deploy_until(0, r0, c0, 0, max_ticks=1, event_mask=1)
    assert call.ok
    # Advance with tile-aware event mask (bit 0 = RL_EVENT_MASK_CHANGE). Even though (r0, c0)
    # is occupied, unit 1 becoming DP-ready must set mask[1 + 1] = True in the tile-aware mask!
    _obs, _r, done, ta_mask, _elapsed = env.step_until_tile_aware(0, max_ticks=300, event_mask=1)
    assert not done
    assert bool(ta_mask[2]), f"expected unit 1 ready bit in tile-aware mask, got {ta_mask}"


def test_native_tactical_env_loads_real_level_json_schedule():
    """Bug 7 regression: NativeTacticalEnv must load the real level_*.json waves by default."""
    pytest.importorskip("stonefish_sim")
    from src.sim.battle_sim import extract_battle_schedule
    from src.sim.native_bridge import make_native_rl_env

    repo = StageRepository()
    stage = repo.load_stage("main_00-01")
    level_json = repo.load_level_json_for_stage("main_00-01")
    assert level_json is not None
    expected_spawns = len(extract_battle_schedule(stage, level_json).spawns)

    eng = LoadoutSimilarityEngine.from_artifacts()
    hints = episode_hints(stage, eng, 2, seed=31)
    env_default = NativeTacticalEnv(stage, hints, dt=0.20, ticks_per_step=1)
    env_explicit = make_native_rl_env(stage, hints, level_json=level_json, dt=0.20, ticks_per_step=1)

    env_default.reset()
    env_explicit.reset()
    assert int(env_default.result().total_enemies) == expected_spawns
    assert int(env_default.result().total_enemies) == int(env_explicit.result().total_enemies)


def test_tile_observation_populates_wave_forecast_channels():
    """Phase B: level_json populates early-arrival (24), 30s rush (25), and 15s upcoming (15)."""
    pytest.importorskip("stonefish_sim")
    repo = StageRepository()
    stage = repo.load_stage("main_00-01")
    level_json = repo.load_level_json_for_stage("main_00-01")
    assert level_json is not None

    eng = LoadoutSimilarityEngine.from_artifacts()
    hints = episode_hints(stage, eng, 2, seed=31)
    env = NativeTacticalEnv(stage, hints, level_json=level_json, stage_repo=repo, dt=0.20, ticks_per_step=1)
    builder = TileAwareObservationBuilder(stage, hints, max_units=8, level_json=level_json)
    obs, mask = env.reset()

    ch24 = builder.tiles_static[:, 24]
    ch25 = builder.tiles_static[:, 25]
    assert float(ch24.max().item()) > 0.0 and float(ch24.min().item()) >= 0.0 and float(ch24.max().item()) <= 1.0
    assert float(ch25.max().item()) > 0.0 and float(ch25.min().item()) >= 0.0 and float(ch25.max().item()) <= 1.0

    tokens = builder.build(obs, mask, current_time=0.0)
    ch15 = tokens.tiles[:, 15]
    assert float(ch15.max().item()) > 0.0 and float(ch15.min().item()) >= 0.0 and float(ch15.max().item()) <= 1.0
