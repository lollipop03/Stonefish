"""Regression tests for click-minimal ranking, MAA holdout guard, and SquadSelectorTransformer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.maa_importer import validate_no_frozen_holdout_codes
from src.rl_env import EpisodeOutcome, TacticalDeploymentEnv, catalog_with_levels, load_prepared_stages
from src.rl_train import EliteStar3Buffer, _compute_elite_rank_score
from src.squad_selector import (
    SquadSelectorConfig,
    SquadSelectorTransformer,
    catalog_char_id_codes,
    extract_catalog_unit_features,
    extract_stage_squad_features,
)


def _dummy_outcome(stage_code: str, *, clicks_deploys: int, clicks_skills: int, reward: float) -> EpisodeOutcome:
    return EpisodeOutcome(
        stage_code=stage_code,
        backend="python",
        cleared=True,
        stars=3,
        life_points_left=3,
        max_life_points=3,
        enemies_killed=10,
        total_enemies=10,
        leaked_count=0,
        ally_deaths=0,
        duration_sec=60.0,
        damage_ratio=1.0,
        num_deployed=clicks_deploys,
        total_deploys=clicks_deploys,
        retreat_count=0,
        redeploy_count=0,
        save_retreat_count=0,
        total_dp_cost=30.0,
        manual_skill_casts=clicks_skills,
        auto_unit_ratio=0.5,
        fast_redeploy_count=0,
        avg_rarity=3.5,
        min_ally_hp_ratio=0.8,
        peak_dp_wait_sec=2.0,
        decision_steps=1,
        complexity_score=0.2,
        reward=reward,
        placements=(),
        timeline=(),
    )


def test_click_minimal_rank_mode_and_buffer_roundtrip(tmp_path: Path) -> None:
    low_clk = _compute_elite_rank_score(reward=7.0, min_hp=0.5, rank_mode="clicks", total_clicks=4)
    high_clk = _compute_elite_rank_score(reward=9.5, min_hp=0.95, rank_mode="clicks", total_clicks=8)
    assert low_clk > high_clk

    stages, cat4 = load_prepared_stages(["0-1"], min_rarity=1, max_rarity=4, max_tiles=40, warm_ranges=False)
    env = TacticalDeploymentEnv(stages, cat4, pool_size=12, backend="cpp", max_tiles=40)
    try:
        obs = env.reset(0)
        pf = torch.zeros((env.max_tiles, 12), dtype=torch.float32)
        df = torch.zeros((4, 9), dtype=torch.float32)
        t_mask = obs["tile_action_mask"][0]
        trans = [(obs, t_mask, pf, df, int(env.act_hold_id), 0, 0, 0.0, 0.0, 8.0)]

        buf = EliteStar3Buffer(max_per_stage=2, max_total_eps=16, rank_mode="clicks")
        p0 = list(range(12))
        p1 = [i + 1 for i in range(12)]
        assert buf.add(0, p0, _dummy_outcome("0-1", clicks_deploys=6, clicks_skills=4, reward=9.0), trans)
        assert buf.add(0, p1, _dummy_outcome("0-1", clicks_deploys=3, clicks_skills=1, reward=7.5), trans)
        assert buf.by_stage[0][0].total_clicks == 4

        buf_path = tmp_path / "test_buf.pt"
        buf.save(buf_path, ["0-1"])
        buf2 = EliteStar3Buffer(max_per_stage=2, max_total_eps=16, rank_mode="clicks")
        added = buf2.load(buf_path, ["0-1"], max_tiles=env.max_tiles, max_enemies=env.max_enemies, max_units=12)
        assert added == 2
        assert [ep.total_clicks for ep in buf2.by_stage[0]] == [4, 10]
    finally:
        env.close()


def test_maa_importer_rejects_frozen_holdouts() -> None:
    validate_no_frozen_holdout_codes(["0-1", "1-10", "5-1"])
    for bad in ("0-5", "S2-1", "GT-4", "7-6", "CE-6"):
        with pytest.raises(ValueError, match="frozen held-out"):
            validate_no_frozen_holdout_codes(["0-1", bad])


def test_squad_selector_dedup_loss_ckpt_and_clone_shared(tmp_path: Path) -> None:
    stages, cat4 = load_prepared_stages(["0-5", "1-4"], min_rarity=1, max_rarity=4, max_tiles=40, warm_ranges=False)
    mod = SquadSelectorTransformer(SquadSelectorConfig(d_model=32, n_heads=4, n_layers=1, dim_ff=64))
    pool = mod.select_squad(stages[0].stage, cat4, danger_level=(0, 5), pool_size=12, deterministic=True)
    assert len(pool) == 12
    assert len({cat4.char_ids[ci] for ci in pool}) == 12

    sf, ef, ev = extract_stage_squad_features(stages[0].stage, (0, 5))
    uf = extract_catalog_unit_features(cat4)
    cid_codes = catalog_char_id_codes(cat4)
    loss = mod.set_log_likelihood_loss(
        sf.unsqueeze(0),
        ef.unsqueeze(0),
        ev.unsqueeze(0),
        uf.unsqueeze(0),
        cid_codes,
        torch.tensor([pool], dtype=torch.long),
        torch.tensor([1.0]),
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()

    ckpt = tmp_path / "sq.pt"
    mod.save_checkpoint(ckpt, extra={"test": True})
    mod2, extra = SquadSelectorTransformer.load_checkpoint(ckpt)
    assert extra.get("test") is True
    pool2 = mod2.select_squad(stages[0].stage, cat4, danger_level=(0, 5), pool_size=12, deterministic=True)
    assert pool2 == pool

    env = TacticalDeploymentEnv(
        stages, cat4, pool_size=12, backend="cpp", squad_selector=mod2, stage_levels={"0-5": (0, 5), "1-4": (0, 10)}
    )
    cloned = env.clone_shared()
    try:
        assert cloned.squad_selector is mod2
        cat_0_5 = catalog_with_levels(cat4, 0, 5)
        pool_scaled = mod2.select_squad(stages[0].stage, cat_0_5, danger_level=(0, 5), pool_size=12, deterministic=True)
        assert cloned.default_pool_for_stage(0) == pool_scaled
    finally:
        cloned.close()
        env.close()
