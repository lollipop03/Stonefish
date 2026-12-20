"""Tests for per-stage level propagation in clone_shared/Python replay and P1 squad selection."""

from __future__ import annotations

import pytest

from src.level_policy import stage_recommendations
from src.rl_env import ARTIFACTS_DIR, TacticalDeploymentEnv, UnitCatalog, catalog_with_levels, load_prepared_stages


@pytest.fixture(scope="module")
def low_high_env():
    stages, cat = load_prepared_stages(["0-5", "7-6"], min_rarity=1, max_rarity=4, dt=0.25, warm_ranges=False)
    recs = {"0-5": (0, 10)}  # Leave "7-6" intentionally absent to verify fallback to _base_catalog
    env = TacticalDeploymentEnv(
        stages,
        cat,
        pool_size=12,
        backend="cpp",
        guard_premature_hold=False,
        stage_levels=recs,
        use_p1_squad=True,
        p1_archetype="auto",
    )
    yield env
    env.close()


def test_clone_shared_preserves_stage_levels_and_caches(low_high_env: TacticalDeploymentEnv) -> None:
    worker = low_high_env.clone_shared()
    try:
        assert worker.stage_levels == low_high_env.stage_levels
        assert worker.level_ladder == low_high_env.level_ladder
        assert worker.use_p1_squad is True
        assert worker.p1_archetype == "auto"
        assert worker._ladder_cache is low_high_env._ladder_cache

        low_high_env.reset(0)  # 0-5 -> E0 Lv10
        worker.reset(0)
        assert worker.catalog.roster is not None
        idx4 = next(i for i, lo in enumerate(worker._base_catalog.loadouts) if lo.operator.rarity == 4)
        assert low_high_env.catalog.templates[idx4].max_hp == pytest.approx(worker.catalog.templates[idx4].max_hp)
        # Base max-level 4* template must differ sharply from E0 Lv10
        assert worker.catalog.templates[idx4].max_hp < low_high_env._base_catalog.templates[idx4].max_hp * 0.75
    finally:
        worker.close()


def test_reset_unmapped_stage_restores_base_catalog(low_high_env: TacticalDeploymentEnv) -> None:
    low_high_env.reset(0)  # 0-5 mapped -> leveled catalog
    assert low_high_env.catalog is not low_high_env._base_catalog
    low_high_env.reset(1)  # 7-6 intentionally unmapped -> restores _base_catalog
    assert low_high_env.catalog is low_high_env._base_catalog


def test_python_replay_receives_stage_level_roster(low_high_env: TacticalDeploymentEnv, monkeypatch) -> None:
    import src.rl_env as rl_env_mod

    seen_rosters = []
    orig_sim = rl_env_mod.simulate_stage_battle

    def _spy_sim(*args, **kwargs):
        seen_rosters.append(kwargs.get("roster"))
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(rl_env_mod, "simulate_stage_battle", _spy_sim)
    obs = low_high_env.reset(0)
    # Take first legal deploy (if any) then HOLD so evaluate_current runs a realistic timeline
    tmask = obs["tile_action_mask"]
    amask = obs["action_mask"]
    done = False
    for u in range(low_high_env.pool_size):
        if bool(amask[u].item()) and bool(tmask[u].any().item()):
            ti = int(tmask[u].nonzero(as_tuple=False)[0].item())
            obs, _, done, _ = low_high_env.step(u, ti, 0)
            break
    if not done:
        low_high_env.step(low_high_env.act_hold_id, 0, 0)
    low_high_env.evaluate_current("python")
    assert len(seen_rosters) == 1
    assert seen_rosters[0] is low_high_env.catalog.roster
    assert seen_rosters[0] is not None


def test_select_p1_squad_composition_and_archetypes() -> None:
    stages, cat4 = load_prepared_stages(["7-14", "LS-6", "CA-5"], min_rarity=1, max_rarity=4, dt=0.25, warm_ranges=False)
    for ps in stages:
        sq = cat4.select_p1_squad(ps.stage, pool_size=12, archetype="auto")
        assert len(sq) == 12
        assert len({cat4.char_ids[i] for i in sq}) == 12
        profs = [cat4.loadouts[i].operator.profession for i in sq]
        assert profs.count("MEDIC") >= 2
        assert sum(1 for i in sq if cat4.loadouts[i].operator.profession == "TANK" and cat4.templates[i].block_cnt >= 3) >= 2
        assert sum(1 for i in sq if cat4.templates[i].skill_dp_gain > 0) >= 2
        assert sum(1 for i in sq if cat4.loadouts[i].operator.profession == "PIONEER" and cat4.templates[i].block_cnt >= 2 and cat4.templates[i].skill_dp_gain >= 6.0) >= 1
        assert all((cat4.loadouts[i].operator.sub_profession_id or "").lower() != "summoner" for i in sq)
        assert sum(1 for i in sq if cat4.templates[i].base_targets >= 2 or cat4.templates[i].skill_targets >= 2) >= 2

    env_p1 = TacticalDeploymentEnv(stages, cat4, pool_size=12, use_p1_squad=True, p1_archetype="auto")
    try:
        assert env_p1.default_pool_for_stage(0) == cat4.select_p1_squad(stages[0].stage, pool_size=12, archetype="auto")
    finally:
        env_p1.close()

    sq_aoe = cat4.select_p1_squad(stages[0].stage, pool_size=12, archetype="aoe_phys")
    sq_arts = cat4.select_p1_squad(stages[0].stage, pool_size=12, archetype="arts_heavy")
    sq_aa = cat4.select_p1_squad(stages[0].stage, pool_size=12, archetype="anti_air")
    assert set(sq_aoe) != set(sq_arts)
    assert len(set(sq_aa)) == 12
    assert stage_recommendations().get("7-6") == (2, 1)


def test_catalog_with_levels_e2_unlocks_m3() -> None:
    _, cat4 = load_prepared_stages(["0-5"], min_rarity=1, max_rarity=4, dt=0.25, warm_ranges=False)
    cid = cat4.char_ids[0]
    c_e1 = catalog_with_levels(cat4, 1, 40)
    c_e2 = catalog_with_levels(cat4, 2, 15)
    assert c_e1.roster is not None and c_e1.roster.entries[cid].skill_level == 7
    assert c_e2.roster is not None and c_e2.roster.entries[cid].skill_level == 10
