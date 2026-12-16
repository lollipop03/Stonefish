"""Tests for the P2 role-template sampler and cloning/hygiene wiring."""

from __future__ import annotations

import numpy as np

from src.level_policy import stage_recommendations
from src.p2_sampler import classify_p2_slot_role, sample_p2_template_pool, validate_p2_template_pool
from src.rl_env import TacticalDeploymentEnv, UnitCatalog, load_prepared_stages


def test_p2_template_sampler_100_seeds() -> None:
    cat = UnitCatalog.from_artifacts(min_rarity=1, max_rarity=4, auto_only=False)

    # Cuora (protector) is pure tank even with self-heal skill; Gummy/Spot (guardian) are heal tanks.
    for i, lo in enumerate(cat.loadouts):
        if lo.operator.char_id == "char_150_snakek":
            assert classify_p2_slot_role(cat, i) == "PURE_TANK"
        if lo.operator.char_id in ("char_196_sunbr", "char_284_spot"):
            assert classify_p2_slot_role(cat, i) == "HEAL_TANK"

    displaced_seen: set[int] = set()
    for seed in range(100):
        pool = sample_p2_template_pool(cat, np.random.default_rng(seed), pool_size=12)
        res = validate_p2_template_pool(cat, pool)
        assert res["valid"], f"seed={seed} invalid: {res}"
        displaced_seen.add(int(res["displaced_count"]))

    assert displaced_seen == {0, 1, 2, 3, 4}

    # Determinism across identical seeds and variation across distinct seeds.
    assert sample_p2_template_pool(cat, np.random.default_rng(101), pool_size=12) == sample_p2_template_pool(
        cat, np.random.default_rng(101), pool_size=12
    )
    assert sample_p2_template_pool(cat, np.random.default_rng(101), pool_size=12) != sample_p2_template_pool(
        cat, np.random.default_rng(202), pool_size=12
    )


def test_env_clone_shared_forwards_p2_template() -> None:
    cat = UnitCatalog.from_artifacts(min_rarity=1, max_rarity=4, auto_only=False)
    ps_list, _ = load_prepared_stages(["0-1"], catalog=cat, dt=0.25, max_tiles=40, warm_ranges=False)
    recs = {c: v for c, v in stage_recommendations().items() if v is not None}
    pool = sample_p2_template_pool(cat, np.random.default_rng(101), pool_size=12)
    env = TacticalDeploymentEnv(
        ps_list,
        cat,
        pool_size=12,
        default_pool_indices=pool,
        backend="cpp",
        max_tiles=40,
        use_p2_template=True,
        stage_levels=recs,
    )
    try:
        cloned = env.clone_shared()
        try:
            assert cloned.use_p2_template is True
            assert cloned.stage_levels == env.stage_levels
        finally:
            cloned.close()
    finally:
        env.close()
