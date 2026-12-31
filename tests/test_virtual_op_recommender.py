"""Unit & integration tests for Virtual Operator Prototype Inference & Union Recommender."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.ml.clear_records import ClearRecord, ClearSquadMember
from src.ml.virtual_op_recommender import (
    VIRTUAL_OP_DIM,
    VirtualOpRecommender,
    _hungarian_match,
    build_loadout_virtual_vec,
    combine_operator_specs,
    match_virtual_operator,
    one_sided_coverage,
)
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.map_patterns import get_or_build_pattern_codebook
from src.sim.stage import StageRepository


def test_union_and_sum_spec_combination_and_one_sided_coverage():
    """Verify SUM on throughput axes, UNION (MAX) on geo/threshold axes, and zero overshoot penalty."""
    v_caster = np.zeros(VIRTUAL_OP_DIM, dtype=np.float32)
    v_caster[0] = 1.2   # single_dps (SUM)
    v_caster[1] = 1.5   # multi_dps (SUM)
    v_caster[3] = 1.4   # armor_pierce (MAX)
    v_caster[12] = 1.0  # is_global_range (MAX)
    v_caster[19] = 1.0  # is_ranged_deploy (MAX)

    v_puller = np.zeros(VIRTUAL_OP_DIM, dtype=np.float32)
    v_puller[0] = 0.6   # single_dps (SUM)
    v_puller[17] = 1.0  # is_puller (MAX)

    comb = combine_operator_specs((v_caster, v_puller))
    # Additive axis summed
    assert np.isclose(comb[0], 1.8)
    # Union axes maxed (not summed!)
    assert np.isclose(comb[12], 1.0)
    assert np.isclose(comb[17], 1.0)
    assert np.isclose(comb[19], 1.0)

    # Target requiring BOTH global arts DPS and pit pull -> neither alone gets 1.0, union gets 1.0!
    target = np.zeros(VIRTUAL_OP_DIM, dtype=np.float32)
    target[0] = 1.0
    target[3] = 1.0
    target[12] = 1.0
    target[17] = 1.0

    cov_c = one_sided_coverage(v_caster, target)
    cov_p = one_sided_coverage(v_puller, target)
    cov_both = one_sided_coverage(comb, target)
    assert cov_c < 0.85
    assert cov_p < 0.60
    assert np.isclose(cov_both, 1.0)  # Overshoot on single_dps (1.8 > 1.0) gives zero penalty!


def test_2op_union_reproduces_hybrid_virtual_spec_on_real_operators():
    """When a virtual spec demands both Global Range and Pit Pull, a 2-op union beats any 1-op."""
    engine = LoadoutSimilarityEngine.from_artifacts()
    repo = StageRepository()
    stage = repo.load_stage("1-7")

    _, gg3 = engine.resolve_loadout("골든글로우", skill_slot=3)
    _, rope1 = engine.resolve_loadout("로프", skill_slot=1)
    _, eyja2 = engine.resolve_loadout("에이야퍄들라", skill_slot=2)
    _, shu1 = engine.resolve_loadout("슈", skill_slot=1)

    cands = [(lo, build_loadout_virtual_vec(lo, stage)) for lo in (gg3, rope1, eyja2, shu1)]

    # Hybrid virtual spec: Global Range + High Multi DPS + Pit Pull
    target = np.zeros(VIRTUAL_OP_DIM, dtype=np.float32)
    target[1] = 1.2   # multi_dps
    target[12] = 1.0  # is_global_range
    target[17] = 1.0  # is_puller

    singles, pairs = match_virtual_operator(target, cands, top_single=2, top_pair=2, slot_penalty=0.06)
    assert singles and pairs
    assert pairs[0].coverage > singles[0].coverage + 0.15
    assert pairs[0].score > singles[0].score
    pair_ids = {lo.operator.char_id for lo in pairs[0].loadouts}
    assert pair_ids == {gg3.operator.char_id, rope1.operator.char_id}


def test_hungarian_matching_exactness():
    """Verify exact minimum-cost bipartite matching."""
    cost = np.array(
        [
            [10.0, 1.0, 9.0],
            [2.0, 8.0, 7.0],
            [9.0, 7.0, 1.5],
        ]
    )
    pairs = _hungarian_match(cost)
    assert pairs == [(0, 1), (1, 0), (2, 2)]


def test_virtual_op_recommender_train_reload_and_recommend(tmp_path: Path):
    """End-to-end training with Hungarian matching, checkpoint reload, and stage recommendation."""
    engine = LoadoutSimilarityEngine.from_artifacts()
    repo = StageRepository()
    st_m8 = repo.load_stage("main_08-08")
    cb = get_or_build_pattern_codebook(repo, force_rebuild=False)

    _, gg3 = engine.resolve_loadout("골든글로우", skill_slot=3)
    _, ifrit2 = engine.resolve_loadout("이프리트", skill_slot=2)
    _, shu1 = engine.resolve_loadout("슈", skill_slot=1)
    _, myrtle1 = engine.resolve_loadout("머틀", skill_slot=1)

    rec = ClearRecord(
        stage_id=st_m8.stage_id,
        stage_code=st_m8.code,
        squad=[
            ClearSquadMember(char_id=gg3.operator.char_id, skill_slot=3, phase=2, level=90),
            ClearSquadMember(char_id=ifrit2.operator.char_id, skill_slot=2, phase=2, level=90),
            ClearSquadMember(char_id=shu1.operator.char_id, skill_slot=1, phase=2, level=90),
            ClearSquadMember(char_id=myrtle1.operator.char_id, skill_slot=1, phase=2, level=70),
        ],
        cleared=True,
        stars=3,
    )

    ckpt = tmp_path / "virtual_op_test.pt"
    vr = VirtualOpRecommender(engine, num_slots=6, model_path=ckpt)
    summary = vr.train_from_records([rec], {st_m8.stage_id: st_m8}, codebook=cb, epochs=15, save=True)
    assert summary.records_used == 1
    assert summary.mean_matched_cosine > 0.85
    assert ckpt.exists()

    vr2 = VirtualOpRecommender(engine, num_slots=6, model_path=ckpt)
    assert vr2.trained_records == 1
    out = vr2.recommend_for_stage(st_m8, codebook=cb, top_single=3, top_pair=2)
    assert len(out.slots) >= 2
    assert all(len(s.best_singles) >= 1 and len(s.best_pairs) >= 1 for s in out.slots)


def test_roster_from_clear_squad_preserves_exact_cleared_specs():
    """Verify exact cleared phase/level/potential/equip are preserved instead of defaulting to E2 Lv90."""
    from src.core.roster import resolve_operator_spec, roster_from_clear_squad

    engine = LoadoutSimilarityEngine.from_artifacts()
    _, gg3 = engine.resolve_loadout("골든글로우", skill_slot=3)

    mem = ClearSquadMember(
        char_id=gg3.operator.char_id,
        skill_slot=3,
        phase=1,
        level=50,
        favor_percent=75,
        skill_level=7,
        potential_rank=3,
        equip_id="uniequip_002_gdglow",
        equip_level=2,
    )
    rec_roster = roster_from_clear_squad([mem])
    sp = resolve_operator_spec(gg3.operator, rec_roster)
    assert sp.phase == 1
    assert sp.level == 50
    assert sp.favor_percent == 75
    assert sp.skill_level == 7
    assert sp.potential_rank == 3
    assert sp.equip_id == "uniequip_002_gdglow"
    assert sp.equip_level == 2
    assert sp.atk_scale < 1.0


def test_neuro_evolutionary_virtual_op_bridge_clears_stage(tmp_path: Path):
    """VirtualOp Transformer seeds + curates candidate pool for `evolution_mode='squad'`."""
    engine = LoadoutSimilarityEngine.from_artifacts()
    repo = StageRepository()
    st = repo.load_stage("main_01-07")
    lvl = repo.load_level_json_for_stage(st.stage_id)
    cb = get_or_build_pattern_codebook(repo, force_rebuild=False)

    vr = VirtualOpRecommender(engine, num_slots=4, model_path=tmp_path / "neuro_evo.pt")
    rec, evo = vr.evolve_squad_for_stage(
        st,
        codebook=cb,
        level_json=lvl,
        squad_size=4,
        pool_size=14,
        population_size=18,
        elite_count=4,
        offspring_per_elite=3,
        max_generations=3,
        maximize_clears=False,
        seed=7,
    )
    assert len(rec.slots) >= 2
    assert evo.evolution_mode == "squad"
    assert evo.sim_result.cleared is True
    assert evo.sim_result.stars == 3


def test_virtual_op_api_and_cli_endpoints(tmp_path: Path):
    """Verify StonefishApiService virtual-op recommend/evolve and CLI `virtual-op` subcommand."""
    from src.api.api_server import StonefishApiService
    from src.main import main as cli_main

    svc = StonefishApiService()
    rec_resp = svc.recommend_virtual_operators(
        {"stage_id": "main_01-07", "top_single": 2, "top_pair": 1, "squad_size": 4, "pool_size": 12}
    )
    assert rec_resp["stage_id"] == "main_01-07"
    assert len(rec_resp["slots"]) >= 2
    assert len(rec_resp["seed_squad"]) >= 2
    assert len(rec_resp["candidate_pool"]) >= len(rec_resp["seed_squad"])

    evo_resp = svc.evolve_virtual_op_squad(
        {
            "stage_id": "main_01-07",
            "squad_size": 4,
            "pool_size": 12,
            "population_size": 16,
            "elite_count": 4,
            "offspring_per_elite": 3,
            "max_generations": 2,
            "seed": 7,
        }
    )
    assert evo_resp["evolution_mode"] == "squad"
    assert evo_resp["cleared"] is True
    assert evo_resp["stars"] == 3
    assert len(evo_resp["winning_squad"]) >= 2

    rc = cli_main(["virtual-op", "1-7", "--top-single", "2", "--top-pair", "1"])
    assert rc == 0



