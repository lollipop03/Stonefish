"""Tests for Integrated Strategies (통합전략) Phase 1: gamedata parsing, difficulty scaling, and viewer integration."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.sim.danger_zone import compute_stage_danger_map
from src.sim.stage import StageRepository


def test_roguelike_topics_and_playable_stages_indexed() -> None:
    repo = StageRepository()
    rl = repo.get_roguelike_table()
    assert rl is not None

    topics = rl.topics()
    assert len(topics) >= 5
    short_codes = {t.short_code for t in topics}
    assert {"IS2", "IS3", "IS4", "IS5", "IS6"}.issubset(short_codes)

    playable = repo.list_playable_stages()
    rl_stages = [e for e in playable if e.stage_type == "ROGUELIKE"]
    assert len(rl_stages) >= 500

    zones = repo.get_zone_names()
    assert "roguelike_rogue_4" in zones
    assert "IS5" in zones["roguelike_rogue_4"]


def test_roguelike_emergency_runes_and_ascension_scaling() -> None:
    repo = StageRepository()

    # Normal vs Emergency (FOUR_STAR) on IS5 1-1 ("나쁜 이웃")
    st_norm = repo.load_stage("ro4_n_1_1", roguelike_grade=0)
    st_emerg = repo.load_stage("ro4_e_1_1", roguelike_grade=0)
    assert st_norm.code == "IS5-1-1"
    assert st_emerg.code == "IS5-긴급-1-1"
    assert st_norm.name == "나쁜 이웃"
    assert st_norm.tiles.rows > 0 and st_norm.tiles.cols > 0
    assert st_norm.enemies.total_enemies > 0

    # Official FOUR_STAR runes on ro4_e_1_1 scale HP by 1.5x, ATK by 1.1x, DEF by 1.1x
    assert st_emerg.enemies.max_hp > st_norm.enemies.max_hp * 1.45
    assert st_emerg.enemies.max_atk > st_norm.enemies.max_atk * 1.08
    assert st_emerg.enemies.max_def > st_norm.enemies.max_def * 1.08
    assert "긴급" in st_emerg.danger_level

    # Also verify resolution by human-readable code ("IS5-1-1")
    st_by_code = repo.load_stage("IS5-1-1", roguelike_grade=0)
    assert st_by_code.stage_id == "ro4_n_1_1"

    # Ascension scaling on IS4 (rogue_3): N15 applies per-zone scaling, stat buffs, and deploy limit -1 (N9)
    st_n0 = repo.load_stage("ro3_e_1_1", roguelike_grade=0)
    st_n15 = repo.load_stage("ro3_e_1_1", roguelike_grade=15)
    assert st_n15.enemies.max_hp > st_n0.enemies.max_hp
    assert st_n15.enemies.max_atk > st_n0.enemies.max_atk
    assert st_n15.enemies.max_def > st_n0.enemies.max_def
    assert st_n15.character_limit == max(1, st_n0.character_limit - 1)
    assert "N15" in st_n15.danger_level

    # Danger Zone heatmap works seamlessly on an Integrated Strategies stage
    lvl_json = repo.load_level_json_for_stage("ro4_n_1_1")
    dmap = compute_stage_danger_map(st_norm, lvl_json)
    assert dmap.rows == st_norm.tiles.rows and dmap.cols == st_norm.tiles.cols


def test_roguelike_relic_aggregation_squad_bands_ingots_and_ascension_hope() -> None:
    from src.roguelike.roguelike import aggregate_relic_buffs, apply_relic_debuffs_to_profile

    repo = StageRepository()
    rl = repo.get_roguelike_table()
    assert rl is not None

    # Combine 예봉 분대 (+15% ATK/HP) + 원거리 전술 분대 (SNIPER/MEDIC Hope -2, promote -1, direct E2)
    # + 대모의 증표 (enemy ATK -17%) + 황금 술의 성배 (+7 ASPD per 5 ingots, at 50 ingots = +70 ASPD)
    agg = aggregate_relic_buffs(
        rl,
        "rogue_4",
        [
            "rogue_4_band_6",
            "rogue_4_band_10",
            "rogue_4_relic_legacy_61",
            "rogue_4_relic_legacy_146",
        ],
        ingots=50,
        grade=15,
    )
    assert len(agg.relic_ids) == 4
    assert agg.atk_pct == pytest.approx(0.15, abs=1e-3)
    assert agg.hp_pct == pytest.approx(0.15, abs=1e-3)
    assert agg.aspd_add == pytest.approx(70.0, abs=1e-2)
    assert agg.enemy_atk_mult == pytest.approx(0.83, abs=1e-3)

    # Sniper / Medic get direct-E2 and Hope -2 discount from 원거리 전술 분대
    assert agg.grants_direct_e2(6, "SNIPER") is True
    assert agg.grants_direct_e2(6, "MEDIC") is True
    assert agg.grants_direct_e2(6, "WARRIOR") is False
    assert agg.effective_recruit_hope(6, "SNIPER") < agg.effective_recruit_hope(6, "WARRIOR")
    assert agg.effective_promote_hope(6, "SNIPER") == 2  # base 3 - 1

    # Enemy debuff propagates onto StageProfile while preserving Ascension danger_level
    base_st = repo.load_stage("ro4_n_1_1", roguelike_grade=15)
    debuffed_st = apply_relic_debuffs_to_profile(base_st, agg)
    assert debuffed_st.enemies.max_atk < base_st.enemies.max_atk * 0.85
    assert debuffed_st.danger_level == base_st.danger_level


def test_roguelike_draft_copilot_recruit_promote_and_relic_impact(tmp_path: Path) -> None:
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.roguelike.roguelike_copilot import DraftSquadMember, RoguelikeDraftCopilot
    from src.ml.squad_transformer import SimplexModelManager

    repo = StageRepository()
    engine = LoadoutSimilarityEngine.from_artifacts()
    # Isolate from committed records/simplex_transformer.pt so test is deterministic across retrains
    copilot = RoguelikeDraftCopilot(
        engine,
        repo,
        model_manager=SimplexModelManager(model_path=tmp_path / "simplex_prior.pt"),
    )

    # Pick well-known operators by name (사리아 = TANK 6★, 머틀 = PIONEER 4★, 실버애쉬 = WARRIOR 6★)
    by_name = {op.name: cid for cid, op in copilot._op_by_char.items()}
    saria_id = by_name.get("사리아")
    myrtle_id = by_name.get("머틀")
    sa_id = by_name.get("실버애쉬")
    assert saria_id is not None and myrtle_id is not None and sa_id is not None

    base_squad = [
        DraftSquadMember(char_id=saria_id, skill_slot=1, phase=1),
        DraftSquadMember(char_id=myrtle_id, skill_slot=1, phase=1),
        DraftSquadMember(char_id=sa_id, skill_slot=2, phase=1),
    ]

    # Run draft copilot on IS5 1st Boss (ro4_b_1) with Hope=6 and ALL ticket
    res_plain = copilot.recommend_draft_picks(
        topic_id="rogue_4",
        target_stage_ids=["ro4_b_1"],
        ticket_professions=["ALL"],
        current_squad=base_squad,
        hope=6,
        grade=0,
        relic_ids=[],
        top_k=15,
    )
    assert res_plain.picks
    assert all(p.hope_cost <= 6 for p in res_plain.picks)

    # With WARRIOR ticket and Hope=3, 실버애쉬 (E1 -> E2 unlocking S3 진은참, Hope=3) must rank as a PROMOTE pick
    res_guard = copilot.recommend_draft_picks(
        topic_id="rogue_4",
        target_stage_ids=["ro4_b_1"],
        ticket_professions=["WARRIOR"],
        current_squad=base_squad,
        hope=3,
        grade=0,
        top_k=15,
    )
    assert any(p.action == "PROMOTE" and p.char_id == sa_id and p.target_phase == 2 for p in res_guard.picks)
    assert all(p.profession == "WARRIOR" and p.hope_cost <= 3 for p in res_guard.picks)

    # Adding strong combat relics (예봉 분대 + 황금 술의 성배 @ 50 ingots + 대모의 증표) improves baseline clear probability
    res_buffed = copilot.recommend_draft_picks(
        topic_id="rogue_4",
        target_stage_ids=["ro4_b_1"],
        ticket_professions=["SNIPER"],
        current_squad=base_squad,
        hope=6,
        grade=0,
        relic_ids=["rogue_4_band_6", "rogue_4_band_10", "rogue_4_relic_legacy_61", "rogue_4_relic_legacy_146"],
        ingots=50,
        top_k=10,
    )
    assert res_buffed.baseline_clear_prob > res_plain.baseline_clear_prob
    # Direct-E2 squad buff (원거리 전술 분대) recruits 4~6★ Snipers directly at E2
    high_star_snipers = [p for p in res_buffed.picks if p.action == "RECRUIT" and p.rarity >= 4]
    assert high_star_snipers and all(p.target_phase == 2 for p in high_star_snipers)


def test_tile_like_gimmick_devices_parsed() -> None:
    # Verify StageMapLayout parses Originium Altars on H7-1 (`hard_07-01`) + official Korean trap catalog
    repo = StageRepository()
    trap_info = repo.get_trap_info()
    assert trap_info.get("trap_011_ore", ("", ""))[0] == "오리지늄 제단"
    assert trap_info.get("trap_014_tower", ("", ""))[0] == "L-44 '축음기'"

    lay = repo.load_stage_layout("hard_07-01")
    ores = [d for d in lay.devices if d.device_id == "trap_011_ore" and not d.hidden]
    assert len(ores) >= 2
    assert all(0 <= d.row < lay.rows and 0 <= d.col < lay.cols for d in ores)
