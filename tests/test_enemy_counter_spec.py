"""Regression tests for operator counter-spec axes, stealth/silence fixes, and enemy Lift attribution."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.config import ARTIFACTS_DIR
from src.ml.clear_records import ClearRecord, ClearSquadMember
from src.ml.enemy_counter_spec import (
    COUNTER_SPEC_AXES,
    COUNTER_SPEC_DIM,
    ENEMY_GIMMICK_AXES,
    ENEMY_GIMMICK_DIM,
    analyze_enemy_counter_specs,
    extract_enemy_gimmick_vector,
    extract_operator_counter_spec,
)
from src.operators.loadout import (
    LoadoutSimilarityEngine,
    text_has_self_stealth,
    text_has_silence,
    text_has_status_resist,
    text_has_stealth_reveal,
)
from src.sim.stage import StageEnemyEntry, StageEnemySummary, StageProfile, StageTileSummary


def test_stealth_reveal_and_self_stealth_are_properly_separated() -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)

    # True stealth revealers
    _, sv_s3 = engine.resolve_loadout("실버애쉬", skill_slot=3)
    _, ines_s2 = engine.resolve_loadout("이네스", skill_slot=2)
    _, elys_s2 = engine.resolve_loadout("엘리시움", skill_slot=2)
    _, horn_s1 = engine.resolve_loadout("혼", skill_slot=1)
    assert sv_s3.features["cap_stealth_reveal"] == 1.0
    assert sv_s3.features["cap_self_stealth"] == 0.0
    assert elys_s2.features["cap_stealth_reveal"] == 1.0
    assert horn_s1.features["cap_stealth_reveal"] == 1.0
    # Ines S2 has BOTH enemy stealth reveal (talent) AND self stealth (S2)
    assert ines_s2.features["cap_stealth_reveal"] == 1.0
    assert ines_s2.features["cap_self_stealth"] == 1.0

    # Pure self-stealth / camouflage operators MUST NOT be tagged as stealth revealers
    for name, slot in (("파이어워치", 1), ("에이프릴", 2), ("위셔델", 3)):
        _, lo = engine.resolve_loadout(name, skill_slot=slot)
        assert lo.features["cap_stealth_reveal"] == 0.0, f"{name}#S{slot} falsely tagged as stealth reveal"
        assert lo.features["cap_self_stealth"] == 1.0, f"{name}#S{slot} missing self stealth"


def test_new_operator_counter_axes_on_iconic_loadouts() -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)

    # Silence (including Jaye S1 & Waai Fu S2 whose phrasing has particle/duration between words)
    for name, slot in (("라플란드", 2), ("제이", 1), ("와이후", 2)):
        _, lo = engine.resolve_loadout(name, skill_slot=slot)
        assert lo.features["cap_silence"] == 1.0, f"{name}#S{slot} should have cap_silence=1.0"

    # Status resistance / cleanse (Therapist medic)
    _, lumen_s3 = engine.resolve_loadout("루멘", skill_slot=3)
    assert lumen_s3.features["cap_status_resist"] == 1.0

    # Immortal / RES ignore (Surtr S3) & Shield (Mudrock S2) & Immortal (Specter S2)
    _, surtr_s3 = engine.resolve_loadout("수르트", skill_slot=3)
    assert surtr_s3.features["cap_immortal"] == 1.0
    assert surtr_s3.features["enemy_res_ignore"] == 1.0

    _, specter_s2 = engine.resolve_loadout("스펙터", skill_slot=2)
    assert specter_s2.features["cap_immortal"] == 1.0

    _, mudrock_s2 = engine.resolve_loadout("머드락", skill_slot=2)
    assert mudrock_s2.features["cap_shield"] == 1.0

    # Multi-hit hits_per_sec (Exusiai S3 > slow sniper)
    _, exu_s3 = engine.resolve_loadout("엑시아", skill_slot=3)
    assert exu_s3.features["hits_per_sec"] >= 3.0


def test_text_helpers_multilingual_edge_cases() -> None:
    assert text_has_stealth_reveal("공격 범위 내 적의 은신 효과 무효화")
    assert not text_has_stealth_reveal("스킬 지속 시간 동안 은신 효과 획득")
    assert text_has_self_stealth("스킬 지속 시간 동안 위장 획득")
    assert not text_has_self_stealth("공격 범위 내 적의 은신 효과 무효화")
    assert text_has_silence("목표의 특수 능력을 2초간 무효화")
    assert text_has_status_resist("치료 목표가 4초간 저항")
    assert not text_has_status_resist("마법 저항 +20")


def test_counter_spec_and_enemy_gimmick_vector_shapes_and_bounds() -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    for lo in engine.bundle.loadouts[:50]:
        v = extract_operator_counter_spec(lo)
        assert v.shape == (COUNTER_SPEC_DIM,)
        assert len(COUNTER_SPEC_AXES) == COUNTER_SPEC_DIM
        assert np.all(np.isfinite(v))
        assert float(v.min()) >= 0.0
        assert float(v.max()) <= 1.0 + 1e-6

    ent = StageEnemyEntry(
        enemy_id="enemy_test_gimmick",
        name="테스트 기믹 보스",
        level_type="BOSS",
        max_hp=50000.0,
        atk=1200.0,
        defense=900.0,
        magic_resistance=50.0,
        is_stealth=True,
        has_silenceable_ability=True,
        takes_one_damage_per_hit=True,
        has_phase_revive=True,
        cold_duration=4.0,
        stun_immune=True,
    )
    ev = extract_enemy_gimmick_vector(ent)
    assert ev.shape == (ENEMY_GIMMICK_DIM,)
    assert len(ENEMY_GIMMICK_AXES) == ENEMY_GIMMICK_DIM
    assert np.all(np.isfinite(ev))
    assert ev[ENEMY_GIMMICK_AXES.index("is_stealth")] == 1.0
    assert ev[ENEMY_GIMMICK_AXES.index("has_silenceable")] == 1.0
    assert ev[ENEMY_GIMMICK_AXES.index("has_hit_count_or_shield")] == 1.0
    assert ev[ENEMY_GIMMICK_AXES.index("inflicts_cold_freeze")] == 1.0
    assert ev[ENEMY_GIMMICK_AXES.index("stun_immune")] == 1.0


def _make_dummy_stage(stage_id: str, entries: list[StageEnemyEntry]) -> StageProfile:
    tiles = StageTileSummary(
        rows=5,
        cols=8,
        total_tiles=40,
        melee_tiles=12,
        ranged_tiles=8,
        spawn_tiles=1,
        goal_tiles=1,
    )
    enemies = StageEnemySummary(total_enemies=10, entries=entries)
    return StageProfile(
        stage_id=stage_id,
        code=stage_id,
        name=stage_id,
        level_id=stage_id,
        tiles=tiles,
        enemies=enemies,
    )


def test_analyze_enemy_counter_specs_recovers_silence_and_stealth_axes() -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    cid_lap = engine.resolve_loadout("라플란드", skill_slot=2)[1].operator.char_id
    cid_jay = engine.resolve_loadout("제이", skill_slot=1)[1].operator.char_id
    cid_sv = engine.resolve_loadout("실버애쉬", skill_slot=3)[1].operator.char_id
    cid_ines = engine.resolve_loadout("이네스", skill_slot=2)[1].operator.char_id
    cid_base1 = engine.resolve_loadout("머틀", skill_slot=1)[1].operator.char_id
    cid_base2 = engine.resolve_loadout("사리아", skill_slot=1)[1].operator.char_id

    e_mob = StageEnemyEntry(enemy_id="e_mob", name="일반병", max_hp=2000.0)
    e_sil = StageEnemyEntry(enemy_id="e_sil", name="자폭거미", max_hp=3000.0, has_silenceable_ability=True)
    e_stl = StageEnemyEntry(enemy_id="e_stl", name="은신저격수", max_hp=4000.0, is_stealth=True)

    stage_profiles: dict[str, StageProfile] = {}
    records: list[ClearRecord] = []

    # 12 stages: 4 mob-only, 4 silence-enemy, 4 stealth-enemy
    for i in range(12):
        sid = f"syn_{i}"
        if i < 4:
            stage_profiles[sid] = _make_dummy_stage(sid, [e_mob])
            squad_cids = [cid_base1, cid_base2]
        elif i < 8:
            stage_profiles[sid] = _make_dummy_stage(sid, [e_mob, e_sil])
            squad_cids = [cid_base1, cid_base2, cid_lap, cid_jay]
        else:
            stage_profiles[sid] = _make_dummy_stage(sid, [e_mob, e_stl])
            squad_cids = [cid_base1, cid_base2, cid_sv, cid_ines]
        records.append(
            ClearRecord(
                record_id=f"r_{i}",
                stage_id=sid,
                stage_code=sid,
                cleared=True,
                squad=[ClearSquadMember(char_id=c, skill_slot=1) for c in squad_cids],
            )
        )

    report = analyze_enemy_counter_specs(
        records,
        loadout_engine=engine,
        stage_profiles=stage_profiles,
        min_enemy_stages=3,
        min_op_stages=3,
        ridge_lambda=2.0,
        top_k_ops=3,
    )
    by_eid = {p.enemy_id: p for p in report.profiles}
    assert "e_sil" in by_eid and "e_stl" in by_eid

    sil_ops = {m.char_id for m in by_eid["e_sil"].top_counter_ops[:2]}
    assert sil_ops == {cid_lap, cid_jay}
    sil_axes = [ax for ax, _ in by_eid["e_sil"].top_spec_axes]
    assert "침묵(특수능력 무효화)" in sil_axes

    stl_ops = {m.char_id for m in by_eid["e_stl"].top_counter_ops[:2]}
    assert stl_ops == {cid_sv, cid_ines}
    stl_axes = [ax for ax, _ in by_eid["e_stl"].top_spec_axes]
    assert "은신 감지" in stl_axes
