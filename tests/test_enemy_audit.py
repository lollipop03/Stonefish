from __future__ import annotations

import pytest

from src.sim.enemy_audit import audit_all_enemies
from src.sim.stage import StageRepository, _resolve_stage_enemy_entry


def test_global_enemy_audit_zero_critical_errors() -> None:
    """CI gate: ZERO critical enemy parser misinterpretations across all 2,000+ enemy database entries."""
    repo = StageRepository()
    report = audit_all_enemies(repo)
    assert report.total_checked >= 1500
    assert not report.errors, "Critical enemy parser errors found:\n" + "\n".join(
        f"  [{e.code}] {e.enemy_id} {e.enemy_name} ({e.level_type}): {e.message}"
        for e in report.errors
    )


def test_fixed_enemy_parser_regressions() -> None:
    """Verify specific iconic enemy fixes (arts false-pos, counter CC hit_count, self-drain aura, Pompey 4-target, Patriot)."""
    repo = StageRepository()
    repo.load_stage("1-7")
    edb = repo._enemy_db
    hb_en = repo._enemy_handbook.get("enemyData") or {}
    hb_races = repo._enemy_handbook.get("raceData") or {}

    def _e(eid: str):
        return _resolve_stage_enemy_entry(eid, 1, 0, None, edb, hb_en, hb_races)

    # 1) Physical enemies with incoming-Arts-resistance text must stay PHYSICAL (deals_arts=False)!
    for eid in ("enemy_10007_trspsb", "enemy_10019_sgmum"):
        if eid in edb:
            ent = _e(eid)
            assert ent.deals_arts is False, eid

    # 2) Counter-based CC ("2회 공격 후, 다음 공격 시 기절/냉기") must NOT double basic hit_count!
    for eid in ("enemy_1045_hammer", "enemy_1045_hammer_2", "enemy_1047_sagent", "enemy_1068_snmage"):
        if eid in edb:
            ent = _e(eid)
            assert ent.hit_count == 1, f"{eid} ({ent.name}) got hit_count={ent.hit_count}"

    # Authentic multi-hit enemy keeps hit_count >= 2
    if "enemy_1580_mnchrn" in edb:
        assert _e("enemy_1580_mnchrn").hit_count == 3

    # 3) Self-draining Musbeast Supply Carrier must NOT emit a 5000 DPS ally-killing aura!
    for eid in ("enemy_4005_musqrl", "enemy_4005_musqrl_2"):
        if eid in edb:
            assert _e(eid).aura_dps == 0.0, eid

    # 4) Normal non-resurrecting mobs must NOT get boss 2-phase revive
    for eid in ("enemy_1303_mhshep", "enemy_10021_vtcar"):
        if eid in edb:
            assert _e(eid).has_phase_revive is False, eid

    # 5) Pompey ("동시에 4개의 목표 공격") gets multi_target_count == 4
    if "enemy_1050_lslime" in edb:
        assert _e("enemy_1050_lslime").multi_target_count == 4

    # 6) Patriot retains authentic 4-hit Phase 1, revive, and ~125 True burning aura
    if "enemy_1506_patrt" in edb:
        pat = _e("enemy_1506_patrt")
        assert pat.has_phase_revive is True
        assert pat.deals_true_damage is True
        assert pat.phase1_hit_count == 4
        assert 100.0 <= pat.aura_dps <= 160.0

    # 7) Self/incoming true-damage phrasing must NOT turn physical/prop enemies into true-damage attackers
    for eid in ("enemy_10163_mnctur", "enemy_1204_msfhu", "enemy_6022_m2cnt"):
        if eid in edb:
            assert _e(eid).deals_true_damage is False, eid
