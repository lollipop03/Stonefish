"""Integrity and regression tests for gamedata lock, parsing, vectorization, and similarity."""

from __future__ import annotations

import re


import numpy as np
import pytest
from pydantic import ValidationError

from src.combat import (
    calculate_hit_damage,
    effective_attack_interval,
    evaluate_against_enemy,
    evaluate_loadout_cycle,
    evaluate_operator_with_skill,
)
from src.config import ARTIFACTS_DIR, LOADOUT_GROUPS, LOCK_FILE, STAT_GROUPS
from src.loadout import LoadoutSimilarityEngine
from src.models import OperatorStats
from src.parser import is_playable_operator, parse_operators_from_tables, parse_rarity
from src.sync import load_lock
from src.vectorizer import load_artifacts, vectorize_operators

SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")

def _op_map() -> dict[str, OperatorStats]:
    bundle, _ = load_artifacts(ARTIFACTS_DIR)
    by_key: dict[str, OperatorStats] = {}
    for op in bundle.operators:
        by_key[op.char_id] = op
        by_key.setdefault(op.name, op)
    return by_key


def _sample_raw_operator(
    char_id: str = "char_999_test",
    *,
    name: str = "테스트오퍼",
    appellation: str = "TestOp",
    rarity: object = "TIER_6",
    profession: str = "WARRIOR",
    sub_profession_id: str = "lord",
    position: str = "MELEE",
    max_hp: int = 2500,
    atk: int = 750,
    defense: int = 400,
    magic_resistance: float = 10.0,
    cost: int = 20,
    block_cnt: int = 2,
    attack_speed: float = 100.0,
    base_attack_time: float = 1.3,
    respawn_time: int = 70,
    is_not_obtainable: bool = False,
) -> dict:
    return {
        "name": name,
        "appellation": appellation,
        "rarity": rarity,
        "profession": profession,
        "subProfessionId": sub_profession_id,
        "position": position,
        "isNotObtainable": is_not_obtainable,
        "tagList": ["딜러"],
        "phases": [
            {
                "rangeId": "3-1",
                "maxLevel": 90,
                "attributesKeyFrames": [
                    {
                        "level": 90,
                        "data": {
                            "maxHp": max_hp,
                            "atk": atk,
                            "def": defense,
                            "magicResistance": magic_resistance,
                            "cost": cost,
                            "blockCnt": block_cnt,
                            "attackSpeed": attack_speed,
                            "baseAttackTime": base_attack_time,
                            "respawnTime": respawn_time,
                        },
                    }
                ],
            }
        ],
        "favorKeyFrames": [
            {"level": 50, "data": {"maxHp": 0, "atk": 60, "def": 30, "magicResistance": 0.0}}
        ],
    }


class TestSchemaAndParserUnit:
    def test_parse_rarity_supports_tier_strings_and_legacy_ints(self) -> None:
        assert parse_rarity("TIER_1") == 1
        assert parse_rarity("TIER_6") == 6
        assert parse_rarity(0) == 1
        assert parse_rarity(5) == 6
        with pytest.raises(ValueError):
            parse_rarity("INVALID")

    def test_filters_out_tokens_traps_and_unobtainable_entries(self) -> None:
        assert not is_playable_operator("token_10001_kalts_mon3tr", _sample_raw_operator())
        assert not is_playable_operator("trap_001_crate", _sample_raw_operator())
        assert not is_playable_operator(
            "char_998_npc", _sample_raw_operator(is_not_obtainable=True)
        )
        assert not is_playable_operator(
            "char_997_tok", _sample_raw_operator(profession="TOKEN")
        )
        assert is_playable_operator("char_999_test", _sample_raw_operator())

    def test_pydantic_rejects_corrupt_upstream_stats(self) -> None:
        bad_table = {
            "char_999_bad": _sample_raw_operator(max_hp=-10, base_attack_time=0.0)
        }
        with pytest.raises(ValidationError):
            parse_operators_from_tables(bad_table)

    def test_vectorizer_handles_zero_variance_features_without_nans(self) -> None:
        table = {
            "char_001_a": _sample_raw_operator(
                "char_001_a", name="오퍼A", appellation="OpA", atk=800, max_hp=2600
            ),
            "char_002_b": _sample_raw_operator(
                "char_002_b",
                name="오퍼B",
                appellation="OpB",
                profession="CASTER",
                sub_profession_id="corecaster",
                position="RANGED",
                atk=650,
                max_hp=1500,
                defense=120,
                magic_resistance=20.0,
                block_cnt=1,
            ),
        }
        ops = parse_operators_from_tables(
            table,
            range_table={"3-1": {"grids": [{"row": 0, "col": 0}, {"row": 0, "col": 1}]}},
        )
        bundle = vectorize_operators(ops)

        assert np.all(np.isfinite(bundle.vectors_full))
        assert np.all(np.isfinite(bundle.vectors_stats_only))
        # Every vector row should have unit L2 norm
        norms_full = np.linalg.norm(bundle.vectors_full, axis=1)
        norms_stats = np.linalg.norm(bundle.vectors_stats_only, axis=1)
        assert np.allclose(norms_full, 1.0, atol=1e-6)
        assert np.allclose(norms_stats, 1.0, atol=1e-6)


class TestLockAndArtifactIntegrity:
    def test_lockfile_is_well_formed(self) -> None:
        lock = load_lock(LOCK_FILE)
        assert lock["repo"] == "ArknightsAssets/ArknightsGamedata"
        assert lock["server"] in ("kr", "cn", "en", "jp", "tw")
        assert SHA_PATTERN.match(lock["commit_sha"]), "commit_sha must be a 40-char git SHA"
        assert len(lock["files"]) >= 8
        for rel_path in lock["files"]:
            assert rel_path.startswith(f"{lock['server']}/gamedata/")
            assert rel_path in lock["file_hashes"]
        joined = " ".join(lock["files"])
        assert "stage_table.json" in joined
        assert "zone_table.json" in joined
        assert "enemy_handbook_table.json" in joined
        assert "enemy_database.json" in joined

    def test_artifacts_match_lockfile_and_pass_integrity_checks(self) -> None:
        lock = load_lock(LOCK_FILE)
        bundle, metadata = load_artifacts(ARTIFACTS_DIR)

        assert metadata.commit_sha == lock["commit_sha"]
        assert metadata.server == lock["server"]
        assert metadata.operator_count == len(bundle.operators)
        assert metadata.operator_count >= 300, "Expected at least 300 playable operators"
        assert len(set(bundle.char_ids)) == len(bundle.char_ids), "Duplicate char_id found"

        # Validate vector array shapes and numerical health
        n = len(bundle.operators)
        pure_stat_dims = sum(
            len(metadata.stat_groups[g]) for g in ("offense", "survivability", "utility")
        )
        assert bundle.vectors_full.shape == (n, metadata.total_dimensions)
        assert bundle.vectors_stats_only.shape == (n, pure_stat_dims)
        assert np.all(np.isfinite(bundle.vectors_full))
        assert np.all(np.isfinite(bundle.vectors_stats_only))
        assert np.allclose(np.linalg.norm(bundle.vectors_full, axis=1), 1.0, atol=1e-5)
        assert np.allclose(
            np.linalg.norm(bundle.vectors_stats_only, axis=1), 1.0, atol=1e-5
        )

        # Every tactical sub-vector group must be finite and unit-normalized
        for g_name in ("offense", "survivability", "utility", "kit", "role"):
            g_mat = bundle.group_vectors[g_name]
            assert g_mat.shape[0] == n
            assert np.all(np.isfinite(g_mat))
            assert np.allclose(np.linalg.norm(g_mat, axis=1), 1.0, atol=1e-5)

        # Every operator record must re-validate cleanly against OperatorStats
        for op in bundle.operators:
            assert isinstance(op, OperatorStats)
            assert op.effective_hp > 0
            assert op.base_attack_time > 0
            assert 1 <= op.rarity <= 6


class TestVerifiedCombatRules:
    def test_physical_and_arts_mitigation_with_5pct_floor_before_fragile(self) -> None:
        # Physical: ATK 1000 vs DEF 400 -> 600; with 40% Fragile -> 840
        assert calculate_hit_damage(1000, "PHYSICAL", enemy_def=400) == pytest.approx(600.0)
        assert calculate_hit_damage(
            1000, "PHYSICAL", enemy_def=400, fragile_pct=0.40
        ) == pytest.approx(840.0)

        # Physical scratch floor (5% = 50) applies BEFORE Fragile (+40% -> 70)
        assert calculate_hit_damage(1000, "PHYSICAL", enemy_def=2000) == pytest.approx(50.0)
        assert calculate_hit_damage(
            1000, "PHYSICAL", enemy_def=2000, fragile_pct=0.40
        ) == pytest.approx(70.0)

        # Arts: proportional reduction regardless of ATK scale; 5% floor at RES >= 95
        assert calculate_hit_damage(1000, "ARTS", enemy_res=30) == pytest.approx(700.0)
        assert calculate_hit_damage(1000, "ARTS", enemy_res=98) == pytest.approx(50.0)
        assert calculate_hit_damage(
            1000, "ARTS", enemy_res=98, fragile_pct=0.50
        ) == pytest.approx(75.0)

    def test_true_and_elemental_damage_fragile_rules(self) -> None:
        # Rule 1: True damage bypasses DEF/RES/mitigation, but IS amplified by general Fragile
        assert calculate_hit_damage(
            1000,
            "TRUE",
            enemy_def=2000,
            enemy_res=90,
            dmg_reduction_pct=0.50,
            fragile_pct=0.40,
            elemental_fragile_pct=0.50,
        ) == pytest.approx(1400.0)

        # Rule 2: Elemental damage ignores DEF/RES/general Fragile; ONLY Elemental Fragility amplifies it
        assert calculate_hit_damage(
            1000,
            "ELEMENTAL",
            enemy_def=2000,
            enemy_res=90,
            fragile_pct=0.40,
            elemental_fragile_pct=0.0,
        ) == pytest.approx(1000.0)
        assert calculate_hit_damage(
            1000,
            "ELEMENTAL",
            enemy_def=2000,
            enemy_res=90,
            fragile_pct=0.40,
            elemental_fragile_pct=0.30,
        ) == pytest.approx(1300.0)

    def test_30fps_interval_and_real_operator_classification(self) -> None:
        assert effective_attack_interval(1.0, attack_speed=100.0) == pytest.approx(1.0)

        ops = _op_map()
        surtr = ops["수르트"]
        exu = ops["엑시아"]
        ng = ops["나이팅게일"]
        ethan = ops["에단"]

        assert surtr.basic_damage_type == "ARTS"
        assert exu.basic_damage_type == "PHYSICAL"
        assert ng.basic_damage_type == "HEAL"
        assert ethan.taunt_level == -1

        # Against user-supplied enemy DEF 500 / RES 30 in the live combat calculator,
        # Arts Surtr retains 70% while fast-hit Physical Exusiai drops sharply
        ev_surtr_zero = evaluate_against_enemy(
            atk=surtr.effective_atk,
            base_attack_time=surtr.base_attack_time,
            attack_speed=surtr.attack_speed,
            damage_type=surtr.basic_damage_type,
        )
        ev_surtr_mid = evaluate_against_enemy(
            atk=surtr.effective_atk,
            base_attack_time=surtr.base_attack_time,
            attack_speed=surtr.attack_speed,
            damage_type=surtr.basic_damage_type,
            enemy_def=500.0,
            enemy_res=30.0,
        )
        ev_exu_zero = evaluate_against_enemy(
            atk=exu.effective_atk,
            base_attack_time=exu.base_attack_time,
            attack_speed=exu.attack_speed,
            damage_type=exu.basic_damage_type,
        )
        ev_exu_mid = evaluate_against_enemy(
            atk=exu.effective_atk,
            base_attack_time=exu.base_attack_time,
            attack_speed=exu.attack_speed,
            damage_type=exu.basic_damage_type,
            enemy_def=500.0,
            enemy_res=30.0,
        )
        assert (ev_surtr_mid.dps / ev_surtr_zero.dps) == pytest.approx(0.70, abs=1e-2)
        assert (ev_exu_mid.dps / ev_exu_zero.dps) < (ev_surtr_mid.dps / ev_surtr_zero.dps)

        # Static vector configs must contain zero enemy-assumed features (no EHP or fixed DEF/RES)
        all_static_feats = [
            f for g in STAT_GROUPS.values() for f in g
        ] + [f for g in LOADOUT_GROUPS.values() for f in g]
        for feat in all_static_feats:
            assert "ehp" not in feat.lower()
            assert not feat.endswith("_mid")
            assert not feat.endswith("_high")

    def test_skill_activation_modifiers_and_active_dps_on_iconic_operators(self) -> None:
        ops = _op_map()
        svrash = ops["char_172_svrash"]
        surtr = ops["char_350_surtr"]
        exu = ops["char_103_angel"]
        thorns = ops["char_293_thorns"]
        ifrit = ops["char_134_ifrit"]

        # SilverAsh S3: ATK +200%, DEF -70%, 6 targets, 16-tile range
        ev_sa = evaluate_operator_with_skill(svrash, skill_slot=3, enemy_def=500, enemy_res=30)
        assert ev_sa.active_atk == pytest.approx(svrash.effective_atk * 3.0, abs=1.0)
        assert ev_sa.active_def == pytest.approx(svrash.effective_def * 0.3, abs=1.0)
        assert ev_sa.max_targets == 6
        assert ev_sa.active_range_tiles == 16
        assert ev_sa.multi_target_dps == pytest.approx(ev_sa.single_target_dps * 6.0, abs=1.0)

        # Surtr S3: ATK +330%, HP +5000 flat, 4 targets, Arts
        ev_surtr = evaluate_operator_with_skill(surtr, skill_slot=3, enemy_def=500, enemy_res=30)
        assert ev_surtr.damage_type == "ARTS"
        assert ev_surtr.active_hp == pytest.approx(surtr.effective_hp + 5000.0, abs=1.0)
        assert ev_surtr.active_atk == pytest.approx(surtr.effective_atk * 4.3, abs=1.0)
        assert ev_surtr.max_targets == 4

        # Exusiai S3: 5 hits per attack, 1.1x scale, BAT -0.11
        ev_exu = evaluate_operator_with_skill(exu, skill_slot=3, enemy_def=0, enemy_res=0)
        assert ev_exu.hit_count == 5
        assert ev_exu.active_atk_per_hit == pytest.approx(exu.effective_atk * 1.1, abs=1.0)
        assert ev_exu.active_bat == pytest.approx(exu.base_attack_time - 0.11, abs=1e-3)

        # Thorns S3: upgraded 2nd activation ([b].atk=+120%, [b].attack_speed=+50)
        ev_thorns = evaluate_operator_with_skill(thorns, skill_slot=3, enemy_def=500, enemy_res=30)
        assert ev_thorns.active_atk == pytest.approx(thorns.effective_atk * 2.2, abs=1.0)
        assert ev_thorns.active_aspd == pytest.approx(150.0, abs=0.5)

        # Ifrit S2: def=-300 must be parsed as enemy DEF shred, NOT self DEF penalty
        ifrit_s2 = next(s for s in ifrit.skills if s.slot == 2)
        assert ifrit_s2.modifiers.enemy_def_shred_flat == pytest.approx(300.0, abs=1.0)
        assert ifrit_s2.modifiers.def_flat == 0.0
        assert ifrit_s2.modifiers.def_pct == 0.0


class TestLoadoutVectors:
    def test_loadout_bundle_integrity_and_s2_vs_s3_separation(self) -> None:
        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        n_lo = len(engine.bundle.loadouts)
        assert n_lo >= 850, "Expected ~900+ (operator x skill) loadouts"

        for g_name in ("offense", "survivability", "utility", "skill", "role"):
            mat = engine.bundle.group_vectors[g_name]
            assert mat.shape[0] == n_lo
            assert np.all(np.isfinite(mat))
            assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-5)

        # SilverAsh S2 (solo tank/self-heal) vs S3 (6-target AoE burst) have distinct vectors
        _, sa_s2 = engine.resolve_loadout("실버애쉬", skill_slot=2)
        _, sa_s3 = engine.resolve_loadout("실버애쉬", skill_slot=3)
        assert sa_s2.features["cap_self_heal"] == 1.0
        assert sa_s2.features["active_def"] > sa_s2.operator.effective_def
        assert sa_s3.features["cap_self_heal"] == 0.0
        assert sa_s3.features["active_def"] < sa_s3.operator.effective_def
        assert sa_s3.features["max_targets"] == 6.0

        comp = engine.compare("실버애쉬 S2", "실버애쉬 S3")
        assert comp.group_similarities["skill"] < 0.70

        # Exact weighted-average decomposition invariant on loadout vectors
        gw = engine.bundle.group_weights
        all_g = ("offense", "survivability", "utility", "skill", "role")
        expected_full = sum(gw[g] * comp.group_similarities[g] for g in all_g) / sum(
            gw[g] for g in all_g
        )
        assert comp.cosine_similarity_full == pytest.approx(expected_full, abs=1e-5)

        # exclude_same_operator=True guarantees no other SilverAsh skills in Top-K
        _, s2_matches = engine.find_similar("실버애쉬", skill_slot=2, top_k=5, exclude_same_operator=True)
        _, s3_matches = engine.find_similar("실버애쉬", skill_slot=3, top_k=5, exclude_same_operator=True)
        assert all(m.loadout.operator.char_id != "char_172_svrash" for m in s2_matches)
        assert all(m.loadout.operator.char_id != "char_172_svrash" for m in s3_matches)
        assert [m.loadout.loadout_id for m in s2_matches] != [
            m.loadout.loadout_id for m in s3_matches
        ]

    def test_off_skill_separation_and_all_five_skill_cycle_archetypes(self) -> None:
        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)

        # 1. Liberator Guard (Mlynar S3): off-skill 0 DPS & 0 block, on-skill 3 block & +400% trait ramp
        _, mlynar_s3 = engine.resolve_loadout("무에나", skill_slot=3)
        c_ml = mlynar_s3.cycle
        assert c_ml.archetype == "TIMED"
        assert c_ml.active.damage_type == "PHYSICAL"
        assert c_ml.inactive.can_attack is False
        assert c_ml.inactive.inactive_single_dps == 0.0
        assert c_ml.inactive.inactive_block == 0
        assert c_ml.active.active_block == 3
        assert c_ml.active.active_atk == pytest.approx(mlynar_s3.operator.effective_atk * 5.0, abs=2.0)
        assert c_ml.first_cast_sec == pytest.approx(22.0, abs=0.1)
        assert c_ml.cycle_sec == pytest.approx(70.0, abs=0.1)
        assert c_ml.uptime == pytest.approx(28.0 / 70.0, abs=1e-3)
        assert c_ml.skill_dps_dependency == pytest.approx(1.0, abs=1e-3)
        assert mlynar_s3.features["off_skill_disabled"] == 1.0

        # 2. Phalanx Caster (Carnelian S3): off-skill 0 DPS, +200% DEF & +20 RES; on-skill AoE
        _, carn_s3 = engine.resolve_loadout("카넬리안", skill_slot=3)
        c_ca = carn_s3.cycle
        assert c_ca.inactive.can_attack is False
        assert c_ca.inactive.inactive_single_dps == 0.0
        assert c_ca.inactive.inactive_def == pytest.approx(carn_s3.operator.effective_def * 3.0, abs=1.0)
        assert c_ca.inactive.inactive_res == pytest.approx(carn_s3.operator.effective_magic_resistance + 20.0, abs=0.5)
        assert c_ca.active.max_targets >= 6
        assert c_ca.skill_dps_dependency == pytest.approx(1.0, abs=1e-3)

        # 3. Flagbearer (Myrtle S1): off-skill block 1 -> on-skill block 0 & stops attacking
        _, myrtle_s1 = engine.resolve_loadout("머틀", skill_slot=1)
        assert myrtle_s1.cycle.inactive.inactive_block == 1
        assert myrtle_s1.cycle.active.active_block == 0
        assert myrtle_s1.cycle.active.stops_attacking is True

        # 4. Power-Strike (SilverAsh S1 & Exusiai S1): exact attack-SP cycle & sustained DPS lift
        _, sa_s1 = engine.resolve_loadout("실버애쉬", skill_slot=1)
        c_sa1 = sa_s1.cycle
        assert c_sa1.archetype == "POWER_STRIKE"
        assert sa_s1.features["is_power_strike"] == 1.0
        assert c_sa1.uptime == pytest.approx(1.0 / 3.0, abs=1e-3)
        assert c_sa1.cycle_sec == pytest.approx(3.0 * c_sa1.inactive.inactive_interval, abs=0.05)
        assert c_sa1.cycle_single_dps > c_sa1.inactive.inactive_single_dps * 1.5
        assert 0.50 < c_sa1.skill_dps_dependency < 0.70

        _, exu_s1 = engine.resolve_loadout("엑시아", skill_slot=1)
        c_ex1 = exu_s1.cycle
        assert c_ex1.archetype == "POWER_STRIKE"
        assert c_ex1.uptime == pytest.approx(1.0 / 5.0, abs=1e-3)
        assert c_ex1.cycle_single_dps > c_ex1.inactive.inactive_single_dps * 1.5

        # 5. Ammo skills (Ch'en Alter S3 & Wis'adel S3): finite duration = ammo * interval, NOT infinite
        _, chalter_s3 = engine.resolve_loadout("첸 더 홀룽데이", skill_slot=3)
        assert chalter_s3.cycle.archetype == "AMMO"
        assert chalter_s3.skill is not None and chalter_s3.skill.ammo_count == 32
        assert chalter_s3.features["is_infinite"] == 0.0
        assert 0.40 < chalter_s3.cycle.uptime < 0.75

        _, wis_s3 = engine.resolve_loadout("위셔델", skill_slot=3)
        assert wis_s3.cycle.archetype == "AMMO"
        assert wis_s3.skill is not None and wis_s3.skill.ammo_count == 6
        assert wis_s3.cycle.active.active_atk_per_hit > wis_s3.cycle.active.active_atk * 2.0

        # 6. Toggle / Infinite stance (SilverAsh S2 & Mountain S2): INFINITE, uptime 1.0
        _, sa_s2 = engine.resolve_loadout("실버애쉬", skill_slot=2)
        assert sa_s2.cycle.archetype == "INFINITE"
        assert sa_s2.cycle.uptime == pytest.approx(1.0)
        assert sa_s2.cycle.first_cast_sec == pytest.approx(5.0)

        # Live enemy-aware evaluate_loadout_cycle reflects DEF on both inactive and power-strike hits
        sa_s1_def = evaluate_loadout_cycle(sa_s1.operator, skill_slot=1, enemy_def=500.0)
        assert sa_s1_def.cycle_single_dps < c_sa1.cycle_single_dps

    def test_subprofession_innate_traits_multi_hit_aoe_sustain_and_constraints(self) -> None:
        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)

        # Swordmaster (Ch'en): 2-hit basic attack (independent DEF subtraction on each hit)
        _, chen_s1 = engine.resolve_loadout("첸", skill_slot=1)
        assert chen_s1.cycle.inactive.inactive_hit_count == 2
        assert chen_s1.cycle.inactive.inactive_attack_damage == pytest.approx(
            chen_s1.operator.effective_atk * 2.0, abs=1.0
        )

        # Flinger (Wis'adel): 100% primary + 50% aftershock (2 hits), ground-only AoE
        _, wis_s1 = engine.resolve_loadout("위셔델", skill_slot=1)
        assert wis_s1.cycle.inactive.inactive_hit_count == 2
        assert wis_s1.cycle.inactive.inactive_attack_damage == pytest.approx(
            wis_s1.operator.effective_atk * 1.5, abs=1.0
        )
        assert wis_s1.features["ground_only_attack"] == 1.0
        assert wis_s1.cycle.inactive.inactive_max_targets == 3

        # Mech-Accord Caster (Goldenglow S3): body stops, 3 drones attack map-wide (NOT 0 DPS!)
        _, gg_s3 = engine.resolve_loadout("골든글로우", skill_slot=3)
        assert gg_s3.cycle.active.stops_attacking is False
        assert gg_s3.cycle.active.hit_count == 3
        assert gg_s3.cycle.active.single_target_dps > 1500.0
        assert gg_s3.cycle.inactive.inactive_hit_count == 2  # body + 1 drone

        # Centurion (Blaze S2): 3-block cleave -> multi_target_dps = 3x single_target_dps
        _, blaze_s2 = engine.resolve_loadout("블레이즈", skill_slot=2)
        assert blaze_s2.cycle.active.max_targets == 3
        assert blaze_s2.cycle.active.multi_target_dps == pytest.approx(
            blaze_s2.cycle.active.single_target_dps * 3.0, abs=1.0
        )

        # Multi-target Medic (Nightingale S3): heals 3 allies simultaneously
        _, ng_s3 = engine.resolve_loadout("나이팅게일", skill_slot=3)
        assert ng_s3.cycle.inactive.inactive_max_targets == 3
        assert ng_s3.cycle.active.max_targets == 3
        assert ng_s3.cycle.active.multi_target_dps == pytest.approx(
            ng_s3.cycle.active.single_target_dps * 3.0, abs=1.0
        )

        # Chain Caster (Passenger): 4 bounces with -15% decay (factor ~3.1866)
        _, pass_s3 = engine.resolve_loadout("패신저", skill_slot=3)
        assert pass_s3.cycle.inactive.inactive_max_targets == 4
        assert pass_s3.cycle.inactive.inactive_multi_dps == pytest.approx(
            pass_s3.cycle.inactive.inactive_single_dps * (1 + 0.85 + 0.85**2 + 0.85**3),
            abs=2.0,
        )

        # Juggernaut / Musha / Stalker / Dollkeeper / Incantation Medic / Wander Medic / Duelist / Merchant
        _, mudrock_s2 = engine.resolve_loadout("머드락", skill_slot=2)
        assert mudrock_s2.features["cannot_be_healed"] == 1.0
        assert mudrock_s2.cycle.active.max_targets >= 3  # AoE "주변의 모든 지상 적"

        _, hellagur_s2 = engine.resolve_loadout("헬라그", skill_slot=2)
        assert hellagur_s2.features["cannot_be_healed"] == 1.0
        assert hellagur_s2.features["trait_self_hps"] > 50.0

        _, ascalon_s2 = engine.resolve_loadout("아스카론", skill_slot=2)
        assert ascalon_s2.features["trait_evasion"] == pytest.approx(0.5)
        assert ascalon_s2.cycle.inactive.inactive_max_targets >= 3

        _, spalter_s2 = engine.resolve_loadout("스펙터 디 언체인드", skill_slot=2)
        assert spalter_s2.features["has_substitute"] == 1.0

        _, reed_s2 = engine.resolve_loadout("리드 더 플레임 섀도우", skill_slot=2)
        assert reed_s2.features["hybrid_healer"] == 1.0
        assert reed_s2.features["cap_healing"] == 1.0

        _, eyja_med_s3 = engine.resolve_loadout("에이야퍄들라 더 크비트 아스카", skill_slot=3)
        assert eyja_med_s3.features["cap_elemental_heal"] == 1.0

        _, eunectes_s3 = engine.resolve_loadout("유넥티스", skill_slot=3)
        assert eunectes_s3.features["sp_requires_block"] == 1.0

        _, lee_s3 = engine.resolve_loadout("리", skill_slot=3)
        assert lee_s3.features["ongoing_dp_drain"] == pytest.approx(1.0)
        assert lee_s3.features["dp_refund_ratio"] == 0.0

        _, glady_s3 = engine.resolve_loadout("글래디아", skill_slot=3)
        assert glady_s3.features["high_ground_melee"] == 1.0

    def test_summon_trap_and_support_device_token_performance(self) -> None:
        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)

        # 1. Kal'tsit S3: Mon3tr combat summon gets DEF +200%, TRUE damage, and time-averaged decay (+260%->0% = +130%)
        _, kal_s3 = engine.resolve_loadout("켈시", skill_slot=3)
        tk_kal = kal_s3.cycle.token
        assert tk_kal is not None
        assert tk_kal.name == "Mon3tr"
        assert tk_kal.kind == "COMBAT_SUMMON"
        assert tk_kal.damage_type == "TRUE"
        assert tk_kal.block_cnt == 3
        assert tk_kal.active_def > tk_kal.base_def * 2.5
        assert 1500.0 < tk_kal.active_dps < 1800.0  # linear decay avg +130% instead of peak +260%
        assert kal_s3.features["has_combat_summon"] == 1.0
        assert kal_s3.features["token_hp"] > 5000.0

        # 2. Ling S1 vs S2 vs S3: skill-specific overrideTokenKey + S3 Higher Form merged dragon (4 block)
        _, ling_s1 = engine.resolve_loadout("링", skill_slot=1)
        _, ling_s2 = engine.resolve_loadout("링", skill_slot=2)
        _, ling_s3 = engine.resolve_loadout("링", skill_slot=3)
        assert ling_s1.cycle.token is not None and ling_s1.cycle.token.token_id == "token_10020_ling_soul1"
        assert ling_s2.cycle.token is not None and ling_s2.cycle.token.token_id == "token_10020_ling_soul2"
        assert ling_s3.cycle.token is not None and ling_s3.cycle.token.token_id == "token_10020_ling_soul3"
        assert ling_s2.cycle.token.damage_type == "ARTS"
        assert ling_s3.cycle.token.block_cnt == 4  # S3 Higher Form merged dragon
        assert ling_s3.features["token_hp"] > 6000.0
        assert ling_s3.features["token_hp"] > ling_s1.features["token_hp"] > ling_s2.features["token_hp"]

        # 3. Wis'adel S3 gets 2 persistent Revenant's Shadows; S1 does NOT get contaminated by S3's token
        _, wis_s1 = engine.resolve_loadout("위셔델", skill_slot=1)
        _, wis_s3 = engine.resolve_loadout("위셔델", skill_slot=3)
        assert wis_s1.cycle.token is None
        assert wis_s3.cycle.token is not None and wis_s3.cycle.token.kind == "COMBAT_SUMMON"
        assert wis_s3.cycle.token.active_dps == pytest.approx(wis_s3.cycle.token.base_dps * 2.0, abs=1.0)
        assert wis_s3.cycle.token.cycle_dps == pytest.approx(wis_s3.cycle.token.active_dps, abs=1.0)

        # 4. Pozyomka S3 mirrors S3 (+200% scale) onto permanent Typewriter turret
        _, pozy_s3 = engine.resolve_loadout("파죰카", skill_slot=3)
        assert pozy_s3.cycle.token is not None and pozy_s3.cycle.token.can_attack is True
        assert pozy_s3.cycle.token.active_dps > pozy_s3.cycle.token.base_dps * 1.8
        assert pozy_s3.cycle.token.cycle_dps > 650.0

        # 5. Dorothy Trap S3: classified as TRAP, dummy HP ignored, REAL trap detonation DPS computed
        #    and NOT double-counted as an infinite operator basic attack buff!
        _, dorothy_s3 = engine.resolve_loadout("도로시", skill_slot=3)
        assert dorothy_s3.cycle.archetype == "POWER_STRIKE"
        assert dorothy_s3.cycle.token is not None and dorothy_s3.cycle.token.kind == "TRAP"
        assert dorothy_s3.cycle.token.damage_type == "ARTS"
        assert dorothy_s3.features["has_trap_token"] == 1.0
        assert dorothy_s3.features["token_hp"] == 0.0
        assert dorothy_s3.features["token_cost"] == 3.0
        assert dorothy_s3.cycle.cycle_single_dps == pytest.approx(
            dorothy_s3.cycle.inactive.inactive_single_dps, abs=1.0
        )
        assert 150.0 < dorothy_s3.features["token_cycle_dps"] < 300.0
        assert dorothy_s3.cycle.combined_cycle_dps == pytest.approx(
            dorothy_s3.cycle.cycle_single_dps + dorothy_s3.features["token_cycle_dps"], abs=1.0
        )

        # Ling S2 is instant burst (NOT infinite!), Ling S3 keeps full operator ATK (+100%, not 0.2x)
        assert ling_s2.cycle.archetype == "POWER_STRIKE"
        assert ling_s2.cycle.uptime < 0.25
        assert ling_s3.cycle.active.single_target_dps > ling_s3.cycle.inactive.inactive_single_dps * 1.8

        # 6. Nightingale Phantom decoy (HP 6000 / RES 75) & Ulpianus return marker (NOT combat summon)
        _, ng_s3 = engine.resolve_loadout("나이팅게일", skill_slot=3)
        assert ng_s3.cycle.token is not None and ng_s3.cycle.token.kind == "SUPPORT_DEVICE"
        assert ng_s3.features["token_hp"] == 6000.0
        assert ng_s3.features["token_res"] == 75.0

        _, ulp_s3 = engine.resolve_loadout("울피아누스", skill_slot=3)
        assert ulp_s3.cycle.token is not None
        assert ulp_s3.cycle.token.kind == "SUPPORT_DEVICE"
        assert ulp_s3.cycle.token.can_attack is False
        assert ulp_s3.features["token_cycle_dps"] == 0.0

    def test_three_layer_special_mechanisms_wang_s3_zones_and_overrides(self) -> None:
        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)

        # Layer 3: Wang S3 (20 ammo x 380% AoE Arts stones via Talent 1 chain spawn, NOT 0 DPS!)
        _, wang_s3 = engine.resolve_loadout("왕", skill_slot=3)
        assert wang_s3.cycle.token is not None
        assert wang_s3.cycle.token.damage_type == "ARTS"
        assert wang_s3.cycle.token.active_dps > 4000.0
        assert wang_s3.cycle.token.cycle_dps > 700.0
        assert wang_s3.cycle.combined_cycle_dps > 1300.0
        assert wang_s3.features["has_chain_spawn"] == 1.0

        # Layer 3: Logos S2 channeling beam, Lemuen S3 5-shot bombardment, Texas Alter S3 sword rain
        _, logos_s2 = engine.resolve_loadout("로고스", skill_slot=2)
        assert logos_s2.cycle.active.single_target_dps > 2500.0

        _, lemuen_s3 = engine.resolve_loadout("르무엔", skill_slot=3)
        assert lemuen_s3.cycle.active.stops_attacking is False
        assert lemuen_s3.cycle.active.single_target_dps > 5000.0

        _, tex2_s3 = engine.resolve_loadout("텍사스 디 오메르토사", skill_slot=3)
        assert tex2_s3.cycle.active.damage_type == "ARTS"
        assert tex2_s3.cycle.active.max_targets == 4
        assert tex2_s3.cycle.active.single_target_dps > 1000.0

        _, saria_s3 = engine.resolve_loadout("사리아", skill_slot=3)
        assert saria_s3.cycle.active.damage_type == "HEAL"
        assert saria_s3.cycle.active.max_targets == 6

        # Layer 1: Bracket-scoped keys (Reed Alter S3, Bellone S3) & "공격 중지" zone DoT (Lava Alter S2, Crownslayer S2)
        _, reed_s3 = engine.resolve_loadout("리드 더 플레임 섀도우", skill_slot=3)
        assert reed_s3.cycle.active.single_target_dps > reed_s3.cycle.inactive.inactive_single_dps * 1.5

        _, bellone_s3 = engine.resolve_loadout("벨로네", skill_slot=3)
        assert bellone_s3.cycle.active.single_target_dps > bellone_s3.cycle.inactive.inactive_single_dps * 3.0

        _, lava2_s2 = engine.resolve_loadout("라바 더 퍼거토리", skill_slot=2)
        assert lava2_s2.cycle.active.stops_attacking is False
        assert lava2_s2.cycle.active.single_target_dps > 500.0

        _, cs_s2 = engine.resolve_loadout("크라운슬레이어", skill_slot=2)
        assert cs_s2.cycle.active.stops_attacking is False
        assert cs_s2.cycle.active.single_target_dps > 300.0

        # Layer 2: Elemental injury DPS & execute features populated
        _, logos_s1 = engine.resolve_loadout("로고스", skill_slot=1)
        assert logos_s1.features["has_execute"] == 1.0
        _, virt_s1 = engine.resolve_loadout("비르투오사", skill_slot=1)
        assert virt_s1.features["elemental_injury_dps"] > 0.0


def _mval(val: object) -> dict[str, object]:
    return {"m_defined": True, "m_value": val}


def _make_synthetic_stage(
    stage_id: str,
    code: str,
    *,
    melee_tiles: int = 12,
    ranged_tiles: int = 10,
    hole_tiles: int = 0,
    hazard_tiles: int = 0,
    boss_def: float = 2000.0,
    boss_res: float = 70.0,
    aerial_count: int = 0,
    stealth_count: int = 0,
) -> StageProfile:
    tiles = (
        [{"tileKey": "tile_road", "buildableType": "MELEE"} for _ in range(melee_tiles)]
        + [{"tileKey": "tile_wall", "buildableType": "RANGED"} for _ in range(ranged_tiles)]
        + [{"tileKey": "tile_hole", "buildableType": "NONE"} for _ in range(hole_tiles)]
        + [{"tileKey": "tile_volcano", "buildableType": "MELEE"} for _ in range(hazard_tiles)]
        + [{"tileKey": "tile_start", "buildableType": "NONE"}, {"tileKey": "tile_end", "buildableType": "NONE"}]
    )
    enemy_db = {
        "enemy_grunt": [
            {
                "level": 0,
                "enemyData": {
                    "name": _mval("테스트 잡몹"),
                    "description": _mval(""),
                    "levelType": _mval("NORMAL"),
                    "motion": _mval("WALK"),
                    "applyWay": _mval("MELEE"),
                    "attributes": {
                        "maxHp": _mval(4000),
                        "atk": _mval(450),
                        "def": _mval(300),
                        "magicResistance": _mval(10.0),
                        "moveSpeed": _mval(1.0),
                        "baseAttackTime": _mval(2.0),
                        "massLevel": _mval(1),
                    },
                },
            }
        ],
        "enemy_boss": [
            {
                "level": 0,
                "enemyData": {
                    "name": _mval("장갑 보스"),
                    "description": _mval("강력한 마법 대미지"),
                    "levelType": _mval("BOSS"),
                    "motion": _mval("WALK"),
                    "applyWay": _mval("RANGED"),
                    "rangeRadius": _mval(2.5),
                    "attributes": {
                        "maxHp": _mval(45000),
                        "atk": _mval(1400),
                        "def": _mval(500),
                        "magicResistance": _mval(20.0),
                        "moveSpeed": _mval(0.6),
                        "baseAttackTime": _mval(3.0),
                        "massLevel": _mval(6),
                        "stunImmune": _mval(True),
                        "frozenImmune": _mval(True),
                        "sleepImmune": _mval(True),
                    },
                },
            }
        ],
        "enemy_drone": [
            {
                "level": 0,
                "enemyData": {
                    "name": _mval("무인 드론"),
                    "description": _mval("비행 유닛"),
                    "levelType": _mval("ELITE"),
                    "motion": _mval("FLY"),
                    "applyWay": _mval("RANGED"),
                    "rangeRadius": _mval(2.2),
                    "attributes": {
                        "maxHp": _mval(5500),
                        "atk": _mval(500),
                        "def": _mval(200),
                        "magicResistance": _mval(30.0),
                        "massLevel": _mval(2),
                    },
                },
            }
        ],
        "enemy_stealth": [
            {
                "level": 0,
                "enemyData": {
                    "name": _mval("은신 저격수"),
                    "description": _mval("은신 상태 유지"),
                    "levelType": _mval("ELITE"),
                    "motion": _mval("WALK"),
                    "applyWay": _mval("RANGED"),
                    "rangeRadius": _mval(3.0),
                    "attributes": {
                        "maxHp": _mval(6000),
                        "atk": _mval(700),
                        "def": _mval(250),
                        "magicResistance": _mval(20.0),
                        "massLevel": _mval(2),
                    },
                },
            }
        ],
    }

    actions = [
        {"actionType": "SPAWN", "key": "enemy_grunt", "count": 20, "interval": 1.5, "preDelay": 2.0},
        {"actionType": "SPAWN", "key": "enemy_boss", "count": 1, "interval": 1.0, "preDelay": 40.0},
    ]
    if aerial_count > 0:
        actions.append(
            {"actionType": "SPAWN", "key": "enemy_drone", "count": aerial_count, "interval": 2.0, "preDelay": 10.0}
        )
    if stealth_count > 0:
        actions.append(
            {"actionType": "SPAWN", "key": "enemy_stealth", "count": stealth_count, "interval": 3.0, "preDelay": 15.0}
        )

    level_json = {
        "options": {
            "characterLimit": 8,
            "maxLifePoint": 3,
            "initialCost": 10,
            "maxCost": 99,
            "costIncreaseTime": 1.0,
        },
        "mapData": {"map": [[0] * 10 for _ in range(6)], "tiles": tiles},
        "routes": [{"motionMode": "E_WALK"}] + ([{"motionMode": "E_FLY"}] if aerial_count > 0 else []),
        "enemyDbRefs": [
            {"id": "enemy_grunt", "level": 0, "overwrittenData": None},
            {
                "id": "enemy_boss",
                "level": 0,
                "overwrittenData": {
                    "attributes": {
                        "def": _mval(boss_def),
                        "magicResistance": _mval(boss_res),
                    }
                },
            },
            {"id": "enemy_drone", "level": 0, "overwrittenData": None},
            {"id": "enemy_stealth", "level": 0, "overwrittenData": None},
        ],
        "waves": [{"preDelay": 0.0, "fragments": [{"preDelay": 0.0, "actions": actions}]}],
    }
    stage_meta = {
        "stageId": stage_id,
        "code": code,
        "name": f"테스트 {code}",
        "levelId": f"test/{stage_id}",
        "dangerLevel": "E2 Lv.40",
    }
    return parse_stage_from_level_json(stage_meta, level_json, enemy_db)


