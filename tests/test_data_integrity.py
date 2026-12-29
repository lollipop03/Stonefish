"""Integrity and regression tests for gamedata lock, parsing, vectorization, and similarity."""

from __future__ import annotations

import re

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from src.ml.clear_records import ClearRecord, ClearRecordStore, ClearSquadMember
from src.operators.combat import (
    calculate_hit_damage,
    effective_attack_interval,
    evaluate_against_enemy,
    evaluate_loadout_cycle,
    evaluate_operator_with_skill,
)
from src.core.config import ARTIFACTS_DIR, LOADOUT_GROUPS, LOCK_FILE, STAT_GROUPS
from src.operators.loadout import LoadoutSimilarityEngine
from src.core.models import OperatorStats
from src.core.parser import is_playable_operator, parse_operators_from_tables, parse_rarity
from src.ml.recommender import StageRecommender
from src.operators.similarity import OperatorLookupError, SimilarityEngine
from src.sim.stage import StageProfile, StageRepository, map_image_candidates, parse_stage_from_level_json
from src.operators.surface import SurfaceEngine
from src.core.sync import load_lock
from src.operators.vectorizer import load_artifacts, vectorize_operators

SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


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
        from src.core.sync import get_configured_servers

        lock = load_lock(LOCK_FILE)
        assert lock["repo"] == "ArknightsAssets/ArknightsGamedata"
        assert lock["server"] in ("kr", "cn", "en", "jp", "tw")
        configured = get_configured_servers(lock)
        assert lock["server"] in configured
        assert SHA_PATTERN.match(lock["commit_sha"]), "commit_sha must be a 40-char git SHA"
        assert len(lock["files"]) >= 8
        valid_prefixes = tuple(f"{srv}/gamedata/" for srv in configured)
        for rel_path in lock["files"]:
            assert rel_path.startswith(valid_prefixes)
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

    def test_similarity_invariants_on_real_artifacts(self) -> None:
        engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)

        # Exact char_id lookup (SilverAsh & Amiya)
        comp_self = engine.compare("char_172_svrash", "char_172_svrash")
        assert comp_self.cosine_similarity_full == pytest.approx(1.0, abs=1e-5)
        assert comp_self.cosine_similarity_stats == pytest.approx(1.0, abs=1e-5)

        # Symmetry check
        comp_ab = engine.compare("char_172_svrash", "char_002_amiya")
        comp_ba = engine.compare("char_002_amiya", "char_172_svrash")
        assert comp_ab.cosine_similarity_full == pytest.approx(
            comp_ba.cosine_similarity_full, abs=1e-6
        )
        assert comp_ab.cosine_similarity_stats == pytest.approx(
            comp_ba.cosine_similarity_stats, abs=1e-6
        )

        # Exact weighted-average decomposition invariant across groups
        gw = engine.bundle.group_weights
        num_groups = ("offense", "survivability", "utility")
        expected_stats_sim = sum(
            gw[g] * comp_ab.group_similarities[g] for g in num_groups
        ) / sum(gw[g] for g in num_groups)
        assert comp_ab.cosine_similarity_stats == pytest.approx(
            expected_stats_sim, abs=1e-5
        )

        all_groups = (*num_groups, "kit", "role")
        expected_full_sim = sum(
            gw[g] * comp_ab.group_similarities[g] for g in all_groups
        ) / sum(gw[g] for g in all_groups)
        assert comp_ab.cosine_similarity_full == pytest.approx(
            expected_full_sim, abs=1e-5
        )

        # Querying individual tactical axes works cleanly (including kit)
        for axis in ("offense", "survivability", "utility", "kit"):
            _, axis_matches = engine.find_similar("char_172_svrash", top_k=3, mode=axis)
            assert len(axis_matches) == 3
            axis_scores = [m.cosine_similarity for m in axis_matches]
            assert axis_scores == sorted(axis_scores, reverse=True)

        # Verify parsed skills, blackboard rendering, talents, and kit flags on SilverAsh
        _, svrash = engine.resolve_operator("char_172_svrash")
        assert len(svrash.skills) == 3
        s3 = svrash.skills[2]
        assert s3.name == "진은참"
        assert "200%" in s3.description and "70%" in s3.description
        assert len(svrash.talents) == 2
        assert len(svrash.potentials) == 5
        assert svrash.kit.cap_stealth_reveal == 1.0
        assert svrash.kit.cap_aoe == 1.0
        assert svrash.kit.skill_range_expansion > 0.0

        # Custom group weights matching a single axis reproduce that axis's scores
        _, off_matches = engine.find_similar("char_350_surtr", top_k=3, mode="offense")
        _, custom_matches = engine.find_similar(
            "char_350_surtr",
            top_k=3,
            mode="custom",
            custom_weights={"offense": 2.0, "survivability": 0.0, "utility": 0.0, "role": 0.0},
        )
        assert [m.operator.char_id for m in custom_matches] == [
            m.operator.char_id for m in off_matches
        ]
        assert custom_matches[0].cosine_similarity == pytest.approx(
            off_matches[0].cosine_similarity, abs=1e-5
        )

        # Top-K search returns strictly ordered scores and excludes self
        src, matches = engine.find_similar("char_172_svrash", top_k=5, mode="full")
        assert src.char_id == "char_172_svrash"
        assert len(matches) == 5
        assert all(m.operator.char_id != src.char_id for m in matches)
        scores = [m.cosine_similarity for m in matches]
        assert scores == sorted(scores, reverse=True)

        # Korean name lookup resolves cleanly; ambiguous partial query raises OperatorLookupError
        _, amiya = engine.resolve_operator("아미야")
        assert amiya.char_id == "char_002_amiya"

        with pytest.raises(OperatorLookupError) as exc_info:
            engine.resolve_operator("char_")
        assert len(exc_info.value.candidates) >= 2

    def test_duplicate_exact_name_raises_ambiguity_error(self) -> None:
        table = {
            "char_002_amiya": _sample_raw_operator(
                "char_002_amiya", name="아미야", appellation="Amiya", profession="CASTER", position="RANGED"
            ),
            "char_1001_amiya2": _sample_raw_operator(
                "char_1001_amiya2", name="아미야", appellation="Amiya", profession="WARRIOR", position="MELEE"
            ),
        }
        ops = parse_operators_from_tables(table)
        engine = SimilarityEngine(vectorize_operators(ops))
        with pytest.raises(OperatorLookupError) as exc_info:
            engine.resolve_operator("아미야")
        assert len(exc_info.value.candidates) == 2
        _, guard_amiya = engine.resolve_operator("char_1001_amiya2")
        assert guard_amiya.profession == "WARRIOR"


class TestSurfaceModes:
    def test_multi_phase_parsing_and_exact_interpolation(self) -> None:
        engine = SurfaceEngine.from_artifacts(ARTIFACTS_DIR)
        _, svrash = engine.resolve_operator("char_172_svrash")

        assert len(svrash.phases) == 3  # E0, E1, E2
        max_stats = svrash.stats_at(svrash.max_phase, svrash.max_level, 100)
        assert max_stats["hp"] == pytest.approx(svrash.effective_hp, abs=1e-2)
        assert max_stats["atk"] == pytest.approx(svrash.effective_atk, abs=1e-2)
        assert max_stats["defense"] == pytest.approx(svrash.effective_def, abs=1e-2)
        assert max_stats["magic_resistance"] == pytest.approx(
            svrash.effective_magic_resistance, abs=1e-2
        )

        # Lower level must have strictly smaller HP and ATK than max level within E2
        e2_lv1 = svrash.stats_at(2, 1, 0)
        assert e2_lv1["hp"] < max_stats["hp"]
        assert e2_lv1["atk"] < max_stats["atk"]

    def test_point_to_surface_recovers_exact_point_and_is_bounded_by_surface_distance(
        self,
    ) -> None:
        engine = SurfaceEngine.from_artifacts(ARTIFACTS_DIR)

        # Advanced mode: point vs surfaces (SilverAsh E1 Lv.50, Trust 50%)
        src_pt, pt_matches = engine.match_point_to_surfaces(
            "char_172_svrash", phase=1, level=50, trust=50, top_k=10
        )
        assert src_pt.phase == 1
        assert src_pt.level == 50
        assert src_pt.trust == 50
        assert len(pt_matches) == 10
        dists = [m.distance for m in pt_matches]
        assert dists == sorted(dists)
        for m in pt_matches:
            assert 0.0 < m.closeness <= 1.0
            assert 0 <= m.target.trust <= 100
            spec = m.target.operator.get_phase_spec(m.target.phase)
            assert 1 <= m.target.level <= spec.max_level

        # Normal mode: surface vs surfaces for SilverAsh
        _, surf_matches = engine.find_closest_surfaces("char_172_svrash", top_k=20)
        assert len(surf_matches) == 20
        surf_dists = [m.distance for m in surf_matches]
        assert surf_dists == sorted(surf_dists)

        # Surface-to-surface continuous distance must be <= any fixed point-to-surface distance
        top_pt_target = pt_matches[0].target.operator.char_id
        _, all_surf = engine.find_closest_surfaces("char_172_svrash", top_k=417)
        surf_for_target = next(m for m in all_surf if m.target.operator.char_id == top_pt_target)
        assert surf_for_target.continuous_distance <= pt_matches[0].continuous_distance + 1e-4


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

        engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        _, surtr = engine.resolve_operator("수르트")
        _, exu = engine.resolve_operator("엑시아")
        _, ng = engine.resolve_operator("나이팅게일")
        _, ethan = engine.resolve_operator("에단")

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
        engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        _, svrash = engine.resolve_operator("char_172_svrash")
        _, surtr = engine.resolve_operator("char_350_surtr")
        _, exu = engine.resolve_operator("char_103_angel")
        _, thorns = engine.resolve_operator("char_293_thorns")
        _, ifrit = engine.resolve_operator("char_134_ifrit")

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


class TestStageRecommendationModel:
    def test_stage_level_parsing_tiles_enemy_overrides_and_feature_vector(self) -> None:
        st = _make_synthetic_stage(
            "test_boss_01",
            "T-1",
            melee_tiles=10,
            ranged_tiles=8,
            hole_tiles=2,
            hazard_tiles=4,
            boss_def=2100.0,
            boss_res=75.0,
            aerial_count=6,
            stealth_count=2,
        )
        assert st.tiles.cols == 10 and st.tiles.rows == 6
        assert st.tiles.melee_tiles == 14  # 10 road + 4 volcano(MELEE)
        assert st.tiles.ranged_tiles == 8
        assert st.tiles.hole_tiles == 2
        assert st.tiles.hazard_tiles == 4
        assert st.fly_route_count == 1
        assert st.enemies.total_enemies == 29
        assert st.enemies.boss_count == 1
        assert st.enemies.aerial_count == 6
        assert st.enemies.stealth_count == 2
        assert st.enemies.dual_tank_count == 1
        # Stage-level overwrittenData must override enemy_database base DEF=500 / RES=20
        assert st.enemies.max_def == 2100.0
        assert st.enemies.max_res == 75.0

        vec = st.to_feature_vector()
        assert vec.shape == (26,)
        assert np.all(np.isfinite(vec))
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)

    def test_clear_record_store_crud_and_quality_weight(self, tmp_path: Path) -> None:
        store = ClearRecordStore(tmp_path / "clears.jsonl")
        assert store.load_all() == []

        rec_elite = ClearRecord(
            stage_id="main_07-16",
            stage_code="7-18",
            squad=[
                ClearSquadMember(char_id="char_003_kalts", skill_slot=3),
                ClearSquadMember(char_id="char_172_svrash", skill_slot=3),
                ClearSquadMember(char_id="char_151_myrtle", skill_slot=1),
            ],
            stars=3,
            challenge_mode=True,
            auto_stable=True,
        )
        rec_bloated = ClearRecord(
            stage_id="main_01-07",
            stage_code="1-7",
            squad=[ClearSquadMember(char_id=f"char_{i:03d}_x", skill_slot=1) for i in range(12)],
            stars=2,
            challenge_mode=False,
            auto_stable=False,
        )
        assert rec_elite.quality_weight() > rec_bloated.quality_weight() * 2.0

        store.add(rec_elite)
        store.add(rec_bloated)
        assert len(store.load_all()) == 2
        assert len(store.filter_by_stage("7-18")) == 1
        assert len(store.filter_by_stage("main_07-16")) == 1
        assert store.delete(rec_bloated.record_id) is True
        assert store.delete("nonexistent") is False
        assert len(store.load_all()) == 1

    def test_hybrid_recommender_cold_start_and_clear_record_learning(self, tmp_path: Path) -> None:
        loadout_engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        store = ClearRecordStore(tmp_path / "clears.jsonl")

        boss_stage = _make_synthetic_stage(
            "test_dual_tank",
            "TB-1",
            melee_tiles=12,
            ranged_tiles=10,
            boss_def=2100.0,
            boss_res=75.0,
            aerial_count=0,
        )
        similar_boss_stage = _make_synthetic_stage(
            "test_dual_tank_2",
            "TB-2",
            melee_tiles=11,
            ranged_tiles=10,
            boss_def=2000.0,
            boss_res=70.0,
            aerial_count=0,
        )
        air_stage = _make_synthetic_stage(
            "test_air_heavy",
            "TA-1",
            melee_tiles=2,
            ranged_tiles=16,
            boss_def=300.0,
            boss_res=20.0,
            aerial_count=20,
        )

        # Provide in-memory stage repository so transfer learning works completely offline
        class _StubStageRepo(StageRepository):
            def __init__(self, profiles: dict[str, StageProfile]):
                self._profiles = profiles

            def load_stage(self, query: str) -> StageProfile:
                return self._profiles[query]

        stub_repo = _StubStageRepo(
            {
                boss_stage.stage_id: boss_stage,
                similar_boss_stage.stage_id: similar_boss_stage,
                air_stage.stage_id: air_stage,
            }
        )
        recommender = StageRecommender(loadout_engine, clear_store=store, stage_repo=stub_repo)

        # 1. Cold-start (0 clear records): alpha == 0, unique operators in balanced squad
        cold_boss = recommender.recommend(boss_stage, top_k=15, squad_size=12)
        assert cold_boss.learned_blend_alpha == 0.0
        assert cold_boss.clear_record_count_total == 0
        assert len(cold_boss.top_loadouts) == 15
        assert len(cold_boss.recommended_squad) == 12
        squad_ids = [r.loadout.operator.char_id for r in cold_boss.recommended_squad]
        assert len(set(squad_ids)) == 12

        # Aerial-heavy ranged stage must favor ranged/anti-air in Top 15
        cold_air = recommender.recommend(air_stage, top_k=15, squad_size=12)
        ranged_in_top = sum(
            1 for r in cold_air.top_loadouts if r.loadout.features["is_ranged"] >= 0.5
        )
        assert ranged_in_top >= 10, "Aerial-heavy ranged map should strongly prefer ranged operators"

        # 2. Add real clear records on boss_stage -> alpha > 0, boosts exact members & substitutes
        _, kal_s3 = loadout_engine.resolve_loadout("켈시", skill_slot=3)
        _, sa_s3 = loadout_engine.resolve_loadout("실버애쉬", skill_slot=3)
        _, myr_s1 = loadout_engine.resolve_loadout("머틀", skill_slot=1)
        for _ in range(3):
            store.add(
                ClearRecord(
                    stage_id=boss_stage.stage_id,
                    stage_code=boss_stage.code,
                    squad=[
                        ClearSquadMember(char_id=kal_s3.operator.char_id, skill_slot=3),
                        ClearSquadMember(char_id=sa_s3.operator.char_id, skill_slot=3),
                        ClearSquadMember(char_id=myr_s1.operator.char_id, skill_slot=1),
                    ],
                    stars=3,
                )
            )

        warm_boss = recommender.recommend(boss_stage, top_k=30, squad_size=12)
        assert warm_boss.clear_record_count_direct == 3
        assert warm_boss.learned_blend_alpha > 0.35
        warm_map = {r.loadout.loadout_id: r for r in warm_boss.top_loadouts}
        assert kal_s3.loadout_id in warm_map
        assert warm_map[kal_s3.loadout_id].learned_score > 0.85

        # 3. Cross-stage transfer learning: unseen similar_boss_stage gets alpha > 0 from boss_stage clears!
        transfer_report = recommender.recommend(similar_boss_stage, top_k=30, squad_size=12)
        assert transfer_report.clear_record_count_direct == 0
        assert transfer_report.clear_record_count_total == 3
        assert transfer_report.learned_blend_alpha > 0.15
        transfer_map = {r.loadout.loadout_id: r for r in transfer_report.top_loadouts}
        assert kal_s3.loadout_id in transfer_map
        assert transfer_map[kal_s3.loadout_id].learned_score > 0.60

    def test_stage_map_candidates_and_tile_grid_extraction(self) -> None:
        # Standard main, challenge-mode (#f#), story-mode (easy_), and rerun (_rep_) mappings
        assert map_image_candidates("main_07-16", "Obt/Main/level_main_07-16")[0] == "main_07-16.png"
        assert map_image_candidates("main_07-16#f#", "Obt/Main/level_main_07-16")[0] == "main_07-16.png"
        easy_cands = map_image_candidates("easy_09-01", "Obt/Main/level_easy_09-01")
        assert "main_09-01.png" in easy_cands
        easy_sub = map_image_candidates("easy_sub_09-1-1", "Obt/Main/level_easy_sub_09-1-1")
        assert "sub_09-1-1.png" in easy_sub
        rep_cands = map_image_candidates("act20side_rep_01", "")
        assert "act20side_01.png" in rep_cands

        # Tile grid & route preview orientation from synthetic stage
        st = _make_synthetic_stage("test_grid", "TG-1", melee_tiles=4, ranged_tiles=2, aerial_count=2)
        assert len(st.tile_grid) == 6
        assert len(st.tile_grid[0]) == 10
        assert st.tile_grid[0][0].row == 0 and st.tile_grid[0][0].col == 0

    def test_enemy_handbook_gimmicks_abilities_and_silence_detection(self) -> None:
        # 1. Real 7-18 Patriot parsed with official enemy_handbook_table.json
        repo = StageRepository()
        st_718 = repo.load_stage("7-18")
        patriot = next(e for e in st_718.enemies.entries if e.enemy_id == "enemy_1506_patrt")
        assert patriot.name == "패트리어트"
        assert "살카즈" in patriot.races
        assert patriot.life_point_reduce == 2
        assert patriot.has_phase_revive is True
        assert patriot.deals_true_damage is True
        assert len(patriot.abilities) >= 5
        assert any(a.text_format == "TITLE" and "행군" in a.text for a in patriot.abilities)
        assert "부활/2페이즈" in patriot.gimmick_tags
        assert "트루딜" in patriot.gimmick_tags
        assert len(patriot.description) > 20

        # 2. Synthetic enemy with SILENCE ability format from enemy_handbook_table
        hb_mock = {
            "raceData": {"infection": {"id": "infection", "raceName": "감염 생물"}},
            "enemyData": {
                "enemy_spider": {
                    "name": "폭탄 원석충",
                    "description": "사망 시 폭발하는 감염 생물",
                    "enemyLevel": "ELITE",
                    "damageType": ["MAGIC"],
                    "abilityList": [
                        {"text": "쓰러질 때 폭발해 주변 아군에게 마법 대미지", "textFormat": "SILENCE"}
                    ],
                }
            },
        }
        edb_mock = {
            "enemy_spider": [
                {
                    "level": 0,
                    "enemyData": {
                        "name": _mval("폭탄 원석충"),
                        "levelType": _mval("ELITE"),
                        "motion": _mval("WALK"),
                        "applyWay": _mval("MELEE"),
                        "enemyTags": _mval(["infection"]),
                        "attributes": {"maxHp": _mval(3500), "atk": _mval(400), "def": _mval(100), "magicResistance": _mval(0.0)},
                    },
                }
            ]
        }
        lvl_mock = {
            "options": {"characterLimit": 8, "maxLifePoint": 3, "initialCost": 10},
            "mapData": {"map": [[0, 0]], "tiles": [{"tileKey": "tile_road", "buildableType": "MELEE"}]},
            "routes": [],
            "enemyDbRefs": [{"id": "enemy_spider", "level": 0}],
            "waves": [{"fragments": [{"actions": [{"actionType": "SPAWN", "key": "enemy_spider", "count": 4}]}]}],
        }
        st_mock = parse_stage_from_level_json(
            {"stageId": "test_sil", "code": "TS-1", "name": "침묵 테스트", "levelId": "test/sil"},
            lvl_mock,
            edb_mock,
            enemy_handbook=hb_mock,
        )
        spider = st_mock.enemies.entries[0]
        assert spider.has_silenceable_ability is True
        assert spider.deals_arts is True
        assert "감염 생물" in spider.races
        assert "침묵가능" in spider.gimmick_tags
        assert "사망효과" in spider.gimmick_tags
        assert st_mock.enemies.silenceable_enemy_count == 4

    def test_negative_range_radius_and_matrix_data_map_format(self) -> None:
        # 1. Enemies with rangeRadius=-1.0 (535/2020 real enemies) & dict matrix_data map format
        edb_mock = {
            "enemy_melee_neg": [
                {
                    "level": 0,
                    "enemyData": {
                        "name": _mval("근거리 유닛"),
                        "levelType": _mval("NORMAL"),
                        "motion": _mval("WALK"),
                        "applyWay": _mval("MELEE"),
                        "rangeRadius": _mval(-1.0),
                        "attributes": {
                            "maxHp": _mval(2000),
                            "atk": _mval(300),
                            "def": _mval(100),
                            "magicResistance": _mval(120.0),
                            "baseAttackTime": _mval(0.0),
                        },
                    },
                }
            ]
        }
        lvl_mock = {
            "options": {"characterLimit": 8, "maxLifePoint": 3, "initialCost": 10},
            "mapData": {
                "map": {"row_size": 2, "column_size": 3, "matrix_data": [0, 1, 0, 1, 0, 1]},
                "tiles": [
                    {"tileKey": "tile_road", "buildableType": "MELEE", "heightType": "LOWLAND"},
                    {"tileKey": "tile_wall", "buildableType": "RANGED", "heightType": "HIGHLAND"},
                ],
            },
            "routes": [],
            "enemyDbRefs": [{"id": "enemy_melee_neg", "level": 0}],
            "waves": [{"fragments": [{"actions": [{"actionType": "SPAWN", "key": "enemy_melee_neg", "count": 3}]}]}],
        }
        st = parse_stage_from_level_json(
            {"stageId": "test_matrix", "code": "TM-1", "name": "매트릭스 맵", "levelId": "test/m"},
            lvl_mock,
            edb_mock,
        )
        assert st.tiles.rows == 2 and st.tiles.cols == 3
        assert len(st.tile_grid) == 2 and len(st.tile_grid[0]) == 3
        assert st.enemies.entries[0].range_radius == 0.0
        assert st.enemies.entries[0].magic_resistance == 100.0
        assert st.enemies.entries[0].base_attack_time > 0.0


class TestSimplexTransformerAndActiveLearning:
    def test_user_roster_defaults_max_level_and_custom_scaling(self, tmp_path: Path) -> None:
        from src.core.roster import RosterEntry, UserRoster, UserRosterStore, resolve_operator_spec

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        _, sv = engine.resolve_loadout("실버애쉬", skill_slot=3)
        op = sv.operator

        # Default testing mode: all operators available at max phase & max level
        store = UserRosterStore(tmp_path / "user_roster.json")
        default_roster = store.load()
        spec_def = resolve_operator_spec(op, default_roster)
        assert spec_def.available is True
        assert spec_def.phase == op.max_phase
        assert spec_def.level == op.max_level
        assert spec_def.atk_scale == pytest.approx(1.0)

        # Custom lower promotion/level reduces effective stat scale and spec_cost monotonically
        custom = UserRoster(
            restrict_to_owned=True,
            default_max_level=True,
            entries={
                op.char_id: RosterEntry(char_id=op.char_id, owned=True, phase=1, level=40)
            },
        )
        store.save(custom)
        reloaded = store.load()
        spec_low = resolve_operator_spec(op, reloaded)
        assert spec_low.available is True
        assert spec_low.phase == 1 and spec_low.level == 40
        assert 0.3 < spec_low.atk_scale < 0.9
        assert spec_low.spec_cost < spec_def.spec_cost

        # Unowned operator filtered out when restrict_to_owned=True
        _, eyja = engine.resolve_loadout("에이야퍄들라", skill_slot=3)
        assert resolve_operator_spec(eyja.operator, reloaded).available is False

    def test_monotonic_multi_simplex_and_training_with_clear_and_fail_records(
        self, tmp_path: Path
    ) -> None:
        from src.ml.squad_transformer import (
            SimplexModelManager,
            build_stage_physics_context,
            compute_loadout_stage_capabilities,
        )

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        stage_air = _make_synthetic_stage(
            "test_air_boss", "TA-1", aerial_count=10, boss_def=1200.0, boss_res=25.0
        )
        ctx = build_stage_physics_context(stage_air)
        mgr = SimplexModelManager(tmp_path / "simplex_test.pt")

        # 1) AND-gate invariant: ground-only tank squad MUST fail Anti-Air Gate (index 2)
        _, cuora = engine.resolve_loadout("쿠오라", skill_slot=2)
        _, spot = engine.resolve_loadout("스팟", skill_slot=1)
        ground_caps = np.stack(
            [
                compute_loadout_stage_capabilities(cuora, stage_air),
                compute_loadout_stage_capabilities(spot, stage_air),
            ],
            axis=0,
        )
        ev_ground = mgr.evaluate_squad(ctx, ground_caps, mc_samples=4)
        assert ev_ground.gates[2].active is True
        assert ev_ground.gates[2].ratio < 0.25  # inside anti-air simplex!
        assert ev_ground.clear_prob < 0.35

        # 2) Monotonicity invariant: adding anti-air, boss DPS, medic & vanguard raises clear_prob strictly
        _, kroos = engine.resolve_loadout("크루스", skill_slot=1)
        _, exusiai = engine.resolve_loadout("엑시아", skill_slot=3)
        _, eyja = engine.resolve_loadout("에이야퍄들라", skill_slot=3)
        _, surtr = engine.resolve_loadout("수르트", skill_slot=3)
        _, susurro = engine.resolve_loadout("수수로", skill_slot=2)
        _, myrtle = engine.resolve_loadout("머틀", skill_slot=1)
        full_caps = np.vstack(
            [
                ground_caps,
                compute_loadout_stage_capabilities(kroos, stage_air)[None, :],
                compute_loadout_stage_capabilities(exusiai, stage_air)[None, :],
                compute_loadout_stage_capabilities(eyja, stage_air)[None, :],
                compute_loadout_stage_capabilities(surtr, stage_air)[None, :],
                compute_loadout_stage_capabilities(susurro, stage_air)[None, :],
                compute_loadout_stage_capabilities(myrtle, stage_air)[None, :],
            ]
        )
        ev_full = mgr.evaluate_squad(ctx, full_caps, mc_samples=4)
        assert ev_full.gates[2].ratio > ev_ground.gates[2].ratio + 0.5
        assert ev_full.clear_prob > ev_ground.clear_prob + 0.3

        # 3) Training on clear + boundary-fail records with fail_reason supervision & checkpoint reload
        rec_fail = ClearRecord(
            stage_id=stage_air.stage_id,
            stage_code=stage_air.code,
            cleared=False,
            stars=0,
            fail_reason="대공 누수",
            source="active_query",
            squad=[
                ClearSquadMember(char_id=cuora.operator.char_id, skill_slot=2, phase=2, level=70),
                ClearSquadMember(char_id=spot.operator.char_id, skill_slot=1, phase=1, level=55),
            ],
        )
        rec_clear = ClearRecord(
            stage_id=stage_air.stage_id,
            stage_code=stage_air.code,
            cleared=True,
            stars=3,
            source="manual",
            squad=[
                ClearSquadMember(char_id=cuora.operator.char_id, skill_slot=2, phase=2, level=70),
                ClearSquadMember(char_id=kroos.operator.char_id, skill_slot=1, phase=1, level=55),
                ClearSquadMember(char_id=exusiai.operator.char_id, skill_slot=3, phase=2, level=90),
                ClearSquadMember(char_id=eyja.operator.char_id, skill_slot=3, phase=2, level=90),
                ClearSquadMember(char_id=surtr.operator.char_id, skill_slot=3, phase=2, level=90),
                ClearSquadMember(char_id=susurro.operator.char_id, skill_slot=2, phase=2, level=70),
                ClearSquadMember(char_id=myrtle.operator.char_id, skill_slot=1, phase=2, level=70),
            ],
        )
        loadout_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}
        summary = mgr.train_from_records(
            [rec_fail, rec_clear],
            {stage_air.stage_id: stage_air},
            loadout_by_id,
            epochs=45,
        )
        assert summary.real_record_count == 2
        assert summary.clear_count == 1 and summary.fail_count == 1
        assert summary.real_accuracy >= 0.99
        assert (tmp_path / "simplex_test.pt").exists()

        # Reload checkpoint cleanly
        mgr2 = SimplexModelManager(tmp_path / "simplex_test.pt")
        assert mgr2.trained_record_count == 2
        ev_re_fail = mgr2.evaluate_squad(ctx, ground_caps)
        ev_re_ok = mgr2.evaluate_squad(ctx, full_caps)
        assert ev_re_ok.clear_prob > ev_re_fail.clear_prob + 0.5

    def test_min_spec_finder_tile_placements_and_active_queries(self, tmp_path: Path) -> None:
        from src.ml.active_learner import ActiveLearningController
        from src.ml.squad_transformer import SimplexModelManager
        from src.sim.stage import StageRepository

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        repo = StageRepository()
        ctrl = ActiveLearningController(
            engine, repo, model_manager=SimplexModelManager(tmp_path / "al_test.pt")
        )
        st = repo.load_stage("3-8")
        rec = ctrl.find_min_spec_squad(st, target_prob=0.58)
        assert 1 <= len(rec.members) <= 12
        assert rec.evaluation.clear_prob >= 0.50
        op_places = [p for p in rec.placements if not p.is_token]
        assert len(op_places) == len(rec.members)
        for p in rec.placements:
            cell = st.tile_grid[p.row][p.col]
            assert cell.buildable_type != "NONE"

        queries = ctrl.generate_experiment_queries([], current_stage=st, top_k=3, max_stages=2)
        assert len(queries) >= 1
        assert all(0.0 <= q.info_gain <= 1.0 for q in queries)
        assert all(len(q.members) >= 1 for q in queries)

    def test_spatial_pattern_codebook_d4_invariance_and_unseen_map_inference(self) -> None:
        from src.ml.active_learner import infer_squad_from_patterns
        from src.sim.map_patterns import (
            NUM_CHANNELS,
            canonicalize_patch_d4,
            get_or_build_pattern_codebook,
        )
        from src.sim.stage import StageMapLayout, StageRepository, StageTileCell

        # 1) D4 dihedral invariance: all 8 rotations & reflections collapse to identical vector
        rng = np.random.default_rng(123)
        patch = rng.uniform(0.0, 1.0, size=(3, 3, NUM_CHANNELS)).astype(np.float32)
        c0 = canonicalize_patch_d4(patch)
        for k in range(4):
            rot = np.rot90(patch, k, axes=(0, 1))
            assert np.allclose(c0, canonicalize_patch_d4(rot), atol=1e-6)
            assert np.allclose(c0, canonicalize_patch_d4(np.flip(rot, axis=1)), atol=1e-6)

        # 2) Load/build codebook from cached maps & reconstruct a brand-new unseen synthetic pit map
        repo = StageRepository()
        cb = get_or_build_pattern_codebook(repo, force_rebuild=False)
        assert cb.k >= 8 and len(cb.corpus_stage_ids) >= 20

        # Build a brand-new 6x9 map with ZERO enemy data (pit + chokepoint + flanking high ground)
        rows, cols = 6, 9
        grid: list[list[StageTileCell]] = []
        for r in range(rows):
            row_cells: list[StageTileCell] = []
            for c in range(cols):
                if r in (0, rows - 1) or c in (0, cols - 1):
                    tk, bt, ht, pm = "tile_forbidden", "NONE", "HIGHLAND", "NONE"
                elif r == 2 and c in (3, 4):
                    tk, bt, ht, pm = "tile_hole", "NONE", "LOWLAND", "FLY_ONLY"
                elif r == 3:
                    tk, bt, ht, pm = "tile_road", "MELEE", "LOWLAND", "ALL"
                elif r in (1, 4):
                    tk, bt, ht, pm = "tile_wall", "RANGED", "HIGHLAND", "FLY_ONLY"
                else:
                    tk, bt, ht, pm = "tile_road", "MELEE", "LOWLAND", "ALL"
                row_cells.append(
                    StageTileCell(
                        row=r, col=c, tile_key=tk, buildable_type=bt, height_type=ht, passable_mask=pm
                    )
                )
            grid.append(row_cells)

        unseen_layout = StageMapLayout(
            stage_id="unseen_custom_pit_01",
            code="NEW-1",
            name="미확인 신규 맵",
            rows=rows,
            cols=cols,
            tile_grid=grid,
            routes_preview=[],
        )
        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        res = infer_squad_from_patterns(unseen_layout, cb, engine, squad_size=5)
        assert res.reconstruction.total_patches > 0
        assert res.reconstruction.reconstruction_fidelity > 0.45
        assert len(res.reconstruction.similar_stages) >= 3
        assert len(res.members) == 5
        assert any(m.role_tag == "강제이동" for m in res.members)
        op_places = [p for p in res.placements if not p.is_token]
        assert len(op_places) == len(res.members)
        coords = [(p.row, p.col) for p in res.placements]
        assert len(coords) == len(set(coords))

    def test_ground_pathfinding_avoids_highlands_holes_and_splits_teleports(self) -> None:
        from src.sim.stage import StageRepository, infer_ground_routes_from_grid

        # 1) Direct start->end with NO intermediate checkpoints blocked by a highland wall + hole
        #    Map (5x7): start at (row=2,col=0) -> end at (row=2,col=6); wall at col=3 rows 1..3, hole at (0,3)
        #    Path MUST detour via bottom corridor (row=4, col=3), NEVER crossing highland or hole!
        tiles = [
            {"tileKey": "tile_road", "buildableType": "MELEE", "heightType": "LOWLAND", "passableMask": "ALL"},
            {"tileKey": "tile_wall", "buildableType": "RANGED", "heightType": "HIGHLAND", "passableMask": "FLY_ONLY"},
            {"tileKey": "tile_hole", "buildableType": "NONE", "heightType": "LOWLAND", "passableMask": "ALL"},
            {"tileKey": "tile_start", "buildableType": "NONE", "heightType": "LOWLAND", "passableMask": "ALL"},
            {"tileKey": "tile_end", "buildableType": "NONE", "heightType": "LOWLAND", "passableMask": "ALL"},
        ]
        # Grid rows top->bottom (r=0..4):
        grid_idx = [
            [0, 0, 0, 2, 0, 0, 0],  # r=0: hole at c=3
            [0, 0, 0, 1, 0, 0, 0],  # r=1: highland wall at c=3
            [3, 0, 0, 1, 0, 0, 4],  # r=2: start(c=0), highland wall(c=3), end(c=6)
            [0, 0, 0, 1, 0, 0, 0],  # r=3: highland wall at c=3
            [0, 0, 0, 0, 0, 0, 0],  # r=4: open bottom road detour!
        ]
        lvl = {
            "options": {"characterLimit": 8, "maxLifePoint": 3, "initialCost": 10},
            "mapData": {"map": grid_idx, "tiles": tiles},
            "routes": [
                {
                    "motionMode": "WALK",
                    "allowDiagonalMove": True,
                    "startPosition": {"row": 2, "col": 0},  # Unity row 2 == top-down r=2
                    "endPosition": {"row": 2, "col": 6},
                    "checkpoints": [],
                }
            ],
            "enemyDbRefs": [],
            "waves": [],
        }
        st = parse_stage_from_level_json(
            {"stageId": "test_pf", "code": "PF-1", "name": "길찾기 테스트", "levelId": "test/pf"},
            lvl,
            {},
        )
        assert len(st.routes_preview) == 1
        pts = st.routes_preview[0].points
        assert len(pts) >= 4  # detoured around wall (NOT straight 2-point line!)
        # Verify NO point on the segment crosses highland wall or hole!
        for c, r in pts:
            assert st.tile_grid[r][c].tile_key not in ("tile_wall", "tile_hole")
        # Must detour through bottom open row r=4
        assert any(r == 4 for _c, r in pts)

        # 2) Zero-route grid inference produces the same obstacle-avoiding route
        inferred = infer_ground_routes_from_grid(st.tile_grid)
        assert len(inferred) == 1
        assert any(r == 4 for _c, r in inferred[0].points)

        # 3) Real stage JT8-2: teleport (DISAPPEAR -> APPEAR_AT_POS) splits cleanly & ground routes avoid highlands
        repo = StageRepository()
        jt = repo.load_stage("JT8-2")
        walk_routes = [rt for rt in jt.routes_preview if rt.motion_mode == "WALK"]
        assert len(walk_routes) >= 2
        for rt in walk_routes:
            # Every vertex on a resolved ground route must be walkable (not tile_wall / tile_forbidden)
            for c, r in rt.points:
                cell = jt.tile_grid[r][c]
                assert cell.tile_key not in ("tile_wall", "tile_forbidden")

    def test_exact_attack_and_skill_range_projection_and_placement_alignment(self) -> None:
        from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements
        from src.core.ranges import get_loadout_range_offsets, project_range_to_grid
        from src.sim.stage import StageRepository

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)

        # 1) Ifrit 5-1 straight beam (6 tiles including self) rotates accurately across all 4 directions
        _, ifrit = engine.resolve_loadout("이프리트", skill_slot=2)
        b_if, s_if, b_id, _ = get_loadout_range_offsets(ifrit)
        assert b_id == "5-1" and len(b_if) == 6
        # Facing RIGHT (0) from (2, 1) -> (2, 1)..(2, 6); facing DOWN (1) from (1, 3) -> (1, 3)..(6, 3)
        assert set(project_range_to_grid(2, 1, 0, b_if, 8, 10)) == {(2, c) for c in range(1, 7)}
        assert set(project_range_to_grid(1, 3, 1, b_if, 8, 10)) == {(r, 3) for r in range(1, 7)}

        # 2) SilverAsh S3 (3-12 -> 3-7) & Surtr S3 (1-1 -> +2 forward) & Spot S1 (0-1 -> x-4)
        _, sv3 = engine.resolve_loadout("실버애쉬", skill_slot=3)
        b_sv, s_sv, b_sv_id, s_sv_lbl = get_loadout_range_offsets(sv3)
        assert b_sv_id == "3-12" and s_sv_lbl == "3-7"
        assert len(s_sv) > len(b_sv)

        _, surtr3 = engine.resolve_loadout("수르트", skill_slot=3)
        b_su, s_su, b_su_id, s_su_lbl = get_loadout_range_offsets(surtr3)
        assert b_su_id == "1-1" and len(b_su) == 2
        assert s_su_lbl == "1-1+2" and len(s_su) == 4

        _, spot1 = engine.resolve_loadout("스팟", skill_slot=1)
        b_sp, s_sp, b_sp_id, s_sp_lbl = get_loadout_range_offsets(spot1)
        assert b_sp_id == "0-1" and len(b_sp) == 1
        assert s_sp_lbl == "x-4" and len(s_sp) == 9

        # 3) recommend_tile_placements populates exact base & skill range cells on real map 3-8
        repo = StageRepository()
        st = repo.load_stage("3-8")
        members = [
            RecommendedSquadMember(
                loadout=lo,
                phase=lo.operator.max_phase,
                level=lo.operator.max_level,
                spec_cost=5.0,
                primary_gate_idx=0,
                primary_gate_name="화력/웨이브 처리",
                synergy_scale=1.0,
                role_tag=role,
            )
            for lo, role in ((spot1, "탱커"), (sv3, "근거리/딜러"), (ifrit, "원거리/마딜"))
        ]
        hints = recommend_tile_placements(st, members)
        assert len(hints) == 3
        for h in hints:
            assert len(h.base_range_cells) >= 1
            assert len(h.skill_range_cells) >= 1
            assert (h.row, h.col) in h.base_range_cells or h.base_range_id.startswith("x-")
            if h.loadout.operator.name == "실버애쉬":
                assert len(h.skill_range_cells) > len(h.base_range_cells)

    def test_rarity_is_excluded_from_vectors_and_pure_spec_cost(self) -> None:
        from src.core.config import LOADOUT_GROUPS, STAT_GROUPS, SURFACE_FEATURE_WEIGHTS
        from src.core.roster import compute_operator_spec_cost

        for group_feats in STAT_GROUPS.values():
            assert "rarity" not in group_feats
        for group_feats in LOADOUT_GROUPS.values():
            assert "rarity" not in group_feats
        assert "rarity" not in SURFACE_FEATURE_WEIGHTS

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        _, sv = engine.resolve_loadout("실버애쉬", skill_slot=3)
        op_6 = sv.operator
        op_3_clone = op_6.model_copy(update={"rarity": 3})
        # Pure stat spec_cost must depend ONLY on real in-game stats, never on the rarity sticker!
        assert compute_operator_spec_cost(op_6, op_6.max_phase, op_6.max_level) == pytest.approx(
            compute_operator_spec_cost(op_3_clone, op_6.max_phase, op_6.max_level)
        )
        # Lower promotion/level still monotonically lowers pure stat spec_cost
        assert compute_operator_spec_cost(op_6, 1, 40) < compute_operator_spec_cost(
            op_6, op_6.max_phase, op_6.max_level
        )

    def test_summon_trap_and_tactician_token_placement_with_deploy_limit(self) -> None:
        from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements
        from src.sim.stage import StageRepository

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        repo = StageRepository()
        st = repo.load_stage("3-8")

        picks = [
            (engine.resolve_loadout("씬", skill_slot=2)[1], "원거리/마딜"),
            (engine.resolve_loadout("켈시", skill_slot=3)[1], "힐러"),
            (engine.resolve_loadout("빈스토크", skill_slot=1)[1], "뱅가드"),
            (engine.resolve_loadout("도로시", skill_slot=3)[1], "원거리/마딜"),
        ]
        members = [
            RecommendedSquadMember(
                loadout=lo,
                phase=lo.operator.max_phase,
                level=lo.operator.max_level,
                spec_cost=4.0,
                primary_gate_idx=0,
                primary_gate_name="화력/웨이브 처리",
                synergy_scale=1.0,
                role_tag=role,
            )
            for lo, role in picks
        ]
        hints = recommend_tile_placements(st, members)
        op_hints = [h for h in hints if not h.is_token]
        tok_hints = [h for h in hints if h.is_token]
        assert len(op_hints) == 4
        assert len(tok_hints) >= 5  # Scene lenses + Mon3tr + Beanstalk crab + Dorothy traps

        # Deploy limit strictly respected across operators + deploy-limit-consuming summons
        used_deploy_slots = sum(1 for h in hints if h.uses_deploy_limit)
        assert used_deploy_slots <= st.character_limit

        # All placed tiles (operators + summons + traps) are unique and deployable
        coords = [(h.row, h.col) for h in hints]
        assert len(coords) == len(set(coords))

        # Check specific Arknights summon rules:
        # 1) Kal'tsit's Mon3tr consumes deploy limit & sits inside Kal'tsit's attack range
        kal_op = next(h for h in op_hints if h.loadout.operator.name == "켈시")
        mon3tr = next(h for h in tok_hints if h.loadout.operator.name == "켈시")
        assert mon3tr.uses_deploy_limit is True
        assert (mon3tr.row, mon3tr.col) in (set(kal_op.base_range_cells) | set(kal_op.skill_range_cells))
        assert mon3tr.base_range_id == "1-1"

        # 2) Beanstalk's Metal Crab consumes 0 deploy slots & sits inside Beanstalk's range
        bs_op = next(h for h in op_hints if h.loadout.operator.name == "빈스토크")
        crab = next(h for h in tok_hints if h.loadout.operator.name == "빈스토크")
        assert crab.uses_deploy_limit is False
        assert (crab.row, crab.col) in set(bs_op.base_range_cells)

        # 3) Dorothy's traps consume 0 deploy slots & sit on ground road tiles
        traps = [h for h in tok_hints if h.loadout.operator.name == "도로시"]
        assert len(traps) == 2
        assert all(t.uses_deploy_limit is False and t.role_tag == "함정" for t in traps)

    def test_battle_simulator_real_stage_clear_and_leak_detection(self) -> None:
        from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements
        from src.sim.battle_sim import extract_battle_schedule, simulate_stage_battle
        from src.sim.stage import StageRepository

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        repo = StageRepository()
        st = repo.load_stage("1-7")
        lvl = repo.load_level_json_for_stage("1-7")
        assert lvl is not None

        sched = extract_battle_schedule(st, lvl)
        assert len(sched.spawns) >= 35
        assert len(sched.routes) >= 1

        # 1) Empty squad must fail with leak events
        res_empty = simulate_stage_battle(st, [], level_json=lvl)
        assert res_empty.cleared is False
        assert res_empty.life_points_left == 0
        assert res_empty.leaked_count >= st.max_life_point
        assert any(e.kind == "LEAK" for e in res_empty.events)

        # 2) Strong balanced squad must 3-star clear 1-7 with monotonic frame timeline
        picks = [
            ("이네스", 3, "뱅가드"),
            ("사리아", 3, "탱커"),
            ("무에나", 3, "근거리/딜러"),
            ("켈시", 3, "힐러/유지"),
            ("에이야퍄들라", 3, "원거리/마딜"),
            ("엑시아", 3, "대공/원딜"),
        ]
        members = []
        for nm, sk, role in picks:
            _, lo = engine.resolve_loadout(nm, skill_slot=sk)
            members.append(
                RecommendedSquadMember(
                    loadout=lo,
                    phase=lo.operator.max_phase,
                    level=lo.operator.max_level,
                    spec_cost=10.0,
                    primary_gate_idx=0,
                    primary_gate_name="화력/웨이브 처리",
                    synergy_scale=1.0,
                    role_tag=role,
                )
            )
        placements = recommend_tile_placements(st, members, use_transformer=False)
        res = simulate_stage_battle(st, placements, level_json=lvl)
        assert res.cleared is True
        assert res.stars == 3
        assert res.leaked_count == 0
        assert res.enemies_killed == res.total_enemies
        assert len(res.frames) >= 20
        times = [f.time_sec for f in res.frames]
        assert times == sorted(times)
        assert any(len(f.enemies) > 0 and len(f.allies) > 0 for f in res.frames)

    def test_battle_simulator_summons_traps_and_boss_phase_revive(self) -> None:
        from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements
        from src.sim.battle_sim import simulate_stage_battle
        from src.sim.stage import StageRepository

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        repo = StageRepository()

        # 1) Summoner + Tactician + Trapmaster on 1-7
        st_17 = repo.load_stage("1-7")
        lvl_17 = repo.load_level_json_for_stage("1-7")
        tok_picks = [
            ("빈스토크", 1, "뱅가드"),
            ("켈시", 3, "힐러/유지"),
            ("도로시", 3, "원거리/마딜"),
        ]
        tok_members = []
        for nm, sk, role in tok_picks:
            _, lo = engine.resolve_loadout(nm, skill_slot=sk)
            tok_members.append(
                RecommendedSquadMember(
                    loadout=lo,
                    phase=lo.operator.max_phase,
                    level=lo.operator.max_level,
                    spec_cost=6.0,
                    primary_gate_idx=0,
                    primary_gate_name="화력/웨이브 처리",
                    synergy_scale=1.0,
                    role_tag=role,
                )
            )
        tok_placements = recommend_tile_placements(st_17, tok_members)
        res_tok = simulate_stage_battle(st_17, tok_placements, level_json=lvl_17)
        assert res_tok.enemies_killed > 10
        assert any(e.kind == "DEPLOY" and "Mon3tr" in e.actor for e in res_tok.events)
        assert any(e.kind == "DEPLOY" and "DP 0" in e.detail for e in res_tok.events)

        # 2) Boss Phase 2 Revive on 7-18 (Patriot)
        from src.sim.battle_sim import make_stage_card_hint

        st_718 = repo.load_stage("7-18")
        lvl_718 = repo.load_level_json_for_stage("7-18")
        meta_picks = [
            ("이네스", 3, "뱅가드"),
            ("사리아", 3, "탱커"),
            ("무에나", 3, "근거리/딜러"),
            ("수르트", 3, "근거리/딜러"),
            ("켈시", 3, "힐러/유지"),
            ("나이팅게일", 3, "힐러/유지"),
            ("위셔델", 3, "대공/원딜"),
            ("에이야퍄들라", 3, "원거리/마딜"),
        ]
        meta_members = []
        for nm, sk, role in meta_picks:
            _, lo = engine.resolve_loadout(nm, skill_slot=sk)
            meta_members.append(
                RecommendedSquadMember(
                    loadout=lo,
                    phase=lo.operator.max_phase,
                    level=lo.operator.max_level,
                    spec_cost=10.0,
                    primary_gate_idx=0,
                    primary_gate_name="보스 돌파",
                    synergy_scale=1.0,
                    role_tag=role,
                )
            )
        meta_pl = recommend_tile_placements(st_718, meta_members, use_transformer=False)
        used_718 = {(p.row, p.col) for p in meta_pl}
        mines_718 = [
            make_stage_card_hint("trap_012_mine", r, c)
            for r, c in [(1, 10), (1, 9), (1, 8), (1, 7), (2, 7), (3, 7), (4, 7), (5, 7)]
            if (r, c) not in used_718 and st_718.tile_grid[r][c].buildable_type in ("MELEE", "ALL")
        ]
        res_718 = simulate_stage_battle(st_718, list(meta_pl) + mines_718, level_json=lvl_718)
        assert any(e.kind == "BOSS_SPAWN" for e in res_718.events)
        assert any(e.kind == "REVIVE" for e in res_718.events)
        assert res_718.cleared is True

    def test_battle_simulator_deploy_order_and_tactical_retreat_redeploy_cycle(self) -> None:
        from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements
        from src.sim.battle_sim import compute_default_deploy_order, simulate_stage_battle
        from src.sim.stage import StageRepository

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        repo = StageRepository()
        st = repo.load_stage("1-7")
        lvl = repo.load_level_json_for_stage("1-7")

        picks = [
            ("바닐라", 1, "뱅가드"),
            ("사리아", 3, "탱커"),
            ("에이야퍄들라", 3, "원거리/마딜"),
            ("특사스", 3, "근거리/딜러"),
        ]
        members = []
        for nm, sk, role in picks:
            try:
                _, lo = engine.resolve_loadout(nm, skill_slot=sk)
            except Exception:
                _, lo = engine.resolve_loadout("텍사스 디 오메르토사", skill_slot=sk)
            members.append(
                RecommendedSquadMember(
                    loadout=lo,
                    phase=lo.operator.max_phase,
                    level=lo.operator.max_level,
                    spec_cost=8.0,
                    primary_gate_idx=0,
                    primary_gate_name="화력/웨이브 처리",
                    synergy_scale=1.0,
                    role_tag=role,
                )
            )
        base_pl = compute_default_deploy_order(st, recommend_tile_placements(st, members), level_json=lvl)
        ops = [p for p in base_pl if not p.is_token]

        # 1) t=0.0s must start with empty field (before DP spending) and populate next_deploy_label
        res_default = simulate_stage_battle(st, ops, level_json=lvl, respect_input_order=True)
        assert res_default.frames[0].time_sec == 0.0
        assert len(res_default.frames[0].allies) == 0
        assert res_default.frames[0].next_deploy_label != ""

        # 2) Reversing explicit deploy order must change actual DEPLOY order
        custom_ops = [ops[1], ops[0]] + ops[2:]
        res_custom = simulate_stage_battle(st, custom_ops, level_json=lvl, respect_input_order=True)
        dep_def = [e.actor for e in res_default.events if e.kind == "DEPLOY"][:2]
        dep_cus = [e.actor for e in res_custom.events if e.kind == "DEPLOY"][:2]
        assert dep_def != dep_cus
        assert dep_cus[0] == dep_def[1]

        # 3) Explicit swap_out & after_skill retreat policies trigger DP refund & 1.5x redeploy
        vg = next(p for p in ops if p.loadout.operator.name == "바닐라")
        exec_op = next(p for p in ops if "텍사스" in p.loadout.operator.name)
        policies = {
            (vg.row, vg.col): "swap_out",
            (exec_op.row, exec_op.col): "after_skill",
        }
        res_ret = simulate_stage_battle(
            st,
            ops,
            level_json=lvl,
            respect_input_order=True,
            retreat_policies=policies,
        )
        assert res_ret.retreats >= 1
        assert any(e.kind == "RETREAT" and "DP +" in e.detail for e in res_ret.events)
        assert any(e.kind == "REDEPLOY" for e in res_ret.events)

    def test_enemy_level_delta_inheritance_and_ranged_splash_aoe(self) -> None:
        from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements
        from src.sim.battle_sim import compute_default_deploy_order, simulate_stage_battle
        from src.sim.stage import StageRepository

        engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        repo = StageRepository()

        # 1) 3-8 level-1 delta inheritance: Skullshatterer & Yokai must NOT lose level-0 attributes!
        st38 = repo.load_stage("3-8")
        by_id = {e.enemy_id: e for e in st38.enemies.entries}
        skul = by_id["enemy_1500_skulsr"]
        assert skul.apply_way == "ALL"
        assert skul.range_radius == pytest.approx(2.6)
        assert skul.splash_radius >= 1.4
        assert skul.splash_def_down_pct == pytest.approx(0.5)
        assert skul.enrage_hp_ratio == pytest.approx(0.5)
        assert skul.enrage_atk_bonus == pytest.approx(0.5)
        assert "광역/스플래시" in skul.gimmick_tags

        yokai = by_id["enemy_1005_yokai"]
        assert yokai.motion == "FLY"
        assert yokai.apply_way == "NONE"
        assert yokai.atk == 0.0

        # 2) 7-18 Guerrilla Mortar splash & 4-10 FrostNova periodic AoE skill extraction
        st718 = repo.load_stage("7-18")
        mortar = next(e for e in st718.enemies.entries if e.enemy_id == "enemy_1082_soticn")
        assert mortar.apply_way == "RANGED"
        assert mortar.range_radius == pytest.approx(15.0)
        assert mortar.splash_radius >= 1.4

        # 3) Simulate 3-8 and verify Skullshatterer's ranged grenades produce live splash blasts & hit allies
        lvl38 = repo.load_level_json_for_stage("3-8")
        picks = [
            ("이네스", 3, "뱅가드"),
            ("사리아", 3, "탱커"),
            ("에이야퍄들라", 2, "원거리/마딜"),
            ("엑시아", 3, "대공/원딜"),
            ("프틸롭시스", 2, "힐러"),
        ]
        members = []
        for nm, sk, role in picks:
            _, lo = engine.resolve_loadout(nm, skill_slot=sk)
            members.append(
                RecommendedSquadMember(
                    loadout=lo,
                    phase=lo.operator.max_phase,
                    level=lo.operator.max_level,
                    spec_cost=8.0,
                    primary_gate_idx=0,
                    primary_gate_name="보스 돌파",
                    synergy_scale=1.0,
                    role_tag=role,
                )
            )
        pl = compute_default_deploy_order(st38, recommend_tile_placements(st38, members), level_json=lvl38)
        res = simulate_stage_battle(st38, pl, level_json=lvl38, respect_input_order=True)
        # Skullshatterer fires ranged splash grenades before being blocked -> visible blast rings in frames!
        assert any(any(b.actor == "스컬슈레더" for b in fr.blasts) for fr in res.frames)
