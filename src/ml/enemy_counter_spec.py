"""Enemy-to-Operator Counter-Spec Views & Deconfounded Lift Attribution Engine.

Bridges the information bottleneck between fine-grained parsed game data (`StageEnemyEntry`,
`OperatorLoadout`) and Stonefish's ML models without breaking legacy checkpoint dimensions:

  1. `extract_operator_counter_spec(loadout)` -> 36-dim interpretable Operator Counter-Spec View
     exposing previously missing/collapsed axes (hits/sec, Arts/True/Elemental split,
     DEF/RES shred & ignore, stealth reveal vs self-stealth, silence, status resist/cleanse,
     fine-grained CC types, immortal/shield, fast-redeploy, summon, shift).
  2. `extract_enemy_gimmick_vector(entry)` -> 32-dim Extended Enemy Gimmick Vector exposing
     high-frequency parsed enemy mechanics (unblockable/multi-block, summon/split, ally CC,
     cold/freeze, death boom, DR/refraction, self-heal, hit-count HP/shield, revive, evasion,
     CC immunities, devour/reflect).
  3. `analyze_enemy_counter_specs(...)` -> Data-driven discovery of which operators perform
     disproportionately well against each specific enemy using:
       - Smoothed Log-Lift (PMI) over clear records
       - Terrain- & Co-occurrence-Deconfounded Ridge Regression (`[enemies | terrain] -> op pick rate`)
       - Contrastive Counter-Spec Prototype extraction & axis-explanation audit (flags enemies
         whose counter picks are not yet explained by the current 36 spec axes).

Headless-safe: pure NumPy + standard library, zero PyQt5 or external NLP dependency.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.core.config import ARTIFACTS_DIR
from src.ml.clear_records import ClearRecord, ClearRecordStore
from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.sim.stage import StageEnemyEntry, StageProfile, StageRepository

# ------------------------------------------------------------------ 36-dim Operator Counter-Spec View
COUNTER_SPEC_AXES: tuple[str, ...] = (
    # Offense & Hit Profile (8)
    "single_dps",
    "multi_dps",
    "atk_per_hit",
    "hits_per_sec",
    "max_targets",
    "is_arts",
    "is_true",
    "is_elemental",
    # Penetration & Debuff (4)
    "enemy_def_shred",
    "enemy_res_shred",
    "enemy_def_ignore",
    "enemy_res_ignore",
    # Range & Deployment Mobility (6)
    "is_ranged",
    "air_priority",
    "high_ground_melee",
    "range_tiles",
    "cap_fast_redeploy",
    "cap_shift",
    # Survivability & Tanking (6)
    "active_hp",
    "active_def",
    "active_res",
    "eff_block",
    "cap_immortal",
    "cap_shield",
    # Sustain & Anti-Status (4)
    "cap_healing",
    "cap_self_heal",
    "cap_elemental_heal",
    "cap_status_resist",
    # Stealth, Silence, Summon, Utility & Fine-grained CC (8)
    "cap_stealth_reveal",
    "cap_self_stealth",
    "cap_silence",
    "cap_summon",
    "cap_dp_gen",
    "cap_slow",
    "cap_cc_stun_bind",
    "cap_cc_freeze_sleep_lev",
)

COUNTER_SPEC_DIM = len(COUNTER_SPEC_AXES)  # 36

COUNTER_SPEC_KR: dict[str, str] = {
    "single_dps": "단일 DPS",
    "multi_dps": "광역 DPS",
    "atk_per_hit": "단발 타점",
    "hits_per_sec": "초당 타수(연타)",
    "max_targets": "동시 타겟 수",
    "is_arts": "마법 대미지",
    "is_true": "트루 대미지",
    "is_elemental": "원소 대미지",
    "enemy_def_shred": "방어력 감소",
    "enemy_res_shred": "마법 저항 감소",
    "enemy_def_ignore": "방어력 무시",
    "enemy_res_ignore": "마법 저항 무시",
    "is_ranged": "원거리 배치",
    "air_priority": "대공 우선",
    "high_ground_melee": "고지대 근거리",
    "range_tiles": "공격 사거리",
    "cap_fast_redeploy": "쾌속부활",
    "cap_shift": "강제이동",
    "active_hp": "최대 HP",
    "active_def": "방어력",
    "active_res": "마법 저항",
    "eff_block": "저지 수",
    "cap_immortal": "불사/버티기",
    "cap_shield": "실드/보호막",
    "cap_healing": "아군 치유",
    "cap_self_heal": "자가 치유",
    "cap_elemental_heal": "원소 손상 회복",
    "cap_status_resist": "상태이상 저항/정화",
    "cap_stealth_reveal": "은신 감지",
    "cap_self_stealth": "자가 은신/위장",
    "cap_silence": "침묵(특수능력 무효화)",
    "cap_summon": "소환/장치",
    "cap_dp_gen": "코스트 수급",
    "cap_slow": "감속/정지",
    "cap_cc_stun_bind": "기절/속박 CC",
    "cap_cc_freeze_sleep_lev": "빙결/수면/공중부양 CC",
}

# ------------------------------------------------------------------ 32-dim Extended Enemy Gimmick Vector
ENEMY_GIMMICK_AXES: tuple[str, ...] = (
    # Base threat (8)
    "is_boss",
    "is_elite",
    "log_hp",
    "atk_norm",
    "def_norm",
    "res_norm",
    "mass_norm",
    "move_speed_norm",
    # Targeting & Motion (5)
    "is_fly",
    "is_ranged",
    "is_unblockable",
    "is_multi_block",
    "has_taunt",
    # Damage & Status Output (7)
    "deals_arts",
    "deals_true",
    "deals_elemental",
    "inflicts_stun_bind",
    "inflicts_cold_freeze",
    "has_death_boom",
    "has_aura_or_dot",
    # Defense & Survival Gimmicks (7)
    "is_stealth",
    "has_silenceable",
    "has_hit_count_or_shield",
    "has_evasion",
    "has_dr_or_refraction",
    "has_phase_revive",
    "has_self_or_ally_heal",
    # Special & Immunities (5)
    "has_summon_or_split",
    "has_devour_or_reflect",
    "cc_immune_ratio",
    "stun_immune",
    "silence_immune",
)

ENEMY_GIMMICK_DIM = len(ENEMY_GIMMICK_AXES)  # 32


def extract_operator_counter_spec(loadout: OperatorLoadout) -> np.ndarray:
    """Build the normalized 36-dim Operator Counter-Spec vector for one `OperatorLoadout`."""
    f = loadout.features
    is_pure_heal = f.get("active_is_heal", 0.0) >= 0.5
    eff_block = max(f.get("active_block", 0.0), f.get("inactive_block", 0.0)) + f.get("token_block", 0.0)

    single_dps = 0.0 if is_pure_heal else min(1.0, math.log1p(max(0.0, f.get("combined_cycle_dps", 0.0))) / 8.0)
    multi_dps = 0.0 if is_pure_heal else min(1.0, math.log1p(max(0.0, f.get("cycle_multi_dps", 0.0))) / 9.2)
    atk_per_hit = 0.0 if is_pure_heal else min(1.0, math.log1p(max(0.0, f.get("active_atk_per_hit", 0.0))) / 8.4)
    hits_per_sec = min(1.0, max(0.0, f.get("hits_per_sec", 0.0)) / 4.0)
    max_targets = min(1.0, max(0.0, f.get("max_targets", 1.0) - 1.0) / 5.0)
    range_tiles = min(1.0, max(0.0, f.get("active_range_tiles", 0.0)) / 18.0)

    hp_norm = min(1.0, (f.get("active_hp", 0.0) + 0.5 * f.get("token_hp", 0.0)) / 5000.0)
    def_norm = min(1.0, (f.get("active_def", 0.0) + 0.4 * f.get("token_def", 0.0)) / 1200.0)
    res_norm = min(1.0, max(f.get("active_res", 0.0), f.get("inactive_res", 0.0)) / 60.0)
    blk_norm = min(1.0, eff_block / 3.0)

    cc_stun_bind = max(f.get("cap_cc_stun", 0.0), f.get("cap_cc_bind", 0.0))
    cc_fsl = max(
        f.get("cap_cc_freeze", 0.0),
        f.get("cap_cc_sleep", 0.0),
        f.get("cap_cc_levitate", 0.0),
    )

    return np.array(
        [
            single_dps,
            multi_dps,
            atk_per_hit,
            hits_per_sec,
            max_targets,
            1.0 if f.get("active_is_arts", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("active_is_true", 0.0) >= 0.5 else 0.0,
            1.0 if (f.get("active_is_elemental", 0.0) >= 0.5 or f.get("cap_elemental", 0.0) >= 0.5) else 0.0,
            1.0 if f.get("enemy_def_shred", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("enemy_res_shred", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("enemy_def_ignore", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("enemy_res_ignore", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("is_ranged", 0.0) >= 0.5 else 0.0,
            1.0 if (f.get("air_priority", 0.0) >= 0.5 or f.get("can_takeoff", 0.0) >= 0.5) else 0.0,
            1.0 if f.get("high_ground_melee", 0.0) >= 0.5 else 0.0,
            range_tiles,
            1.0 if f.get("cap_fast_redeploy", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("cap_shift", 0.0) >= 0.5 else 0.0,
            hp_norm,
            def_norm,
            res_norm,
            blk_norm,
            1.0 if (f.get("cap_immortal", 0.0) >= 0.5 or f.get("has_substitute", 0.0) >= 0.5) else 0.0,
            1.0 if f.get("cap_shield", 0.0) >= 0.5 else 0.0,
            1.0 if (f.get("cap_healing", 0.0) >= 0.5 or f.get("hybrid_healer", 0.0) >= 0.5) else 0.0,
            1.0 if f.get("cap_self_heal", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("cap_elemental_heal", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("cap_status_resist", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("cap_stealth_reveal", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("cap_self_stealth", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("cap_silence", 0.0) >= 0.5 else 0.0,
            1.0 if (f.get("cap_summon", 0.0) >= 0.5 or f.get("has_combat_summon", 0.0) >= 0.5 or f.get("has_trap_token", 0.0) >= 0.5) else 0.0,
            1.0 if f.get("cap_dp_gen", 0.0) >= 0.5 else 0.0,
            1.0 if f.get("cap_slow", 0.0) >= 0.5 else 0.0,
            1.0 if cc_stun_bind >= 0.5 else 0.0,
            1.0 if cc_fsl >= 0.5 else 0.0,
        ],
        dtype=np.float32,
    )


def extract_enemy_gimmick_vector(entry: StageEnemyEntry) -> np.ndarray:
    """Build the 32-dim Extended Enemy Gimmick Vector directly from a `StageEnemyEntry`."""
    imm_flags = (
        entry.stun_immune,
        entry.silence_immune,
        entry.sleep_immune,
        entry.frozen_immune,
        entry.levitate_immune,
        entry.feared_immune,
    )
    cc_imm_ratio = sum(1.0 for x in imm_flags if x) / float(len(imm_flags))

    has_hit_shield = (
        entry.takes_one_damage_per_hit
        or entry.barrier_hp > 0.0
        or entry.enemy_shield_stacks > 0
    )
    has_evasion = (
        entry.phys_hitrate < 0.99
        or entry.arts_hitrate < 0.99
        or entry.evade_duration_sec > 0.0
    )
    has_dr_ref = entry.damage_reduction > 0.0 or entry.refraction_res > 0.0
    has_death_boom = (
        entry.death_boom_atk_scale > 0.0
        or entry.boom_aura is not None
        or entry.explode_on_block_scale > 0.0
        or entry.self_destruct_on_attack
    )
    has_aura_dot = (
        entry.aura_dps > 0.0
        or entry.storm_aura_dps > 0.0
        or entry.dot_skill_dps > 0.0
        or entry.drown_dps > 0.0
    )
    has_self_heal = entry.hp_recovery_per_sec > 0.0 or entry.is_enemy_healer
    has_summon_split = entry.death_spawn_count > 0 or entry.summon_count > 0
    has_devour_reflect = entry.can_devour_blocker or entry.reflect_damage_scale > 0.0

    return np.array(
        [
            1.0 if entry.level_type == "BOSS" else 0.0,
            1.0 if entry.level_type == "ELITE" else 0.0,
            min(1.0, math.log1p(max(0.0, entry.max_hp)) / 11.5),
            min(1.0, max(0.0, entry.atk) / 2000.0),
            min(1.0, max(0.0, entry.defense) / 1500.0),
            min(1.0, max(0.0, entry.magic_resistance) / 100.0),
            min(1.0, max(0.0, float(entry.mass_level)) / 6.0),
            min(1.0, max(0.0, entry.move_speed) / 2.0),
            1.0 if entry.motion == "FLY" else 0.0,
            1.0 if entry.apply_way in ("RANGED", "ALL") else 0.0,
            1.0 if (entry.block_cost == 0 or entry.unblockable_on_creep) else 0.0,
            1.0 if entry.block_cost >= 2 else 0.0,
            1.0 if entry.taunt_level > 0 else 0.0,
            1.0 if entry.deals_arts else 0.0,
            1.0 if entry.deals_true_damage else 0.0,
            1.0 if entry.deals_elemental else 0.0,
            1.0 if (entry.stun_on_hit_sec > 0.0 or entry.bind_duration > 0.0 or entry.elk_charge_stun > 0.0) else 0.0,
            1.0 if (entry.cold_duration > 0.0 or entry.freeze_on_death_sec > 0.0) else 0.0,
            1.0 if has_death_boom else 0.0,
            1.0 if has_aura_dot else 0.0,
            1.0 if (entry.is_stealth or entry.stealth_on_creep or entry.stealth_on_polluted) else 0.0,
            1.0 if entry.has_silenceable_ability else 0.0,
            1.0 if has_hit_shield else 0.0,
            1.0 if has_evasion else 0.0,
            1.0 if has_dr_ref else 0.0,
            1.0 if entry.has_phase_revive else 0.0,
            1.0 if has_self_heal else 0.0,
            1.0 if has_summon_split else 0.0,
            1.0 if has_devour_reflect else 0.0,
            float(cc_imm_ratio),
            1.0 if entry.stun_immune else 0.0,
            1.0 if entry.silence_immune else 0.0,
        ],
        dtype=np.float32,
    )


# ------------------------------------------------------------------ Data-Driven Lift & Spec Attribution
@dataclass(frozen=True)
class EnemyCounterOpMatch:
    char_id: str
    name: str
    log_lift: float
    ridge_beta: float
    combined_score: float
    pick_rate_on_enemy: float
    base_pick_rate: float


@dataclass(frozen=True)
class EnemyCounterProfile:
    enemy_id: str
    name: str
    level_type: str
    stage_count: int
    top_counter_ops: tuple[EnemyCounterOpMatch, ...]
    counter_spec_delta: np.ndarray  # shape (COUNTER_SPEC_DIM,)
    top_spec_axes: tuple[tuple[str, float], ...]  # [(axis_kr, delta), ...]
    spec_explained_corr: float  # correlation between (s_o . delta) and ridge_beta across ops
    ability_texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnemyCounterAuditReport:
    stages_analyzed: int
    records_analyzed: int
    operators_analyzed: int
    enemies_analyzed: int
    mean_explained_corr: float
    profiles: tuple[EnemyCounterProfile, ...]
    low_explanation_enemies: tuple[EnemyCounterProfile, ...]


def _build_char_counter_spec_matrix(
    loadout_engine: LoadoutSimilarityEngine,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Aggregate max-pooled 36-dim counter spec per `char_id` across its skills."""
    by_char: dict[str, list[np.ndarray]] = {}
    names: dict[str, str] = {}
    for lo in loadout_engine.bundle.loadouts:
        cid = lo.operator.char_id
        names[cid] = lo.operator.name
        by_char.setdefault(cid, []).append(extract_operator_counter_spec(lo))
    out: dict[str, np.ndarray] = {}
    for cid, vecs in by_char.items():
        # Mean across skills for continuous DPS/stats, max for binary gimmick capabilities
        stacked = np.stack(vecs, axis=0)
        mean_v = stacked.mean(axis=0)
        max_v = stacked.max(axis=0)
        # Indices 0..4 (DPS/targets) & 15, 18..21 (range/HP/DEF/RES/block) use mean; flags use max
        cont_idx = [0, 1, 2, 3, 4, 15, 18, 19, 20, 21]
        merged = max_v.copy()
        merged[cont_idx] = mean_v[cont_idx]
        out[cid] = merged.astype(np.float32)
    return out, names


def _resolve_cached_stage_profiles(
    stage_ids: Sequence[str],
    stage_repo: StageRepository,
) -> dict[str, StageProfile]:
    """Load only stages whose level JSON is already cached locally (zero network calls)."""
    cached: dict[str, StageProfile] = {}
    for sid in stage_ids:
        if not stage_repo.is_stage_cached(sid):
            continue
        try:
            cached[sid] = stage_repo.load_stage(sid)
        except Exception:
            continue
    return cached


def analyze_enemy_counter_specs(
    records: Sequence[ClearRecord],
    *,
    stage_repo: StageRepository | None = None,
    loadout_engine: LoadoutSimilarityEngine | None = None,
    stage_profiles: Mapping[str, StageProfile] | None = None,
    min_enemy_stages: int = 4,
    min_op_stages: int = 8,
    ridge_lambda: float = 12.0,
    top_k_ops: int = 6,
    top_k_axes: int = 5,
) -> EnemyCounterAuditReport:
    """Compute deconfounded enemy-to-operator Lift + Contrastive Counter-Spec prototypes.

    For every enemy appearing in at least `min_enemy_stages` cleared stages:
      1. Computes smoothed Log-Lift (PMI) against global operator pick rates.
      2. Fits a multi-output Ridge regression `[enemy_presence | terrain_covariates] -> op_pick_rate`
         to control for map terrain (holes, hazards, fly routes, tile ratios) and co-occurring enemies.
      3. Extracts the contrastive 36-dim Counter-Spec Prototype from each enemy's top counter ops
         and measures how well our 36 axes explain the deconfounded operator advantage (`spec_explained_corr`).
    """
    le = loadout_engine or LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    char_specs, char_names = _build_char_counter_spec_matrix(le)

    # Group cleared records by stage_id
    by_stage: dict[str, list[ClearRecord]] = {}
    for rec in records:
        if not rec.cleared or not rec.squad:
            continue
        by_stage.setdefault(rec.stage_id, []).append(rec)

    if stage_profiles is not None:
        stages = {sid: stage_profiles[sid] for sid in by_stage if sid in stage_profiles}
    else:
        repo = stage_repo or StageRepository()
        stages = _resolve_cached_stage_profiles(sorted(by_stage.keys()), repo)

    stage_ids = sorted(stages.keys())
    n_stages = len(stage_ids)
    if n_stages == 0:
        return EnemyCounterAuditReport(
            stages_analyzed=0,
            records_analyzed=0,
            operators_analyzed=0,
            enemies_analyzed=0,
            mean_explained_corr=0.0,
            profiles=(),
            low_explanation_enemies=(),
        )

    # 1) Collect per-stage operator pick rates & enemy presence
    op_stage_hits: dict[str, int] = {}
    enemy_stage_hits: dict[str, int] = {}
    enemy_meta: dict[str, StageEnemyEntry] = {}
    stage_op_rates: list[dict[str, float]] = []
    stage_enemy_sets: list[set[str]] = []
    n_records_used = 0

    for sid in stage_ids:
        recs = by_stage[sid]
        n_r = len(recs)
        n_records_used += n_r
        op_counts: dict[str, int] = {}
        for rec in recs:
            seen_in_rec: set[str] = set()
            for m in rec.squad:
                cid = m.char_id
                if cid in char_specs and cid not in seen_in_rec:
                    seen_in_rec.add(cid)
                    op_counts[cid] = op_counts.get(cid, 0) + 1
        rates = {cid: cnt / float(n_r) for cid, cnt in op_counts.items()}
        stage_op_rates.append(rates)
        for cid in rates:
            op_stage_hits[cid] = op_stage_hits.get(cid, 0) + 1

        st = stages[sid]
        e_set: set[str] = set()
        for ent in st.enemies.entries:
            if ent.is_untargetable:
                continue
            eid = ent.enemy_id
            e_set.add(eid)
            if eid not in enemy_meta or ent.max_hp > enemy_meta[eid].max_hp:
                enemy_meta[eid] = ent
        stage_enemy_sets.append(e_set)
        for eid in e_set:
            enemy_stage_hits[eid] = enemy_stage_hits.get(eid, 0) + 1

    active_ops = sorted(cid for cid, cnt in op_stage_hits.items() if cnt >= min_op_stages)
    active_enemies = sorted(eid for eid, cnt in enemy_stage_hits.items() if cnt >= min_enemy_stages)
    n_ops = len(active_ops)
    n_en = len(active_enemies)

    if n_ops == 0 or n_en == 0:
        return EnemyCounterAuditReport(
            stages_analyzed=n_stages,
            records_analyzed=n_records_used,
            operators_analyzed=n_ops,
            enemies_analyzed=n_en,
            mean_explained_corr=0.0,
            profiles=(),
            low_explanation_enemies=(),
        )

    op_to_idx = {cid: i for i, cid in enumerate(active_ops)}
    en_to_idx = {eid: i for i, eid in enumerate(active_enemies)}

    # 2) Build matrices Y (S, O) and X = [X_enemy (S, E) | X_terrain (S, 7)]
    Y = np.zeros((n_stages, n_ops), dtype=np.float64)
    X_en = np.zeros((n_stages, n_en), dtype=np.float64)
    X_ter = np.zeros((n_stages, 7), dtype=np.float64)

    for s_idx, sid in enumerate(stage_ids):
        for cid, rate in stage_op_rates[s_idx].items():
            o_idx = op_to_idx.get(cid)
            if o_idx is not None:
                Y[s_idx, o_idx] = rate
        for eid in stage_enemy_sets[s_idx]:
            e_idx = en_to_idx.get(eid)
            if e_idx is not None:
                X_en[s_idx, e_idx] = 1.0
        st = stages[sid]
        t = st.tiles
        X_ter[s_idx] = [
            t.melee_ratio,
            t.ranged_ratio,
            min(1.0, t.hole_tiles / 4.0),
            min(1.0, t.hazard_tiles / 10.0),
            1.0 if (st.fly_route_count > 0 or st.enemies.aerial_count > 0) else 0.0,
            min(1.0, st.initial_cost / 25.0),
            min(1.0, st.character_limit / 12.0),
        ]

    # Global operator pick rates & smoothed Log-Lift
    base_rate = Y.mean(axis=0)  # (O,)
    en_counts = X_en.sum(axis=0).clip(min=1.0)  # (E,)
    cond_rate = (X_en.T @ Y) / en_counts[:, None]  # (E, O)
    eps = 0.015
    log_lift = np.log((cond_rate + eps) / (base_rate[None, :] + eps))  # (E, O)

    # Multi-output Ridge Regression controlling for terrain & co-occurring enemies
    X = np.hstack([X_en, X_ter])  # (S, E + 7)
    X_c = X - X.mean(axis=0, keepdims=True)
    Y_c = Y - Y.mean(axis=0, keepdims=True)
    p = X_c.shape[1]
    gram = X_c.T @ X_c + ridge_lambda * np.eye(p, dtype=np.float64)
    beta_all = np.linalg.solve(gram, X_c.T @ Y_c)  # (E + 7, O)
    beta_en = beta_all[:n_en, :]  # (E, O)

    # 3) Operator spec matrix S_op (O, D) standardized for contrastive attribution
    S_op = np.stack([char_specs[cid] for cid in active_ops], axis=0).astype(np.float64)  # (O, D)
    s_mean = S_op.mean(axis=0)
    s_std = np.where(S_op.std(axis=0) > 1e-6, S_op.std(axis=0), 1.0)
    S_z = (S_op - s_mean[None, :]) / s_std[None, :]

    profiles: list[EnemyCounterProfile] = []
    for e_idx, eid in enumerate(active_enemies):
        ent = enemy_meta[eid]
        ll = log_lift[e_idx]
        rb = beta_en[e_idx]
        # Combine positive ridge beta (deconfounded) + positive log-lift (relative rarity boost)
        rb_scale = max(1e-6, float(np.std(rb)))
        ll_scale = max(1e-6, float(np.std(ll)))
        comb = 0.65 * (rb / rb_scale) + 0.35 * (ll / ll_scale)

        top_idx = np.argsort(-comb)[:top_k_ops]
        top_matches: list[EnemyCounterOpMatch] = []
        weights = np.zeros(len(top_idx), dtype=np.float64)
        for rank_i, o_i in enumerate(top_idx):
            o_int = int(o_i)
            cid = active_ops[o_int]
            w = max(0.0, float(comb[o_int]))
            weights[rank_i] = w
            top_matches.append(
                EnemyCounterOpMatch(
                    char_id=cid,
                    name=char_names.get(cid, cid),
                    log_lift=round(float(ll[o_int]), 4),
                    ridge_beta=round(float(rb[o_int]), 4),
                    combined_score=round(float(comb[o_int]), 4),
                    pick_rate_on_enemy=round(float(cond_rate[e_idx, o_int]), 4),
                    base_pick_rate=round(float(base_rate[o_int]), 4),
                )
            )

        if weights.sum() > 1e-6:
            w_norm = weights / weights.sum()
            delta = (w_norm[:, None] * S_z[top_idx]).sum(axis=0)  # (D,)
        else:
            delta = np.zeros(COUNTER_SPEC_DIM, dtype=np.float64)

        # Measure how well the 36-dim spec delta explains the deconfounded advantage across ALL ops
        pred_adv = S_z @ delta
        if float(np.std(pred_adv)) > 1e-8 and float(np.std(rb)) > 1e-8:
            corr = float(np.corrcoef(pred_adv, rb)[0, 1])
        else:
            corr = 0.0

        top_ax_idx = np.argsort(-delta)[:top_k_axes]
        top_axes = tuple(
            (COUNTER_SPEC_KR[COUNTER_SPEC_AXES[int(ax)]], round(float(delta[int(ax)]), 3))
            for ax in top_ax_idx
            if float(delta[int(ax)]) > 0.15
        )
        ab_texts = tuple(a.text for a in ent.abilities[:4] if a.text)

        profiles.append(
            EnemyCounterProfile(
                enemy_id=eid,
                name=ent.name,
                level_type=ent.level_type,
                stage_count=int(enemy_stage_hits[eid]),
                top_counter_ops=tuple(top_matches),
                counter_spec_delta=delta.astype(np.float32),
                top_spec_axes=top_axes,
                spec_explained_corr=round(corr, 4),
                ability_texts=ab_texts,
            )
        )

    # Sort profiles by strongest counter specificity (top-1 combined score)
    profiles.sort(
        key=lambda p: (
            1 if p.level_type in ("BOSS", "ELITE") else 0,
            p.top_counter_ops[0].combined_score if p.top_counter_ops else 0.0,
        ),
        reverse=True,
    )
    mean_corr = float(np.mean([p.spec_explained_corr for p in profiles])) if profiles else 0.0
    low_exp = tuple(
        sorted(
            [
                p
                for p in profiles
                if p.stage_count >= max(min_enemy_stages, 6)
                and p.top_counter_ops
                and p.top_counter_ops[0].combined_score >= 2.5
                and p.spec_explained_corr < 0.25
            ],
            key=lambda p: p.spec_explained_corr,
        )[:20]
    )

    return EnemyCounterAuditReport(
        stages_analyzed=n_stages,
        records_analyzed=n_records_used,
        operators_analyzed=n_ops,
        enemies_analyzed=n_en,
        mean_explained_corr=round(mean_corr, 4),
        profiles=tuple(profiles),
        low_explanation_enemies=low_exp,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit enemy-to-operator counter-spec lift & coverage.")
    parser.add_argument("--min-enemy-stages", type=int, default=5)
    parser.add_argument("--min-op-stages", type=int, default=10)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    store = ClearRecordStore()
    records = store.load_all()
    report = analyze_enemy_counter_specs(
        records,
        min_enemy_stages=args.min_enemy_stages,
        min_op_stages=args.min_op_stages,
    )
    print(
        f"Stages={report.stages_analyzed}, Records={report.records_analyzed}, "
        f"Ops={report.operators_analyzed}, Enemies={report.enemies_analyzed}, "
        f"MeanSpecCorr={report.mean_explained_corr:.4f}"
    )
    print("\n=== Top Specific Enemy -> Counter-Spec Profiles ===")
    for p in report.profiles[: args.top]:
        ops_s = ", ".join(f"{m.name}(β={m.ridge_beta:+.2f}, lift={m.log_lift:+.2f})" for m in p.top_counter_ops[:4])
        axes_s = ", ".join(f"{ax}({v:+.2f})" for ax, v in p.top_spec_axes[:4])
        print(f"[{p.level_type}] {p.name} ({p.enemy_id}, stages={p.stage_count}, corr={p.spec_explained_corr:.2f})")
        print(f"   Ops : {ops_s}")
        print(f"   Spec: {axes_s}")
    if report.low_explanation_enemies:
        print("\n=== Low-Explanation Enemies (Potential Missing Spec Axes) ===")
        for p in report.low_explanation_enemies[:10]:
            ops_s = ", ".join(f"{m.name}({m.combined_score:.1f})" for m in p.top_counter_ops[:4])
            print(f"  {p.name} ({p.enemy_id}, stages={p.stage_count}, corr={p.spec_explained_corr:.2f}) -> {ops_s}")
    if args.json_out:
        out_path = Path(args.json_out)
        payload: dict[str, Any] = {
            "stages_analyzed": report.stages_analyzed,
            "records_analyzed": report.records_analyzed,
            "operators_analyzed": report.operators_analyzed,
            "enemies_analyzed": report.enemies_analyzed,
            "mean_explained_corr": report.mean_explained_corr,
            "top_profiles": [
                {
                    "enemy_id": p.enemy_id,
                    "name": p.name,
                    "level_type": p.level_type,
                    "stage_count": p.stage_count,
                    "spec_explained_corr": p.spec_explained_corr,
                    "top_counter_ops": [m.__dict__ for m in p.top_counter_ops],
                    "top_spec_axes": list(p.top_spec_axes),
                    "ability_texts": list(p.ability_texts),
                }
                for p in report.profiles[:50]
            ],
            "low_explanation_enemies": [
                {
                    "enemy_id": p.enemy_id,
                    "name": p.name,
                    "stage_count": p.stage_count,
                    "spec_explained_corr": p.spec_explained_corr,
                    "top_counter_ops": [m.__dict__ for m in p.top_counter_ops[:4]],
                    "ability_texts": list(p.ability_texts),
                }
                for p in report.low_explanation_enemies
            ],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
