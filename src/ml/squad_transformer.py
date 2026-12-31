"""Monotonic Multi-Simplex Cross-Attention & Set Transformer for Arknights squad evaluation.

Geometric formulation:
  For each tactical bottleneck gate `m` of a stage (Wave Clear, Armor/Boss Pierce,
  Anti-Air, Block/Tank, Heal/Sustain, Tempo/Gimmick), the fail region is an axis-aligned
  right simplex anchored at the origin with positive axis intercepts `a_{m,i} = tau_m / w_{m,i}`:

      ratio_m(Squad) = sum_i (S_i(Squad) / a_{m,i}) = sum_i (w_{m,i} * S_i(Squad)) / tau_m

  - `ratio_m < 1.0`  => inside gate `m`'s simplex (insufficient on bottleneck `m`)
  - `ratio_m >= 1.0` => outside gate `m`'s simplex (clears bottleneck `m`)
  - Overall clear feasibility requires clearing ALL active gates simultaneously (AND via SoftMin),
    while within any single gate multiple operators' vectors combine (OR / additive + max pooling).

Neural architecture (lightweight PyTorch Transformer):
  1. Stage Threat Token Encoder (2-layer Multi-Head Self-Attention over enemy + terrain tokens)
  2. Gate Cross-Attention (6 learnable gate queries cross-attending over stage tokens) predicting
     strictly positive multiplicative refinements to the physics-anchored simplex vertices `a_{m,i}`
     and thresholds `tau_m` (zero-initialized residuals => 100% calibrated cold start at 0 clears!).
  3. Squad Set Transformer (2-layer Self-Attention across squad members) predicting bounded
     synergy multipliers `g_k in [0.85, 1.35]` (zero-initialized at 1.0) before Sum/Max dual pooling.
  4. MC Dropout uncertainty estimation for Human-in-the-Loop Active Learning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ml.clear_records import ClearRecord
from src.operators.combat import evaluate_loadout_cycle
from src.core.config import SIMPLEX_MODEL_FILE
from src.operators.loadout import OperatorLoadout
from src.core.roster import EffectiveOperatorSpec, UserRoster, resolve_operator_spec
from src.sim.stage import StageProfile

CAP_AXIS_NAMES: tuple[str, ...] = (
    "single_dps",
    "multi_dps",
    "burst_dps",
    "armor_pierce",
    "anti_air",
    "block_cap",
    "tank_peak",
    "heal_sustain",
    "dp_tempo",
    "cc_utility",
    "gimmick_counter",
    "deploy_flex",
)

CAP_AXIS_KR: dict[str, str] = {
    "single_dps": "단일 유효DPS",
    "multi_dps": "광역 웨이브DPS",
    "burst_dps": "폭딜/보스버스트",
    "armor_pierce": "고방어/마딜 돌파",
    "anti_air": "대공 화력",
    "block_cap": "저지 총량",
    "tank_peak": "최고 탱킹/생존",
    "heal_sustain": "치유/유지력",
    "dp_tempo": "초반 DP/전개",
    "cc_utility": "제어/버프·디버프",
    "gimmick_counter": "기믹 카운터",
    "deploy_flex": "지형 배치 적합",
}

GATE_NAMES: tuple[str, ...] = (
    "화력/웨이브 처리",
    "고방어/보스 돌파",
    "대공/비행 대응",
    "라인 저지/탱킹",
    "아군 치유/유지",
    "초반 전개/기믹",
)

# Map user-selected fail reason tags directly to gate indices for auxiliary supervision
FAIL_REASON_TO_GATE: dict[str, int] = {
    "배치/화력 총량 부족": 0,
    "고방어/고마저 돌파 부족": 1,
    "대공 누수": 2,
    "탱커/보스 생존 실패": 3,
    "초반 코스트/누수": 5,
    "기믹 대응 부족": 5,
}

CAP_DIM = len(CAP_AXIS_NAMES)
NUM_GATES = len(GATE_NAMES)
STAGE_TOKEN_DIM = 14
MAX_STAGE_TOKENS = 16

# Dual pooling mix weights per capability axis: S_i = sum_w * SUM(c_i) + max_w * MAX(c_i)
# Prevents fragile/low-threshold units from falsely stacking on peak-bottleneck axes (tank, gimmick, deploy_flex).
_POOL_SUM_WEIGHTS = np.array(
    [1.00, 1.00, 0.65, 1.00, 1.00, 1.00, 0.22, 1.00, 0.80, 0.55, 0.25, 0.10],
    dtype=np.float32,
)
_POOL_MAX_WEIGHTS = np.array(
    [0.00, 0.00, 0.45, 0.00, 0.00, 0.00, 0.88, 0.00, 0.25, 0.50, 0.85, 0.90],
    dtype=np.float32,
)

# Canonical physics prior matrix W_base[gate, axis] >= 0 defining each gate's simplex orientation.
_GATE_AXIS_PRIOR = np.array(
    [
        # single  multi  burst  pierce  air    block  tank   heal   dp     cc     gimm   flex
        [0.58,   0.48,  0.26,  0.14,   0.00,  0.00,  0.00,  0.00,  0.00,  0.06,  0.00,  0.05],  # 0: Wave Clear
        [0.18,   0.00,  0.42,  0.68,   0.00,  0.00,  0.00,  0.00,  0.00,  0.14,  0.00,  0.00],  # 1: Armor/Boss
        [0.00,   0.00,  0.00,  0.00,   0.95,  0.00,  0.00,  0.00,  0.00,  0.08,  0.00,  0.00],  # 2: Anti-Air
        [0.00,   0.00,  0.00,  0.00,   0.00,  0.54,  0.62,  0.16,  0.00,  0.10,  0.00,  0.04],  # 3: Block/Tank
        [0.00,   0.00,  0.00,  0.00,   0.00,  0.00,  0.22,  0.92,  0.00,  0.00,  0.16,  0.00],  # 4: Heal/Sustain
        [0.14,   0.00,  0.00,  0.00,   0.00,  0.16,  0.00,  0.00,  0.68,  0.08,  0.54,  0.05],  # 5: Tempo/Gimmick
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class StagePhysicsContext:
    """Precomputed stage threat tokens and physical multi-simplex prior."""

    stage_id: str
    stage_code: str
    stage_tokens: np.ndarray  # shape (T, STAGE_TOKEN_DIM)
    token_mask: np.ndarray  # shape (T,) bool (True = padding)
    gate_demand: np.ndarray  # shape (NUM_GATES,) in [0, 1]
    gate_tau_phys: np.ndarray  # shape (NUM_GATES,) > 0
    gate_w_phys: np.ndarray  # shape (NUM_GATES, CAP_DIM) >= 0


@dataclass(frozen=True)
class GateEvaluation:
    """Interpretable simplex clearance report for a single stage bottleneck gate."""

    gate_idx: int
    gate_name: str
    demand: float
    active: bool
    ratio: float  # >= 1.0 means outside simplex (CLEARED), < 1.0 means inside (FAIL)
    margin: float  # ratio - 1.0
    threshold_tau: float
    top_vertices: list[tuple[str, float]]  # [(axis_kr, intercept a_{m,i}), ...]


@dataclass(frozen=True)
class SquadSimplexEvaluation:
    """Full Transformer + Multi-Simplex evaluation of one `(Stage, Squad)` pair."""

    clear_prob: float
    uncertainty: float  # MC Dropout std in [0, 0.5]
    bottleneck_margin: float
    bottleneck_gate_idx: int
    bottleneck_gate_name: str
    gates: list[GateEvaluation]
    member_synergy_scales: list[float]  # per-member synergy multiplier g_k
    squad_capabilities: np.ndarray  # shape (CAP_DIM,)
    gate_attention_weights: np.ndarray  # shape (NUM_GATES, T)


@dataclass(frozen=True)
class TrainingSummary:
    """Summary returned after training/updating the Monotonic Multi-Simplex Transformer."""

    epochs: int
    real_record_count: int
    clear_count: int
    fail_count: int
    final_loss: float
    real_accuracy: float
    model_path: str


def build_stage_physics_context(stage: StageProfile) -> StagePhysicsContext:
    """Convert a `StageProfile` into threat tokens and physical simplex priors."""
    t = stage.tiles
    e = stage.enemies
    tot_e = max(1, e.total_enemies)
    entries = e.entries

    # --- 1) Stage Threat Tokens (up to 12 enemy archetypes + 4 map/economy tokens) ---
    tokens: list[list[float]] = []

    # 4 structural terrain/economy tokens first (always present)
    tokens.append(
        [
            1.0,  # token_type = terrain/tiles
            t.melee_ratio,
            t.ranged_ratio,
            min(1.0, t.total_deployable / 30.0),
            min(1.0, stage.character_limit / 12.0),
            min(1.0, t.hole_tiles / 6.0),
            min(1.0, t.hazard_tiles / 12.0),
            min(1.0, t.buff_tiles / 8.0),
            min(1.0, len(stage.routes_preview) / 12.0),
            min(1.0, stage.fly_route_count / 6.0),
            min(1.0, t.spawn_tiles / 6.0),
            min(1.0, t.goal_tiles / 4.0),
            min(1.0, (t.cols * t.rows) / 100.0),
            0.0,
        ]
    )
    tokens.append(
        [
            0.8,  # token_type = economy & tempo
            min(1.0, stage.initial_cost / 25.0),
            min(1.0, stage.cost_increase_time / 2.0),
            min(1.0, e.early_rush_count / 12.0),
            min(1.0, e.peak_spawn_rate / 2.0),
            min(1.0, e.total_enemies / 80.0),
            min(1.0, e.aerial_count / max(1.0, tot_e)),
            min(1.0, e.ranged_enemy_count / max(1.0, tot_e)),
            1.0 if e.boss_count > 0 else 0.0,
            1.0 if e.stealth_count > 0 else 0.0,
            1.0 if e.silenceable_enemy_count > 0 else 0.0,
            1.0 if e.elemental_enemy_count > 0 else 0.0,
            min(1.0, e.dual_tank_count / max(1.0, tot_e)),
            min(1.0, e.light_enemy_count / max(1.0, tot_e)),
        ]
    )

    # Top-12 enemy threat tokens sorted by severity (Boss > Elite > HP*count)
    ranked_enemies = sorted(
        entries,
        key=lambda ent: (
            2 if ent.level_type == "BOSS" else (1 if ent.level_type == "ELITE" else 0),
            ent.max_hp * max(1, ent.count),
        ),
        reverse=True,
    )[: MAX_STAGE_TOKENS - len(tokens)]

    for ent in ranked_enemies:
        tokens.append(
            [
                0.2,  # token_type = enemy archetype
                1.0 if ent.level_type == "BOSS" else (0.5 if ent.level_type == "ELITE" else 0.15),
                min(1.0, math.log1p(ent.count) / 4.0),
                min(1.0, math.log1p(ent.max_hp) / 11.5),
                min(1.0, ent.atk / 2000.0),
                min(1.0, ent.defense / 1500.0),
                min(1.0, ent.magic_resistance / 100.0),
                1.0 if ent.motion == "FLY" else 0.0,
                1.0 if ent.apply_way in ("RANGED", "ALL") else 0.0,
                1.0 if ent.deals_arts or ent.deals_true_damage else 0.0,
                1.0 if ent.deals_elemental else 0.0,
                1.0 if ent.is_stealth else 0.0,
                1.0 if ent.has_silenceable_ability else 0.0,
                min(1.0, ent.mass_level / 6.0),
            ]
        )

    n_real = len(tokens)
    arr = np.zeros((MAX_STAGE_TOKENS, STAGE_TOKEN_DIM), dtype=np.float32)
    mask = np.ones((MAX_STAGE_TOKENS,), dtype=bool)
    for i in range(n_real):
        arr[i] = tokens[i]
        mask[i] = False

    # --- 2) Physical Multi-Simplex Demands & Thresholds ---
    total_hp_k = sum(ent.max_hp * max(1, ent.count) for ent in entries) / 1000.0
    aerial_hp_k = sum(
        ent.max_hp * max(1, ent.count) for ent in entries if ent.motion == "FLY"
    ) / 1000.0
    ground_count = max(0, e.total_enemies - e.aerial_count)
    max_hp_k = e.max_hp / 1000.0
    tough_def = max(e.p90_def, 0.7 * e.max_def) if e.boss_count > 0 else e.p90_def
    ranged_ratio = e.ranged_enemy_count / tot_e

    # Gate demands in [0, 1] (gates with demand <= 0.05 are inactive)
    d_wave = 1.0
    d_armor = float(
        np.clip(
            (0.65 if e.boss_count > 0 else 0.0)
            + max(0.0, (tough_def - 320.0) / 700.0) * 0.75
            + (0.30 if e.dual_tank_count > 0 else 0.0),
            0.0,
            1.0,
        )
    )
    d_air = (
        float(np.clip(0.40 + e.aerial_count / 12.0 + (0.20 if stage.fly_route_count > 0 else 0.0), 0.0, 1.0))
        if (e.aerial_count > 0 or stage.fly_route_count > 0)
        else 0.0
    )
    d_block = (
        float(
            np.clip(
                0.35 + (ground_count / 35.0) * 0.40 + (e.max_atk / 1400.0) * 0.35,
                0.0,
                1.0,
            )
        )
        if (ground_count > 0 and (t.melee_tiles + t.all_buildable_tiles) > 0)
        else 0.0
    )
    d_heal = float(
        np.clip(
            ranged_ratio * 1.15
            + max(0.0, (e.max_atk - 450.0) / 1300.0) * 0.65
            + (0.35 if t.hazard_tiles >= 4 else 0.0)
            + (0.45 if e.elemental_enemy_count > 0 else 0.0),
            0.0,
            1.0,
        )
    )
    d_tempo = float(
        np.clip(
            max(0.0, (16.0 - stage.initial_cost) / 16.0) * 0.45
            + min(1.0, e.early_rush_count / 8.0) * 0.45
            + (0.55 if e.stealth_count > 0 else 0.0)
            + (0.40 if e.silenceable_enemy_count > 0 else 0.0)
            + (0.30 if (t.hole_tiles >= 2 and e.light_enemy_count >= 3) else 0.0),
            0.0,
            1.0,
        )
    )

    gate_demand = np.array([d_wave, d_armor, d_air, d_block, d_heal, d_tempo], dtype=np.float32)

    # Physical thresholds tau_m > 0 (calibrated so early maps need ~1-3 low-spec units, hard boss maps ~4-8)
    tau_wave = 0.55 + 0.46 * math.log1p(total_hp_k / 45.0) + 0.28 * min(2.0, e.peak_spawn_rate) + 0.22 * math.log1p(max_hp_k / 15.0)
    tau_armor = 0.55 + 0.62 * max(0.0, (tough_def - 320.0) / 700.0) + (0.60 if e.boss_count > 0 else 0.0) + 0.25 * math.log1p(max_hp_k / 20.0)
    tau_air = 0.42 + 0.40 * math.log1p(aerial_hp_k / 14.0) + 0.18 * min(1.8, e.aerial_count / 10.0)
    tau_block = 0.52 + 0.42 * min(2.0, e.max_atk / 900.0) + 0.30 * min(1.8, e.peak_spawn_rate) + 0.18 * math.log1p(ground_count / 25.0)
    tau_heal = 0.48 + 0.46 * min(2.0, e.max_atk / 1100.0) + 0.30 * min(1.5, ranged_ratio * 3.0) + (0.28 if t.hazard_tiles >= 4 else 0.0) + (0.35 if e.elemental_enemy_count > 0 else 0.0)
    tau_tempo = 0.45 + 0.35 * max(0.0, (16.0 - stage.initial_cost) / 14.0) + 0.30 * min(1.5, e.early_rush_count / 6.0) + (0.45 if e.stealth_count > 0 else 0.0) + (0.25 if e.silenceable_enemy_count > 0 else 0.0)

    gate_tau = np.array([tau_wave, tau_armor, tau_air, tau_block, tau_heal, tau_tempo], dtype=np.float32)

    # Gate-specific axis prior matrix (adjust gimmick weight dynamically if stage has stealth/silence/hole/elem)
    w_phys = _GATE_AXIS_PRIOR.copy()
    has_special_gimmick = (
        e.stealth_count > 0
        or e.silenceable_enemy_count > 0
        or (t.hole_tiles >= 2 and e.light_enemy_count >= 3)
        or e.elemental_enemy_count > 0
    )
    if not has_special_gimmick:
        w_phys[5, 10] = 0.10  # gimmick axis less critical when stage has no special gimmick
        w_phys[5, 8] = 0.78   # emphasize DP tempo instead

    return StagePhysicsContext(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        stage_tokens=arr,
        token_mask=mask,
        gate_demand=gate_demand,
        gate_tau_phys=gate_tau,
        gate_w_phys=w_phys,
    )


def compute_loadout_stage_capabilities(
    lo: OperatorLoadout,
    stage: StageProfile,
    spec: EffectiveOperatorSpec | None = None,
) -> np.ndarray:
    """Compute the 12-axis non-negative stage-conditioned capability vector for one loadout."""
    op = lo.operator
    f = lo.features
    t = stage.tiles
    e = stage.enemies

    atk_s = spec.atk_scale if spec is not None else 1.0
    hp_s = spec.hp_scale if spec is not None else 1.0
    def_s = spec.def_scale if spec is not None else 1.0

    mob_def, mob_res = e.avg_def, e.avg_res
    tough_def = max(e.p90_def, 0.7 * e.max_def) if e.boss_count > 0 else e.p90_def
    tough_res = max(e.p90_res, 0.7 * e.max_res) if e.boss_count > 0 else e.p90_res

    cyc_mob = evaluate_loadout_cycle(op, skill_slot=lo.skill_slot, enemy_def=mob_def, enemy_res=mob_res)
    cyc_tough = evaluate_loadout_cycle(op, skill_slot=lo.skill_slot, enemy_def=tough_def, enemy_res=tough_res)

    eff_single = (0.45 * cyc_mob.combined_cycle_dps + 0.55 * cyc_tough.combined_cycle_dps) * atk_s
    eff_multi = (0.55 * cyc_mob.cycle_multi_dps + 0.45 * cyc_tough.cycle_multi_dps) * atk_s
    if (
        lo.skill is not None
        and lo.skill.sp_cost == 0
        and lo.skill.duration > 0.0
        and not lo.skill.is_infinite
    ):
        duty = lo.skill.duration / (lo.skill.duration + max(8.0, float(op.respawn_time)))
        eff_single *= duty
        eff_multi *= duty

    tok_multi = (
        cyc_tough.token.cycle_dps * 2.0 * atk_s
        if (cyc_tough.token and cyc_tough.token.can_attack)
        else 0.0
    )
    eff_multi = max(eff_multi, eff_single + tok_multi * 0.5)
    burst = (
        0.65 * cyc_tough.active.single_target_dps
        + 0.35 * (cyc_tough.token.active_dps if cyc_tough.token and cyc_tough.token.can_attack else 0.0)
    ) * atk_s

    is_pure_heal = f["active_is_heal"] >= 0.5
    is_ranged = f["is_ranged"] >= 0.5
    can_high = f["high_ground_melee"] >= 0.5

    # Deployment feasibility multiplier on this stage's tile geometry
    if is_ranged:
        can_deploy = (t.ranged_tiles + t.all_buildable_tiles) > 0
        deploy_fit = (0.35 + 0.65 * t.ranged_ratio) if can_deploy else 0.05
    else:
        can_deploy = (t.melee_tiles + t.all_buildable_tiles) > 0 or can_high
        deploy_fit = (0.35 + 0.65 * (t.melee_ratio + (0.30 if can_high else 0.0))) if can_deploy else 0.05
    deploy_fit = min(1.25, deploy_fit + (0.18 if (f["has_combat_summon"] >= 0.5 and stage.character_limit <= 8) else 0.0))

    # 0) single_dps, 1) multi_dps, 2) burst_dps
    c_single = 0.0 if is_pure_heal else (eff_single / 1000.0)
    c_multi = 0.0 if is_pure_heal else (eff_multi / 2400.0)
    c_burst = 0.0 if is_pure_heal else (burst / 1900.0)

    # 3) armor_pierce (effective throughput vs tough enemy when using Arts/True/Elemental/Shred or high-ATK physical)
    if is_pure_heal:
        c_pierce = 0.0
    else:
        pierce_mult = 1.0
        if f["active_is_true"] >= 0.5 or f["active_is_elemental"] >= 0.5:
            pierce_mult = 1.35
        elif f["active_is_arts"] >= 0.5:
            pierce_mult = 1.15 if tough_res < 60.0 else 0.75
        if f["enemy_def_shred"] >= 0.5 or f["enemy_res_shred"] >= 0.5:
            pierce_mult += 0.25
        c_pierce = (cyc_tough.combined_cycle_dps * atk_s / 1100.0) * pierce_mult

    # 4) anti_air (0 for ground-only melee!)
    if is_pure_heal or f["ground_only_attack"] >= 0.5:
        c_air = 0.0
    elif f["air_priority"] >= 0.5 or f["can_takeoff"] >= 0.5:
        c_air = (eff_single / 800.0) * 1.30
    elif is_ranged:
        c_air = (eff_single / 950.0) * 0.95
    elif op.sub_profession_id == "lord":
        c_air = (eff_single / 1100.0) * 0.65
    else:
        c_air = 0.0

    # 5) block_cap & 6) tank_peak
    eff_blk = max(f["active_block"], f["inactive_block"]) + f["token_block"]
    c_block = 0.0 if is_ranged and f["token_block"] <= 0.0 else (eff_blk / 2.5)
    if is_ranged and f["token_hp"] <= 0.0:
        c_tank = 0.05
    else:
        hp_eff = f["active_hp"] * hp_s + f["token_hp"] * 0.65 * hp_s
        def_eff = f["active_def"] * def_s + f["token_def"] * 0.55 * def_s
        res_eff = max(f["active_res"], f["inactive_res"])
        sustain_bonus = 1.18 if (f["cap_self_heal"] >= 0.5 or f["trait_self_hps"] > 0.0 or f["has_substitute"] >= 0.5) else 1.0
        c_tank = ((hp_eff / 4200.0) * 0.52 + (def_eff / 900.0) * 0.36 + (res_eff / 50.0) * 0.12) * sustain_bonus

    # 7) heal_sustain (calibrated so a single 3★ Medic ~ 0.65, 4★/5★ Medic ~ 1.0-1.4)
    # Pure gameplay stat check: 200s redeploy robots (respawn_time >= 180) are one-shot support devices.
    is_robot_unit = op.respawn_time >= 180
    if is_pure_heal:
        c_heal = (cyc_mob.cycle_multi_dps * atk_s) / 360.0
        if is_robot_unit:
            c_heal *= 0.35  # 1★ medical robots have 200s redeploy & burst-only tiny sustain
    elif f["hybrid_healer"] >= 0.5:
        c_heal = 0.42 + (eff_single / 1800.0) * 0.45
    elif f["cap_self_heal"] >= 0.5 or f["trait_self_hps"] > 0.0:
        c_heal = 0.18
    else:
        c_heal = 0.0
    if e.elemental_enemy_count > 0 and f["cap_elemental_heal"] >= 0.5:
        c_heal += 0.65

    # 8) dp_tempo (robots do NOT generate sustained lane tempo)
    c_dp = 0.0
    if not is_robot_unit:
        if op.profession == "PIONEER" and f["cap_dp_gen"] >= 0.5 and f["ongoing_dp_drain"] < 0.5:
            c_dp += 0.95
        elif f["cap_dp_gen"] >= 0.5 and f["ongoing_dp_drain"] < 0.5:
            c_dp += 0.55
        if f["cost"] <= 13.0 and f["first_cast_sec"] <= 12.0 and f["ongoing_dp_drain"] < 0.5:
            c_dp += 0.36
        elif f["cost"] <= 16.0 and f["ongoing_dp_drain"] < 0.5:
            c_dp += 0.16

    # 9) cc_utility
    c_cc = (
        (0.42 if f["cap_buff_support"] >= 0.5 else 0.0)
        + (0.42 if f["cap_debuff"] >= 0.5 else 0.0)
        + (0.32 if f["cap_crowd_control"] >= 0.5 else 0.0)
        + (0.28 if f["cap_slow"] >= 0.5 else 0.0)
        + (0.25 if (f["enemy_def_shred"] >= 0.5 or f["enemy_res_shred"] >= 0.5) else 0.0)
    )
    if is_robot_unit:
        c_cc *= 0.35
        c_block *= 0.35
        c_tank *= 0.40

    # 10) gimmick_counter
    c_gimm = 0.0
    if e.stealth_count > 0 and f["cap_stealth_reveal"] >= 0.5:
        c_gimm += 0.95
    if e.silenceable_enemy_count > 0 and f.get("cap_silence", 0.0) >= 0.5:
        c_gimm += 0.85
    if t.hole_tiles >= 2 and e.light_enemy_count >= 3 and f["cap_shift"] >= 0.5:
        c_gimm += 0.85
    if e.elemental_enemy_count > 0 and f["cap_elemental_heal"] >= 0.5:
        c_gimm += 0.70

    vec = np.array(
        [
            c_single,
            c_multi,
            c_burst,
            c_pierce,
            c_air,
            c_block,
            c_tank,
            c_heal,
            c_dp,
            c_cc,
            c_gimm,
            deploy_fit,
        ],
        dtype=np.float32,
    )
    # Apply slight deployment penalty across combat axes if tile type does not exist on this map
    if not can_deploy:
        vec[:11] *= 0.08
    return np.maximum(0.0, vec)


def _inv_softplus_one() -> float:
    return math.log(math.expm1(1.0))


class SimplexSquadTransformer(nn.Module):
    """Lightweight Monotonic Multi-Simplex Cross-Attention & Set Transformer."""

    def __init__(
        self,
        *,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_model = d_model
        self.inv_sp_1 = _inv_softplus_one()

        # 1) Stage Threat Token Encoder (Self-Attention over enemies + map geometry)
        self.stage_in = nn.Sequential(
            nn.Linear(STAGE_TOKEN_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        stage_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.stage_encoder = nn.TransformerEncoder(
            stage_layer, num_layers=n_layers, enable_nested_tensor=False
        )

        # 2) Gate Query <-> Stage Cross-Attention (predicts simplex vertex & threshold refinements)
        self.gate_queries = nn.Parameter(torch.randn(1, NUM_GATES, d_model) * 0.04)
        self.cross_attn_1 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm_1 = nn.LayerNorm(d_model)
        self.cross_attn_2 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm_2 = nn.LayerNorm(d_model)
        self.gate_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.gate_norm_ff = nn.LayerNorm(d_model)

        # Residual heads (ZERO-initialized so cold start == exact Arknights physics!)
        self.vertex_delta_head = nn.Linear(d_model, CAP_DIM)
        self.tau_delta_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.vertex_delta_head.weight)
        nn.init.zeros_(self.vertex_delta_head.bias)
        nn.init.zeros_(self.tau_delta_head.weight)
        nn.init.zeros_(self.tau_delta_head.bias)

        # 3) Squad Set Transformer (Self-Attention over squad members for synergy/redundancy)
        self.squad_in = nn.Sequential(
            nn.Linear(CAP_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        squad_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.squad_encoder = nn.TransformerEncoder(
            squad_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.synergy_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.synergy_head.weight)
        nn.init.zeros_(self.synergy_head.bias)

        # Calibration temperature & bias for SoftMin -> Clear Probability
        self.softmin_beta = nn.Parameter(torch.tensor(6.5))
        self.logit_scale = nn.Parameter(torch.tensor(4.2))
        self.logit_bias = nn.Parameter(torch.tensor(0.0))

        # Register dual-pooling buffers
        self.register_buffer("pool_sum_w", torch.from_numpy(_POOL_SUM_WEIGHTS))
        self.register_buffer("pool_max_w", torch.from_numpy(_POOL_MAX_WEIGHTS))

    def encode_stage_simplices(
        self,
        stage_tokens: torch.Tensor,  # (B, T, STAGE_TOKEN_DIM)
        token_mask: torch.Tensor,  # (B, T) bool, True = pad
        gate_w_phys: torch.Tensor,  # (B, M, D)
        gate_tau_phys: torch.Tensor,  # (B, M)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-gate simplex weights `w_{m,i} >= 0` and thresholds `tau_m > 0`."""
        bsz = stage_tokens.size(0)
        h_stage = self.stage_encoder(self.stage_in(stage_tokens), src_key_padding_mask=token_mask)

        q = self.gate_queries.expand(bsz, -1, -1)
        attn1, _ = self.cross_attn_1(q, h_stage, h_stage, key_padding_mask=token_mask, need_weights=False)
        q = self.cross_norm_1(q + attn1)
        attn2, attn_weights = self.cross_attn_2(
            q, h_stage, h_stage, key_padding_mask=token_mask, need_weights=True
        )
        q = self.cross_norm_2(q + attn2)
        q = self.gate_norm_ff(q + self.gate_ffn(q))

        # Bounded monotonic refinement around 1.0 (cold start = exact 1.0)
        d_w = torch.tanh(self.vertex_delta_head(q)) * 0.65  # (B, M, D)
        d_tau = torch.tanh(self.tau_delta_head(q).squeeze(-1)) * 0.65  # (B, M)

        w_scale = F.softplus(self.inv_sp_1 + d_w)
        tau_scale = F.softplus(self.inv_sp_1 + d_tau)

        w_eff = gate_w_phys * w_scale  # strictly >= 0 (preserves monotonicity!)
        tau_eff = gate_tau_phys * tau_scale  # strictly > 0
        reg_penalty = (d_w.pow(2).mean() + d_tau.pow(2).mean())
        return w_eff, tau_eff, attn_weights, reg_penalty

    def forward(
        self,
        stage_tokens: torch.Tensor,  # (B, T, STAGE_TOKEN_DIM)
        token_mask: torch.Tensor,  # (B, T) bool
        gate_demand: torch.Tensor,  # (B, M)
        gate_w_phys: torch.Tensor,  # (B, M, D)
        gate_tau_phys: torch.Tensor,  # (B, M)
        squad_caps: torch.Tensor,  # (B, K, CAP_DIM) >= 0
        squad_mask: torch.Tensor,  # (B, K) bool, True = pad
    ) -> dict[str, torch.Tensor]:
        w_eff, tau_eff, attn_weights, reg_stage = self.encode_stage_simplices(
            stage_tokens, token_mask, gate_w_phys, gate_tau_phys
        )

        # Squad Set Self-Attention -> bounded synergy scale g_k in [0.85, 1.35] (starts at 1.0)
        h_sq = self.squad_encoder(self.squad_in(squad_caps), src_key_padding_mask=squad_mask)
        syn_raw = torch.tanh(self.synergy_head(h_sq).squeeze(-1))  # (B, K) in (-1, 1)
        g_k = 1.0 + 0.25 * syn_raw  # in (0.75, 1.25), exact 1.0 at init
        valid_f = (~squad_mask).float()  # (B, K)
        g_k_masked = g_k * valid_f

        scaled_caps = squad_caps * g_k_masked.unsqueeze(-1)  # (B, K, D) >= 0
        sum_pool = scaled_caps.sum(dim=1)  # (B, D)
        # Masked max pooling
        neg_inf_caps = scaled_caps.masked_fill(squad_mask.unsqueeze(-1), 0.0)
        max_pool = neg_inf_caps.max(dim=1).values  # (B, D)
        squad_vec = self.pool_sum_w * sum_pool + self.pool_max_w * max_pool  # (B, D) >= 0

        # Simplex ratio per gate: sum_i (w_{m,i} * S_i) / tau_m
        gate_score = torch.einsum("bmd,bd->bm", w_eff, squad_vec)  # (B, M)
        ratios = gate_score / tau_eff.clamp(min=0.10)  # (B, M)
        margins = ratios - 1.0  # (B, M): >= 0 clears gate m, < 0 inside simplex!

        # Smooth bottleneck across active gates (demand > 0.05) using SoftMin
        active_mask = gate_demand > 0.05  # (B, M)
        beta = F.softplus(self.softmin_beta).clamp(min=2.0, max=18.0)
        # Weight each active gate smoothly; inactive gates get +10.0 so they never bottleneck
        eff_margins = torch.where(active_mask, margins, torch.full_like(margins, 10.0))
        bottleneck_margin = -torch.logsumexp(-beta * eff_margins, dim=-1) / beta  # (B,)

        scale = F.softplus(self.logit_scale).clamp(min=1.5, max=12.0)
        logits = scale * bottleneck_margin + self.logit_bias
        probs = torch.sigmoid(logits)

        reg_syn = syn_raw.pow(2).mean()
        return {
            "probs": probs,
            "logits": logits,
            "ratios": ratios,
            "margins": margins,
            "bottleneck_margin": bottleneck_margin,
            "w_eff": w_eff,
            "tau_eff": tau_eff,
            "g_k": g_k_masked,
            "squad_vec": squad_vec,
            "attn_weights": attn_weights,
            "reg_loss": reg_stage + 0.5 * reg_syn,
        }


class SimplexModelManager:
    """High-level wrapper managing checkpoint persistence, MC Dropout inference, and online training."""

    def __init__(self, model_path: Path = SIMPLEX_MODEL_FILE):
        self.model_path = model_path
        self.device = torch.device("cpu")
        self.model = SimplexSquadTransformer().to(self.device)
        self.trained_record_count: int = 0
        self.last_loss: float = 0.0
        self.last_accuracy: float = 0.0
        self.load_if_exists()

    def load_if_exists(self) -> bool:
        if not self.model_path.exists():
            return False
        try:
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["state_dict"])
            self.trained_record_count = int(ckpt.get("trained_record_count", 0))
            self.last_loss = float(ckpt.get("last_loss", 0.0))
            self.last_accuracy = float(ckpt.get("last_accuracy", 0.0))
            return True
        except Exception:
            return False

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "trained_record_count": self.trained_record_count,
                "last_loss": self.last_loss,
                "last_accuracy": self.last_accuracy,
            },
            self.model_path,
        )

    def reset_to_physics_prior(self) -> None:
        self.model = SimplexSquadTransformer().to(self.device)
        self.trained_record_count = 0
        self.last_loss = 0.0
        self.last_accuracy = 0.0
        if self.model_path.exists():
            self.model_path.unlink(missing_ok=True)

    @torch.no_grad()
    def evaluate_squad(
        self,
        ctx: StagePhysicsContext,
        member_caps: np.ndarray,  # shape (K, CAP_DIM)
        *,
        mc_samples: int = 1,
    ) -> SquadSimplexEvaluation:
        """Evaluate a squad against a stage's multi-simplex gates (with optional MC Dropout)."""
        if member_caps.ndim == 1:
            member_caps = member_caps[None, :]
        k = max(1, member_caps.shape[0])
        st_tok = torch.from_numpy(ctx.stage_tokens[None, :, :]).to(self.device)
        st_msk = torch.from_numpy(ctx.token_mask[None, :]).to(self.device)
        g_dem = torch.from_numpy(ctx.gate_demand[None, :]).to(self.device)
        g_w = torch.from_numpy(ctx.gate_w_phys[None, :, :]).to(self.device)
        g_tau = torch.from_numpy(ctx.gate_tau_phys[None, :]).to(self.device)
        sq_cap = torch.from_numpy(member_caps[None, :, :].astype(np.float32)).to(self.device)
        sq_msk = torch.zeros((1, k), dtype=torch.bool, device=self.device)

        self.model.eval()
        out = self.model(st_tok, st_msk, g_dem, g_w, g_tau, sq_cap, sq_msk)

        prob = float(out["probs"][0].item())
        uncertainty = 0.0
        if mc_samples > 1:
            # Enable dropout layers for epistemic uncertainty sampling
            self.model.train()
            samples: list[float] = []
            for _ in range(mc_samples):
                mc_out = self.model(st_tok, st_msk, g_dem, g_w, g_tau, sq_cap, sq_msk)
                samples.append(float(mc_out["probs"][0].item()))
            self.model.eval()
            uncertainty = float(np.std(samples))
            # Add gentle prior uncertainty when very few real records have been trained
            cold_unc = 0.14 / (1.0 + 0.18 * self.trained_record_count)
            uncertainty = float(min(0.45, math.hypot(uncertainty, cold_unc * (1.0 - abs(2.0 * prob - 1.0)))))

        ratios = out["ratios"][0].cpu().numpy()
        margins = out["margins"][0].cpu().numpy()
        w_eff = out["w_eff"][0].cpu().numpy()
        tau_eff = out["tau_eff"][0].cpu().numpy()
        g_k = out["g_k"][0].cpu().numpy().tolist()
        squad_vec = out["squad_vec"][0].cpu().numpy()
        attn_w = out["attn_weights"][0].cpu().numpy()

        gates: list[GateEvaluation] = []
        bot_idx = 0
        bot_val = 1e9
        for m in range(NUM_GATES):
            dem = float(ctx.gate_demand[m])
            active = dem > 0.05
            # Compute top-3 closest (most sensitive) simplex axis vertices a_{m,i} = tau_m / w_{m,i}
            verts: list[tuple[str, float]] = []
            for i, ax_name in enumerate(CAP_AXIS_NAMES):
                wi = float(w_eff[m, i])
                if wi > 0.05:
                    verts.append((CAP_AXIS_KR[ax_name], round(float(tau_eff[m]) / wi, 2)))
            verts.sort(key=lambda pair: pair[1])
            gates.append(
                GateEvaluation(
                    gate_idx=m,
                    gate_name=GATE_NAMES[m],
                    demand=round(dem, 3),
                    active=active,
                    ratio=round(float(ratios[m]), 3),
                    margin=round(float(margins[m]), 3),
                    threshold_tau=round(float(tau_eff[m]), 3),
                    top_vertices=verts[:3],
                )
            )
            if active and float(margins[m]) < bot_val:
                bot_val = float(margins[m])
                bot_idx = m

        return SquadSimplexEvaluation(
            clear_prob=round(prob, 4),
            uncertainty=round(uncertainty, 4),
            bottleneck_margin=round(float(out["bottleneck_margin"][0].item()), 4),
            bottleneck_gate_idx=bot_idx,
            bottleneck_gate_name=GATE_NAMES[bot_idx],
            gates=gates,
            member_synergy_scales=[round(float(x), 3) for x in g_k],
            squad_capabilities=squad_vec,
            gate_attention_weights=attn_w,
        )

    def train_from_records(
        self,
        records: Sequence[ClearRecord],
        stage_lookup: dict[str, StageProfile],
        loadout_by_id: dict[str, OperatorLoadout],
        *,
        roster: UserRoster | None = None,
        contributor_weights: dict[str, float] | None = None,
        epochs: int = 80,
        lr: float = 1.5e-2,
        batch_size: int = 256,
    ) -> TrainingSummary:
        """Fine-tune the Monotonic Multi-Simplex Transformer on trusted clear & boundary-fail records."""
        from src.ml.clear_records import sanitize_contributor_id
        from src.core.roster import RosterEntry

        examples: list[tuple[StagePhysicsContext, np.ndarray, float, float, int]] = []
        clear_cnt = 0
        fail_cnt = 0
        cw_map = contributor_weights or {}

        ctx_cache: dict[str, StagePhysicsContext] = {}
        spec_cache: dict[tuple[str, int, int], Any] = {}
        cap_cache: dict[tuple[str, str, int, int], np.ndarray] = {}

        for rec in records:
            cid_norm = sanitize_contributor_id(rec.contributor_id, fallback="local")
            c_weight = float(cw_map.get(cid_norm, cw_map.get(rec.contributor_id, 1.0)))
            if c_weight <= 0.0:
                continue
            st = stage_lookup.get(rec.stage_id) or stage_lookup.get(rec.stage_code.lower())
            if st is None:
                continue
            ctx = ctx_cache.get(st.stage_id)
            if ctx is None:
                ctx = build_stage_physics_context(st)
                ctx_cache[st.stage_id] = ctx

            mem_caps: list[np.ndarray] = []
            for m in rec.squad:
                lo = loadout_by_id.get(m.loadout_id)
                if lo is None:
                    continue
                cap_key = (st.stage_id, m.loadout_id, m.phase, m.level)
                cap_vec = cap_cache.get(cap_key)
                if cap_vec is None:
                    op = lo.operator
                    spec_key = (op.char_id, m.phase, m.level)
                    spec = spec_cache.get(spec_key)
                    if spec is None:
                        temp_roster = UserRoster()
                        temp_roster.entries[op.char_id] = RosterEntry(
                            char_id=op.char_id, owned=True, phase=m.phase, level=m.level
                        )
                        spec = resolve_operator_spec(op, temp_roster)
                        spec_cache[spec_key] = spec
                    cap_vec = compute_loadout_stage_capabilities(lo, st, spec)
                    cap_cache[cap_key] = cap_vec
                mem_caps.append(cap_vec)

            if not mem_caps:
                continue
            label = 1.0 if rec.cleared else 0.0
            if rec.cleared:
                clear_cnt += 1
            else:
                fail_cnt += 1
            fail_gate = FAIL_REASON_TO_GATE.get(rec.fail_reason, -1) if not rec.cleared else -1
            examples.append((ctx, np.stack(mem_caps, axis=0), label, rec.quality_weight() * c_weight, fail_gate))

        if not examples:
            return TrainingSummary(
                epochs=0,
                real_record_count=0,
                clear_count=0,
                fail_count=0,
                final_loss=0.0,
                real_accuracy=0.0,
                model_path=str(self.model_path),
            )

        # Pad squads to max K across batch
        max_k = max(ex[1].shape[0] for ex in examples)
        n_ex = len(examples)
        st_toks = torch.from_numpy(np.stack([ex[0].stage_tokens for ex in examples])).to(self.device)
        st_msks = torch.from_numpy(np.stack([ex[0].token_mask for ex in examples])).to(self.device)
        g_dems = torch.from_numpy(np.stack([ex[0].gate_demand for ex in examples])).to(self.device)
        g_ws = torch.from_numpy(np.stack([ex[0].gate_w_phys for ex in examples])).to(self.device)
        g_taus = torch.from_numpy(np.stack([ex[0].gate_tau_phys for ex in examples])).to(self.device)

        sq_caps_np = np.zeros((n_ex, max_k, CAP_DIM), dtype=np.float32)
        sq_msks_np = np.ones((n_ex, max_k), dtype=bool)
        for idx, ex in enumerate(examples):
            k_i = ex[1].shape[0]
            sq_caps_np[idx, :k_i, :] = ex[1]
            sq_msks_np[idx, :k_i] = False
        sq_caps = torch.from_numpy(sq_caps_np).to(self.device)
        sq_msks = torch.from_numpy(sq_msks_np).to(self.device)
        labels = torch.tensor([ex[2] for ex in examples], dtype=torch.float32, device=self.device)
        weights = torch.tensor([ex[3] for ex in examples], dtype=torch.float32, device=self.device)
        fail_gates = torch.tensor([ex[4] for ex in examples], dtype=torch.long, device=self.device)

        # Synthetic monotonicity / boundary anchor pairs:
        #   - 0.30x scaled squad should fail (label=0), 2.20x scaled squad should clear (label=1)
        #   This prevents wild threshold collapse when user only logged clears or only logged fails!
        sq_weak = sq_caps * 0.30
        sq_strong = sq_caps * 2.20

        # Re-initialize fresh from physics prior before full retrain so deleted/edited records are clean
        self.model = SimplexSquadTransformer().to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        self.model.train()

        eff_bs = max(1, int(batch_size)) if batch_size and batch_size > 0 else n_ex
        use_minibatch = n_ex > eff_bs
        n_epochs = max(1, epochs) if use_minibatch else max(10, epochs)

        def _compute_batch_loss(idx_slice: torch.Tensor | slice) -> torch.Tensor:
            b_st_toks = st_toks[idx_slice]
            b_st_msks = st_msks[idx_slice]
            b_g_dems = g_dems[idx_slice]
            b_g_ws = g_ws[idx_slice]
            b_g_taus = g_taus[idx_slice]
            b_sq_caps = sq_caps[idx_slice]
            b_sq_msks = sq_msks[idx_slice]
            b_labels = labels[idx_slice]
            b_weights = weights[idx_slice]
            b_fail_gates = fail_gates[idx_slice]

            out = self.model(b_st_toks, b_st_msks, b_g_dems, b_g_ws, b_g_taus, b_sq_caps, b_sq_msks)
            bce = F.binary_cross_entropy_with_logits(out["logits"], b_labels, reduction="none")
            loss_real = (bce * b_weights).sum() / b_weights.sum().clamp(min=1e-6)

            loss_gate = torch.tensor(0.0, device=self.device)
            has_fg = b_fail_gates >= 0
            if bool(has_fg.any()):
                fg_idx = torch.where(has_fg)[0]
                target_margins = out["margins"][fg_idx, b_fail_gates[fg_idx]]
                loss_gate = F.relu(target_margins + 0.08).mean()

            out_weak = self.model(b_st_toks, b_st_msks, b_g_dems, b_g_ws, b_g_taus, b_sq_caps * 0.30, b_sq_msks)
            out_strong = self.model(b_st_toks, b_st_msks, b_g_dems, b_g_ws, b_g_taus, b_sq_caps * 2.20, b_sq_msks)
            loss_anchor = 0.18 * (
                F.binary_cross_entropy_with_logits(out_weak["logits"], torch.zeros_like(b_labels))
                + F.binary_cross_entropy_with_logits(out_strong["logits"], torch.ones_like(b_labels))
            )
            return loss_real + 0.45 * loss_gate + loss_anchor + 0.06 * out["reg_loss"]

        final_loss = 0.0
        for _ in range(n_epochs):
            if not use_minibatch:
                optimizer.zero_grad()
                loss = _compute_batch_loss(slice(None))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                final_loss = float(loss.item())
            else:
                perm = torch.randperm(n_ex, device=self.device)
                ep_loss = 0.0
                n_batches = 0
                for start in range(0, n_ex, eff_bs):
                    batch_idx = perm[start : start + eff_bs]
                    optimizer.zero_grad()
                    loss = _compute_batch_loss(batch_idx)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                    optimizer.step()
                    ep_loss += float(loss.item())
                    n_batches += 1
                final_loss = ep_loss / max(1, n_batches)

        self.model.eval()
        correct = 0
        with torch.no_grad():
            for start in range(0, n_ex, eff_bs):
                sl = slice(start, min(n_ex, start + eff_bs))
                eval_out = self.model(
                    st_toks[sl], st_msks[sl], g_dems[sl], g_ws[sl], g_taus[sl], sq_caps[sl], sq_msks[sl]
                )
                preds = (eval_out["probs"] >= 0.5).float()
                correct += int((preds == labels[sl]).sum().item())
        acc = float(correct / max(1, n_ex))

        self.trained_record_count = n_ex
        self.last_loss = round(final_loss, 4)
        self.last_accuracy = round(acc, 4)
        self.save()

        return TrainingSummary(
            epochs=max(10, epochs),
            real_record_count=n_ex,
            clear_count=clear_cnt,
            fail_count=fail_cnt,
            final_loss=self.last_loss,
            real_accuracy=self.last_accuracy,
            model_path=str(self.model_path),
        )


def is_record_physics_outlier(
    rec: ClearRecord,
    stage: StageProfile,
    loadout_by_id: dict[str, OperatorLoadout],
) -> bool:
    """Flag implausible records using a clean, unpoisoned physics-prior simplex check.

    Designed to respect legitimate low-op / solo clears (e.g. solo E2 carry on 1-7 without a Medic
    or Vanguard) while flagging physically impossible troll submissions:
    - A claimed `cleared=True` with extreme shortfall (`ratio < 0.22`) on a high-demand core combat
      gate (`demand >= 0.50` on wave/boss/anti-air/tank/sustain), OR demand-weighted mean ratio < 0.25.
    - A claimed `cleared=False` with massive overkill across all significant gates (`demand >= 0.25`,
      `min_ratio > 2.20` and weighted mean > 2.50).
    """
    from src.core.roster import RosterEntry

    ctx = build_stage_physics_context(stage)
    mem_caps: list[np.ndarray] = []
    for m in rec.squad:
        lo = loadout_by_id.get(m.loadout_id)
        if lo is None:
            continue
        tr = UserRoster()
        tr.entries[lo.operator.char_id] = RosterEntry(
            char_id=lo.operator.char_id, owned=True, phase=m.phase, level=m.level
        )
        spec = resolve_operator_spec(lo.operator, tr)
        mem_caps.append(compute_loadout_stage_capabilities(lo, stage, spec))
    if not mem_caps:
        return False
    caps = np.stack(mem_caps, axis=0)
    sq_sum = caps.sum(axis=0)
    sq_max = caps.max(axis=0)
    sq_vec = _POOL_SUM_WEIGHTS * sq_sum + _POOL_MAX_WEIGHTS * sq_max

    core_combat_ratios: list[float] = []
    significant_ratios: list[float] = []
    weighted_sum = 0.0
    weight_total = 0.0
    for g_idx in range(NUM_GATES):
        demand = float(ctx.gate_demand[g_idx])
        if demand <= 0.08:
            continue
        tau = max(0.12, float(ctx.gate_tau_phys[g_idx]))
        ratio = float(np.dot(ctx.gate_w_phys[g_idx], sq_vec)) / tau
        weighted_sum += demand * ratio
        weight_total += demand
        if demand >= 0.25:
            significant_ratios.append(ratio)
        # Core combat gates (0: Wave, 1: Boss/Armor, 2: Anti-Air, 3: Block/Tank, 4: High-demand Sustain)
        if g_idx in (0, 1, 2, 3, 4) and demand >= 0.50:
            core_combat_ratios.append(ratio)

    if weight_total <= 0.0:
        return False
    weighted_mean = weighted_sum / weight_total

    if rec.cleared:
        if weighted_mean < 0.25:
            return True
        if core_combat_ratios and min(core_combat_ratios) < 0.22:
            return True
        return False
    else:
        if significant_ratios and min(significant_ratios) > 2.20 and weighted_mean > 2.50:
            return True
        return False
