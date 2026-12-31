"""Loadout-level (Operator x Equipped Skill) vectorization and similarity engine.

In Arknights, an operator can bring only ONE skill into a stage, so the same operator
with S1 vs S2 vs S3 behaves as distinct tactical units (e.g. SilverAsh S2 solo tank
vs SilverAsh S3 wide-area burst nuker). This module assigns every `(operator, skill)`
loadout its own independently normalized 5-axis vector:

    offense | survivability | utility | skill | role
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from src.operators.combat import (
    AIR_PRIORITY_SUBPROFESSIONS,
    ActiveCombatEvaluation,
    DEPLOYED_UNIT_SUBPROFESSIONS,
    HIGH_GROUND_MELEE_SUBPROFESSIONS,
    SkillCycleProfile,
    TAKEOFF_SUBPROFESSIONS,
    evaluate_loadout_cycle,
)
from src.core.config import (
    ARTIFACTS_DIR,
    DEFAULT_PROFESSION_WEIGHT,
    DEFAULT_SUBPROFESSION_WEIGHT,
    LOADOUT_GROUPS,
    LOADOUT_GROUP_WEIGHTS,
    LOADOUT_LOG_FEATURES,
    LOADOUTS_ARTIFACT,
    OPERATORS_ARTIFACT,
)
from src.core.models import OperatorLookupError, OperatorStats, SkillSummary

LoadoutVectorMode = Literal[
    "full", "stats", "offense", "survivability", "utility", "skill", "custom"
]
VALID_LOADOUT_MODES: tuple[LoadoutVectorMode, ...] = (
    "full",
    "stats",
    "offense",
    "survivability",
    "utility",
    "skill",
    "custom",
)

_LOADOUT_QUERY_RE = re.compile(r"^(.+?)(?:\s*#\s*|\s+)[sS](\d)$")

_STEALTH_REVEAL_RE = re.compile(
    r"은신\s*(?:효과\s*)?(?:무효화|해제|감지)|은신을\s*(?:해제|무효화)|은신\s*상태(?:의\s*적|를?\s*무효화)|"
    r"反隐|隐匿(?:效果)?失效|使[^。\n]{0,10}隐匿失效|"
    r"(?:reveal|disable|negate|remove|ignore)s?\s+(?:enemy\s+)?(?:invisibility|stealth)",
    re.IGNORECASE,
)
_SELF_STEALTH_RE = re.compile(
    r"은신|위장|隐匿|迷彩|invisibility|camouflage|\bstealth\b",
    re.IGNORECASE,
)
_SILENCE_RE = re.compile(
    r"특수\s*능력(?:을|이)?\s*[^.\n]{0,12}무효화|침묵|失去特殊能力|沉默|\bsilence\b",
    re.IGNORECASE,
)
_STATUS_RESIST_RE = re.compile(
    r"(?<!마법\s)(?<!마법)저항(?:\s*효과|\s*획득|\s*부여|을|이|,|\.|$)|"
    r"상태\s*이상(?:을|의)?\s*(?:해제|회복|면역)|"
    r"抵抗|解除[^。\n]{0,8}异常状态|status\s*resistance|remove[^.\n]{0,12}status",
    re.IGNORECASE,
)
_IMMORTAL_RE = re.compile(
    r"HP(?:가|를)?\s*(?:최소\s*)?1(?:\s*이하로|\s*유지)|퇴각하지\s*않|치명상을\s*입을\s*경우|"
    r"대미지를\s*받지\s*않|무적|锁血|不退场|无法被击倒|无敌|cannot\s*fall\s*below\s*1",
    re.IGNORECASE,
)
_SHIELD_RE = re.compile(
    r"실드|보호막|배리어|护盾|屏障|\bshield\b|\bbarrier\b",
    re.IGNORECASE,
)
_DEF_IGNORE_RE = re.compile(
    r"방어력(?:을|의)?\s*[^.\n]{0,14}무시|无视[^。\n]{0,8}防御|ignore[^.\n]{0,12}def",
    re.IGNORECASE,
)
_RES_IGNORE_RE = re.compile(
    r"마법\s*저항(?:을|의)?\s*[^.\n]{0,14}무시|无视[^。\n]{0,8}法术抗性|ignore[^.\n]{0,12}(?:arts\s*)?res",
    re.IGNORECASE,
)


def text_has_stealth_reveal(text: str) -> bool:
    """True when operator kit text disables/reveals enemy stealth (excludes self-stealth)."""
    return bool(text and _STEALTH_REVEAL_RE.search(text))


def text_has_self_stealth(text: str) -> bool:
    """True when operator kit text grants self stealth or camouflage."""
    if not text:
        return False
    cleaned = _STEALTH_REVEAL_RE.sub("", text)
    cleaned = re.sub(r"적(?:의)?\s*은신", "", cleaned)
    return bool(_SELF_STEALTH_RE.search(cleaned))


def text_has_silence(text: str) -> bool:
    """True when operator kit text silences / nullifies enemy special abilities."""
    return bool(text and _SILENCE_RE.search(text))


def text_has_status_resist(text: str, sub_profession_id: str = "") -> bool:
    """True when operator grants or possesses status resistance / status cleanse."""
    if (sub_profession_id or "").lower() == "healer":
        return True
    return bool(text and _STATUS_RESIST_RE.search(text))


@dataclass(frozen=True)
class OperatorLoadout:
    """Single deployable `(operator, equipped_skill)` combat unit."""

    loadout_id: str  # e.g. "char_172_svrash#S3" or "char_285_medic2#S0"
    operator: OperatorStats
    skill: SkillSummary | None
    skill_slot: int  # 0 for skill-less operators, 1..3 for S1..S3
    active_eval: ActiveCombatEvaluation
    cycle: SkillCycleProfile
    features: dict[str, float]
    capabilities: list[str]

    @property
    def skill_short_label(self) -> str:
        if self.skill is None:
            return "S0 평타"
        return f"S{self.skill_slot} {self.skill.name}"

    @property
    def display_name(self) -> str:
        return f"{self.operator.name} [{self.skill_short_label}]"


@dataclass(frozen=True)
class LoadoutSimilarityMatch:
    loadout: OperatorLoadout
    cosine_similarity: float
    euclidean_distance: float
    group_similarities: dict[str, float]


@dataclass(frozen=True)
class LoadoutPairComparison:
    source: OperatorLoadout
    target: OperatorLoadout
    cosine_similarity_full: float
    cosine_similarity_stats: float
    group_similarities: dict[str, float]
    feature_diffs_by_group: dict[str, dict[str, tuple[float, float, float]]]


@dataclass(frozen=True)
class LoadoutVectorBundle:
    loadouts: list[OperatorLoadout]
    loadout_ids: list[str]
    group_features: dict[str, list[str]]
    group_weights: dict[str, float]
    group_vectors: dict[str, np.ndarray]  # group_name -> shape (L, D_g)
    vectors_full: np.ndarray  # shape (L, D_total)
    vectors_stats_only: np.ndarray  # offense + survivability + utility


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, matrix / safe, 0.0)


def _combine_group_vectors(
    group_vectors: dict[str, np.ndarray],
    group_names: list[str],
    group_weights: dict[str, float],
) -> np.ndarray:
    blocks = [
        group_vectors[g] * np.sqrt(max(0.0, float(group_weights.get(g, 1.0))))
        for g in group_names
    ]
    return _l2_normalize_rows(np.hstack(blocks))


def build_loadout_record(
    op: OperatorStats,
    skill: SkillSummary | None,
) -> OperatorLoadout:
    """Construct one uncontaminated `(operator, skill)` loadout and its feature dictionary."""
    slot = skill.slot if skill is not None else 0
    loadout_id = f"{op.char_id}#S{slot}"

    # Pure intrinsic off-skill / on-skill & exact cycle profile (zero enemy assumptions)
    cycle = evaluate_loadout_cycle(
        op, skill_slot=slot, enemy_def=0.0, enemy_res=0.0
    )
    inact = cycle.inactive
    ev = cycle.active

    # Single-skill cycle metrics (zero bleed from operator's other skills)
    if skill is not None:
        sp_cost = float(skill.sp_cost)
        init_sp_ratio = min(1.0, skill.init_sp / skill.sp_cost) if skill.sp_cost > 0 else 0.0
        max_charge = float(skill.max_charge)
        is_manual = 1.0 if skill.skill_type == "MANUAL" else 0.0
        is_auto = 1.0 if skill.skill_type == "AUTO" else 0.0
        is_passive = 1.0 if cycle.archetype == "PASSIVE" else 0.0
        is_infinite = 1.0 if cycle.archetype == "INFINITE" else 0.0
        is_ammo = 1.0 if cycle.archetype == "AMMO" else 0.0
        is_power_strike = 1.0 if cycle.archetype == "POWER_STRIKE" else 0.0
        is_attack_sp = 1.0 if skill.sp_type == "INCREASE_WHEN_ATTACK" else 0.0
        is_defensive_sp = 1.0 if skill.sp_type == "INCREASE_WHEN_TAKEN_DAMAGE" else 0.0
        skill_desc = skill.description
        skill_bb = skill.blackboard
        mods = skill.modifiers
        enemy_def_shred = 1.0 if (mods.enemy_def_shred_flat > 0 or mods.enemy_def_shred_pct > 0) else 0.0
        enemy_res_shred = 1.0 if (mods.enemy_res_shred_flat > 0 or mods.enemy_res_shred_pct > 0) else 0.0
    else:
        sp_cost = 0.0
        init_sp_ratio = 0.0
        max_charge = 1.0
        is_manual = 0.0
        is_auto = 0.0
        is_passive = 1.0
        is_infinite = 0.0
        is_ammo = 0.0
        is_power_strike = 0.0
        is_attack_sp = 0.0
        is_defensive_sp = 0.0
        skill_desc = ""
        skill_bb = {}
        enemy_def_shred = 0.0
        enemy_res_shred = 0.0

    first_cast_sec = min(120.0, float(cycle.first_cast_sec))
    cycle_sec = min(150.0, float(cycle.cycle_sec))
    active_duration_sec = min(90.0, float(cycle.active_duration_sec))
    uptime = float(cycle.uptime)

    # Capability flags derived ONLY from trait + talents + THIS skill (never other skills!)
    corpus = " ".join([op.trait_description, *(t.description for t in op.talents), skill_desc])
    tag_set = set(op.tags)

    def _has(*kws: str) -> bool:
        return any(kw in corpus for kw in kws)

    sub_id = (op.sub_profession_id or "").lower()
    trait_bb = op.trait_blackboard or {}

    cap_arts = 1.0 if (ev.damage_type == "ARTS" or _has("마법 대미지", "마법 피해", "法术伤害")) else 0.0
    cap_true = 1.0 if (ev.damage_type == "TRUE" or _has("트루 대미지", "真实伤害")) else 0.0
    cap_elem = (
        1.0
        if (
            ev.damage_type == "ELEMENTAL"
            or _has(
                "원소 피해",
                "원소 대미지",
                "원소 손상",
                "쇠약 피해",
                "신경 손상",
                "소각 피해",
                "침식 피해",
                "元素损伤",
                "元素伤害",
                "凋亡损伤",
                "神经损伤",
                "灼燃损伤",
                "侵蚀损伤",
            )
        )
        else 0.0
    )
    cap_self_heal = (
        1.0
        if (
            inact.trait_self_hps > 0.0
            or (
                _has(
                    "초당 최대 HP",
                    "자신의 HP",
                    "자신을 공격력",
                    "공격할 때마다 HP",
                    "매초 HP",
                    "즉시 HP 전부 회복",
                    "HP를 회복",
                )
                and not _has("아군을 치료", "아군의 HP를", "아군 유닛의 HP 회복", "주변 아군")
            )
        )
        else 0.0
    )
    hybrid_healer = 1.0 if sub_id == "incantationmedic" else 0.0
    cap_elemental_heal = (
        1.0 if (sub_id == "wandermedic" or _has("원소 손상 회복", "원소 손상을 회복")) else 0.0
    )
    cap_healing = (
        1.0
        if (
            ev.damage_type == "HEAL"
            or hybrid_healer > 0.0
            or _has("아군을 치료", "아군의 HP를", "아군 유닛의 HP 회복", "주변 아군 오퍼레이터의 HP 회복", "治疗友方", "恢复生命值")
        )
        else 0.0
    )
    cap_aoe = (
        1.0
        if (
            ev.max_targets >= 2
            or inact.inactive_max_targets >= 2
            or _has(
                "범위 내 모든 적",
                "주위 모든 적",
                "주변의 모든 적",
                "광역",
                "동시에 목표",
                "저지하고 있는 모든 적",
                "群体",
                "所有敌人",
                "同时攻击",
                "阻挡的所有敌人",
            )
        )
        else 0.0
    )
    cap_cc_stun = 1.0 if ("stun" in skill_bb or _has("기절", "晕眩", "Stun", "stun")) else 0.0
    cap_cc_bind = 1.0 if ("bind" in skill_bb or _has("속박", "束缚", "Bind", "bind")) else 0.0
    cap_cc_freeze = 1.0 if _has("빙결", "냉기", "冻结", "寒冷", "Freeze", "Cold") else 0.0
    cap_cc_sleep = 1.0 if _has("수면", "沉睡", "Sleep", "sleep") else 0.0
    cap_cc_levitate = 1.0 if _has("공중 부양", "浮空", "Levitate", "levitate") else 0.0
    cap_cc = (
        1.0
        if (
            max(cap_cc_stun, cap_cc_bind, cap_cc_freeze, cap_cc_sleep, cap_cc_levitate) >= 0.5
            or _has("공포", "전율", "마비", "恐惧", "战栗", "Fear")
        )
        else 0.0
    )
    cap_slow = (
        1.0
        if ("sluggish" in skill_bb or _has("정지", "이동 속도 -", "이동 속도가", "停顿", "移动速度-"))
        else 0.0
    )
    cap_silence = 1.0 if text_has_silence(corpus) else 0.0
    cap_status_resist = 1.0 if text_has_status_resist(corpus, sub_id) else 0.0
    cap_debuff = (
        1.0
        if (
            enemy_def_shred > 0
            or enemy_res_shred > 0
            or cap_silence > 0
            or _has("방어력 -", "마법 저항 -", "취약", "침묵", "공격력 -")
        )
        else 0.0
    )
    cap_buff = (
        1.0
        if _has("아군의 공격력", "아군의 공격 속도", "아군의 SP", "아군 유닛의", "고무", "격려")
        else 0.0
    )
    cap_dp = 1.0 if (sub_id == "bearer" or _has("배치 코스트", "코스트를", "코스트 +", "部署费用", "回复费用")) else 0.0
    cap_frd = 1.0 if ("쾌속부활" in tag_set or "快速复活" in tag_set or op.respawn_time <= 25) else 0.0
    cap_shift = (
        1.0
        if ("force" in skill_bb or _has("밀쳐", "끌어당", "강제 이동", "推开", "拉拽", "位移"))
        else 0.0
    )
    cap_summon = 1.0 if ("소환" in tag_set or "召唤" in tag_set or _has("소환물", "소환할 수", "전술 포인트", "召唤物", "召唤一个")) else 0.0
    cap_stealth_reveal = 1.0 if text_has_stealth_reveal(corpus) else 0.0
    cap_self_stealth = 1.0 if text_has_self_stealth(corpus) else 0.0
    cap_immortal = 1.0 if _IMMORTAL_RE.search(corpus) else 0.0
    cap_shield = 1.0 if _SHIELD_RE.search(corpus) else 0.0
    enemy_def_ignore = 1.0 if _DEF_IGNORE_RE.search(corpus) else 0.0
    enemy_res_ignore = 1.0 if _RES_IGNORE_RE.search(corpus) else 0.0
    cap_surv = (
        1.0
        if (
            cap_self_heal > 0
            or cap_immortal > 0
            or cap_shield > 0
            or cap_status_resist > 0
            or ev.active_def > op.effective_def * 1.15
            or ev.active_hp > op.effective_hp * 1.15
            or _has("보호막", "실드", "회피", "저항 효과", "받는 물리", "받는 마법", "HP가 1", "퇴각하지 않")
        )
        else 0.0
    )
    hits_per_sec = (
        0.0
        if (ev.stops_attacking or ev.damage_type == "HEAL")
        else round(float(ev.hit_count) / max(0.1, float(ev.active_interval)), 3)
    )

    cannot_be_healed = 1.0 if inact.cannot_be_healed else 0.0
    has_substitute = 1.0 if sub_id == "dollkeeper" else 0.0
    self_hp_drain = 1.0 if sub_id == "geek" else 0.0
    sp_requires_block = 1.0 if sub_id == "duelist" else 0.0
    ongoing_dp_drain = (
        abs(float(trait_bb.get("cost", -3.0))) / max(1.0, float(trait_bb.get("interval", 3.0)))
        if sub_id == "merchant"
        else 0.0
    )
    dp_refund_ratio = 1.0 if sub_id == "charger" else (0.0 if sub_id == "merchant" else 0.5)
    high_ground_melee = 1.0 if sub_id in HIGH_GROUND_MELEE_SUBPROFESSIONS else 0.0
    can_takeoff = 1.0 if sub_id in TAKEOFF_SUBPROFESSIONS else 0.0
    ground_only_attack = 1.0 if sub_id == "bombarder" else 0.0
    air_priority = 1.0 if sub_id in AIR_PRIORITY_SUBPROFESSIONS else 0.0
    charge_storage = 1.0 if sub_id == "mystic" else 0.0
    uses_deployed_unit = 1.0 if sub_id in DEPLOYED_UNIT_SUBPROFESSIONS else 0.0

    cap_labels = [
        label
        for flag, label in (
            (cap_arts, "마법딜"),
            (cap_true, "트루딜"),
            (cap_elem, "원소"),
            (cap_healing, "아군힐"),
            (hybrid_healer, "주술힐"),
            (cap_elemental_heal, "원소치료"),
            (cap_self_heal, "자힐"),
            (cannot_be_healed, "힐불가"),
            (has_substitute, "대역불사"),
            (1.0 if inact.trait_evasion >= 0.4 else 0.0, "회피50%"),
            (cap_aoe, "광역/다수"),
            (cap_cc, "제어(CC)"),
            (cap_slow, "감속/정지"),
            (cap_debuff, "디버프"),
            (cap_buff, "아군지원"),
            (cap_dp, "코스트+"),
            (ongoing_dp_drain, "지속코스트"),
            (sp_requires_block, "저지SP"),
            (cap_frd, "쾌속부활"),
            (cap_shift, "강제이동"),
            (cap_summon, "소환"),
            (uses_deployed_unit, "장치/소환"),
            (high_ground_melee, "고지대배치"),
            (can_takeoff, "이륙"),
            (cap_stealth_reveal, "은신감지"),
            (cap_self_stealth, "자가은신/위장"),
            (cap_silence, "침묵"),
            (cap_status_resist, "저항/정화"),
            (cap_immortal, "불사/버티기"),
            (cap_shield, "실드/보호막"),
            (cap_surv, "생존강화"),
        )
        if flag >= 0.5
    ]

    range_expansion = float(max(0, ev.active_range_tiles - op.range_tiles))

    tok = cycle.token
    token_cycle_dps = float(tok.cycle_dps) if tok is not None else 0.0
    combined_cycle_dps = float(cycle.combined_cycle_dps)
    token_hp = float(tok.active_hp) if tok is not None else 0.0
    token_def = float(tok.active_def) if tok is not None else 0.0
    token_res = float(tok.active_res) if tok is not None else 0.0
    token_block = float(tok.block_cnt) if tok is not None else 0.0
    token_cost = float(tok.cost) if tok is not None else 0.0
    has_combat_summon = 1.0 if (tok is not None and tok.kind == "COMBAT_SUMMON") else 0.0
    has_trap_token = 1.0 if (tok is not None and tok.kind == "TRAP") else 0.0
    has_support_device = 1.0 if (tok is not None and tok.kind == "SUPPORT_DEVICE") else 0.0
    effective_total_cost = max(1.0, float(op.cost) + token_cost)

    # Layer 2: Special mechanism structure features (elemental injury rate, zone DoT, overcharge, chain spawn, execute)
    ep_ratio = float(skill.modifiers.ep_damage_ratio) if skill is not None else 0.0
    elemental_injury_dps = (
        round((ev.active_atk * ep_ratio) / max(0.1, ev.active_interval), 2)
        if ep_ratio > 0.0
        else 0.0
    )
    has_zone_dot = (
        1.0
        if (
            (skill is not None and skill.modifiers.zone_dps_atk_ratio > 0.0)
            or (
                any(k in skill_desc for k in ("초당", "초마다"))
                and any(k in skill_desc for k in ("대미지", "피해", "손상"))
                and not any(k in skill_desc for k in ("HP가 초당", "초당 HP"))
            )
        )
        else 0.0
    )
    has_overcharge = (
        1.0
        if ("차지의 추가 효과" in skill_desc or "과부하" in skill_desc or "수동 종료 후" in skill_desc)
        else 0.0
    )
    has_stacking_ramp = (
        1.0
        if (
            (skill is not None and skill.modifiers.ramp_avg_factor < 1.0)
            or (
                any(k in skill_desc for k in ("중첩", "점진적으로", "소모할 때마다", "처치할 때마다"))
                and any(k in skill_desc for k in ("공격력", "공격 속도", "대미지"))
            )
        )
        else 0.0
    )
    has_chain_spawn = (
        1.0
        if any(
            k in skill_desc
            for k in ("합병", "상급 형태", "지연 발동", "추가로 바둑돌", "주변 4칸", "2개 소환", "복제")
        )
        else 0.0
    )
    has_execute = (
        1.0
        if any(k in skill_desc for k in ("즉시 쓰러뜨", "즉사", "처형"))
        else 0.0
    )

    features: dict[str, float] = {
        # offense (separated off-skill vs on-skill + exact cycle-averaged + summon DPS)
        "inactive_single_dps": float(inact.inactive_single_dps),
        "inactive_multi_dps": float(inact.inactive_multi_dps),
        "active_atk_per_hit": float(ev.active_atk_per_hit),
        "active_single_dps": float(ev.single_target_dps),
        "active_multi_dps": float(ev.multi_target_dps),
        "cycle_single_dps": float(cycle.cycle_single_dps),
        "cycle_multi_dps": float(cycle.cycle_multi_dps),
        "token_cycle_dps": token_cycle_dps,
        "combined_cycle_dps": combined_cycle_dps,
        "skill_dps_dependency": float(cycle.skill_dps_dependency),
        "off_skill_disabled": 0.0 if inact.can_attack else 1.0,
        "active_interval": float(ev.active_interval),
        "hit_count": float(ev.hit_count),
        "hits_per_sec": float(hits_per_sec),
        "max_targets": float(ev.max_targets),
        "active_range_tiles": float(ev.active_range_tiles),
        "range_lateral_width": float(op.range_lateral_width),
        "range_back_reach": float(op.range_back_reach),
        "range_has_blind_spot": float(op.range_has_blind_spot),
        "active_is_arts": 1.0 if ev.damage_type == "ARTS" else 0.0,
        "active_is_true": 1.0 if ev.damage_type == "TRUE" else 0.0,
        "active_is_elemental": 1.0 if ev.damage_type == "ELEMENTAL" else 0.0,
        "active_is_heal": 1.0 if ev.damage_type == "HEAL" else 0.0,
        "stops_attacking": 1.0 if ev.stops_attacking else 0.0,
        "ground_only_attack": ground_only_attack,
        "air_priority": air_priority,
        "charge_storage": charge_storage,
        # survivability (separated off-skill vs on-skill defense, block, summon tanking & constraints)
        "active_hp": float(ev.active_hp),
        "inactive_def": float(inact.inactive_def),
        "active_def": float(ev.active_def),
        "inactive_res": float(inact.inactive_res),
        "active_res": float(ev.active_res),
        "inactive_block": float(inact.inactive_block),
        "active_block": float(ev.active_block),
        "token_hp": token_hp,
        "token_def": token_def,
        "token_res": token_res,
        "token_block": token_block,
        "taunt_level": float(op.taunt_level),
        "cannot_be_healed": cannot_be_healed,
        "trait_self_hps": float(inact.trait_self_hps),
        "trait_evasion": float(inact.trait_evasion),
        "has_substitute": has_substitute,
        "self_hp_drain": self_hp_drain,
        # utility (cost, upkeep, deployment flexibility, unit/device/trap breakdown)
        "cost": float(op.cost),
        "respawn_time": float(op.respawn_time),
        "dps_per_cost": float(combined_cycle_dps / effective_total_cost),
        "hp_per_cost": float((ev.active_hp + token_hp) / effective_total_cost),
        "is_ranged": float(op.is_ranged),
        "rarity": float(op.rarity),
        "ongoing_dp_drain": ongoing_dp_drain,
        "dp_refund_ratio": dp_refund_ratio,
        "high_ground_melee": high_ground_melee,
        "can_takeoff": can_takeoff,
        "uses_deployed_unit": 1.0 if (uses_deployed_unit > 0.0 or tok is not None) else 0.0,
        "token_cost": token_cost,
        "has_combat_summon": has_combat_summon,
        "has_trap_token": has_trap_token,
        "has_support_device": has_support_device,
        # skill (isolated to THIS skill: first-cast, cycle period, duration, uptime, archetype)
        "sp_cost": sp_cost,
        "init_sp_ratio": init_sp_ratio,
        "first_cast_sec": first_cast_sec,
        "cycle_sec": cycle_sec,
        "active_duration_sec": active_duration_sec,
        "uptime": uptime,
        "max_charge": max_charge,
        "range_expansion": range_expansion,
        "is_manual": is_manual,
        "is_auto": is_auto,
        "is_passive": is_passive,
        "is_infinite": is_infinite,
        "is_ammo": is_ammo,
        "is_power_strike": is_power_strike,
        "is_attack_sp": is_attack_sp,
        "is_defensive_sp": is_defensive_sp,
        "sp_requires_block": sp_requires_block,
        "cap_arts_damage": cap_arts,
        "cap_true_damage": cap_true,
        "cap_elemental": cap_elem,
        "cap_healing": cap_healing,
        "hybrid_healer": hybrid_healer,
        "cap_elemental_heal": cap_elemental_heal,
        "cap_self_heal": cap_self_heal,
        "cap_aoe": cap_aoe,
        "cap_crowd_control": cap_cc,
        "cap_cc_stun": cap_cc_stun,
        "cap_cc_bind": cap_cc_bind,
        "cap_cc_freeze": cap_cc_freeze,
        "cap_cc_sleep": cap_cc_sleep,
        "cap_cc_levitate": cap_cc_levitate,
        "cap_slow": cap_slow,
        "cap_silence": cap_silence,
        "cap_status_resist": cap_status_resist,
        "cap_debuff": cap_debuff,
        "cap_buff_support": cap_buff,
        "cap_dp_gen": cap_dp,
        "cap_fast_redeploy": cap_frd,
        "cap_shift": cap_shift,
        "cap_summon": cap_summon,
        "cap_stealth_reveal": cap_stealth_reveal,
        "cap_self_stealth": cap_self_stealth,
        "cap_immortal": cap_immortal,
        "cap_shield": cap_shield,
        "cap_survivability_kit": cap_surv,
        "enemy_def_shred": enemy_def_shred,
        "enemy_res_shred": enemy_res_shred,
        "enemy_def_ignore": enemy_def_ignore,
        "enemy_res_ignore": enemy_res_ignore,
        "elemental_injury_dps": elemental_injury_dps,
        "has_zone_dot": has_zone_dot,
        "has_overcharge": has_overcharge,
        "has_stacking_ramp": has_stacking_ramp,
        "has_chain_spawn": has_chain_spawn,
        "has_execute": has_execute,
    }

    return OperatorLoadout(
        loadout_id=loadout_id,
        operator=op,
        skill=skill,
        skill_slot=slot,
        active_eval=ev,
        cycle=cycle,
        features=features,
        capabilities=cap_labels,
    )


def build_all_loadouts(operators: list[OperatorStats]) -> list[OperatorLoadout]:
    """Expand every operator into one loadout per equipped skill (or S0 if skill-less)."""
    loadouts: list[OperatorLoadout] = []
    for op in operators:
        if op.skills:
            for skill in op.skills:
                loadouts.append(build_loadout_record(op, skill))
        else:
            loadouts.append(build_loadout_record(op, None))
    return loadouts


def vectorize_loadouts(
    operators: list[OperatorStats],
    *,
    groups_cfg: dict[str, dict[str, float]] | None = None,
    group_weights: dict[str, float] | None = None,
    log_features: tuple[str, ...] | None = None,
) -> LoadoutVectorBundle:
    """Build independently L2-normalized 5-axis vectors for all `(operator, skill)` loadouts."""
    loadouts = build_all_loadouts(operators)
    if not loadouts:
        raise ValueError("Cannot vectorize an empty loadout list.")

    cfg = groups_cfg or LOADOUT_GROUPS
    log_set = set(LOADOUT_LOG_FEATURES if log_features is None else log_features)
    g_weights = dict(LOADOUT_GROUP_WEIGHTS)
    if group_weights:
        g_weights.update(group_weights)

    numeric_group_names = list(cfg.keys())
    group_feat_lists = {g: list(feats.keys()) for g, feats in cfg.items()}
    all_num_feats = [f for feats in group_feat_lists.values() for f in feats]
    num_weights = np.array(
        [float(cfg[g][f]) for g in numeric_group_names for f in cfg[g]], dtype=np.float64
    )

    n_loadouts = len(loadouts)
    transformed = np.zeros((n_loadouts, len(all_num_feats)), dtype=np.float64)
    for row_idx, lo in enumerate(loadouts):
        for col_idx, feat_name in enumerate(all_num_feats):
            val = float(lo.features[feat_name])
            if feat_name in log_set:
                val = float(np.log1p(max(val, 0.0)))
            transformed[row_idx, col_idx] = val

    means = transformed.mean(axis=0)
    stds = transformed.std(axis=0)
    safe_stds = np.where(stds > 1e-12, stds, 1.0)
    z_mat = np.where(stds > 1e-12, (transformed - means) / safe_stds, 0.0)
    weighted = z_mat * num_weights

    group_vectors: dict[str, np.ndarray] = {}
    cursor = 0
    for g_name in numeric_group_names:
        w = len(group_feat_lists[g_name])
        group_vectors[g_name] = _l2_normalize_rows(weighted[:, cursor : cursor + w])
        cursor += w

    # Categorical 'role' group (profession + sub_profession_id)
    profs = sorted({lo.operator.profession for lo in loadouts})
    subprofs = sorted({lo.operator.sub_profession_id for lo in loadouts})
    prof_idx = {p: i for i, p in enumerate(profs)}
    subprof_idx = {sp: i for i, sp in enumerate(subprofs)}

    role_mat = np.zeros((n_loadouts, len(profs) + len(subprofs)), dtype=np.float64)
    offset = len(profs)
    for row_idx, lo in enumerate(loadouts):
        role_mat[row_idx, prof_idx[lo.operator.profession]] = DEFAULT_PROFESSION_WEIGHT
        role_mat[row_idx, offset + subprof_idx[lo.operator.sub_profession_id]] = (
            DEFAULT_SUBPROFESSION_WEIGHT
        )
    group_vectors["role"] = _l2_normalize_rows(role_mat)

    pure_stat_groups = [g for g in ("offense", "survivability", "utility") if g in group_vectors]
    vectors_stats_only = _combine_group_vectors(group_vectors, pure_stat_groups, g_weights)
    vectors_full = _combine_group_vectors(
        group_vectors, [*numeric_group_names, "role"], g_weights
    )

    return LoadoutVectorBundle(
        loadouts=loadouts,
        loadout_ids=[lo.loadout_id for lo in loadouts],
        group_features=group_feat_lists,
        group_weights={k: float(g_weights[k]) for k in [*numeric_group_names, "role"]},
        group_vectors=group_vectors,
        vectors_full=vectors_full,
        vectors_stats_only=vectors_stats_only,
    )


def save_loadout_vectors(
    bundle: LoadoutVectorBundle,
    *,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Path:
    """Persist compressed loadout vector matrices to artifacts/loadouts.npz."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifacts_dir / LOADOUTS_ARTIFACT.name
    payload: dict[str, np.ndarray] = {
        "loadout_ids": np.array(bundle.loadout_ids, dtype=str),
        "vectors_full": bundle.vectors_full.astype(np.float32),
        "vectors_stats_only": bundle.vectors_stats_only.astype(np.float32),
    }
    for g_name, g_mat in bundle.group_vectors.items():
        payload[f"group_{g_name}"] = g_mat.astype(np.float32)
    np.savez_compressed(out_path, **payload)
    return out_path


def load_loadout_bundle(
    operators: list[OperatorStats],
    *,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> LoadoutVectorBundle:
    """Load precomputed loadout vectors if aligned with operators, else compute in-memory."""
    npz_path = artifacts_dir / LOADOUTS_ARTIFACT.name
    loadouts = build_all_loadouts(operators)
    expected_ids = [lo.loadout_id for lo in loadouts]
    group_feat_lists = {g: list(feats.keys()) for g, feats in LOADOUT_GROUPS.items()}
    group_keys = [*LOADOUT_GROUPS.keys(), "role"]

    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as data:
            saved_ids = data["loadout_ids"].tolist()
            if saved_ids == expected_ids and all(f"group_{g}" in data for g in group_keys):
                return LoadoutVectorBundle(
                    loadouts=loadouts,
                    loadout_ids=saved_ids,
                    group_features=group_feat_lists,
                    group_weights={k: float(LOADOUT_GROUP_WEIGHTS[k]) for k in group_keys},
                    group_vectors={g: data[f"group_{g}"].astype(np.float64) for g in group_keys},
                    vectors_full=data["vectors_full"].astype(np.float64),
                    vectors_stats_only=data["vectors_stats_only"].astype(np.float64),
                )

    return vectorize_loadouts(operators)


class LoadoutSimilarityEngine:
    """Query similar `(operator, equipped_skill)` loadouts with live custom group weights."""

    def __init__(self, bundle: LoadoutVectorBundle):
        self.bundle = bundle
        self._id_to_index: dict[str, int] = {
            lid: idx for idx, lid in enumerate(bundle.loadout_ids)
        }
        self._char_to_loadouts: dict[str, list[tuple[int, OperatorLoadout]]] = {}
        self.operators: list[OperatorStats] = []
        seen_chars: set[str] = set()
        for idx, lo in enumerate(bundle.loadouts):
            cid = lo.operator.char_id
            self._char_to_loadouts.setdefault(cid, []).append((idx, lo))
            if cid not in seen_chars:
                seen_chars.add(cid)
                self.operators.append(lo.operator)

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path = ARTIFACTS_DIR) -> LoadoutSimilarityEngine:
        import json

        ops_path = artifacts_dir / OPERATORS_ARTIFACT.name
        if not ops_path.exists():
            raise FileNotFoundError(f"Operators artifact not found: {ops_path}")
        raw_ops = json.loads(ops_path.read_text(encoding="utf-8"))
        operators = [OperatorStats.model_validate(item) for item in raw_ops]
        return cls(load_loadout_bundle(operators, artifacts_dir=artifacts_dir))

    def loadouts_for_operator(self, char_id: str) -> list[OperatorLoadout]:
        return [lo for _, lo in self._char_to_loadouts.get(char_id, [])]

    def resolve_loadout(
        self, query: str, *, skill_slot: int | None = None
    ) -> tuple[int, OperatorLoadout]:
        """Resolve a loadout by `char_id#S3`, `실버애쉬 S3`, or `(name, skill_slot)`."""
        q = query.strip()
        if not q:
            raise OperatorLookupError("Loadout query cannot be empty.")

        if q in self._id_to_index:
            idx = self._id_to_index[q]
            return idx, self.bundle.loadouts[idx]

        # Parse inline skill suffix such as "실버애쉬 S3" or "char_172_svrash#S2"
        inferred_slot = skill_slot
        m = _LOADOUT_QUERY_RE.match(q)
        if m and inferred_slot is None:
            q = m.group(1).strip()
            inferred_slot = int(m.group(2))

        op = self._resolve_operator(q)
        entries = self._char_to_loadouts[op.char_id]
        if inferred_slot is None:
            # Default to the highest skill slot (e.g., S3 for 6-star, S2 for 4-5-star, S0 for 1-2-star)
            return entries[-1]

        for idx, lo in entries:
            if lo.skill_slot == inferred_slot:
                return idx, lo
        avail = [f"S{lo.skill_slot}" for _, lo in entries]
        raise OperatorLookupError(
            f"{op.name} ({op.char_id}) has no S{inferred_slot} (available: {', '.join(avail)})"
        )

    def _resolve_operator(self, query: str) -> OperatorStats:
        q = query.strip()
        if q in self._char_to_loadouts:
            return self._char_to_loadouts[q][0][1].operator

        q_lower = q.lower()
        exact = [
            op
            for op in self.operators
            if op.name.lower() == q_lower or op.appellation.lower() == q_lower
        ]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise OperatorLookupError(
                f"Multiple operators match '{query}': "
                + ", ".join(f"{o.name} ({o.char_id})" for o in exact),
                candidates=exact,
            )

        partial = [
            op
            for op in self.operators
            if q_lower in op.char_id.lower()
            or q_lower in op.name.lower()
            or q_lower in op.appellation.lower()
        ]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            raise OperatorLookupError(
                f"Ambiguous query '{query}': "
                + ", ".join(f"{o.name} ({o.char_id})" for o in partial[:10]),
                candidates=partial[:10],
            )
        raise OperatorLookupError(f"Operator not found: '{query}'")

    def find_similar(
        self,
        query: str,
        *,
        skill_slot: int | None = None,
        top_k: int = 15,
        mode: LoadoutVectorMode = "full",
        custom_weights: dict[str, float] | None = None,
        exclude_same_operator: bool = True,
        profession: str | None = None,
        rarity: int | None = None,
        same_profession: bool = False,
        exclude_same_profession: bool = False,
    ) -> tuple[OperatorLoadout, list[LoadoutSimilarityMatch]]:
        """Find the top-K most similar `(operator, skill)` loadouts."""
        src_idx, src_lo = self.resolve_loadout(query, skill_slot=skill_slot)

        group_cosines: dict[str, np.ndarray] = {
            g_name: mat @ mat[src_idx]
            for g_name, mat in self.bundle.group_vectors.items()
        }

        if mode == "custom" and custom_weights:
            total_w = 0.0
            cosines = np.zeros(len(self.bundle.loadouts), dtype=np.float64)
            for g_name, g_cos in group_cosines.items():
                w = float(custom_weights.get(g_name, 0.0))
                if w > 0.0:
                    cosines += w * g_cos
                    total_w += w
            if total_w > 0.0:
                cosines /= total_w
            else:
                cosines = self.bundle.vectors_full @ self.bundle.vectors_full[src_idx]
        elif mode == "full":
            cosines = self.bundle.vectors_full @ self.bundle.vectors_full[src_idx]
        elif mode == "stats":
            cosines = self.bundle.vectors_stats_only @ self.bundle.vectors_stats_only[src_idx]
        elif mode in group_cosines:
            cosines = group_cosines[mode]
        else:
            raise ValueError(
                f"Invalid loadout mode '{mode}'. Choose from: {', '.join(VALID_LOADOUT_MODES)}."
            )

        distances = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.clip(cosines, -1.0, 1.0)))
        order = np.argsort(-cosines)
        prof_upper = profession.upper() if profession else None
        matches: list[LoadoutSimilarityMatch] = []

        for idx in order:
            idx_int = int(idx)
            if idx_int == src_idx:
                continue
            cand = self.bundle.loadouts[idx_int]
            if exclude_same_operator and cand.operator.char_id == src_lo.operator.char_id:
                continue
            if prof_upper and cand.operator.profession != prof_upper:
                continue
            if rarity is not None and cand.operator.rarity != rarity:
                continue
            if same_profession and cand.operator.profession != src_lo.operator.profession:
                continue
            if exclude_same_profession and cand.operator.profession == src_lo.operator.profession:
                continue

            matches.append(
                LoadoutSimilarityMatch(
                    loadout=cand,
                    cosine_similarity=float(np.clip(cosines[idx_int], -1.0, 1.0)),
                    euclidean_distance=float(distances[idx_int]),
                    group_similarities={
                        g: float(np.clip(g_cos[idx_int], -1.0, 1.0))
                        for g, g_cos in group_cosines.items()
                    },
                )
            )
            if len(matches) >= top_k:
                break

        return src_lo, matches

    def compare(
        self,
        query_a: str,
        query_b: str,
        *,
        skill_slot_a: int | None = None,
        skill_slot_b: int | None = None,
    ) -> LoadoutPairComparison:
        """Compare two `(operator, skill)` loadouts across all 5 axes and active features."""
        idx_a, lo_a = self.resolve_loadout(query_a, skill_slot=skill_slot_a)
        idx_b, lo_b = self.resolve_loadout(query_b, skill_slot=skill_slot_b)

        cos_full = float(
            np.clip(np.dot(self.bundle.vectors_full[idx_a], self.bundle.vectors_full[idx_b]), -1.0, 1.0)
        )
        cos_stats = float(
            np.clip(
                np.dot(self.bundle.vectors_stats_only[idx_a], self.bundle.vectors_stats_only[idx_b]),
                -1.0,
                1.0,
            )
        )
        group_sims = {
            g: float(np.clip(np.dot(mat[idx_a], mat[idx_b]), -1.0, 1.0))
            for g, mat in self.bundle.group_vectors.items()
        }

        diffs_by_group: dict[str, dict[str, tuple[float, float, float]]] = {}
        for g_name, feats in self.bundle.group_features.items():
            diffs: dict[str, tuple[float, float, float]] = {}
            for feat in feats:
                va = float(lo_a.features[feat])
                vb = float(lo_b.features[feat])
                diffs[feat] = (va, vb, round(vb - va, 4))
            diffs_by_group[g_name] = diffs

        return LoadoutPairComparison(
            source=lo_a,
            target=lo_b,
            cosine_similarity_full=cos_full,
            cosine_similarity_stats=cos_stats,
            group_similarities=group_sims,
            feature_diffs_by_group=diffs_by_group,
        )


_STORY_OP_CACHE: dict[str, OperatorStats | None] = {}
_STORY_LOADOUT_CACHE: dict[tuple[str, int], OperatorLoadout | None] = {}
_STORY_TABLES_CACHE: dict[str, dict] | None = None


def resolve_story_operator_loadout(
    char_id: str,
    skill_slot: int = 1,
) -> OperatorLoadout | None:
    """On-demand loader for non-obtainable story-only operators (e.g. 16-18 Sharp/Pith/Touch/Stormeye).

    Parses the unit directly from local `character_table.json` without polluting the
    playable operator index, and caches both the parsed `OperatorStats` and `OperatorLoadout`.
    """
    key = (str(char_id), int(skill_slot))
    if key in _STORY_LOADOUT_CACHE:
        return _STORY_LOADOUT_CACHE[key]

    op = _STORY_OP_CACHE.get(char_id)
    if char_id not in _STORY_OP_CACHE:
        global _STORY_TABLES_CACHE
        if _STORY_TABLES_CACHE is None:
            from src.core.config import DATA_DIR, LOCK_FILE
            from src.core.parser import load_merged_excel_json
            from src.core.sync import load_lock

            try:
                server = load_lock(LOCK_FILE).get("server", "kr")
            except Exception:
                server = "kr"
            tables: dict[str, dict] = {}
            for name in (
                "character_table.json",
                "range_table.json",
                "skill_table.json",
                "uniequip_table.json",
                "battle_equip_table.json",
            ):
                try:
                    tables[name] = load_merged_excel_json(
                        name,
                        data_dir=DATA_DIR,
                        server=server,
                        nested=(name == "uniequip_table.json"),
                    )
                except Exception:
                    tables[name] = {}
            _STORY_TABLES_CACHE = tables

        char_table = _STORY_TABLES_CACHE.get("character_table.json") or {}
        raw_char = char_table.get(char_id)
        if (
            isinstance(raw_char, dict)
            and raw_char.get("profession") not in {"TOKEN", "TRAP", None}
            and raw_char.get("phases")
        ):
            from src.core.parser import parse_single_operator

            try:
                op = parse_single_operator(
                    char_id,
                    raw_char,
                    range_table=_STORY_TABLES_CACHE.get("range_table.json"),
                    skill_table=_STORY_TABLES_CACHE.get("skill_table.json"),
                    uniequip_table=_STORY_TABLES_CACHE.get("uniequip_table.json"),
                    battle_equip_table=_STORY_TABLES_CACHE.get("battle_equip_table.json"),
                    character_table=char_table,
                )
            except Exception:
                op = None
        else:
            op = None
        _STORY_OP_CACHE[char_id] = op

    if op is None:
        _STORY_LOADOUT_CACHE[key] = None
        return None

    chosen_skill: SkillSummary | None = None
    if skill_slot > 0 and op.skills:
        for s in op.skills:
            if s.slot == skill_slot:
                chosen_skill = s
                break
        if chosen_skill is None:
            chosen_skill = op.skills[0]
    lo = build_loadout_record(op, chosen_skill)
    _STORY_LOADOUT_CACHE[key] = lo
    return lo
