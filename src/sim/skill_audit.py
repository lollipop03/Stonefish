"""Automated simulator skill parser auditor & engine interpretation summarizer.

Scans every operator loadout against `_build_ally_unit` to detect structural
misinterpretations before they silently distort combat simulations:
  - `SELF_STUN_AS_ENEMY_STUN`: end-of-skill self-stun leaked into enemy `skill_stun_sec`
  - `SUSTAINED_PERMASTUN`: sustained skill (>=8s) with 100%-prob >=2s per-hit stun
  - `MELEE_AURA_RANGE_LEAK`: melee aura/ally-buff/cast range used as normal melee attack range
  - `UNHANDLED_INVULN_OR_NOACT`: invulnerable/unactionable skill lacking startup/stop flags
  - `ZERO_PARSED_EFFECT`: active timed skill whose parsed combat stats & effects are all no-op
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from src.ml.active_learner import create_manual_placement_hint
from src.operators.loadout import OperatorLoadout
from src.sim.battle_sim import _AllyUnit, _build_ally_unit
from src.sim.stage import StageProfile


@dataclass(frozen=True)
class SkillAuditIssue:
    severity: str  # "error" | "warning" | "info"
    code: str
    char_id: str
    operator_name: str
    skill_slot: int
    skill_id: str
    message: str


@dataclass(frozen=True)
class SkillAuditReport:
    total_checked: int
    issues: tuple[SkillAuditIssue, ...]

    @property
    def errors(self) -> list[SkillAuditIssue]:
        return [x for x in self.issues if x.severity == "error"]

    @property
    def warnings(self) -> list[SkillAuditIssue]:
        return [x for x in self.issues if x.severity == "warning"]

    @property
    def infos(self) -> list[SkillAuditIssue]:
        return [x for x in self.issues if x.severity == "info"]


def summarize_ally_unit_skill(u: _AllyUnit) -> str:
    """Return a concise Korean 1-line summary of how the battle simulator interprets `u`'s active skill."""
    parts: list[str] = []
    if u.skill_invuln_startup > 0.0:
        s_txt = f"{u.skill_invuln_startup:g}s 무적·0저지"
        if u.skill_invuln_slow_pct > 0.0:
            s_txt += f"·이속-{int(round(u.skill_invuln_slow_pct * 100))}%"
        if u.skill_invuln_wakeup_stun_sec > 0.0:
            s_txt += f" → 각성 {u.skill_invuln_wakeup_stun_sec:g}s 기절"
        parts.append(s_txt)
    if u.skill_cast_aoe_atk_scale > 0.0 or u.skill_cast_aoe_stun_sec > 0.0:
        c_bits: list[str] = []
        if u.skill_cast_aoe_atk_scale > 0.0:
            c_bits.append(f"{int(round(u.skill_cast_aoe_atk_scale * 100))}% 광역")
        if u.skill_cast_aoe_stun_sec > 0.0:
            c_bits.append(f"{u.skill_cast_aoe_stun_sec:g}s 기절")
        parts.append("발동시 " + "·".join(c_bits))
    if u.skill_stops_attacking:
        parts.append("공격중지·0저지")
    else:
        if u.base_atk > 0.0 and abs(u.active_atk - u.base_atk) / u.base_atk >= 0.05:
            pct = int(round(((u.active_atk / u.base_atk) - 1.0) * 100))
            parts.append(f"공{pct:+d}%")
        if u.base_def > 0.0 and abs(u.active_def - u.base_def) / u.base_def >= 0.05:
            pct = int(round(((u.active_def / u.base_def) - 1.0) * 100))
            parts.append(f"방{pct:+d}%")
        if u.hit_count > 1:
            parts.append(f"{u.hit_count}연타")
        if u.active_targets > u.base_targets:
            parts.append(f"{u.active_targets}타겟")
        if u.skill_attacks_use_base_cells:
            parts.append("근접평타유지")
    if u.skill_undying:
        parts.append("불사")
    if u.skill_stun_sec > 0.0:
        prob_s = f"{int(round(u.skill_stun_prob * 100))}% " if u.skill_stun_prob < 0.999 else ""
        parts.append(f"평타 {prob_s}기절 {u.skill_stun_sec:g}s")
    if u.dp_gen_amount > 0.0:
        parts.append(f"DP+{u.dp_gen_amount:g}")
    if u.skill_range_ally_def_pct > 0.0:
        parts.append(f"아군방+{int(round(u.skill_range_ally_def_pct * 100))}%")
    if u.skill_range_ally_res_pct > 0.0:
        parts.append(f"아군마저+{int(round(u.skill_range_ally_res_pct * 100))}%")
    if u.skill_range_slow_pct > 0.0:
        parts.append(f"범위감속-{int(round(u.skill_range_slow_pct * 100))}%")
    if u.skill_zone_dps_ratio > 0.0:
        parts.append(f"장판 {int(round(u.skill_zone_dps_ratio * 100))}%/s")
    if u.skill_end_self_stun_sec > 0.0:
        parts.append(f"종료후 자가기절 {u.skill_end_self_stun_sec:g}s")
    if u.is_infinite:
        parts.append("무한지속")
    elif u.is_ammo_skill and u.ammo_max > 0:
        parts.append(f"탄약 {u.ammo_max}발")
    elif u.duration > 0.0:
        parts.append(f"{u.duration:g}s")
    return " · ".join(parts) if parts else "기본 강화"


def audit_loadout_skill(
    lo: OperatorLoadout,
    u: _AllyUnit,
) -> list[SkillAuditIssue]:
    """Audit one parsed `(OperatorLoadout, _AllyUnit)` pair for known structural parser bugs."""
    sk = lo.skill
    if sk is None:
        return []
    issues: list[SkillAuditIssue] = []
    op = lo.operator
    desc = sk.description or ""
    bb = sk.blackboard or {}

    def _add(sev: str, code: str, msg: str) -> None:
        issues.append(
            SkillAuditIssue(
                severity=sev,
                code=code,
                char_id=op.char_id,
                operator_name=op.name,
                skill_slot=int(lo.skill_slot),
                skill_id=sk.skill_id,
                message=msg,
            )
        )

    # 1) End-of-skill self-stun leaked into enemy on-hit stun
    is_self_stun_desc = bool(re.search(r"종료\s*후[^.。\n]{0,24}기절", desc)) and (
        "해당 상태 종료 후" not in desc
        and "주변의 지상 적" not in desc
        and not any(k in desc for k in ("종료 후 적", "종료 후 목표", "종료 후 주변"))
    )
    has_explicit_atk_stun = any(float(bb.get(k, 0.0)) > 0.0 for k in ("attack@stun", "attack@s2_stun", "attack@s3_stun"))
    if is_self_stun_desc and u.skill_stun_sec > 0.0 and not has_explicit_atk_stun:
        _add(
            "error",
            "SELF_STUN_AS_ENEMY_STUN",
            f"종료 후 자가 기절이 적 매평타 기절(skill_stun_sec={u.skill_stun_sec})로 오인됨",
        )

    # 2) Sustained 100%-prob >=2.0s per-hit stun (almost always a misread 1-time/trap/chance stun)
    if (
        u.skill_stun_sec >= 2.0
        and u.skill_stun_prob >= 0.99
        and (u.duration >= 8.0 or u.is_infinite)
        and not u.skill_stops_attacking
    ):
        _add(
            "error",
            "SUSTAINED_PERMASTUN",
            f"지속 {u.duration:g}s 동안 매 평타 100% {u.skill_stun_sec:g}s 기절 — 1회성/함정/확률 기절 오인 의심",
        )

    # 3) Melee aura/ally/cast wide skill_cells leaking into melee normal attack range
    if (
        (not u.is_ranged)
        and (not u.is_pure_heal)
        and (not u.skill_stops_attacking)
        and (not u.is_power_strike)
        and (u.duration > 0.0 or u.is_infinite)
        and u.skill_zone_dps_ratio <= 0.0
        and len(u.skill_cells) >= 6
        and len(u.base_cells) <= 3
        and not u.skill_attacks_use_base_cells
        and not any(
            k in desc
            for k in ("공격 범위 확대", "공격 거리", "범위 내의 적", "범위 내 최대", "연막 내의", "검의 비", "전방으로 방향 전환")
        )
        and any(
            k in desc
            for k in (
                "주변 다른 아군",
                "주변 기타 아군",
                "주변 아군",
                "주변 1명 아군",
                "주변의 모든 아군",
                "저지하고 있는 모든 적",
                "발동 즉시",
                "배치 즉시",
                "즉시 주변",
            )
        )
    ):
        _add(
            "error",
            "MELEE_AURA_RANGE_LEAK",
            f"근접 오퍼레이터의 오라/소환/즉시 범위({len(u.skill_cells)}칸)가 지속 평타 사거리로 사용됨",
        )

    # 4) Unhandled no-act / invulnerable phrasing
    if (
        any(k in desc for k in ("행동 불가", "대미지를 받지 않"))
        and not u.skill_stops_attacking
        and u.skill_invuln_startup <= 0.0
        and not u.skill_undying
    ):
        _add(
            "warning",
            "UNHANDLED_INVULN_OR_NOACT",
            "행동 불가/무적 설명이 있으나 skill_invuln_startup 또는 skill_stops_attacking이 비어 있음",
        )

    # 5) Active timed skill with near-zero parsed combat effect
    no_effect = (
        u.duration > 0.0
        and abs(u.active_atk - u.base_atk) < 1.0
        and abs(u.active_def - u.base_def) < 1.0
        and abs(u.active_bat - u.base_bat) < 0.01
        and u.active_targets == u.base_targets
        and u.hit_count == 1
        and u.dp_gen_amount == 0.0
        and not u.skill_stops_attacking
        and u.skill_zone_dps_ratio == 0.0
        and u.skill_range_slow_pct == 0.0
        and u.skill_stun_sec == 0.0
        and u.skill_invuln_startup == 0.0
        and u.skill_cast_aoe_atk_scale == 0.0
        and u.skill_cast_aoe_stun_sec == 0.0
        and u.skill_regen_hps == 0.0
        and u.skill_dmg_reduction == 0.0
        and u.skill_cast_heal_ratio == 0.0
        and u.skill_cast_barrier_ratio == 0.0
        and u.bard_insp_atk_ratio == 0.0
        and u.skill_range_ally_def_pct == 0.0
        and u.skill_range_ally_res_pct == 0.0
        and u.skill_range_ally_heal_ratio == 0.0
        and u.active_block == u.base_block
        and not u.skill_stealth
        and u.skill_hp_bonus == 0.0
        and not u.is_kaltsit
        and not u.is_ling_owner
    )
    if no_effect:
        _add(
            "info",
            "ZERO_PARSED_EFFECT",
            f"지속 스킬({u.duration:g}s)이지만 기본 상태와 파싱 차이가 없음 (bb={list(bb.keys())[:5]})",
        )

    return issues


def audit_all_loadouts(
    loadouts: Sequence[OperatorLoadout],
    stage: StageProfile,
) -> SkillAuditReport:
    """Run structural skill parser audits across all provided `OperatorLoadout`s."""
    melee_rc = next(
        ((c.row, c.col) for row in stage.tile_grid for c in row if c.buildable_type == "MELEE"),
        (0, 0),
    )
    ranged_rc = next(
        ((c.row, c.col) for row in stage.tile_grid for c in row if c.buildable_type == "RANGED"),
        melee_rc,
    )
    all_issues: list[SkillAuditIssue] = []
    checked = 0
    for lo in loadouts:
        if lo.skill is None:
            continue
        checked += 1
        rc = ranged_rc if lo.operator.position == "RANGED" else melee_rc
        hint = create_manual_placement_hint(stage, lo, rc[0], rc[1], 0)
        u = _build_ally_unit(0, hint, stage, None)
        all_issues.extend(audit_loadout_skill(lo, u))
    return SkillAuditReport(total_checked=checked, issues=tuple(all_issues))
