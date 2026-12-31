"""Adapter layer converting raw ArknightsGamedata JSON tables into validated OperatorStats."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.operators.combat import (
    DamageType,
    classify_basic_damage_type,
    evaluate_operator_with_skill,
)
from src.core.config import DATA_DIR, LOCK_FILE
from src.core.models import (
    KitProfile,
    ModuleSummary,
    OperatorPhaseSpec,
    OperatorStats,
    PotentialSummary,
    SkillModifiers,
    SkillSummary,
    TalentSummary,
    TokenKind,
    TokenSummary,
)
from src.core.sync import load_lock

_TIER_PATTERN = re.compile(r"^TIER_(\d+)$")
_EXCLUDED_PROFESSIONS = frozenset({"TOKEN", "TRAP"})
_RICHTEXT_TAG_RE = re.compile(r"</?[@$][^>]*>|<\s*/\s*>")
_PLACEHOLDER_RE = re.compile(r"\{(-?)([a-zA-Z0-9_@.\[\]]+)(?::([^}]*))?\}")


def clean_rich_text(text: str | None) -> str:
    """Remove Arknights UI markup tags such as <@ba.vup> and </>."""
    if not text:
        return ""
    cleaned = _RICHTEXT_TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def format_skill_description(
    raw_desc: str | None, blackboard: dict[str, float]
) -> str:
    """Render Arknights skill description templates using blackboard values."""
    if not raw_desc:
        return ""

    bb_lower = {k.lower(): v for k, v in blackboard.items()}

    def _replace(match: re.Match[str]) -> str:
        neg_sign, key, fmt_spec = match.group(1), match.group(2), match.group(3) or ""
        val = blackboard.get(key)
        if val is None:
            val = bb_lower.get(key.lower())
        if val is None:
            return match.group(0)
        if neg_sign == "-":
            val = -val

        if "%" in fmt_spec:
            pct = val * 100.0
            if ".0" in fmt_spec or fmt_spec == "0%":
                return f"{pct:.0f}%"
            if ".1" in fmt_spec or "0.0%" in fmt_spec:
                return f"{pct:.1f}%"
            return f"{pct:g}%"
        if ".0" in fmt_spec or fmt_spec == "0":
            return f"{val:.0f}"
        if ".1" in fmt_spec or fmt_spec == "0.0":
            return f"{val:.1f}"
        if ".2" in fmt_spec or fmt_spec == "0.00":
            return f"{val:.2f}"
        return f"{val:g}"

    substituted = _PLACEHOLDER_RE.sub(_replace, raw_desc)
    return clean_rich_text(substituted)


def parse_rarity(raw_rarity: Any) -> int:
    """Normalize upstream rarity ('TIER_1'..'TIER_6' or legacy int 0..5) to 1..6."""
    if isinstance(raw_rarity, int):
        if 0 <= raw_rarity <= 5:
            return raw_rarity + 1
        if 1 <= raw_rarity <= 6:
            return raw_rarity
        raise ValueError(f"Out-of-range integer rarity: {raw_rarity}")

    if isinstance(raw_rarity, str):
        match = _TIER_PATTERN.match(raw_rarity.strip())
        if match:
            return int(match.group(1))
        if raw_rarity.isdigit():
            return parse_rarity(int(raw_rarity))

    raise ValueError(f"Unrecognized rarity value: {raw_rarity!r}")


def _extract_range_geometry(
    range_id: str | None, range_table: dict[str, Any]
) -> tuple[int, int, int, int, float]:
    """Return (tile_count, max_forward, lateral_width, back_reach, has_blind_spot)."""
    if not range_id or range_id not in range_table:
        return 0, 0, 0, 0, 0.0
    grids = range_table[range_id].get("grids") or []
    if not grids:
        return 0, 0, 0, 0, 0.0
    cols = [int(g.get("col", 0)) for g in grids]
    rows = [int(g.get("row", 0)) for g in grids]
    tile_count = len(grids)
    max_forward = max(0, max(cols))
    lateral_width = max(abs(r) for r in rows)
    back_reach = max(0, -min(cols))
    has_blind_spot = 1.0 if min(cols) > 0 else 0.0
    return tile_count, max_forward, lateral_width, back_reach, has_blind_spot


def _extract_favor_bonuses(raw_char: dict[str, Any]) -> tuple[int, int, int, float]:
    favor_frames = raw_char.get("favorKeyFrames") or []
    if not favor_frames:
        return 0, 0, 0, 0.0
    max_favor = favor_frames[-1].get("data") or {}
    return (
        int(max_favor.get("maxHp", 0) or 0),
        int(max_favor.get("atk", 0) or 0),
        int(max_favor.get("def", 0) or 0),
        float(max_favor.get("magicResistance", 0.0) or 0.0),
    )


def _extract_module_summary(
    char_id: str,
    uniequip_table: dict[str, Any],
    battle_equip_table: dict[str, Any],
) -> ModuleSummary:
    char_equip_map = uniequip_table.get("charEquip") or {}
    equip_dict = uniequip_table.get("equipDict") or {}
    equip_ids = char_equip_map.get(char_id) or []

    advanced_ids: list[str] = []
    names: list[str] = []
    type_names: list[str] = []
    best_hp = 0.0
    best_atk = 0.0
    best_def = 0.0
    best_res = 0.0
    best_aspd = 0.0

    for eid in equip_ids:
        meta = equip_dict.get(eid) or {}
        if meta.get("type") != "ADVANCED":
            continue
        advanced_ids.append(eid)
        names.append(str(meta.get("uniEquipName") or eid))
        t1 = meta.get("typeName1") or ""
        t2 = meta.get("typeName2") or ""
        type_names.append(f"{t1}-{t2}".strip("-") if (t1 or t2) else "MOD")

        battle_data = battle_equip_table.get(eid) or {}
        phases = battle_data.get("phases") or []
        if not phases:
            continue
        blackboard = phases[-1].get("attributeBlackboard") or []
        for entry in blackboard:
            key = entry.get("key")
            val = float(entry.get("value", 0.0) or 0.0)
            if key == "max_hp":
                best_hp = max(best_hp, val)
            elif key == "atk":
                best_atk = max(best_atk, val)
            elif key == "def":
                best_def = max(best_def, val)
            elif key == "magic_resistance":
                best_res = max(best_res, val)
            elif key == "attack_speed":
                best_aspd = max(best_aspd, val)

    return ModuleSummary(
        count=len(advanced_ids),
        equip_ids=advanced_ids,
        names=names,
        type_names=type_names,
        best_hp_bonus=best_hp,
        best_atk_bonus=best_atk,
        best_def_bonus=best_def,
        best_res_bonus=best_res,
        best_aspd_bonus=best_aspd,
    )


_MULTI_HIT_RE = re.compile(
    r"(\d+)\s*(?:연\s*사격|연\s*공격|연타|회\s*연속\s*공격|연속\s*치료|연속\s*공격"
    r"|连射|连击|连发|次连续攻击|次攻击)"
    r"|(\d+)\s*consecutive\s*(?:attacks?|hits?|heals?)",
    re.IGNORECASE,
)
_EXTRA_DRONE_RE = re.compile(r"(?:공중\s*유닛|浮游单元|Drone)\s*\+(\d+)", re.IGNORECASE)
_EP_DESC_RE = re.compile(
    r"공격력의\s*(\d+)%에\s*해당하는\s*(?:쇠약|소각|신경|침식|원소)\s*손상"
    r"|攻击力(\d+)%的(?:凋亡|灼燃|神经|侵蚀|元素)损伤"
    r"|(\d+)%\s*of\s*ATK\s*as\s*(?:Necrosis|Burn|Nervous|Corrosion|Elemental)\s*Damage",
    re.IGNORECASE,
)
_ZONE_DOT_DESC_RE = re.compile(
    r"초당\s*(?:[^%]{0,28})?공격력(?:의)?\s*(\d+)%"
    r"|每秒(?:[^%]{0,20})?攻击力(\d+)%"
    r"|every\s*second[^%]{0,30}(\d+)%\s*of\s*ATK",
    re.IGNORECASE,
)
_AMMO_DESC_RE = re.compile(
    r"(?:발동\s*시\s*|장전[되는]*\s*)?(\d+)\s*발의\s*탄약|탄약\s*(\d+)\s*발(?:이\s*장전|을\s*장전)"
    r"|(\d+)\s*发弹药|弹药\s*(\d+)\s*发"
    r"|(\d+)\s*ammo\b",
    re.IGNORECASE,
)
_ATK_SCALE_SUFFIX_RE = re.compile(
    r"^(?:attack@)?(?:s\d+[._])?(?:multi_|defensive_|base_)?atk_scale(?:_s?\d+)?$|^.*\[atk_scale\]\.atk_scale$"
)
_MAX_TARGET_SUFFIX_RE = re.compile(r"^(?:attack@)?(?:plus_)?max_target(?:_s?\d+)?$")


def _extract_ammo_count(bb: dict[str, float], clean_desc: str) -> int:
    """Extract ammo count for AMMO-type skills from blackboard trigger_time or description."""
    # Prefer explicit ammo count in description when phrased as "N발의 탄약"
    m = _AMMO_DESC_RE.search(clean_desc)
    desc_val = 0
    if m:
        for grp in m.groups():
            if grp:
                desc_val = int(grp)
                break

    # Check blackboard trigger_time / ammo keys (handles upgraded variants like another_trigger_time)
    bb_candidates: list[float] = []
    for key in ("attack@another_trigger_time", "attack@trigger_time", "trigger_time", "ammo"):
        if key in bb and 1.0 <= bb[key] <= 200.0:
            bb_candidates.append(bb[key])
    for key, val in bb.items():
        if key.endswith("trigger_time") and "max_trigger_time" not in key and 1.0 <= val <= 200.0:
            bb_candidates.append(val)

    if desc_val >= 1:
        return desc_val
    if bb_candidates:
        return int(round(max(bb_candidates)))
    return 1


def _placeholder_is_pct(raw_desc: str, key: str) -> bool:
    escaped = re.escape(key)
    return bool(re.search(rf"\{{-?{escaped}:[^}}]*%\}}", raw_desc, re.IGNORECASE))


def _is_enemy_stat_context(raw_desc: str, key: str) -> bool:
    """Detect whether a blackboard key in raw_desc debuffs enemies rather than the operator."""
    escaped = re.escape(key)
    match = re.search(rf"\{{-?{escaped}(?::[^}}]*)?\}}", raw_desc, re.IGNORECASE)
    if not match:
        return False
    prefix = clean_rich_text(raw_desc[max(0, match.start() - 48) : match.start()])
    prefix_low = prefix.lower()
    return any(
        tok in prefix
        for tok in (
            "적의", "목표의", "목표는", "명중된", "피격된", "범위 내 적", "모든 적",
            "敌人的", "目标的", "命中的", "范围内敌人", "所有敌人", "使敌人", "使目标",
        )
    ) or any(tok in prefix_low for tok in ("enemy", "enemies", "target's", "targets'"))


def parse_skill_modifiers(
    raw_desc: str,
    clean_desc: str,
    bb: dict[str, float],
) -> SkillModifiers:
    """Infer skill-active stat modifiers by cross-parsing blackboard values and description templates."""
    # Prefer upgraded 2nd-activation or mode-scoped keys (e.g. `[b].atk`, `[switch_mode].atk`, `[bonus].atk`)
    eff_bb = dict(bb)
    for k, v in bb.items():
        if "]." in k:
            prefix_tag, suffix = k.rsplit("].", 1)
            tag_low = prefix_tag.lower()
            if any(skip in tag_low for skip in ("overload", "token", "shield", "enemy", "cost")):
                continue
            if suffix in ("atk", "def", "attack_speed", "max_hp", "magic_resistance"):
                if suffix not in eff_bb or abs(v) > abs(eff_bb[suffix]):
                    eff_bb[suffix] = v

    atk_pct = 0.0
    if "atk" in eff_bb and not _is_enemy_stat_context(raw_desc, "atk"):
        val = eff_bb["atk"]
        if -0.95 <= val <= 10.0:
            atk_pct = val

    atk_scale = 1.0
    for scale_key in (
        "attack@atk_scale",
        "atk_scale",
        "bird_atk_scale",
        "aoe_scale",
        "extra_atk_scale",
        "extra_damage_ratio",
    ):
        if scale_key in eff_bb and eff_bb[scale_key] > 0.1:
            val = eff_bb[scale_key]
            # Ignore small periodic aura DoT ticks (e.g. Ling S3 `atk_scale=0.2, interval=0.5`)
            # when the skill already has a direct ATK% buff.
            if atk_pct > 0.0 and val < 0.5 and (
                "interval" in eff_bb
                or any(tok in clean_desc for tok in ("초당", "마다", "每秒", "每隔"))
                or "every second" in clean_desc.lower()
            ):
                continue
            # Additive bonus hits ("추가로 공격력의 180%/290%"): total = 1.0 (base) + bonus
            if scale_key in ("extra_atk_scale", "extra_damage_ratio") and (
                "추가로" in clean_desc or "额外" in clean_desc or "additional" in clean_desc.lower()
            ):
                atk_scale = min(10.0, 1.0 + val)
            else:
                atk_scale = min(10.0, val)
            break
    if atk_scale == 1.0 and "attack@heal_scale" in eff_bb and (
        any(tok in clean_desc for tok in ("치료", "HP 회복", "治疗", "恢复生命"))
        or "heal" in clean_desc.lower()
    ):
        if 0.2 <= eff_bb["attack@heal_scale"] <= 5.0 and not any(tok in clean_desc for tok in ("초당", "每秒")):
            atk_scale = eff_bb["attack@heal_scale"]
    if atk_scale == 1.0:
        for k, v in eff_bb.items():
            if _ATK_SCALE_SUFFIX_RE.match(k) and 0.1 < v <= 10.0:
                if atk_pct > 0.0 and v < 0.5 and (
                    "interval" in eff_bb or "초당" in clean_desc or "每秒" in clean_desc
                ):
                    continue
                atk_scale = max(atk_scale, v) if v > 1.0 else v
                break

    hit_count = 1
    if "attack@times" in eff_bb and 1.0 <= eff_bb["attack@times"] <= 20.0:
        if abs(eff_bb["attack@times"] - round(eff_bb["attack@times"])) < 1e-3:
            hit_count = int(round(eff_bb["attack@times"]))
    else:
        m_hit = _MULTI_HIT_RE.search(clean_desc)
        if m_hit:
            hit_grp = next((g for g in m_hit.groups() if g), None)
            if hit_grp:
                parsed_hits = int(hit_grp)
                if 2 <= parsed_hits <= 15:
                    hit_count = parsed_hits
        elif (
            ("추가로 공격력의" in clean_desc and "공중 부양" in clean_desc)
            or ("额外" in clean_desc and "浮空" in clean_desc)
        ) and "atk_scale" in eff_bb and eff_bb["atk_scale"] >= 1.5:
            # e.g. Irene S1: 200% hit + levitate + additional 200% hit
            hit_count = 2

    hp_pct = 0.0
    hp_flat = 0.0
    if "max_hp" in eff_bb and not _is_enemy_stat_context(raw_desc, "max_hp"):
        val = eff_bb["max_hp"]
        if abs(val) > 10.0:
            hp_flat = val
        elif -0.95 <= val <= 10.0:
            hp_pct = val

    def_pct = 0.0
    def_flat = 0.0
    enemy_def_shred_flat = 0.0
    enemy_def_shred_pct = 0.0
    if "def" in eff_bb:
        val = eff_bb["def"]
        if _is_enemy_stat_context(raw_desc, "def") and val < 0:
            if _placeholder_is_pct(raw_desc, "def") or abs(val) <= 1.0:
                enemy_def_shred_pct = min(1.0, abs(val))
            else:
                enemy_def_shred_flat = abs(val)
        else:
            if _placeholder_is_pct(raw_desc, "def") or abs(val) <= 5.0:
                def_pct = max(-0.99, val)
            else:
                def_flat = val

    if "def_penetrate" in eff_bb and eff_bb["def_penetrate"] > 0:
        val = eff_bb["def_penetrate"]
        if val <= 1.0:
            enemy_def_shred_pct = max(enemy_def_shred_pct, val)
        else:
            enemy_def_shred_flat = max(enemy_def_shred_flat, val)

    res_pct = 0.0
    res_flat = 0.0
    enemy_res_shred_flat = 0.0
    enemy_res_shred_pct = 0.0
    if "magic_resistance" in eff_bb:
        val = eff_bb["magic_resistance"]
        if _is_enemy_stat_context(raw_desc, "magic_resistance") and val < 0:
            if _placeholder_is_pct(raw_desc, "magic_resistance") or abs(val) <= 1.0:
                enemy_res_shred_pct = min(1.0, abs(val))
            else:
                enemy_res_shred_flat = abs(val)
        else:
            if _placeholder_is_pct(raw_desc, "magic_resistance"):
                res_pct = max(-1.0, val)
            else:
                res_flat = val

    if "magic_resist_penetrate" in eff_bb and eff_bb["magic_resist_penetrate"] > 0:
        val = eff_bb["magic_resist_penetrate"]
        if val <= 1.0:
            enemy_res_shred_pct = max(enemy_res_shred_pct, val)
        else:
            enemy_res_shred_flat = max(enemy_res_shred_flat, val)

    aspd_flat = 0.0
    if "attack_speed" in eff_bb and not _is_enemy_stat_context(raw_desc, "attack_speed"):
        aspd_flat = eff_bb["attack_speed"]

    bat_delta = 0.0
    bat_multiplier = 1.0
    if "base_attack_time" in eff_bb:
        val = eff_bb["base_attack_time"]
        if val < 0:
            bat_delta = val
        elif val > 0:
            desc_low = clean_desc.lower()
            if (
                (("딜레이" in clean_desc or "간격" in clean_desc) and "감소" in clean_desc)
                or ("攻击间隔" in clean_desc and ("缩短" in clean_desc or "减小" in clean_desc))
                or ("attack interval" in desc_low and "reduc" in desc_low)
            ) and val < 1.0:
                bat_multiplier = max(0.05, val)
            else:
                bat_delta = val

    block_delta = 0
    if "block_cnt" in eff_bb:
        block_delta = int(round(eff_bb["block_cnt"]))

    max_targets = 1
    for tgt_key in ("attack@max_target", "max_target"):
        if tgt_key in eff_bb and eff_bb[tgt_key] > 1.0:
            max_targets = max(1, min(20, int(round(eff_bb[tgt_key]))))
            break
    if max_targets == 1:
        for k, v in eff_bb.items():
            if _MAX_TARGET_SUFFIX_RE.match(k) and v > 1.0:
                max_targets = max(1, min(20, int(round(v))))
                break

    range_forward_extend = 0
    if "ability_range_forward_extend" in eff_bb and eff_bb["ability_range_forward_extend"] > 0:
        range_forward_extend = int(round(eff_bb["ability_range_forward_extend"]))

    trait_up = 1.0
    if "trait_up" in eff_bb and eff_bb["trait_up"] > 0.0:
        trait_up = min(5.0, float(eff_bb["trait_up"]))

    extra_drones = 0
    m_drone = _EXTRA_DRONE_RE.search(clean_desc)
    if m_drone:
        extra_drones = max(0, min(10, int(m_drone.group(1))))
    elif ("공중 유닛" in clean_desc or "浮游单元" in clean_desc or "drone" in clean_desc.lower()) and "attack@cnt" in eff_bb and eff_bb["attack@cnt"] > 0:
        extra_drones = max(0, min(10, int(round(eff_bb["attack@cnt"]))))

    desc_low = clean_desc.lower()
    stop_phrases = ("공격을 진행하지 않", "공격을 중지", "공격 중지", "停止攻击", "不再攻击")
    has_stop = any(p in clean_desc for p in stop_phrases) or "stops attacking" in desc_low
    is_heal_switch = has_stop and (
        any(p in clean_desc for p in ("HP 회복", "치료", "治疗", "恢复生命"))
        or "heal" in desc_low
    )
    body_stops_drones_attack = has_stop and ("공중 유닛을 사용하여" in clean_desc or "浮游单元" in clean_desc)

    # Layer 1: Detect periodic zone DoT or end-of-skill detonation on "공격 중지" skills
    zone_dps_atk_ratio = 0.0
    end_burst_atk_scale = 0.0
    if has_stop and not is_heal_switch and not body_stops_drones_attack:
        if any(t in clean_desc for t in ("초당", "每秒")) and any(d in clean_desc for d in ("대미지", "피해", "伤害")):
            m_dot = _ZONE_DOT_DESC_RE.search(clean_desc)
            if m_dot:
                dot_grp = next((g for g in m_dot.groups() if g), None)
                if dot_grp:
                    zone_dps_atk_ratio = int(dot_grp) / 100.0
            elif atk_scale != 1.0:
                zone_dps_atk_ratio = atk_scale
            # Lava Alter S2 puts a ring on both herself AND an ally (2 overlapping rings)
            if ("자신과 해당 아군에게" in clean_desc or "自身与该友方" in clean_desc) and zone_dps_atk_ratio > 0:
                zone_dps_atk_ratio *= 2.0
        elif (
            any(e in clean_desc for e in ("스킬 종료 시", "던져 주변에", "技能结束时"))
            and any(d in clean_desc for d in ("대미지", "피해", "伤害"))
        ):
            if atk_scale > 1.0:
                end_burst_atk_scale = atk_scale

    stops_attacking = (
        has_stop
        and not is_heal_switch
        and not body_stops_drones_attack
        and zone_dps_atk_ratio <= 0.0
        and end_burst_atk_scale <= 0.0
    )

    # Ramp / decay linear time-average factor (e.g. Kal'tsit S3 +260%->0%, Carnelian S3 0->+280%)
    ramp_avg_factor = 1.0
    if (
        ("공격력이 점진적으로 +" in clean_desc and "까지 증가" in clean_desc)
        or ("공격력과 방어력이 점진적으로 +" in clean_desc and "까지 증가" in clean_desc)
        or ("점차 +0%로 하락" in clean_desc)
        or ("逐渐提升至" in clean_desc)
        or ("逐渐衰减至" in clean_desc)
    ):
        ramp_avg_factor = 0.50

    # Elemental injury buildup ratio (Ritualists, Primal Casters, Primal Protectors)
    ep_damage_ratio = 0.0
    for ep_k in ("ep_damage_ratio", "attack@ep_damage_ratio", "ep_damage"):
        if ep_k in eff_bb and 0.0 < eff_bb[ep_k] <= 5.0:
            ep_damage_ratio = max(ep_damage_ratio, float(eff_bb[ep_k]))
    if ep_damage_ratio == 0.0:
        m_ep = _EP_DESC_RE.search(clean_desc)
        if m_ep:
            ep_grp = next((g for g in m_ep.groups() if g), None)
            if ep_grp:
                ep_damage_ratio = int(ep_grp) / 100.0

    aoe_all_blocked = (
        "저지하고 있는 모든 적" in clean_desc
        or "阻挡的所有敌人" in clean_desc
        or "all blocked enemies" in desc_low
    )
    aoe_all_in_range = (
        any(
            p in clean_desc
            for p in (
                "범위 내 모든 적",
                "범위 내의 모든 적",
                "주변의 모든 적",
                "주변의 모든 지상 적",
                "주변 4칸의 모든 적",
                "주위 모든 적",
                "범위 내 모든 지상 적",
                "范围内所有敌人",
                "范围内所有地面敌人",
                "周围所有敌人",
                "周围所有地面敌人",
                "攻击范围内所有敌人",
            )
        )
        or "all enemies within" in desc_low
        or (
            any(p in clean_desc for p in ("범위 내 모든 아군", "주변의 모든 아군", "范围内所有友方", "周围所有友方"))
            and any(h in clean_desc for h in ("모두 치료", "HP를 회복", "HP 회복", "초당 공격력의", "治疗", "恢复生命"))
        )
    )

    dmg_override: DamageType | None = None
    if is_heal_switch:
        dmg_override = "HEAL"
    elif any(p in clean_desc for p in ("트루 대미지로 변경", "트루 대미지로 전환", "变为真实伤害", "改为真实伤害")):
        dmg_override = "TRUE"
    elif any(p in clean_desc for p in ("원소 대미지로 변경", "원소 대미지로 전환", "变为元素伤害", "改为元素伤害")):
        dmg_override = "ELEMENTAL"
    elif any(p in clean_desc for p in ("마법 대미지로 변경", "마법 대미지로 전환", "变为法术伤害", "改为法术伤害")):
        dmg_override = "ARTS"
    elif any(p in clean_desc for p in ("물리 대미지로 변경", "물리 대미지로 전환", "变为物理伤害", "改为物理伤害")):
        dmg_override = "PHYSICAL"
    else:
        # Pick the primary (earliest non-rider) damage type mentioned in the skill description.
        # Ignore flat DoT or secondary rider phrases like "추가로 ... 트루 대미지" or "초당 200의 트루 대미지".
        candidates: list[tuple[int, DamageType]] = []
        for phrase, dtype in (
            ("트루 대미지", "TRUE"),
            ("원소 대미지", "ELEMENTAL"),
            ("마법 대미지", "ARTS"),
            ("물리 대미지", "PHYSICAL"),
            ("真实伤害", "TRUE"),
            ("元素伤害", "ELEMENTAL"),
            ("法术伤害", "ARTS"),
            ("物理伤害", "PHYSICAL"),
            ("True damage", "TRUE"),
            ("Elemental damage", "ELEMENTAL"),
            ("Arts damage", "ARTS"),
            ("Physical damage", "PHYSICAL"),
        ):
            pos = clean_desc.find(phrase)
            if pos >= 0:
                prefix = clean_desc[max(0, pos - 28) : pos]
                suffix = clean_desc[pos : min(len(clean_desc), pos + len(phrase) + 18)]
                if dtype in ("TRUE", "ELEMENTAL") and any(
                    r in prefix
                    for r in ("추가로", "초당", "이동 거리에 비례", "이동한 거리에 비례", "额外", "每秒", "additional")
                ):
                    continue
                if dtype == "ARTS" and (
                    any(r in prefix for r in ("받는 ", "피격", "초당", "물리 및 ", "물리 또는 "))
                    or any(s in suffix for s in ("회피", "감소", "상쇄", "무효화", "차단", "보호막", "흡수"))
                ):
                    continue
                candidates.append((pos, dtype))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            dmg_override = candidates[0][1]

    return SkillModifiers(
        atk_pct=round(atk_pct, 4),
        atk_scale=round(atk_scale, 4),
        hit_count=hit_count,
        hp_pct=round(hp_pct, 4),
        hp_flat=round(hp_flat, 2),
        def_pct=round(def_pct, 4),
        def_flat=round(def_flat, 2),
        res_pct=round(res_pct, 4),
        res_flat=round(res_flat, 2),
        aspd_flat=round(aspd_flat, 2),
        bat_delta=round(bat_delta, 4),
        bat_multiplier=round(bat_multiplier, 4),
        block_delta=block_delta,
        max_targets=max_targets,
        range_forward_extend=range_forward_extend,
        enemy_def_shred_flat=round(enemy_def_shred_flat, 2),
        enemy_def_shred_pct=round(enemy_def_shred_pct, 4),
        enemy_res_shred_flat=round(enemy_res_shred_flat, 2),
        enemy_res_shred_pct=round(enemy_res_shred_pct, 4),
        damage_type_override=dmg_override,
        stops_attacking=stops_attacking,
        body_stops_drones_attack=body_stops_drones_attack,
        extra_drones=extra_drones,
        aoe_all_in_range=aoe_all_in_range,
        aoe_all_blocked=aoe_all_blocked,
        trait_up=round(trait_up, 3),
        zone_dps_atk_ratio=round(zone_dps_atk_ratio, 4),
        end_burst_atk_scale=round(end_burst_atk_scale, 4),
        ramp_avg_factor=round(ramp_avg_factor, 3),
        ep_damage_ratio=round(ep_damage_ratio, 4),
    )


_TOKEN_BLOCK_RE = re.compile(
    r"적\s*(\d+)\s*명\s*저지\s*가능|阻挡\s*(\d+)\s*个敌人|block\s*(\d+)\s*enem",
    re.IGNORECASE,
)


def _extract_tokens(
    raw_char: dict[str, Any],
    sub_prof_id: str,
    character_table: dict[str, Any],
    range_table: dict[str, Any],
) -> list[TokenSummary]:
    """Extract all linked summon/trap/device tokens for an operator from character_table."""
    ordered_ids: list[str] = []
    for tk in (raw_char.get("displayTokenDict") or {}).keys():
        if tk and tk not in ordered_ids:
            ordered_ids.append(str(tk))
    for sref in raw_char.get("skills") or []:
        tk = sref.get("overrideTokenKey")
        if tk and tk not in ordered_ids:
            ordered_ids.append(str(tk))

    tokens: list[TokenSummary] = []
    for tid in ordered_ids:
        raw_tok = character_table.get(tid)
        if not raw_tok:
            continue
        phases = raw_tok.get("phases") or []
        if not phases:
            continue
        final_phase = phases[-1]
        keyframes = final_phase.get("attributesKeyFrames") or []
        if not keyframes:
            continue
        d = keyframes[-1].get("data") or {}

        raw_desc = raw_tok.get("description") or ""
        desc = clean_rich_text(raw_desc)
        hp = max(0, int(d.get("maxHp", 0) or 0))
        atk = max(0, int(d.get("atk", 0) or 0))
        defense = max(0, int(d.get("def", 0) or 0))
        res = max(0.0, min(100.0, float(d.get("magicResistance", 0.0) or 0.0)))
        cost = max(0, int(d.get("cost", 0) or 0))
        blk = max(0, int(d.get("blockCnt", 0) or 0))
        bat = max(0.1, float(d.get("baseAttackTime", 1.0) or 1.0))
        rsp = max(0, int(d.get("respawnTime", 0) or 0))
        taunt = int(d.get("tauntLevel", 0) or 0)
        pos = str(raw_tok.get("position") or "MELEE")
        r_tiles, _, _, _, _ = _extract_range_geometry(final_phase.get("rangeId"), range_table)

        # Tactician summons list block count in description ("적 1명 저지 가능") even when base blockCnt=0
        if blk == 0:
            m_blk = _TOKEN_BLOCK_RE.search(desc)
            if m_blk:
                blk_grp = next((g for g in m_blk.groups() if g), None)
                if blk_grp:
                    blk = int(blk_grp)

        is_return_marker = "복귀" in desc or "배치 불가" in desc and "적이 있는" not in desc
        is_invuln = any(k in desc for k in ("공격을 받지 않", "공격받지 않", "피격되지 않"))
        is_trap = (
            sub_prof_id == "traper"
            or "적이 있는" in desc
            or "trap" in tid.lower()
            or "mine" in tid.lower()
            or tid == "token_10008_cqbw_box"
        )
        is_heal_drone = ("HP 회복" in desc or "치료" in desc) and atk > 0 and "기능공" not in desc

        if is_trap:
            kind: TokenKind = "TRAP"
        elif is_return_marker:
            kind = "SUPPORT_DEVICE"
        elif atk >= 150 or blk >= 1 or (hp >= 2500 and defense >= 200 and not is_invuln):
            kind = "COMBAT_SUMMON"
        else:
            kind = "SUPPORT_DEVICE"

        if is_heal_drone:
            dmg_type = "HEAL"
        elif "트루 대미지" in desc:
            dmg_type = "TRUE"
        elif "마법 대미지" in desc:
            dmg_type = "ARTS"
        else:
            dmg_type = "PHYSICAL"

        # Distinguishes real attacking summons/turrets/heal-drones from dummy ATK=100 placeholders
        no_attack = ("공격하지 않" in desc) or ("공격을 진행하지 않" in desc) or is_return_marker or is_trap
        can_attack = (not no_attack) and (
            is_heal_drone or (kind == "COMBAT_SUMMON" and atk >= 150)
        )
        is_aoe = any(
            k in desc for k in ("모든 적", "광역", "주변 아군", "범위 내")
        )
        dps_raw = round(atk / bat, 2) if can_attack else 0.0

        tokens.append(
            TokenSummary(
                token_id=tid,
                name=str(raw_tok.get("name") or tid),
                kind=kind,
                position=pos,
                damage_type=dmg_type,
                max_hp=hp,
                atk=atk,
                defense=defense,
                magic_resistance=res,
                cost=cost,
                block_cnt=blk,
                base_attack_time=bat,
                respawn_time=rsp,
                taunt_level=taunt,
                range_id=str(final_phase.get("rangeId")) if final_phase.get("rangeId") else None,
                range_tiles=r_tiles,
                is_aoe=is_aoe,
                is_invulnerable=is_invuln,
                can_attack=can_attack,
                dps_raw=dps_raw,
                description=desc,
            )
        )
    return tokens


def _extract_skills(
    raw_char: dict[str, Any],
    skill_table: dict[str, Any],
    range_table: dict[str, Any],
) -> list[SkillSummary]:
    skills: list[SkillSummary] = []
    for slot_idx, sref in enumerate(raw_char.get("skills") or [], start=1):
        sid = sref.get("skillId")
        if not sid or sid not in skill_table:
            continue
        raw_skill = skill_table[sid]
        levels = raw_skill.get("levels") or []
        if not levels:
            continue
        top = levels[-1]
        bb: dict[str, float] = {}
        for item in top.get("blackboard") or []:
            key = item.get("key")
            val = item.get("value")
            if key and isinstance(val, (int, float)):
                bb[str(key)] = float(val)

        sp_data = top.get("spData") or {}
        raw_sp_type = str(sp_data.get("spType") or "INCREASE_WITH_TIME")
        if raw_sp_type == "8":
            raw_sp_type = "PASSIVE"

        duration = float(top.get("duration") or 0.0)
        range_id = top.get("rangeId")
        r_tiles, _, _, _, _ = _extract_range_geometry(range_id, range_table)
        raw_desc = str(top.get("description") or "")
        desc = format_skill_description(raw_desc, bb)
        modifiers = parse_skill_modifiers(raw_desc, desc, bb)

        skill_type = str(top.get("skillType") or "MANUAL")
        is_ammo = top.get("durationType") == "AMMO"
        ammo_count = _extract_ammo_count(bb, desc) if is_ammo else 0
        # In Arknights skill_table.json, duration=-1 is used for BOTH infinite/toggle skills
        # AND instant/charge/trap-acquisition skills. Require explicit infinite/toggle phrases.
        is_inf_desc = any(
            kw in desc
            for kw in (
                "무한 지속",
                "지속 시간 무한",
                "전환 가능",
                "전환하며",
                "수동 종료 가능",
                "수동으로 종료",
                "퇴각할 때까지",
                "HP가 점차 감소",
                "지속해서 폭격",
            )
        )
        is_infinite = (not is_ammo) and (skill_type != "PASSIVE") and (duration <= 0.0) and is_inf_desc
        is_instant = (
            (not is_ammo)
            and (not is_infinite)
            and (duration <= 0.0)
            and (skill_type != "PASSIVE")
        )

        skills.append(
            SkillSummary(
                slot=slot_idx,
                skill_id=sid,
                name=str(top.get("name") or sid),
                max_level=len(levels),
                skill_type=skill_type,
                sp_type=raw_sp_type,
                sp_cost=max(0, int(sp_data.get("spCost") or 0)),
                init_sp=max(0, int(sp_data.get("initSp") or 0)),
                max_charge=max(1, int(sp_data.get("maxChargeTime") or 1)),
                duration=duration,
                is_ammo=is_ammo,
                ammo_count=ammo_count,
                is_infinite=is_infinite,
                is_instant=is_instant,
                range_id=range_id,
                range_tiles=r_tiles,
                override_token_id=sref.get("overrideTokenKey") or None,
                description=desc,
                blackboard=bb,
                modifiers=modifiers,
            )
        )
    return skills


def _extract_talents(raw_char: dict[str, Any]) -> list[TalentSummary]:
    talents: list[TalentSummary] = []
    for t_slot in raw_char.get("talents") or []:
        cands = [c for c in (t_slot.get("candidates") or []) if not c.get("isHideTalent")]
        if not cands:
            continue
        best = cands[-1]
        name = clean_rich_text(best.get("name")) or "재능"
        bb: dict[str, float] = {}
        for item in best.get("blackboard") or []:
            key = item.get("key")
            val = item.get("value")
            if key and isinstance(val, (int, float)):
                bb[str(key)] = float(val)
        desc = format_skill_description(best.get("description"), bb)
        talents.append(TalentSummary(name=name, description=desc, blackboard=bb))
    return talents


def _extract_potentials(raw_char: dict[str, Any]) -> list[PotentialSummary]:
    potentials: list[PotentialSummary] = []
    for idx, p in enumerate(raw_char.get("potentialRanks") or [], start=2):
        desc = clean_rich_text(p.get("description"))
        if desc:
            potentials.append(PotentialSummary(rank=idx, description=desc))
    return potentials


def _extract_kit_profile(
    *,
    tags: list[str],
    trait_desc: str,
    base_range_tiles: int,
    skills: list[SkillSummary],
    talents: list[TalentSummary],
    modules: ModuleSummary,
) -> KitProfile:
    active_sp_costs = [s.sp_cost for s in skills if s.sp_cost > 0]
    avg_sp = float(sum(active_sp_costs) / len(active_sp_costs)) if active_sp_costs else 0.0
    min_sp = float(min(active_sp_costs)) if active_sp_costs else 0.0

    init_ratios = [
        min(1.0, s.init_sp / s.sp_cost) for s in skills if s.sp_cost > 0
    ]
    max_init_ratio = max(init_ratios) if init_ratios else 0.0

    # Helidrop readiness: shortest wait (seconds/SP) before first activation after deploy
    helidrop_waits = [
        max(0.0, float(s.sp_cost - s.init_sp))
        for s in skills
        if s.sp_cost > 0 and s.skill_type != "PASSIVE"
    ]
    if any(s.skill_type == "PASSIVE" for s in skills):
        helidrop_time = 0.0
    elif helidrop_waits:
        helidrop_time = min(90.0, min(helidrop_waits))
    else:
        helidrop_time = 0.0

    # Best theoretical uptime across skills (infinite/passive -> 1.0)
    uptimes: list[float] = []
    for s in skills:
        if s.is_infinite or s.skill_type == "PASSIVE":
            uptimes.append(1.0)
        elif s.duration > 0.0 and (s.sp_cost + s.duration) > 0.0:
            uptimes.append(s.duration / (s.sp_cost + s.duration))
        else:
            uptimes.append(0.0)
    best_uptime = max(uptimes) if uptimes else 0.0

    timed_durs = [min(60.0, s.duration) for s in skills if s.duration > 0.0]
    max_dur = max(timed_durs) if timed_durs else 0.0

    range_exp = 0.0
    max_atk_mult = 1.0
    max_targets = 1.0

    for s in skills:
        if s.range_tiles > base_range_tiles:
            range_exp = max(range_exp, float(s.range_tiles - base_range_tiles))
        bb = s.blackboard
        # ATK bonus (additive % like atk=2.0 -> 3.0x) vs multiplicative atk_scale (like 2.5 -> 2.5x)
        if "atk" in bb and bb["atk"] > 0:
            atk_val = bb["atk"]
            mult = (1.0 + atk_val) if atk_val <= 10.0 else 1.0
            max_atk_mult = max(max_atk_mult, min(mult, 6.0))
        for scale_key in ("atk_scale", "attack@atk_scale"):
            if scale_key in bb and bb[scale_key] > 1.0:
                max_atk_mult = max(max_atk_mult, min(bb[scale_key], 6.0))
        for tgt_key in ("max_target", "attack@max_target"):
            if tgt_key in bb and bb[tgt_key] > 1.0:
                max_targets = max(max_targets, min(bb[tgt_key], 10.0))

    # Build combined multilingual (KR/CN/EN) keyword corpus across trait, skills, talents, tags
    tag_set = set(tags)
    corpus = " ".join(
        [
            trait_desc,
            *(s.description for s in skills),
            *(t.description for t in talents),
        ]
    )
    corpus_low = corpus.lower()

    def _has_any(*keywords: str) -> bool:
        return any(kw in corpus or kw.lower() in corpus_low for kw in keywords)

    cap_arts = 1.0 if _has_any("마법 대미지", "마법 피해", "마법 공격", "法术伤害", "法术攻击", "Arts damage") else 0.0
    cap_true = 1.0 if _has_any("트루 대미지", "真实伤害", "True damage") else 0.0
    cap_elem = (
        1.0
        if (
            bool(tag_set & {"원소", "元素", "Elemental"})
            or _has_any(
                "원소 피해", "쇠약 피해", "신경 손상", "소각 피해", "침식 피해", "원소 폭발",
                "元素伤害", "元素损伤", "凋亡损伤", "灼燃损伤", "神经损伤", "侵蚀损伤",
                "Elemental damage", "Necrosis", "Burn Damage",
            )
        )
        else 0.0
    )
    cap_heal = (
        1.0
        if (
            bool(tag_set & {"힐링", "治疗", "Healing"})
            or _has_any("아군을 치료", "아군의 HP를", "HP를 회복", "治疗友方", "恢复友方", "恢复生命", "heals", "restores HP")
        )
        else 0.0
    )
    cap_aoe = (
        1.0
        if (
            bool(tag_set & {"범위공격", "群攻", "AoE"})
            or max_targets >= 2.0
            or _has_any(
                "범위 내 모든 적", "주위 모든 적", "주변의 모든 적", "범위 마법", "범위 물리", "동시에 목표",
                "范围内所有敌人", "周围所有敌人", "群体法术", "群体物理", "同时攻击",
                "all enemies within", "AoE Arts", "AoE Physical",
            )
        )
        else 0.0
    )
    cap_cc = (
        1.0
        if (
            bool(tag_set & {"제어형", "控场", "Crowd-Control"})
            or any("stun" in s.blackboard for s in skills)
            or _has_any(
                "기절", "속박", "빙결", "수면", "공중 부양", "공포",
                "晕眩", "束缚", "冻结", "沉睡", "浮空", "战栗", "恐惧",
                "Stun", "Bind", "Frozen", "Sleep", "Levitate", "Frighten",
            )
        )
        else 0.0
    )
    cap_slow = (
        1.0
        if (
            bool(tag_set & {"감속", "减速", "Slow"})
            or any("sluggish" in s.blackboard for s in skills)
            or _has_any("정지", "이동 속도 -", "이동 속도가", "停顿", "移动速度-", "移动速度降低", "Slow", "movement speed")
        )
        else 0.0
    )
    cap_debuff = (
        1.0
        if (
            bool(tag_set & {"디버프", "削弱", "Debuff"})
            or _has_any("방어력 -", "마법 저항 -", "취약", "침묵", "공격력 -", "防御力-", "法术抗性-", "脆弱", "沉默", "攻击力-", "Fragile", "Silence")
        )
        else 0.0
    )
    cap_buff = (
        1.0
        if (
            bool(tag_set & {"지원", "支援", "Support"})
            or _has_any("아군의 공격력", "아군의 공격 속도", "아군의 SP", "고무", "友方单位攻击力", "友方攻击速度", "技力回复", "鼓舞", "Inspire")
        )
        else 0.0
    )
    cap_dp = (
        1.0
        if (
            bool(tag_set & {"코스트+", "费用回复", "DP-Recovery"})
            or _has_any("배치 코스트", "코스트를", "部署费用", "回复费用", "DP")
        )
        else 0.0
    )
    cap_frd = 1.0 if bool(tag_set & {"쾌속부활", "快速复活", "Fast-Redeploy"}) else 0.0
    cap_shift = (
        1.0
        if (
            bool(tag_set & {"강제이동", "位移", "Shift"})
            or any("force" in s.blackboard for s in skills)
            or _has_any("밀쳐", "끌어당", "推开", "拉向", "中等力度", "较大力度", "pushed", "pulled")
        )
        else 0.0
    )
    cap_summon = (
        1.0
        if (
            bool(tag_set & {"소환", "召唤", "Summon"})
            or _has_any("소환물", "소환할 수", "召唤物", "可以召唤", "Summon")
        )
        else 0.0
    )
    cap_stealth = (
        1.0
        if _has_any(
            "은신 효과 무효화",
            "은신 무효화",
            "은신 해제",
            "은신을 해제",
            "은신 상태의 적",
            "은신 감지",
            "反隐",
            "隐匿失效",
            "隐匿效果失效",
        )
        else 0.0
    )
    cap_surv = (
        1.0
        if (
            bool(tag_set & {"생존형", "生存", "Survival"})
            or _has_any(
                "보호막", "실드", "회피", "물리 회피", "마법 회피", "저항 효과", "HP가 1", "퇴각하지 않",
                "护盾", "屏障", "闪避", "物理闪避", "法术闪避", "抵抗", "锁血", "不退场",
                "Shield", "Barrier", "Dodge", "Resist",
            )
        )
        else 0.0
    )

    return KitProfile(
        skill_count=float(len(skills)),
        talent_count=float(len(talents)),
        avg_sp_cost=round(avg_sp, 2),
        min_sp_cost=round(min_sp, 2),
        max_init_sp_ratio=round(max_init_ratio, 4),
        helidrop_time=round(helidrop_time, 2),
        best_uptime=round(best_uptime, 4),
        max_duration=round(max_dur, 2),
        skill_range_expansion=range_exp,
        max_atk_multiplier=round(max_atk_mult, 3),
        max_target_count=round(max_targets, 2),
        has_manual_skill=1.0 if any(s.skill_type == "MANUAL" for s in skills) else 0.0,
        has_auto_skill=1.0 if any(s.skill_type == "AUTO" for s in skills) else 0.0,
        has_passive_skill=1.0 if any(s.skill_type == "PASSIVE" for s in skills) else 0.0,
        has_infinite_skill=1.0 if any(s.is_infinite for s in skills) else 0.0,
        has_ammo_skill=1.0 if any(s.is_ammo for s in skills) else 0.0,
        has_multi_charge=1.0 if any(s.max_charge > 1 for s in skills) else 0.0,
        has_attack_sp=1.0 if any(s.sp_type == "INCREASE_WHEN_ATTACK" for s in skills) else 0.0,
        has_defensive_sp=1.0 if any(s.sp_type == "INCREASE_WHEN_TAKEN_DAMAGE" for s in skills) else 0.0,
        cap_arts_damage=cap_arts,
        cap_true_damage=cap_true,
        cap_elemental=cap_elem,
        cap_healing=cap_heal,
        cap_aoe=cap_aoe,
        cap_crowd_control=cap_cc,
        cap_slow=cap_slow,
        cap_debuff=cap_debuff,
        cap_buff_support=cap_buff,
        cap_dp_gen=cap_dp,
        cap_fast_redeploy=cap_frd,
        cap_shift=cap_shift,
        cap_summon=cap_summon,
        cap_stealth_reveal=cap_stealth,
        cap_survivability_kit=cap_surv,
        module_count=float(modules.count),
    )


def is_playable_operator(char_id: str, raw_char: dict[str, Any]) -> bool:
    """Filter out tokens, stage traps, and unobtainable NPC/event-only entries."""
    if not char_id.startswith("char_"):
        return False
    if raw_char.get("isNotObtainable"):
        return False
    if raw_char.get("profession") in _EXCLUDED_PROFESSIONS:
        return False
    phases = raw_char.get("phases") or []
    if not phases:
        return False
    return True


def parse_single_operator(
    char_id: str,
    raw_char: dict[str, Any],
    *,
    range_table: dict[str, Any] | None = None,
    skill_table: dict[str, Any] | None = None,
    uniequip_table: dict[str, Any] | None = None,
    battle_equip_table: dict[str, Any] | None = None,
    character_table: dict[str, Any] | None = None,
) -> OperatorStats:
    """Parse one raw character_table entry into a validated OperatorStats model."""
    range_table = range_table or {}
    skill_table = skill_table or {}
    uniequip_table = uniequip_table or {}
    battle_equip_table = battle_equip_table or {}

    phases = raw_char["phases"]
    max_phase_idx = len(phases) - 1
    final_phase = phases[max_phase_idx]
    key_frames = final_phase.get("attributesKeyFrames") or []
    if not key_frames:
        raise ValueError(f"{char_id}: missing attributesKeyFrames in final phase")

    final_frame = key_frames[-1]
    stats = final_frame["data"]

    phase_specs: list[OperatorPhaseSpec] = []
    for p_idx, p_data in enumerate(phases):
        p_frames = p_data.get("attributesKeyFrames") or []
        if not p_frames:
            raise ValueError(f"{char_id}: missing attributesKeyFrames in phase {p_idx}")
        first_d = p_frames[0]["data"]
        last_d = p_frames[-1]["data"]
        p_range_id = p_data.get("rangeId")
        p_range_tiles, p_range_forward, _, _, _ = _extract_range_geometry(
            p_range_id, range_table
        )
        phase_specs.append(
            OperatorPhaseSpec(
                phase=p_idx,
                max_level=int(p_data.get("maxLevel") or p_frames[-1].get("level") or 1),
                min_hp=int(first_d["maxHp"]),
                max_hp=int(last_d["maxHp"]),
                min_atk=int(first_d["atk"]),
                max_atk=int(last_d["atk"]),
                min_def=int(first_d["def"]),
                max_def=int(last_d["def"]),
                min_magic_resistance=float(first_d["magicResistance"]),
                max_magic_resistance=float(last_d["magicResistance"]),
                cost=int(last_d["cost"]),
                block_cnt=int(last_d["blockCnt"]),
                attack_speed=float(last_d["attackSpeed"]),
                base_attack_time=float(last_d["baseAttackTime"]),
                respawn_time=int(last_d["respawnTime"]),
                range_id=p_range_id,
                range_tiles=p_range_tiles,
                range_max_forward=p_range_forward,
            )
        )

    range_id = final_phase.get("rangeId")
    (
        range_tiles,
        range_max_forward,
        range_lateral_width,
        range_back_reach,
        range_has_blind_spot,
    ) = _extract_range_geometry(range_id, range_table)
    favor_hp, favor_atk, favor_def, favor_res = _extract_favor_bonuses(raw_char)

    sub_prof_id = raw_char.get("subProfessionId") or "unknown"
    sub_prof_dict = uniequip_table.get("subProfDict") or {}
    sub_prof_name = (sub_prof_dict.get(sub_prof_id) or {}).get("subProfessionName", "")

    tags = [t for t in (raw_char.get("tagList") or []) if t]
    trait_bb: dict[str, float] = {}
    raw_trait = raw_char.get("trait") or {}
    trait_cands = raw_trait.get("candidates") or []
    if trait_cands:
        for item in trait_cands[-1].get("blackboard") or []:
            k = item.get("key")
            v = item.get("value")
            if k and isinstance(v, (int, float)):
                trait_bb[str(k)] = float(v)
    trait_desc = format_skill_description(raw_char.get("description"), trait_bb)
    basic_damage_type = classify_basic_damage_type(
        raw_char["profession"], sub_prof_id, trait_desc
    )
    modules = _extract_module_summary(char_id, uniequip_table, battle_equip_table)
    tokens = _extract_tokens(raw_char, sub_prof_id, character_table or {}, range_table)
    skills = _extract_skills(raw_char, skill_table, range_table)
    talents = _extract_talents(raw_char)
    potentials = _extract_potentials(raw_char)
    kit = _extract_kit_profile(
        tags=tags,
        trait_desc=trait_desc,
        base_range_tiles=range_tiles,
        skills=skills,
        talents=talents,
        modules=modules,
    )

    op = OperatorStats(
        char_id=char_id,
        name=raw_char["name"],
        appellation=raw_char.get("appellation") or "",
        rarity=parse_rarity(raw_char["rarity"]),
        profession=raw_char["profession"],
        sub_profession_id=sub_prof_id,
        sub_profession_name=sub_prof_name,
        position=raw_char["position"],
        nation_id=str(raw_char.get("nationId") or ""),
        group_id=str(raw_char.get("groupId") or ""),
        team_id=str(raw_char.get("teamId") or ""),
        tags=tags,
        max_phase=max_phase_idx,
        max_level=int(final_phase.get("maxLevel") or final_frame.get("level") or 1),
        max_hp=int(stats["maxHp"]),
        atk=int(stats["atk"]),
        defense=int(stats["def"]),
        magic_resistance=float(stats["magicResistance"]),
        cost=int(stats["cost"]),
        block_cnt=int(stats["blockCnt"]),
        attack_speed=float(stats["attackSpeed"]),
        base_attack_time=float(stats["baseAttackTime"]),
        respawn_time=int(stats["respawnTime"]),
        taunt_level=int(stats.get("tauntLevel", 0) or 0),
        basic_damage_type=basic_damage_type,
        favor_max_hp=favor_hp,
        favor_atk=favor_atk,
        favor_def=favor_def,
        favor_magic_resistance=favor_res,
        range_id=range_id,
        range_tiles=range_tiles,
        range_max_forward=range_max_forward,
        range_lateral_width=range_lateral_width,
        range_back_reach=range_back_reach,
        range_has_blind_spot=range_has_blind_spot,
        modules=modules,
        trait_description=trait_desc,
        trait_blackboard=trait_bb,
        tokens=tokens,
        skills=skills,
        talents=talents,
        potentials=potentials,
        kit=kit,
        phases=phase_specs,
    )

    # Populate peak intrinsic active-skill output across S0..S3 (no enemy stat assumptions)
    base_ev = evaluate_operator_with_skill(op, skill_slot=0, enemy_def=0.0, enemy_res=0.0)
    peak_dps = base_ev.single_target_dps
    peak_total_dps = base_ev.multi_target_dps
    for s in op.skills:
        ev = evaluate_operator_with_skill(
            op, skill_slot=s.slot, enemy_def=0.0, enemy_res=0.0
        )
        peak_dps = max(peak_dps, ev.single_target_dps)
        peak_total_dps = max(peak_total_dps, ev.multi_target_dps)

    op.kit.peak_skill_dps = round(peak_dps, 2)
    op.kit.peak_skill_total_dps = round(peak_total_dps, 2)
    return op


def parse_operators_from_tables(
    character_table: dict[str, Any],
    range_table: dict[str, Any] | None = None,
    skill_table: dict[str, Any] | None = None,
    uniequip_table: dict[str, Any] | None = None,
    battle_equip_table: dict[str, Any] | None = None,
) -> list[OperatorStats]:
    """Parse all playable operators from loaded table dictionaries."""
    operators: list[OperatorStats] = []
    for char_id in sorted(character_table.keys()):
        raw_char = character_table[char_id]
        if not is_playable_operator(char_id, raw_char):
            continue
        operators.append(
            parse_single_operator(
                char_id,
                raw_char,
                range_table=range_table,
                skill_table=skill_table,
                uniequip_table=uniequip_table,
                battle_equip_table=battle_equip_table,
                character_table=character_table,
            )
        )
    return operators


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required gamedata file not found: {path}. Run `python -m src.core.sync` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _merge_dict_fallback(primary: dict[str, Any], fallback: dict[str, Any], *, nested: bool = False) -> None:
    """Merge missing keys from `fallback` into `primary` strictly via `setdefault` (never overwrites)."""
    for k, v in fallback.items():
        if k not in primary:
            primary[k] = v
        elif nested and isinstance(primary[k], dict) and isinstance(v, dict):
            for sk, sv in v.items():
                primary[k].setdefault(sk, sv)


def load_merged_excel_json(
    filename: str,
    *,
    data_dir: Path = DATA_DIR,
    server: str = "kr",
    nested: bool = False,
    fallback_servers: tuple[str, ...] = ("cn",),
) -> dict[str, Any]:
    """Load an excel JSON table from `server` and fill missing entries from `fallback_servers`."""
    excel_dir = data_dir / server / "gamedata" / "excel"
    primary = _load_json(excel_dir / filename)
    use_nested = nested or (filename == "uniequip_table.json")
    for fb in fallback_servers:
        if fb == server:
            continue
        fb_path = data_dir / fb / "gamedata" / "excel" / filename
        if not fb_path.exists():
            continue
        try:
            fb_data = json.loads(fb_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(primary, dict) and isinstance(fb_data, dict):
            _merge_dict_fallback(primary, fb_data, nested=use_nested)
    return primary


def parse_operators_from_cache(
    *,
    data_dir: Path = DATA_DIR,
    lock_path: Path = LOCK_FILE,
    server: str | None = None,
) -> list[OperatorStats]:
    """Load synced JSON tables for the configured server (with CN fallback) and return validated OperatorStats."""
    lock_data = load_lock(lock_path)
    target_server = server or lock_data.get("server", "kr")

    character_table = load_merged_excel_json("character_table.json", data_dir=data_dir, server=target_server)
    range_table = load_merged_excel_json("range_table.json", data_dir=data_dir, server=target_server)
    skill_table = load_merged_excel_json("skill_table.json", data_dir=data_dir, server=target_server)
    uniequip_table = load_merged_excel_json(
        "uniequip_table.json", data_dir=data_dir, server=target_server, nested=True
    )
    battle_equip_table = load_merged_excel_json("battle_equip_table.json", data_dir=data_dir, server=target_server)

    return parse_operators_from_tables(
        character_table,
        range_table=range_table,
        skill_table=skill_table,
        uniequip_table=uniequip_table,
        battle_equip_table=battle_equip_table,
    )
