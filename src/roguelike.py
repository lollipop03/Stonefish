"""Integrated Strategies (통합전략 / Roguelike) gamedata parser & difficulty scaling engine.

Parses official `roguelike_topic_table.json` across all themes (IS2 Phantom through IS6 Sui):
  - Theme catalog (`rogue_1`..`rogue_5`) & playable normal/emergency/boss stages (591+ stages)
  - Cumulative Ascension (`N0..N15` / `N0..N18`) enemy stat multipliers & deploy limit penalties
  - Per-floor zone scaling (`새 구역 진입 시 공격력/HP +X%`)
  - Official Emergency (`FOUR_STAR`) `enemy_attribute_mul` runes from `level_rogue*.json`
  - Clean `StageProfile` scaling so 3D Map Viewer, Danger Zone, Battle Simulator, and
    both Transformers immediately analyze any IS stage at any Ascension level.

Pure Python + NumPy (headless-safe, zero PyQt5 dependency).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.parser import clean_rich_text

_TOPIC_SHORT_MAP: dict[str, str] = {
    "rogue_1": "IS2",
    "rogue_2": "IS3",
    "rogue_3": "IS4",
    "rogue_4": "IS5",
    "rogue_5": "IS6",
}


def topic_short_code(topic_id: str) -> str:
    if topic_id in _TOPIC_SHORT_MAP:
        return _TOPIC_SHORT_MAP[topic_id]
    m = re.match(r"rogue_(\d+)", topic_id)
    if m:
        return f"IS{int(m.group(1)) + 1}"
    return topic_id.upper()


@dataclass(frozen=True)
class RoguelikeTopicInfo:
    """Metadata summary for one Integrated Strategies theme."""

    topic_id: str
    short_code: str  # IS2, IS3, IS4, IS5, IS6
    name: str
    max_grade: int
    stage_count: int
    relic_count: int


@dataclass(frozen=True)
class RoguelikeStageInfo:
    """One playable Integrated Strategies stage entry parsed from `roguelike_topic_table.json`."""

    stage_id: str
    topic_id: str
    theme_short: str
    code: str  # Human-readable unique code (e.g., IS5-1-1, IS5-긴급-1-1, IS5-보스-1)
    name: str
    level_id: str
    floor: int  # 1..6 (0 if unknown)
    is_elite: bool  # Emergency Operation (긴급작전, FOUR_STAR runes)
    is_boss: bool  # Boss stage (보스전)
    difficulty: str  # "NORMAL" | "FOUR_STAR"
    description: str
    elite_desc: str
    zone_id: str  # f"roguelike_{topic_id}"


@dataclass(frozen=True)
class RoguelikeDifficultyMod:
    """Cumulative Ascension (`N0..N18`) + per-floor + Emergency (`FOUR_STAR`) enemy/rule modifiers."""

    topic_id: str
    grade: int
    floor: int
    is_emergency: bool
    all_hp_mult: float = 1.0
    all_atk_mult: float = 1.0
    all_def_mult: float = 1.0
    all_res_add: float = 0.0
    all_ms_mult: float = 1.0
    all_aspd_add: float = 0.0
    all_dmg_taken_mult: float = 1.0
    elite_hp_mult: float = 1.0
    elite_atk_mult: float = 1.0
    elite_def_mult: float = 1.0
    elite_dmg_taken_mult: float = 1.0
    boss_hp_mult: float = 1.0
    boss_atk_mult: float = 1.0
    boss_def_mult: float = 1.0
    boss_dmg_taken_mult: float = 1.0
    deploy_limit_delta: int = 0
    per_zone_atk_pct: float = 0.0
    per_zone_hp_pct: float = 0.0
    rule_summaries: tuple[str, ...] = ()

    def effective_enemy_multipliers(self, level_type: str) -> tuple[float, float, float, float, float]:
        """Return `(hp_mult, atk_mult, def_mult, res_add, ms_mult)` for `NORMAL` / `ELITE` / `BOSS`."""
        lt = (level_type or "NORMAL").upper()
        hp = self.all_hp_mult
        atk = self.all_atk_mult
        dfn = self.all_def_mult
        if lt == "ELITE":
            hp *= self.elite_hp_mult
            atk *= self.elite_atk_mult
            dfn *= self.elite_def_mult
        elif lt == "BOSS":
            hp *= self.boss_hp_mult
            atk *= self.boss_atk_mult
            dfn *= self.boss_def_mult
        return (hp, atk, dfn, self.all_res_add, self.all_ms_mult)


@dataclass(frozen=True)
class RoguelikeRelicInfo:
    """Compact summary of an Integrated Strategies collectible/relic (ready for Phase 2)."""

    relic_id: str
    topic_id: str
    name: str
    usage: str
    description: str
    buffs: tuple[dict[str, Any], ...]


def _infer_stage_floor_and_code(
    stage_id: str,
    theme_short: str,
    is_elite: bool,
    is_boss: bool,
    raw_code: str,
) -> tuple[int, str]:
    """Derive floor number (`1..6`) and a clean searchable code from an IS stageId."""
    # Pattern A: ro4_n_3_2 / ro4_e_3_2 -> floor 3, idx 2
    m_ne = re.match(r"^ro\d+_([ne])_(\d+)_(\w+)$", stage_id)
    if m_ne:
        kind, fl_s, idx_s = m_ne.group(1), m_ne.group(2), m_ne.group(3)
        fl = int(fl_s)
        prefix = f"{theme_short}-긴급" if (is_elite or kind == "e") else theme_short
        return (fl, f"{prefix}-{fl}-{idx_s}")

    # Pattern B: ro4_b_1 / ro4_b_1_b / ro4_b_4_b -> boss stage
    m_b = re.match(r"^ro\d+_b_(.+)$", stage_id)
    if m_b or is_boss:
        suffix = m_b.group(1) if m_b else stage_id.split("_", 1)[-1]
        # Mid-bosses (b_1..b_3) are typically floor 3; final/ending bosses are floor 5 or 6
        fl = 5
        m_num = re.match(r"^(\d+)", suffix)
        if m_num:
            bnum = int(m_num.group(1))
            fl = 3 if bnum <= 3 else (6 if bnum >= 7 else 5)
        tag = f"{theme_short}-긴급보스" if is_elite else f"{theme_short}-보스"
        return (fl, f"{tag}-{suffix.replace('_', '-')}")

    # Pattern C: encounter / special / duel / treasure stages (ro4_t_1, ro4_d_1, etc.)
    m_sp = re.match(r"^ro\d+_([a-z]+)_(.+)$", stage_id)
    if m_sp:
        kind_s, rest = m_sp.group(1), m_sp.group(2)
        m_fl = re.match(r"^(\d+)_", rest)
        fl = int(m_fl.group(1)) if m_fl else 3
        label = "긴급" if is_elite else ("특수" if kind_s in ("t", "d", "sp") else kind_s.upper())
        return (fl, f"{theme_short}-{label}-{rest.replace('_', '-')}")

    clean_raw = (raw_code or stage_id).strip()
    return (3, f"{theme_short}-{clean_raw}")


def _parse_grade_rule_into_acc(rule_text: str, acc: dict[str, float], *, is_emergency: bool) -> None:
    """Parse one Korean official Ascension `ruleDesc` string into cumulative stat accumulators."""
    if not rule_text:
        return
    txt = clean_rich_text(rule_text)

    # Deploy limit penalty (e.g. "배치 가능 인원수 -1")
    m_dep = re.search(r"배치\s*가능\s*인원수?\s*-\s*(\d+)", txt)
    if m_dep:
        acc["deploy_delta"] -= int(m_dep.group(1))

    # Skip temporary 20s-on-spawn rules & named specific object/boss-only rules from global multiplier
    if "등장 후 20초간" in txt:
        return

    # Split into comma/clause chunks carefully while keeping target scope ("모든 적" / "정예 및 리더" / "정예" / "리더")
    scope = "none"
    if "모든 정예" in txt or "정예 및 리더" in txt or "정예, 리더" in txt:
        scope = "elite_boss"
    elif "리더 적의" in txt or "모든 리더" in txt:
        scope = "boss"
    elif "정예 적의" in txt:
        scope = "elite"
    elif "긴급 작전" in txt and "적의" in txt:
        scope = "all" if is_emergency else "none"
    elif "모든 적의" in txt:
        scope = "all"

    if scope == "none":
        return

    # 1) Combined multi-stat percentage: e.g. "공격력, 방어력, HP +20%" or "공격력 및 HP +15%"
    #    Extract clauses bounded by scope phrase and next unrelated comma clause
    m_all_pct = re.finditer(
        r"(공격력|방어력|HP)(?:\s*[,·]\s*(공격력|방어력|HP)|\s*및\s*(공격력|방어력|HP)){0,2}[^+\-%\n]{0,14}\+(\d+)%",
        txt,
    )
    for m in m_all_pct:
        full_seg = m.group(0)
        # Skip clauses referring specifically to named constructs like "<시대의 가시>", "'흠'", "부적"
        start_ctx = txt[max(0, m.start() - 24) : m.start()]
        if any(tok in start_ctx for tok in ("부적", "가시", "관'", "'흠'", "디오창", "허우서우", "쥐서우")):
            continue
        pct = float(m.group(4)) / 100.0
        mult = 1.0 + pct
        stats_hit = set(re.findall(r"공격력|방어력|HP", full_seg))
        for st in stats_hit:
            key = {"HP": "hp", "공격력": "atk", "방어력": "def"}[st]
            if scope == "all":
                acc[f"all_{key}"] *= mult
            elif scope == "elite_boss":
                acc[f"elite_{key}"] *= mult
                acc[f"boss_{key}"] *= mult
            elif scope == "elite":
                acc[f"elite_{key}"] *= mult
            elif scope == "boss":
                acc[f"boss_{key}"] *= mult

    # 2) Flat Magic Resistance: "모든 적의 마법 저항력 +10"
    m_res = re.search(r"마법\s*저항력\s*\+(\d+)", txt)
    if m_res and scope == "all":
        acc["all_res_add"] += float(m_res.group(1))

    # 3) Move Speed %: "모든 적의 이동 속도 +15%"
    m_ms = re.search(r"이동\s*속도\s*\+(\d+)%", txt)
    if m_ms and scope == "all":
        acc["all_ms"] *= 1.0 + float(m_ms.group(1)) / 100.0

    # 4) Attack Speed flat: "모든 적의 공격 속도 +20"
    m_aspd = re.search(r"공격\s*속도\s*\+(\d+)", txt)
    if m_aspd and scope == "all":
        acc["all_aspd_add"] += float(m_aspd.group(1))

    # 5) Damage taken reduction: "피격 (물리 및 마법 )?대미지 -10%"
    m_dr = re.search(r"피격\s*(?:물리\s*및\s*마법\s*)?대미지\s*-\s*(\d+)%", txt)
    if m_dr:
        dr_mult = max(0.25, 1.0 - float(m_dr.group(1)) / 100.0)
        if scope == "all":
            acc["all_dmg_taken"] *= dr_mult
        elif scope == "elite_boss":
            acc["elite_dmg_taken"] *= dr_mult
            acc["boss_dmg_taken"] *= dr_mult
        elif scope == "boss":
            acc["boss_dmg_taken"] *= dr_mult


def _parse_per_zone_scaling(add_desc: str) -> tuple[float, float]:
    """Parse per-zone `(atk_pct, hp_pct)` from `addDesc` (e.g. `+15%` per floor entered)."""
    if not add_desc:
        return (0.0, 0.0)
    txt = clean_rich_text(add_desc)
    # Separate ATK & HP values (e.g. IS3 N17: "공격력이 추가로 +20%, HP가 추가로 +25%")
    m_sep = re.search(r"공격력[^\d+%]{0,16}\+(\d+)%[^\d+%]{0,16}HP[^\d+%]{0,16}\+(\d+)%", txt)
    if m_sep:
        return (float(m_sep.group(1)), float(m_sep.group(2)))
    # Shared ATK & HP value (e.g. "공격력, HP가 추가로 +15%" or "공격력 및 HP가 추가로 +10%")
    m_both = re.search(r"공격력\s*(?:,|및)\s*HP[^\d+%]{0,18}\+(\d+)%", txt)
    if m_both:
        v = float(m_both.group(1))
        return (v, v)
    return (0.0, 0.0)


def _extract_emergency_runes(level_json: dict[str, Any] | None) -> tuple[float, float, float, float, float]:
    """Extract official `FOUR_STAR` emergency `(hp_mult, atk_mult, def_mult, res_add, ms_mult)` from `runes`."""
    if not level_json:
        return (1.0, 1.0, 1.0, 0.0, 1.0)
    hp_m, atk_m, def_m, res_add, ms_m = 1.0, 1.0, 1.0, 0.0, 1.0
    for rune in level_json.get("runes") or ():
        if str(rune.get("difficultyMask") or "") != "FOUR_STAR":
            continue
        rkey = str(rune.get("key") or "")
        bb = {str(b.get("key") or ""): float(b.get("value") or 0.0) for b in (rune.get("blackboard") or ())}
        if rkey == "enemy_attribute_mul":
            if bb.get("max_hp", 0.0) > 0.0:
                hp_m *= bb["max_hp"]
            if bb.get("atk", 0.0) > 0.0:
                atk_m *= bb["atk"]
            if bb.get("def", 0.0) > 0.0:
                def_m *= bb["def"]
            if bb.get("move_speed", 0.0) > 0.0:
                ms_m *= bb["move_speed"]
        elif rkey == "enemy_attribute_add":
            if "magic_resistance" in bb:
                res_add += bb["magic_resistance"]
    return (hp_m, atk_m, def_m, res_add, ms_m)


class RoguelikeTable:
    """Loaded Integrated Strategies table indexing all themes, stages, difficulties, and relics."""

    def __init__(self, raw_table: dict[str, Any]):
        self._raw = raw_table
        self._topics: dict[str, RoguelikeTopicInfo] = {}
        self._stages: dict[str, RoguelikeStageInfo] = {}
        self._stages_by_topic: dict[str, list[RoguelikeStageInfo]] = {}
        self._normal_diffs: dict[str, list[dict[str, Any]]] = {}
        self._relics_by_topic: dict[str, list[RoguelikeRelicInfo]] = {}
        self._parse()

    @classmethod
    def from_file(cls, path: Path) -> "RoguelikeTable":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def _parse(self) -> None:
        topics_raw = self._raw.get("topics") or {}
        details_raw = self._raw.get("details") or {}

        for tid, tm in topics_raw.items():
            if not isinstance(tm, dict):
                continue
            det = details_raw.get(tid) or {}
            t_short = topic_short_code(tid)
            t_name = clean_rich_text(str(tm.get("name") or tid))

            # Parse NORMAL difficulty grades sorted by grade ascending
            diffs = [
                d
                for d in (det.get("difficulties") or ())
                if isinstance(d, dict) and str(d.get("modeDifficulty") or "") == "NORMAL"
            ]
            diffs.sort(key=lambda x: int(x.get("grade") or 0))
            self._normal_diffs[tid] = diffs
            max_grade = max((int(d.get("grade") or 0) for d in diffs), default=15)

            # Parse stages
            stgs_raw = det.get("stages") or {}
            used_codes: set[str] = set()
            topic_stages: list[RoguelikeStageInfo] = []
            for sid, sv in stgs_raw.items():
                if not isinstance(sv, dict):
                    continue
                lvl_id = str(sv.get("levelId") or "").strip()
                if not lvl_id:
                    continue
                is_elite = bool(int(sv.get("isElite") or 0)) or str(sv.get("difficulty") or "") == "FOUR_STAR"
                is_boss = bool(int(sv.get("isBoss") or 0))
                floor, code = _infer_stage_floor_and_code(
                    sid, t_short, is_elite, is_boss, str(sv.get("code") or "")
                )
                if code in used_codes:
                    code = f"{code}({sid})"
                used_codes.add(code)
                info = RoguelikeStageInfo(
                    stage_id=str(sid),
                    topic_id=tid,
                    theme_short=t_short,
                    code=code,
                    name=clean_rich_text(str(sv.get("name") or sid)),
                    level_id=lvl_id,
                    floor=floor,
                    is_elite=is_elite,
                    is_boss=is_boss,
                    difficulty=str(sv.get("difficulty") or ("FOUR_STAR" if is_elite else "NORMAL")),
                    description=clean_rich_text(str(sv.get("description") or "")),
                    elite_desc=clean_rich_text(str(sv.get("eliteDesc") or "")),
                    zone_id=f"roguelike_{tid}",
                )
                self._stages[info.stage_id] = info
                topic_stages.append(info)

            topic_stages.sort(
                key=lambda s: (0 if not s.is_boss else 1, s.floor, 1 if s.is_elite else 0, s.stage_id)
            )
            self._stages_by_topic[tid] = topic_stages

            # Parse collectibles/relics (for Phase 2)
            items_raw = det.get("items") or {}
            relics_raw = det.get("relics") or {}
            relic_list: list[RoguelikeRelicInfo] = []
            for rid, rdata in relics_raw.items():
                if not isinstance(rdata, dict):
                    continue
                im = items_raw.get(rid) or {}
                relic_list.append(
                    RoguelikeRelicInfo(
                        relic_id=str(rid),
                        topic_id=tid,
                        name=clean_rich_text(str(im.get("name") or rid)),
                        usage=clean_rich_text(str(im.get("usage") or "")),
                        description=clean_rich_text(str(im.get("description") or "")),
                        buffs=tuple(rdata.get("buffs") or ()),
                    )
                )
            self._relics_by_topic[tid] = relic_list

            self._topics[tid] = RoguelikeTopicInfo(
                topic_id=tid,
                short_code=t_short,
                name=t_name,
                max_grade=max_grade,
                stage_count=len(topic_stages),
                relic_count=len(relic_list),
            )

    def topics(self) -> list[RoguelikeTopicInfo]:
        return sorted(self._topics.values(), key=lambda t: t.topic_id)

    def get_topic(self, topic_id: str) -> RoguelikeTopicInfo | None:
        return self._topics.get(topic_id)

    def stages(self, topic_id: str | None = None) -> list[RoguelikeStageInfo]:
        if topic_id is not None:
            return list(self._stages_by_topic.get(topic_id, ()))
        out: list[RoguelikeStageInfo] = []
        for t in self.topics():
            out.extend(self._stages_by_topic.get(t.topic_id, ()))
        return out

    def get_stage(self, stage_id: str) -> RoguelikeStageInfo | None:
        return self._stages.get(stage_id)

    def list_relics(self, topic_id: str) -> list[RoguelikeRelicInfo]:
        return list(self._relics_by_topic.get(topic_id, ()))

    def compute_difficulty_mod(
        self,
        topic_id: str,
        grade: int = 0,
        *,
        floor: int = 3,
        is_emergency: bool = False,
        level_json: dict[str, Any] | None = None,
    ) -> RoguelikeDifficultyMod:
        """Compute exact cumulative enemy/rule modifiers for `(topic_id, grade, floor, is_emergency)`."""
        diffs = self._normal_diffs.get(topic_id, [])
        max_g = max((int(d.get("grade") or 0) for d in diffs), default=15)
        g_clamped = max(0, min(max_g, int(grade)))
        fl = max(1, int(floor))

        acc: dict[str, float] = {
            "all_hp": 1.0,
            "all_atk": 1.0,
            "all_def": 1.0,
            "all_res_add": 0.0,
            "all_ms": 1.0,
            "all_aspd_add": 0.0,
            "all_dmg_taken": 1.0,
            "elite_hp": 1.0,
            "elite_atk": 1.0,
            "elite_def": 1.0,
            "elite_dmg_taken": 1.0,
            "boss_hp": 1.0,
            "boss_atk": 1.0,
            "boss_def": 1.0,
            "boss_dmg_taken": 1.0,
            "deploy_delta": 0.0,
        }
        summaries: list[str] = []
        per_zone_atk = 0.0
        per_zone_hp = 0.0

        for d in diffs:
            dg = int(d.get("grade") or 0)
            if dg > g_clamped:
                continue
            rd = str(d.get("ruleDesc") or "").strip()
            if dg > 0 and rd:
                _parse_grade_rule_into_acc(rd, acc, is_emergency=is_emergency)
            if dg == g_clamped:
                per_zone_atk, per_zone_hp = _parse_per_zone_scaling(str(d.get("addDesc") or ""))

        # Apply cumulative per-zone scaling for floors entered beyond floor 1
        zones_entered = max(0, fl - 1)
        if zones_entered > 0 and (per_zone_atk > 0.0 or per_zone_hp > 0.0):
            acc["all_atk"] *= (1.0 + per_zone_atk / 100.0) ** zones_entered
            acc["all_hp"] *= (1.0 + per_zone_hp / 100.0) ** zones_entered
            summaries.append(
                f"{fl}층 구역 스케일링 ({zones_entered}회): ATK×{(1.0 + per_zone_atk / 100.0) ** zones_entered:.2f}, "
                f"HP×{(1.0 + per_zone_hp / 100.0) ** zones_entered:.2f}"
            )

        # Apply official FOUR_STAR Emergency Operation runes from level_rogue*.json
        if is_emergency:
            e_hp, e_atk, e_def, e_res, e_ms = _extract_emergency_runes(level_json)
            acc["all_hp"] *= e_hp
            acc["all_atk"] *= e_atk
            acc["all_def"] *= e_def
            acc["all_res_add"] += e_res
            acc["all_ms"] *= e_ms
            if any(abs(v - 1.0) > 1e-3 for v in (e_hp, e_atk, e_def, e_ms)) or abs(e_res) > 1e-3:
                summaries.append(
                    f"긴급작전(FOUR_STAR): HP×{e_hp:.2f}, ATK×{e_atk:.2f}, DEF×{e_def:.2f}"
                )

        if g_clamped > 0:
            summaries.insert(
                0,
                f"승천 N{g_clamped}: 일반 HP×{acc['all_hp']:.2f} / ATK×{acc['all_atk']:.2f} / DEF×{acc['all_def']:.2f}",
            )
            if acc["deploy_delta"] < 0:
                summaries.append(f"배치 가능 인원 {int(acc['deploy_delta'])}")

        return RoguelikeDifficultyMod(
            topic_id=topic_id,
            grade=g_clamped,
            floor=fl,
            is_emergency=is_emergency,
            all_hp_mult=round(acc["all_hp"], 4),
            all_atk_mult=round(acc["all_atk"], 4),
            all_def_mult=round(acc["all_def"], 4),
            all_res_add=round(acc["all_res_add"], 2),
            all_ms_mult=round(acc["all_ms"], 4),
            all_aspd_add=round(acc["all_aspd_add"], 2),
            all_dmg_taken_mult=round(acc["all_dmg_taken"], 4),
            elite_hp_mult=round(acc["elite_hp"], 4),
            elite_atk_mult=round(acc["elite_atk"], 4),
            elite_def_mult=round(acc["elite_def"], 4),
            elite_dmg_taken_mult=round(acc["elite_dmg_taken"], 4),
            boss_hp_mult=round(acc["boss_hp"], 4),
            boss_atk_mult=round(acc["boss_atk"], 4),
            boss_def_mult=round(acc["boss_def"], 4),
            boss_dmg_taken_mult=round(acc["boss_dmg_taken"], 4),
            deploy_limit_delta=int(acc["deploy_delta"]),
            per_zone_atk_pct=per_zone_atk,
            per_zone_hp_pct=per_zone_hp,
            rule_summaries=tuple(summaries),
        )


def apply_roguelike_scaling_to_profile(
    profile,
    mod: RoguelikeDifficultyMod,
    *,
    stage_info: RoguelikeStageInfo | None = None,
):
    """Return a new `StageProfile` with Ascension & Emergency enemy stat multipliers applied."""
    def _scale_entry(e):
        hp_m, atk_m, def_m, res_add, ms_m = mod.effective_enemy_multipliers(e.level_type)
        # Apply enemy damage-taken reduction as equivalent effective HP boost for tactical analysis
        dt_m = mod.all_dmg_taken_mult
        if e.level_type == "ELITE":
            dt_m *= mod.elite_dmg_taken_mult
        elif e.level_type == "BOSS":
            dt_m *= mod.boss_dmg_taken_mult
        eff_hp_m = hp_m / max(0.25, dt_m)
        new_aspd_scale = max(0.35, 100.0 / max(20.0, 100.0 + mod.all_aspd_add))
        return e.model_copy(
            update={
                "max_hp": round(e.max_hp * eff_hp_m, 1),
                "atk": round(e.atk * atk_m, 1),
                "defense": round(e.defense * def_m, 1),
                "magic_resistance": round(min(99.0, max(0.0, e.magic_resistance + res_add)), 1),
                "move_speed": round(max(0.05, e.move_speed * ms_m), 3),
                "base_attack_time": round(max(0.2, e.base_attack_time * new_aspd_scale), 3),
            }
        )

    new_entries = [_scale_entry(e) for e in profile.enemies.entries]
    new_pool = {k: _scale_entry(v) for k, v in profile.enemies.spawn_pool.items()}

    # Recompute StageEnemySummary aggregate stats faithfully
    def_vals: list[float] = []
    res_vals: list[float] = []
    atk_vals: list[float] = []
    total_hp = 0.0
    max_hp = 0.0
    dual_tank_cnt = 0
    for e in new_entries:
        cnt = max(1, int(e.count))
        def_vals.extend([e.defense] * cnt)
        res_vals.extend([e.magic_resistance] * cnt)
        atk_vals.extend([e.atk] * cnt)
        total_hp += e.max_hp * cnt
        if e.max_hp > max_hp:
            max_hp = e.max_hp
        if e.defense >= 800.0 and e.magic_resistance >= 50.0:
            dual_tank_cnt += cnt

    new_enemies = profile.enemies.model_copy(
        update={
            "entries": new_entries,
            "spawn_pool": new_pool,
            "dual_tank_count": dual_tank_cnt,
            "avg_def": round(float(np.mean(def_vals)), 1) if def_vals else 0.0,
            "p90_def": round(float(np.percentile(def_vals, 90)), 1) if def_vals else 0.0,
            "max_def": round(max(def_vals), 1) if def_vals else 0.0,
            "avg_res": round(float(np.mean(res_vals)), 1) if res_vals else 0.0,
            "p90_res": round(float(np.percentile(res_vals, 90)), 1) if res_vals else 0.0,
            "max_res": round(max(res_vals), 1) if res_vals else 0.0,
            "max_hp": round(max_hp, 1),
            "total_hp": round(total_hp, 1),
            "p90_atk": round(float(np.percentile(atk_vals, 90)), 1) if atk_vals else 0.0,
            "max_atk": round(max(atk_vals), 1) if atk_vals else 0.0,
        }
    )

    tag_parts: list[str] = []
    if stage_info is not None:
        tag_parts.append(stage_info.theme_short)
        tag_parts.append(f"{stage_info.floor}층")
    tag_parts.append(f"N{mod.grade}")
    if mod.is_emergency:
        tag_parts.append("긴급")
    if stage_info is not None and stage_info.is_boss:
        tag_parts.append("보스")
    danger_lbl = " · ".join(tag_parts)

    return profile.model_copy(
        update={
            "danger_level": danger_lbl,
            "character_limit": max(1, profile.character_limit + mod.deploy_limit_delta),
            "enemies": new_enemies,
        }
    )


# ------------------------------------------------------------------ Phase 2: Numeric Relic & Squad Buff Aggregator
_BASE_RECRUIT_HOPE: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 2, 5: 3, 6: 6}
_BASE_PROMOTE_HOPE: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 3}
_ALL_PROFESSIONS: tuple[str, ...] = (
    "PIONEER",
    "WARRIOR",
    "TANK",
    "SNIPER",
    "CASTER",
    "MEDIC",
    "SUPPORT",
    "SPECIAL",
)


def _parse_prof_selector(raw: str | None) -> tuple[str, ...]:
    """Parse `selector.profession` / `profession` strings like `'pioneer|warrior'` or `'SNIPER,MEDIC'`."""
    if not raw:
        return ()
    tokens = [t.strip().upper() for t in re.split(r"[|,;/\s]+", str(raw)) if t.strip()]
    valid = [t for t in tokens if t in _ALL_PROFESSIONS]
    return tuple(dict.fromkeys(valid))


def _parse_rarity_selector(raw: str | None) -> tuple[int, ...]:
    """Parse `'TIER_4,TIER_5,TIER_6'` into `(4, 5, 6)`."""
    if not raw:
        return (1, 2, 3, 4, 5, 6)
    out: list[int] = []
    for m in re.finditer(r"(\d)", str(raw)):
        v = int(m.group(1))
        if 1 <= v <= 6 and v not in out:
            out.append(v)
    return tuple(out) if out else (1, 2, 3, 4, 5, 6)


@dataclass(frozen=True)
class RoguelikeRelicAggregate:
    """Aggregated combat stat buffs, enemy debuffs, and Hope economy modifiers from owned relics & squad band."""

    topic_id: str
    relic_ids: tuple[str, ...]
    relic_names: tuple[str, ...]
    ingots: int = 0
    # Global ally bonuses (applied to all professions)
    atk_pct: float = 0.0
    hp_pct: float = 0.0
    def_pct: float = 0.0
    aspd_add: float = 0.0
    res_add: float = 0.0
    cost_add: float = 0.0
    respawn_add: float = 0.0
    hp_regen_add: float = 0.0
    sp_regen_add: float = 0.0
    init_sp_add: float = 0.0
    deploy_limit_add: int = 0
    # Per-profession additive overlays
    prof_atk_pct: tuple[tuple[str, float], ...] = ()
    prof_hp_pct: tuple[tuple[str, float], ...] = ()
    prof_def_pct: tuple[tuple[str, float], ...] = ()
    prof_aspd_add: tuple[tuple[str, float], ...] = ()
    # Global enemy debuffs (<= 1.0 reduces enemy stats)
    enemy_atk_mult: float = 1.0
    enemy_def_mult: float = 1.0
    enemy_hp_mult: float = 1.0
    enemy_phy_dmg_taken_mult: float = 1.0
    enemy_magic_dmg_taken_mult: float = 1.0
    # Hope economy deltas keyed by (rarity, profession)
    recruit_hope_delta: tuple[tuple[tuple[int, str], int], ...] = ()
    promote_hope_delta: tuple[tuple[tuple[int, str], int], ...] = ()
    # Direct E2 promotion scopes (e.g. Class Tactical Squads' `limited_direct_upgrade`)
    direct_promote_scopes: tuple[tuple[int, str], ...] = ()
    summary_lines: tuple[str, ...] = ()

    def ally_multipliers_for(self, profession: str) -> dict[str, float]:
        """Return effective combat multipliers for an operator of `profession`."""
        p = (profession or "").upper()
        p_atk = dict(self.prof_atk_pct).get(p, 0.0)
        p_hp = dict(self.prof_hp_pct).get(p, 0.0)
        p_def = dict(self.prof_def_pct).get(p, 0.0)
        p_aspd = dict(self.prof_aspd_add).get(p, 0.0)
        return {
            "atk_mult": max(0.25, 1.0 + self.atk_pct + p_atk),
            "hp_mult": max(0.25, 1.0 + self.hp_pct + p_hp),
            "def_mult": max(0.25, 1.0 + self.def_pct + p_def),
            "aspd_mult": max(0.35, (100.0 + self.aspd_add + p_aspd) / 100.0),
            "aspd_add": self.aspd_add + p_aspd,
            "res_add": self.res_add,
            "cost_add": self.cost_add,
            "sp_regen_add": self.sp_regen_add,
            "init_sp_add": self.init_sp_add,
            "hp_regen_add": self.hp_regen_add,
        }

    def effective_recruit_hope(self, rarity: int, profession: str) -> int:
        base = _BASE_RECRUIT_HOPE.get(int(rarity), 0)
        delta = dict(self.recruit_hope_delta).get((int(rarity), (profession or "").upper()), 0)
        return max(0, base + delta)

    def effective_promote_hope(self, rarity: int, profession: str) -> int:
        base = _BASE_PROMOTE_HOPE.get(int(rarity), 0)
        delta = dict(self.promote_hope_delta).get((int(rarity), (profession or "").upper()), 0)
        return max(0, base + delta)

    def grants_direct_e2(self, rarity: int, profession: str) -> bool:
        return (int(rarity), (profession or "").upper()) in set(self.direct_promote_scopes)


def aggregate_relic_buffs(
    table: RoguelikeTable,
    topic_id: str,
    relic_ids: tuple[str, ...] | list[str],
    *,
    ingots: int = 0,
    grade: int = 0,
) -> RoguelikeRelicAggregate:
    """Aggregate combat stat buffs, enemy debuffs, and Hope deltas for owned relics + Ascension Hope rules."""
    relic_by_id = {r.relic_id: r for r in table.list_relics(topic_id)}
    selected_ids: list[str] = []
    selected_names: list[str] = []

    atk_pct = 0.0
    hp_pct = 0.0
    def_pct = 0.0
    aspd_add = 0.0
    res_add = 0.0
    cost_add = 0.0
    respawn_add = 0.0
    hp_regen_add = 0.0
    sp_regen_add = 0.0
    init_sp_add = 0.0
    deploy_add = 0

    p_atk: dict[str, float] = {}
    p_hp: dict[str, float] = {}
    p_def: dict[str, float] = {}
    p_aspd: dict[str, float] = {}

    e_atk = 1.0
    e_def = 1.0
    e_hp = 1.0
    e_phy_dt = 1.0
    e_mag_dt = 1.0

    rec_hope: dict[tuple[int, str], int] = {}
    upg_hope: dict[tuple[int, str], int] = {}
    direct_e2: set[tuple[int, str]] = set()

    ingot_stacks = max(0, int(ingots)) // 5

    for rid in relic_ids:
        rinfo = relic_by_id.get(str(rid))
        if rinfo is None:
            continue
        selected_ids.append(rinfo.relic_id)
        selected_names.append(rinfo.name)

        for buff in rinfo.buffs:
            if not isinstance(buff, dict):
                continue
            bkey = str(buff.get("key") or "")
            bb_raw = buff.get("blackboard") or ()
            bb_val: dict[str, float] = {}
            bb_str: dict[str, str] = {}
            for item in bb_raw:
                if not isinstance(item, dict):
                    continue
                ik = str(item.get("key") or "")
                if item.get("valueStr") is not None:
                    bb_str[ik] = str(item.get("valueStr"))
                bb_val[ik] = float(item.get("value") or 0.0)

            profs = _parse_prof_selector(bb_str.get("selector.profession") or bb_str.get("profession"))
            is_global_prof = (not profs) or (len(profs) >= len(_ALL_PROFESSIONS))

            if bkey in ("char_attribute_mul", "char_squad_attribute_mul", "layer_char_attribute_mul"):
                stacks = 1.0
                if bkey == "layer_char_attribute_mul":
                    # Ingot-scaled or resource-scaled buff (conservative cap at 20 stacks)
                    if bb_str.get("stack_by_res") or "gold" in str(bb_str).lower():
                        stacks = float(min(20, ingot_stacks))
                    else:
                        stacks = 1.0
                da = bb_val.get("atk", 0.0) * stacks
                dh = bb_val.get("max_hp", 0.0) * stacks
                dd = bb_val.get("def", 0.0) * stacks
                if is_global_prof:
                    atk_pct += da
                    hp_pct += dh
                    def_pct += dd
                else:
                    for p in profs:
                        p_atk[p] = p_atk.get(p, 0.0) + da
                        p_hp[p] = p_hp.get(p, 0.0) + dh
                        p_def[p] = p_def.get(p, 0.0) + dd

            elif bkey in ("char_attribute_add", "layer_char_attribute_add"):
                stacks = 1.0
                if bkey == "layer_char_attribute_add":
                    if bb_str.get("stack_by_res") or "gold" in str(bb_str).lower() or bb_val.get("attack_speed", 0.0) > 0:
                        stacks = float(min(25, ingot_stacks))
                das = bb_val.get("attack_speed", 0.0) * stacks
                if is_global_prof:
                    aspd_add += das
                    res_add += bb_val.get("magic_resistance", 0.0) * stacks
                    cost_add += bb_val.get("cost", 0.0) * stacks
                    respawn_add += bb_val.get("respawn_time", 0.0) * stacks
                    hp_regen_add += bb_val.get("hp_recovery_per_sec", 0.0) * stacks
                    sp_regen_add += bb_val.get("sp_recovery_per_sec", 0.0) * stacks
                else:
                    for p in profs:
                        p_aspd[p] = p_aspd.get(p, 0.0) + das

            elif bkey == "level_char_limit_add":
                deploy_add += int(round(bb_val.get("value", 0.0)))

            elif bkey == "global_buff_normal":
                gkey = bb_str.get("key", "")
                if "enemy_atk" in gkey:
                    e_atk *= max(0.35, 1.0 + bb_val.get("atk", 0.0))
                elif "enemy_def" in gkey:
                    e_def *= max(0.25, 1.0 + bb_val.get("def", 0.0))
                elif "enemy_hp" in gkey or "enemy_max_hp" in gkey:
                    e_hp *= max(0.35, 1.0 + bb_val.get("max_hp", 0.0))
                elif "init_sp" in gkey or "sp" in gkey:
                    init_sp_add += bb_val.get("sp", bb_val.get("value", 0.0))
                    sp_regen_add += bb_val.get("sp_recovery_per_sec", 0.0)

            elif bkey == "global_buff_stack_base_one":
                gkey = bb_str.get("key", "")
                ds = bb_val.get("damage_scale", 0.0)
                if "phy" in gkey:
                    e_phy_dt *= max(0.5, 1.0 + ds)
                elif "magic" in gkey:
                    e_mag_dt *= max(0.5, 1.0 + ds)

            elif bkey == "recruit_cost":
                delta = int(round(bb_val.get("delta", 0.0)))
                rars = _parse_rarity_selector(bb_str.get("rarity"))
                target_profs = profs if profs else _ALL_PROFESSIONS
                for r in rars:
                    for p in target_profs:
                        rec_hope[(r, p)] = rec_hope.get((r, p), 0) + delta

            elif bkey == "upgrade_cost":
                delta = int(round(bb_val.get("delta", 0.0)))
                rars = _parse_rarity_selector(bb_str.get("rarity"))
                target_profs = profs if profs else _ALL_PROFESSIONS
                for r in rars:
                    for p in target_profs:
                        upg_hope[(r, p)] = upg_hope.get((r, p), 0) + delta

            elif bkey == "limited_direct_upgrade":
                rars = _parse_rarity_selector(bb_str.get("rarity"))
                target_profs = profs if profs else _ALL_PROFESSIONS
                for r in rars:
                    for p in target_profs:
                        direct_e2.add((r, p))

    # Also apply official Ascension Hope-cost penalties from `difficulties` (`N0..grade`)
    for d in table._normal_diffs.get(topic_id, ()):
        dg = int(d.get("grade") or 0)
        if dg <= 0 or dg > max(0, int(grade)):
            continue
        rd = clean_rich_text(str(d.get("ruleDesc") or ""))
        m_h = re.search(r"(\d)성\s*(이상\s*)?오퍼레이터\s*모집\s*시\s*소모\s*희망\s*\+(\d+)", rd)
        if m_h:
            min_r = int(m_h.group(1))
            is_or_above = bool(m_h.group(2))
            add_h = int(m_h.group(3))
            rars = range(min_r, 7) if is_or_above else (min_r,)
            for r in rars:
                for p in _ALL_PROFESSIONS:
                    rec_hope[(r, p)] = rec_hope.get((r, p), 0) + add_h

    lines: list[str] = []
    if abs(atk_pct) > 1e-3 or abs(hp_pct) > 1e-3 or abs(def_pct) > 1e-3:
        lines.append(f"아군 공{atk_pct*100:+.0f}% / 체{hp_pct*100:+.0f}% / 방{def_pct*100:+.0f}%")
    if abs(aspd_add) > 1e-3:
        lines.append(f"공격 속도 {aspd_add:+.0f}")
    if deploy_add != 0:
        lines.append(f"배치 가능 인원 {deploy_add:+d}")
    if e_atk < 0.999 or e_def < 0.999 or e_hp < 0.999:
        lines.append(f"적 디버프 ATK×{e_atk:.2f} / DEF×{e_def:.2f} / HP×{e_hp:.2f}")
    if direct_e2:
        dp_profs = sorted({p for _, p in direct_e2})
        lines.append(f"직군 즉시 2정예화 ({', '.join(dp_profs)})")

    return RoguelikeRelicAggregate(
        topic_id=topic_id,
        relic_ids=tuple(selected_ids),
        relic_names=tuple(selected_names),
        ingots=max(0, int(ingots)),
        atk_pct=round(atk_pct, 4),
        hp_pct=round(hp_pct, 4),
        def_pct=round(def_pct, 4),
        aspd_add=round(aspd_add, 2),
        res_add=round(res_add, 2),
        cost_add=round(cost_add, 2),
        respawn_add=round(respawn_add, 2),
        hp_regen_add=round(hp_regen_add, 2),
        sp_regen_add=round(sp_regen_add, 3),
        init_sp_add=round(init_sp_add, 2),
        deploy_limit_add=deploy_add,
        prof_atk_pct=tuple(sorted(p_atk.items())),
        prof_hp_pct=tuple(sorted(p_hp.items())),
        prof_def_pct=tuple(sorted(p_def.items())),
        prof_aspd_add=tuple(sorted(p_aspd.items())),
        enemy_atk_mult=round(e_atk, 4),
        enemy_def_mult=round(e_def, 4),
        enemy_hp_mult=round(e_hp, 4),
        enemy_phy_dmg_taken_mult=round(e_phy_dt, 4),
        enemy_magic_dmg_taken_mult=round(e_mag_dt, 4),
        recruit_hope_delta=tuple(sorted(rec_hope.items())),
        promote_hope_delta=tuple(sorted(upg_hope.items())),
        direct_promote_scopes=tuple(sorted(direct_e2)),
        summary_lines=tuple(lines),
    )


def apply_relic_debuffs_to_profile(profile, relics: RoguelikeRelicAggregate):
    """Apply relic enemy debuffs & deploy-limit bonuses onto a `StageProfile`."""
    if (
        abs(relics.enemy_atk_mult - 1.0) < 1e-4
        and abs(relics.enemy_def_mult - 1.0) < 1e-4
        and abs(relics.enemy_hp_mult - 1.0) < 1e-4
        and relics.deploy_limit_add == 0
    ):
        return profile
    mod = RoguelikeDifficultyMod(
        topic_id=relics.topic_id,
        grade=0,
        floor=1,
        is_emergency=False,
        all_hp_mult=relics.enemy_hp_mult,
        all_atk_mult=relics.enemy_atk_mult,
        all_def_mult=relics.enemy_def_mult,
        deploy_limit_delta=relics.deploy_limit_add,
    )
    scaled = apply_roguelike_scaling_to_profile(profile, mod)
    # Preserve the original Ascension/Emergency danger_level label!
    return scaled.model_copy(update={"danger_level": profile.danger_level})

