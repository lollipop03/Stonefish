"""Automated enemy parser auditor & simulator interpretation checker.

Scans every enemy in `enemy_database.json` + `enemy_handbook_table.json` against
`_resolve_stage_enemy_entry` to catch structural misinterpretations:
  - `ARTS_FALSE_POSITIVE`: physical enemy (`damageType` without `MAGIC`) marked `deals_arts=True`
  - `TRUE_FALSE_POSITIVE`: incoming/self true-damage phrasing leaked into `deals_true_damage=True`
  - `COUNTER_HIT_AS_MULTIHIT`: counter-based CC ("2회 공격 후, 다음 공격 시 ...") misread as `hit_count >= 2`
  - `SELF_DRAIN_AS_AURA_DPS`: self-HP-draining enemy turned into high `aura_dps` against allies
  - `NORMAL_FALSE_REVIVE`: non-resurrecting NORMAL enemy marked `has_phase_revive=True`
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.sim.stage import StageEnemyEntry, StageRepository, _resolve_stage_enemy_entry


@dataclass(frozen=True)
class EnemyAuditIssue:
    severity: str  # "error" | "warning" | "info"
    code: str
    enemy_id: str
    enemy_name: str
    level_type: str
    message: str


@dataclass(frozen=True)
class EnemyAuditReport:
    total_checked: int
    issues: tuple[EnemyAuditIssue, ...]

    @property
    def errors(self) -> list[EnemyAuditIssue]:
        return [x for x in self.issues if x.severity == "error"]

    @property
    def warnings(self) -> list[EnemyAuditIssue]:
        return [x for x in self.issues if x.severity == "warning"]


def audit_enemy_entry(
    entry: StageEnemyEntry,
    *,
    raw_damage_types: list[str] | tuple[str, ...] | None = None,
) -> list[EnemyAuditIssue]:
    """Audit one resolved `StageEnemyEntry` for known structural enemy parser bugs."""
    issues: list[EnemyAuditIssue] = []
    ab_txt = " ".join(a.text for a in entry.abilities)
    dmgs = list(raw_damage_types) if raw_damage_types is not None else list(entry.damage_types)

    def _add(sev: str, code: str, msg: str) -> None:
        issues.append(
            EnemyAuditIssue(
                severity=sev,
                code=code,
                enemy_id=entry.enemy_id,
                enemy_name=entry.name,
                level_type=entry.level_type,
                message=msg,
            )
        )

    # 1) Physical / NO_DAMAGE enemy falsely marked as Arts dealer
    if entry.deals_arts and dmgs and "MAGIC" not in dmgs:
        _add(
            "error",
            "ARTS_FALSE_POSITIVE",
            f"도감 damageType={dmgs}에 MAGIC이 없는데 deals_arts=True로 파싱됨",
        )

    # 2) Incoming / self true-damage phrasing leaked into deals_true_damage
    if entry.deals_true_damage and re.search(
        r"(?:받는\s*트루\s*(?:대미지|피해)|트루\s*(?:대미지|피해)를?\s*(?:받|100%\s*차단|\d+회\s*피격)|자신(?:은|에게)[^.。\n]{0,20}트루\s*(?:대미지|피해))",
        ab_txt,
    ):
        # Allow only if text ALSO explicitly states the enemy deals True damage to allies
        cleaned = re.sub(
            r"(?:받는\s*트루\s*(?:대미지|피해)|트루\s*(?:대미지|피해)를?\s*(?:받|100%\s*차단|\d+회\s*피격)|자신(?:은|에게)[^.。\n]{0,20}트루\s*(?:대미지|피해))",
            "",
            ab_txt,
        )
        if not re.search(
            r"(?:공격으로|공격\s*시|경로상의\s*모든\s*아군[^.。\n]{0,16}|목표에|주변(?:의)?\s*아군[^.。\n]{0,16}|아군\s*유닛(?:에게|에)[^.。\n]{0,20})트루\s*(?:대미지|피해)",
            cleaned,
        ):
            _add(
                "error",
                "TRUE_FALSE_POSITIVE",
                "피격/자해/차단 트루 대미지 문구가 deals_true_damage=True로 오인됨",
            )

    # 3) Counter-based CC ("2회 공격 후, 다음 공격 시 ...") misread as multi-hit basic attack
    if entry.hit_count >= 2:
        cleaned_hit = re.sub(r"[2-4]회\s*공격\s*(?:후|할\s*때마다|마다)", "", ab_txt)
        has_real_multi = any(
            k in cleaned_hit
            for k in (
                "2연타", "3연타", "4연타",
                "2연 공격", "3연 공격", "4연 공격",
                "연속 2회 공격", "연속 3회 공격", "연속 4회 공격",
                "두 번 공격",
            )
        )
        if not has_real_multi:
            _add(
                "error",
                "COUNTER_HIT_AS_MULTIHIT",
                f"카운터형 기믹이 평타 {entry.hit_count}연타(hit_count={entry.hit_count})로 오인됨",
            )

    # 4) Self-HP-draining enemy turned into massive ally-damaging AoE aura
    if entry.aura_dps >= 200.0 and any(k in ab_txt for k in ("지속적으로 HP 감소", "HP를 잃", "체력을 잃")):
        if not any(k in ab_txt for k in ("주변 아군", "주변의 아군", "주위 아군", "범위 내 아군")):
            _add(
                "error",
                "SELF_DRAIN_AS_AURA_DPS",
                f"자해 HP 감소가 아군 광역 오라(aura_dps={entry.aura_dps:g}/s)로 오인됨",
            )

    # 5) NORMAL enemy falsely marked as 2-phase boss revive without resurrection text
    if entry.has_phase_revive and entry.level_type == "NORMAL":
        if not any(k in ab_txt for k in ("부활", "HP가 0이 되면", "두 번째 형태", "2단계", "섬멸 모드")):
            _add(
                "error",
                "NORMAL_FALSE_REVIVE",
                "부활 설명 없는 일반 적이 has_phase_revive=True로 파싱됨",
            )

    return issues


def audit_all_enemies(repo: StageRepository | None = None) -> EnemyAuditReport:
    """Audit all entries in `enemy_database.json` + `enemy_handbook_table.json`."""
    st_repo = repo or StageRepository()
    if not getattr(st_repo, "_enemy_db", None):
        st_repo.load_stage("1-7")
    edb: dict[str, Any] = st_repo._enemy_db
    hb_raw: dict[str, Any] = st_repo._enemy_handbook
    hb_en = hb_raw.get("enemyData") or {}
    hb_races = hb_raw.get("raceData") or {}

    issues: list[EnemyAuditIssue] = []
    checked = 0
    for eid, levels in edb.items():
        if not levels:
            continue
        checked += 1
        entry = _resolve_stage_enemy_entry(eid, 1, 0, None, edb, hb_en, hb_races)
        raw_dmgs = hb_en.get(eid, {}).get("damageType") or []
        issues.extend(audit_enemy_entry(entry, raw_damage_types=raw_dmgs))
    return EnemyAuditReport(total_checked=checked, issues=tuple(issues))
