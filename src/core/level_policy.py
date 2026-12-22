"""Per-stage operator investment policy derived from the map's own recommendation.

Owner decision (2026-12): grant exactly the promotion/level the map itself chooses in
`stage_table.json` -> `dangerLevel`, and never max an operator out. Operators are placed
at the map's recommended promotion/level, capped by each operator's own phase table
(`UserRoster.effective_phase_level` already clamps safely).

Investment profile (owner decision E, updated 2026-12-17):
    skill_level = 7 (or 10 / M3 when dangerLevel >= E2), no modules (equip_level = 0), favor = 100.

`dangerLevel` is a localized string in the KR bundle:
    "LV.20"               -> (phase 0, level 20)
    "1차 정예화 Lv.40"     -> (phase 1, level 40)
    "2차 정예화 Lv.10"     -> (phase 2, level 10)
    "-" / "" / None       -> no recommendation (treated as unconstrained -> caller decides)

Port note: ported from the fork model lab (`lollipop03/Stonefish`, `main@5470581`, tag
`lab-2026-12-21`, originally `src/level_policy.py`); only the roster import and the default
stage-table path changed to this package layout. `StageProfile.danger_level` already carries the
raw string, so `recommendation_for_stage()` avoids re-reading the table when it is available.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

from src.core.config import DATA_DIR
from src.core.roster import RosterEntry, UserRoster

SKILL_LEVEL = 7
SKILL_LEVEL_E2 = 10
EQUIP_ID = ""
EQUIP_LEVEL = 0
FAVOR_PERCENT = 100
POTENTIAL_RANK = 0


def effective_skill_level(phase: int) -> int:
    """Return skill level for recommended promotion (`M3=10` when `phase >= E2`, else `SL7=7`)."""
    return SKILL_LEVEL_E2 if int(phase) >= 2 else SKILL_LEVEL

E0_PATTERN = re.compile(r"^LV\.(\d+)$")
E1_PATTERN = re.compile(r"^1차\s*정예화\s*Lv\.(\d+)$")
E2_PATTERN = re.compile(r"^2차\s*정예화\s*Lv\.(\d+)$")

DEFAULT_STAGE_TABLE = DATA_DIR / "kr" / "gamedata" / "excel" / "stage_table.json"


def parse_danger_level(raw: object) -> tuple[int, int] | None:
    """Parse a `dangerLevel` string into `(phase, level)`, or None when unconstrained."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text == "-":
        return None
    for pattern, phase in ((E0_PATTERN, 0), (E1_PATTERN, 1), (E2_PATTERN, 2)):
        match = pattern.match(text)
        if match:
            return (phase, int(match.group(1)))
    return None


def load_stage_table(path: Path | str = DEFAULT_STAGE_TABLE) -> dict[str, object]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle).get("stages", {})


def _prefer_normal(entries: list[dict]) -> dict | None:
    for entry in entries:
        if entry.get("difficulty") == "NORMAL":
            return entry
    return entries[0] if entries else None


CHAPTER_PATTERN = re.compile(r"^(R?\d+)-(?:EX-)?\d+$")
SERIES_PATTERN = re.compile(r"^([A-Za-z]+)-?")


def _code_group(code: str) -> str:
    """Chapter key for main-story codes ("9-7" -> "9", "R8-4" -> "R8"), else the series prefix."""
    match = CHAPTER_PATTERN.match(code)
    if match:
        return match.group(1)
    series = SERIES_PATTERN.match(code)
    return series.group(1) if series else code


def _median_pair(pairs: list[tuple[int, int]]) -> tuple[int, int]:
    phases = sorted(p for p, _ in pairs)
    levels = sorted(lv for _, lv in pairs)
    return (phases[len(phases) // 2], levels[len(levels) // 2])


def stage_recommendations(
    path: Path | str = DEFAULT_STAGE_TABLE,
    *,
    resolve_missing: bool = True,
) -> dict[str, tuple[int, int] | None]:
    """Map stage `code` -> `(phase, level)` recommendation.

    Resolution order (owner decision 1 = "a,b"):
      (a) the NORMAL entry's own `dangerLevel`;
      (a) then a sibling difficulty entry of the same code;
      (b) then the chapter/series median of stages that do have a level;
          widening to the global median if the group is empty too.
    """
    by_code: dict[str, list[dict]] = {}
    for entry in load_stage_table(path).values():
        if not isinstance(entry, dict):
            continue
        by_code.setdefault(str(entry.get("code", "")), []).append(entry)

    out: dict[str, tuple[int, int] | None] = {}
    for code, entries in by_code.items():
        chosen = _prefer_normal(entries)
        rec = parse_danger_level(chosen.get("dangerLevel")) if chosen else None
        if rec is None:
            for entry in entries:
                rec = parse_danger_level(entry.get("dangerLevel"))
                if rec is not None:
                    break
        out[code] = rec

    if resolve_missing:
        groups: dict[str, list[tuple[int, int]]] = {}
        for code, rec in out.items():
            if rec is not None:
                groups.setdefault(_code_group(code), []).append(rec)
        populated = [r for r in out.values() if r is not None]
        global_median = _median_pair(populated) if populated else (0, 40)
        for code, rec in list(out.items()):
            if rec is not None:
                continue
            group = groups.get(_code_group(code))
            out[code] = _median_pair(group) if group else global_median
    return out


def stage_level_provenance(path: Path | str = DEFAULT_STAGE_TABLE) -> dict[str, str]:
    """Where each resolved level came from: direct, sibling, group-median, or global-median."""
    by_code: dict[str, list[dict]] = {}
    for entry in load_stage_table(path).values():
        if not isinstance(entry, dict):
            continue
        by_code.setdefault(str(entry.get("code", "")), []).append(entry)
    direct: dict[str, tuple[int, int]] = {}
    provenance: dict[str, str] = {}
    for code, entries in by_code.items():
        chosen = _prefer_normal(entries)
        rec = parse_danger_level(chosen.get("dangerLevel")) if chosen else None
        if rec is not None:
            direct[code] = rec
            provenance[code] = "direct"
            continue
        for entry in entries:
            rec = parse_danger_level(entry.get("dangerLevel"))
            if rec is not None:
                direct[code] = rec
                provenance[code] = "sibling"
                break
    groups: dict[str, list[tuple[int, int]]] = {}
    for code, rec in direct.items():
        groups.setdefault(_code_group(code), []).append(rec)
    for code in by_code:
        if code in direct:
            continue
        provenance[code] = "group-median" if groups.get(_code_group(code)) else "global-median"
    return provenance


def stage_level_id(code: str, path: Path | str = DEFAULT_STAGE_TABLE) -> str | None:
    """Resolve stage `code` -> `levelId` (NORMAL difficulty preferred)."""
    by_code: dict[str, list[dict]] = {}
    for entry in load_stage_table(path).values():
        if not isinstance(entry, dict):
            continue
        by_code.setdefault(str(entry.get("code", "")), []).append(entry)
    chosen = _prefer_normal(by_code.get(code, []))
    return str(chosen.get("levelId")) if chosen else None


def recommendation_for_stage(stage: object, path: Path | str = DEFAULT_STAGE_TABLE) -> tuple[int, int] | None:
    """Resolve a `(phase, level)` recommendation for a loaded stage profile.

    Uses `stage.danger_level` when the profile already carries the raw string, otherwise falls back
    to `stage_recommendations()` on the stage table (sibling -> group median -> global median).
    """
    raw = getattr(stage, "danger_level", None)
    parsed = parse_danger_level(raw)
    if parsed is not None:
        return parsed
    code = str(getattr(stage, "code", "") or "")
    if not code:
        return None
    return stage_recommendations(path).get(code)


def roster_for_level(
    char_ids: Iterable[str],
    recommendation: tuple[int, int] | None,
    scale: float = 1.0,
) -> UserRoster:
    """Build a roster placing every operator at the map's recommended promotion/level.

    With no recommendation the roster is returned without entries, which leaves each
    operator at the profile default (callers should treat such maps as unconstrained).
    """
    if recommendation is None:
        return UserRoster(restrict_to_owned=False, default_max_level=False, entries={})
    phase, level = recommendation
    if scale != 1.0:
        level = max(1, int(round(level * float(scale))))
    entries = {
        str(char_id): RosterEntry(
            char_id=str(char_id),
            owned=True,
            phase=int(phase),
            level=int(level),
            favor_percent=FAVOR_PERCENT,
            skill_level=effective_skill_level(int(phase)),
            potential_rank=POTENTIAL_RANK,
            equip_id=EQUIP_ID,
            equip_level=EQUIP_LEVEL,
        )
        for char_id in char_ids
    }
    return UserRoster(restrict_to_owned=False, default_max_level=False, entries=entries)
