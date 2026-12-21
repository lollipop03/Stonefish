"""Per-stage investment policy: `dangerLevel` -> `(phase, level)` -> `UserRoster`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.level_policy import (
    EQUIP_LEVEL,
    FAVOR_PERCENT,
    effective_skill_level,
    parse_danger_level,
    recommendation_for_stage,
    roster_for_level,
    stage_level_id,
    stage_level_provenance,
    stage_recommendations,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("LV.20", (0, 20)),
        ("LV.1", (0, 1)),
        ("1차 정예화 Lv.40", (1, 40)),
        ("1차정예화 Lv.55", (1, 55)),
        ("2차 정예화 Lv.10", (2, 10)),
        ("2차  정예화  Lv.90", (2, 90)),
        ("  LV.30  ", (0, 30)),
        ("-", None),
        ("", None),
        ("   ", None),
        (None, None),
        (20, None),
        (["LV.20"], None),
        ("LV.20 (권장)", None),
    ],
)
def test_parse_danger_level(raw: object, expected: tuple[int, int] | None) -> None:
    assert parse_danger_level(raw) == expected


@pytest.mark.parametrize(("phase", "level"), [(0, 7), (1, 7), (2, 10), (3, 10)])
def test_skill_level_follows_promotion(phase: int, level: int) -> None:
    assert effective_skill_level(phase) == level


def _write_table(tmp_path: Path) -> Path:
    table = {
        "stages": {
            "s_direct": {"code": "9-7", "levelId": "main_09-07", "difficulty": "NORMAL", "dangerLevel": "1차 정예화 Lv.40"},
            "s_direct_hard": {"code": "9-7", "levelId": "main_09-07#f#", "difficulty": "HARD", "dangerLevel": "2차 정예화 Lv.10"},
            "s_sibling": {"code": "9-8", "levelId": "main_09-08", "difficulty": "NORMAL", "dangerLevel": "-"},
            "s_sibling_hard": {"code": "9-8", "levelId": "main_09-08#f#", "difficulty": "HARD", "dangerLevel": "LV.35"},
            "s_group": {"code": "9-9", "levelId": "main_09-09", "difficulty": "NORMAL", "dangerLevel": ""},
            "s_other": {"code": "OF-1", "levelId": "act1_01", "difficulty": "NORMAL", "dangerLevel": "LV.1"},
            "s_orphan": {"code": "XX-1", "levelId": "actx_01", "difficulty": "NORMAL"},
        }
    }
    path = tmp_path / "stage_table.json"
    path.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    return path


def test_stage_recommendations_resolution_order(tmp_path: Path) -> None:
    path = _write_table(tmp_path)
    recs = stage_recommendations(path)
    assert recs["9-7"] == (1, 40)  # NORMAL wins over HARD
    assert recs["9-8"] == (0, 35)  # sibling difficulty
    assert recs["9-9"] == (1, 40)  # chapter median of (1,40) and (0,35) -> upper median
    assert recs["OF-1"] == (0, 1)
    # Global median of the populated set {(1,40), (0,35), (0,1)} -> phases [0,0,1], levels [1,35,40]
    assert recs["XX-1"] == (0, 35)
    # Without resolution, unresolved codes stay None.
    raw = stage_recommendations(path, resolve_missing=False)
    assert raw["9-9"] is None and raw["XX-1"] is None and raw["9-7"] == (1, 40)


def test_stage_level_provenance_labels(tmp_path: Path) -> None:
    prov = stage_level_provenance(_write_table(tmp_path))
    assert prov["9-7"] == "direct"
    assert prov["9-8"] == "sibling"
    assert prov["9-9"] == "group-median"
    assert prov["XX-1"] == "global-median"


def test_stage_level_id_prefers_normal(tmp_path: Path) -> None:
    path = _write_table(tmp_path)
    assert stage_level_id("9-7", path) == "main_09-07"
    assert stage_level_id("missing", path) is None


def test_recommendation_for_stage_prefers_the_profile(tmp_path: Path) -> None:
    path = _write_table(tmp_path)
    stage = SimpleNamespace(danger_level="2차 정예화 Lv.10", code="9-7")
    assert recommendation_for_stage(stage, path) == (2, 10)
    # Falls back to the table when the profile carries no parseable string.
    unresolved = SimpleNamespace(danger_level="-", code="9-8")
    assert recommendation_for_stage(unresolved, path) == (0, 35)
    assert recommendation_for_stage(SimpleNamespace(danger_level=None, code=""), path) is None


def test_roster_for_level_builds_entries_and_respects_scale() -> None:
    roster = roster_for_level(["char_a", "char_b"], (1, 40))
    assert roster.restrict_to_owned is False
    assert roster.default_max_level is False
    assert set(roster.entries) == {"char_a", "char_b"}
    entry = roster.entries["char_a"]
    assert (entry.owned, entry.phase, entry.level) == (True, 1, 40)
    assert entry.skill_level == 7
    assert entry.favor_percent == FAVOR_PERCENT
    assert entry.equip_level == EQUIP_LEVEL
    # E2 unlocks M3 (skill level 10).
    assert roster_for_level(["char_a"], (2, 60)).entries["char_a"].skill_level == 10
    # `scale` stretches the level but never below 1.
    assert roster_for_level(["char_a"], (0, 20), scale=1.5).entries["char_a"].level == 30
    assert roster_for_level(["char_a"], (0, 1), scale=0.1).entries["char_a"].level == 1


def test_roster_for_level_without_recommendation_is_unconstrained() -> None:
    roster = roster_for_level(["char_a"], None)
    assert roster.entries == {}
    assert roster.default_max_level is False
