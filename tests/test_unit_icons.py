"""Tests for in-game unit icon fetching/caching and 3D map viewer icon vs text-fallback rendering."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.ml.active_learner import RecommendedSquadMember, recommend_tile_placements
from src.sim.battle_sim import simulate_stage_battle
from src.core.config import ARTIFACTS_DIR
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository
from src.core.unit_icons import (
    UnitIconCache,
    build_icon_candidate_urls,
    collect_known_unit_icon_ids,
    sanitize_icon_id,
    sync_unit_icons,
)


def test_unit_icon_url_resolution_and_sanitization(tmp_path: Path) -> None:
    assert sanitize_icon_id("char_002_amiya") == "char_002_amiya"
    assert sanitize_icon_id("enemy_1007_slime_2") == "enemy_1007_slime_2"
    assert sanitize_icon_id("../secret") == ""
    assert sanitize_icon_id("a/b") == ""

    ally_urls = build_icon_candidate_urls("char_002_amiya", "ally")
    assert ally_urls == [
        "https://raw.githubusercontent.com/yuanyan3060/ArknightsGameResource/main/avatar/char_002_amiya.png"
    ]

    enemy_urls = build_icon_candidate_urls("enemy_1007_slime_2", "enemy")
    assert enemy_urls[0].endswith("/enemy/enemy_1007_slime_2.png")
    assert enemy_urls[1].endswith("/enemy/enemy_1007_slime.png")
    assert enemy_urls[2].endswith("/avatar/enemy_1007_slime_2.png")

    # Offline cache returns None for missing icon and returns exact path once cached locally
    cache = UnitIconCache(
        avatar_dir=tmp_path / "avatars",
        enemy_dir=tmp_path / "enemies",
        allow_network=False,
    )
    assert cache.get_cached_path("char_002_amiya", "ally") is None
    assert cache.get_cached_path("enemy_1007_slime", "enemy") is None

    fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    p_ally = cache.cache_path_for("char_002_amiya", "ally")
    assert p_ally is not None
    p_ally.parent.mkdir(parents=True, exist_ok=True)
    p_ally.write_bytes(fake_png)
    assert cache.get_cached_path("char_002_amiya", "ally") == p_ally

    # sync_unit_icons reuses already-cached files without network requests
    summary = sync_unit_icons(
        [("char_002_amiya", "ally")],
        avatar_dir=tmp_path / "avatars",
        enemy_dir=tmp_path / "enemies",
        workers=2,
    )
    assert summary.total_requested == 1
    assert summary.reused_count == 1
    assert summary.newly_downloaded == 0
    assert summary.failed_count == 0

    known_allies = collect_known_unit_icon_ids(include_allies=True, include_enemies=False)
    assert any(i == "char_002_amiya" and k == "ally" for i, k in known_allies)


def test_sim_frames_carry_ally_and_enemy_icon_ids() -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st = repo.load_stage("1-7")
    lvl = repo.load_level_json_for_stage("1-7")

    _, lo_exu = engine.resolve_loadout("엑시아", skill_slot=3)
    _, lo_saria = engine.resolve_loadout("사리아", skill_slot=2)
    members = [
        RecommendedSquadMember(
            loadout=lo_saria, phase=2, level=90, spec_cost=8.0,
            primary_gate_idx=0, primary_gate_name="저지", synergy_scale=1.0, role_tag="탱커",
        ),
        RecommendedSquadMember(
            loadout=lo_exu, phase=2, level=90, spec_cost=8.0,
            primary_gate_idx=0, primary_gate_name="화력", synergy_scale=1.0, role_tag="대공/원딜",
        ),
    ]
    pl = recommend_tile_placements(st, members)
    res = simulate_stage_battle(st, pl, level_json=lvl, respect_input_order=True)

    ally_ids = {a.icon_id for fr in res.frames for a in fr.allies if a.icon_id}
    enemy_ids = {e.enemy_id for fr in res.frames for e in fr.enemies if e.enemy_id}
    assert lo_saria.operator.char_id in ally_ids
    assert lo_exu.operator.char_id in ally_ids
    assert len(enemy_ids) >= 1
    assert all(eid.startswith("enemy_") for eid in enemy_ids)
