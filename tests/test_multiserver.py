"""Tests for multi-server sync/switching, CN/EN parser patterns, and enhanced copilot parsing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ml.copilot import parse_copilot
from src.core.operator_names import OperatorNameIndex
from src.core.parser import parse_skill_modifiers
from src.sim.stage import StageRepository
from src.core.sync import (
    get_configured_servers,
    list_cached_servers,
    load_lock,
    rewrite_files_for_server,
    switch_server,
)


def _make_fake_cached_server(data_dir: Path, server: str) -> None:
    for rel in rewrite_files_for_server(server):
        p = data_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")


def test_switch_server_preserves_other_servers_and_hashes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    lock_path = tmp_path / "gamedata.lock.json"
    _make_fake_cached_server(data_dir, "kr")
    _make_fake_cached_server(data_dir, "cn")

    kr_files = rewrite_files_for_server("kr")
    lock_path.write_text(
        json.dumps(
            {
                "repo": "ArknightsAssets/ArknightsGamedata",
                "branch": "master",
                "server": "kr",
                "commit_sha": "a" * 40,
                "files": kr_files,
                "file_hashes": {f: "0" * 64 for f in kr_files},
            }
        ),
        encoding="utf-8",
    )

    assert set(list_cached_servers(data_dir)) == {"kr", "cn"}

    res = switch_server("cn", lock_path=lock_path, data_dir=data_dir, sync_if_missing=False)
    assert res.downloaded_files == []
    updated = load_lock(lock_path)
    assert updated["server"] == "cn"
    assert get_configured_servers(updated) == ["kr", "cn"]
    assert all(f in updated["files"] for f in kr_files)
    assert all(f in updated["files"] for f in rewrite_files_for_server("cn"))
    assert all(f in updated["file_hashes"] for f in kr_files)


def test_cn_and_en_skill_modifier_parsing() -> None:
    m_cn = parse_skill_modifiers(
        "攻击变为3连击，造成法术伤害，范围内所有敌人受到攻击力{atk_scale:0%}的法术伤害",
        "攻击变为3连击，造成法术伤害，范围内所有敌人受到攻击力150%的法术伤害",
        {"atk_scale": 1.5},
    )
    assert m_cn.hit_count == 3
    assert m_cn.damage_type_override == "ARTS"
    assert m_cn.aoe_all_in_range is True

    m_debuff = parse_skill_modifiers(
        "使范围内敌人的防御力{def:0%}",
        "使范围内敌人的防御力-50%",
        {"def": -0.5},
    )
    assert m_debuff.enemy_def_shred_pct == pytest.approx(0.5)
    assert m_debuff.def_pct == 0.0

    m_en = parse_skill_modifiers(
        "Stops attacking and heals allies within range",
        "Stops attacking and heals allies within range",
        {},
    )
    assert m_en.damage_type_override == "HEAL"
    assert m_en.stops_attacking is False


def test_copilot_difficulty_and_non_playable_unit_handling(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    lock_path = tmp_path / "gamedata.lock.json"
    excel_dir = data_dir / "cn" / "gamedata" / "excel"
    excel_dir.mkdir(parents=True, exist_ok=True)
    (excel_dir / "stage_table.json").write_text(
        json.dumps(
            {
                "stages": {
                    "main_01-07": {
                        "stageId": "main_01-07",
                        "code": "1-7",
                        "name": "暴君",
                        "stageType": "MAIN",
                        "levelId": "obt/main/level_main_01-07",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    lock_path.write_text(
        json.dumps(
            {
                "repo": "ArknightsAssets/ArknightsGamedata",
                "branch": "master",
                "server": "cn",
                "servers": ["cn"],
                "commit_sha": "b" * 40,
                "files": [],
                "file_hashes": {},
            }
        ),
        encoding="utf-8",
    )

    names = OperatorNameIndex(
        {
            "char_103_angel": {"kr": "엑시아", "en": "Exusiai", "cn": "能天使"},
            "char_172_svrash": {"kr": "실버애쉬", "en": "SilverAsh", "cn": "银灰"},
        }
    )
    repo = StageRepository(data_dir=data_dir, lock_file=lock_path, server="cn")

    # Challenge mode via difficulty=2 + TOKEN deploy ignored
    rec = parse_copilot(
        {
            "stage_name": "main_01-07",
            "difficulty": 2,
            "opers": [{"name": "能天使", "skill": 3}],
            "actions": [
                {"type": "Deploy", "name": "能天使", "location": [2, 3], "direction": "Right"},
                {"type": "Deploy", "name": "机械师", "location": [1, 1], "direction": "Up"},
            ],
            "doc": {"title": "1-7 hard"},
        },
        names=names,
        stage_repo=repo,
        non_playable_names={"机械师"},
        verify_tiles=False,
    )
    assert rec.challenge_mode is True
    assert len(rec.placements) == 1
    assert rec.placements[0].char_id == "char_103_angel"

    # Story easy mode skipped when skip_story_mode=True
    with pytest.raises(ValueError, match="스토리"):
        parse_copilot(
            {
                "stage_name": "main_01-07",
                "opers": [{"name": "银灰", "skill": 3}],
                "actions": [],
            },
            names=names,
            stage_repo=repo,
            source_path="Ch1/1-7（简单）/1.json",
            skip_story_mode=True,
            verify_tiles=False,
        )


def test_fetch_latest_commit_falls_back_to_atom_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.core import sync as sync_mod

    sha = "e8da5de2b4534c13faa4f69a8785fc62ad2dfda9"
    ts = "2026-12-27T07:59:18Z"
    atom_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Recent Commits</title>
  <entry>
    <id>tag:github.com,2008:Grit::Commit/{sha}</id>
    <link type="text/html" rel="alternate" href="https://github.com/ArknightsAssets/ArknightsGamedata/commit/{sha}"/>
    <updated>{ts}</updated>
    <title>Arknights update</title>
  </entry>
</feed>"""

    calls: list[str] = []

    class _FakeResp:
        def __init__(self, status_code: int, text: str = "") -> None:
            self.status_code = status_code
            self.text = text

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                import requests

                raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

        def json(self) -> dict:
            raise AssertionError("Should not parse JSON on 429")

    def _fake_get(url: str, headers=None, timeout=None):
        calls.append(url)
        if "api.github.com" in url:
            return _FakeResp(429)
        if url.endswith(".atom"):
            return _FakeResp(200, atom_xml)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(sync_mod.requests, "get", _fake_get)
    got_sha, got_ts = sync_mod.fetch_latest_commit("ArknightsAssets/ArknightsGamedata", "master")
    assert got_sha == sha
    assert got_ts == ts
    assert len(calls) == 2
    assert calls[0].startswith("https://api.github.com/")
    assert calls[1].endswith("/commits/master.atom")
