"""Unit tests for the end-to-end gamedata update pipeline (`src.core.update_data`)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core import update_data as ud
from src.core.config import PROJECT_ROOT
from src.core.sync import SyncResult


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _seed_fake_workspace(tmp_path: Path, *, sha: str = "a" * 40, server: str = "kr") -> tuple[Path, Path, Path]:
    lock_path = tmp_path / "gamedata.lock.json"
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"

    _write_json(
        lock_path,
        {
            "repo": "ArknightsAssets/ArknightsGamedata",
            "branch": "master",
            "server": server,
            "servers": [server],
            "commit_sha": sha,
            "committed_at": "2026-11-30T00:00:00Z",
            "files": [],
            "file_hashes": {},
        },
    )
    _write_json(
        artifacts_dir / "metadata.json",
        {"commit_sha": sha, "operator_count": 2, "loadout_count": 4, "total_dimensions": 100},
    )
    _write_json(
        artifacts_dir / "operators.json",
        [
            {"char_id": "char_002_amiya", "name": "아미야", "rarity": 5, "profession": "CASTER", "sub_profession_id": "corecaster"},
            {"char_id": "char_103_angel", "name": "엑시아", "rarity": 6, "profession": "SNIPER", "sub_profession_id": "fastshot"},
        ],
    )
    _write_json(
        artifacts_dir / "operator_names.json",
        {
            "char_002_amiya": {"kr": "아미야", "en": "Amiya", "cn": "阿米娅"},
            "char_103_angel": {"kr": "엑시아", "en": "Exusiai", "cn": "能天使"},
        },
    )
    excel = data_dir / server / "gamedata" / "excel"
    _write_json(
        excel / "stage_table.json",
        {
            "stages": {
                "main_01-01": {"levelId": "obt/main/level_main_01-01"},
                "main_01-02": {"levelId": "OBT/MAIN/LEVEL_MAIN_01-02"},
            }
        },
    )
    _write_json(
        excel / "roguelike_topic_table.json",
        {
            "details": {
                "rogue_4": {
                    "stages": {
                        "ro4_b_1": {"levelId": "obt/roguelike/ro4/level_rogue4_b-1"},
                    }
                }
            }
        },
    )
    _write_json(
        excel / "enemy_handbook_table.json",
        {"enemyData": {"enemy_1001_big": {}, "enemy_1002_small": {}}},
    )
    return lock_path, data_dir, artifacts_dir


def test_update_data_bat_exists_at_root() -> None:
    bat_path = PROJECT_ROOT / "updateData.bat"
    assert bat_path.is_file()
    text = bat_path.read_text(encoding="ascii")
    assert "src.core.update_data" in text
    assert "--no-pause" in text


def test_capture_baseline_populated_and_empty(tmp_path: Path) -> None:
    # Empty fresh directory
    empty_base = ud.capture_baseline(
        lock_path=tmp_path / "missing.lock.json",
        data_dir=tmp_path / "empty_data",
        artifacts_dir=tmp_path / "empty_artifacts",
    )
    assert empty_base.commit_sha == ""
    assert empty_base.operator_count == 0
    assert empty_base.had_prev_stage_table is False
    assert empty_base.prev_level_ids == frozenset()

    # Populated directory
    lock_path, data_dir, artifacts_dir = _seed_fake_workspace(tmp_path)
    base = ud.capture_baseline(lock_path=lock_path, data_dir=data_dir, artifacts_dir=artifacts_dir)
    assert base.commit_sha == "a" * 40
    assert base.operator_count == 2
    assert base.loadout_count == 4
    assert base.char_ids == frozenset({"char_002_amiya", "char_103_angel"})
    assert base.enemy_count == 2
    assert base.had_prev_stage_table is True
    assert base.prev_level_ids == frozenset(
        {
            "obt/main/level_main_01-01",
            "obt/main/level_main_01-02",
            "obt/roguelike/ro4/level_rogue4_b-1",
        }
    )


def test_run_update_pipeline_check_only_skips_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path, data_dir, artifacts_dir = _seed_fake_workspace(tmp_path)
    calls: list[str] = []

    monkeypatch.setattr(
        ud,
        "sync_gamedata",
        lambda **kwargs: SyncResult(
            updated=True,
            previous_sha="a" * 40,
            current_sha="b" * 40,
            downloaded_files=[],
            skipped_files=[],
        ),
    )
    monkeypatch.setattr(ud, "build_artifacts", lambda **kwargs: calls.append("build"))
    monkeypatch.setattr(ud, "build_operator_names", lambda *a, **k: calls.append("names"))
    monkeypatch.setattr(ud, "sync_unit_icons", lambda **kwargs: calls.append("icons"))
    monkeypatch.setattr(ud.subprocess, "run", lambda *a, **k: calls.append("pytest"))

    rc = ud.run_update_pipeline(
        check_only=True,
        lock_path=lock_path,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        project_root=tmp_path,
    )
    assert rc == 0
    assert calls == []


def test_run_update_pipeline_updated_runs_all_steps_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path, data_dir, artifacts_dir = _seed_fake_workspace(tmp_path, sha="a" * 40)
    old_sha = "a" * 40
    new_sha = "b" * 40
    order: list[str] = []
    synced_levels: list[str] = []

    def _fake_sync(**kwargs):
        order.append("sync")
        # Simulate new lockfile + new stage_table entry + new enemy
        _write_json(
            lock_path,
            {"repo": "ArknightsAssets/ArknightsGamedata", "branch": "master", "server": "kr", "commit_sha": new_sha},
        )
        excel = data_dir / "kr" / "gamedata" / "excel"
        _write_json(
            excel / "stage_table.json",
            {
                "stages": {
                    "main_01-01": {"levelId": "obt/main/level_main_01-01"},
                    "main_01-02": {"levelId": "obt/main/level_main_01-02"},
                    "main_01-03": {"levelId": "obt/main/level_main_01-03"},
                }
            },
        )
        _write_json(
            excel / "enemy_handbook_table.json",
            {"enemyData": {"enemy_1001_big": {}, "enemy_1002_small": {}, "enemy_1003_new": {}}},
        )
        return SyncResult(
            updated=True,
            previous_sha=old_sha,
            current_sha=new_sha,
            downloaded_files=[excel / "stage_table.json"],
            skipped_files=[],
        )

    def _fake_build(**kwargs):
        order.append("build")
        _write_json(
            artifacts_dir / "metadata.json",
            {"commit_sha": new_sha, "operator_count": 3, "loadout_count": 7, "total_dimensions": 101},
        )
        _write_json(
            artifacts_dir / "operators.json",
            [
                {"char_id": "char_002_amiya", "name": "아미야", "rarity": 5, "profession": "CASTER", "sub_profession_id": "corecaster"},
                {"char_id": "char_103_angel", "name": "엑시아", "rarity": 6, "profession": "SNIPER", "sub_profession_id": "fastshot"},
                {"char_id": "char_999_newop", "name": "신규오퍼", "rarity": 6, "profession": "WARRIOR", "sub_profession_id": "lord"},
            ],
        )
        return None, SimpleNamespace(server="kr", operator_count=3, loadout_count=7, total_dimensions=101)

    def _fake_names(out_path, **kwargs):
        order.append("names")
        _write_json(
            out_path,
            {
                "char_002_amiya": {"kr": "아미야", "en": "Amiya", "cn": "阿米娅"},
                "char_103_angel": {"kr": "엑시아", "en": "Exusiai", "cn": "能天使"},
                "char_999_newop": {"kr": "신규오퍼", "en": "NewOp", "cn": "新干员"},
                "char_888_cnonly": {"kr": "", "en": "CnOnly", "cn": "仅国服"},
            },
        )
        return 4

    def _fake_levels(server, level_ids, **kwargs):
        order.append("levels")
        synced_levels.extend(level_ids)
        return len(synced_levels), 0, []

    def _fake_icons(**kwargs):
        order.append("icons")
        return SimpleNamespace(
            total_requested=10,
            newly_downloaded=3,
            reused_count=7,
            failed_count=0,
            elapsed_sec=0.5,
        )

    def _fake_run(cmd, cwd=None):
        order.append("pytest")
        assert "-m" in cmd and "pytest" in cmd
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(ud, "sync_gamedata", _fake_sync)
    monkeypatch.setattr(ud, "build_artifacts", _fake_build)
    monkeypatch.setattr(ud, "build_operator_names", _fake_names)
    monkeypatch.setattr(ud, "sync_new_level_jsons", _fake_levels)
    monkeypatch.setattr(ud, "sync_unit_icons", _fake_icons)
    monkeypatch.setattr(ud.subprocess, "run", _fake_run)

    rc = ud.run_update_pipeline(
        lock_path=lock_path,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        project_root=tmp_path,
    )
    assert rc == 0
    assert order == ["sync", "build", "names", "levels", "icons", "pytest"]
    assert synced_levels == ["obt/main/level_main_01-03"]


def test_run_update_pipeline_skips_rebuild_when_aligned_and_propagates_pytest_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = "a" * 40
    lock_path, data_dir, artifacts_dir = _seed_fake_workspace(tmp_path, sha=sha)
    calls: list[str] = []

    monkeypatch.setattr(
        ud,
        "sync_gamedata",
        lambda **kwargs: SyncResult(
            updated=False,
            previous_sha=sha,
            current_sha=sha,
            downloaded_files=[],
            skipped_files=[],
        ),
    )
    monkeypatch.setattr(ud, "build_artifacts", lambda **kwargs: calls.append("build"))
    monkeypatch.setattr(ud, "build_operator_names", lambda *a, **k: calls.append("names"))
    monkeypatch.setattr(ud.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))

    rc = ud.run_update_pipeline(
        skip_levels=True,
        skip_icons=True,
        lock_path=lock_path,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        project_root=tmp_path,
    )
    assert rc == 1
    assert calls == []
