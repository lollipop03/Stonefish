"""Tests for per-contributor sharded clear-record storage, SHA-256 bundles, anomaly audit & rollback."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.ml.clear_records import (
    ClearRecord,
    ClearRecordStore,
    ClearSquadMember,
    sanitize_contributor_id,
)
from src.core.config import ARTIFACTS_DIR
from src.operators.loadout import LoadoutSimilarityEngine
from src.ml.squad_transformer import SimplexModelManager, is_record_physics_outlier
from src.sim.stage import StageRepository


def _make_record(
    *,
    stage_id: str = "main_01-07",
    stage_code: str = "1-7",
    char_id: str = "char_172_svrash",
    skill_slot: int = 3,
    phase: int = 2,
    level: int = 90,
    cleared: bool = True,
    stars: int = 3,
    contributor_id: str = "local",
    contributor_name: str = "",
) -> ClearRecord:
    return ClearRecord(
        stage_id=stage_id,
        stage_code=stage_code,
        squad=[
            ClearSquadMember(
                char_id=char_id,
                skill_slot=skill_slot,
                phase=phase,
                level=level,
            )
        ],
        cleared=cleared,
        stars=stars if cleared else 0,
        contributor_id=contributor_id,
        contributor_name=contributor_name,
    )


def test_sharded_per_contributor_files_and_legacy_auto_migration(tmp_path: Path) -> None:
    # 1) Seed a legacy monolithic `clear_records.jsonl` and verify automatic migration into `contributors/`
    legacy = tmp_path / "clear_records.jsonl"
    legacy_rec = _make_record(stage_id="main_01-07", stage_code="1-7", contributor_id="local")
    legacy.write_text(legacy_rec.model_dump_json() + "\n", encoding="utf-8")

    store = ClearRecordStore(tmp_path)
    loaded = store.load_all()
    assert len(loaded) == 1
    assert not legacy.exists()
    assert (tmp_path / "clear_records.jsonl.migrated.bak").exists()
    assert "is_core" not in loaded[0].squad[0].model_dump()

    # Legacy payloads containing deprecated `is_core` must still deserialize cleanly
    legacy_member = ClearSquadMember.model_validate(
        {"char_id": "char_103_angel", "skill_slot": 3, "phase": 2, "level": 60, "is_core": True}
    )
    assert legacy_member.char_id == "char_103_angel"
    assert "is_core" not in legacy_member.model_dump()
    local_cid = store.get_local_profile().contributor_id
    assert (tmp_path / "contributors" / f"{local_cid}.jsonl").exists()

    # 2) Separate contributors write to completely separate shard files (zero single-file coupling)
    store.add(_make_record(stage_code="7-18", stage_id="main_07-16", contributor_id="alice", contributor_name="Alice"))
    store.add(_make_record(stage_code="3-8", stage_id="main_03-08", contributor_id="bob", contributor_name="Bob"))

    assert (tmp_path / "contributors" / "alice.jsonl").exists()
    assert (tmp_path / "contributors" / "bob.jsonl").exists()
    assert len(store.load_all(contributor_id="alice")) == 1
    assert len(store.load_all(contributor_id="bob")) == 1

    # 3) Path traversal attempts are sanitized cleanly
    safe = sanitize_contributor_id("../../etc/passwd")
    assert "/" not in safe and "\\" not in safe and ".." not in safe


def test_bundle_export_import_integrity_dedup_and_rollback(tmp_path: Path) -> None:
    # Device A (Alice) records clears and exports a SHA-256 verified bundle
    store_a = ClearRecordStore(tmp_path / "device_a")
    store_a.set_local_profile(display_name="닥터 앨리스", contributor_id="doc_alice")
    store_a.add(_make_record(stage_code="1-7", stage_id="main_01-07"))
    store_a.add(_make_record(stage_code="3-8", stage_id="main_03-08"))

    bundle_path = tmp_path / "alice_bundle.json"
    bundle = store_a.export_bundle(bundle_path)
    assert bundle.record_count == 2
    assert bundle.contributor_id == "doc_alice"
    assert bundle.verify_integrity() is True

    # Device B (Maintainer) imports Alice's bundle cleanly into an isolated shard
    store_b = ClearRecordStore(tmp_path / "device_b")
    rep1 = store_b.import_bundle(bundle_path)
    assert rep1.integrity_verified is True
    assert rep1.imported_count == 2
    assert rep1.skipped_duplicates == 0
    assert (tmp_path / "device_b" / "contributors" / "doc_alice.jsonl").exists()

    # Re-importing the exact same bundle skips all duplicates cleanly
    rep_dup = store_b.import_bundle(bundle_path)
    assert rep_dup.imported_count == 0
    assert rep_dup.skipped_duplicates == 2

    # Tampering with bundle content breaks SHA-256 integrity check and is rejected!
    tampered = json.loads(bundle_path.read_text(encoding="utf-8"))
    tampered["records"][0]["stars"] = 1
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        store_b.import_bundle(tampered_path)

    # Batch rollback removes every record introduced by rep1.batch_id
    removed = store_b.rollback_import_batch(rep1.batch_id)
    assert removed == 2
    assert len(store_b.load_all()) == 0


def test_contributor_quarantine_block_purge_and_clean_model_rollback(tmp_path: Path) -> None:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    st_17 = repo.load_stage("1-7")
    st_718 = repo.load_stage("7-18")
    lo_map = {lo.loadout_id: lo for lo in engine.bundle.loadouts}

    store = ClearRecordStore(tmp_path / "records")
    # Trusted contributor logs realistic 1-7 clear
    store.add(
        _make_record(
            stage_id=st_17.stage_id,
            stage_code="1-7",
            char_id="char_172_svrash",
            skill_slot=3,
            phase=2,
            level=90,
            cleared=True,
            contributor_id="trusted_doc",
            contributor_name="신뢰 닥터",
        )
    )
    # Suspicious contributor submits contradictory & physics-impossible E0 Lv.1 1-op 7-18 clear!
    bad_rec_1 = _make_record(
        stage_id=st_718.stage_id,
        stage_code="7-18",
        char_id="char_123_fang",
        skill_slot=1,
        phase=0,
        level=1,
        cleared=True,
        contributor_id="troll_user",
        contributor_name="의심 유저",
    )
    bad_rec_2 = _make_record(
        stage_id=st_718.stage_id,
        stage_code="7-18",
        char_id="char_123_fang",
        skill_slot=1,
        phase=0,
        level=1,
        cleared=False,
        contributor_id="troll_user",
        contributor_name="의심 유저",
    )
    store.add(bad_rec_1)
    store.add(bad_rec_2)

    # 1) Physics outlier & self-contradiction audit flags troll_user immediately!
    assert is_record_physics_outlier(bad_rec_1, st_718, lo_map) is True
    stage_lookup = {st_17.stage_id: st_17, st_718.stage_id: st_718}
    contribs = {
        c.contributor_id: c
        for c in store.list_contributors(
            outlier_checker=lambda r: is_record_physics_outlier(r, stage_lookup[r.stage_id], lo_map)
        )
    }
    assert contribs["troll_user"].self_contradictions == 1
    assert contribs["troll_user"].physics_outliers >= 1
    assert contribs["troll_user"].suspect_label in ("검토 권장", "의심 높음")
    assert contribs["trusted_doc"].suspect_label == "정상"

    # 2) Train with all records (3), then QUARANTINE troll_user -> clean rollback retrain uses ONLY trusted_doc (1)!
    mm = SimplexModelManager(model_path=tmp_path / "model.pt")
    recs_before, w_before = store.load_for_training()
    assert len(recs_before) == 3
    sum_before = mm.train_from_records(recs_before, stage_lookup, lo_map, contributor_weights=w_before, epochs=12)
    assert sum_before.real_record_count == 3

    store.quarantine_contributor("troll_user", reason="비현실적 클리어 및 자기모순")
    recs_after, w_after = store.load_for_training()
    assert len(recs_after) == 1
    assert all(r.contributor_id == "trusted_doc" for r in recs_after)
    sum_after = mm.train_from_records(recs_after, stage_lookup, lo_map, contributor_weights=w_after, epochs=12)
    assert sum_after.real_record_count == 1
    # Shard is still preserved on disk for reversible restore!
    assert (tmp_path / "records" / "contributors" / "troll_user.jsonl").exists()

    # 3) Export troll_user's bundle, then BLOCK + PURGE -> shard deleted & re-import automatically rejected!
    troll_bundle = tmp_path / "troll_bundle.json"
    store.export_bundle(troll_bundle, contributor_id="troll_user")
    purged = store.block_and_purge_contributor("troll_user", purge_shard=True)
    assert purged == 2
    assert not (tmp_path / "records" / "contributors" / "troll_user.jsonl").exists()

    rep_blocked = store.import_bundle(troll_bundle)
    assert rep_blocked.imported_count == 0
    assert rep_blocked.rejected_blocked == 2
