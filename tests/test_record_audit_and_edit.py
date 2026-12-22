"""Tests for individual training record audit (contradictions, counterexamples, outliers) and edit/delete UI."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.ml.clear_records import ClearRecord, ClearRecordStore, ClearSquadMember


def _mk_rec(
    rid: str,
    stage_id: str,
    stage_code: str,
    squad: list[tuple[str, int, int, int]],
    *,
    cleared: bool,
    stars: int | None = None,
) -> ClearRecord:
    return ClearRecord(
        record_id=rid,
        stage_id=stage_id,
        stage_code=stage_code,
        squad=[
            ClearSquadMember(char_id=cid, skill_slot=sk, phase=ph, level=lv)
            for cid, sk, ph, lv in squad
        ],
        cleared=cleared,
        stars=(3 if cleared else 0) if stars is None else stars,
    )


def test_clear_record_store_get_update_and_counterexample_audit(tmp_path: Path) -> None:
    store = ClearRecordStore(tmp_path / "clears.jsonl")

    # 1) Subset/dominance counterexample: 1-op clears 1-7, yet 2-op superset fails 1-7!
    r_sub_clear = _mk_rec("rec_sub_ok", "main_01-07", "1-7", [("char_284_spot", 1, 1, 55)], cleared=True)
    r_sup_fail = _mk_rec(
        "rec_sup_no",
        "main_01-07",
        "1-7",
        [("char_284_spot", 1, 1, 55), ("char_127_estell", 2, 1, 60)],
        cleared=False,
    )
    # 2) Exact duplicate contradiction on 3-8
    r_dup_ok = _mk_rec("rec_dup_ok", "main_03-08", "3-8", [("char_172_svrash", 3, 2, 90)], cleared=True)
    r_dup_no = _mk_rec("rec_dup_no", "main_03-08", "3-8", [("char_172_svrash", 3, 2, 90)], cleared=False)
    # 3) Physics outlier & schema anomaly
    r_outlier = _mk_rec("rec_out", "main_07-16", "7-18", [("char_500_noirc", 0, 0, 30)], cleared=True, stars=0)

    for r in (r_sub_clear, r_sup_fail, r_dup_ok, r_dup_no, r_outlier):
        store.add(r)

    probs = {"rec_out": 0.05}
    audit = store.audit_records(
        prob_evaluator=lambda rec: probs.get(rec.record_id),
        valid_char_ids={"char_284_spot", "char_127_estell", "char_172_svrash", "char_500_noirc"},
    )

    assert audit["rec_sup_no"].severity == "error"
    assert audit["rec_sup_no"].badge == "반례 존재"
    assert "rec_sub_ok" in audit["rec_sup_no"].counterexample_ids

    assert audit["rec_dup_ok"].severity == "error"
    assert audit["rec_dup_ok"].badge == "동일 모순"
    assert "rec_dup_no" in audit["rec_dup_ok"].counterexample_ids

    assert audit["rec_out"].severity == "warn"
    assert audit["rec_out"].predicted_prob == 0.05
    assert any("물리/모델 예측" in msg for msg in audit["rec_out"].reasons)
    assert any("0★" in msg for msg in audit["rec_out"].reasons)

    # Update in-place: fix rec_sup_no to cleared=True and preserve record_id & created_at
    orig = store.get("rec_sup_no")
    assert orig is not None
    updated = store.update("rec_sup_no", orig.model_copy(update={"cleared": True, "stars": 3, "notes": "수정됨"}))
    assert updated is not None
    assert updated.record_id == "rec_sup_no"
    assert updated.created_at == orig.created_at
    assert updated.cleared is True
    assert updated.notes == "수정됨"

    # Re-audit: monotonicity counterexample on 1-7 is now resolved!
    audit2 = store.audit_records()
    assert audit2["rec_sup_no"].severity == "ok"
    assert audit2["rec_sub_ok"].severity == "ok"
