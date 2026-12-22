"""Tests for Stage 1 Live Arknights Window Monitor (`src/live_monitor.py` & `LiveMonitorDialog`)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.vision.live_monitor import (
    LiveMonitorSession,
    ScreenKind,
    classify_arknights_screen,
    extract_stage_code_from_text,
    parse_battle_outcome_from_words,
    parse_squad_prep_from_words,
)
from src.core.models import OperatorStats
from src.core.roster import RosterEntry, UserRoster
from src.vision.roster_scanner import OcrWord, OperatorNameMatcher
from tests.test_roster_scanner import _render_synthetic_roster_frame

ARTIFACTS_OPS = Path(__file__).resolve().parents[1] / "artifacts" / "operators.json"


@pytest.fixture(scope="module")
def all_operators() -> list[OperatorStats]:
    raw = json.loads(ARTIFACTS_OPS.read_text(encoding="utf-8"))
    return [OperatorStats.model_validate(item) for item in raw]


def _make_prep_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    """Dark battle-prep frame with Arknights' signature cyan start button at bottom-right."""
    bgr = np.full((height, width, 3), (30, 28, 26), dtype=np.uint8)
    # Cyan/blue '작전 개시' button (BGR: high B, high G, low R -> HSV H≈100)
    bgr[int(height * 0.78) : int(height * 0.93), int(width * 0.78) : int(width * 0.96)] = (230, 185, 20)
    return bgr


def _make_victory_frame(stars: int = 3, width: int = 1280, height: int = 720) -> np.ndarray:
    """Dark translucent victory screen with `stars` bright golden star blobs on upper-left."""
    bgr = np.full((height, width, 3), (22, 22, 24), dtype=np.uint8)
    for k in range(stars):
        cx = int(width * (0.12 + k * 0.07))
        cy = int(height * 0.34)
        cv2.circle(bgr, (cx, cy), 14, (30, 215, 245), -1)  # BGR yellow/gold star
    return bgr


def _make_defeat_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    """Dark crimson defeat banner frame."""
    bgr = np.full((height, width, 3), (20, 20, 22), dtype=np.uint8)
    bgr[int(height * 0.36) : int(height * 0.56), int(width * 0.08) : int(width * 0.92)] = (35, 35, 165)
    return bgr


def test_extract_stage_code_and_normalization() -> None:
    stage_map = {
        "ca-5": ("wk_fly_5", "CA-5"),
        "1-7": ("main_01-07", "1-7"),
        "h7-1": ("hard_07-01", "H7-1"),
    }
    assert extract_stage_code_from_text("작전 개시 CA — 5 강습", stage_map) == ("wk_fly_5", "CA-5")
    assert extract_stage_code_from_text("MISSION ACCOMPLISHED 1-7", stage_map) == ("main_01-07", "1-7")
    assert extract_stage_code_from_text("H7-1 작전 실패", stage_map) == ("hard_07-01", "H7-1")
    assert extract_stage_code_from_text("아무 코드 없음", stage_map) == ("", "")
    # 1-char OCR confusable stage code resolution (IT8-2 -> JT8-2)
    stage_map_ch8 = {**stage_map, "jt8-2": ("main_08-14", "JT8-2")}
    assert extract_stage_code_from_text("IT8-2", stage_map_ch8) == ("main_08-14", "JT8-2")


def test_parse_squad_prep_uses_local_roster_levels(all_operators: list[OperatorStats]) -> None:
    matcher = OperatorNameMatcher(all_operators)
    by_name = {o.name: o for o in all_operators}
    mudrock = by_name["머드락"]
    kroos = by_name["크루스"]

    roster = UserRoster(
        restrict_to_owned=True,
        entries={
            mudrock.char_id: RosterEntry(char_id=mudrock.char_id, owned=True, phase=1, level=68),
            kroos.char_id: RosterEntry(char_id=kroos.char_id, owned=True, phase=1, level=45),
        },
    )
    words = [
        OcrWord("CA-5", 40, 24, 70, 26),
        OcrWord("강습", 120, 24, 50, 26),
        OcrWord("머드락", 100, 260, 80, 24),
        OcrWord("S2", 186, 260, 32, 24),
        OcrWord("크루스", 320, 260, 80, 24),
        OcrWord("S1", 406, 260, 32, 24),
        OcrWord("작전", 1040, 620, 50, 28),
        OcrWord("개시", 1096, 620, 50, 28),
    ]
    prep = parse_squad_prep_from_words(
        words,
        matcher,
        roster,
        known_stage_map={"ca-5": ("wk_fly_5", "CA-5")},
        has_start_button=True,
        now_ts=100.0,
    )
    assert prep is not None
    assert prep.stage_id == "wk_fly_5"
    assert prep.stage_code == "CA-5"
    assert prep.challenge_mode is True
    assert len(prep.members) == 2
    by_cid = {m.char_id: m for m in prep.members}
    assert (by_cid[mudrock.char_id].phase, by_cid[mudrock.char_id].level, by_cid[mudrock.char_id].skill_slot) == (1, 68, 2)
    assert (by_cid[kroos.char_id].phase, by_cid[kroos.char_id].level, by_cid[kroos.char_id].skill_slot) == (1, 45, 1)


def test_parse_battle_outcome_victory_and_defeat() -> None:
    stage_map = {"ca-5": ("wk_fly_5", "CA-5")}

    vic_bgr = _make_victory_frame(stars=2)
    vic_words = [
        OcrWord("MISSION", 80, 140, 160, 36),
        OcrWord("ACCOMPLISHED", 250, 140, 240, 36),
        OcrWord("CA-5", 80, 200, 90, 30),
    ]
    out_v = parse_battle_outcome_from_words(vic_words, vic_bgr, known_stage_map=stage_map, now_ts=200.0)
    assert out_v is not None
    assert out_v.cleared is True
    assert out_v.stars == 2
    assert out_v.stage_code == "CA-5"

    def_bgr = _make_defeat_frame()
    def_words = [OcrWord("작전", 480, 310, 70, 36), OcrWord("실패", 560, 310, 70, 36)]
    out_d = parse_battle_outcome_from_words(
        def_words,
        def_bgr,
        known_stage_map=stage_map,
        fallback_stage=("wk_fly_5", "CA-5"),
        now_ts=220.0,
    )
    assert out_d is not None
    assert out_d.cleared is False
    assert out_d.stars == 0
    assert out_d.stage_code == "CA-5"


def test_live_monitor_session_full_state_machine(all_operators: list[OperatorStats]) -> None:
    stage_map = {"ca-5": ("wk_fly_5", "CA-5")}
    session = LiveMonitorSession(
        all_operators,
        UserRoster(),
        known_stage_map=stage_map,
        outcome_cooldown_sec=15.0,
    )

    # 1. Roster frame -> auto-detects roster cards & merges into local session roster
    roster_frame = _render_synthetic_roster_frame(
        [
            ("머드락", 2, 90),
            ("백파이프", 2, 90),
            ("실버애쉬", 2, 85),
            ("사리아", 2, 70),
            ("슈바르츠", 2, 90),
            ("쏜즈", 2, 80),
        ]
    )
    evs1 = session.process_frame(roster_frame, now_ts=10.0)
    assert session.last_screen_kind == ScreenKind.ROSTER_LIST
    assert any(ev.kind == "roster_update" for ev in evs1)
    assert session.roster.restrict_to_owned is True
    assert len(session.roster.entries) >= 4

    # 2. Identical static frame -> skipped with zero events
    evs_dup = session.process_frame(roster_frame, now_ts=11.0)
    assert evs_dup == []

    # 3. Squad Prep frame -> captures CA-5 + squad with scanned roster levels
    prep_frame = _make_prep_frame()
    prep_words = [
        OcrWord("CA-5", 40, 28, 70, 26),
        OcrWord("머드락", 100, 260, 80, 24),
        OcrWord("S2", 186, 260, 32, 24),
        OcrWord("백파이프", 310, 260, 96, 24),
        OcrWord("S3", 412, 260, 32, 24),
        OcrWord("작전", 1040, 620, 50, 28),
        OcrWord("개시", 1096, 620, 50, 28),
    ]
    evs_prep = session.process_frame(prep_frame, now_ts=30.0, force_analyze=True, ocr_words_override=prep_words)
    assert session.last_screen_kind == ScreenKind.SQUAD_PREP
    assert any(ev.kind == "squad_prep" for ev in evs_prep)
    assert session.active_squad_prep is not None
    assert session.active_squad_prep.stage_code == "CA-5"
    assert len(session.active_squad_prep.members) == 2

    # 4. Victory frame -> produces paired LiveRecordDraft
    vic_frame = _make_victory_frame(stars=3)
    vic_words = [
        OcrWord("MISSION", 80, 140, 160, 36),
        OcrWord("ACCOMPLISHED", 250, 140, 240, 36),
        OcrWord("CA-5", 80, 200, 90, 30),
    ]
    evs_vic = session.process_frame(vic_frame, now_ts=120.0, force_analyze=True, ocr_words_override=vic_words)
    assert session.last_screen_kind == ScreenKind.BATTLE_RESULT
    draft_evs = [ev for ev in evs_vic if ev.kind == "record_draft"]
    assert len(draft_evs) == 1
    draft = draft_evs[0].record_draft
    assert draft is not None
    assert draft.stage_id == "wk_fly_5"
    assert draft.cleared is True
    assert draft.stars == 3
    assert len(draft.squad) == 2

    # 5. Same victory screen 3 seconds later -> debounced (no duplicate draft!)
    evs_vic_dup = session.process_frame(vic_frame, now_ts=123.0, force_analyze=True, ocr_words_override=vic_words)
    assert not any(ev.kind == "record_draft" for ev in evs_vic_dup)

    # 6. Defeat screen later -> creates a new defeat draft
    def_frame = _make_defeat_frame()
    def_words = [OcrWord("MISSION", 440, 310, 150, 36), OcrWord("FAILED", 600, 310, 130, 36)]
    evs_def = session.process_frame(def_frame, now_ts=200.0, force_analyze=True, ocr_words_override=def_words)
    def_drafts = [ev.record_draft for ev in evs_def if ev.kind == "record_draft" and ev.record_draft]
    assert len(def_drafts) == 1
    assert def_drafts[0].cleared is False
    assert def_drafts[0].stage_code == "CA-5"
    assert len(session.drafts) == 2


def test_non_roster_screens_never_pollute_roster(all_operators: list[OperatorStats]) -> None:
    session = LiveMonitorSession(
        all_operators,
        UserRoster(),
        known_stage_map={"ca-5": ("wk_fly_5", "CA-5")},
    )

    # 1. Bright light-background grid WITHOUT Arknights LV gold rings (e.g. Shop / Depot / Mission list)
    fake_shop = np.full((720, 1280, 3), (226, 229, 234), dtype=np.uint8)
    for ci in range(6):
        x1 = 40 + ci * 184
        cv2.rectangle(fake_shop, (x1, 104), (x1 + 160, 380), (50, 52, 58), -1)
        cv2.rectangle(fake_shop, (x1, 340), (x1 + 160, 380), (22, 22, 26), -1)
    cls_shop = classify_arknights_screen(fake_shop, header_text_override="구매 센터")
    assert cls_shop.kind == ScreenKind.OTHER_MENU
    evs_shop = session.process_frame(fake_shop, now_ts=10.0, force_analyze=True, header_text_override="구매 센터")
    assert not any(ev.kind == "roster_update" for ev in evs_shop)
    assert len(session.roster.entries) == 0

    # 2. Card grid WITH LV badges but forbidden header text (e.g. Squad Member Select / Support Unit)
    roster_like = _render_synthetic_roster_frame(
        [
            ("머드락", 2, 90),
            ("백파이프", 2, 90),
            ("실버애쉬", 2, 85),
            ("사리아", 2, 70),
            ("슈바르츠", 2, 90),
            ("쏜즈", 2, 80),
        ]
    )
    cls_forbidden = classify_arknights_screen(roster_like, header_text_override="편성 선택  지원 유닛")
    assert cls_forbidden.kind == ScreenKind.OTHER_MENU
    evs_forb = session.process_frame(
        roster_like,
        now_ts=20.0,
        force_analyze=True,
        header_text_override="편성 선택  지원 유닛",
    )
    assert not any(ev.kind == "roster_update" for ev in evs_forb)
    assert len(session.roster.entries) == 0

    # 3. Card grid with NO recognizable sort-bar header text -> blocked to prevent false sync!
    cls_no_hdr = classify_arknights_screen(roster_like, header_text_override="")
    assert cls_no_hdr.kind == ScreenKind.OTHER_MENU

    # 4. In-battle frame -> classified as IN_BATTLE, zero roster writes, zero drafts
    battle_bgr = np.full((720, 1280, 3), (45, 52, 58), dtype=np.uint8)
    battle_bgr[580:720, :] = (24, 26, 30)
    battle_words = [OcrWord("0/30", 600, 18, 60, 24), OcrWord("2X", 1120, 18, 40, 24)]
    cls_b = classify_arknights_screen(battle_bgr, ocr_words_override=battle_words)
    assert cls_b.kind == ScreenKind.IN_BATTLE
    evs_b = session.process_frame(battle_bgr, now_ts=30.0, force_analyze=True, ocr_words_override=battle_words)
    assert not any(ev.kind in ("roster_update", "record_draft") for ev in evs_b)
    assert len(session.roster.entries) == 0

    # 5. Verified real ROSTER_LIST -> updates roster AND supports 1-click undo!
    evs_ok = session.process_frame(roster_like, now_ts=40.0, force_analyze=True)
    assert session.last_screen_kind == ScreenKind.ROSTER_LIST
    assert any(ev.kind == "roster_update" for ev in evs_ok)
    assert len(session.roster.entries) >= 4
    assert session.can_undo_roster is True
    reverted = session.undo_last_roster_update()
    assert reverted is not None
    assert len(reverted.entries) == 0


def test_orange_start_bright_squad_prep_detection_and_empty_slot_filtering() -> None:
    """Verify authentic bright-canvas Battle Prep (orange START anchor + empty '+' slots)."""
    from src.vision.live_monitor import detect_squad_prep_cards

    H, W = 528, 1024
    bgr = np.full((H, W, 3), (226, 229, 234), dtype=np.uint8)
    # Top-right blue '빠른 편성' icon
    cv2.rectangle(bgr, (725, 10), (785, 48), (225, 155, 15), -1)
    # Orange-red vertical '작전 개시' button at slot (row=1, col=6)
    sx1, sy1, sx2, sy2 = 798, 293, 895, 494
    cv2.rectangle(bgr, (sx1, sy1), (sx2, sy2), (10, 82, 220), -1)  # BGR bright orange-red

    cw, ch = sx2 - sx1, sy2 - sy1
    col_x1s = [126, 238, 348, 460, 571, 683]
    row_ys = [(82, 283), (sy1, sy2)]

    # Draw 12 slots: 3 filled colorful operator cards (r0c0, r0c1, r1c0) + 9 empty desaturated gray '+' slots
    filled_positions = {(0, 0), (0, 1), (1, 0)}
    for ri, (ry1, ry2) in enumerate(row_ys):
        for ci, cx1 in enumerate(col_x1s):
            cx2 = cx1 + cw
            if (ri, ci) in filled_positions:
                # Colorful portrait body
                cv2.rectangle(bgr, (cx1, ry1), (cx2, ry2), (65, 145, 210), -1)
            else:
                # Empty desaturated gray '+' card
                cv2.rectangle(bgr, (cx1, ry1), (cx2, ry2), (155, 155, 155), -1)
            # Dark bottom footer bar (present on both filled & empty RHODES ISLAND cards)
            cv2.rectangle(bgr, (cx1, ry2 - 38), (cx2, ry2), (24, 24, 26), -1)

    cls = classify_arknights_screen(bgr)
    assert cls.kind == ScreenKind.SQUAD_PREP
    cards = detect_squad_prep_cards(bgr)
    assert len(cards) == 3
    assert {(c.row_idx, c.col_idx) for c in cards} == filled_positions


def test_single_process_capture_isolation_and_no_full_desktop(monkeypatch) -> None:
    """Verify full-display capture is disabled and occluded GPU windows are never grabbed."""
    from src.vision import live_monitor as lm

    # 1. Zero hwnd / missing process NEVER falls back to full desktop grab
    assert lm.capture_window_bgr(0) is None
    res_missing = lm.capture_process_window(hwnd=0, pid=0, process_name="")
    assert res_missing.status == "not_found"
    assert res_missing.frame is None

    # 2. WindowInfo formats process name + PID cleanly
    fake_win = lm.WindowInfo(
        hwnd=99999,
        title="명일방주",
        left=100,
        top=100,
        width=1280,
        height=720,
        pid=4242,
        process_name="Arknights.exe",
        is_game_candidate=True,
    )
    assert "Arknights.exe" in fake_win.display_label
    assert "PID 4242" in fake_win.display_label

    # 3. When PrintWindow is blank and another process occludes the game window,
    #    capture_process_window refuses to grab contaminated desktop pixels!
    monkeypatch.setattr(lm, "resolve_process_window", lambda **kw: fake_win)
    monkeypatch.setattr(lm, "_capture_hwnd_printwindow", lambda _h: None)
    monkeypatch.setattr(lm, "_is_window_unobstructed_in_z_order", lambda _h, _p, _b: (False, "Chrome (chrome.exe)"))

    res_occ = lm.capture_process_window(hwnd=99999, pid=4242, process_name="Arknights.exe")
    assert res_occ.status == "occluded"
    assert res_occ.frame is None
    assert "chrome.exe" in res_occ.message

    # 4. When unobstructed, GPU-compat grab captures strictly the target window's bbox
    fake_frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    monkeypatch.setattr(lm, "_is_window_unobstructed_in_z_order", lambda _h, _p, _b: (True, ""))
    monkeypatch.setattr(lm, "capture_screen_bgr", lambda bbox=None: fake_frame if bbox == (100, 100, 1380, 820) else None)
    res_ok = lm.capture_process_window(hwnd=99999, pid=4242, process_name="Arknights.exe", prefer_gpu_compat=True)
    assert res_ok.status == "ok"
    assert res_ok.method == "gpu_unobstructed"
    assert res_ok.frame is not None


def test_adaptive_poll_interval() -> None:
    from src.vision.live_monitor import compute_adaptive_poll_interval

    assert compute_adaptive_poll_interval(ScreenKind.IN_BATTLE, idle_sec=0.0) == 3.0
    assert compute_adaptive_poll_interval(ScreenKind.ROSTER_LIST, idle_sec=0.0, had_events=True) == 0.35
    assert compute_adaptive_poll_interval(ScreenKind.SQUAD_PREP, idle_sec=1.0, had_events=False) == 0.40
    assert compute_adaptive_poll_interval(ScreenKind.OTHER_MENU, idle_sec=6.0) == 2.0
    assert compute_adaptive_poll_interval(ScreenKind.BATTLE_RESULT, idle_sec=0.0) == 1.0
    assert compute_adaptive_poll_interval(ScreenKind.UNKNOWN, idle_sec=0.0) == 0.75




