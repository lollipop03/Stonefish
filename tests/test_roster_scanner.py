"""Tests for Arknights roster image/video scanner, unscanned list, and GUI integration."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("PIL")
from PIL import Image, ImageDraw, ImageFont

from src.core.models import OperatorStats
from src.core.roster import RosterEntry, UserRoster
from src.vision.roster_scanner import (
    OcrWord,
    OperatorNameMatcher,
    RosterScanResult,
    ScannedRosterItem,
    apply_scanned_roster,
    detect_arknights_card_grid,
    extract_sharp_video_frames,
    list_unscanned_operators,
    parse_freeform_ocr_words,
    scan_roster_media,
)

ARTIFACTS_OPS = Path(__file__).resolve().parents[1] / "artifacts" / "operators.json"
GITIGNORE_PATH = Path(__file__).resolve().parents[1] / ".gitignore"


@pytest.fixture(scope="module")
def all_operators() -> list[OperatorStats]:
    raw = json.loads(ARTIFACTS_OPS.read_text(encoding="utf-8"))
    return [OperatorStats.model_validate(item) for item in raw]


def _pick_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "C:/Windows/Fonts/malgunbd.ttf",
        "C:/Windows/Fonts/malgun.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _render_synthetic_roster_frame(
    card_specs: list[tuple[str, int, int]],  # (name, phase, level) up to 12 cards (2x6)
    *,
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    """Synthesize a clean Arknights-style 2-row operator roster screenshot."""
    # Bright light-gray background like in-game operator list
    img = Image.new("RGB", (width, height), (226, 229, 234))
    draw = ImageDraw.Draw(img)
    # Top navigation buttons + right sort bar (authentic Arknights roster header)
    draw.rectangle((14, 10, int(width * 0.25), int(height * 0.08)), fill=(44, 48, 54))
    draw.rectangle((int(width * 0.58), 10, int(width * 0.97), int(height * 0.08)), fill=(44, 48, 54))
    font_hdr = _pick_font(18)
    draw.text((int(width * 0.63), 18), "레벨   레어도   정렬   포지션", fill=(235, 240, 245), font=font_hdr)

    cols = 6
    rows = 2
    card_w = 160
    card_h = 276
    gap_x = 24
    gap_y = 26
    x0 = 40
    y0 = 104

    font_name = _pick_font(18)
    font_lv = _pick_font(26)
    font_lv_lbl = _pick_font(11)

    for idx, (name, phase, level) in enumerate(card_specs[: rows * cols]):
        ri = idx // cols
        ci = idx % cols
        cx1 = x0 + ci * (card_w + gap_x)
        cy1 = y0 + ri * (card_h + gap_y)
        cx2 = cx1 + card_w
        cy2 = cy1 + card_h

        # Card body (distinct per-operator portrait tone like real game artwork)
        hue_seed = sum(ord(ch) for ch in name)
        bg_col = (
            80 + (hue_seed * 29) % 85,
            85 + (hue_seed * 47) % 85,
            90 + (hue_seed * 61) % 85,
        )
        draw.rectangle((cx1, cy1, cx2, cy2), fill=bg_col)
        # Dark top rarity banner
        draw.rectangle((cx1, cy1, cx2, cy1 + 22), fill=(36, 38, 42))
        # Dark lower panel & solid black footer bar
        draw.rectangle((cx1, cy1 + int(card_h * 0.72), cx2, cy2), fill=(26, 28, 32))
        draw.rectangle((cx1, cy1 + int(card_h * 0.88), cx2, cy2), fill=(20, 22, 26))

        # Authentic Arknights vector elite emblem above LV circle (x: 0.02..0.46, y: 0.54..0.76)
        ex1 = cx1 + int(card_w * 0.04)
        ey1 = cy1 + int(card_h * 0.57)
        if phase == 2:
            # Double-winged V + lower X-feet (matches authentic Arknights E2 emblem)
            draw.line([(ex1 + 4, ey1 + 4), (ex1 + 31, ey1 + 20), (ex1 + 58, ey1 + 4)], fill=(252, 252, 252), width=5)
            draw.line([(ex1 + 2, ey1 + 14), (ex1 + 31, ey1 + 30), (ex1 + 60, ey1 + 14)], fill=(252, 252, 252), width=5)
            draw.line([(ex1 + 31, ey1 + 30), (ex1 + 18, ey1 + 42)], fill=(252, 252, 252), width=5)
            draw.line([(ex1 + 31, ey1 + 30), (ex1 + 44, ey1 + 42)], fill=(252, 252, 252), width=5)
        elif phase == 1:
            # Compact single X-chevron (matches authentic Arknights E1 emblem)
            draw.line([(ex1 + 8, ey1 + 18), (ex1 + 31, ey1 + 32), (ex1 + 54, ey1 + 18)], fill=(250, 250, 250), width=5)
            draw.line([(ex1 + 31, ey1 + 32), (ex1 + 18, ey1 + 40)], fill=(250, 250, 250), width=5)
            draw.line([(ex1 + 31, ey1 + 32), (ex1 + 44, ey1 + 40)], fill=(250, 250, 250), width=5)

        # Golden LV circle on bottom-left (x: 0.04..0.38, y: 0.74..0.90)
        # Full 360° golden ring for max levels (e.g. 90/80/55); partial right arc or gray ring for non-max levels
        lcx1 = cx1 + int(card_w * 0.04)
        lcy1 = cy1 + int(card_h * 0.74)
        lcx2 = cx1 + int(card_w * 0.39)
        lcy2 = cy1 + int(card_h * 0.90)
        is_max_ring = (phase == 2 and level >= 80) or (phase == 1 and level in (55, 60, 70, 80))
        ring_col = (230, 190, 40) if is_max_ring else (115, 118, 124)
        draw.ellipse((lcx1, lcy1, lcx2, lcy2), fill=(24, 24, 24), outline=ring_col, width=3)
        if not is_max_ring and level >= 30:
            # Partial clockwise golden EXP arc on the right side only (12 -> 4 o'clock)
            draw.arc((lcx1, lcy1, lcx2, lcy2), start=-90, end=50, fill=(230, 190, 40), width=3)
        draw.text((lcx1 + 17, lcy1 + 3), "LV", fill=(215, 215, 215), font=font_lv_lbl)
        lv_str = str(level)
        lv_x = lcx1 + (10 if len(lv_str) >= 2 else 18)
        draw.text((lv_x, lcy1 + 14), lv_str, fill=(255, 255, 255), font=font_lv)

        # Right-aligned white operator name in solid dark footer bar
        bbox = draw.textbbox((0, 0), name, font=font_name)
        tw = bbox[2] - bbox[0]
        tx = max(cx1 + 4, cx2 - tw - 6)
        ty = cy1 + int(card_h * 0.905)
        draw.text((tx, ty), name, fill=(255, 255, 255), font=font_name)

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def test_gitignore_excludes_local_user_roster() -> None:
    content = GITIGNORE_PATH.read_text(encoding="utf-8")
    assert "records/user_roster.json" in content


def test_korean_jamo_and_english_fuzzy_matcher(all_operators: list[OperatorStats]) -> None:
    matcher = OperatorNameMatcher(all_operators)

    cases = [
        ("백파이프", "백파이프"),
        ("실버0H쉬", "실버애쉬"),
        ("실버매쉬", "실버애쉬"),
        ("가비알 디 인빈서를", "가비알 디 인빈서블"),
        ("니어 더 래디언돈 나이트", "니어 더 래디언트 나이트"),
        ("로즈몬EI스", "로즈몬티스"),
        ("위서텔", "위셔델"),
        ("스카니", "스카디"),
        ("종웨", "총웨"),
        ("Ash", "Ash"),
        ("w", "W"),
        ("위", "위"),
    ]
    for raw, expected_name in cases:
        op, conf = matcher.match(raw, isolated_card=True)
        assert op is not None, f"Failed to match {raw!r}"
        assert op.name == expected_name, f"Expected {expected_name!r} for {raw!r}, got {op.name!r}"
        assert conf >= 0.75

    # Short Latin OCR noise must NOT false-positive to longer English names like Haze
    bad_op, bad_conf = matcher.match("aE", isolated_card=True)
    assert bad_op is None and bad_conf == 0.0


def test_freeform_spatial_ocr_parser(all_operators: list[OperatorStats]) -> None:
    matcher = OperatorNameMatcher(all_operators)
    words = [
        OcrWord("머드락", 20, 40, 80, 24),
        OcrWord("E2", 112, 42, 28, 20),
        OcrWord("LV", 148, 42, 26, 20),
        OcrWord("90", 180, 42, 28, 20),
        OcrWord("크루스", 20, 96, 78, 24),
        OcrWord("1정", 110, 98, 28, 20),
        OcrWord("Lv.55", 146, 98, 56, 20),
        OcrWord("텍사스", 20, 152, 60, 24),
        OcrWord("디", 84, 152, 20, 24),
        OcrWord("오메르토사", 108, 152, 100, 24),
        OcrWord("LV", 220, 154, 24, 20),
        OcrWord("85", 250, 154, 28, 20),
    ]
    items, _unm = parse_freeform_ocr_words(words, matcher, source_name="freeform.png")
    by_name = {it.name: it for it in items}
    assert "머드락" in by_name
    assert (by_name["머드락"].phase, by_name["머드락"].level) == (2, 90)
    assert "크루스" in by_name
    assert (by_name["크루스"].phase, by_name["크루스"].level) == (1, 55)
    assert "텍사스 디 오메르토사" in by_name
    # Lv 85 > E1 max (80) => mathematically inferred as E2!
    assert (by_name["텍사스 디 오메르토사"].phase, by_name["텍사스 디 오메르토사"].level) == (2, 85)


def test_synthetic_grid_and_video_scan_pipeline(all_operators: list[OperatorStats], tmp_path: Path) -> None:
    page1_cards = [
        ("머드락", 2, 90),
        ("백파이프", 2, 90),
        ("실버애쉬", 2, 85),
        ("사리아", 2, 70),
        ("아미야", 1, 60),
        ("크루스", 1, 55),
    ]
    page2_cards = [
        ("머드락", 2, 90),  # overlapping duplicate across scroll
        ("슈바르츠", 2, 90),
        ("무에나", 2, 90),
        ("쏜즈", 2, 80),
        ("아르케토", 2, 60),
        ("머틀", 2, 70),
    ]
    frame1 = _render_synthetic_roster_frame(page1_cards)
    frame2 = _render_synthetic_roster_frame(page2_cards)

    # Verify card grid detector finds all 6 cards on each frame
    cards1 = detect_arknights_card_grid(frame1)
    assert len(cards1) == 6

    img1_path = tmp_path / "roster_page1.png"
    cv2.imwrite(str(img1_path), frame1)

    # Also build a short scrolling video containing settled frame1 -> settled frame2
    vid_path = tmp_path / "roster_scroll.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (1280, 720))
    for _ in range(8):
        writer.write(frame1)
    for _ in range(8):
        writer.write(frame2)
    writer.release()

    extracted = extract_sharp_video_frames(vid_path, sample_interval_sec=0.4)
    assert len(extracted) >= 2

    res = scan_roster_media([vid_path], all_operators)
    assert res.cards_detected >= 12
    by_name = {it.name: it for it in res.items}
    # Expect strong recall across the synthetic scrolled video frames
    expected_subset = {"머드락", "백파이프", "실버애쉬", "사리아", "슈바르츠", "무에나", "쏜즈", "아르케토"}
    matched_hits = expected_subset & set(by_name.keys())
    assert len(matched_hits) >= 6, f"Matched only {matched_hits} from {list(by_name.keys())}"
    if "머드락" in by_name:
        assert by_name["머드락"].phase == 2
        assert by_name["머드락"].level == 90


def test_apply_scanned_roster_and_unscanned_list(all_operators: list[OperatorStats]) -> None:
    by_name = {op.name: op for op in all_operators}
    mudrock = by_name["머드락"]
    kroos = by_name["크루스"]
    surtr = by_name["수르트"]

    base = UserRoster(
        restrict_to_owned=False,
        default_max_level=True,
        entries={
            kroos.char_id: RosterEntry(char_id=kroos.char_id, owned=True, phase=1, level=55),
        },
    )
    scanned_items = [
        ScannedRosterItem(
            char_id=mudrock.char_id,
            name=mudrock.name,
            rarity=mudrock.rarity,
            profession=mudrock.profession,
            phase=2,
            level=90,
            confidence=1.0,
        ),
    ]

    # Merge mode keeps Kroos owned and adds Mudrock
    merged = apply_scanned_roster(base, scanned_items, operators=all_operators, replace_owned=False, enable_restrict=True)
    assert merged.restrict_to_owned is True
    assert merged.is_available(mudrock.char_id) is True
    assert merged.is_available(kroos.char_id) is True
    assert merged.is_available(surtr.char_id) is False
    assert merged.effective_phase_level(mudrock) == (2, 90)

    # Replace mode marks previously-owned Kroos as unowned
    replaced = apply_scanned_roster(base, scanned_items, operators=all_operators, replace_owned=True, enable_restrict=True)
    assert replaced.is_available(mudrock.char_id) is True
    assert replaced.is_available(kroos.char_id) is False

    # Unscanned operator list
    unscanned_all = list_unscanned_operators(all_operators, [mudrock.char_id])
    unscanned_ids = {op.char_id for op in unscanned_all}
    assert mudrock.char_id not in unscanned_ids
    assert surtr.char_id in unscanned_ids
    assert kroos.char_id in unscanned_ids

    unscanned_new = list_unscanned_operators(
        all_operators,
        [mudrock.char_id],
        roster=base,
        exclude_already_in_roster=True,
    )
    unscanned_new_ids = {op.char_id for op in unscanned_new}
    assert kroos.char_id not in unscanned_new_ids
    assert surtr.char_id in unscanned_new_ids


def test_lv90_vs_lv9_no_trailing_zero_drop(all_operators: list[OperatorStats], tmp_path: Path) -> None:
    """Verify Lv90/80/70/40 never drop trailing '0' (even under JPEG compression), while genuine Lv9 stays Lv9."""
    from src.vision.roster_scanner import _extract_card_level, _find_tesseract_cmd

    tess = _find_tesseract_cmd()

    specs = [
        ("머드락", 2, 90),
        ("백파이프", 2, 80),
        ("실버애쉬", 2, 70),
        ("사리아", 1, 40),
        ("아미야", 0, 9),   # Genuine single-digit Lv 9 (gray non-max ring!) -> MUST stay 9
        ("크루스", 0, 1),   # Genuine single-digit Lv 1 -> MUST stay 1
    ]
    frame = _render_synthetic_roster_frame(specs)
    # Apply realistic lossy JPEG compression (quality=65) that causes chroma bleed near the LV circle
    jpg_path = tmp_path / "compressed_roster.jpg"
    cv2.imwrite(str(jpg_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
    reloaded = cv2.imread(str(jpg_path))
    gray = cv2.cvtColor(reloaded, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(reloaded, cv2.COLOR_BGR2HSV)

    cards = detect_arknights_card_grid(reloaded)
    assert len(cards) == 6
    expected_levels = [90, 80, 70, 40, 9, 1]
    for card, exp_lv in zip(cards, expected_levels):
        got_lv, raw = _extract_card_level(reloaded, gray, hsv, card, tess)
        assert got_lv == exp_lv, f"Expected Lv {exp_lv}, got {got_lv} (raw={raw!r})"


def test_e2_vs_e1_emblem_template_and_lv90_vs_lv70_hd(all_operators: list[OperatorStats]) -> None:
    """Verify 2D E2/E1 emblem templates, full-gold-ring detection, and HD 1080p Lv90 vs genuine Lv70."""
    from src.vision.roster_scanner import (
        _estimate_card_phase,
        _extract_card_level,
        _find_tesseract_cmd,
        _has_card_full_gold_max_ring,
    )

    tess = _find_tesseract_cmd()

    by_name = {o.name: o for o in all_operators}
    # 12 cards (2 full rows): tests Row 0 AND Row 1 at crisp 1080p HD scale!
    specs = [
        ("머드락", 2, 90),     # 6★ E2 Lv90 (full gold ring + E2 double-V)
        ("백파이프", 2, 60),   # 6★ E2 Lv60 (below E1 cap 80 -> strictly tests E2 2D template!)
        ("실버애쉬", 2, 70),   # 6★ E2 Lv70 (genuine non-max Lv70 -> MUST stay 70, NOT become 90!)
        ("쿠리어", 1, 40),     # 4★ E1 Lv40 (partial right gold arc -> MUST be E1, NOT E2!)
        ("아미야", 0, 20),     # 5★ E0 Lv20 (no emblem -> MUST be E0!)
        ("수르트", 2, 90),     # 6★ E2 Lv90
        # Row 1 cards (regression test for HD 1080p Row 1 top/bottom crop anchoring)
        ("무에나", 2, 90),
        ("총웨", 2, 90),
        ("사리아", 2, 90),
        ("쏜즈", 2, 90),
        ("스카디", 2, 90),
        ("Ash", 2, 90),
    ]
    frame_720 = _render_synthetic_roster_frame(specs)
    # Paint a bright white clothing block directly above Courier's E1 emblem (top-left of emblem area)
    # to confirm white clothing behind an E1 chevron never falsely triggers E2!
    cards_720 = detect_arknights_card_grid(frame_720)
    assert len(cards_720) == 12
    c_cur = cards_720[3]
    cw_c, ch_c = c_cur.x2 - c_cur.x1, c_cur.y2 - c_cur.y1
    frame_720[
        c_cur.y1 + int(ch_c * 0.52) : c_cur.y1 + int(ch_c * 0.63),
        c_cur.x1 + 2 : c_cur.x1 + int(cw_c * 0.22),
    ] = (245, 245, 245)

    # Upscale to 1920x1080 + sharpen to mimic native HD PC rendering
    frame_hd = cv2.resize(frame_720, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    frame_hd = cv2.addWeighted(frame_hd, 1.4, cv2.GaussianBlur(frame_hd, (0, 0), 1.0), -0.4, 0)
    gray_hd = cv2.cvtColor(frame_hd, cv2.COLOR_BGR2GRAY)
    hsv_hd = cv2.cvtColor(frame_hd, cv2.COLOR_BGR2HSV)

    cards_hd = detect_arknights_card_grid(frame_hd)
    assert len(cards_hd) == 12
    for (name, exp_p, exp_lv), card in zip(specs, cards_hd):
        op = by_name[name]
        got_lv, raw = _extract_card_level(frame_hd, gray_hd, hsv_hd, card, tess, op=op)
        got_p, _unc = _estimate_card_phase(gray_hd, hsv_hd, card, op, got_lv)
        assert got_lv == exp_lv, f"{name}: expected Lv {exp_lv}, got {got_lv} (raw={raw!r})"
        assert got_p == exp_p, f"{name}: expected E{exp_p}, got E{got_p}"

    # Verify full 360° gold ring is True on E2 Lv90 and False on partial-arc E1 Lv40 & E2 Lv70
    assert _has_card_full_gold_max_ring(hsv_hd, cards_hd[0]) is True
    assert _has_card_full_gold_max_ring(hsv_hd, cards_hd[2]) is False
    assert _has_card_full_gold_max_ring(hsv_hd, cards_hd[3]) is False


