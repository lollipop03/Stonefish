"""Arknights operator roster screenshot scanner (OCR + OpenCV card analysis).

Extracts owned operators, promotion phase (E0/E1/E2), and level from one or more
Arknights in-game operator list screenshots (or cropped/freeform roster images).

OCR backend priority (all offline, zero extra pip installs on Windows):
  1. Windows native WinRT OCR (`Windows.Media.Ocr.OcrEngine`, `ko` + `en-US`)
     batched in a single PowerShell call for speed.
  2. Tesseract (`pytesseract`) for crisp HSV-isolated `LV` digits and as a
     cross-platform / fallback OCR engine.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np

from src.core.models import OperatorStats
from src.vision.ocr_backend import (
    get_default_lv_recognizer,
    is_winrt_ocr_supported,
    run_winrt_ocr_images,
    run_winrt_ocr_paths,
)
from src.vision.portrait_matcher import PortraitMatch, PortraitMatcher, get_default_portrait_matcher
from src.core.roster import RosterEntry, UserRoster

# ------------------------------------------------------------------ Optional Tesseract lookup
try:
    import pytesseract  # type: ignore
except Exception:  # pragma: no cover
    pytesseract = None  # type: ignore

_TESSERACT_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


def _find_tesseract_cmd() -> str | None:
    if pytesseract is None:
        return None
    which = shutil.which("tesseract")
    if which:
        return which
    for cand in _TESSERACT_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    return None


def _tesseract_has_lang(tess_cmd: str, lang: str) -> bool:
    tess_dir = Path(tess_cmd).parent / "tessdata"
    env_dir = os.environ.get("TESSDATA_PREFIX")
    dirs = [tess_dir]
    if env_dir:
        dirs.insert(0, Path(env_dir))
    for d in dirs:
        if (d / f"{lang}.traineddata").is_file():
            return True
    return False


# ------------------------------------------------------------------ Supported File Extensions
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".m4v"})


def is_video_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_image_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


# ------------------------------------------------------------------ Data Models
@dataclass(frozen=True)
class OcrWord:
    """Single word bounding box returned by an OCR engine."""

    text: str
    x: float
    y: float
    w: float
    h: float
    conf: float = 0.9


@dataclass(frozen=True)
class DetectedCard:
    """Detected Arknights operator card bounding box in image pixel coordinates."""

    row_idx: int
    col_idx: int
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class ScannedRosterItem:
    """One operator recognized from one or more screenshots."""

    char_id: str
    name: str
    rarity: int
    profession: str
    phase: int
    level: int
    confidence: float
    raw_name: str = ""
    raw_level: str = ""
    source_file: str = ""
    phase_uncertain: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class RosterScanResult:
    """Aggregated result across one or more scanned roster images."""

    items: list[ScannedRosterItem] = field(default_factory=list)
    unmatched_texts: list[str] = field(default_factory=list)
    engine_used: str = ""
    image_count: int = 0
    cards_detected: int = 0
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ Hangul Jamo & Fuzzy Matching
_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONG = (
    "",
    "ㄱ",
    "ㄲ",
    "ㄳ",
    "ㄴ",
    "ㄵ",
    "ㄶ",
    "ㄷ",
    "ㄹ",
    "ㄺ",
    "ㄻ",
    "ㄼ",
    "ㄽ",
    "ㄾ",
    "ㄿ",
    "ㅀ",
    "ㅁ",
    "ㅂ",
    "ㅄ",
    "ㅅ",
    "ㅆ",
    "ㅇ",
    "ㅈ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
)

# Compound vowel/coda expansion for finer OCR error tolerance
_JAMO_EXPAND: dict[str, str] = {
    "ㅘ": "ㅗㅏ",
    "ㅙ": "ㅗㅐ",
    "ㅚ": "ㅗㅣ",
    "ㅝ": "ㅜㅓ",
    "ㅞ": "ㅜㅔ",
    "ㅟ": "ㅜㅣ",
    "ㅢ": "ㅡㅣ",
    "ㄳ": "ㄱㅅ",
    "ㄵ": "ㄴㅈ",
    "ㄶ": "ㄴㅎ",
    "ㄺ": "ㄹㄱ",
    "ㄻ": "ㄹㅁ",
    "ㄼ": "ㄹㅂ",
    "ㄽ": "ㄹㅅ",
    "ㄾ": "ㄹㅌ",
    "ㄿ": "ㄹㅍ",
    "ㅀ": "ㄹㅎ",
    "ㅄ": "ㅂㅅ",
}

# Pairs of Hangul Jamo that OCR frequently confuses on small game fonts
_CONFUSABLE_JAMO_PAIRS: set[frozenset[str]] = {
    frozenset(("ㅓ", "ㅕ")),
    frozenset(("ㅏ", "ㅑ")),
    frozenset(("ㅗ", "ㅛ")),
    frozenset(("ㅜ", "ㅠ")),
    frozenset(("ㅐ", "ㅔ")),
    frozenset(("ㅒ", "ㅖ")),
    frozenset(("ㅐ", "ㅏ")),
    frozenset(("ㅔ", "ㅓ")),
    frozenset(("ㅓ", "ㅏ")),
    frozenset(("ㅡ", "ㅜ")),
    frozenset(("ㅡ", "ㅗ")),
    frozenset(("ㅡ", "ㅣ")),
    frozenset(("ㄷ", "ㅌ")),
    frozenset(("ㄷ", "ㄴ")),
    frozenset(("ㄹ", "ㅌ")),
    frozenset(("ㄹ", "ㄷ")),
    frozenset(("ㄹ", "ㄴ")),
    frozenset(("ㄹ", "ㅁ")),
    frozenset(("ㅁ", "ㅂ")),
    frozenset(("ㅂ", "ㅍ")),
    frozenset(("ㄱ", "ㅋ")),
    frozenset(("ㄱ", "ㄲ")),
    frozenset(("ㄷ", "ㄸ")),
    frozenset(("ㅂ", "ㅃ")),
    frozenset(("ㅅ", "ㅆ")),
    frozenset(("ㅈ", "ㅉ")),
    frozenset(("ㅈ", "ㅊ")),
    frozenset(("ㅅ", "ㅈ")),
    frozenset(("ㅇ", "ㅁ")),
    frozenset(("ㅇ", "ㅎ")),
    frozenset(("ㅇ", "ㄴ")),
    frozenset(("ㄴ", "ㄱ")),
    frozenset(("ㅋ", "ㅌ")),
}

_KO_LOOKALIKE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[0Oo]H", re.IGNORECASE), "애"),
    (re.compile(r"EI"), "티"),
    (re.compile(r"E1"), "티"),
    (re.compile(r"E(?=[가-힣])"), "티"),
    (re.compile(r"(?<=[가-힣])E\b"), "트"),
    (re.compile(r"(?<=[가-힣])[0O](?=[가-힣]|$)"), "아"),
    (re.compile(r"[「」『』\[\](){}<>|!¡·•`´'\".,~_+=*\\/]"), ""),
)


def decompose_hangul_jamo(text: str) -> str:
    """Decompose Hangul syllables into Jamo sequence (preserving Latin/digits lowercase)."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            cho = _CHO[idx // 588]
            jung = _JUNG[(idx % 588) // 28]
            jong = _JONG[idx % 28]
            out.append(cho)
            out.append(_JAMO_EXPAND.get(jung, jung))
            if jong:
                out.append(_JAMO_EXPAND.get(jong, jong))
        elif ch.isalnum():
            out.append(ch.lower())
    return "".join(out)


def _normalize_ocr_text(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    has_hangul = any(0xAC00 <= ord(c) <= 0xD7A3 or 0x3131 <= ord(c) <= 0x318E for c in s)
    if has_hangul:
        for pat, repl in _KO_LOOKALIKE_SUBS:
            s = pat.sub(repl, s)
    else:
        s = re.sub(r"[「」『』\[\](){}<>|!·•`´'\",~_+=*\\/]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _compact_key(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def jamo_weighted_similarity(a: str, b: str) -> float:
    """Normalized similarity in [0, 1] using Jamo-weighted edit distance."""
    ja = decompose_hangul_jamo(a)
    jb = decompose_hangul_jamo(b)
    if not ja or not jb:
        return 0.0
    if ja == jb:
        return 1.0
    la, lb = len(ja), len(jb)
    # Fast upper-bound rejection when lengths differ wildly
    if max(la, lb) > 2.4 * min(la, lb) + 4:
        return 0.0
    prev = [float(j) for j in range(lb + 1)]
    for i, ca in enumerate(ja, start=1):
        curr = [float(i)] + [0.0] * lb
        for j, cb in enumerate(jb, start=1):
            if ca == cb:
                sub_cost = 0.0
            elif frozenset((ca, cb)) in _CONFUSABLE_JAMO_PAIRS:
                sub_cost = 0.30
            else:
                sub_cost = 1.0
            curr[j] = min(
                prev[j] + 0.90,       # deletion
                curr[j - 1] + 0.90,   # insertion
                prev[j - 1] + sub_cost,
            )
        prev = curr
    dist = prev[lb]
    denom = max(la, lb)
    return max(0.0, 1.0 - dist / max(1.0, float(denom)))


class OperatorNameMatcher:
    """Fuzzy matcher mapping noisy Korean/English OCR strings to `OperatorStats`."""

    def __init__(self, operators: Sequence[OperatorStats]):
        self.operators = list(operators)
        self._exact_kr: dict[str, OperatorStats] = {}
        self._exact_en: dict[str, OperatorStats] = {}
        self._entries: list[tuple[OperatorStats, str, str, str]] = []  # (op, kr_compact, kr_jamo, en_compact)

        for op in self.operators:
            kr_c = _compact_key(op.name)
            en_c = _compact_key(op.appellation or "")
            if kr_c:
                self._exact_kr.setdefault(kr_c, op)
            if en_c:
                self._exact_en.setdefault(en_c, op)
            self._entries.append((op, kr_c, decompose_hangul_jamo(op.name), en_c))

    def match(
        self,
        raw_text: str,
        *,
        isolated_card: bool = True,
        min_score: float = 0.62,
    ) -> tuple[OperatorStats | None, float]:
        """Match `raw_text` to the best `OperatorStats`, returning `(op, confidence)`."""
        norm = _normalize_ocr_text(raw_text)
        key = _compact_key(norm)
        if not key:
            return (None, 0.0)

        # 1. Exact Korean / English match
        if key in self._exact_kr:
            op = self._exact_kr[key]
            # Avoid false positives on 1-char Latin noise in freeform mode
            if not isolated_card and len(key) <= 1 and key.isascii():
                return (None, 0.0)
            return (op, 1.0)
        if key in self._exact_en:
            op = self._exact_en[key]
            if not isolated_card and len(key) <= 1 and key.isascii():
                return (None, 0.0)
            return (op, 0.99)

        has_hangul = any(0xAC00 <= ord(c) <= 0xD7A3 for c in norm)
        # Special guard for 1-character queries:
        # On an isolated Arknights card footer, OCR may read '첸' as '전' or '챈' or '원'.
        # Allow a high-threshold Jamo match against 1-char Korean operators ONLY on isolated cards.
        if len(key) == 1:
            if not isolated_card:
                return (None, 0.0)
            if has_hangul:
                best_op: OperatorStats | None = None
                best_sc = 0.0
                for op, kr_c, _jamo, _en_c in self._entries:
                    if len(kr_c) != 1:
                        continue
                    sc = jamo_weighted_similarity(key, kr_c)
                    if sc > best_sc:
                        best_sc = sc
                        best_op = op
                if best_op is not None and best_sc >= 0.72:
                    return (best_op, round(best_sc * 0.92, 3))
            return (None, 0.0)

        # 2. Truncated prefix match (e.g. '실버이' -> '실버애쉬', '가비알 디 인빈서를' -> '가비알 디 인빈서블')
        best_op = None
        best_sc = 0.0
        q_jamo = decompose_hangul_jamo(norm)
        is_latin_only = key.isascii() and not has_hangul

        for op, kr_c, kr_jamo, en_c in self._entries:
            sc = 0.0
            if has_hangul and kr_c:
                # Full Jamo weighted similarity
                sc_full = jamo_weighted_similarity(norm, op.name)
                sc = sc_full
                # Prefix boost when OCR clipped the final 1-2 chars on the right card edge
                if isolated_card and len(key) >= 2 and len(kr_c) > len(key) and len(kr_c) <= len(key) + 3:
                    sc_pref = jamo_weighted_similarity(key, kr_c[: len(key)])
                    if sc_pref >= 0.85:
                        sc = max(sc, sc_pref * 0.90)
                # Long alter name prefix match (e.g. '니어 더 래디언돈 나이돈' or truncated '스카디 더 커럽...')
                if len(kr_c) >= 7 and len(key) >= 4:
                    head_len = min(len(kr_c), len(key) + 2)
                    sc_head = jamo_weighted_similarity(key, kr_c[:head_len])
                    sc = max(sc, sc_head * 0.95)
                # Slight bonus if character length matches closely
                if len(kr_c) == len(key):
                    sc = min(0.99, sc + 0.03)
                # Guard: short 2-char Korean operator names shouldn't loosely swallow unrelated 3+ char words
                if len(kr_c) <= 2 and abs(len(kr_c) - len(key)) >= 2:
                    sc *= 0.65
            elif is_latin_only and en_c:
                # Strict guard: 1-2 char Latin strings must NOT loosely fuzzy-match longer names (e.g. 'aE' -> 'Haze')
                if len(key) <= 2:
                    sc = 1.0 if key == en_c else 0.0
                else:
                    sc = SequenceMatcher(None, key, en_c).ratio()
                    if len(en_c) <= 2 and key != en_c:
                        sc *= 0.5
            elif en_c:
                # Mixed Korean+Latin fallback (e.g. '로즈몬E스' after partial normalization)
                sc_kr = jamo_weighted_similarity(norm, op.name) if kr_c else 0.0
                sc_en = SequenceMatcher(None, key, en_c).ratio() if en_c else 0.0
                sc = max(sc_kr, sc_en)

            if sc > best_sc:
                best_sc = sc
                best_op = op

        # Stricter threshold for very short target names in freeform mode
        eff_min = min_score
        if best_op is not None and len(_compact_key(best_op.name)) <= 2:
            eff_min = max(eff_min, 0.78 if isolated_card else 0.88)

        if best_op is not None and best_sc >= eff_min:
            return (best_op, round(min(0.99, best_sc), 3))
        return (None, 0.0)


# ------------------------------------------------------------------ Windows Native WinRT OCR Batch Helper
_WINRT_BATCH_PS = r"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}
[Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null

$avail = @([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag })
$engKo = $null
$engEn = $null
foreach ($tag in $avail) {
    if ($null -eq $engKo -and ($tag -eq 'ko' -or $tag -like 'ko-*')) {
        $engKo = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage((New-Object Windows.Globalization.Language($tag)))
    }
    if ($null -eq $engEn -and ($tag -eq 'en-US' -or $tag -like 'en-*')) {
        $engEn = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage((New-Object Windows.Globalization.Language($tag)))
    }
}
if ($null -eq $engKo) { $engKo = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
if ($null -eq $engEn) { $engEn = $engKo }

$mode = $args[0]
$listFile = $args[1]
$paths = @(Get-Content -Encoding UTF8 $listFile | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
$results = @()

foreach ($rawP in $paths) {
    $p = [string]$rawP
    $bytes = [System.IO.File]::ReadAllBytes($p)
    $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $writer = New-Object Windows.Storage.Streams.DataWriter($stream)
    $writer.WriteBytes($bytes)
    $null = Await ($writer.StoreAsync()) ([uint32])
    $stream.Seek(0)
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])

    if ($mode -eq 'words') {
        $words = @()
        $rko = Await ($engKo.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        foreach ($line in $rko.Lines) {
            foreach ($w in @($line.Words)) {
                $r = $w.BoundingRect
                $words += @{
                    text = $w.Text
                    x = [math]::Round($r.X, 1)
                    y = [math]::Round($r.Y, 1)
                    w = [math]::Round($r.Width, 1)
                    h = [math]::Round($r.Height, 1)
                }
            }
        }
        $results += @{ path = $p; text = $rko.Text; words = $words }
    } elseif ($mode -eq 'lines') {
        $linesKo = @()
        if ($null -ne $engKo) {
            $rko = Await ($engKo.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            foreach ($line in $rko.Lines) {
                $ws = @($line.Words)
                if ($ws.Count -gt 0) {
                    $minY = ($ws | ForEach-Object { [double]$_.BoundingRect.Y } | Measure-Object -Minimum).Minimum
                    $maxY = ($ws | ForEach-Object { [double]$_.BoundingRect.Y + [double]$_.BoundingRect.Height } | Measure-Object -Maximum).Maximum
                    $linesKo += @{ text = $line.Text; y = [math]::Round(($minY + $maxY) * 0.5, 1) }
                }
            }
        }
        $linesEn = @()
        if ($null -ne $engEn) {
            $ren = Await ($engEn.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            foreach ($line in $ren.Lines) {
                $ws = @($line.Words)
                if ($ws.Count -gt 0) {
                    $minY = ($ws | ForEach-Object { [double]$_.BoundingRect.Y } | Measure-Object -Minimum).Minimum
                    $maxY = ($ws | ForEach-Object { [double]$_.BoundingRect.Y + [double]$_.BoundingRect.Height } | Measure-Object -Maximum).Maximum
                    $linesEn += @{ text = $line.Text; y = [math]::Round(($minY + $maxY) * 0.5, 1) }
                }
            }
        }
        $results += @{ path = $p; lines_ko = $linesKo; lines_en = $linesEn }
    } else {
        $txtKo = ''
        $txtEn = ''
        if ($null -ne $engKo) {
            $rko = Await ($engKo.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $txtKo = $rko.Text
        }
        if ($mode -eq 'both' -or [string]::IsNullOrWhiteSpace($txtKo)) {
            if ($null -ne $engEn) {
                $ren = Await ($engEn.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                $txtEn = $ren.Text
            }
        }
        $results += @{ path = $p; ko = $txtKo; en = $txtEn }
    }
    $bitmap.Dispose()
    $stream.Dispose()
}
ConvertTo-Json -InputObject @($results) -Depth 5 -Compress
"""


def is_windows_ocr_available() -> bool:
    """Return True if Windows native WinRT OCR is usable on this host."""
    return is_winrt_ocr_supported()


def _run_winrt_ocr_batch(
    image_paths: Sequence[str],
    *,
    mode: str = "card",
    timeout_sec: int = 45,
) -> list[dict]:
    """Run Windows native WinRT OCR on a batch of image paths via the keep-alive worker."""
    if not image_paths or not is_windows_ocr_available():
        return []
    return run_winrt_ocr_paths(image_paths, mode=mode, timeout_sec=float(timeout_sec))


def _run_winrt_ocr_images(
    images: Sequence[np.ndarray],
    *,
    mode: str = "card",
    timeout_sec: int = 45,
) -> list[dict]:
    """Run Windows native WinRT OCR directly on in-memory OpenCV arrays (zero temp disk I/O)."""
    if not images or not is_windows_ocr_available():
        return []
    return run_winrt_ocr_images(images, mode=mode, timeout_sec=float(timeout_sec))


# ------------------------------------------------------------------ Image Loading (Unicode-safe)
def load_image_bgr(path: str | Path) -> np.ndarray | None:
    """Load an image file (handling Korean/Unicode paths on Windows safely)."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = np.fromfile(str(p), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ------------------------------------------------------------------ Arknights Card Grid Detector
def detect_arknights_card_grid(img_bgr: np.ndarray) -> list[DetectedCard]:
    """Detect the 2-row Arknights in-game operator roster card grid.

    Returns an empty list if the image does not match the Arknights roster card layout
    (triggering freeform spatial OCR fallback).
    """
    H, W = img_bgr.shape[:2]
    if H < 240 or W < 360:
        return []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Arknights operator list has a top navigation bar (~0..12% height) and 2 rows of tall cards
    # separated by a bright light-gray/white horizontal background gap (>185 luminance).
    y_start = int(H * 0.10)
    row_gap = (gray > 185).mean(axis=1) > 0.60
    raw_segs: list[tuple[int, int]] = []
    seg_s: int | None = None
    for y in range(y_start, H):
        if not row_gap[y] and seg_s is None:
            seg_s = y
        elif row_gap[y] and seg_s is not None:
            if y - seg_s > H * 0.17:
                raw_segs.append((seg_s, y))
            seg_s = None
    if seg_s is not None and (H - seg_s) > H * 0.17:
        raw_segs.append((seg_s, H))

    if not raw_segs or len(raw_segs) > 4:
        return []

    # Refine each row's exact card top (dark header bar) & exact dark footer bottom
    row_bounds: list[tuple[int, int]] = []
    ref_h: int | None = None
    top_search_px = max(4, int(H * 0.015))
    bot_lo_pad = max(8, int(H * 0.018))
    bot_hi_pad = max(6, int(H * 0.015))
    for sy1, sy2 in raw_segs:
        ry1 = sy1
        # Keep card top tightly anchored near the bright-gap -> card transition
        # (prevents bright 6★ golden stars on crisp HD displays from jumping ry1 down into the portrait!)
        for y in range(sy1, min(sy2, sy1 + top_search_px)):
            if (gray[y] < 150).mean() >= 0.38:
                ry1 = y
                break
        if ref_h is not None:
            # Subsequent rows share identical card height with Row 0 (avoids extending into bottom screen shadow)
            ry2 = min(H, ry1 + ref_h)
            # Fine-tune within a resolution-proportional window around ry1 + ref_h for exact dark footer bottom
            lo_f = max(ry1 + int(ref_h * 0.90), ry2 - bot_lo_pad)
            hi_f = min(H, ry2 + bot_hi_pad)
            dark_near = [y for y in range(lo_f, hi_f) if (gray[y] < 85).mean() >= 0.40]
            if dark_near:
                ry2 = min(H, dark_near[-1] + 2)
        else:
            search_lo = ry1 + int(H * 0.25)
            search_hi = min(sy2, ry1 + int(H * 0.44))
            dark_rows = [y for y in range(search_lo, search_hi) if (gray[y] < 85).mean() >= 0.40]
            ry2 = min(H, dark_rows[-1] + 2) if dark_rows else sy2
        if ry2 - ry1 < H * 0.18:
            continue
        if ref_h is None:
            ref_h = ry2 - ry1
        row_bounds.append((ry1, ry2))

    if not row_bounds:
        return []

    # Detect uniform card columns from Row 0 (where gaps between cards are cleanest)
    ry1_0, ry2_0 = row_bounds[0]
    ch0 = ry2_0 - ry1_0
    foot0 = gray[ry1_0 + int(ch0 * 0.87) : ry2_0, :]
    topb0 = gray[ry1_0 + 2 : ry1_0 + max(4, int(ch0 * 0.08)), :]
    mid0 = gray[ry1_0 + int(ch0 * 0.12) : ry1_0 + int(ch0 * 0.65), :]

    in_card = (
        (np.percentile(foot0, 15, axis=0) < 86) | (np.percentile(topb0, 20, axis=0) < 86)
    ) & ((mid0 > 190).mean(axis=0) < 0.82)

    cols: list[tuple[int, int]] = []
    cs: int | None = None
    min_card_w = max(36, int(ch0 * 0.34))
    max_card_w = int(ch0 * 0.72)
    for x, v in enumerate(in_card):
        if v and cs is None:
            cs = x
        elif not v and cs is not None:
            if x - cs >= min_card_w:
                cols.append((cs, x))
            cs = None
    if cs is not None and (W - cs) >= min_card_w:
        cols.append((cs, W))

    # Filter / trim leftmost partial margin and split any accidentally merged double-wide column
    if len(cols) >= 2:
        widths = [b - a for a, b in cols if (b - a) <= max_card_w]
        med_w = int(np.median(widths)) if widths else int(ch0 * 0.48)
        refined: list[tuple[int, int]] = []
        for a, b in cols:
            w = b - a
            if a == 0 and w > med_w * 1.05 and w < med_w * 1.75:
                refined.append((max(0, b - med_w), b))
            elif w > med_w * 1.75:
                # Split merged adjacent cards using uniform pitch estimate
                n_split = max(2, int(round(w / max(1.0, float(med_w) * 1.12))))
                step = w / float(n_split)
                for k in range(n_split):
                    sa = int(round(a + k * step))
                    sb = min(b, sa + med_w)
                    if sb - sa >= min_card_w:
                        refined.append((sa, sb))
            elif w <= max_card_w * 1.15:
                refined.append((a, b))
        cols = refined

    if len(cols) < 2:
        return []

    # Validate card aspect ratio (Arknights portrait card w/h ≈ 0.45..0.55) and width uniformity
    widths_final = [b - a for a, b in cols]
    med_cw = float(np.median(widths_final))
    aspect = med_cw / max(1.0, float(ch0))
    if not (0.35 <= aspect <= 0.65):
        return []
    if len(widths_final) >= 3 and (float(np.std(widths_final)) / max(1.0, med_cw)) > 0.16:
        return []

    # Expand right edge slightly (+3.5% of card width) so right-aligned footer names are never clipped
    pad_r = max(2, int(round(med_cw * 0.035)))
    padded_cols: list[tuple[int, int]] = []
    for idx_c, (x1, x2) in enumerate(cols):
        next_x1 = cols[idx_c + 1][0] - 2 if (idx_c + 1) < len(cols) else W
        padded_cols.append((max(0, x1 - 1), min(W, next_x1, x2 + pad_r)))

    # Collect valid cards across all rows (skipping empty trailing slots on the final scrolled page)
    cards: list[DetectedCard] = []
    for ri, (ry1, ry2) in enumerate(row_bounds):
        ch = ry2 - ry1
        for ci, (x1, x2) in enumerate(padded_cols):
            foot = gray[ry1 + int(ch * 0.88) : ry2, x1 + 2 : max(x1 + 3, x2 - 2)]
            if foot.size == 0:
                continue
            # A real Arknights operator card ALWAYS has a solid dark footer bar
            if float(np.percentile(foot, 25)) > 88.0:
                continue
            cards.append(DetectedCard(row_idx=ri, col_idx=ci, x1=x1, y1=ry1, x2=x2, y2=ry2))
    return cards


# ------------------------------------------------------------------ Card Crop Preprocessors
def _prep_card_name_strip(
    gray: np.ndarray,
    card: DetectedCard,
    *,
    binary: bool = False,
    tight_x: bool = False,
    target_h: float = 56.0,
    white_on_black: bool = False,
) -> np.ndarray:
    """Extract a clean operator name strip (without bottom background shadow bar)."""
    H, W = gray.shape[:2]
    ch = card.y2 - card.y1
    ny1 = card.y1 + int(ch * 0.895)
    ny2 = min(H, card.y2 + 1)
    nx1 = max(0, card.x1 + 1)
    nx2 = min(W, card.x2)
    crop = gray[ny1:ny2, nx1:nx2]
    if crop.size == 0:
        return np.full((48, 160), 0 if white_on_black else 255, dtype=np.uint8)

    # Trim any bottom bright background gap rows below the solid dark footer bar.
    # Use 15th percentile (not median) so dense long white names like '가비알 디 인빈서블' are never cut!
    cut = crop.shape[0]
    for r in range(max(1, crop.shape[0] // 2), crop.shape[0]):
        if float(np.percentile(crop[r], 15)) > 105.0:
            cut = r
            break
    crop = crop[: max(6, cut), :]

    if tight_x:
        bright_cols = np.where((crop > 135).any(axis=0))[0]
        if bright_cols.size >= 4:
            bx1 = max(0, int(bright_cols[0]) - 4)
            bx2 = min(crop.shape[1], int(bright_cols[-1]) + 5)
            crop = crop[:, bx1:bx2]

    scale = max(1.5, min(4.5, target_h / max(1.0, float(crop.shape[0]))))
    up = cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if white_on_black:
        norm = np.clip((up.astype(np.float32) - 42.0) * (255.0 / 165.0), 0, 255).astype(np.uint8)
        return norm
    if binary:
        _, b_inv = cv2.threshold(up, 138, 255, cv2.THRESH_BINARY_INV)
        return b_inv
    inv = 255 - up
    inv = np.where(inv > 180, 255, inv).astype(np.uint8)
    return inv


def _build_stitched_sheet(
    strips: Sequence[np.ndarray],
    *,
    slot_h: int = 68,
    slot_w: int = 460,
    pad: int = 36,
    bg_value: int = 255,
) -> tuple[np.ndarray, int, int]:
    """Stack clean name strips vertically on a uniform-background sheet with fixed slot pitch.

    Returns `(sheet_gray, pad_top, slot_step)`.
    """
    slot_step = slot_h + pad
    total_h = max(slot_step + pad, len(strips) * slot_step + pad)
    sheet = np.full((total_h, slot_w + 120), bg_value, dtype=np.uint8)
    for idx, strip in enumerate(strips):
        sh, sw = strip.shape[:2]
        if sh <= 0 or sw <= 0:
            continue
        sc = min(slot_h / float(sh), slot_w / float(sw))
        rz = cv2.resize(strip, (max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))), interpolation=cv2.INTER_AREA)
        rh, rw = rz.shape[:2]
        sy = pad + idx * slot_step + (slot_h - rh) // 2
        sheet[sy : sy + rh, 60 : 60 + rw] = rz
    return (sheet, pad, slot_step)


def _assign_lines_to_slots(
    lines: Sequence[dict],
    slot_count: int,
    pad_top: int,
    slot_step: int,
) -> list[str]:
    """Map OCR line records `{'text', 'y'}` onto fixed vertical contact-sheet slots."""
    buckets: list[list[str]] = [[] for _ in range(slot_count)]
    for ln in lines:
        txt = str(ln.get("text") or "").strip()
        if not txt:
            continue
        cy = float(ln.get("y", 0.0))
        slot = int(math.floor((cy - (pad_top - slot_step * 0.25)) / float(slot_step)))
        if 0 <= slot < slot_count:
            buckets[slot].append(txt)
    return [" ".join(b).strip() for b in buckets]


def _has_full_gold_max_ring(l_hsv: np.ndarray) -> bool:
    """Return True if the full LV circle ROI displays Arknights' full 360° golden MAX-LEVEL ring.

    In Arknights, the golden EXP ring fills clockwise starting from 12 o'clock:
    - Partial non-max EXP arcs (e.g. Lv40) only illuminate the right arc (`L ≈ 0.00`).
    - MAX-LEVEL badges (e.g. E2 Lv90 / E2 Lv80 / E2 Lv70 / E1 Lv55) complete the entire
      360° circle, illuminating TOP (`10..2 o'clock`), LEFT (`8..11 o'clock`), and RIGHT (`2..5 o'clock`).
    (The very bottom rim sits flush against the dark footer bar, so checking TOP + TOP-LEFT + LEFT + RIGHT
    is far more accurate than checking the bottom strip.)
    """
    h, w = l_hsv.shape[:2]
    if h < 10 or w < 10:
        return False
    gold = (
        (l_hsv[:, :, 0] >= 12)
        & (l_hsv[:, :, 0] <= 42)
        & (l_hsv[:, :, 1] >= 75)
        & (l_hsv[:, :, 2] >= 95)
    )
    if float(gold.mean()) < 0.068:
        return False
    top_ok = float(gold[: max(2, h // 3), :].mean()) >= 0.11
    top_left_ok = float(gold[: max(2, h // 2), : max(2, w // 2)].mean()) >= 0.075
    left_ok = float(gold[:, : max(2, w // 4)].mean()) >= 0.050
    right_ok = float(gold[:, (w * 3) // 4 :].mean()) >= 0.070
    return top_ok and top_left_ok and left_ok and right_ok


def _has_card_full_gold_max_ring(hsv: np.ndarray, card: DetectedCard) -> bool:
    """Inspect the full LV badge circle (`y: 0.725..0.908, x: 0.01..0.41`) for a complete 360° gold ring."""
    H, W = hsv.shape[:2]
    cw = card.x2 - card.x1
    ch = card.y2 - card.y1
    gy1 = card.y1 + int(ch * 0.725)
    gy2 = min(H, card.y1 + int(ch * 0.908))
    gx1 = max(0, card.x1 + int(cw * 0.01))
    gx2 = min(W, card.x1 + int(cw * 0.41))
    if gy2 <= gy1 or gx2 <= gx1:
        return False
    return _has_full_gold_max_ring(hsv[gy1:gy2, gx1:gx2])


def _clean_lv_digit_binary(
    l_gray: np.ndarray,
    l_hsv: np.ndarray,
    *,
    val_thresh: int = 132,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Build a crisp black-on-white binary image of LV digits with border-ring arcs removed.

    Normalizes target crop height to ~92px across ALL screen resolutions (720p..4K) so HD thin
    Arknights LV fonts are never over-upscaled into brittle ultra-thin strokes.

    Returns `(padded_binary_img, sorted_digit_boxes)` where each box is `(x, y, w, h)` in normalized coords.
    """
    # Soft yellow-ring suppression: ONLY remove clearly golden-yellow ring pixels (H 13..42, S >= 105, V < 238)
    # so JPEG yellow chroma bleed onto bright white '0' edges (V >= 200, S ~ 80..100) NEVER erases the right arc of '0'!
    is_gold_ring = (
        (l_hsv[:, :, 0] >= 13)
        & (l_hsv[:, :, 0] <= 42)
        & (l_hsv[:, :, 1] >= 105)
        & (l_gray < 238)
    )
    # Also suppress any strongly chromatic non-white pixels (e.g. red/cyan/blue accents)
    is_chroma_noise = (l_hsv[:, :, 1] >= 125) & (l_gray < 225)
    white_only = np.where(~(is_gold_ring | is_chroma_noise) & (l_gray > 95), l_gray, 0).astype(np.uint8)

    # Consistent ~92px height across 720p, 1080p, 1440p, and 4K displays
    scale = max(1.0, min(5.0, 92.0 / max(1.0, float(white_only.shape[0]))))
    interp = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA
    lup = cv2.resize(white_only, (0, 0), fx=scale, fy=scale, interpolation=interp)
    _, fg = cv2.threshold(lup, val_thresh, 255, cv2.THRESH_BINARY)

    uh, uw = fg.shape[:2]
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg)

    # Filter out thin outer circle border arcs touching the far left/right edges or tiny specks
    kept_mask = np.zeros_like(fg)
    digit_boxes: list[tuple[int, int, int, int]] = []
    min_h = max(14, int(uh * 0.32))
    min_area = max(35, int(uh * uw * 0.008))
    for i in range(1, n_lbl):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if bh < min_h or area < min_area:
            continue
        # Reject sliver border arcs hugging the extreme left/right crop edges
        if (bx <= 2 or (bx + bw) >= uw - 2) and bw < max(10, int(bh * 0.28)):
            continue
        # Reject tiny 'LV' letters near the very top if they leaked into the crop
        if (by + bh) <= int(uh * 0.42) and bh < int(uh * 0.38):
            continue
        kept_mask[labels == i] = 255
        digit_boxes.append((bx, by, bw, bh))

    digit_boxes.sort(key=lambda b: b[0])
    if digit_boxes:
        x_min = min(b[0] for b in digit_boxes)
        y_min = min(b[1] for b in digit_boxes)
        x_max = max(b[0] + b[2] for b in digit_boxes)
        y_max = max(b[1] + b[3] for b in digit_boxes)
        tight = kept_mask[y_min:y_max, x_min:x_max]
        inv = 255 - tight
    else:
        inv = 255 - fg

    padded = cv2.copyMakeBorder(inv, 26, 26, 28, 28, cv2.BORDER_CONSTANT, value=255)
    return (padded, digit_boxes)


def _digit_has_nine_bowl(
    bin_inv: np.ndarray,
    box: tuple[int, int, int, int],
    x0: int,
    y0: int,
) -> bool:
    """Return True if the isolated digit blob has the closed upper oval bowl of `'9'` (not open `'7'`).

    Verified 18/18 True on authentic Arknights `'90'` cards and 0/3 False on `'70'` across fonts:
    - `'7'` is open on the upper-left (`ul_dens ≈ 0.00`, `0` upper holes).
    - `'9'` has an enclosed upper-half hole (`cy <= 0.60 * h`) and/or strong upper-left bowl stroke (`>= 0.24`).
    """
    bx, by, bw, bh = box
    if bh < 10 or bw < 6:
        return False
    # Single digit '9' always has compact single-glyph aspect ratio (reject merged ring / 2-digit blobs!)
    aspect = bw / float(bh)
    if not (0.30 <= aspect <= 0.92):
        return False
    rx1 = 28 + (bx - x0)
    ry1 = 26 + (by - y0)
    sub = bin_inv[max(0, ry1 - 2) : ry1 + bh + 2, max(0, rx1 - 2) : rx1 + bw + 2]
    if sub.size == 0 or bh < 10 or bw < 6:
        return False
    fg = (sub < 128).astype(np.uint8) * 255
    sh, sw = fg.shape[:2]

    # 1. Enclosed white hole in upper 60% of the digit (RETR_CCOMP child contour)
    contours, hier = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is not None:
        min_hole_area = max(10.0, sh * sw * 0.018)
        for idx, hinfo in enumerate(hier[0]):
            if hinfo[3] != -1:
                if cv2.contourArea(contours[idx]) >= min_hole_area:
                    _hx, hy, _hw, hh = cv2.boundingRect(contours[idx])
                    if (hy + hh * 0.5) <= sh * 0.60:
                        return True

    # 2. Upper-left bowl stroke density (rows 20%..48%, cols 0%..35%): '7' is ~0.00, '9' is >=0.28
    ul = fg[int(sh * 0.20) : int(sh * 0.48), : max(2, int(sw * 0.35))]
    if ul.size > 0 and float((ul > 0).mean()) >= 0.24:
        return True
    return False


def _extract_card_level(
    img_bgr: np.ndarray,
    gray: np.ndarray,
    hsv: np.ndarray,
    card: DetectedCard,
    tess_cmd: str | None,
    *,
    op: OperatorStats | None = None,
) -> tuple[int | None, str]:
    """Extract the integer level from the card's bottom-left `LV` circle.

    Prevents both `90 -> 9` trailing-zero drops AND `90 -> 70` thin-font misreads via:
      1. Resolution-normalized ~92px digit crop across 720p..4K + wider ROI (`0.02..0.44 * cw`)
      2. Soft yellow-ring suppression preserving JPEG-fringed bright white edges on `0`
      3. Connected-component 2-digit blob inspection + softer-threshold (`114`) + per-digit `--psm 10` fallback
      4. Upper-bowl geometric `'9'` vs `'7'` disambiguation (`_digit_has_nine_bowl`)
      5. Full 360° golden MAX-LEVEL ring cross-check (operator-aware, never fabricating invalid 6★ `70`)
    """
    H, W = gray.shape[:2]
    cw = card.x2 - card.x1
    ch = card.y2 - card.y1

    # Wider horizontal span (0.02..0.44) prevents clipping the right edge of '0' in '90'
    ly1 = card.y1 + int(ch * 0.775)
    ly2 = min(H, card.y1 + int(ch * 0.908))
    lx1 = max(0, card.x1 + int(cw * 0.02))
    lx2 = min(W, card.x1 + int(cw * 0.44))
    l_hsv = hsv[ly1:ly2, lx1:lx2]
    l_gray = gray[ly1:ly2, lx1:lx2]
    if l_gray.size == 0:
        return (None, "")

    full_gold_ring = _has_card_full_gold_max_ring(hsv, card)

    # Try primary threshold (130) + softer threshold (114) when needed to keep thin '9' loops intact
    lpad, digit_boxes = _clean_lv_digit_binary(l_gray, l_hsv, val_thresh=130)
    has_two_digit_geometry = len(digit_boxes) >= 2
    if not has_two_digit_geometry and len(digit_boxes) == 1:
        _bx, _by, bw, bh = digit_boxes[0]
        if bw / max(1.0, float(bh)) >= 0.95:
            has_two_digit_geometry = True

    # Primary ultrafast in-process LV digit recognizer (<1ms/card, zero subprocesses, no Tesseract required)
    cands: list[tuple[int, str]] = []
    fast_cands: list[tuple[int, float, str]] = []
    lv_rec = get_default_lv_recognizer()
    fast_best_conf = 0.0

    def _boxes_overlap_x(boxes: Sequence[tuple[int, int, int, int]]) -> bool:
        return len(boxes) >= 2 and (boxes[0][0] + boxes[0][2]) > boxes[1][0]

    def _run_fast_lv(bin_img: np.ndarray, boxes: Sequence[tuple[int, int, int, int]]) -> None:
        nonlocal fast_best_conf
        fv, fconf, fraw = lv_rec.recognize_from_padded_binary(bin_img, boxes)
        if fv is not None:
            # Penalize overlapping/fused boxes so cleaner threshold pass wins
            eff_conf = fconf - (0.14 if _boxes_overlap_x(boxes) else 0.0)
            fast_cands.append((fv, eff_conf, fraw))
            if eff_conf > fast_best_conf:
                fast_best_conf = eff_conf

    _run_fast_lv(lpad, digit_boxes)
    if fast_best_conf < 0.88 or _boxes_overlap_x(digit_boxes):
        lpad_hi_f, boxes_hi_f = _clean_lv_digit_binary(l_gray, l_hsv, val_thresh=152)
        _run_fast_lv(lpad_hi_f, boxes_hi_f)
    if fast_best_conf < 0.82 or any(v in (7, 70) for v, _, _ in fast_cands):
        lpad_soft_f, boxes_soft_f = _clean_lv_digit_binary(l_gray, l_hsv, val_thresh=114)
        _run_fast_lv(lpad_soft_f, boxes_soft_f)

    # Keep the highest-confidence in-process reading(s) (preferring 2-digit when geometry/ring indicates 2 digits)
    if fast_cands:
        fast_two = [fc for fc in fast_cands if fc[0] >= 10]
        if fast_two:
            best_fc = max(fast_two, key=lambda x: x[1])
            cands.append((best_fc[0], best_fc[2]))
        else:
            best_fc = max(fast_cands, key=lambda x: x[1])
            cands.append((best_fc[0], best_fc[2]))

    two_digit_cands = [c for c in cands if c[0] >= 10]
    suspicious_seven = any(c[0] in (7, 70) for c in cands) and not any(c[0] == 90 for c in cands)

    # Only fall back to external Tesseract subprocesses if the in-process recognizer was uncertain
    need_tess_fallback = (
        not cands
        or fast_best_conf < 0.65
        or (not two_digit_cands and (has_two_digit_geometry or full_gold_ring))
    )
    if need_tess_fallback and tess_cmd and pytesseract is not None:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd

        def _run_tess(bin_img: np.ndarray, psms: tuple[int, ...]) -> None:
            for psm in psms:
                raw = pytesseract.image_to_string(
                    bin_img,
                    config=f"--psm {psm} -c tessedit_char_whitelist=0123456789",
                ).strip()
                for m in re.finditer(r"(\d{1,2})", raw):
                    val = int(m.group(1))
                    if 1 <= val <= 90:
                        cands.append((val, raw))

        _run_tess(lpad, (7, 8))

        # If primary pass returned '70' or '7' (classic thin-font '9' confusion) or missed 2 digits,
        # run a softer threshold pass (114) that keeps thin curved '9' loops closed!
        two_digit_cands = [c for c in cands if c[0] >= 10]
        suspicious_seven = any(c[0] in (7, 70) for c in cands) and not any(c[0] == 90 for c in cands)
        if suspicious_seven or (not two_digit_cands and (has_two_digit_geometry or full_gold_ring)):
            lpad_soft, boxes_soft = _clean_lv_digit_binary(l_gray, l_hsv, val_thresh=114)
            _run_tess(lpad_soft, (7, 8))
            two_digit_cands = [c for c in cands if c[0] >= 10]

        # If geometry clearly shows 2 digits (e.g. '90') but Tesseract STILL only returned 1 digit (e.g. '9'),
        # run stricter threshold (152) + per-blob single-character (`--psm 10`) OCR pass!
        if not two_digit_cands and (has_two_digit_geometry or full_gold_ring):
            lpad2, digit_boxes2 = _clean_lv_digit_binary(l_gray, l_hsv, val_thresh=152)
            _run_tess(lpad2, (7, 8, 6))
            two_digit_cands = [c for c in cands if c[0] >= 10]

            # Per-digit split OCR when 2 separate connected digit blobs were isolated
            boxes_use = digit_boxes2 if len(digit_boxes2) == 2 else (digit_boxes if len(digit_boxes) == 2 else [])
            if not two_digit_cands and len(boxes_use) == 2:
                src_pad = lpad2 if len(digit_boxes2) == 2 else lpad
                x0 = min(b[0] for b in boxes_use)
                y0 = min(b[1] for b in boxes_use)
                digs: list[str] = []
                for bx, by, bw, bh in boxes_use:
                    rx1 = 28 + (bx - x0)
                    ry1 = 26 + (by - y0)
                    sub = src_pad[max(0, ry1 - 4) : ry1 + bh + 4, max(0, rx1 - 4) : rx1 + bw + 4]
                    if sub.size == 0:
                        continue
                    sub_p = cv2.copyMakeBorder(sub, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
                    d_txt = pytesseract.image_to_string(
                        sub_p,
                        config="--psm 10 -c tessedit_char_whitelist=0123456789",
                    ).strip()
                    dm = re.search(r"(\d)", d_txt)
                    if dm:
                        digs.append(dm.group(1))
                    elif len(digs) == 1 and (bw / max(1.0, float(bh))) >= 0.45:
                        # Second blob failed psm 10 (e.g. slightly chipped '0' ring) — check hollow interior for '0'
                        inner = sub[max(1, sub.shape[0] // 4) : (sub.shape[0] * 3) // 4, max(1, sub.shape[1] // 4) : (sub.shape[1] * 3) // 4]
                        if inner.size > 0 and float((inner > 128).mean()) >= 0.30:
                            digs.append("0")
                if len(digs) == 2:
                    val = int("".join(digs))
                    if 10 <= val <= 90:
                        two_digit_cands.append((val, "".join(digs)))

    def _first_digit_is_geometrically_nine(*, require_two_boxes: bool = False) -> bool:
        # Stay strictly above gray non-max LV ring luminance (~115..120) so circle arcs never leak in
        for thresh in (132, 124):
            p_chk, b_chk = _clean_lv_digit_binary(l_gray, l_hsv, val_thresh=thresh)
            if not b_chk:
                continue
            if require_two_boxes and len(b_chk) < 2:
                continue
            x0_c = min(b[0] for b in b_chk)
            y0_c = min(b[1] for b in b_chk)
            if _digit_has_nine_bowl(p_chk, b_chk[0], x0_c, y0_c):
                return True
        return False

    # Prefer 2-digit candidates whenever 2-digit geometry or full gold ring is present!
    if two_digit_cands:
        # Pick the most frequent / highest valid 2-digit reading
        best_val, best_raw = max(
            two_digit_cands,
            key=lambda c: (sum(1 for x in two_digit_cands if x[0] == c[0]), c[0]),
        )
        # Disambiguate '70' vs '90': if OCR read '70' but digit 1 geometrically has
        # a closed upper '9' oval bowl (impossible on '7'), correct to '90'!
        if best_val == 70 and (op is None or op.max_level >= 90) and _first_digit_is_geometrically_nine(require_two_boxes=True):
            return (90, f"{best_raw}->90(loop)")
        return (best_val, best_raw)

    if cands:
        val, raw = cands[0]
        # Correct thin-font single-digit '7' -> '9' if digit 1 clearly has a '9' bowl
        if val == 7 and _first_digit_is_geometrically_nine():
            val = 9
            raw = f"{raw}->9(loop)"
        # Final safety guard: if a FULL 360° golden MAX-LEVEL ring is verified AND OCR dropped the
        # trailing '0' (e.g. '9' -> 90, '8' -> 80, '7' -> 70, '6' -> 60, '5' -> 50, '3' -> 30), recover it!
        if full_gold_ring and 3 <= val <= 9 and (val * 10) in (30, 40, 50, 60, 70, 80, 90):
            cand_max = val * 10
            # Never turn a misread '7' into impossible 70 on a 6★ (valid max levels are 50/80/90 only!)
            if op is not None:
                valid_caps = sorted({ps.max_level for ps in op.phases})
                if cand_max not in valid_caps:
                    if val == 7 and 90 in valid_caps:
                        cand_max = 90
                    else:
                        cand_max = min(valid_caps, key=lambda c: abs(c - cand_max))
            return (cand_max, f"{raw}->max({cand_max})")
        return (val, raw)

    return (None, "")


# Canonical 2D geometric templates of Arknights' white vector promotion emblems:
# - E2 (14x22): Double parallel wide-winged V chevrons + lower X-feet
# - E1 (9x18):  Compact single X-chevron (does NOT get penalized by white character clothing above it!)
def _build_elite_emblem_templates() -> tuple[np.ndarray, np.ndarray]:
    e2 = np.zeros((14, 22), dtype=np.float32)
    cv2.line(e2, (2, 1), (11, 6), 1.0, 2, cv2.LINE_AA)
    cv2.line(e2, (20, 1), (11, 6), 1.0, 2, cv2.LINE_AA)
    cv2.line(e2, (1, 4), (11, 9), 1.0, 2, cv2.LINE_AA)
    cv2.line(e2, (21, 4), (11, 9), 1.0, 2, cv2.LINE_AA)
    cv2.line(e2, (11, 9), (7, 12), 1.0, 2, cv2.LINE_AA)
    cv2.line(e2, (11, 9), (15, 12), 1.0, 2, cv2.LINE_AA)

    e1 = np.zeros((9, 18), dtype=np.float32)
    cv2.line(e1, (2, 1), (9, 5), 1.0, 2, cv2.LINE_AA)
    cv2.line(e1, (16, 1), (9, 5), 1.0, 2, cv2.LINE_AA)
    cv2.line(e1, (9, 5), (5, 7), 1.0, 2, cv2.LINE_AA)
    cv2.line(e1, (9, 5), (13, 7), 1.0, 2, cv2.LINE_AA)
    return (e1, e2)


_E1_EMBLEM_TPL, _E2_EMBLEM_TPL = _build_elite_emblem_templates()


def _estimate_card_phase(
    gray: np.ndarray,
    hsv: np.ndarray,
    card: DetectedCard,
    op: OperatorStats,
    level: int | None,
) -> tuple[int, bool]:
    """Estimate promotion phase (E0/E1/E2) via 2D emblem template matching + level lower bound.

    Uses normalized cross-correlation (`TM_CCOEFF_NORMED`) against canonical E2 (double-winged V + X)
    and E1 (compact single X-chevron) templates over a generous sliding ROI (`y: 0.52..0.78`), making it
    immune to vertical crop jitter, 6★ golden gradient triangles, AND white character shirts behind E1 badges.

    Returns `(phase, phase_uncertain)`.
    """
    max_p = op.max_phase
    if max_p <= 0:
        return (0, False)

    # 1. Hard mathematical lower bound from level vs phase max_level
    min_phase_from_lv = 0
    if level is not None:
        try:
            e0_cap = op.get_phase_spec(0).max_level
            if level > e0_cap:
                min_phase_from_lv = 1
        except ValueError:
            pass
        if max_p >= 2:
            try:
                e1_cap = op.get_phase_spec(1).max_level
                if level > e1_cap:
                    return (2, False)
            except ValueError:
                pass

    # 2. 2D template correlation on saturation-suppressed white emblem map above the LV circle
    H, W = gray.shape[:2]
    cw = card.x2 - card.x1
    ch = card.y2 - card.y1
    ey1 = card.y1 + int(ch * 0.52)
    ey2 = min(H, card.y1 + int(ch * 0.78))
    ex1 = max(0, card.x1)
    ex2 = min(W, card.x1 + int(cw * 0.48))
    ec_g = gray[ey1:ey2, ex1:ex2]
    ec_s = hsv[ey1:ey2, ex1:ex2, 1]
    if ec_g.size == 0:
        return (min(max_p, max(min_phase_from_lv, 1)), True)

    # Continuous saturation-suppressed white luminance map:
    # - Strongly zeros out saturated 6★ golden/colored backgrounds (S >= 115 -> 0.0)
    # - Preserves anti-aliased / JPEG-fringed white emblem strokes (S <= 70 -> 1.0)
    sg = ec_g.astype(np.float32)
    ss = ec_s.astype(np.float32)
    sat_w = np.clip((115.0 - ss) / 45.0, 0.0, 1.0)
    lum_w = np.clip((sg - 110.0) / 115.0, 0.0, 1.0)
    wmap = (sat_w * lum_w).astype(np.float32)
    wmap_rz = cv2.resize(wmap, (26, 18), interpolation=cv2.INTER_AREA)

    # Require actual bright white emblem strokes so uniform/dark E0 cards never match noise
    if float(wmap_rz.max()) < 0.40 or float((wmap_rz > 0.35).mean()) < 0.025:
        vis_phase = 0
        uncertain = False
    else:
        res_e2 = cv2.matchTemplate(wmap_rz, _E2_EMBLEM_TPL, cv2.TM_CCOEFF_NORMED)
        s_e2 = float(res_e2.max())
        # Search compact E1 template over the middle/lower emblem band (rows 3..17)
        res_e1 = cv2.matchTemplate(wmap_rz[3:17, :], _E1_EMBLEM_TPL, cv2.TM_CCOEFF_NORMED)
        s_e1 = float(res_e1.max())

        # Calibrated on all 23 real cards (18 Roster E2 + 4 Prep E2 + 1 Prep E1 with white shirt):
        #   - Real E2 cards: E2 = 0.579..0.689, E1 = 0.449..0.479, diff = +0.116..+0.240
        #   - Real E1 card (Courier, white shirt): E2 = 0.240, E1 = 0.425, diff = -0.185
        uncertain = False
        if max_p >= 2 and ((s_e2 >= 0.44 and s_e2 >= s_e1 + 0.04) or s_e2 >= 0.56):
            vis_phase = 2
        elif s_e1 >= 0.33:
            vis_phase = 1
            if max_p >= 2 and s_e2 >= 0.38 and s_e2 >= s_e1 - 0.02:
                uncertain = True
        else:
            vis_phase = 0
            if s_e1 >= 0.26:
                uncertain = True

    phase = max(min_phase_from_lv, min(max_p, vis_phase))
    if phase == 1 and min_phase_from_lv == 1 and max_p == 1:
        uncertain = False
    return (phase, uncertain)


def _clamp_phase_level(op: OperatorStats, phase: int, level: int | None) -> tuple[int, int]:
    """Clamp `(phase, level)` strictly to valid in-game caps for `op`."""
    p = max(0, min(op.max_phase, int(phase)))
    try:
        cap = op.get_phase_spec(p).max_level
    except ValueError:
        p = op.max_phase
        cap = op.max_level
    if level is None:
        return (p, cap)
    lv = max(1, min(cap, int(level)))
    return (p, lv)


# ------------------------------------------------------------------ Grid Screenshot Scanner
def _scan_grid_image(
    img_bgr: np.ndarray,
    cards: list[DetectedCard],
    matcher: OperatorNameMatcher,
    source_name: str,
    tess_cmd: str | None,
    portrait_matcher: PortraitMatcher | None = None,
) -> tuple[list[ScannedRosterItem], list[str], str]:
    """Scan all detected Arknights roster cards from one screenshot (OCR + Portrait fusion)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    use_winrt = is_windows_ocr_available()
    engine_label = "Windows OCR (ko+en)" if use_winrt else "Tesseract"
    if portrait_matcher is not None and portrait_matcher.count > 0:
        engine_label = f"{engine_label} + 초상화({portrait_matcher.count}종)"

    # 1. Fast visual portrait matching pass FIRST (handles E0/E2/skins in ~50-200ms!)
    portrait_matches: list[PortraitMatch | None] = [None for _ in cards]
    if portrait_matcher is not None and portrait_matcher.count > 0:
        portrait_matches = portrait_matcher.match_cards_batch(
            img_bgr,
            [(c.x1, c.y1, c.x2, c.y2) for c in cards],
        )
    op_by_cid: dict[str, OperatorStats] = {o.char_id: o for o in matcher.operators}

    matched_ops: list[tuple[OperatorStats | None, float, str]] = [(None, 0.0, "") for _ in cards]
    ocr_needed_indices: list[int] = []
    for idx, pm in enumerate(portrait_matches):
        pm_op = op_by_cid.get(pm.char_id) if pm is not None else None
        if pm is not None and pm_op is not None and pm.score >= 0.64 and pm.margin >= 0.08:
            # High-certainty visual portrait match (margin >= 0.08 over all other 417 operators!)
            conf = round(min(0.99, max(0.86, pm.score + 0.16)), 3)
            matched_ops[idx] = (pm_op, conf, f"초상화:{pm.variant}({pm.score:.2f})")
        else:
            ocr_needed_indices.append(idx)

    # 2. Run OCR ONLY on cards not already resolved with high-certainty portrait matching
    #    (e.g. when portrait DB isn't synced yet, or a brand-new skin isn't indexed yet)
    if ocr_needed_indices:
        ocr_cards = [cards[i] for i in ocr_needed_indices]
        strips_soft = [_prep_card_name_strip(gray, c, binary=False, tight_x=False, target_h=56.0) for c in ocr_cards]
        sheet_soft, pad1, step1 = _build_stitched_sheet(strips_soft, slot_h=68, pad=36, bg_value=255)

        if use_winrt:
            # Progressive Pass 1: single Korean-only stitched sheet (resolves ~90%+ of cards in 1 fast call)
            batch1 = _run_winrt_ocr_images([sheet_soft], mode="lines_ko")
            unresolved_local: list[int] = []
            ko_slots_1 = (
                _assign_lines_to_slots(batch1[0].get("lines_ko") or [], len(ocr_cards), pad1, step1)
                if batch1
                else [""] * len(ocr_cards)
            )
            for local_i, cand in enumerate(ko_slots_1):
                orig_idx = ocr_needed_indices[local_i]
                if cand:
                    op, conf = matcher.match(cand, isolated_card=True)
                    matched_ops[orig_idx] = (op, conf, cand)
                    if op is None or conf < 0.86:
                        unresolved_local.append(local_i)
                else:
                    unresolved_local.append(local_i)

            # Progressive Pass 2: ONLY for cards still unresolved or low-confidence (binary + compact + EN)
            if unresolved_local:
                sub_cards = [ocr_cards[li] for li in unresolved_local]
                sub_soft = [strips_soft[li] for li in unresolved_local]
                sub_bin = [_prep_card_name_strip(gray, c, binary=True, tight_x=True, target_h=56.0) for c in sub_cards]
                sub_compact = [_prep_card_name_strip(gray, c, binary=False, tight_x=False, target_h=34.0) for c in sub_cards]
                s_soft2, p_s2, st_s2 = _build_stitched_sheet(sub_soft, slot_h=68, pad=36, bg_value=255)
                s_bin2, p_b2, st_b2 = _build_stitched_sheet(sub_bin, slot_h=68, pad=36, bg_value=255)
                s_cmp2, p_c2, st_c2 = _build_stitched_sheet(sub_compact, slot_h=40, pad=32, bg_value=255)
                batch2 = _run_winrt_ocr_images([s_soft2, s_bin2, s_cmp2], mode="lines")
                sub_cands: list[list[str]] = [[] for _ in sub_cards]
                for b_idx, (pad_t, step_t) in enumerate(((p_s2, st_s2), (p_b2, st_b2), (p_c2, st_c2))):
                    if b_idx >= len(batch2):
                        continue
                    rec = batch2[b_idx]
                    ko_s = _assign_lines_to_slots(rec.get("lines_ko") or [], len(sub_cards), pad_t, step_t)
                    en_s = _assign_lines_to_slots(rec.get("lines_en") or [], len(sub_cards), pad_t, step_t)
                    for si in range(len(sub_cards)):
                        if ko_s[si]:
                            sub_cands[si].append(ko_s[si])
                        if en_s[si] and en_s[si] != ko_s[si]:
                            sub_cands[si].append(en_s[si])

                for si, cands in enumerate(sub_cands):
                    orig_idx = ocr_needed_indices[unresolved_local[si]]
                    best_op, best_conf, best_raw = matched_ops[orig_idx]
                    for cand in cands:
                        op, conf = matcher.match(cand, isolated_card=True)
                        if op is not None and conf > best_conf:
                            best_op, best_conf, best_raw = op, conf, cand
                    matched_ops[orig_idx] = (best_op, best_conf, best_raw)
        elif tess_cmd and pytesseract is not None:
            pytesseract.pytesseract.tesseract_cmd = tess_cmd
            lang = "kor+eng" if _tesseract_has_lang(tess_cmd, "kor") else "eng"
            engine_label = f"Tesseract ({lang})"
            for local_i, strip in enumerate(strips_soft):
                orig_idx = ocr_needed_indices[local_i]
                padded = cv2.copyMakeBorder(strip, 32, 32, 40, 40, cv2.BORDER_CONSTANT, value=255)
                txt = pytesseract.image_to_string(padded, lang=lang, config="--psm 7").strip()
                op, conf = matcher.match(txt, isolated_card=True) if txt else (None, 0.0)
                matched_ops[orig_idx] = (op, conf, txt)

        # Final short-Latin rescue (e.g. single-letter 'W', 'Ash') via Tesseract eng
        if tess_cmd and pytesseract is not None:
            pytesseract.pytesseract.tesseract_cmd = tess_cmd
            for local_i, orig_idx in enumerate(ocr_needed_indices):
                if matched_ops[orig_idx][0] is not None:
                    continue
                strip_b = _prep_card_name_strip(gray, ocr_cards[local_i], binary=True, tight_x=True, target_h=56.0)
                padded = cv2.copyMakeBorder(strip_b, 36, 36, 48, 48, cv2.BORDER_CONSTANT, value=255)
                for psm in (7, 8, 10):
                    raw_e = pytesseract.image_to_string(
                        padded,
                        lang="eng",
                        config=f"--psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-",
                    ).strip()
                    if not raw_e:
                        continue
                    op, conf = matcher.match(raw_e, isolated_card=True)
                    if op is not None:
                        matched_ops[orig_idx] = (op, conf, raw_e)
                        break
    elif portrait_matcher is not None and portrait_matcher.count > 0:
        engine_label = f"초상화 시각 매칭({portrait_matcher.count}종) + LV OCR"

    items: list[ScannedRosterItem] = []
    unmatched: list[str] = []

    for idx, card in enumerate(cards):
        op, conf, raw_name = matched_ops[idx]
        pm = portrait_matches[idx]
        pm_op = op_by_cid.get(pm.char_id) if pm is not None else None

        # Secondary portrait rescue for borderline cards that went through OCR
        if op is None and pm is not None and pm_op is not None:
            if (pm.score >= 0.56 and pm.margin >= 0.03) or pm.score >= 0.68:
                op = pm_op
                conf = round(min(0.98, max(0.74, pm.score + 0.08)), 3)
                raw_name = f"초상화:{pm.variant}({pm.score:.2f})"
        elif op is not None and pm is not None and pm_op is not None:
            if pm_op.char_id == op.char_id and pm.score >= 0.52:
                conf = round(max(conf, min(0.99, pm.score + 0.14)), 3)
            elif conf < 0.82 and pm.score >= 0.72 and pm.margin >= 0.05:
                op = pm_op
                conf = round(min(0.97, pm.score + 0.05), 3)
                raw_name = f"초상화교정:{pm.variant}({pm.score:.2f})"

        if op is None:
            if raw_name:
                unmatched.append(raw_name)
            continue

        lv_val, raw_lv = _extract_card_level(img_bgr, gray, hsv, card, tess_cmd, op=op)
        phase, phase_unc = _estimate_card_phase(gray, hsv, card, op, lv_val)
        # E2 portrait art (`*_2.png`) confirms E2 promotion even on E2 Lv1 operators
        if (
            pm is not None
            and pm.char_id == op.char_id
            and pm.is_e2_art
            and pm.score >= 0.58
            and op.max_phase >= 2
        ):
            phase = 2
            phase_unc = False
        # Full 360° golden MAX-LEVEL ring cross-check against resolved phase cap:
        # if single-digit trailing-zero recovery fired (e.g. "7->max(...)"), align strictly to this phase's cap.
        if _has_card_full_gold_max_ring(hsv, card) and lv_val is not None:
            try:
                phase_cap = op.get_phase_spec(phase).max_level
            except ValueError:
                phase_cap = op.max_level
            if "->max(" in raw_lv and lv_val != phase_cap:
                lv_val = phase_cap
                raw_lv = f"{raw_lv}->cap({phase_cap})"
        phase, level = _clamp_phase_level(op, phase, lv_val)

        warns: list[str] = []
        if lv_val is None:
            warns.append("레벨 미인식 (최대레벨 기본값)")
        if phase_unc:
            warns.append("정예화 확인 권장")
        if conf < 0.80:
            warns.append("이름 유사 매칭 확인 권장")

        items.append(
            ScannedRosterItem(
                char_id=op.char_id,
                name=op.name,
                rarity=op.rarity,
                profession=op.profession,
                phase=phase,
                level=level,
                confidence=conf,
                raw_name=raw_name,
                raw_level=raw_lv or str(level),
                source_file=source_name,
                phase_uncertain=phase_unc or (lv_val is None),
                warnings=warns,
            )
        )

    return (items, unmatched, engine_label)


# ------------------------------------------------------------------ Freeform / Arbitrary Layout Scanner
def _ocr_freeform_words(img_bgr: np.ndarray, tess_cmd: str | None) -> tuple[list[OcrWord], str]:
    """Run whole-image OCR returning word bounding boxes (original image pixel coords)."""
    H, W = img_bgr.shape[:2]
    scale = 1.0
    proc_img = img_bgr
    if W < 1800:
        scale = min(2.2, 1800.0 / max(1.0, float(W)))
        proc_img = cv2.resize(img_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    words: list[OcrWord] = []
    if is_windows_ocr_available():
        batch = _run_winrt_ocr_images([proc_img], mode="words")
        if batch:
            for w in batch[0].get("words", []):
                words.append(
                    OcrWord(
                        text=str(w.get("text") or ""),
                        x=float(w.get("x", 0.0)) / scale,
                        y=float(w.get("y", 0.0)) / scale,
                        w=float(w.get("w", 0.0)) / scale,
                        h=float(w.get("h", 0.0)) / scale,
                        conf=0.90,
                    )
                )
        return (words, "Windows OCR (freeform)")

    if tess_cmd and pytesseract is not None:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd
        lang = "kor+eng" if _tesseract_has_lang(tess_cmd, "kor") else "eng"
        rgb = cv2.cvtColor(proc_img, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(rgb, lang=lang, output_type=pytesseract.Output.DICT)
        n = len(data.get("text", []))
        for i in range(n):
            txt = str(data["text"][i] or "").strip()
            if not txt:
                continue
            conf_raw = float(data["conf"][i]) if str(data["conf"][i]) not in ("", "-1") else 50.0
            words.append(
                OcrWord(
                    text=txt,
                    x=float(data["left"][i]) / scale,
                    y=float(data["top"][i]) / scale,
                    w=float(data["width"][i]) / scale,
                    h=float(data["height"][i]) / scale,
                    conf=max(0.1, min(1.0, conf_raw / 100.0)),
                )
            )
        return (words, f"Tesseract ({lang}, freeform)")

    return ([], "OCR 엔진 없음")


def parse_freeform_ocr_words(
    words: Sequence[OcrWord],
    matcher: OperatorNameMatcher,
    *,
    source_name: str = "",
) -> tuple[list[ScannedRosterItem], list[str]]:
    """Extract operators, levels, and explicit phases from arbitrary OCR word boxes."""
    if not words:
        return ([], [])

    # Group words into horizontal lines by Y-center overlap
    sorted_w = sorted(words, key=lambda w: (w.y, w.x))
    lines: list[list[OcrWord]] = []
    for w in sorted_w:
        cy = w.y + w.h * 0.5
        placed = False
        for line in lines:
            ly = sum(it.y + it.h * 0.5 for it in line) / len(line)
            lh = max(10.0, sum(it.h for it in line) / len(line))
            if abs(cy - ly) <= max(lh * 0.65, w.h * 0.65):
                line.append(w)
                placed = True
                break
        if not placed:
            lines.append([w])
    for line in lines:
        line.sort(key=lambda w: w.x)

    items: list[ScannedRosterItem] = []
    unmatched: list[str] = []
    lv_re = re.compile(r"(?:lv\.?\s*)(\d{1,2})\b", re.IGNORECASE)
    phase_re = re.compile(r"\b(?:E([012])|([012])정예?|정예화?\s*([012]))\b", re.IGNORECASE)

    for line in lines:
        n = len(line)
        i = 0
        while i < n:
            best_match: tuple[int, OperatorStats, float, str] | None = None
            # Try 4-word down to 1-word spans (prefer longer alter names over base names)
            for span in range(min(4, n - i), 0, -1):
                sub = line[i : i + span]
                # Reject spans with huge horizontal gaps between adjacent words
                too_wide = False
                for k in range(len(sub) - 1):
                    gap = sub[k + 1].x - (sub[k].x + sub[k].w)
                    if gap > max(sub[k].h, sub[k + 1].h) * 2.5:
                        too_wide = True
                        break
                if too_wide:
                    continue
                cand = " ".join(w.text for w in sub)
                op, conf = matcher.match(cand, isolated_card=False, min_score=0.72)
                if op is not None:
                    if best_match is None or span > best_match[0] or (span == best_match[0] and conf > best_match[2]):
                        best_match = (span, op, conf, cand)
                    if conf >= 0.90:
                        break

            if best_match is None:
                i += 1
                continue

            span, op, conf, raw_name = best_match
            anchor_words = line[i : i + span]
            ax1 = min(w.x for w in anchor_words)
            ax2 = max(w.x + w.w for w in anchor_words)
            ay1 = min(w.y for w in anchor_words)
            ay2 = max(w.y + w.h for w in anchor_words)
            ah = max(12.0, ay2 - ay1)
            acx = 0.5 * (ax1 + ax2)

            # Search nearby words: prioritize same-line words to the right BEFORE above-card words
            # so stacked list rows never bleed into each other!
            same_line: list[OcrWord] = []
            above_card: list[OcrWord] = []
            for w in words:
                if w in anchor_words:
                    continue
                wcx = w.x + 0.5 * w.w
                wcy = w.y + 0.5 * w.h
                if abs(wcy - (ay1 + 0.5 * ah)) <= ah * 1.15 and (ax2 - 4) <= w.x <= (ax2 + ah * 14.0):
                    same_line.append(w)
                elif (ay1 - ah * 5.0) <= wcy < (ay1 - ah * 0.25) and abs(wcx - acx) <= max(ax2 - ax1, ah * 4.5):
                    above_card.append(w)
            same_line.sort(key=lambda w: w.x)
            above_card.sort(key=lambda w: (abs((w.y + 0.5 * w.h) - ay1), abs((w.x + 0.5 * w.w) - acx)))

            def _find_lv_phase(pool: list[OcrWord]) -> tuple[int | None, str, int | None]:
                if not pool:
                    return (None, "", None)
                joined = " ".join(w.text for w in pool)
                lv_v: int | None = None
                rlv = ""
                m_lv = lv_re.search(joined)
                if m_lv:
                    v = int(m_lv.group(1))
                    if 1 <= v <= 90:
                        lv_v = v
                        rlv = m_lv.group(0)
                else:
                    for w in pool:
                        if re.fullmatch(r"\d{1,2}", w.text.strip()):
                            v = int(w.text.strip())
                            if 1 <= v <= 90:
                                lv_v = v
                                rlv = w.text.strip()
                                break
                ph_v: int | None = None
                m_ph = phase_re.search(joined)
                if m_ph:
                    g = next((x for x in m_ph.groups() if x is not None), None)
                    if g is not None:
                        ph_v = int(g)
                return (lv_v, rlv, ph_v)

            lv_val, raw_lv, phase_val = _find_lv_phase(same_line)
            if lv_val is None and phase_val is None:
                lv_val, raw_lv, phase_val = _find_lv_phase(above_card)
            elif phase_val is None and lv_val is not None:
                # Only borrow above-card phase if we didn't find an inline phase AND above_card doesn't belong to another operator line
                _lv2, _rlv2, ph2 = _find_lv_phase(above_card)
                if _lv2 is None and ph2 is not None:
                    phase_val = ph2

            phase_unc = phase_val is None
            if phase_val is None:
                # Infer minimum phase from level, else default to max_phase with warning
                if lv_val is not None:
                    phase_val = op.max_phase
                    if op.max_phase >= 2:
                        try:
                            if lv_val <= op.get_phase_spec(0).max_level:
                                phase_val = 0
                            elif lv_val <= op.get_phase_spec(1).max_level:
                                phase_val = 1
                            else:
                                phase_val = 2
                                phase_unc = False
                        except ValueError:
                            pass
                else:
                    phase_val = op.max_phase

            phase, level = _clamp_phase_level(op, phase_val, lv_val)
            warns: list[str] = []
            if lv_val is None:
                warns.append("레벨 미인식 (최대레벨 기본값)")
            if phase_unc:
                warns.append("정예화 확인 권장")

            items.append(
                ScannedRosterItem(
                    char_id=op.char_id,
                    name=op.name,
                    rarity=op.rarity,
                    profession=op.profession,
                    phase=phase,
                    level=level,
                    confidence=conf,
                    raw_name=raw_name,
                    raw_level=raw_lv or str(level),
                    source_file=source_name,
                    phase_uncertain=phase_unc,
                    warnings=warns,
                )
            )
            i += span

    return (items, unmatched)


# ------------------------------------------------------------------ Video Keyframe Extraction
def extract_sharp_video_frames(
    video_path: str | Path,
    *,
    sample_interval_sec: float = 0.45,
    min_scene_diff: float = 6.5,
    max_motion_blur_diff: float = 5.5,
    max_frames: int = 36,
) -> list[tuple[str, np.ndarray]]:
    """Sample distinct, settled (non-blurry) roster frames from a scrolling video.

    Uses OpenCV `VideoCapture` and compares low-res grayscale thumbnails to skip
    identical static frames and fast-scrolling blurred frames.
    Returns a list of `(frame_label, bgr_image)`.
    """
    p = Path(video_path)
    if not p.is_file():
        return []
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return []

    frames: list[tuple[str, np.ndarray]] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.1 or fps > 240.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps * sample_interval_sec)))

        def _thumb(bgr: np.ndarray) -> np.ndarray:
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            return cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)

        last_kept_thumb: np.ndarray | None = None
        prev_thumb: np.ndarray | None = None
        f_idx = 0
        while len(frames) < max_frames:
            if total_frames > 0 and f_idx >= total_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            th = _thumb(bgr)
            # Check motion against a frame 2 frames later to verify screen is settled (not mid-swipe blur)
            is_settled = True
            if total_frames <= 0 or (f_idx + 2) < total_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx + 2)
                ok2, bgr2 = cap.read()
                if ok2 and bgr2 is not None:
                    motion = float(np.mean(np.abs(th - _thumb(bgr2))))
                    if motion > max_motion_blur_diff:
                        is_settled = False

            if last_kept_thumb is None:
                scene_changed = True
            else:
                abs_diff = np.abs(th - last_kept_thumb)
                scene_changed = (
                    float(np.mean(abs_diff)) >= min_scene_diff
                    or float(np.percentile(abs_diff, 95)) >= min_scene_diff * 2.8
                )
            if is_settled and scene_changed:
                sec = f_idx / fps
                frames.append((f"{p.name} @{sec:.1f}s", bgr))
                last_kept_thumb = th
            elif last_kept_thumb is None and prev_thumb is not None:
                # Fallback if entire video scrolls continuously without pausing
                sec = f_idx / fps
                frames.append((f"{p.name} @{sec:.1f}s", bgr))
                last_kept_thumb = th

            prev_thumb = th
            f_idx += step
    finally:
        cap.release()
    return frames


def _scan_bgr_frames(
    named_frames: Sequence[tuple[str, np.ndarray]],
    operators: Sequence[OperatorStats],
    *,
    matcher: OperatorNameMatcher | None = None,
    portrait_matcher: PortraitMatcher | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    initial_warnings: Sequence[str] = (),
) -> RosterScanResult:
    """Core scanner operating on in-memory `(source_label, bgr_image)` pairs."""
    m = matcher or OperatorNameMatcher(operators)
    pm = portrait_matcher if portrait_matcher is not None else get_default_portrait_matcher()
    tess_cmd = _find_tesseract_cmd()
    merged: dict[str, ScannedRosterItem] = {}
    unmatched_all: list[str] = []
    warnings_all: list[str] = list(initial_warnings)
    engines: list[str] = []
    total_cards = 0
    total = len(named_frames)

    if not is_windows_ocr_available() and tess_cmd is None and (pm is None or pm.count == 0):
        warnings_all.append("사용 가능한 로컬 OCR 엔진(Windows OCR 또는 Tesseract)을 찾지 못했습니다.")

    for idx, (src_name, img) in enumerate(named_frames):
        if progress_cb is not None:
            progress_cb(idx, total, src_name)
        cards = detect_arknights_card_grid(img)
        if cards:
            total_cards += len(cards)
            items, unm, eng = _scan_grid_image(img, cards, m, src_name, tess_cmd, portrait_matcher=pm)
        else:
            words, eng = _ocr_freeform_words(img, tess_cmd)
            items, unm = parse_freeform_ocr_words(words, m, source_name=src_name)
            if not items:
                warnings_all.append(
                    f"[{src_name}] 오퍼레이터 카드 격자를 찾지 못해 일반 OCR로 스캔했으나 인식된 항목이 없습니다."
                )

        if eng and eng not in engines:
            engines.append(eng)
        unmatched_all.extend(unm)

        for item in items:
            prev = merged.get(item.char_id)
            if prev is None:
                merged[item.char_id] = item
            else:
                prev_rank = (
                    round(prev.confidence, 2),
                    0 if prev.phase_uncertain else 1,
                    prev.phase,
                    prev.level,
                )
                cur_rank = (
                    round(item.confidence, 2),
                    0 if item.phase_uncertain else 1,
                    item.phase,
                    item.level,
                )
                if cur_rank > prev_rank:
                    merged[item.char_id] = item

    if progress_cb is not None:
        progress_cb(total, total, "완료")

    ordered = sorted(
        merged.values(),
        key=lambda it: (-it.rarity, -it.phase, -it.level, it.name),
    )
    return RosterScanResult(
        items=ordered,
        unmatched_texts=unmatched_all,
        engine_used=" / ".join(engines) if engines else "없음",
        image_count=total,
        cards_detected=total_cards,
        warnings=warnings_all,
    )


# ------------------------------------------------------------------ Public Scanning API
def scan_roster_image(
    image_path: str | Path,
    operators: Sequence[OperatorStats],
    *,
    matcher: OperatorNameMatcher | None = None,
    portrait_matcher: PortraitMatcher | None = None,
) -> RosterScanResult:
    """Scan a single roster screenshot or video and return recognized operators."""
    return scan_roster_media([image_path], operators, matcher=matcher, portrait_matcher=portrait_matcher)


def scan_roster_images(
    image_paths: Sequence[str | Path],
    operators: Sequence[OperatorStats],
    *,
    matcher: OperatorNameMatcher | None = None,
    portrait_matcher: PortraitMatcher | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> RosterScanResult:
    """Scan one or more roster screenshots (or videos), deduplicating overlapping operators."""
    return scan_roster_media(
        image_paths,
        operators,
        matcher=matcher,
        portrait_matcher=portrait_matcher,
        progress_cb=progress_cb,
    )


def scan_roster_media(
    media_paths: Sequence[str | Path],
    operators: Sequence[OperatorStats],
    *,
    matcher: OperatorNameMatcher | None = None,
    portrait_matcher: PortraitMatcher | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> RosterScanResult:
    """Scan any mix of screenshots (PNG/JPG/BMP/WEBP) and scrolling videos (MP4/MKV/AVI/MOV/WEBM)."""
    named_frames: list[tuple[str, np.ndarray]] = []
    init_warns: list[str] = []

    for raw_p in media_paths:
        p = Path(raw_p)
        if not p.is_file():
            init_warns.append(f"파일을 찾을 수 없습니다: {p.name}")
            continue
        if is_video_file(p):
            v_frames = extract_sharp_video_frames(p)
            if not v_frames:
                init_warns.append(f"영상에서 유효한 프레임을 추출하지 못했습니다: {p.name}")
            else:
                named_frames.extend(v_frames)
        else:
            img = load_image_bgr(p)
            if img is None:
                init_warns.append(f"이미지를 열 수 없습니다: {p.name}")
            else:
                named_frames.append((p.name, img))

    return _scan_bgr_frames(
        named_frames,
        operators,
        matcher=matcher,
        portrait_matcher=portrait_matcher,
        progress_cb=progress_cb,
        initial_warnings=init_warns,
    )


def list_unscanned_operators(
    operators: Sequence[OperatorStats],
    scanned_char_ids: Iterable[str],
    *,
    roster: UserRoster | None = None,
    exclude_already_in_roster: bool = False,
) -> list[OperatorStats]:
    """Return operators not present in `scanned_char_ids` (sorted by rarity desc, name asc)."""
    seen = set(scanned_char_ids)
    out: list[OperatorStats] = []
    for op in operators:
        if op.char_id in seen:
            continue
        if exclude_already_in_roster and roster is not None and op.char_id in roster.entries:
            continue
        out.append(op)
    out.sort(key=lambda o: (-o.rarity, o.profession, o.name))
    return out


def apply_scanned_roster(
    roster: UserRoster,
    items: Iterable[ScannedRosterItem],
    *,
    operators: Sequence[OperatorStats] | None = None,
    replace_owned: bool = False,
    enable_restrict: bool = True,
) -> UserRoster:
    """Apply reviewed `ScannedRosterItem`s to a copy of `roster` and return it."""
    updated = roster.model_copy(deep=True)
    op_by_id = {op.char_id: op for op in (operators or [])}
    scanned_list = list(items)
    scanned_ids = {it.char_id for it in scanned_list}

    if replace_owned:
        # Mark previously configured entries not in the scan as unowned
        for cid, entry in list(updated.entries.items()):
            if cid not in scanned_ids:
                updated.entries[cid] = entry.model_copy(update={"owned": False})
        updated.restrict_to_owned = True
    elif enable_restrict and scanned_list:
        updated.restrict_to_owned = True

    for it in scanned_list:
        op = op_by_id.get(it.char_id)
        if op is not None:
            phase, level = _clamp_phase_level(op, it.phase, it.level)
        else:
            phase = max(0, min(2, int(it.phase)))
            level = max(1, min(90, int(it.level)))
        prev = updated.entries.get(it.char_id)
        updated.entries[it.char_id] = RosterEntry(
            char_id=it.char_id,
            owned=True,
            phase=phase,
            level=level,
            favor_percent=prev.favor_percent if prev is not None else 100,
            skill_level=prev.skill_level if prev is not None else None,
            potential_rank=prev.potential_rank if prev is not None else 0,
            equip_id=prev.equip_id if prev is not None else "",
            equip_level=prev.equip_level if prev is not None else 0,
            skill_slot_override=prev.skill_slot_override if prev is not None else None,
        )
    return updated
