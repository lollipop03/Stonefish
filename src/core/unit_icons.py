"""Async local-cached in-game unit icon fetcher (operators, summons, and enemies).

Downloads PNG icons on demand from `yuanyan3060/ArknightsGameResource`:
  - Allies (`char_*`, `token_*`): `avatar/{icon_id}.png` -> cached in `data/avatars/`
  - Enemies (`enemy_*`):          `enemy/{enemy_id}.png` (with variant-base & avatar fallbacks)
                                  -> cached in `data/enemy_icons/`

Pure Python / headless-safe (zero PyQt5 dependency). UI widgets query `get_cached_path(...)`
without blocking the paint thread; background downloads notify registered listeners when ready.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import requests

from src.core.config import (
    AVATAR_CACHE_DIR,
    AVATAR_IMAGE_BASE_URL,
    DATA_DIR,
    ENEMY_ICON_CACHE_DIR,
    ENEMY_ICON_IMAGE_BASE_URL,
    OPERATORS_ARTIFACT,
    SKILL_ICON_CACHE_DIR,
    SKILL_ICON_IMAGE_BASE_URL,
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_+#.\[\]-]+$")
_VARIANT_SUFFIX_RE = re.compile(r"^(enemy_[0-9]+_[a-z0-9]+)_[a-z0-9]+$", re.IGNORECASE)

IconReadyCallback = Callable[[str, str], None]


def sanitize_icon_id(icon_id: str) -> str:
    """Return a filesystem-safe icon identifier or empty string if invalid."""
    raw = (icon_id or "").strip()
    if not raw or "/" in raw or "\\" in raw or ".." in raw:
        return ""
    if not _SAFE_ID_RE.match(raw):
        return ""
    return raw


def build_icon_candidate_urls(
    icon_id: str,
    kind: str,
    *,
    avatar_base_url: str = AVATAR_IMAGE_BASE_URL,
    enemy_base_url: str = ENEMY_ICON_IMAGE_BASE_URL,
    skill_base_url: str = SKILL_ICON_IMAGE_BASE_URL,
) -> list[str]:
    """Return ordered remote PNG candidate URLs for `(icon_id, kind)`."""
    safe_id = sanitize_icon_id(icon_id)
    if not safe_id:
        return []
    urls: list[str] = []
    if kind == "skill":
        q_id = urllib.parse.quote(safe_id, safe="_-.")
        fname = q_id if safe_id.startswith("skill_icon_") else f"skill_icon_{q_id}"
        urls.append(f"{skill_base_url.rstrip('/')}/{fname}.png")
    elif kind == "enemy":
        urls.append(f"{enemy_base_url.rstrip('/')}/{safe_id}.png")
        m = _VARIANT_SUFFIX_RE.match(safe_id)
        if m:
            base_id = m.group(1)
            if base_id != safe_id:
                urls.append(f"{enemy_base_url.rstrip('/')}/{base_id}.png")
        urls.append(f"{avatar_base_url.rstrip('/')}/{safe_id}.png")
    else:
        urls.append(f"{avatar_base_url.rstrip('/')}/{safe_id}.png")
    return urls


def load_skill_icon_id_map(
    *,
    data_dir: Path = DATA_DIR,
    server: str = "kr",
) -> dict[str, str]:
    """Return `{skill_id: icon_key}` using `skill_table.json` (`iconId` override when present)."""
    out: dict[str, str] = {}
    st_path = data_dir / server / "gamedata" / "excel" / "skill_table.json"
    if not st_path.exists():
        return out
    try:
        raw = json.loads(st_path.read_text(encoding="utf-8"))
        for sid, entry in raw.items():
            if not isinstance(entry, dict):
                continue
            iid = str(entry.get("iconId") or "").strip()
            out[str(sid)] = iid if iid else str(sid)
    except Exception:
        pass
    if server != "cn":
        cn_path = data_dir / "cn" / "gamedata" / "excel" / "skill_table.json"
        if cn_path.exists():
            try:
                cn_raw = json.loads(cn_path.read_text(encoding="utf-8"))
                for sid, entry in cn_raw.items():
                    if not isinstance(entry, dict) or str(sid) in out:
                        continue
                    iid = str(entry.get("iconId") or "").strip()
                    out.setdefault(str(sid), iid if iid else str(sid))
            except Exception:
                pass
    return out


class UnitIconCache:
    """Thread-safe local disk + background-fetch cache for operator, token, and enemy PNG icons."""

    def __init__(
        self,
        *,
        avatar_dir: Path = AVATAR_CACHE_DIR,
        enemy_dir: Path = ENEMY_ICON_CACHE_DIR,
        skill_dir: Path = SKILL_ICON_CACHE_DIR,
        avatar_base_url: str = AVATAR_IMAGE_BASE_URL,
        enemy_base_url: str = ENEMY_ICON_IMAGE_BASE_URL,
        skill_base_url: str = SKILL_ICON_IMAGE_BASE_URL,
        allow_network: bool = True,
        max_workers: int = 4,
        timeout_sec: float = 5.0,
    ):
        self.avatar_dir = Path(avatar_dir)
        self.enemy_dir = Path(enemy_dir)
        self.skill_dir = Path(skill_dir)
        self.avatar_base_url = avatar_base_url
        self.enemy_base_url = enemy_base_url
        self.skill_base_url = skill_base_url
        self.allow_network = bool(allow_network)
        self.timeout_sec = float(timeout_sec)

        self._lock = threading.Lock()
        self._pending: set[tuple[str, str]] = set()
        self._missing: set[tuple[str, str]] = set()
        self._listeners: list[IconReadyCallback] = []
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="stonefish-icon")
            if self.allow_network
            else None
        )

    def add_listener(self, cb: IconReadyCallback) -> None:
        with self._lock:
            if cb not in self._listeners:
                self._listeners.append(cb)

    def remove_listener(self, cb: IconReadyCallback) -> None:
        with self._lock:
            if cb in self._listeners:
                self._listeners.remove(cb)

    def cache_path_for(self, icon_id: str, kind: str) -> Path | None:
        safe_id = sanitize_icon_id(icon_id)
        if not safe_id:
            return None
        if kind == "skill":
            return self.skill_dir / f"{safe_id}.png"
        root = self.enemy_dir if kind == "enemy" else self.avatar_dir
        return root / f"{safe_id}.png"

    def get_cached_path(
        self,
        icon_id: str,
        kind: str = "ally",
        *,
        fetch_if_missing: bool = True,
    ) -> Path | None:
        """Return local PNG path immediately if cached; optionally trigger async download and return None."""
        safe_id = sanitize_icon_id(icon_id)
        if not safe_id:
            return None
        norm_kind = kind if kind in ("enemy", "skill") else "ally"
        path = self.cache_path_for(safe_id, norm_kind)
        if path is not None and path.exists() and path.stat().st_size > 32:
            return path

        key = (norm_kind, safe_id)
        if not fetch_if_missing or not self.allow_network:
            return None

        with self._lock:
            if key in self._missing or key in self._pending:
                return None
            self._pending.add(key)

        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="stonefish-icon")
        self._executor.submit(self._fetch_worker, safe_id, norm_kind)
        return None

    def prefetch(self, items: Iterable[tuple[str, str]]) -> None:
        """Schedule background downloads for any uncached `(icon_id, kind)` pairs."""
        for icon_id, kind in items:
            self.get_cached_path(icon_id, kind, fetch_if_missing=True)

    def download_sync(self, icon_id: str, kind: str = "ally") -> Path | None:
        """Synchronously download (or reuse local cache) for one `(icon_id, kind)` icon."""
        safe_id = sanitize_icon_id(icon_id)
        if not safe_id:
            return None
        norm_kind = kind if kind in ("enemy", "skill") else "ally"
        dest = self.cache_path_for(safe_id, norm_kind)
        if dest is None:
            return None
        if dest.exists() and dest.stat().st_size > 32:
            return dest
        if not self.allow_network:
            return None
        ok = self._download_to_disk(safe_id, norm_kind, dest)
        return dest if ok else None

    def _download_to_disk(self, safe_id: str, norm_kind: str, dest: Path) -> bool:
        urls = build_icon_candidate_urls(
            safe_id,
            norm_kind,
            avatar_base_url=self.avatar_base_url,
            enemy_base_url=self.enemy_base_url,
            skill_base_url=self.skill_base_url,
        )
        headers = {"User-Agent": "Stonefish-MapViewer/1.0"}
        for url in urls:
            try:
                resp = requests.get(url, headers=headers, timeout=self.timeout_sec)
                if resp.status_code != 200:
                    continue
                data = resp.content
                # Validate PNG signature (\x89PNG\r\n\x1a\n)
                if len(data) < 32 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(f".{threading.get_ident()}.tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
                return True
            except Exception:
                continue
        return False

    def _fetch_worker(self, safe_id: str, norm_kind: str) -> None:
        key = (norm_kind, safe_id)
        dest = self.cache_path_for(safe_id, norm_kind)
        success = False
        if dest is not None:
            success = self._download_to_disk(safe_id, norm_kind, dest)
        with self._lock:
            self._pending.discard(key)
            if not success:
                self._missing.add(key)
            listeners = list(self._listeners)
        if success:
            for cb in listeners:
                try:
                    cb(safe_id, norm_kind)
                except Exception:
                    continue


_DEFAULT_UNIT_ICON_CACHE: UnitIconCache | None = None


def get_default_unit_icon_cache() -> UnitIconCache:
    global _DEFAULT_UNIT_ICON_CACHE
    if _DEFAULT_UNIT_ICON_CACHE is None:
        _DEFAULT_UNIT_ICON_CACHE = UnitIconCache()
    return _DEFAULT_UNIT_ICON_CACHE


@dataclass(frozen=True)
class UnitIconSyncSummary:
    """Result summary returned after bulk local synchronization of unit icons."""

    total_requested: int
    ally_count: int
    enemy_count: int
    newly_downloaded: int
    reused_count: int
    failed_count: int
    avatar_dir: str
    enemy_dir: str
    elapsed_sec: float
    skill_count: int = 0
    skill_dir: str = ""


def collect_known_unit_icon_ids(
    *,
    include_allies: bool = True,
    include_enemies: bool = True,
    include_skills: bool = False,
    operators_artifact: Path = OPERATORS_ARTIFACT,
    data_dir: Path = DATA_DIR,
    server: str = "kr",
) -> list[tuple[str, str]]:
    """Collect deduplicated `(icon_id, kind)` pairs from local operator artifacts, skill table, enemy handbook, and cached maps."""
    items: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(raw_id: str, kind: str) -> None:
        sid = sanitize_icon_id(raw_id)
        if not sid:
            return
        k = (sid, kind)
        if k not in seen:
            seen.add(k)
            items.append(k)

    ops_cache: list[dict] | None = None
    if (include_allies or include_skills) and operators_artifact.exists():
        try:
            ops_cache = json.loads(operators_artifact.read_text(encoding="utf-8"))
        except Exception:
            ops_cache = None

    if include_allies and ops_cache is not None:
        for op in ops_cache:
            _add(str(op.get("char_id") or ""), "ally")
            for tok in op.get("tokens") or ():
                _add(str(tok.get("token_id") or ""), "ally")

    if include_skills and ops_cache is not None:
        sk_map = load_skill_icon_id_map(data_dir=data_dir, server=server)
        for op in ops_cache:
            for sk in op.get("skills") or ():
                sid = str(sk.get("skill_id") or "").strip()
                if not sid:
                    continue
                _add(sk_map.get(sid, sid), "skill")

    if include_enemies:
        hb_path = data_dir / server / "gamedata" / "excel" / "enemy_handbook_table.json"
        if hb_path.exists():
            try:
                hb = json.loads(hb_path.read_text(encoding="utf-8"))
                for eid in (hb.get("enemyData") or {}).keys():
                    _add(str(eid), "enemy")
            except Exception:
                pass
        # Also include any variant enemy IDs referenced by locally cached stages
        lvl_root = data_dir / server / "gamedata" / "levels"
        if lvl_root.exists():
            for lp in lvl_root.rglob("level_*.json"):
                try:
                    raw = json.loads(lp.read_text(encoding="utf-8"))
                    for ref in raw.get("enemyDbRefs") or ():
                        _add(str(ref.get("id") or ""), "enemy")
                except Exception:
                    continue

    return items


def sync_unit_icons(
    items: Iterable[tuple[str, str]] | None = None,
    *,
    include_allies: bool = True,
    include_enemies: bool = True,
    include_skills: bool = False,
    avatar_dir: Path = AVATAR_CACHE_DIR,
    enemy_dir: Path = ENEMY_ICON_CACHE_DIR,
    skill_dir: Path = SKILL_ICON_CACHE_DIR,
    avatar_base_url: str = AVATAR_IMAGE_BASE_URL,
    enemy_base_url: str = ENEMY_ICON_IMAGE_BASE_URL,
    skill_base_url: str = SKILL_ICON_IMAGE_BASE_URL,
    workers: int = 12,
    timeout_sec: float = 6.0,
    force: bool = False,
    progress_cb: Callable[[int, int, int, int, int], None] | None = None,
) -> UnitIconSyncSummary:
    """Pre-download operator, summon token, enemy, and skill PNG icons into local cache with HTTP keep-alive pooling."""
    t0 = time.perf_counter()
    target_items = (
        list(items)
        if items is not None
        else collect_known_unit_icon_ids(
            include_allies=include_allies,
            include_enemies=include_enemies,
            include_skills=include_skills,
        )
    )
    ally_cnt = sum(1 for _, k in target_items if k not in ("enemy", "skill"))
    enemy_cnt = sum(1 for _, k in target_items if k == "enemy")
    skill_cnt = sum(1 for _, k in target_items if k == "skill")

    av_dir = Path(avatar_dir)
    en_dir = Path(enemy_dir)
    sk_dir = Path(skill_dir)
    av_dir.mkdir(parents=True, exist_ok=True)
    en_dir.mkdir(parents=True, exist_ok=True)
    if skill_cnt > 0 or include_skills:
        sk_dir.mkdir(parents=True, exist_ok=True)

    reused = 0
    to_fetch: list[tuple[str, str, Path]] = []
    for raw_id, kind in target_items:
        sid = sanitize_icon_id(raw_id)
        if not sid:
            continue
        nk = kind if kind in ("enemy", "skill") else "ally"
        root = sk_dir if nk == "skill" else (en_dir if nk == "enemy" else av_dir)
        dest = root / f"{sid}.png"
        if not force and dest.exists() and dest.stat().st_size > 32:
            reused += 1
        else:
            to_fetch.append((sid, nk, dest))

    tls = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "Stonefish-IconSync/1.0"})
            tls.session = sess
        return sess

    def _fetch_one(sid: str, nk: str, dest: Path) -> bool:
        sess = _get_session()
        urls = build_icon_candidate_urls(
            sid,
            nk,
            avatar_base_url=avatar_base_url,
            enemy_base_url=enemy_base_url,
            skill_base_url=skill_base_url,
        )
        for url in urls:
            try:
                resp = sess.get(url, timeout=timeout_sec)
                if resp.status_code != 200:
                    continue
                data = resp.content
                if len(data) < 32 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
                    continue
                tmp = dest.with_suffix(f".{threading.get_ident()}.tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
                return True
            except Exception:
                continue
        return False

    downloaded = 0
    failed = 0
    total_n = len(target_items)
    done_n = reused

    if to_fetch:
        with ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="stonefish-sync-icon") as pool:
            futs = [pool.submit(_fetch_one, sid, nk, dest) for sid, nk, dest in to_fetch]
            for fut in as_completed(futs):
                ok = False
                try:
                    ok = bool(fut.result())
                except Exception:
                    ok = False
                if ok:
                    downloaded += 1
                else:
                    failed += 1
                done_n += 1
                if progress_cb is not None and (done_n % 150 == 0 or done_n == total_n):
                    progress_cb(done_n, total_n, downloaded, reused, failed)
    elif progress_cb is not None:
        progress_cb(done_n, total_n, downloaded, reused, failed)

    return UnitIconSyncSummary(
        total_requested=total_n,
        ally_count=ally_cnt,
        enemy_count=enemy_cnt,
        newly_downloaded=downloaded,
        reused_count=reused,
        failed_count=failed,
        avatar_dir=str(av_dir),
        enemy_dir=str(en_dir),
        elapsed_sec=round(time.perf_counter() - t0, 2),
        skill_count=skill_cnt,
        skill_dir=str(sk_dir),
    )
