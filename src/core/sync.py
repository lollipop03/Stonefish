"""Synchronize pinned ArknightsGamedata files from GitHub without cloning the full repo.

Usage:
    python -m src.core.sync                    # Download files pinned in gamedata.lock.json
    python -m src.core.sync --update-lock      # Check upstream latest commit, update lock & download
    python -m src.core.sync --check-only       # Only report whether upstream has a newer commit
    python -m src.core.sync --server kr        # Switch target server (kr/cn/en/jp/tw)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from src.core.config import (
    DATA_DIR,
    DEFAULT_EXCEL_TABLES,
    DEFAULT_EXTRA_GAMEDATA_FILES,
    LOCK_FILE,
    SUPPORTED_SERVERS,
)

GITHUB_API_BASE = "https://api.github.com"
GITHUB_WEB_BASE = "https://github.com"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com"
USER_AGENT = "Stonefish-Gamedata-Sync/1.0"
REQUEST_TIMEOUT_SEC = 60
_SHA40_RE = re.compile(r"\b([0-9a-f]{40})\b", re.IGNORECASE)
_ATOM_NS = {"a": "http://www.w3.org/2005/Atom"}


@dataclass(frozen=True)
class SyncResult:
    updated: bool
    previous_sha: str
    current_sha: str
    downloaded_files: list[Path]
    skipped_files: list[Path]


def _build_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def load_lock(lock_path: Path = LOCK_FILE) -> dict[str, Any]:
    if not lock_path.exists():
        raise FileNotFoundError(f"Lock file not found: {lock_path}")
    return json.loads(lock_path.read_text(encoding="utf-8"))


def save_lock(lock_data: dict[str, Any], lock_path: Path = LOCK_FILE) -> None:
    lock_path.write_text(
        json.dumps(lock_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_latest_commit_from_atom(repo: str, branch: str) -> tuple[str, str]:
    """Fallback: fetch latest commit (sha, updated_iso) from GitHub's Atom feed."""
    url = f"{GITHUB_WEB_BASE}/{repo}/commits/{branch}.atom"
    resp = requests.get(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/atom+xml, application/xml"},
        timeout=REQUEST_TIMEOUT_SEC,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    entry = root.find("a:entry", _ATOM_NS)
    if entry is None:
        raise ValueError(f"No <entry> found in Atom feed: {url}")

    sha = ""
    id_el = entry.find("a:id", _ATOM_NS)
    if id_el is not None and id_el.text:
        m = _SHA40_RE.search(id_el.text)
        if m:
            sha = m.group(1).lower()
    if not sha:
        for link_el in entry.findall("a:link", _ATOM_NS):
            href = link_el.attrib.get("href", "")
            m = re.search(r"/commit/([0-9a-f]{40})", href, re.IGNORECASE)
            if m:
                sha = m.group(1).lower()
                break
    if not sha:
        raise ValueError(f"Could not extract commit SHA from Atom feed: {url}")

    updated_el = entry.find("a:updated", _ATOM_NS)
    committed_at = updated_el.text.strip() if (updated_el is not None and updated_el.text) else ""
    return sha, committed_at


def _fetch_latest_commit_from_git(repo: str, branch: str) -> tuple[str, str]:
    """Secondary fallback: resolve branch HEAD SHA via `git ls-remote`."""
    remote_url = f"{GITHUB_WEB_BASE}/{repo}.git"
    ref = f"refs/heads/{branch}"
    proc = subprocess.run(
        ["git", "ls-remote", remote_url, ref],
        capture_output=True,
        text=True,
        timeout=REQUEST_TIMEOUT_SEC,
        check=True,
    )
    for line in proc.stdout.splitlines():
        parts = line.split()
        if parts and _SHA40_RE.fullmatch(parts[0]):
            return parts[0].lower(), ""
    raise ValueError(f"Could not extract commit SHA from git ls-remote {remote_url} {ref}")


def fetch_latest_commit(repo: str, branch: str) -> tuple[str, str]:
    """Return (commit_sha, committed_at_iso) for the upstream branch HEAD."""
    url = f"{GITHUB_API_BASE}/repos/{repo}/commits/{branch}"
    try:
        resp = requests.get(url, headers=_build_headers(), timeout=REQUEST_TIMEOUT_SEC)
        if resp.status_code in (403, 429):
            raise requests.HTTPError(
                f"{resp.status_code} throttled/forbidden for {url}", response=resp
            )
        resp.raise_for_status()
        payload = resp.json()
        sha = payload["sha"]
        committed_at = (
            payload.get("commit", {}).get("committer", {}).get("date")
            or payload.get("commit", {}).get("author", {}).get("date")
            or ""
        )
        return sha, committed_at
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status not in (403, 429):
            raise
    try:
        return _fetch_latest_commit_from_atom(repo, branch)
    except Exception:
        return _fetch_latest_commit_from_git(repo, branch)


def build_raw_url(repo: str, commit_sha: str, file_path: str) -> str:
    clean_path = file_path.lstrip("/")
    return f"{GITHUB_RAW_BASE}/{repo}/{commit_sha}/{clean_path}"


def local_path_for(file_path: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / Path(file_path)


def download_file(url: str, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    digest = hashlib.sha256()

    with requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        stream=True,
        timeout=REQUEST_TIMEOUT_SEC,
    ) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    out.write(chunk)
                    digest.update(chunk)

    tmp_path.replace(dest)
    return digest.hexdigest()


def rewrite_files_for_server(server: str) -> list[str]:
    if server not in SUPPORTED_SERVERS:
        raise ValueError(
            f"Unsupported server '{server}'. Choose from: {', '.join(SUPPORTED_SERVERS)}"
        )
    excel_files = [f"{server}/gamedata/excel/{name}" for name in DEFAULT_EXCEL_TABLES]
    extra_files = [f"{server}/gamedata/{rel}" for rel in DEFAULT_EXTRA_GAMEDATA_FILES]
    return excel_files + extra_files


def normalize_server_list(servers: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in servers:
        srv = str(raw).strip().lower()
        if not srv:
            continue
        if srv not in SUPPORTED_SERVERS:
            raise ValueError(
                f"Unsupported server '{srv}'. Choose from: {', '.join(SUPPORTED_SERVERS)}"
            )
        if srv not in out:
            out.append(srv)
    return out


def get_configured_servers(lock_data: dict[str, Any]) -> list[str]:
    active = str(lock_data.get("server") or "kr").strip().lower()
    raw_servers = lock_data.get("servers")
    if isinstance(raw_servers, list) and raw_servers:
        servers = normalize_server_list(raw_servers)
    else:
        servers = [active] if active in SUPPORTED_SERVERS else ["kr"]
    if active in SUPPORTED_SERVERS and active not in servers:
        servers.insert(0, active)
    return servers


def rewrite_files_for_servers(servers: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for srv in normalize_server_list(servers):
        for rel in rewrite_files_for_server(srv):
            if rel not in seen:
                seen.add(rel)
                out.append(rel)
    return out


def list_cached_servers(data_dir: Path = DATA_DIR) -> list[str]:
    """Return servers whose core character_table.json is already cached locally."""
    return [
        srv
        for srv in SUPPORTED_SERVERS
        if (data_dir / srv / "gamedata" / "excel" / "character_table.json").exists()
    ]


def is_server_cached(server: str, data_dir: Path = DATA_DIR) -> bool:
    """Return True if all default gamedata tables for `server` exist in `data_dir`."""
    return all(
        local_path_for(rel, data_dir=data_dir).exists()
        for rel in rewrite_files_for_server(server)
    )


def switch_server(
    server: str,
    *,
    lock_path: Path = LOCK_FILE,
    data_dir: Path = DATA_DIR,
    sync_if_missing: bool = True,
) -> SyncResult:
    """Switch the active server in gamedata.lock.json without wiping other cached servers."""
    target = str(server).strip().lower()
    if target not in SUPPORTED_SERVERS:
        raise ValueError(
            f"Unsupported server '{server}'. Choose from: {', '.join(SUPPORTED_SERVERS)}"
        )
    lock_data = load_lock(lock_path)
    sha = str(lock_data.get("commit_sha") or "")
    configured = get_configured_servers(lock_data)
    if target not in configured:
        configured.append(target)

    if is_server_cached(target, data_dir=data_dir):
        lock_data["server"] = target
        lock_data["servers"] = configured
        existing_files = list(lock_data.get("files") or [])
        for rel in rewrite_files_for_servers(configured):
            if rel not in existing_files:
                existing_files.append(rel)
        lock_data["files"] = existing_files
        file_hashes: dict[str, str] = dict(lock_data.get("file_hashes") or {})
        for rel in rewrite_files_for_server(target):
            dest = local_path_for(rel, data_dir=data_dir)
            if rel not in file_hashes and dest.exists():
                file_hashes[rel] = compute_sha256(dest)
        lock_data["file_hashes"] = file_hashes
        save_lock(lock_data, lock_path)
        return SyncResult(
            updated=False,
            previous_sha=sha,
            current_sha=sha,
            downloaded_files=[],
            skipped_files=[local_path_for(r, data_dir=data_dir) for r in rewrite_files_for_server(target)],
        )

    if not sync_if_missing:
        raise FileNotFoundError(
            f"서버 '{target}'의 로컬 캐시가 완전하지 않습니다. 먼저 `python -m src.main sync --add-server {target}`를 실행하세요."
        )

    return sync_gamedata(
        lock_path=lock_path,
        data_dir=data_dir,
        server=target,
        add_servers=[target],
    )


def sync_gamedata(
    *,
    lock_path: Path = LOCK_FILE,
    data_dir: Path = DATA_DIR,
    update_lock: bool = False,
    force: bool = False,
    server: str | None = None,
    servers: Sequence[str] | None = None,
    add_servers: Sequence[str] | None = None,
    check_only: bool = False,
) -> SyncResult:
    lock_data = load_lock(lock_path)
    repo = lock_data["repo"]
    branch = lock_data.get("branch", "master")
    previous_sha = lock_data.get("commit_sha", "")
    current_sha = previous_sha
    lock_changed = False

    active_server = str(lock_data.get("server") or "kr").strip().lower()
    configured_servers = get_configured_servers(lock_data)

    if server:
        target = str(server).strip().lower()
        if target not in SUPPORTED_SERVERS:
            raise ValueError(
                f"Unsupported server '{server}'. Choose from: {', '.join(SUPPORTED_SERVERS)}"
            )
        if target != active_server:
            active_server = target
            lock_data["server"] = active_server
            lock_changed = True
        if active_server not in configured_servers:
            configured_servers.append(active_server)
            lock_changed = True

    if servers is not None:
        new_servers = normalize_server_list(servers)
        if not new_servers:
            raise ValueError("servers list cannot be empty.")
        if active_server not in new_servers:
            active_server = new_servers[0]
            lock_data["server"] = active_server
        if new_servers != configured_servers:
            configured_servers = new_servers
            lock_changed = True

    if add_servers:
        for srv in normalize_server_list(add_servers):
            if srv not in configured_servers:
                configured_servers.append(srv)
                lock_changed = True

    if lock_data.get("servers") != configured_servers:
        lock_data["servers"] = configured_servers
        lock_changed = True

    required_files = rewrite_files_for_servers(configured_servers)
    if servers is not None:
        # When explicitly replacing the server list, prune files from removed servers.
        if lock_data.get("files") != required_files:
            lock_data["files"] = required_files
            lock_changed = True
    else:
        existing_files = list(lock_data.get("files") or [])
        for req in required_files:
            if req not in existing_files:
                existing_files.append(req)
                lock_changed = True
        lock_data["files"] = existing_files

    if update_lock or check_only:
        latest_sha, committed_at = fetch_latest_commit(repo, branch)
        if check_only:
            return SyncResult(
                updated=(latest_sha != previous_sha),
                previous_sha=previous_sha,
                current_sha=latest_sha,
                downloaded_files=[],
                skipped_files=[],
            )
        if latest_sha != previous_sha:
            current_sha = latest_sha
            lock_data["commit_sha"] = latest_sha
            lock_data["committed_at"] = committed_at
            lock_data["file_hashes"] = {}
            lock_changed = True
        elif not lock_data.get("committed_at") and committed_at:
            lock_data["committed_at"] = committed_at
            lock_changed = True

    if not current_sha:
        raise ValueError(
            "commit_sha is empty in gamedata.lock.json. Run with --update-lock first."
        )

    file_hashes: dict[str, str] = dict(lock_data.get("file_hashes") or {})
    downloaded_files: list[Path] = []
    skipped_files: list[Path] = []

    for rel_path in lock_data["files"]:
        dest = local_path_for(rel_path, data_dir=data_dir)
        expected_hash = file_hashes.get(rel_path)

        if not force and dest.exists() and expected_hash:
            actual_hash = compute_sha256(dest)
            if actual_hash == expected_hash:
                skipped_files.append(dest)
                continue

        url = build_raw_url(repo, current_sha, rel_path)
        actual_hash = download_file(url, dest)

        if expected_hash and not lock_changed and not force and actual_hash != expected_hash:
            dest.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for {rel_path} at commit {current_sha}: "
                f"expected {expected_hash}, got {actual_hash}"
            )

        if file_hashes.get(rel_path) != actual_hash:
            file_hashes[rel_path] = actual_hash
            lock_changed = True

        downloaded_files.append(dest)

    if lock_changed:
        lock_data["file_hashes"] = file_hashes
        save_lock(lock_data, lock_path)

    return SyncResult(
        updated=(current_sha != previous_sha),
        previous_sha=previous_sha,
        current_sha=current_sha,
        downloaded_files=downloaded_files,
        skipped_files=skipped_files,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync pinned ArknightsGamedata JSON files into local cache."
    )
    parser.add_argument(
        "--update-lock",
        action="store_true",
        help="Check upstream HEAD and update gamedata.lock.json if a newer commit exists.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check if upstream has a newer commit without downloading or modifying files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download all files even if local cache matches recorded hashes.",
    )
    parser.add_argument(
        "--server",
        choices=SUPPORTED_SERVERS,
        default=None,
        help="Switch active server folder (kr, cn, en, jp, tw) while preserving other cached servers.",
    )
    parser.add_argument(
        "--servers",
        nargs="+",
        choices=SUPPORTED_SERVERS,
        default=None,
        help="Sync an explicit list of servers (e.g. --servers kr cn).",
    )
    parser.add_argument(
        "--add-server",
        action="append",
        choices=SUPPORTED_SERVERS,
        default=None,
        help="Add one or more servers to sync alongside the active server (repeatable).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = sync_gamedata(
        update_lock=args.update_lock,
        force=args.force,
        server=args.server,
        servers=args.servers,
        add_servers=args.add_server,
        check_only=args.check_only,
    )

    if args.check_only:
        if result.updated:
            print(
                f"[UPDATE AVAILABLE] {result.previous_sha[:10]} -> {result.current_sha[:10]}"
            )
        else:
            print(f"[UP TO DATE] {result.current_sha[:10]}")
        return 0

    status = "UPDATED" if result.updated else "PINNED"
    print(
        f"[{status}] commit={result.current_sha[:10]} "
        f"downloaded={len(result.downloaded_files)} skipped={len(result.skipped_files)}"
    )
    for path in result.downloaded_files:
        print(f"  + {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
