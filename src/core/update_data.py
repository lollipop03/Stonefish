"""End-to-end cached gamedata update pipeline for Stonefish.

Runs the safe, model-preserving refresh sequence:
  1. Snapshot pre-update baseline stats (commit, operators, loadouts, names, enemies, levelIds)
  2. Sync pinned JSON tables across configured servers (`update_lock=True`, with Atom/git 429 fallback)
  3. Rebuild operator/loadout vectors & multilingual name map (when updated, missing, or forced)
  4. Download newly added stage & roguelike level JSONs for the active server
  5. Incrementally sync ally, enemy, and skill PNG icons
  6. Run integrity & parser audit pytest suite

Intentionally preserves `artifacts/map_pattern_codebook.*`, `artifacts/pattern_placement_priors.npz`,
and trained checkpoints (`records/*.pt`) so existing motif IDs and model weights stay valid.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from src.core.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    LOCK_FILE,
    METADATA_ARTIFACT,
    OPERATORS_ARTIFACT,
    PROJECT_ROOT,
)
from src.core.operator_names import NAMES_ARTIFACT, build_operator_names
from src.core.sync import load_lock, sync_gamedata
from src.core.unit_icons import sync_unit_icons
from src.operators.vectorizer import build_artifacts
from src.sim.stage import _fetch_and_cache_gamedata_file

DEFAULT_AUDIT_TESTS: tuple[str, ...] = (
    "tests/test_enemy_audit.py",
    "tests/test_data_integrity.py",
    "tests/test_multiserver.py",
    "tests/test_unit_icons.py",
    "tests/test_roguelike.py",
    "tests/test_skill_audit.py",
    "tests/test_gimmick_audit.py",
)


@dataclass(frozen=True)
class UpdateBaseline:
    """Snapshot of local lock, artifacts, and KR/active-server table counts before syncing."""

    commit_sha: str = ""
    committed_at: str = ""
    server: str = "kr"
    operator_count: int = 0
    loadout_count: int = 0
    char_ids: frozenset[str] = field(default_factory=frozenset)
    name_char_ids: frozenset[str] = field(default_factory=frozenset)
    enemy_count: int = 0
    had_prev_stage_table: bool = False
    prev_level_ids: frozenset[str] = field(default_factory=frozenset)


def _read_json_safe(path: Path) -> object | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def collect_level_ids(data_dir: Path, server: str) -> tuple[bool, set[str]]:
    """Return `(stage_table_existed, lowercase_level_ids)` from stage & roguelike tables."""
    excel_dir = data_dir / server / "gamedata" / "excel"
    stage_path = excel_dir / "stage_table.json"
    roguelike_path = excel_dir / "roguelike_topic_table.json"

    level_ids: set[str] = set()
    stage_data = _read_json_safe(stage_path)
    had_stage_table = isinstance(stage_data, dict)
    if had_stage_table:
        for entry in (stage_data.get("stages") or {}).values():
            if isinstance(entry, dict) and entry.get("levelId"):
                level_ids.add(str(entry["levelId"]).strip().lower())

    rl_data = _read_json_safe(roguelike_path)
    if isinstance(rl_data, dict):
        for detail in (rl_data.get("details") or {}).values():
            if not isinstance(detail, dict):
                continue
            for entry in (detail.get("stages") or {}).values():
                if isinstance(entry, dict) and entry.get("levelId"):
                    level_ids.add(str(entry["levelId"]).strip().lower())

    return had_stage_table, level_ids


def _count_enemy_handbook(data_dir: Path, server: str) -> int:
    hb_path = data_dir / server / "gamedata" / "excel" / "enemy_handbook_table.json"
    hb_data = _read_json_safe(hb_path)
    if not isinstance(hb_data, dict):
        return 0
    return len(hb_data.get("enemyData") or {})


def capture_baseline(
    lock_path: Path = LOCK_FILE,
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> UpdateBaseline:
    """Capture pre-sync state gracefully, tolerating missing files on fresh clones."""
    commit_sha = ""
    committed_at = ""
    server = "kr"
    if lock_path.is_file():
        try:
            lock_data = load_lock(lock_path)
            commit_sha = str(lock_data.get("commit_sha") or "")
            committed_at = str(lock_data.get("committed_at") or "")
            server = str(lock_data.get("server") or "kr").strip().lower() or "kr"
        except Exception:
            pass

    meta_data = _read_json_safe(artifacts_dir / METADATA_ARTIFACT.name)
    operator_count = int(meta_data.get("operator_count") or 0) if isinstance(meta_data, dict) else 0
    loadout_count = int(meta_data.get("loadout_count") or 0) if isinstance(meta_data, dict) else 0

    ops_data = _read_json_safe(artifacts_dir / OPERATORS_ARTIFACT.name)
    char_ids = (
        frozenset(
            str(o["char_id"])
            for o in ops_data
            if isinstance(o, dict) and o.get("char_id")
        )
        if isinstance(ops_data, list)
        else frozenset()
    )

    names_data = _read_json_safe(artifacts_dir / NAMES_ARTIFACT.name)
    name_char_ids = (
        frozenset(str(k) for k in names_data.keys())
        if isinstance(names_data, dict)
        else frozenset()
    )

    had_prev_stage_table, prev_level_ids = collect_level_ids(data_dir, server)
    enemy_count = _count_enemy_handbook(data_dir, server)

    return UpdateBaseline(
        commit_sha=commit_sha,
        committed_at=committed_at,
        server=server,
        operator_count=operator_count,
        loadout_count=loadout_count,
        char_ids=char_ids,
        name_char_ids=name_char_ids,
        enemy_count=enemy_count,
        had_prev_stage_table=had_prev_stage_table,
        prev_level_ids=frozenset(prev_level_ids),
    )


def sync_new_level_jsons(
    server: str,
    level_ids: Iterable[str],
    *,
    data_dir: Path = DATA_DIR,
    lock_path: Path = LOCK_FILE,
    workers: int = 8,
) -> tuple[int, int, list[tuple[str, str]]]:
    """Download missing `levels/<level_id>.json` files concurrently for `server`.

    Returns `(downloaded_count, skipped_existing_count, failures)`.
    """
    unique_ids = sorted({str(lid).strip().lower() for lid in level_ids if str(lid).strip()})
    lvl_root = data_dir / server / "gamedata" / "levels"
    to_download: list[str] = []
    skipped_existing = 0
    for lid in unique_ids:
        dest = lvl_root / f"{lid}.json"
        if dest.is_file():
            skipped_existing += 1
        else:
            to_download.append(lid)

    if not to_download:
        return 0, skipped_existing, []

    downloaded = 0
    failures: list[tuple[str, str]] = []

    def _download_one(lid: str) -> str:
        _fetch_and_cache_gamedata_file(
            f"levels/{lid}.json",
            data_dir=data_dir,
            lock_file=lock_path,
            server=server,
        )
        return lid

    max_workers = max(1, int(workers))
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="stonefish-lvl") as pool:
        futs = {pool.submit(_download_one, lid): lid for lid in to_download}
        for fut in as_completed(futs):
            lid = futs[fut]
            try:
                fut.result()
                downloaded += 1
            except Exception as exc:
                failures.append((lid, str(exc)))

    return downloaded, skipped_existing, failures


def _print_new_operators(
    baseline: UpdateBaseline,
    artifacts_dir: Path,
) -> tuple[int, int, int]:
    """Print newly added active-server & CN-ahead operators and return `(ops, loadouts, names)` counts."""
    meta_data = _read_json_safe(artifacts_dir / METADATA_ARTIFACT.name)
    ops_count = int(meta_data.get("operator_count") or 0) if isinstance(meta_data, dict) else 0
    loadout_count = int(meta_data.get("loadout_count") or 0) if isinstance(meta_data, dict) else 0

    ops_data = _read_json_safe(artifacts_dir / OPERATORS_ARTIFACT.name)
    ops_by_id = (
        {
            str(o["char_id"]): o
            for o in ops_data
            if isinstance(o, dict) and o.get("char_id")
        }
        if isinstance(ops_data, list)
        else {}
    )
    names_data = _read_json_safe(artifacts_dir / NAMES_ARTIFACT.name)
    names_map = names_data if isinstance(names_data, dict) else {}

    new_srv_ops = sorted(set(ops_by_id) - set(baseline.char_ids))
    if new_srv_ops:
        print(f"  신규 {baseline.server.upper()} 오퍼레이터 (+{len(new_srv_ops)}):")
        for cid in new_srv_ops:
            o = ops_by_id[cid]
            print(
                f"    + {cid}: {o.get('name', '')} "
                f"({o.get('rarity', '?')}★ {o.get('profession', '')}/{o.get('sub_profession_id', '')})"
            )

    new_names = sorted(set(names_map) - set(baseline.name_char_ids))
    new_cn_only = [cid for cid in new_names if cid not in ops_by_id]
    if new_cn_only:
        print(f"  신규 CN 선행 오퍼레이터 (+{len(new_cn_only)}):")
        for cid in new_cn_only:
            n = names_map.get(cid) or {}
            print(f"    + {cid}: cn={n.get('cn', '')} / en={n.get('en', '')}")

    return ops_count, loadout_count, len(names_map)


def run_update_pipeline(
    *,
    check_only: bool = False,
    force: bool = False,
    skip_levels: bool = False,
    all_levels: bool = False,
    skip_icons: bool = False,
    skip_tests: bool = False,
    workers: int = 12,
    lock_path: Path = LOCK_FILE,
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    project_root: Path = PROJECT_ROOT,
) -> int:
    """Execute the full cached gamedata update pipeline and return a shell exit code."""
    print("=== [1/6] 현재 로컬 캐시 기준선 확인 ===", flush=True)
    baseline = capture_baseline(lock_path=lock_path, data_dir=data_dir, artifacts_dir=artifacts_dir)
    prev_sha_short = baseline.commit_sha[:10] if baseline.commit_sha else "(없음)"
    print(
        f"  server={baseline.server} | commit={prev_sha_short} | "
        f"ops={baseline.operator_count} | loadouts={baseline.loadout_count} | "
        f"names={len(baseline.name_char_ids)} | enemies={baseline.enemy_count} | "
        f"levels={len(baseline.prev_level_ids)}",
        flush=True,
    )

    print("\n=== [2/6] 업스트림 ArknightsGamedata 동기화 ===", flush=True)
    sync_result = sync_gamedata(
        lock_path=lock_path,
        data_dir=data_dir,
        update_lock=True,
        force=force,
        check_only=check_only,
    )
    if check_only:
        if sync_result.updated:
            print(
                f"[UPDATE AVAILABLE] {sync_result.previous_sha[:10]} -> {sync_result.current_sha[:10]}"
            )
        else:
            print(f"[UP TO DATE] {sync_result.current_sha[:10]}")
        return 0

    lock_after = load_lock(lock_path) if lock_path.is_file() else {}
    active_server = str(lock_after.get("server") or baseline.server or "kr").strip().lower()
    curr_sha = sync_result.current_sha
    curr_sha_short = curr_sha[:10] if curr_sha else "(없음)"
    status_tag = "UPDATED" if sync_result.updated else "PINNED"
    print(
        f"  [{status_tag}] server={active_server} commit={curr_sha_short} "
        f"downloaded={len(sync_result.downloaded_files)} skipped={len(sync_result.skipped_files)}",
        flush=True,
    )

    print("\n=== [3/6] 오퍼레이터/로드아웃 벡터 및 다국어 이름 맵 재빌드 ===", flush=True)
    meta_path = artifacts_dir / METADATA_ARTIFACT.name
    names_path = artifacts_dir / NAMES_ARTIFACT.name
    meta_after_sync = _read_json_safe(meta_path)
    meta_sha = str(meta_after_sync.get("commit_sha") or "") if isinstance(meta_after_sync, dict) else ""
    needs_rebuild = (
        bool(sync_result.updated)
        or bool(sync_result.downloaded_files)
        or bool(force)
        or (not meta_path.is_file())
        or (not names_path.is_file())
        or (meta_sha != curr_sha)
    )
    if needs_rebuild:
        _, metadata = build_artifacts(artifacts_dir=artifacts_dir, server=active_server)
        name_count = build_operator_names(names_path, data_dir=data_dir, lock_path=lock_path)
        print(
            f"  [REBUILT] server={metadata.server} operators={metadata.operator_count} "
            f"loadouts={metadata.loadout_count} dims={metadata.total_dimensions} names={name_count}",
            flush=True,
        )
    else:
        print(
            f"  [SKIP] 아티팩트가 이미 현재 lock 커밋({curr_sha_short})과 일치합니다.",
            flush=True,
        )

    print("\n=== [4/6] 스테이지/통합전략 레벨 JSON 캐시 확인 ===", flush=True)
    lvl_downloaded = 0
    lvl_skipped = 0
    lvl_failures: list[tuple[str, str]] = []
    curr_had_stage, curr_level_ids = collect_level_ids(data_dir, active_server)
    if skip_levels:
        print("  [SKIP] --skip-levels 옵션으로 레벨 JSON 다운로드를 건너뜁니다.", flush=True)
    elif not curr_had_stage:
        print("  [SKIP] stage_table.json이 없어 레벨 JSON 다운로드를 건너뜁니다.", flush=True)
    else:
        if all_levels:
            target_levels = sorted(curr_level_ids)
            mode_desc = "전체 미캐시"
        elif baseline.had_prev_stage_table:
            target_levels = sorted(curr_level_ids - set(baseline.prev_level_ids))
            mode_desc = "신규 추가"
        else:
            target_levels = []
            print(
                "  [NOTE] 이전 stage_table.json이 없어(초기 클론) 신규 차분을 계산할 수 없습니다. "
                "전체 레벨을 미리 받으려면 --all-levels 옵션을 사용하세요.",
                flush=True,
            )
            mode_desc = ""

        if mode_desc:
            print(f"  대상({mode_desc}): {len(target_levels)}건", flush=True)
            if target_levels:
                lvl_downloaded, lvl_skipped, lvl_failures = sync_new_level_jsons(
                    active_server,
                    target_levels,
                    data_dir=data_dir,
                    lock_path=lock_path,
                    workers=max(1, min(int(workers), 12)),
                )
                print(
                    f"  [LEVELS] downloaded={lvl_downloaded} cached={lvl_skipped} failed={len(lvl_failures)}",
                    flush=True,
                )
                for lid, err in lvl_failures[:10]:
                    print(f"    ! {lid}: {err}", flush=True)

    print("\n=== [5/6] 인게임 아바타/적/스킬 아이콘 증분 동기화 ===", flush=True)
    icon_summary = None
    if skip_icons:
        print("  [SKIP] --skip-icons 옵션으로 아이콘 동기화를 건너뜁니다.", flush=True)
    else:
        def _icon_progress(done: int, tot: int, new_c: int, reuse_c: int, fail_c: int) -> None:
            print(
                f"  [{done}/{tot}] 신규={new_c}, 캐시재사용={reuse_c}, 미존재/실패={fail_c}",
                flush=True,
            )

        icon_summary = sync_unit_icons(
            include_allies=True,
            include_enemies=True,
            include_skills=True,
            workers=max(1, int(workers)),
            force=force,
            progress_cb=_icon_progress,
        )
        print(
            f"  [ICONS] total={icon_summary.total_requested} "
            f"new={icon_summary.newly_downloaded} reused={icon_summary.reused_count} "
            f"missing={icon_summary.failed_count} time={icon_summary.elapsed_sec:.1f}s",
            flush=True,
        )

    print("\n=== [6/6] 무결성 및 파서 감사 테스트 ===", flush=True)
    if skip_tests:
        print("  [SKIP] --skip-tests 옵션으로 테스트를 건너뜁니다.", flush=True)
    else:
        cmd = [sys.executable, "-m", "pytest", *DEFAULT_AUDIT_TESTS, "-q"]
        proc = subprocess.run(cmd, cwd=str(project_root))
        if proc.returncode != 0:
            print(
                f"\n[FAILED] 무결성/감사 테스트가 실패했습니다 (exit={proc.returncode}). "
                "위 오류 로그를 확인하세요.",
                file=sys.stderr,
                flush=True,
            )
            return int(proc.returncode)

    print("\n=== 업데이트 요약 ===", flush=True)
    print(f"  커밋: {prev_sha_short} -> {curr_sha_short}")
    ops_after, lo_after, names_after = _print_new_operators(baseline, artifacts_dir)
    enemies_after = _count_enemy_handbook(data_dir, active_server)
    print(
        f"  오퍼레이터: {baseline.operator_count} -> {ops_after} ({ops_after - baseline.operator_count:+d}) | "
        f"로드아웃: {baseline.loadout_count} -> {lo_after} ({lo_after - baseline.loadout_count:+d}) | "
        f"이름 맵: {len(baseline.name_char_ids)} -> {names_after} ({names_after - len(baseline.name_char_ids):+d})"
    )
    print(
        f"  적 도감: {baseline.enemy_count} -> {enemies_after} ({enemies_after - baseline.enemy_count:+d}) | "
        f"레벨 ID: {len(baseline.prev_level_ids)} -> {len(curr_level_ids)} ({len(curr_level_ids) - len(baseline.prev_level_ids):+d}) "
        f"(다운로드 {lvl_downloaded}건, 실패 {len(lvl_failures)}건)"
    )
    if icon_summary is not None:
        print(
            f"  아이콘: 신규 {icon_summary.newly_downloaded}건 / "
            f"재사용 {icon_summary.reused_count}건 / 미존재 {icon_summary.failed_count}건"
        )
    print("  보존됨: map_pattern_codebook, pattern_placement_priors, records/*.pt (재학습 없이 호환 유지)")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="update-data",
        description="Stonefish 캐시 게임 데이터·아티팩트·신규 레벨·아이콘 일괄 업데이트 도구",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="업스트림 최신 커밋 여부만 확인 (파일 수정 없음)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="해시 일치 여부와 무관하게 테이블·아티팩트·아이콘 강제 갱신",
    )
    parser.add_argument(
        "--skip-levels",
        action="store_true",
        help="신규 스테이지/통합전략 레벨 JSON 다운로드 생략",
    )
    parser.add_argument(
        "--all-levels",
        action="store_true",
        help="신규뿐 아니라 미캐시된 전체 레벨 JSON 다운로드",
    )
    parser.add_argument(
        "--skip-icons",
        action="store_true",
        help="인게임 아바타/적/스킬 아이콘 동기화 생략",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="완료 후 pytest 무결성·감사 테스트 생략",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="병렬 다운로드 워커 수 (기본 12)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass
    args = build_arg_parser().parse_args(argv)
    return run_update_pipeline(
        check_only=args.check_only,
        force=args.force,
        skip_levels=args.skip_levels,
        all_levels=args.all_levels,
        skip_icons=args.skip_icons,
        skip_tests=args.skip_tests,
        workers=args.workers,
    )


if __name__ == "__main__":
    sys.exit(main())
