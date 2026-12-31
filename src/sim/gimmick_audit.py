"""Self-maintaining 3-tier (Solid / Stub / Soft) stage gimmick & enemy trait auditor.

Single Source of Truth (SSOT) architecture:
  - Devices & Tiles: derived directly from `src.sim.native_bridge` (`SUPPORTED_DEVICE_IDS`,
    `STUB_DEVICE_IDS`, `SUPPORTED_TILE_KEYS`, `STUB_TILE_KEYS`, `COSMETIC_DEVICE_IDS`,
    `COSMETIC_TILE_KEYS`).
  - Runes & GlobalBuffs: derived directly from `StageRuneModifiers.unhandled_runes` /
    `stub_runes` / `soft_unhandled_runes` populated by `_parse_stage_runes` in `src.sim.battle_sim`.
  - Enemy Skills & Talents: derived directly from `StageEnemyEntry.unhandled_skills` /
    `stub_skills` / `unhandled_talents` populated by `_resolve_stage_enemy_entry` in `src.sim.stage`,
    plus `audit_enemy_entry` and a minimal override map for special map-level enemy scripts.
  - Wave Actions & Active Token Cards: inspected directly from `level_json["waves"]` and
    `stage.predefined_devices` (`is_card=True` and wave-activated hidden devices).

Severity tiers:
  - **solid** (sim-impacting / unregistered): shown in Map Viewer GUI & CLI; determines `is_clean`.
  - **stub**  (registered / silenced / no-op runtime): shown as info badge in GUI & CLI; determines `is_strictly_clean`.
  - **soft**  (non-sim-impacting / cosmetic / inactive-mode / minor unparsed metadata):
              hidden from GUI to prevent noise, inspectable via CLI (`python -m src.sim.gimmick_audit`).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.sim.battle_sim_models import StageRuneModifiers
from src.sim.enemy_audit import audit_enemy_entry
from src.sim.stage import StageProfile, StageRepository

# Minimal override map ONLY for enemies with custom map-level scripts not captured by
# generic skill/talent parsing. Cleared in g18 once all 4 entries were handled in `stage.py`.
SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS: dict[str, str] = {}

_UNHANDLED_WAVE_ACTION_TYPES: frozenset[str] = frozenset({"WITHDRAW_PREDEFINED", "BATTLE_EVENTS"})


@dataclass(frozen=True)
class GimmickWarning:
    severity: str  # "solid" | "stub" | "soft"
    category: str  # "tile" | "device" | "rune" | "enemy" | "wave"
    code: str
    detail: str


@dataclass
class StageGimmickAudit:
    stage_id: str
    stage_code: str
    is_clean: bool
    # Solid (sim-impacting) lists — backward-compatible with sim_to_real_audit & API
    unsupported_tiles: list[str] = field(default_factory=list)
    unsupported_runes: list[str] = field(default_factory=list)
    unsupported_enemies: list[str] = field(default_factory=list)
    unsupported_devices: list[str] = field(default_factory=list)
    # Soft (non-sim-impacting / CLI-only) lists
    soft_tiles: list[str] = field(default_factory=list)
    soft_runes: list[str] = field(default_factory=list)
    soft_enemies: list[str] = field(default_factory=list)
    soft_devices: list[str] = field(default_factory=list)
    # Structured warning entries
    solid_warnings: list[GimmickWarning] = field(default_factory=list)
    soft_warnings: list[GimmickWarning] = field(default_factory=list)
    # Additive 3-tier stub/no-op tracking
    is_strictly_clean: bool = True
    stubbed_tiles: list[str] = field(default_factory=list)
    stubbed_runes: list[str] = field(default_factory=list)
    stubbed_enemies: list[str] = field(default_factory=list)
    stubbed_devices: list[str] = field(default_factory=list)
    unsupported_wave_actions: list[str] = field(default_factory=list)
    stub_warnings: list[GimmickWarning] = field(default_factory=list)

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "is_clean": bool(self.is_clean),
            "is_strictly_clean": bool(self.is_strictly_clean),
            "unsupported_tiles": list(self.unsupported_tiles),
            "unsupported_runes": list(self.unsupported_runes),
            "unsupported_enemies": list(self.unsupported_enemies),
            "unsupported_devices": list(self.unsupported_devices),
            "solid_warnings": [asdict(w) for w in self.solid_warnings],
            "stub_warnings": [asdict(w) for w in self.stub_warnings],
            "stub_warning_count": len(self.stub_warnings),
            "soft_warning_count": len(self.soft_warnings),
        }


def _classify_stage_category(stage_id: str) -> str:
    if stage_id.startswith(("ro1_", "ro2_", "ro3_", "ro4_", "ro5_", "ro6_", "rogue")):
        return "roguelike"
    if stage_id.startswith("lt_"):
        return "sss"
    if "multi" in stage_id:
        return "multi"
    if stage_id.startswith("camp_"):
        return "camp"
    if "bossrush" in stage_id:
        return "other"
    if stage_id.startswith(("main_", "hard_", "tough_", "sub_", "tr_", "guide_")):
        return "main"
    if stage_id.startswith(("act", "a001")):
        return "event"
    return "other"


def audit_stage_gimmicks(
    stage: StageProfile,
    level_json: dict[str, Any] | None,
    *,
    challenge_mode: bool = False,
    runes: StageRuneModifiers | None = None,
) -> StageGimmickAudit:
    """Classify unimplemented stage mechanics into `solid`, `stub`, and `soft` warnings."""
    from src.sim.battle_sim import _parse_stage_runes
    from src.sim.native_bridge import (
        COSMETIC_DEVICE_IDS,
        COSMETIC_TILE_KEYS,
        STUB_DEVICE_IDS,
        STUB_TILE_KEYS,
        SUPPORTED_DEVICE_IDS,
        SUPPORTED_TILE_KEYS,
    )

    rows = len(stage.tile_grid)
    if runes is None and level_json is not None:
        runes = _parse_stage_runes(level_json, challenge_mode=challenge_mode, map_rows=rows)
    elif runes is None:
        runes = StageRuneModifiers()

    solid_warnings: list[GimmickWarning] = []
    stub_warnings: list[GimmickWarning] = []
    soft_warnings: list[GimmickWarning] = []

    # 0. Pre-scan waves for activated hidden predefines & unhandled wave actions
    wave_activated_keys: set[str] = set()
    unhandled_wave_actions: set[str] = set()
    if isinstance(level_json, dict):
        for w in level_json.get("waves") or []:
            if not isinstance(w, dict):
                continue
            for frag in w.get("fragments") or []:
                if not isinstance(frag, dict):
                    continue
                for act in frag.get("actions") or []:
                    if not isinstance(act, dict):
                        continue
                    act_type = str(act.get("actionType") or "").strip().upper()
                    if act_type in ("ACTIVATE_PREDEFINED", "TRIGGER_PREDEFINED"):
                        ak = str(act.get("key") or "").strip()
                        if ak:
                            wave_activated_keys.add(ak)
                    elif act_type in _UNHANDLED_WAVE_ACTION_TYPES:
                        unhandled_wave_actions.add(act_type)
    unsupported_wave_actions = sorted(unhandled_wave_actions)
    for act_type in unsupported_wave_actions:
        stub_warnings.append(GimmickWarning("stub", "wave", act_type, f"{act_type} (미구현 웨이브 액션)"))

    # 1. Tiles (SSOT: native_bridge.SUPPORTED_TILE_KEYS / STUB_TILE_KEYS / COSMETIC_TILE_KEYS)
    solid_tiles: set[str] = set()
    stub_tiles: set[str] = set()
    soft_tiles: set[str] = set()
    for row in stage.tile_grid:
        for cell in row:
            tk = cell.tile_key
            if not tk:
                continue
            if tk in SUPPORTED_TILE_KEYS:
                if tk in STUB_TILE_KEYS:
                    stub_tiles.add(tk)
                continue
            if tk in COSMETIC_TILE_KEYS:
                soft_tiles.add(tk)
            else:
                solid_tiles.add(tk)
    for tk in sorted(solid_tiles):
        solid_warnings.append(GimmickWarning("solid", "tile", tk, tk))
    for tk in sorted(stub_tiles):
        stub_warnings.append(GimmickWarning("stub", "tile", tk, f"{tk} (등록됨/런타임 미구현)"))
    for tk in sorted(soft_tiles):
        soft_warnings.append(GimmickWarning("soft", "tile", tk, f"{tk} (비전투/표시용 타일)"))

    # 2. Predefined devices (`tokenInsts` AND `tokenCards`)
    token_delta_pos: set[str] = {tid for tid, dv in runes.token_cnt_deltas if dv > 0}
    solid_devices: set[str] = set()
    stub_devices: set[str] = set()
    soft_devices: set[str] = set()
    for pdev in stage.predefined_devices:
        did = pdev.device_id
        if not did:
            continue
        enabled_by_rune = bool(pdev.alias and runes.predef_enable_overrides.get(pdev.alias, False))
        activated_by_wave = bool(
            (pdev.alias and pdev.alias in wave_activated_keys)
            or (did in wave_activated_keys)
        )
        if pdev.is_card:
            is_active = (
                (pdev.initial_cnt > 0)
                or (not pdev.hidden)
                or enabled_by_rune
                or activated_by_wave
                or (did in token_delta_pos)
            )
        else:
            is_active = (not pdev.hidden) or enabled_by_rune or activated_by_wave

        if did in SUPPORTED_DEVICE_IDS:
            if did in STUB_DEVICE_IDS:
                if is_active:
                    stub_devices.add(did)
                else:
                    soft_devices.add(f"{did}(hidden)")
            continue
        if did in COSMETIC_DEVICE_IDS:
            soft_devices.add(did)
        elif is_active:
            solid_devices.add(did)
        else:
            soft_devices.add(f"{did}(hidden)")
    # Don't duplicate a device_id as hidden soft warn if it is already solid or stub on the map
    soft_devices = {
        d for d in soft_devices
        if d.split("(", 1)[0] not in solid_devices and d.split("(", 1)[0] not in stub_devices
    }
    for did in sorted(solid_devices):
        solid_warnings.append(GimmickWarning("solid", "device", did, did))
    for did in sorted(stub_devices):
        stub_warnings.append(GimmickWarning("stub", "device", did, f"{did} (스텁/no-op 장치)"))
    for did in sorted(soft_devices):
        detail = f"{did} (비활성/장식 장치)" if "(hidden)" not in did else did
        soft_warnings.append(GimmickWarning("soft", "device", did.split("(", 1)[0], detail))

    # 3. Runes & GlobalBuffs (SSOT: _parse_stage_runes unhandled_runes / stub_runes / soft_unhandled_runes)
    solid_runes = sorted(set(runes.unhandled_runes))
    stub_runes = sorted(set(runes.stub_runes))
    soft_runes = sorted(set(runes.soft_unhandled_runes))
    for rk in solid_runes:
        solid_warnings.append(GimmickWarning("solid", "rune", rk, rk))
    for rk in stub_runes:
        stub_warnings.append(GimmickWarning("stub", "rune", rk, f"{rk} (스텁/무음 pass 룬)"))
    for rk in soft_runes:
        soft_warnings.append(GimmickWarning("soft", "rune", rk, rk))

    # 4. Enemies (SSOT: StageEnemyEntry.unhandled_skills / stub_skills / unhandled_talents + enemy_audit + special overrides)
    solid_enemies: list[str] = []
    stub_enemies: list[str] = []
    soft_enemies: list[str] = []
    seen_solid_eids: set[str] = set()
    seen_stub_eids: set[str] = set()

    for ent in stage.enemies.entries:
        eid = ent.enemy_id
        lvl_type = str(ent.level_type or "NORMAL").upper()

        if eid in SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS:
            label = f"{eid}({ent.name})"
            detail = SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS[eid]
            solid_enemies.append(label)
            seen_solid_eids.add(eid)
            solid_warnings.append(GimmickWarning("solid", "enemy", eid, detail))
            continue

        # Structural enemy parser audit issues
        for issue in audit_enemy_entry(ent):
            if issue.severity == "error" and eid not in seen_solid_eids:
                label = f"{eid}({ent.name})"
                solid_enemies.append(label)
                seen_solid_eids.add(eid)
                solid_warnings.append(GimmickWarning("solid", "enemy", eid, f"{ent.name}: {issue.message}"))
            elif issue.severity == "warning":
                label = f"{eid}({ent.name})[{issue.code}]"
                soft_enemies.append(label)
                soft_warnings.append(GimmickWarning("soft", "enemy", eid, f"{ent.name}: {issue.message}"))

        if ent.is_untargetable:
            if ent.unhandled_skills or ent.unhandled_talents or ent.stub_skills:
                items = list(ent.unhandled_skills[:2]) + list(ent.stub_skills[:2]) + list(ent.unhandled_talents[:2])
                label = f"{eid}({ent.name}): {', '.join(items)}"
                soft_enemies.append(label)
                soft_warnings.append(GimmickWarning("soft", "enemy", eid, f"{ent.name} (비전투 오브젝트): {', '.join(items)}"))
            continue

        # Active periodic skills not matched by `_resolve_stage_enemy_entry`
        if ent.unhandled_skills:
            sk_str = ", ".join(ent.unhandled_skills[:3])
            if lvl_type in ("BOSS", "ELITE"):
                if eid not in seen_solid_eids:
                    label = f"{eid}({ent.name}): {sk_str}"
                    solid_enemies.append(label)
                    seen_solid_eids.add(eid)
                    solid_warnings.append(
                        GimmickWarning("solid", "enemy", eid, f"{ent.name} [{lvl_type}] 미구현 스킬: {sk_str}")
                    )
            else:
                label = f"{eid}({ent.name}): {sk_str}"
                soft_enemies.append(label)
                soft_warnings.append(
                    GimmickWarning("soft", "enemy", eid, f"{ent.name} 미구현 스킬: {sk_str}")
                )

        # Pure no-op stub skills silenced via `sk_handled = True`
        if ent.stub_skills:
            sk_str = ", ".join(ent.stub_skills[:3])
            if lvl_type in ("BOSS", "ELITE"):
                if eid not in seen_stub_eids:
                    label = f"{eid}({ent.name}): {sk_str}"
                    stub_enemies.append(label)
                    seen_stub_eids.add(eid)
                    stub_warnings.append(
                        GimmickWarning("stub", "enemy", eid, f"{ent.name} [{lvl_type}] 스텁 스킬: {sk_str}")
                    )
            else:
                label = f"{eid}({ent.name}): {sk_str}"
                soft_enemies.append(label)
                soft_warnings.append(
                    GimmickWarning("soft", "enemy", eid, f"{ent.name} 스텁 스킬: {sk_str}")
                )

        # Unconsumed talentBlackboard prefixes & passive skills -> soft warn (CLI visibility)
        if ent.unhandled_talents:
            t_str = ", ".join(ent.unhandled_talents[:4])
            label = f"{eid}({ent.name}): {t_str}"
            soft_enemies.append(label)
            soft_warnings.append(
                GimmickWarning("soft", "enemy", eid, f"{ent.name} 미파싱 특성: {t_str}")
            )

    solid_enemies_sorted = sorted(dict.fromkeys(solid_enemies))
    stub_enemies_sorted = sorted(dict.fromkeys(stub_enemies))
    soft_enemies_sorted = sorted(dict.fromkeys(soft_enemies))
    is_clean = len(solid_warnings) == 0
    is_strictly_clean = is_clean and (len(stub_warnings) == 0)

    return StageGimmickAudit(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        is_clean=is_clean,
        is_strictly_clean=is_strictly_clean,
        unsupported_tiles=sorted(solid_tiles),
        unsupported_runes=solid_runes,
        unsupported_enemies=solid_enemies_sorted,
        unsupported_devices=sorted(solid_devices),
        stubbed_tiles=sorted(stub_tiles),
        stubbed_runes=stub_runes,
        stubbed_enemies=stub_enemies_sorted,
        stubbed_devices=sorted(stub_devices),
        unsupported_wave_actions=unsupported_wave_actions,
        soft_tiles=sorted(soft_tiles),
        soft_runes=soft_runes,
        soft_enemies=soft_enemies_sorted,
        soft_devices=sorted(soft_devices),
        solid_warnings=solid_warnings,
        stub_warnings=stub_warnings,
        soft_warnings=soft_warnings,
    )


def format_stage_audit_cli(
    audit: StageGimmickAudit,
    *,
    show_solid: bool = True,
    show_stub: bool = True,
    show_soft: bool = True,
) -> str:
    """Format a single stage's 3-tier gimmick audit for CLI output."""
    status = "CLEAN" if audit.is_clean else f"SOLID_WARN({len(audit.solid_warnings)})"
    if audit.stub_warnings:
        status += f" | STUB_WARN({len(audit.stub_warnings)})"
    if audit.soft_warnings:
        status += f" | SOFT_WARN({len(audit.soft_warnings)})"
    lines = [f"[{audit.stage_code} ({audit.stage_id})] {status}"]
    if show_solid and audit.solid_warnings:
        lines.append("  [SOLID - 시뮬레이터 영향 / GUI 표시]")
        for w in audit.solid_warnings:
            lines.append(f"    - [{w.category}] {w.detail}")
    if show_stub and audit.stub_warnings:
        lines.append("  [STUB - 등록/스텁 처리되었으나 런타임 미구현]")
        for w in audit.stub_warnings:
            lines.append(f"    - [{w.category}] {w.detail}")
    if show_soft and audit.soft_warnings:
        lines.append("  [SOFT - 비영향/미파싱 / CLI 전용]")
        for w in audit.soft_warnings:
            lines.append(f"    - [{w.category}] {w.detail}")
    return "\n".join(lines)


def _is_level_cached_for_repo(repo: StageRepository, lvl_id: str) -> bool:
    cands = repo._level_rel_candidates(lvl_id)
    return any(
        (repo.data_dir / rel).exists()
        or (repo.data_dir / "gamedata" / rel).exists()
        or (repo.data_dir / "kr" / "gamedata" / rel).exists()
        or (repo.data_dir / "cn" / "gamedata" / rel).exists()
        for rel in cands
    )


def _is_level_cached_in_dir(repo: StageRepository, server_sub: str, lvl_id: str) -> bool:
    cands = repo._level_rel_candidates(lvl_id)
    base = repo.data_dir / server_sub / "gamedata"
    return any((base / rel).exists() for rel in cands)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stonefish 3-tier (Solid/Stub/Soft) stage gimmick & enemy trait auditor"
    )
    parser.add_argument("stage", nargs="?", default=None, help="Stage code or ID (e.g. 7-18, main_01-07)")
    parser.add_argument("--cm", action="store_true", help="Audit Challenge Mode runes")
    parser.add_argument("--all", action="store_true", help="Scan all locally cached stages")
    parser.add_argument("--limit", type=int, default=0, help="Max stages to scan with --all (0 = unlimited)")
    parser.add_argument(
        "--server",
        choices=["kr", "cn", "merged"],
        default="kr",
        help="Server stage_table to scan (default: kr)",
    )
    parser.add_argument(
        "--category",
        choices=["all", "regular", "main", "event", "camp", "roguelike", "sss", "multi", "other"],
        default="all",
        help="Filter stages by category when using --all",
    )
    parser.add_argument("--strict", action="store_true", help="Highlight stages failing strict (solid+stub) cleanliness")
    parser.add_argument("--solid-only", action="store_true", help="Show only solid warnings")
    parser.add_argument("--stub-only", action="store_true", help="Show only stub warnings")
    parser.add_argument("--no-stub", action="store_true", help="Hide stub warnings")
    parser.add_argument("--soft-only", action="store_true", help="Show only soft warnings")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    if args.solid_only:
        show_solid, show_stub, show_soft = True, False, False
    elif args.stub_only:
        show_solid, show_stub, show_soft = False, True, False
    elif args.soft_only:
        show_solid, show_stub, show_soft = False, False, True
    else:
        show_solid = True
        show_stub = not args.no_stub
        show_soft = True

    if args.server == "merged":
        kr_repo = StageRepository(server="kr")
        cn_repo = StageRepository(server="cn")
        repo = kr_repo
    else:
        kr_repo = StageRepository(server=args.server)
        cn_repo = kr_repo if args.server == "cn" else None
        repo = kr_repo

    if args.stage and not args.all:
        stage = repo.load_stage(args.stage)
        level_json = repo.load_level_json_for_stage(stage.stage_id)
        res = audit_stage_gimmicks(stage, level_json, challenge_mode=bool(args.cm))
        if args.json:
            print(json.dumps(asdict(res), ensure_ascii=False, indent=2))
        else:
            print(format_stage_audit_cli(res, show_solid=show_solid, show_stub=show_stub, show_soft=show_soft))
        return

    # Collect (stage_id, repo_instance) pairs to scan
    scan_targets: list[tuple[str, StageRepository]] = []
    seen_sids: set[str] = set()
    repo._ensure_stage_table()
    for sid, meta in (repo._stage_table or {}).items():
        lvl_id = str(meta.get("levelId") or "").strip()
        if not lvl_id:
            continue
        if args.server in ("kr", "cn"):
            if not _is_level_cached_in_dir(repo, args.server, lvl_id) and not _is_level_cached_for_repo(repo, lvl_id):
                continue
        else:
            if not _is_level_cached_for_repo(repo, lvl_id):
                continue
        scan_targets.append((sid, repo))
        seen_sids.add(sid)

    if args.server == "merged" and cn_repo is not None:
        cn_stage_tbl = Path(cn_repo.data_dir) / "cn" / "gamedata" / "excel" / "stage_table.json"
        if cn_stage_tbl.exists():
            try:
                cn_stages = (json.loads(cn_stage_tbl.read_text(encoding="utf-8")) or {}).get("stages") or {}
            except Exception:
                cn_stages = {}
            for sid, meta in cn_stages.items():
                if sid in seen_sids or not isinstance(meta, dict):
                    continue
                lvl_id = str(meta.get("levelId") or "").strip()
                if not lvl_id or not _is_level_cached_in_dir(cn_repo, "cn", lvl_id):
                    continue
                scan_targets.append((sid, cn_repo))
                seen_sids.add(sid)

    if args.category != "all":
        if args.category == "regular":
            scan_targets = [t for t in scan_targets if _classify_stage_category(t[0]) in ("main", "event", "camp")]
        else:
            scan_targets = [t for t in scan_targets if _classify_stage_category(t[0]) == args.category]

    if args.limit > 0:
        scan_targets = scan_targets[: args.limit]

    solid_counts: Counter[tuple[str, str]] = Counter()
    stub_counts: Counter[tuple[str, str]] = Counter()
    soft_counts: Counter[tuple[str, str]] = Counter()
    cat_total: Counter[str] = Counter()
    cat_solid: Counter[str] = Counter()
    cat_stub: Counter[str] = Counter()
    cat_strict_clean: Counter[str] = Counter()
    clean_cnt = 0
    strict_clean_cnt = 0
    soft_only_cnt = 0
    stub_stage_cnt = 0
    solid_stage_cnt = 0
    results: list[dict[str, Any]] = []

    for sid, use_repo in scan_targets:
        try:
            st = use_repo.load_stage(sid)
            lvl = use_repo.load_level_json_for_stage(sid)
            res = audit_stage_gimmicks(st, lvl, challenge_mode=bool(args.cm))
        except Exception:
            continue
        cat = _classify_stage_category(sid)
        cat_total[cat] += 1
        if res.is_clean:
            clean_cnt += 1
            if res.soft_warnings and not res.stub_warnings:
                soft_only_cnt += 1
        else:
            solid_stage_cnt += 1
            cat_solid[cat] += 1
        if res.stub_warnings:
            stub_stage_cnt += 1
            cat_stub[cat] += 1
        if res.is_strictly_clean:
            strict_clean_cnt += 1
            cat_strict_clean[cat] += 1
        for w in res.solid_warnings:
            solid_counts[(w.category, w.code)] += 1
        for w in res.stub_warnings:
            stub_counts[(w.category, w.code)] += 1
        for w in res.soft_warnings:
            soft_counts[(w.category, w.code)] += 1
        if args.json:
            results.append(asdict(res))

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    total = clean_cnt + solid_stage_cnt
    print(
        f"=== Stonefish Gimmick Audit Summary (server={args.server}, category={args.category}, "
        f"cached stages={total}, cm={args.cm}, strict={args.strict}) ==="
    )
    print(f"  Clean (no solid warn)    : {clean_cnt} (of which {soft_only_cnt} have CLI soft warns only)")
    print(f"  Strictly Clean (no stub) : {strict_clean_cnt}")
    print(f"  Stub Warn stages         : {stub_stage_cnt}")
    print(f"  Solid Warn stages        : {solid_stage_cnt}")
    if cat_total:
        print("\n--- Breakdown by Category ---")
        print(f"  {'category':12s} | {'total':>5s} | {'solid':>5s} | {'stub':>5s} | {'strict_clean':>12s}")
        for cat in ("main", "event", "camp", "roguelike", "sss", "multi", "other"):
            if cat_total[cat] > 0:
                print(
                    f"  {cat:12s} | {cat_total[cat]:5d} | {cat_solid[cat]:5d} | {cat_stub[cat]:5d} | {cat_strict_clean[cat]:12d}"
                )
    if show_solid:
        print("\n--- Top SOLID Warnings (GUI + CLI) ---")
        for (cat, code), cnt in solid_counts.most_common(25):
            print(f"  [{cat:6s}] {code:42s} : {cnt} stages")
    if show_stub:
        print("\n--- Top STUB Warnings (registered/silenced, no runtime) ---")
        for (cat, code), cnt in stub_counts.most_common(25):
            print(f"  [{cat:6s}] {code:42s} : {cnt} stages")
    if show_soft:
        print("\n--- Top SOFT Warnings (CLI only) ---")
        for (cat, code), cnt in soft_counts.most_common(25):
            print(f"  [{cat:6s}] {code:42s} : {cnt} stages")


if __name__ == "__main__":
    main()
