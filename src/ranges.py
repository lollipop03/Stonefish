"""Exact Arknights attack & skill range grid resolver backed by official `range_table.json`.

In Arknights `range_table.json`, every range ID (e.g., `1-1`, `3-1`, `3-3`, `5-1`, `3-7`, `x-3`)
is defined as a list of `(row, col)` integer offsets facing RIGHT (`direction = 0`, `우 →`),
where `+col` is forward and `+row` is Unity-up (left of the facing ray).

This module loads `range_table.json` once, resolves both base attack ranges (at any promotion
phase) and skill ranges (including `skill.range_id` overrides and `range_forward_extend`
extensions such as Ansel S1 / Surtr S2-S3), and projects them cleanly onto any top-down
`(row, col)` stage grid in all 4 facing directions (`0=우, 1=하, 2=좌, 3=상`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.config import DATA_DIR, LOCK_FILE
from src.loadout import OperatorLoadout
from src.models import OperatorStats, TokenSummary


def _resolve_range_table_path(data_dir: Path = DATA_DIR, lock_file: Path = LOCK_FILE) -> Path:
    server = "kr"
    if lock_file.exists():
        try:
            meta = json.loads(lock_file.read_text(encoding="utf-8"))
            server = str(meta.get("server") or "kr")
        except Exception:
            pass
    cand = data_dir / server / "gamedata" / "excel" / "range_table.json"
    if cand.exists():
        return cand
    # Fallback search across any cached server directory
    for p in data_dir.glob("*/gamedata/excel/range_table.json"):
        return p
    return cand


@lru_cache(maxsize=4)
def load_range_table(
    data_dir: Path = DATA_DIR, lock_file: Path = LOCK_FILE
) -> dict[str, tuple[tuple[int, int], ...]]:
    """Load official `range_table.json` into `range_id -> tuple[(row_off, col_off), ...]`."""
    path = _resolve_range_table_path(data_dir, lock_file)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    table: dict[str, tuple[tuple[int, int], ...]] = {}
    for rid, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        grids = entry.get("grids") or []
        offsets: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for g in grids:
            if not isinstance(g, dict):
                continue
            pt = (int(g.get("row", 0)), int(g.get("col", 0)))
            if pt not in seen:
                seen.add(pt)
                offsets.append(pt)
        if offsets:
            table[str(rid)] = tuple(offsets)
    return table


def get_range_offsets_by_id(range_id: str | None) -> tuple[tuple[int, int], ...]:
    """Look up `(row_off, col_off)` offsets for an official `range_id` (facing RIGHT)."""
    if not range_id:
        return ((0, 0),)
    table = load_range_table()
    return table.get(range_id, ((0, 0),))


def _extend_range_forward(
    offsets: tuple[tuple[int, int], ...], extend: int
) -> tuple[tuple[int, int], ...]:
    """Extend each horizontal row of a facing-RIGHT range forward by `extend` tiles."""
    if extend <= 0 or not offsets:
        return offsets
    by_row: dict[int, int] = {}
    for r_off, c_off in offsets:
        if r_off not in by_row or c_off > by_row[r_off]:
            by_row[r_off] = c_off
    out_set = set(offsets)
    for r_off, max_c in by_row.items():
        for step in range(1, extend + 1):
            out_set.add((r_off, max_c + step))
    return tuple(sorted(out_set))


def get_operator_base_range_id(op: OperatorStats, phase: int | None = None) -> str | None:
    """Resolve `range_id` at the requested promotion `phase` (defaults to `op.max_phase`)."""
    if phase is not None and op.phases:
        try:
            spec = op.get_phase_spec(phase)
            if spec.range_id:
                return spec.range_id
        except ValueError:
            pass
    return op.range_id


def _fallback_range_from_stats(op: OperatorStats) -> tuple[tuple[int, int], ...]:
    """Reconstruct a facing-RIGHT range box from `OperatorStats` when `range_table.json` is absent."""
    fwd = max(0, int(op.range_max_forward))
    lat = max(0, int(op.range_lateral_width))
    back = max(0, int(op.range_back_reach))
    blind = bool(op.range_has_blind_spot >= 0.5)
    pts: list[tuple[int, int]] = []
    for r in range(-lat, lat + 1):
        for c in range(-back, fwd + 1):
            if blind and r == 0 and c == 0:
                continue
            pts.append((r, c))
    return tuple(pts) if pts else ((0, 0),)


def get_loadout_range_offsets(
    lo: OperatorLoadout,
    *,
    phase: int | None = None,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], str, str]:
    """Return `(base_offsets, skill_offsets, base_range_id, skill_range_label)` facing RIGHT.

    - `base_offsets`: operator's normal attack/heal range at `phase` (default max phase).
    - `skill_offsets`: exact active skill range (`skill.range_id` override if defined, or
      forward-extended base range if `skill.modifiers.range_forward_extend > 0`, else base).
    """
    base_rid = get_operator_base_range_id(lo.operator, phase=phase)
    base_offsets = get_range_offsets_by_id(base_rid)
    if len(base_offsets) <= 1 and lo.operator.range_tiles > 1:
        base_offsets = _fallback_range_from_stats(lo.operator)

    skill = lo.skill
    if skill is not None and skill.range_id:
        skill_offsets = get_range_offsets_by_id(skill.range_id)
        skill_label = skill.range_id
    elif skill is not None and skill.modifiers.range_forward_extend > 0:
        ext = int(skill.modifiers.range_forward_extend)
        skill_offsets = _extend_range_forward(base_offsets, ext)
        skill_label = f"{base_rid or 'base'}+{ext}"
    else:
        skill_offsets = base_offsets
        skill_label = base_rid or "0-1"

    return base_offsets, skill_offsets, (base_rid or "0-1"), skill_label


def rotate_offset_to_topdown(
    row_off: int, col_off: int, direction: int
) -> tuple[int, int]:
    """Rotate one Arknights facing-RIGHT `(row_off, col_off)` into top-down `(dr, dc)`.

    Directions match `DIR_LABELS = ("우 (→)", "하 (↓)", "좌 (←)", "상 (↑)")`:
      - `0` (RIGHT): forward=(0, +1), left=(-1, 0)  -> `(dr, dc) = (-row_off, +col_off)`
      - `1` (DOWN):  forward=(+1, 0), left=(0, +1)  -> `(dr, dc) = (+col_off, +row_off)`
      - `2` (LEFT):  forward=(0, -1), left=(+1, 0)  -> `(dr, dc) = (+row_off, -col_off)`
      - `3` (UP):    forward=(-1, 0), left=(0, -1)  -> `(dr, dc) = (-col_off, -row_off)`
    """
    d = direction % 4
    if d == 0:
        return (-row_off, col_off)
    if d == 1:
        return (col_off, row_off)
    if d == 2:
        return (row_off, -col_off)
    return (-col_off, -row_off)


def project_range_to_grid(
    anchor_row: int,
    anchor_col: int,
    direction: int,
    offsets: tuple[tuple[int, int], ...],
    rows: int,
    cols: int,
) -> list[tuple[int, int]]:
    """Project rotated range offsets onto valid `(row, col)` tiles inside a `(rows, cols)` map."""
    cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for r_off, c_off in offsets:
        dr, dc = rotate_offset_to_topdown(r_off, c_off, direction)
        nr = anchor_row + dr
        nc = anchor_col + dc
        if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in seen:
            seen.add((nr, nc))
            cells.append((nr, nc))
    return cells


_SIMUL_MAX_RE = re.compile(r"동시에\s*최대\s*(\d+)")
_STOCK_CNT_RE = re.compile(r"(\d+)\s*(?:대|마리|개)\s*(?:사용|소환)\s*가능")

# Non-placeable passive markers (e.g., Ulpianus S3 return anchor) that cannot be manually deployed
_NON_DEPLOYABLE_TOKEN_KEYWORDS: tuple[str, ...] = ("앵커", "표식", "anchor")


@dataclass(frozen=True)
class TokenDeploySpec:
    """Resolved deployment rules & attack range for an operator's active summon/trap/device."""

    token: TokenSummary
    range_id: str
    range_offsets: tuple[tuple[int, int], ...]
    max_active_count: int
    uses_deploy_limit: bool
    must_be_in_owner_range: bool
    prefer_adjacent_to_owner: bool
    role_tag: str  # "소환수" | "함정" | "전술포인트" | "지원장치"


def resolve_token_deploy_spec(lo: OperatorLoadout) -> TokenDeploySpec | None:
    """Return deployment rules & exact range grid for `lo`'s active token, or None if not placeable."""
    op = lo.operator
    tok = op.token_for_skill(lo.skill_slot)
    if tok is None:
        return None

    low_name = tok.name.lower()
    if tok.kind == "SUPPORT_DEVICE" and not tok.can_attack and tok.block_cnt == 0 and tok.max_hp <= 100:
        if any(k in low_name for k in _NON_DEPLOYABLE_TOKEN_KEYWORDS) or "지정 위치" in tok.description:
            return None

    tal_text = " ".join(f"{t.name} {t.description}" for t in op.talents)
    sk_text = lo.skill.description if lo.skill else ""
    full_text = f"{tal_text} {sk_text}"

    sub = op.sub_profession_id
    rid = tok.range_id or ("1-1" if (tok.position == "MELEE" and tok.range_tiles >= 2) else "0-1")
    offsets = get_range_offsets_by_id(rid)

    # 1) Tactician Vanguard (Beanstalk, Blacknight, Vigil, Muelsyse): 1 reinforcement point inside owner range, 0 deploy limit
    if sub == "tactician":
        return TokenDeploySpec(
            token=tok,
            range_id=rid,
            range_offsets=offsets,
            max_active_count=1,
            uses_deploy_limit=False,
            must_be_in_owner_range=True,
            prefer_adjacent_to_owner=False,
            role_tag="전술포인트",
        )

    # 2) Trapmaster Specialist (Dorothy, Ela, Frost, Robin, Wang): 0 deploy limit, recommend up to 3 key chokepoints
    if tok.kind == "TRAP" or sub == "traper":
        # Wang's stones chain in straight lines; standard traps go on key chokepoints
        cap = 3 if op.char_id == "char_4194_wang" or "직선" in tal_text else 2
        return TokenDeploySpec(
            token=tok,
            range_id=rid,
            range_offsets=offsets,
            max_active_count=cap,
            uses_deploy_limit=False,
            must_be_in_owner_range=False,
            prefer_adjacent_to_owner=False,
            role_tag="함정",
        )

    # 3) Summoner Supporter (Scene, Ling, Magallan, Mayer, Deepcolor): consumes deploy limit (1 slot per summon)
    if sub == "summoner":
        m_sim = _SIMUL_MAX_RE.search(tal_text)
        m_stk = _STOCK_CNT_RE.search(tal_text)
        if m_sim:
            max_cnt = max(1, min(4, int(m_sim.group(1))))
        elif m_stk:
            # Cap simultaneous tactical recommendations at 3 so map stays crisp & fits deploy limit
            max_cnt = max(1, min(3, int(m_stk.group(1))))
        else:
            max_cnt = 3
        return TokenDeploySpec(
            token=tok,
            range_id=rid,
            range_offsets=offsets,
            max_active_count=max_cnt,
            uses_deploy_limit=True,
            must_be_in_owner_range=False,
            prefer_adjacent_to_owner=False,
            role_tag="소환수",
        )

    # 4) Kal'tsit (Mon3tr): 1 active, consumes 1 deploy limit, MUST stay inside Kal'tsit's range for full DEF!
    if "mon3tr" in low_name or op.char_id == "char_003_kalts":
        return TokenDeploySpec(
            token=tok,
            range_id=rid,
            range_offsets=offsets,
            max_active_count=1,
            uses_deploy_limit=True,
            must_be_in_owner_range=True,
            prefer_adjacent_to_owner=False,
            role_tag="소환수",
        )

    # 5) Wis'adel (Revenant's Shadow): 0 deploy limit, spawns inside range & grants camouflage when adjacent!
    if op.char_id == "char_1035_wisdel" or "레버넌트" in tok.name:
        max_cnt = 2 if lo.skill_slot == 3 else 1
        return TokenDeploySpec(
            token=tok,
            range_id=rid,
            range_offsets=offsets,
            max_active_count=max_cnt,
            uses_deploy_limit=False,
            must_be_in_owner_range=True,
            prefer_adjacent_to_owner=True,
            role_tag="소환수",
        )

    # 6) Other combat summons (e.g., Silence/executor clones, combat devices)
    if tok.kind == "COMBAT_SUMMON":
        m_sim = _SIMUL_MAX_RE.search(full_text)
        max_cnt = max(1, min(3, int(m_sim.group(1)))) if m_sim else 1
        uses_lim = "배치 가능 수에 포함되지 않" not in full_text
        return TokenDeploySpec(
            token=tok,
            range_id=rid,
            range_offsets=offsets,
            max_active_count=max_cnt,
            uses_deploy_limit=uses_lim,
            must_be_in_owner_range=False,
            prefer_adjacent_to_owner=False,
            role_tag="소환수",
        )

    # 7) Tactical support devices (e.g., Nightingale birdcage decoy, Shamare Morte)
    if tok.kind == "SUPPORT_DEVICE" and (tok.max_hp >= 500 or tok.taunt_level > 0 or tok.range_tiles >= 2):
        return TokenDeploySpec(
            token=tok,
            range_id=rid,
            range_offsets=offsets,
            max_active_count=1,
            uses_deploy_limit=False,
            must_be_in_owner_range=False,
            prefer_adjacent_to_owner=False,
            role_tag="지원장치",
        )

    return None
