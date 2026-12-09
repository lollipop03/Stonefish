"""Stage tile & enemy parser, on-demand level fetcher, and stage tactical vectorization.

Downloads and caches `stage_table.json`, `enemy_database.json`, and individual
`levels/<levelId>.json` files on demand at the commit SHA pinned in `gamedata.lock.json`.
"""

from __future__ import annotations

import heapq
import json
import math
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import requests
from pydantic import BaseModel, ConfigDict, Field

from src.config import DATA_DIR, LOCK_FILE, MAP_CACHE_DIR, MAP_IMAGE_BASE_URL
from src.parser import clean_rich_text
from src.sync import load_lock

REQUEST_TIMEOUT = 45

_THREAD_LOCAL = threading.local()
_LOCK_CACHE_GUARD = threading.Lock()
_LOCK_CACHE: dict[tuple[Path, int], dict[str, Any]] = {}


def _get_http_session() -> requests.Session:
    """Return a thread-local keep-alive `requests.Session` to avoid repeated TLS handshakes."""
    sess = getattr(_THREAD_LOCAL, "http_session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.http_session = sess
    return sess


def _load_lock_cached(lock_file: Path) -> dict[str, Any]:
    mtime = lock_file.stat().st_mtime_ns if lock_file.exists() else 0
    key = (lock_file, mtime)
    with _LOCK_CACHE_GUARD:
        cached = _LOCK_CACHE.get(key)
        if cached is not None:
            return cached
    data = load_lock(lock_file)
    with _LOCK_CACHE_GUARD:
        _LOCK_CACHE.clear()
        _LOCK_CACHE[key] = data
    return data

HAZARD_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_volcano",
        "tile_volcano_emp",
        "tile_volcano_strife",
        "tile_volspread",
        "tile_steam",
        "tile_corrosion",
        "tile_corrosion_2",
        "tile_defbreak",
        "tile_infection",
        "tile_pollution_road",
        "tile_pollution_roadf",
        "tile_toxic",
        "tile_toxichill",
        "tile_toxicroad",
        "tile_toxicwall",
        "tile_poison",
        "tile_mire",
        "tile_quicksand",
        "tile_icef",
        "tile_icestr",
        "tile_icetur_lb",
        "tile_icetur_lt",
        "tile_icetur_rb",
        "tile_icetur_rt",
        "tile_deepsea",
        "tile_creep",
        "tile_creepf",
        "tile_ftplant_road",
        "tile_ftplant_roadf",
        "tile_ftplant_wall",
    }
)

BUFF_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_healing",
        "tile_defup",
        "tile_gazebo",
        "tile_bigforce",
        "tile_grass",
        "tile_smog",
        "tile_reed",
        "tile_reedf",
        "tile_reedw",
        "tile_telin",
        "tile_telout",
        "tile_rcm_crate",
        "tile_rcm_operator",
        "tile_sp_recovery",
        "tile_magic_circle",
        "tile_magic_circle_h",
        "tile_yinyang_road",
        "tile_yinyang_wall",
        "tile_yinyang_switch",
        "tile_passable_wall",
        "tile_grvtybtn",
        "tile_balloon",
        "tile_balloon_fbd",
    }
)


class StageTileSummary(BaseModel):
    """Spatial and terrain summary extracted from `mapData.tiles`."""

    model_config = ConfigDict(extra="forbid")

    rows: int = Field(ge=1)
    cols: int = Field(ge=1)
    total_tiles: int = Field(ge=1)
    melee_tiles: int = Field(default=0, ge=0)
    ranged_tiles: int = Field(default=0, ge=0)
    all_buildable_tiles: int = Field(default=0, ge=0)
    hole_tiles: int = Field(default=0, ge=0)
    hazard_tiles: int = Field(default=0, ge=0)
    buff_tiles: int = Field(default=0, ge=0)
    spawn_tiles: int = Field(default=0, ge=0)
    goal_tiles: int = Field(default=0, ge=0)
    special_tile_counts: dict[str, int] = Field(default_factory=dict)

    @property
    def total_deployable(self) -> int:
        return self.melee_tiles + self.ranged_tiles + self.all_buildable_tiles

    @property
    def melee_ratio(self) -> float:
        denom = max(1, self.total_deployable)
        return round((self.melee_tiles + self.all_buildable_tiles) / denom, 4)

    @property
    def ranged_ratio(self) -> float:
        denom = max(1, self.total_deployable)
        return round((self.ranged_tiles + self.all_buildable_tiles) / denom, 4)


class EnemyAbilityItem(BaseModel):
    """One structured ability/gimmick bullet from `enemy_handbook_table.json`."""

    model_config = ConfigDict(extra="forbid")

    text: str
    text_format: str = "NORMAL"  # TITLE | NORMAL | SILENCE


class StageEnemyEntry(BaseModel):
    """Resolved enemy statistics, official handbook gimmicks, and spawn count in a stage."""

    model_config = ConfigDict(extra="forbid")

    enemy_id: str
    name: str
    description: str = ""
    level_type: str = "NORMAL"  # NORMAL | ELITE | BOSS
    motion: str = "WALK"  # WALK | FLY
    apply_way: str = "MELEE"  # MELEE | RANGED | ALL | NONE
    races: list[str] = Field(default_factory=list)
    damage_types: list[str] = Field(default_factory=list)  # PHYSIC | MAGIC | HEAL | NO_DAMAGE
    life_point_reduce: int = Field(default=1, ge=0)
    count: int = Field(default=1, ge=0)
    max_hp: float = Field(default=0.0, ge=0.0)
    atk: float = Field(default=0.0, ge=0.0)
    defense: float = Field(default=0.0, ge=0.0)
    magic_resistance: float = Field(default=0.0, ge=0.0, le=100.0)
    move_speed: float = Field(default=1.0, ge=0.0)
    base_attack_time: float = Field(default=2.0, gt=0.0)
    mass_level: int = Field(default=0)
    range_radius: float = Field(default=0.0, ge=0.0)
    stun_immune: bool = False
    silence_immune: bool = False
    sleep_immune: bool = False
    frozen_immune: bool = False
    levitate_immune: bool = False
    is_stealth: bool = False
    deals_arts: bool = False
    deals_true_damage: bool = False
    deals_elemental: bool = False
    has_silenceable_ability: bool = False
    has_phase_revive: bool = False
    phase_revive_duration: float = Field(default=0.0, ge=0.0)
    phase_revive_atk_bonus: float = Field(default=0.25, ge=0.0)
    splash_radius: float = Field(default=0.0, ge=0.0)
    splash_def_down_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    enrage_hp_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    enrage_atk_bonus: float = Field(default=0.0, ge=0.0)
    aoe_skill_radius: float = Field(default=0.0, ge=0.0)
    aoe_skill_atk_scale: float = Field(default=0.0, ge=0.0)
    aoe_skill_cooldown: float = Field(default=0.0, ge=0.0)
    # Extended authentic Arknights enemy traits & skills
    taunt_level: int = Field(default=0)
    hp_recovery_per_sec: float = Field(default=0.0, ge=0.0)
    phys_hitrate: float = Field(default=1.0, ge=0.1, le=1.0)
    arts_hitrate: float = Field(default=1.0, ge=0.1, le=1.0)
    block_cost: int = Field(default=1, ge=0, le=5)  # 0 = unblockable (Wraith), 2/3 = heavy multi-block
    barrier_hp: float = Field(default=0.0, ge=0.0)
    blink_dist: float = Field(default=0.0, ge=0.0)
    blink_cooldown: float = Field(default=0.0, ge=0.0)
    stun_on_hit_sec: float = Field(default=0.0, ge=0.0)
    stun_skill_cooldown: float = Field(default=0.0, ge=0.0)
    multi_target_count: int = Field(default=1, ge=1, le=5)
    death_boom_atk_scale: float = Field(default=0.0, ge=0.0)
    death_boom_radius: float = Field(default=1.45, ge=0.0)
    charge_speed_bonus: float = Field(default=0.0, ge=0.0)
    charge_atk_scale: float = Field(default=1.0, ge=1.0)
    aura_dps: float = Field(default=0.0, ge=0.0)
    aura_radius: float = Field(default=0.0, ge=0.0)
    refraction_res: float = Field(default=0.0, ge=0.0)
    damage_reduction: float = Field(default=0.0, ge=0.0, le=0.85)
    death_spawn_count: int = Field(default=0, ge=0, le=4)
    abilities: list[EnemyAbilityItem] = Field(default_factory=list)
    gimmick_tags: list[str] = Field(default_factory=list)


class StageEnemySummary(BaseModel):
    """Aggregated enemy wave, defense, and threat statistics for a stage."""

    model_config = ConfigDict(extra="forbid")

    total_enemies: int = Field(default=0, ge=0)
    elite_count: int = Field(default=0, ge=0)
    boss_count: int = Field(default=0, ge=0)
    aerial_count: int = Field(default=0, ge=0)
    ranged_enemy_count: int = Field(default=0, ge=0)
    stealth_count: int = Field(default=0, ge=0)
    arts_enemy_count: int = Field(default=0, ge=0)
    elemental_enemy_count: int = Field(default=0, ge=0)
    silenceable_enemy_count: int = Field(default=0, ge=0)
    revive_boss_count: int = Field(default=0, ge=0)
    dual_tank_count: int = Field(default=0, ge=0)  # DEF >= 800 AND RES >= 50
    light_enemy_count: int = Field(default=0, ge=0)  # massLevel <= 3
    cc_vulnerable_elite_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    avg_def: float = Field(default=0.0, ge=0.0)
    p90_def: float = Field(default=0.0, ge=0.0)
    max_def: float = Field(default=0.0, ge=0.0)
    avg_res: float = Field(default=0.0, ge=0.0)
    p90_res: float = Field(default=0.0, ge=0.0)
    max_res: float = Field(default=0.0, ge=0.0)
    max_hp: float = Field(default=0.0, ge=0.0)
    total_hp: float = Field(default=0.0, ge=0.0)
    p90_atk: float = Field(default=0.0, ge=0.0)
    max_atk: float = Field(default=0.0, ge=0.0)
    peak_spawn_rate: float = Field(default=0.0, ge=0.0)  # enemies / sec in densest burst
    early_rush_count: int = Field(default=0, ge=0)  # enemies spawning within first 25s
    entries: list[StageEnemyEntry] = Field(default_factory=list)


class StageTileCell(BaseModel):
    """Single tile cell inside the stage's top-down 2D map grid."""

    model_config = ConfigDict(extra="forbid")

    row: int = Field(ge=0)
    col: int = Field(ge=0)
    tile_key: str = ""
    buildable_type: str = "NONE"  # MELEE | RANGED | ALL | NONE
    height_type: str = "LOWLAND"  # LOWLAND | HIGHLAND
    passable_mask: str = "ALL"  # ALL | FLY_ONLY | NONE


class StageRoutePreview(BaseModel):
    """Simplified enemy route polyline in top-down display `(col, row)` coordinates."""

    model_config = ConfigDict(extra="forbid")

    motion_mode: str = "WALK"  # WALK | FLY
    points: list[tuple[int, int]] = Field(default_factory=list)


class StageListEntry(BaseModel):
    """Lightweight stage index entry for GUI/CLI stage browsing."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    code: str
    name: str
    stage_type: str = "MAIN"
    zone_id: str = ""
    danger_level: str = ""
    level_id: str = ""


class StageMapLayout(BaseModel):
    """Lightweight tile-grid & route layout parsed solely from `level_*.json`."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    code: str
    name: str
    rows: int = Field(ge=1)
    cols: int = Field(ge=1)
    melee_tiles: int = Field(default=0, ge=0)
    ranged_tiles: int = Field(default=0, ge=0)
    all_buildable_tiles: int = Field(default=0, ge=0)
    hole_tiles: int = Field(default=0, ge=0)
    hazard_tiles: int = Field(default=0, ge=0)
    buff_tiles: int = Field(default=0, ge=0)
    tile_grid: list[list[StageTileCell]] = Field(default_factory=list)
    routes_preview: list[StageRoutePreview] = Field(default_factory=list)


class StagePredefinedUnit(BaseModel):
    """One fixed story/tutorial operator from `level_*.json` (`predefines.characterCards` or `characterInsts`)."""

    model_config = ConfigDict(extra="forbid")

    char_id: str
    phase: int = Field(default=0, ge=0, le=2)
    level: int = Field(default=1, ge=1)
    skill_slot: int = Field(default=1, ge=0, le=3)
    main_skill_lvl: int = Field(default=1, ge=1, le=10)
    potential_rank: int = Field(default=0, ge=0, le=5)
    favor_percent: int = Field(default=0, ge=0, le=100)
    pre_deployed: bool = False  # True when from `characterInsts` (starts on map at t=0)
    row: int = Field(default=-1, ge=-1)  # top-down display row (if pre_deployed)
    col: int = Field(default=-1, ge=-1)
    direction: int = Field(default=0, ge=0, le=3)  # 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
    hidden: bool = False


class StageProfile(BaseModel):
    """Complete tactical profile of one Arknights stage."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    code: str
    name: str
    level_id: str
    danger_level: str = ""
    character_limit: int = Field(default=8, ge=1)
    max_life_point: int = Field(default=3, ge=1)
    initial_cost: int = Field(default=10, ge=0)
    max_cost: int = Field(default=99, ge=0)
    cost_increase_time: float = Field(default=1.0, gt=0.0)
    route_count: int = Field(default=1, ge=0)
    fly_route_count: int = Field(default=0, ge=0)
    is_predefined: bool = False
    is_hard_predefined: bool = False
    is_skill_selectable_predefined: bool = False
    predefined_units: list[StagePredefinedUnit] = Field(default_factory=list)
    tiles: StageTileSummary
    enemies: StageEnemySummary
    tile_grid: list[list[StageTileCell]] = Field(default_factory=list)
    routes_preview: list[StageRoutePreview] = Field(default_factory=list)

    def to_map_layout(self) -> StageMapLayout:
        """Return lightweight `StageMapLayout` view for the interactive map renderer."""
        return StageMapLayout(
            stage_id=self.stage_id,
            code=self.code,
            name=self.name,
            rows=self.tiles.rows,
            cols=self.tiles.cols,
            melee_tiles=self.tiles.melee_tiles,
            ranged_tiles=self.tiles.ranged_tiles,
            all_buildable_tiles=self.tiles.all_buildable_tiles,
            hole_tiles=self.tiles.hole_tiles,
            hazard_tiles=self.tiles.hazard_tiles,
            buff_tiles=self.tiles.buff_tiles,
            tile_grid=self.tile_grid,
            routes_preview=self.routes_preview,
        )

    def to_feature_vector(self) -> np.ndarray:
        """Convert stage tactical demands into a normalized numeric vector for similarity & ML."""
        e = self.enemies
        t = self.tiles
        tot = max(1, e.total_enemies)
        raw = np.array(
            [
                t.melee_ratio,
                t.ranged_ratio,
                min(1.0, t.hole_tiles / 4.0),
                min(1.0, t.hazard_tiles / 8.0),
                min(1.0, t.buff_tiles / 6.0),
                min(1.0, self.character_limit / 12.0),
                max(0.0, min(1.0, (20.0 - self.initial_cost) / 20.0)),  # DP tightness
                min(2.0, self.cost_increase_time) / 2.0,  # slower DP regen -> higher
                math.log1p(e.total_enemies) / 5.0,
                1.0 if e.boss_count > 0 else 0.0,
                min(1.0, e.elite_count / max(1.0, tot * 0.3)),
                e.aerial_count / tot,
                e.ranged_enemy_count / tot,
                e.stealth_count / tot,
                e.arts_enemy_count / tot,
                1.0 if e.elemental_enemy_count > 0 else 0.0,
                e.dual_tank_count / tot,
                min(1.0, e.avg_def / 1000.0),
                min(1.0, e.p90_def / 1500.0),
                min(1.0, e.avg_res / 70.0),
                min(1.0, e.p90_res / 80.0),
                min(1.0, math.log1p(e.max_hp) / 12.0),
                min(1.0, e.max_atk / 2500.0),
                min(1.0, e.peak_spawn_rate / 2.0),
                min(1.0, e.early_rush_count / 10.0),
                e.cc_vulnerable_elite_ratio,
            ],
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(raw))
        return raw / norm if norm > 1e-12 else raw


def _fetch_and_cache_gamedata_file(
    rel_path: str,
    *,
    data_dir: Path = DATA_DIR,
    lock_file: Path = LOCK_FILE,
    force: bool = False,
) -> Path:
    """Download a single gamedata file at the pinned lock SHA if not cached locally."""
    lock = _load_lock_cached(lock_file)
    repo = lock["repo"]
    sha = lock["commit_sha"]
    server = lock.get("server", "kr")
    full_rel = rel_path if rel_path.startswith(f"{server}/") else f"{server}/gamedata/{rel_path}"
    dest = data_dir / full_rel
    if dest.exists() and not force:
        return dest

    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{full_rel}"
    resp = _get_http_session().get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_bytes(resp.content)
    try:
        tmp.replace(dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        if not dest.exists():
            dest.write_bytes(resp.content)
    return dest


def _extract_mval(node: Any, default: Any = None) -> Any:
    if isinstance(node, dict) and "m_defined" in node:
        return node.get("m_value") if node.get("m_defined") else default
    return default if node is None else node


def _merge_enemy_data(base_ed: dict[str, Any], override_ed: dict[str, Any] | None) -> dict[str, Any]:
    """Overlay delta level or stage `overwrittenData` onto base `enemy_database.json` entry.

    Arknights `enemy_database.json` stores `level >= 1` as sparse deltas over `level 0`,
    and `level_*.json` `overwrittenData` as a further sparse delta on top. Preserves
    inherited `m_defined` attributes, `talentBlackboard` entries, and `skills`.
    """
    merged = dict(base_ed)
    base_attrs = dict(base_ed.get("attributes") or {})
    if override_ed:
        for k, v in override_ed.items():
            if k == "attributes" and isinstance(v, dict):
                for ak, av in v.items():
                    if isinstance(av, dict) and av.get("m_defined"):
                        base_attrs[ak] = av
            elif k == "talentBlackboard" and isinstance(v, list) and v:
                # Merge talentBlackboard entries by key so higher levels update specific keys
                tb_by_key: dict[str, dict[str, Any]] = {}
                for item in (merged.get("talentBlackboard") or []):
                    if isinstance(item, dict) and item.get("key"):
                        tb_by_key[str(item["key"])] = dict(item)
                for item in v:
                    if isinstance(item, dict) and item.get("key"):
                        tb_by_key[str(item["key"])] = dict(item)
                merged["talentBlackboard"] = list(tb_by_key.values())
            elif k == "skills" and isinstance(v, list) and v:
                # Merge skills by prefabKey (preserving base blackboard keys if omitted)
                sk_by_key: dict[str, dict[str, Any]] = {}
                for sk in (merged.get("skills") or []):
                    if isinstance(sk, dict) and sk.get("prefabKey"):
                        sk_by_key[str(sk["prefabKey"])] = dict(sk)
                for sk in v:
                    if isinstance(sk, dict) and sk.get("prefabKey"):
                        pk = str(sk["prefabKey"])
                        if pk in sk_by_key and not sk.get("blackboard"):
                            updated = dict(sk)
                            updated["blackboard"] = sk_by_key[pk].get("blackboard")
                            sk_by_key[pk] = updated
                        else:
                            sk_by_key[pk] = dict(sk)
                merged["skills"] = list(sk_by_key.values())
            elif isinstance(v, dict) and v.get("m_defined"):
                merged[k] = v
    merged["attributes"] = base_attrs
    return merged


def _is_ground_walkable(cell: StageTileCell) -> bool:
    """Return True if a ground (`WALK`) enemy can legally traverse `cell`."""
    if cell.passable_mask != "ALL":
        return False
    if cell.tile_key in ("tile_wall", "tile_forbidden", "tile_empty"):
        return False
    return True


def _tile_step_penalty(cell: StageTileCell) -> float:
    """Arknights SPFA-style extra traversal cost (holes have +1000 so enemies route around them)."""
    tk = cell.tile_key
    if tk == "tile_hole":
        return 1000.0
    if tk in ("tile_deepwater", "tile_deepsea"):
        return 0.45
    return 0.0


def _find_ground_path(
    tile_grid: list[list[StageTileCell]],
    start_xy: tuple[int, int],
    goal_xy: tuple[int, int],
    *,
    allow_diagonal: bool = True,
) -> list[tuple[int, int]]:
    """Compute Arknights-faithful shortest walkable path `(col, row)` avoiding highlands & holes.

    - Strictly forbids crossing `HIGHLAND` / `tile_wall` / `tile_forbidden` (`passable_mask != "ALL"`).
    - Assigns +1000 penalty to `tile_hole` so ground enemies route around pits unless forced.
    - Diagonal moves (`sqrt(2)`) are allowed ONLY when BOTH adjacent orthogonal tiles are walkable
      and neither is a `tile_hole` (prevents corner-clipping through highland walls!).
    """
    rows = len(tile_grid)
    cols = len(tile_grid[0]) if rows else 0
    if rows == 0 or cols == 0 or start_xy == goal_xy:
        return [start_xy]

    sc, sr = start_xy
    gc, gr = goal_xy
    if not (0 <= sr < rows and 0 <= sc < cols and 0 <= gr < rows and 0 <= gc < cols):
        return [start_xy, goal_xy]

    walkable = [
        [_is_ground_walkable(tile_grid[r][c]) for c in range(cols)] for r in range(rows)
    ]
    is_hole = [
        [tile_grid[r][c].tile_key == "tile_hole" for c in range(cols)] for r in range(rows)
    ]
    penalties = [
        [_tile_step_penalty(tile_grid[r][c]) for c in range(cols)] for r in range(rows)
    ]
    walkable[sr][sc] = True
    walkable[gr][gc] = True

    ortho_dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    diag_dirs = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    diag_cost = math.sqrt(2.0)

    dist: dict[tuple[int, int], float] = {(sr, sc): 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, int, int, int]] = [(0.0, sr, sc, -1)]

    while pq:
        d_cur, r, c, prev_d = heapq.heappop(pq)
        if d_cur > dist.get((r, c), 1e18) + 1e-9:
            continue
        if r == gr and c == gc:
            break

        for d_idx, (dr, dc) in enumerate(ortho_dirs):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or not walkable[nr][nc]:
                continue
            turn_pen = 0.002 if (prev_d != -1 and prev_d != d_idx) else 0.0
            nd = d_cur + 1.0 + penalties[nr][nc] + turn_pen
            if nd < dist.get((nr, nc), 1e18) - 1e-9:
                dist[(nr, nc)] = nd
                parent[(nr, nc)] = (r, c)
                heapq.heappush(pq, (nd, nr, nc, d_idx))

        if allow_diagonal:
            for j, (dr, dc) in enumerate(diag_dirs):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or not walkable[nr][nc]:
                    continue
                if not (walkable[r + dr][c] and walkable[r][c + dc]):
                    continue
                if is_hole[r + dr][c] or is_hole[r][c + dc] or is_hole[nr][nc]:
                    continue
                d_idx = 4 + j
                turn_pen = 0.002 if (prev_d != -1 and prev_d != d_idx) else 0.0
                nd = d_cur + diag_cost + penalties[nr][nc] + turn_pen
                if nd < dist.get((nr, nc), 1e18) - 1e-9:
                    dist[(nr, nc)] = nd
                    parent[(nr, nc)] = (r, c)
                    heapq.heappush(pq, (nd, nr, nc, d_idx))

    if (gr, gc) not in parent:
        return [start_xy, goal_xy]

    rev: list[tuple[int, int]] = [(gc, gr)]
    cur = (gr, gc)
    while cur != (sr, sc):
        cur = parent[cur]
        rev.append((cur[1], cur[0]))
    rev.reverse()
    return rev


def _compress_collinear_points(pts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Collapse strictly collinear consecutive grid steps into crisp corner-to-corner segments."""
    if len(pts) <= 2:
        return pts
    out: list[tuple[int, int]] = [pts[0]]
    for pt in pts[1:]:
        if pt == out[-1]:
            continue
        if len(out) >= 2:
            x0, y0 = out[-2]
            x1, y1 = out[-1]
            x2, y2 = pt
            dx1, dy1 = x1 - x0, y1 - y0
            dx2, dy2 = x2 - x1, y2 - y1
            if dx1 * dy2 == dy1 * dx2 and (dx1 * dx2 + dy1 * dy2) > 0:
                out[-1] = pt
                continue
        out.append(pt)
    return out


def infer_ground_routes_from_grid(
    tile_grid: list[list[StageTileCell]],
) -> list[StageRoutePreview]:
    """Synthesize expected obstacle-avoiding ground routes from `tile_start` to `tile_end`
    when a brand-new / unseen map provides tile geometry without explicit `routes` JSON."""
    rows = len(tile_grid)
    cols = len(tile_grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        return []
    starts: list[tuple[int, int]] = []
    goals: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            tk = tile_grid[r][c].tile_key
            if tk in ("tile_start", "tile_ftstart", "tile_start_cooperate", "tile_act6fun_start"):
                starts.append((c, r))
            elif tk in ("tile_end", "tile_end_cooperate", "tile_act6fun_end"):
                goals.append((c, r))
    if not starts or not goals:
        return []

    routes: list[StageRoutePreview] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for sp in starts:
        best_path: list[tuple[int, int]] | None = None
        for gp in goals:
            path = _find_ground_path(tile_grid, sp, gp, allow_diagonal=True)
            if len(path) >= 2 and (best_path is None or len(path) < len(best_path)):
                best_path = path
        if best_path:
            comp = _compress_collinear_points(best_path)
            key = tuple(comp)
            if len(comp) >= 2 and key not in seen:
                seen.add(key)
                routes.append(StageRoutePreview(motion_mode="WALK", points=comp))
    return routes


def _extract_tiles_and_routes(
    level_json: dict[str, Any],
) -> tuple[StageTileSummary, list[list[StageTileCell]], list[StageRoutePreview], int, int]:
    """Parse tile summary, 2D top-down tile grid, and deduplicated route polylines."""
    map_data = level_json.get("mapData") or {}
    raw_grid = map_data.get("map")
    if isinstance(raw_grid, dict) and "matrix_data" in raw_grid:
        r_sz = max(1, int(raw_grid.get("row_size") or 1))
        c_sz = max(1, int(raw_grid.get("column_size") or 1))
        flat = list(raw_grid.get("matrix_data") or [])
        grid: list[list[Any]] = [flat[i * c_sz : (i + 1) * c_sz] for i in range(r_sz)]
    elif isinstance(raw_grid, list) and raw_grid:
        grid = raw_grid
    else:
        grid = [[0]]
    rows = max(1, len(grid))
    cols = max(1, len(grid[0]) if grid and isinstance(grid[0], list) else 1)
    tiles_raw = map_data.get("tiles") or []

    melee_t = ranged_t = all_t = hole_t = hazard_t = buff_t = spawn_t = goal_t = 0
    special_counts: dict[str, int] = {}
    for tile in tiles_raw:
        tkey = str(tile.get("tileKey") or "")
        btype = str(tile.get("buildableType") or "NONE")
        if btype == "MELEE":
            melee_t += 1
        elif btype == "RANGED":
            ranged_t += 1
        elif btype == "ALL":
            all_t += 1

        if tkey == "tile_hole":
            hole_t += 1
            special_counts[tkey] = special_counts.get(tkey, 0) + 1
        elif tkey in ("tile_start", "tile_flystart"):
            spawn_t += 1
        elif tkey == "tile_end":
            goal_t += 1
        elif tkey in HAZARD_TILE_KEYS:
            hazard_t += 1
            special_counts[tkey] = special_counts.get(tkey, 0) + 1
        elif tkey in BUFF_TILE_KEYS:
            buff_t += 1
            special_counts[tkey] = special_counts.get(tkey, 0) + 1

    tile_summary = StageTileSummary(
        rows=rows,
        cols=cols,
        total_tiles=max(1, len(tiles_raw)),
        melee_tiles=melee_t,
        ranged_tiles=ranged_t,
        all_buildable_tiles=all_t,
        hole_tiles=hole_t,
        hazard_tiles=hazard_t,
        buff_tiles=buff_t,
        spawn_tiles=spawn_t,
        goal_tiles=goal_t,
        special_tile_counts=special_counts,
    )

    tile_grid: list[list[StageTileCell]] = []
    if tiles_raw and isinstance(grid, list) and grid and isinstance(grid[0], list):
        for r_idx, row_vals in enumerate(grid):
            row_cells: list[StageTileCell] = []
            for c_idx, t_idx in enumerate(row_vals):
                if isinstance(t_idx, int) and 0 <= t_idx < len(tiles_raw):
                    t_obj = tiles_raw[t_idx]
                    row_cells.append(
                        StageTileCell(
                            row=r_idx,
                            col=c_idx,
                            tile_key=str(t_obj.get("tileKey") or ""),
                            buildable_type=str(t_obj.get("buildableType") or "NONE"),
                            height_type=str(t_obj.get("heightType") or "LOWLAND"),
                            passable_mask=str(t_obj.get("passableMask") or "ALL"),
                        )
                    )
                else:
                    row_cells.append(StageTileCell(row=r_idx, col=c_idx))
            tile_grid.append(row_cells)

    routes = level_json.get("routes") or []
    fly_routes = 0
    routes_preview: list[StageRoutePreview] = []
    seen_route_keys: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    path_memo: dict[tuple[tuple[int, int], tuple[int, int], bool], list[tuple[int, int]]] = {}

    def _expand_segment(
        seg_pts: list[tuple[int, int]], *, is_fly: bool, allow_diag: bool
    ) -> list[tuple[int, int]]:
        if is_fly or not tile_grid or len(seg_pts) < 2:
            return seg_pts
        expanded: list[tuple[int, int]] = [seg_pts[0]]
        for i in range(len(seg_pts) - 1):
            a, b = seg_pts[i], seg_pts[i + 1]
            if a == b:
                continue
            mkey = (a, b, allow_diag)
            sub = path_memo.get(mkey)
            if sub is None:
                sub = _find_ground_path(tile_grid, a, b, allow_diagonal=allow_diag)
                path_memo[mkey] = sub
            expanded.extend(sub[1:])
        return _compress_collinear_points(expanded)

    for rt in routes:
        if not isinstance(rt, dict):
            continue
        mm = str(rt.get("motionMode") or "")
        if mm in ("E_NUM", ""):
            continue
        is_fly = mm in ("FLY", "E_FLY")
        if is_fly:
            fly_routes += 1
        allow_diag = bool(rt.get("allowDiagonalMove", True))

        # Split into separate continuous segments across DISAPPEAR -> APPEAR_AT_POS teleports
        # so we never draw fake straight lines cutting through walls between portals!
        segments: list[list[tuple[int, int]]] = []
        cur_seg: list[tuple[int, int]] = []
        sp = rt.get("startPosition")
        if isinstance(sp, dict) and "col" in sp and "row" in sp:
            cur_seg.append((int(sp["col"]), (rows - 1) - int(sp["row"])))

        disappeared = False
        for cp in rt.get("checkpoints") or []:
            if not isinstance(cp, dict):
                continue
            ctype = str(cp.get("type") or "")
            if ctype == "DISAPPEAR":
                if len(cur_seg) >= 2:
                    segments.append(cur_seg)
                cur_seg = []
                disappeared = True
                continue
            if ctype == "APPEAR_AT_POS":
                pos = cp.get("position")
                if isinstance(pos, dict) and "col" in pos and "row" in pos:
                    pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                    if len(cur_seg) >= 2:
                        segments.append(cur_seg)
                    cur_seg = [pt]
                    disappeared = False
                continue
            if ctype not in ("MOVE", "PATROL_MOVE", ""):
                continue
            pos = cp.get("position")
            if isinstance(pos, dict) and "col" in pos and "row" in pos:
                pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                if disappeared:
                    cur_seg = [pt]
                    disappeared = False
                elif not cur_seg or cur_seg[-1] != pt:
                    cur_seg.append(pt)

        ep = rt.get("endPosition")
        if isinstance(ep, dict) and "col" in ep and "row" in ep:
            ept = (int(ep["col"]), (rows - 1) - int(ep["row"]))
            if not cur_seg or cur_seg[-1] != ept:
                cur_seg.append(ept)
        if len(cur_seg) >= 2:
            segments.append(cur_seg)

        mode_norm = "FLY" if is_fly else "WALK"
        for seg in segments:
            resolved = _expand_segment(seg, is_fly=is_fly, allow_diag=allow_diag)
            if len(resolved) >= 2:
                rkey = (mode_norm, tuple(resolved))
                if rkey not in seen_route_keys:
                    seen_route_keys.add(rkey)
                    routes_preview.append(StageRoutePreview(motion_mode=mode_norm, points=resolved))

    return tile_summary, tile_grid, routes_preview, len(routes), fly_routes


def parse_stage_layout_from_level_json(
    stage_meta: dict[str, Any],
    level_json: dict[str, Any],
) -> StageMapLayout:
    """Parse lightweight tile grid & routes from `level_*.json` without loading enemy DB."""
    tile_summary, tile_grid, routes_preview, _, _ = _extract_tiles_and_routes(level_json)
    return StageMapLayout(
        stage_id=str(stage_meta.get("stageId") or ""),
        code=str(stage_meta.get("code") or stage_meta.get("stageId") or ""),
        name=str(stage_meta.get("name") or ""),
        rows=tile_summary.rows,
        cols=tile_summary.cols,
        melee_tiles=tile_summary.melee_tiles,
        ranged_tiles=tile_summary.ranged_tiles,
        all_buildable_tiles=tile_summary.all_buildable_tiles,
        hole_tiles=tile_summary.hole_tiles,
        hazard_tiles=tile_summary.hazard_tiles,
        buff_tiles=tile_summary.buff_tiles,
        tile_grid=tile_grid,
        routes_preview=routes_preview,
    )


def parse_stage_from_level_json(
    stage_meta: dict[str, Any],
    level_json: dict[str, Any],
    enemy_database: dict[str, Any],
    enemy_handbook: dict[str, Any] | None = None,
) -> StageProfile:
    """Parse a raw Arknights level JSON + enemy_database (+ enemy_handbook) into StageProfile."""
    opts = level_json.get("options") or {}
    tile_summary, tile_grid, routes_preview, total_routes, fly_routes = _extract_tiles_and_routes(
        level_json
    )

    # Index stage enemy definitions (base DB + stage overrides)
    db_refs: dict[str, tuple[int, dict[str, Any] | None]] = {}
    for ref in level_json.get("enemyDbRefs") or []:
        eid = str(ref.get("id") or "")
        if eid:
            db_refs[eid] = (int(ref.get("level") or 0), ref.get("overwrittenData"))

    # Count enemy spawns, peak spawn rate, and early rush count across waves
    spawn_counts: dict[str, int] = {}
    peak_rate = 0.0
    early_rush = 0
    elapsed_wave_est = 0.0
    for wave in level_json.get("waves") or []:
        elapsed_wave_est += float(wave.get("preDelay") or 0.0)
        frag_t = elapsed_wave_est
        for frag in wave.get("fragments") or []:
            frag_t += float(frag.get("preDelay") or 0.0)
            for act in frag.get("actions") or []:
                if str(act.get("actionType") or "") != "SPAWN":
                    continue
                if act.get("isUnharmfulAndAlwaysCountAsKilled"):
                    continue
                ekey = str(act.get("key") or "")
                cnt = max(1, int(act.get("count") or 1))
                interval = max(0.5, float(act.get("interval") or 1.0))
                act_pre = float(act.get("preDelay") or 0.0)
                if ekey:
                    spawn_counts[ekey] = spawn_counts.get(ekey, 0) + cnt
                if cnt >= 2:
                    peak_rate = max(peak_rate, 1.0 / interval)
                spawn_start = frag_t + act_pre
                if spawn_start <= 25.0:
                    # Estimate how many enemies from this action spawn within first 25s
                    in_early = min(cnt, 1 + int(max(0.0, 25.0 - spawn_start) / interval))
                    early_rush += in_early

    # Build resolved StageEnemyEntry list (merging enemy_database + enemy_handbook_table)
    hb_enemies: dict[str, Any] = (enemy_handbook or {}).get("enemyData") or {}
    hb_races: dict[str, Any] = (enemy_handbook or {}).get("raceData") or {}

    all_eids = list(dict.fromkeys([*spawn_counts.keys(), *db_refs.keys()]))
    entries: list[StageEnemyEntry] = []
    def_samples: list[float] = []
    res_samples: list[float] = []
    atk_samples: list[float] = []

    total_enemies = elite_cnt = boss_cnt = aerial_cnt = ranged_cnt = 0
    stealth_cnt = arts_cnt = elem_cnt = dual_tank_cnt = light_cnt = 0
    silenceable_cnt = revive_boss_cnt = 0
    elite_total_for_cc = elite_cc_vuln = 0
    max_hp = total_hp = max_def = max_res = max_atk = 0.0

    for eid in all_eids:
        cnt = spawn_counts.get(eid, 0)
        if cnt == 0 and eid not in db_refs:
            continue
        lvl_idx, ov_data = db_refs.get(eid, (0, None))
        db_levels = enemy_database.get(eid) or []
        base_ed: dict[str, Any] = {}
        if db_levels:
            # Arknights enemy_database levels are sparse deltas over level 0 -> fold sequentially!
            sorted_levels = sorted(db_levels, key=lambda item: int(item.get("level") or 0))
            for item in sorted_levels:
                lv = int(item.get("level") or 0)
                ed = item.get("enemyData") or {}
                if lv == 0 or not base_ed:
                    base_ed = _merge_enemy_data({}, ed)
                elif lv <= lvl_idx:
                    base_ed = _merge_enemy_data(base_ed, ed)
        merged = _merge_enemy_data(base_ed, ov_data)
        attrs = merged.get("attributes") or {}
        hb_entry = hb_enemies.get(eid) or {}

        e_name = str(_extract_mval(merged.get("name"), hb_entry.get("name") or eid) or eid)
        db_desc = clean_rich_text(str(_extract_mval(merged.get("description"), "") or ""))
        hb_desc = clean_rich_text(str(hb_entry.get("description") or ""))
        e_desc = hb_desc or db_desc
        e_type = str(_extract_mval(merged.get("levelType"), hb_entry.get("enemyLevel") or "NORMAL") or "NORMAL")
        e_motion = str(_extract_mval(merged.get("motion"), "WALK") or "WALK")
        e_apply = str(_extract_mval(merged.get("applyWay"), "MELEE") or "MELEE")
        e_hp = max(0.0, float(_extract_mval(attrs.get("maxHp"), 1000.0) or 0.0))
        e_atk = max(0.0, float(_extract_mval(attrs.get("atk"), 200.0) or 0.0))
        e_def = max(0.0, float(_extract_mval(attrs.get("def"), 0.0) or 0.0))
        e_res = min(100.0, max(0.0, float(_extract_mval(attrs.get("magicResistance"), 0.0) or 0.0)))
        e_spd = max(0.0, float(_extract_mval(attrs.get("moveSpeed"), 1.0) or 1.0))
        e_bat = max(0.1, float(_extract_mval(attrs.get("baseAttackTime"), 2.0) or 2.0))
        e_mass = int(_extract_mval(attrs.get("massLevel"), 0) or 0)
        raw_rng = float(_extract_mval(merged.get("rangeRadius"), 0.0) or 0.0)
        if raw_rng < 0.0:
            # Special ranged enemies with rangeRadius=-1 default to standard ranged reach; melee clamps to 0.0
            e_rng = 2.5 if e_apply in ("RANGED", "ALL") else 0.0
        else:
            e_rng = raw_rng
        lp_reduce = max(0, int(_extract_mval(merged.get("lifePointReduce"), 1) or 0))
        stun_imm = bool(_extract_mval(attrs.get("stunImmune"), False))
        sil_imm = bool(_extract_mval(attrs.get("silenceImmune"), False))
        slp_imm = bool(_extract_mval(attrs.get("sleepImmune"), False))
        frz_imm = bool(_extract_mval(attrs.get("frozenImmune"), False))
        lev_imm = bool(_extract_mval(attrs.get("levitateImmune"), False))

        # Parse official handbook abilities (TITLE / NORMAL / SILENCE)
        abilities: list[EnemyAbilityItem] = []
        raw_al = hb_entry.get("abilityList")
        if isinstance(raw_al, list):
            for item in raw_al:
                if not isinstance(item, dict):
                    continue
                txt = clean_rich_text(str(item.get("text") or "")).strip()
                if txt:
                    abilities.append(
                        EnemyAbilityItem(
                            text=txt,
                            text_format=str(item.get("textFormat") or "NORMAL"),
                        )
                    )
        elif hb_entry.get("ability"):
            txt = clean_rich_text(str(hb_entry["ability"])).strip()
            if txt:
                abilities.append(EnemyAbilityItem(text=txt, text_format="NORMAL"))

        # Resolve official Korean race names from enemyTags + raceData
        raw_tags = _extract_mval(merged.get("enemyTags"), None)
        races: list[str] = []
        if isinstance(raw_tags, list):
            for tag in raw_tags:
                t_str = str(tag)
                r_obj = hb_races.get(t_str)
                races.append(str(r_obj.get("raceName") or t_str) if isinstance(r_obj, dict) else t_str)
        elif hb_entry.get("enemyRace"):
            r_str = str(hb_entry["enemyRace"])
            r_obj = hb_races.get(r_str)
            races.append(str(r_obj.get("raceName") or r_str) if isinstance(r_obj, dict) else r_str)

        dmg_types = [str(d) for d in (hb_entry.get("damageType") or []) if d]

        # Inspect combined official ability + description + talentBlackboard + skills for tactical gimmicks
        ability_text = " ".join(a.text for a in abilities)
        combined_text = f"{e_name} {db_desc} {hb_desc} {ability_text}"
        bb_map: dict[str, float] = {}
        for b in (merged.get("talentBlackboard") or []):
            if isinstance(b, dict) and b.get("key") is not None:
                try:
                    bb_map[str(b["key"]).lower()] = float(b.get("value") or 0.0)
                except (TypeError, ValueError):
                    pass
        bb_keys = set(bb_map.keys())

        has_sil_ability = any(a.text_format == "SILENCE" for a in abilities)
        is_stealth = "은신" in combined_text or any("stealth" in k or "invisible" in k for k in bb_keys)
        deals_arts = (
            "MAGIC" in dmg_types
            or any(k in combined_text for k in ("마법 대미지", "마법 피해", "마법 공격"))
        )
        deals_true = any(k in ability_text for k in ("트루 대미지", "트루 피해"))
        deals_elem = any(
            k in combined_text
            for k in ("원소 손상", "신경 손상", "침식 손상", "소각 손상", "쇠약 손상", "원소 피해")
        )
        has_revive = (
            any(k in ability_text for k in ("부활", "HP가 0이 되면", "두 번째 형태", "2단계", "섬멸 모드"))
            or any("reborn" in k or "revive" in k for k in bb_keys)
        )
        phase_revive_duration = 0.0
        phase_revive_atk_bonus = 0.25
        if has_revive:
            invuln_dur = 0.0
            reborn_dur = 0.0
            for bk, bv in bb_map.items():
                if bv <= 0.0:
                    continue
                if ("reborn_invincible" in bk or "revive_invincible" in bk) and "duration" in bk:
                    invuln_dur = max(invuln_dur, bv)
                elif ("reborn" in bk or "revive" in bk) and bk.endswith("duration"):
                    reborn_dur = max(reborn_dur, bv)
                elif ("reborn" in bk or "revive" in bk) and bk.endswith(".atk"):
                    phase_revive_atk_bonus = max(phase_revive_atk_bonus, min(1.5, bv))
            if invuln_dur > 0.0:
                phase_revive_duration = min(30.0, invuln_dur)
            elif reborn_dur > 0.0:
                phase_revive_duration = min(30.0, reborn_dur)
            else:
                phase_revive_duration = 5.0

        # Extract splash / AoE basic-attack radius, DEF-down debuff, HP-threshold enrage, and periodic AoE skills
        splash_radius = 0.0
        if e_apply in ("RANGED", "ALL"):
            eid_low = eid.lower()
            is_3x3_splash = (
                any(k in eid_low for k in ("skulsr", "mortar", "soticn", "bombd", "bcast", "artil", "grenad"))
                or any(
                    k in combined_text
                    for k in (
                        "주변 8칸",
                        "주위 유닛",
                        "유탄",
                        "박격포",
                        "포병",
                        "폭탄새",
                        "광역 물리",
                        "광역 마법",
                        "광역 대미지",
                        "범위 물리",
                        "범위 마법",
                        "원거리 포격",
                    )
                )
            )
            if is_3x3_splash:
                splash_radius = 1.45  # Standard Arknights 3x3 (target + 8 adjacent tiles)
            elif any(k in ability_text for k in ("주변의 아군", "주변 아군", "주위의 아군", "범위 공격")):
                splash_radius = 1.15  # Narrow cross-4 splash

        splash_def_down_pct = 0.0
        for bk, bv in bb_map.items():
            if ("defdown" in bk or "def_down" in bk or "def_debuff" in bk) and "def" in bk and bv < 0.0:
                val = abs(bv)
                if val <= 1.0:
                    splash_def_down_pct = max(splash_def_down_pct, min(0.85, val))

        enrage_hp_ratio = 0.0
        enrage_atk_bonus = 0.0
        if "atkup.hp_ratio" in bb_map and "atkup.atk" in bb_map:
            enrage_hp_ratio = max(0.0, min(0.95, bb_map["atkup.hp_ratio"]))
            enrage_atk_bonus = max(0.0, bb_map["atkup.atk"])
        elif any("atkup" in k and k.endswith(".atk") for k in bb_map):
            for bk, bv in bb_map.items():
                if "atkup" in bk and bk.endswith(".atk") and bv > 0.0:
                    enrage_atk_bonus = max(enrage_atk_bonus, bv)
                    enrage_hp_ratio = max(enrage_hp_ratio, 0.5)

        aoe_skill_radius = 0.0
        aoe_skill_atk_scale = 0.0
        aoe_skill_cooldown = 0.0
        blink_dist = 0.0
        blink_cooldown = 0.0
        stun_on_hit_sec = 0.0
        stun_skill_cooldown = 0.0
        multi_target_count = 1
        death_boom_atk_scale = float(bb_map.get("boom.atk_scale") or 0.0)
        death_boom_radius = float(bb_map.get("boom.range_radius") or 1.45)
        charge_speed_bonus = float(bb_map.get("speedup.move_speed") or 0.0)
        charge_atk_scale = 1.0

        for sk in (merged.get("skills") or []):
            if not isinstance(sk, dict):
                continue
            pkey = str(sk.get("prefabKey") or "").lower()
            cd = float(sk.get("cooldown") or 0.0)
            s_bb: dict[str, float] = {}
            for item in (sk.get("blackboard") or []):
                if isinstance(item, dict) and item.get("key") is not None:
                    try:
                        s_bb[str(item["key"]).lower()] = float(item.get("value") or 0.0)
                    except (TypeError, ValueError):
                        pass

            if "blink" in pkey:
                blink_dist = max(blink_dist, float(s_bb.get("dist") or 1.5))
                blink_cooldown = max(blink_cooldown, cd if cd > 0.5 else 15.0)
            if "stun" in pkey:
                s_dur = float(s_bb.get("duration") or s_bb.get("stun") or 2.5)
                if s_dur > 0.0:
                    stun_on_hit_sec = max(stun_on_hit_sec, min(8.0, s_dur))
                    stun_skill_cooldown = max(stun_skill_cooldown, cd if cd > 0.5 else 8.0)
            if "multiattack" in pkey:
                multi_target_count = max(multi_target_count, int(round(float(s_bb.get("max_target") or 2.0))))
            if pkey in ("boom", "boomb") or "boom" in pkey:
                b_sc = float(s_bb.get("atk_scale") or 0.0)
                if b_sc > 0.0:
                    death_boom_atk_scale = max(death_boom_atk_scale, b_sc)
                if float(s_bb.get("range_radius") or 0.0) > 0.0:
                    death_boom_radius = max(death_boom_radius, float(s_bb["range_radius"]))
            if "charge" in pkey:
                charge_speed_bonus = max(charge_speed_bonus, float(s_bb.get("move_speed") or 0.6))
                charge_atk_scale = max(charge_atk_scale, float(s_bb.get("atk_scale") or 1.6))

            if cd <= 0.5 or cd >= 600.0:
                continue
            s_rad = max(
                float(s_bb.get("range_radius") or 0.0),
                float(s_bb.get("projectile_range") or 0.0),
            )
            s_scale = float(s_bb.get("atk_scale") or 0.0)
            if s_rad >= 0.8 and s_scale >= 0.5:
                if s_scale > aoe_skill_atk_scale:
                    aoe_skill_radius = s_rad
                    aoe_skill_atk_scale = s_scale
                    aoe_skill_cooldown = cd

        # Extended authentic enemy attributes & talentBlackboard traits
        e_taunt = int(round(float(_extract_mval(attrs.get("tauntLevel"), 0) or 0)))
        for bk, bv in bb_map.items():
            if "taunt_level" in bk and bv != 0.0:
                e_taunt = max(e_taunt, int(round(bv)))
        e_hp_rec = max(0.0, float(_extract_mval(attrs.get("hpRecoveryPerSec"), 0.0) or 0.0))
        raw_p_hit = float(_extract_mval(attrs.get("damageHitratePhysical"), 1.0) or 1.0)
        raw_m_hit = float(_extract_mval(attrs.get("damageHitrateMagical"), 1.0) or 1.0)
        evade_p = min(0.75, max(0.0, float(bb_map.get("evade.prob") or 0.0)))
        phys_hitrate = max(0.15, min(1.0, (raw_p_hit if 0.0 < raw_p_hit <= 1.0 else 1.0) * (1.0 - evade_p)))
        arts_hitrate = max(0.15, min(1.0, (raw_m_hit if 0.0 < raw_m_hit <= 1.0 else 1.0) * (1.0 - evade_p)))

        # Block cost: 0 = unblockable (Wraiths), 2 or 3 = heavy multi-block enemies
        block_cost = 1
        if any(k in ability_text for k in ("저지 불가", "저지할 수 없", "저지되지 않")):
            block_cost = 0
        elif "저지 가능 수가 3" in ability_text or "3 이상의" in ability_text and "저지" in ability_text:
            block_cost = 3
        elif "저지 가능 수가 2" in ability_text or ("2 이상의" in ability_text and "저지" in ability_text):
            block_cost = 2

        if multi_target_count == 1:
            if "동시에 3명" in ability_text or "최대 3명" in ability_text:
                multi_target_count = 3
            elif "동시에 2명" in ability_text or "최대 2명" in ability_text:
                multi_target_count = 2

        e_barrier_hp = max(0.0, float(bb_map.get("shield.dynamic") or 0.0))
        aura_dps = max(0.0, float(bb_map.get("periodic_damage.damage") or 0.0))
        aura_radius = max(0.0, float(bb_map.get("aura.range_radius") or (1.5 if aura_dps > 0.0 else 0.0)))
        refraction_res = max(0.0, float(bb_map.get("refracting.magic_resistance") or 0.0))
        dmg_red = min(0.80, max(0.0, float(bb_map.get("weakness.damage_resistance") or 0.0)))
        death_spawn_cnt = min(3, max(0, int(round(float(bb_map.get("deadspawn.cnt") or 0.0)))))
        if death_spawn_cnt == 0 and any("deathrattle.enemy_key" in k for k in bb_keys):
            death_spawn_cnt = 2
        if charge_speed_bonus > 0.0 and charge_atk_scale <= 1.0:
            charge_atk_scale = 1.65

        # Build concise Korean tactical gimmick tags for quick scanning in UI & CLI
        g_tags: list[str] = []
        if splash_radius > 0.0 or aoe_skill_radius > 0.0:
            g_tags.append("광역/스플래시")
        if splash_def_down_pct >= 0.15:
            g_tags.append(f"방깎-{int(round(splash_def_down_pct*100))}%")
        if enrage_atk_bonus >= 0.2:
            g_tags.append("광폭화")
        if has_sil_ability:
            g_tags.append("침묵가능")
        if is_stealth:
            g_tags.append("은신")
        if has_revive:
            g_tags.append("부활/2페이즈")
        if deals_true:
            g_tags.append("트루딜")
        if deals_arts:
            g_tags.append("마법딜")
        if deals_elem:
            g_tags.append("원소손상")
        if any(k in ability_text for k in ("저지 불가", "저지할 수 없", "저지당하면", "뒤로 고속 이동", "통과")):
            g_tags.append("저지회피/돌파")
        if any(k in ability_text for k in ("자폭", "쓰러질 때", "처치 시", "사망 시")):
            g_tags.append("사망효과")
        if any(k in ability_text for k in ("보호막", "실드", "대미지 반사", "회피")):
            g_tags.append("방어/보호막")
        if any(k in ability_text for k in ("가속", "돌진", "이동 속도")):
            g_tags.append("돌진/가속")
        if lp_reduce >= 2:
            g_tags.append(f"목표HP-{lp_reduce}")

        entries.append(
            StageEnemyEntry(
                enemy_id=eid,
                name=e_name,
                description=e_desc,
                level_type=e_type,
                motion=e_motion,
                apply_way=e_apply,
                races=races,
                damage_types=dmg_types,
                life_point_reduce=lp_reduce,
                count=cnt,
                max_hp=e_hp,
                atk=e_atk,
                defense=e_def,
                magic_resistance=min(100.0, max(0.0, e_res)),
                move_speed=e_spd,
                base_attack_time=e_bat,
                mass_level=e_mass,
                range_radius=e_rng,
                stun_immune=stun_imm,
                silence_immune=sil_imm,
                sleep_immune=slp_imm,
                frozen_immune=frz_imm,
                levitate_immune=lev_imm,
                is_stealth=is_stealth,
                deals_arts=deals_arts,
                deals_true_damage=deals_true,
                deals_elemental=deals_elem,
                has_silenceable_ability=has_sil_ability,
                has_phase_revive=has_revive,
                phase_revive_duration=round(phase_revive_duration, 1),
                phase_revive_atk_bonus=round(phase_revive_atk_bonus, 3),
                splash_radius=round(splash_radius, 2),
                splash_def_down_pct=round(splash_def_down_pct, 3),
                enrage_hp_ratio=round(enrage_hp_ratio, 3),
                enrage_atk_bonus=round(enrage_atk_bonus, 3),
                aoe_skill_radius=round(aoe_skill_radius, 2),
                aoe_skill_atk_scale=round(aoe_skill_atk_scale, 3),
                aoe_skill_cooldown=round(aoe_skill_cooldown, 2),
                taunt_level=e_taunt,
                hp_recovery_per_sec=round(e_hp_rec, 1),
                phys_hitrate=round(phys_hitrate, 3),
                arts_hitrate=round(arts_hitrate, 3),
                block_cost=block_cost,
                barrier_hp=round(e_barrier_hp, 1),
                blink_dist=round(blink_dist, 2),
                blink_cooldown=round(blink_cooldown, 1),
                stun_on_hit_sec=round(stun_on_hit_sec, 1),
                stun_skill_cooldown=round(stun_skill_cooldown, 1),
                multi_target_count=multi_target_count,
                death_boom_atk_scale=round(death_boom_atk_scale, 3),
                death_boom_radius=round(death_boom_radius, 2),
                charge_speed_bonus=round(charge_speed_bonus, 2),
                charge_atk_scale=round(charge_atk_scale, 2),
                aura_dps=round(aura_dps, 1),
                aura_radius=round(aura_radius, 2),
                refraction_res=round(refraction_res, 1),
                damage_reduction=round(dmg_red, 3),
                death_spawn_count=death_spawn_cnt,
                abilities=abilities,
                gimmick_tags=g_tags,
            )
        )

        if cnt <= 0:
            continue
        total_enemies += cnt
        if e_type == "ELITE":
            elite_cnt += cnt
        elif e_type == "BOSS":
            boss_cnt += cnt
        if e_motion == "FLY":
            aerial_cnt += cnt
        if e_apply == "RANGED" or e_rng > 1.2:
            ranged_cnt += cnt
        if is_stealth:
            stealth_cnt += cnt
        if deals_arts:
            arts_cnt += cnt
        if deals_elem:
            elem_cnt += cnt
        if has_sil_ability:
            silenceable_cnt += cnt
        if has_revive and e_type in ("BOSS", "ELITE"):
            revive_boss_cnt += cnt
        if e_def >= 800.0 and e_res >= 50.0:
            dual_tank_cnt += cnt
        if e_mass <= 3 and e_motion != "FLY":
            light_cnt += cnt
        if e_type in ("ELITE", "BOSS"):
            elite_total_for_cc += cnt
            if not (stun_imm and frz_imm and slp_imm):
                elite_cc_vuln += cnt

        max_hp = max(max_hp, e_hp)
        total_hp += e_hp * cnt
        max_def = max(max_def, e_def)
        max_res = max(max_res, e_res)
        max_atk = max(max_atk, e_atk)
        def_samples.extend([e_def] * min(cnt, 50))
        res_samples.extend([e_res] * min(cnt, 50))
        atk_samples.extend([e_atk] * min(cnt, 50))

    entries.sort(key=lambda x: (0 if x.level_type == "BOSS" else (1 if x.level_type == "ELITE" else 2), -x.max_hp))

    enemy_summary = StageEnemySummary(
        total_enemies=total_enemies,
        elite_count=elite_cnt,
        boss_count=boss_cnt,
        aerial_count=aerial_cnt,
        ranged_enemy_count=ranged_cnt,
        stealth_count=stealth_cnt,
        arts_enemy_count=arts_cnt,
        elemental_enemy_count=elem_cnt,
        silenceable_enemy_count=silenceable_cnt,
        revive_boss_count=revive_boss_cnt,
        dual_tank_count=dual_tank_cnt,
        light_enemy_count=light_cnt,
        cc_vulnerable_elite_ratio=round(
            elite_cc_vuln / elite_total_for_cc if elite_total_for_cc > 0 else 1.0, 4
        ),
        avg_def=round(float(np.mean(def_samples)), 1) if def_samples else 0.0,
        p90_def=round(float(np.percentile(def_samples, 90)), 1) if def_samples else 0.0,
        max_def=round(max_def, 1),
        avg_res=round(float(np.mean(res_samples)), 1) if res_samples else 0.0,
        p90_res=round(float(np.percentile(res_samples, 90)), 1) if res_samples else 0.0,
        max_res=round(max_res, 1),
        max_hp=round(max_hp, 1),
        total_hp=round(total_hp, 1),
        p90_atk=round(float(np.percentile(atk_samples, 90)), 1) if atk_samples else 0.0,
        max_atk=round(max_atk, 1),
        peak_spawn_rate=round(peak_rate, 3),
        early_rush_count=early_rush,
        entries=entries,
    )

    # Parse official fixed/predefined story squad (`predefines.characterCards` & `characterInsts`)
    predefined_units: list[StagePredefinedUnit] = []
    pre_raw = level_json.get("predefines") or {}
    if isinstance(pre_raw, dict):
        dir_map = {"RIGHT": 0, "DOWN": 1, "LEFT": 2, "UP": 3}

        def _parse_phase(val: Any) -> int:
            if isinstance(val, int):
                return max(0, min(2, val))
            s = str(val or "PHASE_0").upper()
            if s.endswith("2"):
                return 2
            if s.endswith("1"):
                return 1
            return 0

        def _parse_predef_list(raw_items: Any, *, pre_deployed: bool) -> None:
            if not isinstance(raw_items, list):
                return
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                inst = item.get("inst") or {}
                cid = str(inst.get("characterKey") or "")
                if not cid or not cid.startswith("char_"):
                    continue
                ph = _parse_phase(inst.get("phase"))
                lv = max(1, int(inst.get("level") or 1))
                sk_raw = item.get("skillIndex")
                sk_slot = max(0, min(3, int(sk_raw) + 1)) if sk_raw is not None and int(sk_raw) >= 0 else 0
                sk_lvl = max(1, min(10, int(item.get("mainSkillLvl") or 1)))
                pot = max(0, min(5, int(inst.get("potentialRank") or 0)))
                fp_raw = max(0, int(inst.get("favorPoint") or 0))
                favor_pct = 0 if fp_raw <= 0 else min(100, int(round(fp_raw / 100.0)))
                hid = bool(item.get("hidden", False))
                r_top, c_top, d_idx = -1, -1, 0
                if pre_deployed:
                    pos = item.get("position") or {}
                    if isinstance(pos, dict) and "row" in pos and "col" in pos:
                        u_r = int(pos["row"])
                        c_top = int(pos["col"])
                        r_top = max(0, min(tile_summary.rows - 1, (tile_summary.rows - 1) - u_r))
                    d_idx = dir_map.get(str(item.get("direction") or "RIGHT").upper(), 0)
                predefined_units.append(
                    StagePredefinedUnit(
                        char_id=cid,
                        phase=ph,
                        level=lv,
                        skill_slot=sk_slot,
                        main_skill_lvl=sk_lvl,
                        potential_rank=pot,
                        favor_percent=favor_pct,
                        pre_deployed=pre_deployed,
                        row=r_top,
                        col=c_top,
                        direction=d_idx,
                        hidden=hid,
                    )
                )

        _parse_predef_list(pre_raw.get("characterInsts"), pre_deployed=True)
        _parse_predef_list(pre_raw.get("characterCards"), pre_deployed=False)

    is_predef_flag = bool(stage_meta.get("isPredefined", False))
    is_hard_predef_flag = bool(stage_meta.get("isHardPredefined", False))
    is_skill_sel_predef = bool(stage_meta.get("isSkillSelectablePredefined", False))

    return StageProfile(
        stage_id=str(stage_meta.get("stageId") or ""),
        code=str(stage_meta.get("code") or stage_meta.get("stageId") or ""),
        name=str(stage_meta.get("name") or ""),
        level_id=str(stage_meta.get("levelId") or ""),
        danger_level=str(stage_meta.get("dangerLevel") or ""),
        character_limit=max(1, int(opts.get("characterLimit") or 8)),
        max_life_point=max(1, int(opts.get("maxLifePoint") or 3)),
        initial_cost=max(0, int(opts.get("initialCost") or 10)),
        max_cost=max(0, int(opts.get("maxCost") or 99)),
        cost_increase_time=max(0.1, float(opts.get("costIncreaseTime") or 1.0)),
        route_count=total_routes,
        fly_route_count=fly_routes,
        is_predefined=is_predef_flag,
        is_hard_predefined=is_hard_predef_flag,
        is_skill_selectable_predefined=is_skill_sel_predef,
        predefined_units=predefined_units,
        tiles=tile_summary,
        enemies=enemy_summary,
        tile_grid=tile_grid,
        routes_preview=routes_preview,
    )


def map_image_candidates(stage_id: str, level_id: str = "") -> list[str]:
    """Return prioritized PNG filenames in `yuanyan3060/ArknightsGameResource/main/map`."""
    base_sid = stage_id.split("#", 1)[0].strip()
    cands: list[str] = []
    if base_sid:
        cands.append(base_sid)
    if level_id:
        stem = level_id.replace("\\", "/").rsplit("/", 1)[-1]
        if stem.lower().startswith("level_"):
            stem = stem[6:]
        if stem:
            cands.append(stem)

    expanded: list[str] = []
    for name in cands:
        expanded.append(name)
        low = name.lower()
        if low.startswith("easy_sub_"):
            expanded.append("sub_" + name[len("easy_sub_") :])
        elif low.startswith("easy_"):
            expanded.append("main_" + name[len("easy_") :])
        elif low.startswith("tough_"):
            expanded.append("main_" + name[len("tough_") :])
        if "_rep_" in low:
            expanded.append(low.replace("_rep_", "_"))
        if "_perm_" in low:
            expanded.append(low.replace("_perm_", "_"))

    out: list[str] = []
    seen: set[str] = set()
    for name in expanded:
        fname = f"{name.lower()}.png"
        if fname not in seen:
            seen.add(fname)
            out.append(fname)
    return out


STAGE_TYPE_ORDER: dict[str, int] = {
    "MAIN": 0,
    "SUB": 1,
    "DAILY": 2,
    "CAMPAIGN": 3,
    "ACTIVITY": 4,
    "CLIMB_TOWER": 5,
}


class StageRepository:
    """Lazy-loading stage metadata, enemy DB, map image cache, and level JSON parser."""

    def __init__(
        self,
        *,
        data_dir: Path = DATA_DIR,
        lock_file: Path = LOCK_FILE,
        map_cache_dir: Path = MAP_CACHE_DIR,
    ):
        self.data_dir = data_dir
        self.lock_file = lock_file
        self.map_cache_dir = map_cache_dir
        self._stage_table: dict[str, dict[str, Any]] | None = None
        self._tile_info: dict[str, dict[str, Any]] | None = None
        self._zone_names: dict[str, str] | None = None
        self._enemy_db: dict[str, Any] | None = None
        self._enemy_handbook: dict[str, Any] | None = None
        self._profile_cache: dict[str, StageProfile] = {}
        self._layout_cache: dict[str, StageMapLayout] = {}
        self._missing_map_keys: set[str] = set()

    def _ensure_stage_table(self) -> None:
        if self._stage_table is None:
            st_path = _fetch_and_cache_gamedata_file(
                "excel/stage_table.json", data_dir=self.data_dir, lock_file=self.lock_file
            )
            raw = json.loads(st_path.read_text(encoding="utf-8"))
            self._stage_table = raw.get("stages") or {}
            raw_ti = raw.get("tileInfo") or {}
            self._tile_info = {
                str(k): {
                    "tileKey": str(v.get("tileKey") or k),
                    "name": clean_rich_text(str(v.get("name") or k)),
                    "description": clean_rich_text(str(v.get("description") or "")),
                    "isFunctional": bool(v.get("isFunctional", False)),
                }
                for k, v in raw_ti.items()
                if isinstance(v, dict)
            }

    def get_tile_info(self) -> dict[str, dict[str, Any]]:
        """Return official game `tileInfo` dictionary from `stage_table.json`."""
        self._ensure_stage_table()
        return self._tile_info or {}

    def get_zone_names(self) -> dict[str, str]:
        """Return official Korean zone/chapter labels from `zone_table.json`."""
        if self._zone_names is None:
            try:
                zt_path = _fetch_and_cache_gamedata_file(
                    "excel/zone_table.json", data_dir=self.data_dir, lock_file=self.lock_file
                )
                raw = json.loads(zt_path.read_text(encoding="utf-8"))
                zones = raw.get("zones") or {}
                out: dict[str, str] = {}
                for zid, zv in zones.items():
                    if not isinstance(zv, dict):
                        continue
                    f1 = str(zv.get("zoneNameFirst") or "").strip()
                    f2 = str(zv.get("zoneNameSecond") or "").strip()
                    label = f"{f1} · {f2}" if (f1 and f2) else (f2 or f1 or str(zid))
                    out[str(zid)] = label
                self._zone_names = out
            except Exception:
                self._zone_names = {}
        return self._zone_names

    def _ensure_tables(self) -> None:
        self._ensure_stage_table()
        if self._enemy_db is None:
            edb_path = _fetch_and_cache_gamedata_file(
                "levels/enemydata/enemy_database.json",
                data_dir=self.data_dir,
                lock_file=self.lock_file,
            )
            self._enemy_db = json.loads(edb_path.read_text(encoding="utf-8"))
        if self._enemy_handbook is None:
            try:
                hb_path = _fetch_and_cache_gamedata_file(
                    "excel/enemy_handbook_table.json",
                    data_dir=self.data_dir,
                    lock_file=self.lock_file,
                )
                self._enemy_handbook = json.loads(hb_path.read_text(encoding="utf-8"))
            except Exception:
                self._enemy_handbook = {}

    def list_playable_stages(self) -> list[StageListEntry]:
        """Return playable stages (excluding `#f#` challenge & `EASY` story duplicates)."""
        self._ensure_stage_table()
        assert self._stage_table is not None
        entries: list[StageListEntry] = []
        for sid, meta in self._stage_table.items():
            if not meta.get("levelId") or sid.endswith("#f#"):
                continue
            if str(meta.get("diffGroup") or "") == "EASY" or sid.startswith("easy_"):
                continue
            stype = str(meta.get("stageType") or "MAIN")
            if stype == "GUIDE":
                continue
            code = str(meta.get("code") or sid)
            name = str(meta.get("name") or "")
            entries.append(
                StageListEntry(
                    stage_id=sid,
                    code=code,
                    name=name,
                    stage_type=stype,
                    zone_id=str(meta.get("zoneId") or ""),
                    danger_level=str(meta.get("dangerLevel") or ""),
                    level_id=str(meta.get("levelId") or ""),
                )
            )

        def _sort_key(e: StageListEntry) -> tuple[int, int, str]:
            # Put standard `main_` stages ahead of `tough_` (adversity) variants
            sub_rank = 0
            if e.stage_id.startswith("main_"):
                sub_rank = 0
            elif e.stage_id.startswith("sub_"):
                sub_rank = 1
            elif e.stage_id.startswith("hard_"):
                sub_rank = 2
            elif e.stage_id.startswith("tough_"):
                sub_rank = 3
            else:
                sub_rank = 4
            return (STAGE_TYPE_ORDER.get(e.stage_type, 9), sub_rank, e.stage_id)

        entries.sort(key=_sort_key)
        return entries

    def _level_rel_candidates(self, level_id: str) -> list[str]:
        norm = level_id.replace("\\", "/").strip().lower()
        cands = [f"levels/{norm}.json"]
        if "/level_easy_sub_" in norm:
            cands.append(f"levels/{norm.replace('/level_easy_sub_', '/level_sub_')}.json")
        if "/level_easy_" in norm:
            cands.append(f"levels/{norm.replace('/level_easy_', '/level_main_')}.json")
        if "/level_tough_" in norm:
            cands.append(f"levels/{norm.replace('/level_tough_', '/level_main_')}.json")
        return list(dict.fromkeys(cands))

    def _load_level_json(self, level_id: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for rel in self._level_rel_candidates(level_id):
            try:
                lvl_path = _fetch_and_cache_gamedata_file(
                    rel, data_dir=self.data_dir, lock_file=self.lock_file
                )
                return json.loads(lvl_path.read_text(encoding="utf-8"))
            except Exception as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise FileNotFoundError(f"Level JSON not found for levelId='{level_id}'")

    def fetch_map_image(
        self,
        stage_id: str,
        level_id: str = "",
        *,
        force: bool = False,
    ) -> tuple[Path | None, str | None]:
        """Fetch and cache the official stage map PNG from ArknightsGameResource/map."""
        cands = map_image_candidates(stage_id, level_id)
        if not cands:
            return None, None

        self.map_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = f"{stage_id}|{level_id}"
        if not force:
            for fname in cands:
                local = self.map_cache_dir / fname
                if local.exists() and local.stat().st_size > 100:
                    return local, f"{MAP_IMAGE_BASE_URL}/{fname}"
            if cache_key in self._missing_map_keys:
                return None, None
        else:
            self._missing_map_keys.discard(cache_key)

        for fname in cands:
            url = f"{MAP_IMAGE_BASE_URL}/{fname}"
            try:
                resp = requests.get(url, timeout=15)
            except requests.RequestException:
                continue
            if resp.status_code == 200 and resp.content.startswith(b"\x89PNG"):
                local = self.map_cache_dir / fname
                local.write_bytes(resp.content)
                return local, url
        self._missing_map_keys.add(cache_key)
        return None, None

    def resolve_stage_meta(self, query: str) -> dict[str, Any]:
        """Resolve a stage by code (`7-18`, `1-7`, `JT8-3`), stageId (`main_07-16`), or name."""
        self._ensure_tables()
        assert self._stage_table is not None
        q = query.strip()
        if not q:
            raise LookupError("스테이지 코드 또는 ID를 입력하세요.")
        if q in self._stage_table:
            return self._stage_table[q]

        q_low = q.lower()
        # Prefer standard playable stages (with valid levelId, non-challenge duplicate first)
        exact_code = [
            v
            for v in self._stage_table.values()
            if str(v.get("code") or "").lower() == q_low
            and v.get("levelId")
            and not str(v.get("stageId") or "").endswith("#f#")
        ]
        if exact_code:
            # Prefer main/hard stages, then entries whose level JSON is cached locally (avoids dead
            # duplicate event codes like `SV-5` resolving to uncached `act10d5_05` over `act18d3_05`).
            try:
                _srv = str(_load_lock_cached(self.lock_file).get("server", "kr"))
            except Exception:
                _srv = "kr"
            _gd_dir = self.data_dir / _srv / "gamedata"

            def _is_cached(v: dict[str, Any]) -> int:
                lid = str(v.get("levelId") or "")
                if not lid:
                    return 1
                for rel in self._level_rel_candidates(lid):
                    if (_gd_dir / rel).is_file() or (self.data_dir / rel).is_file():
                        return 0
                return 1

            exact_code.sort(
                key=lambda v: (
                    0 if str(v.get("stageId", "")).startswith(("main_", "hard_")) else 1,
                    _is_cached(v),
                    str(v.get("stageId", "")),
                )
            )
            return exact_code[0]

        exact_name = [
            v
            for v in self._stage_table.values()
            if str(v.get("name") or "").lower() == q_low and v.get("levelId")
        ]
        if exact_name:
            return exact_name[0]

        raise LookupError(f"스테이지를 찾을 수 없습니다: '{query}'")

    def load_level_json_for_stage(self, query: str) -> dict[str, Any] | None:
        """Return the raw cached `level_*.json` dict for a stage (for wave/route simulation)."""
        try:
            meta = self.resolve_stage_meta(query)
            level_id = str(meta.get("levelId") or "")
            if not level_id:
                return None
            return self._load_level_json(level_id)
        except Exception:
            return None

    def load_stage(self, query: str) -> StageProfile:
        """Load (fetching and caching level JSON on demand) and parse a StageProfile."""
        meta = self.resolve_stage_meta(query)
        sid = str(meta["stageId"])
        if sid in self._profile_cache:
            return self._profile_cache[sid]

        level_id = str(meta.get("levelId") or "")
        if not level_id:
            raise ValueError(f"Stage '{sid}' has no levelId.")
        level_json = self._load_level_json(level_id)
        assert self._enemy_db is not None
        profile = parse_stage_from_level_json(
            meta, level_json, self._enemy_db, enemy_handbook=self._enemy_handbook
        )
        self._profile_cache[sid] = profile
        self._layout_cache[sid] = profile.to_map_layout()
        return profile

    def load_stage_layout(
        self,
        stage_id: str,
        *,
        level_id: str = "",
        code: str = "",
        name: str = "",
    ) -> StageMapLayout:
        """Fast layout-only loader (fetches only `level_*.json`, skips 16 MB enemy DB)."""
        if stage_id in self._layout_cache:
            return self._layout_cache[stage_id]
        if stage_id in self._profile_cache:
            lay = self._profile_cache[stage_id].to_map_layout()
            self._layout_cache[stage_id] = lay
            return lay

        if not level_id:
            self._ensure_stage_table()
            assert self._stage_table is not None
            meta = self._stage_table.get(stage_id) or {}
            level_id = str(meta.get("levelId") or "")
            code = code or str(meta.get("code") or stage_id)
            name = name or str(meta.get("name") or "")
        if not level_id:
            raise ValueError(f"Stage '{stage_id}' has no levelId.")

        level_json = self._load_level_json(level_id)
        layout = parse_stage_layout_from_level_json(
            {"stageId": stage_id, "code": code or stage_id, "name": name},
            level_json,
        )
        self._layout_cache[stage_id] = layout
        return layout
