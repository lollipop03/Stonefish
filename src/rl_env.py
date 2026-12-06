"""Sequential Arknights Tactical Deployment MDP & Offline Synthetic Stage Suite.

Supports BOTH:
  - Real pinned Arknights stages loaded via `StageRepository` (e.g. `0-1`, `1-7`, `2-7`, `3-1`, `CE-5`).
  - Built-in offline synthetic stages (`synth:corridor`, `synth:split`, `synth:armor`, `synth:air`,
    `synth:crossfire`, `synth:boss`) using real operators from `artifacts/operators.json` so RL
    training, benchmarking, and unit tests work with zero network calls.

All stage threat maps, enemy schedules, candidate loadout combat templates, and exact per-
`(unit, tile, dir)` projected range masks are precomputed ONCE per stage so each RL rollout step
runs purely on small contiguous NumPy arrays and calls either `fast_sim` (C++17) or `battle_sim` (Python).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch

from src.battle_sim import (
    BattleSimResult,
    SimRoute,
    SimRouteStep,
    SimSpawnEvent,
    StageBattleSchedule,
    extract_battle_schedule,
    simulate_stage_battle,
)
from src.config import ARTIFACTS_DIR
from src.danger_zone import StageDangerMap, compute_stage_danger_map, score_enemy_threat_weight
from src.fast_sim import FastSimOutcome, PackedAllyTemplate, PackedStageSim, pack_loadout_template
from src.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.placement import (
    DIR_ARROWS,
    TilePlacementHint,
    can_place_loadout_on_cell,
    classify_unit_role,
    route_passes_cell,
)
from src.ranges import get_loadout_range_offsets, project_range_to_grid
from src.rl_model import DIR_FEAT_DIM, ENEMY_DIM, META_DIM, NUM_DIRS, TILE_DIM, UNIT_DIM
from src.roster import UserRoster, compute_operator_spec_cost
from src.stage import (
    StageEnemyEntry,
    StageEnemySummary,
    StageProfile,
    StageRepository,
    StageRoutePreview,
    StageTileCell,
    StageTileSummary,
)

SimBackend = Literal["cpp", "python"]

SYNTH_STAGE_NAMES: tuple[str, ...] = (
    "synth:corridor",
    "synth:split",
    "synth:armor",
    "synth:air",
    "synth:crossfire",
    "synth:boss",
)


@dataclass(frozen=True)
class EpisodeOutcome:
    stage_code: str
    backend: str
    cleared: bool
    stars: int
    life_points_left: int
    max_life_points: int
    enemies_killed: int
    total_enemies: int
    leaked_count: int
    ally_deaths: int
    duration_sec: float
    damage_ratio: float
    num_deployed: int
    total_dp_cost: float
    reward: float
    placements: tuple[TilePlacementHint, ...]


# ------------------------------------------------------------------ Offline Synthetic Stage Builder
def _make_grid_stage(
    *,
    stage_id: str,
    code: str,
    name: str,
    layout_rows: Sequence[str],
    routes: dict[int, SimRoute],
    spawns: list[SimSpawnEvent],
    initial_cost: int = 18,
    max_cost: int = 99,
    cost_increase_time: float = 0.85,
    max_life_point: int = 3,
    character_limit: int = 6,
) -> tuple[StageProfile, StageBattleSchedule]:
    """Build a valid `StageProfile` + exact `StageBattleSchedule` from an ASCII map.

    Legend:
      `S` = spawn (walkable, unbuildable)
      `G` = goal / blue box (walkable, unbuildable)
      `.` = ground road (`MELEE`, walkable)
      `H` = high ground (`RANGED`, fly-only)
      `#` = wall (`NONE`, fly-only)
      `V` = hazard road (`MELEE`, walkable, `tile_volcano`)
    """
    rows = len(layout_rows)
    cols = len(layout_rows[0])
    grid: list[list[StageTileCell]] = []
    melee_cnt = ranged_cnt = spawn_cnt = goal_cnt = hazard_cnt = 0
    for r, row_str in enumerate(layout_rows):
        cells: list[StageTileCell] = []
        for c, ch in enumerate(row_str):
            if ch == "S":
                spawn_cnt += 1
                cells.append(StageTileCell(row=r, col=c, tile_key="tile_start", buildable_type="NONE", height_type="LOWLAND", passable_mask="ALL"))
            elif ch == "G":
                goal_cnt += 1
                cells.append(StageTileCell(row=r, col=c, tile_key="tile_end", buildable_type="NONE", height_type="LOWLAND", passable_mask="ALL"))
            elif ch == ".":
                melee_cnt += 1
                cells.append(StageTileCell(row=r, col=c, tile_key="tile_road", buildable_type="MELEE", height_type="LOWLAND", passable_mask="ALL"))
            elif ch == "V":
                melee_cnt += 1
                hazard_cnt += 1
                cells.append(StageTileCell(row=r, col=c, tile_key="tile_volcano", buildable_type="MELEE", height_type="LOWLAND", passable_mask="ALL"))
            elif ch == "H":
                ranged_cnt += 1
                cells.append(StageTileCell(row=r, col=c, tile_key="tile_wall", buildable_type="RANGED", height_type="HIGHLAND", passable_mask="FLY_ONLY"))
            else:
                cells.append(StageTileCell(row=r, col=c, tile_key="tile_forbidden", buildable_type="NONE", height_type="HIGHLAND", passable_mask="FLY_ONLY"))
        grid.append(cells)

    # Aggregate unique enemy entries by enemy_id
    by_id: dict[str, tuple[StageEnemyEntry, int]] = {}
    for sp in spawns:
        en = sp.enemy
        if en.enemy_id in by_id:
            prev, cnt = by_id[en.enemy_id]
            by_id[en.enemy_id] = (prev, cnt + 1)
        else:
            by_id[en.enemy_id] = (en, 1)
    entries = [en.model_copy(update={"count": cnt}) for en, cnt in by_id.values()]

    defs = [sp.enemy.defense for sp in spawns] or [0.0]
    ress = [sp.enemy.magic_resistance for sp in spawns] or [0.0]
    atks = [sp.enemy.atk for sp in spawns] or [0.0]
    hps = [sp.enemy.max_hp for sp in spawns] or [0.0]
    fly_routes = sum(1 for rt in routes.values() if rt.motion_mode == "FLY")

    previews = [
        StageRoutePreview(
            motion_mode=rt.motion_mode,
            points=[(int(round(st.col)), int(round(st.row))) for st in rt.steps],
        )
        for rt in routes.values()
    ]

    profile = StageProfile(
        stage_id=stage_id,
        code=code,
        name=name,
        level_id=f"synthetic/{stage_id}",
        danger_level="RL-Toy",
        character_limit=character_limit,
        max_life_point=max_life_point,
        initial_cost=initial_cost,
        max_cost=max_cost,
        cost_increase_time=cost_increase_time,
        route_count=len(routes),
        fly_route_count=fly_routes,
        tiles=StageTileSummary(
            rows=rows,
            cols=cols,
            total_tiles=rows * cols,
            melee_tiles=melee_cnt,
            ranged_tiles=ranged_cnt,
            hazard_tiles=hazard_cnt,
            spawn_tiles=spawn_cnt,
            goal_tiles=goal_cnt,
        ),
        enemies=StageEnemySummary(
            total_enemies=len(spawns),
            elite_count=sum(1 for sp in spawns if sp.enemy.level_type == "ELITE"),
            boss_count=sum(1 for sp in spawns if sp.enemy.level_type == "BOSS"),
            aerial_count=sum(1 for sp in spawns if sp.enemy.motion == "FLY"),
            ranged_enemy_count=sum(1 for sp in spawns if sp.enemy.apply_way in ("RANGED", "ALL")),
            stealth_count=sum(1 for sp in spawns if sp.enemy.is_stealth),
            arts_enemy_count=sum(1 for sp in spawns if sp.enemy.deals_arts),
            avg_def=float(np.mean(defs)),
            p90_def=float(np.percentile(defs, 90)),
            max_def=float(max(defs)),
            avg_res=float(np.mean(ress)),
            p90_res=float(np.percentile(ress, 90)),
            max_res=float(max(ress)),
            max_hp=float(max(hps)),
            total_hp=float(sum(hps)),
            p90_atk=float(np.percentile(atks, 90)),
            max_atk=float(max(atks)),
            peak_spawn_rate=float(len(spawns)) / max(10.0, max(sp.spawn_time for sp in spawns) + 1.0),
            early_rush_count=sum(1 for sp in spawns if sp.spawn_time <= 25.0),
            entries=entries,
        ),
        tile_grid=grid,
        routes_preview=previews,
    )
    return profile, StageBattleSchedule(routes=routes, spawns=sorted(spawns, key=lambda s: s.spawn_time))


def _route_pts(pts: Sequence[tuple[int, int]], motion: str = "WALK", wait_at: dict[int, float] | None = None) -> SimRoute:
    waits = wait_at or {}
    return SimRoute(
        motion_mode=motion,
        steps=tuple(SimRouteStep(col=float(c), row=float(r), wait_sec=waits.get(i, 0.0)) for i, (c, r) in enumerate(pts)),
    )


def build_synthetic_stage(name: str) -> tuple[StageProfile, StageBattleSchedule]:
    """Return one of the built-in offline tactical benchmark stages."""
    key = name.lower().strip()
    if key == "synth:corridor":
        slug = StageEnemyEntry(enemy_id="syn_slug", name="Originium Slug", max_hp=1800, atk=240, defense=60, move_speed=1.05, base_attack_time=1.8)
        hound = StageEnemyEntry(enemy_id="syn_hound", name="Rush Hound", max_hp=2200, atk=310, defense=80, move_speed=1.55, base_attack_time=1.4)
        soldier = StageEnemyEntry(enemy_id="syn_soldier", name="Soldier", max_hp=4200, atk=440, defense=260, move_speed=0.85, base_attack_time=2.1)
        layout = [
            "########",
            "#HHHHHH#",
            "S......G",
            "#HHHHHH#",
            "########",
        ]
        routes = {0: _route_pts([(0, 2), (7, 2)])}
        spawns = (
            [SimSpawnEvent(3.0 + i * 2.4, slug, 0) for i in range(6)]
            + [SimSpawnEvent(14.0 + i * 2.0, hound, 0) for i in range(5)]
            + [SimSpawnEvent(24.0 + i * 3.5, soldier, 0) for i in range(4)]
        )
        return _make_grid_stage(stage_id="synth_corridor", code="SYN-1", name="Corridor Rush", layout_rows=layout, routes=routes, spawns=spawns, character_limit=5, initial_cost=16)

    if key == "synth:split":
        grunt = StageEnemyEntry(enemy_id="syn_grunt", name="Raider", max_hp=3400, atk=390, defense=200, move_speed=0.95, base_attack_time=2.0)
        runner = StageEnemyEntry(enemy_id="syn_runner", name="Flank Hound", max_hp=2400, atk=320, defense=90, move_speed=1.45, base_attack_time=1.5)
        layout = [
            "#########",
            "S...H...G",
            "#HH...HH#",
            "S...H...G",
            "#########",
        ]
        routes = {
            0: _route_pts([(0, 1), (3, 1), (3, 2), (5, 2), (5, 1), (8, 1)]),
            1: _route_pts([(0, 3), (3, 3), (3, 2), (5, 2), (5, 3), (8, 3)]),
        }
        spawns = (
            [SimSpawnEvent(4.0 + i * 3.2, grunt, i % 2) for i in range(10)]
            + [SimSpawnEvent(18.0 + i * 2.6, runner, (i + 1) % 2) for i in range(6)]
        )
        return _make_grid_stage(stage_id="synth_split", code="SYN-2", name="Split Lanes", layout_rows=layout, routes=routes, spawns=spawns, character_limit=5, initial_cost=18)

    if key == "synth:armor":
        shield = StageEnemyEntry(enemy_id="syn_shield", name="Heavy Defender", level_type="ELITE", max_hp=9500, atk=620, defense=1150, magic_resistance=10, move_speed=0.58, base_attack_time=2.6, block_cost=2)
        guard = StageEnemyEntry(enemy_id="syn_guard", name="Vanguard Trooper", max_hp=3800, atk=410, defense=350, move_speed=0.9, base_attack_time=2.0)
        layout = [
            "########",
            "#HH##HH#",
            "S..HH..G",
            "#......#",
            "#HHHHHH#",
        ]
        routes = {0: _route_pts([(0, 2), (2, 2), (2, 3), (5, 3), (5, 2), (7, 2)], wait_at={2: 1.5, 3: 1.5})}
        spawns = (
            [SimSpawnEvent(4.0 + i * 3.5, guard, 0) for i in range(6)]
            + [SimSpawnEvent(15.0 + i * 6.5, shield, 0) for i in range(4)]
        )
        return _make_grid_stage(stage_id="synth_armor", code="SYN-3", name="Heavy Armor Line", layout_rows=layout, routes=routes, spawns=spawns, character_limit=5, initial_cost=20)

    if key == "synth:air":
        drone = StageEnemyEntry(enemy_id="syn_drone", name="Assault Drone", motion="FLY", max_hp=3200, atk=280, defense=150, magic_resistance=25, move_speed=1.1, base_attack_time=2.2, apply_way="RANGED", range_radius=1.8)
        heavy_drone = StageEnemyEntry(enemy_id="syn_hdrone", name="Heavy Flyer", level_type="ELITE", motion="FLY", max_hp=6800, atk=360, defense=320, magic_resistance=35, move_speed=0.72, base_attack_time=2.5)
        foot = StageEnemyEntry(enemy_id="syn_foot", name="Scout", max_hp=2600, atk=300, defense=140, move_speed=1.0, base_attack_time=1.9)
        layout = [
            "#########",
            "SHHHHHHHG",
            "#H.....H#",
            "S.......G",
            "#########",
        ]
        routes = {
            0: _route_pts([(0, 1), (8, 1)], motion="FLY"),
            1: _route_pts([(0, 3), (8, 3)], motion="WALK"),
        }
        spawns = (
            [SimSpawnEvent(4.0 + i * 3.0, drone, 0) for i in range(7)]
            + [SimSpawnEvent(5.5 + i * 3.6, foot, 1) for i in range(6)]
            + [SimSpawnEvent(22.0 + i * 6.0, heavy_drone, 0) for i in range(3)]
        )
        return _make_grid_stage(stage_id="synth_air", code="SYN-4", name="Drone Raid", layout_rows=layout, routes=routes, spawns=spawns, character_limit=6, initial_cost=20)

    if key == "synth:crossfire":
        caster = StageEnemyEntry(enemy_id="syn_caster", name="Arts Sniper", level_type="ELITE", apply_way="RANGED", deals_arts=True, max_hp=4800, atk=460, defense=180, magic_resistance=45, move_speed=0.7, base_attack_time=2.8, range_radius=2.3)
        bruiser = StageEnemyEntry(enemy_id="syn_bruiser", name="Butcher", max_hp=6400, atk=590, defense=420, move_speed=0.72, base_attack_time=2.3)
        layout = [
            "#########",
            "#HHHHHHH#",
            "S..V.V..G",
            "#H.....H#",
            "#HHHHHHH#",
        ]
        routes = {0: _route_pts([(0, 2), (8, 2)], wait_at={0: 0.5})}
        spawns = (
            [SimSpawnEvent(4.0 + i * 4.2, bruiser, 0) for i in range(5)]
            + [SimSpawnEvent(8.0 + i * 5.0, caster, 0) for i in range(5)]
        )
        return _make_grid_stage(stage_id="synth_crossfire", code="SYN-5", name="Ranged Crossfire", layout_rows=layout, routes=routes, spawns=spawns, character_limit=6, initial_cost=22)

    if key == "synth:boss":
        escort = StageEnemyEntry(enemy_id="syn_escort", name="Elite Guard", level_type="ELITE", max_hp=5500, atk=500, defense=450, magic_resistance=20, move_speed=0.82, base_attack_time=2.1)
        drone = StageEnemyEntry(enemy_id="syn_bd", name="Spotter Drone", motion="FLY", max_hp=3100, atk=220, defense=150, move_speed=1.0, base_attack_time=2.4)
        boss = StageEnemyEntry(enemy_id="syn_boss", name="Iron Warden", level_type="BOSS", max_hp=18000, atk=880, defense=720, magic_resistance=35, move_speed=0.45, base_attack_time=2.8, block_cost=2, life_point_reduce=2, has_phase_revive=True, phase_revive_duration=3.0)
        layout = [
            "#########",
            "#HHHHHHH#",
            "S.......G",
            "#H..H..H#",
            "S.......G",
        ]
        routes = {
            0: _route_pts([(0, 2), (4, 2), (8, 2)], wait_at={1: 4.0}),
            1: _route_pts([(0, 4), (4, 4), (4, 2), (8, 2)]),
            2: _route_pts([(0, 2), (8, 2)], motion="FLY"),
        }
        spawns = (
            [SimSpawnEvent(4.0 + i * 4.5, escort, i % 2) for i in range(6)]
            + [SimSpawnEvent(10.0 + i * 5.0, drone, 2) for i in range(4)]
            + [SimSpawnEvent(24.0, boss, 0)]
        )
        return _make_grid_stage(stage_id="synth_boss", code="SYN-6", name="Boss Bastion", layout_rows=layout, routes=routes, spawns=spawns, character_limit=6, initial_cost=24)

    raise ValueError(f"Unknown synthetic stage '{name}'. Choose from {SYNTH_STAGE_NAMES}.")


# ------------------------------------------------------------------ Candidate Pool Selection
def select_diverse_loadout_pool(
    loadouts: Sequence[OperatorLoadout],
    *,
    pool_size: int = 12,
    max_per_role: int = 3,
    roster: UserRoster | None = None,
    seed: int = 0,
) -> list[OperatorLoadout]:
    """Select a balanced, role-diverse subset of operators (one top loadout per operator)."""
    role_order = ("vanguard", "defender", "healer", "sniper", "caster", "guard")
    best_per_char: dict[str, OperatorLoadout] = {}
    for lo in loadouts:
        cid = lo.operator.char_id
        if roster is not None and not roster.is_available(cid):
            continue
        score = float(lo.cycle.combined_cycle_dps) + 0.12 * float(lo.operator.effective_hp) + 80.0 * float(lo.operator.rarity)
        prev = best_per_char.get(cid)
        if prev is None:
            best_per_char[cid] = lo
        else:
            prev_score = float(prev.cycle.combined_cycle_dps) + 0.12 * float(prev.operator.effective_hp) + 80.0 * float(prev.operator.rarity)
            if score > prev_score:
                best_per_char[cid] = lo

    buckets: dict[str, list[OperatorLoadout]] = {r: [] for r in role_order}
    for lo in best_per_char.values():
        r = classify_unit_role(lo)
        if r not in buckets:
            r = "guard"
        buckets[r].append(lo)

    for r, items in buckets.items():
        if r == "healer":
            items.sort(key=lambda x: (x.cycle.active.single_target_dps, x.operator.rarity), reverse=True)
        elif r == "defender":
            items.sort(key=lambda x: (x.operator.effective_hp + 2.5 * x.operator.effective_def, x.operator.block_cnt), reverse=True)
        elif r == "vanguard":
            items.sort(key=lambda x: (x.features.get("cap_dp_gen", 0.0), -x.operator.cost, x.cycle.combined_cycle_dps), reverse=True)
        else:
            items.sort(key=lambda x: (x.cycle.combined_cycle_dps, x.operator.rarity), reverse=True)

    # Pick stratified across rarities/tiers (using seed offset for diversity if requested)
    chosen: list[OperatorLoadout] = []
    seen_ids: set[str] = set()
    rng = np.random.default_rng(seed)
    for rnd in range(max_per_role):
        for r in role_order:
            if len(chosen) >= pool_size:
                break
            cands = buckets[r]
            if not cands:
                continue
            # Prefer strong canonical reps in deterministic order when seed == 0
            if seed == 0:
                idx = min(rnd * 2, len(cands) - 1)
                pick = cands[idx]
                for item in cands[idx:] + cands[:idx]:
                    if item.operator.char_id not in seen_ids:
                        pick = item
                        break
            else:
                top_k = cands[: max(6, min(len(cands), 24))]
                avail = [item for item in top_k if item.operator.char_id not in seen_ids]
                if not avail:
                    continue
                pick = avail[int(rng.integers(0, len(avail)))]
            if pick.operator.char_id not in seen_ids:
                seen_ids.add(pick.operator.char_id)
                chosen.append(pick)
        if len(chosen) >= pool_size:
            break

    return chosen[:pool_size]


# ------------------------------------------------------------------ Precomputed Stage Context
class PreparedStage:
    """All static tensors, exact range grids, and packed simulator buffers for one stage."""

    def __init__(
        self,
        stage: StageProfile,
        pool: Sequence[OperatorLoadout],
        *,
        schedule: StageBattleSchedule | None = None,
        level_json: dict[str, Any] | None = None,
        roster: UserRoster | None = None,
        max_tiles: int = 40,
        max_enemies: int = 12,
        dt: float = 0.25,
    ) -> None:
        self.stage = stage
        self.level_json = level_json
        self.roster = roster
        self.pool = list(pool)
        self.rows = max(1, int(stage.tiles.rows))
        self.cols = max(1, int(stage.tiles.cols))
        self.grid_size = self.rows * self.cols

        self.schedule = schedule if schedule is not None else extract_battle_schedule(stage, level_json)
        self.danger_map: StageDangerMap = compute_stage_danger_map(stage, level_json)
        self.enemy_threat_cache: dict[str, float] = {
            en.enemy_id: score_enemy_threat_weight(en) for en in stage.enemies.entries
        }
        self.packed_sim = PackedStageSim(stage, schedule=self.schedule, level_json=level_json, dt=dt)

        self.threat_flat = self.danger_map.enemy_threat.astype(np.float32).reshape(-1)
        self.exposure_flat = self.danger_map.tile_exposure.astype(np.float32).reshape(-1)
        self.total_threat = float(np.maximum(self.threat_flat.sum(), 1e-4))

        # Route passes per cell
        self.route_flat = np.zeros(self.grid_size, dtype=np.float32)
        ground_flat = np.zeros(self.grid_size, dtype=np.float32)
        fly_flat = np.zeros(self.grid_size, dtype=np.float32)
        spawn_pts: list[tuple[int, int]] = []
        goal_pts: list[tuple[int, int]] = []
        for r in range(self.rows):
            for c in range(self.cols):
                tk = stage.tile_grid[r][c].tile_key
                if tk == "tile_start":
                    spawn_pts.append((r, c))
                elif tk == "tile_end":
                    goal_pts.append((r, c))
        for rt in stage.routes_preview:
            for r in range(self.rows):
                for c in range(self.cols):
                    if route_passes_cell(rt, c, r):
                        idx = r * self.cols + c
                        self.route_flat[idx] += 1.0
                        if rt.motion_mode == "FLY":
                            fly_flat[idx] = 1.0
                        else:
                            ground_flat[idx] = 1.0
        self.route_binary = (self.route_flat > 0.0).astype(np.float32)

        # Gather all deployable tiles and keep up to `max_tiles` prioritized by danger + route proximity
        raw_tiles: list[tuple[float, StageTileCell]] = []
        for r in range(self.rows):
            for c in range(self.cols):
                cell = stage.tile_grid[r][c]
                if cell.buildable_type == "NONE":
                    continue
                idx = r * self.cols + c
                # Local 3x3 threat neighborhood scores high-ground tiles overlooking chokepoints
                r0, r1 = max(0, r - 1), min(self.rows, r + 2)
                c0, c1 = max(0, c - 1), min(self.cols, c + 2)
                nb_threat = float(self.danger_map.enemy_threat[r0:r1, c0:c1].max())
                prio = float(self.threat_flat[idx]) * 2.0 + nb_threat + 0.5 * float(self.route_binary[idx])
                raw_tiles.append((prio, cell))
        raw_tiles.sort(key=lambda x: (-x[0], x[1].row, x[1].col))
        self.tiles: list[StageTileCell] = [c for _, c in raw_tiles[:max_tiles]]
        self.num_tiles = len(self.tiles)
        self.tile_flat_idx = np.array([t.row * self.cols + t.col for t in self.tiles], dtype=np.int32)

        # Static tile feature matrix (Nt, TILE_DIM): last 3 cols are dynamic (occupied, dmg_cov, heal_cov)
        diag = max(1.0, math.hypot(self.rows, self.cols))
        self.base_tile_feats = np.zeros((self.num_tiles, TILE_DIM), dtype=np.float32)
        for i, cell in enumerate(self.tiles):
            r, c = cell.row, cell.col
            idx = r * self.cols + c
            d_goal = min((math.hypot(r - gr, c - gc) for gr, gc in goal_pts), default=diag) / diag
            d_spawn = min((math.hypot(r - sr, c - sc) for sr, sc in spawn_pts), default=diag) / diag
            r0, r1 = max(0, r - 1), min(self.rows, r + 2)
            c0, c1 = max(0, c - 1), min(self.cols, c + 2)
            nb_threat = float(self.danger_map.enemy_threat[r0:r1, c0:c1].mean())
            is_hazard = 1.0 if cell.tile_key in ("tile_volcano", "tile_toxic", "tile_corrosion") else 0.0
            self.base_tile_feats[i] = np.array(
                [
                    r / max(1.0, self.rows - 1.0),
                    c / max(1.0, self.cols - 1.0),
                    1.0 if cell.buildable_type in ("MELEE", "ALL") else 0.0,
                    1.0 if cell.buildable_type in ("RANGED", "ALL") else 0.0,
                    min(1.0, self.route_flat[idx] / 3.0),
                    ground_flat[idx],
                    fly_flat[idx],
                    self.threat_flat[idx],
                    self.exposure_flat[idx],
                    nb_threat,
                    d_goal,
                    d_spawn,
                    is_hazard,
                    0.0,  # placeholder replaced with dynamic state below
                ],
                dtype=np.float32,
            )

        # Candidate unit templates + static features (Nu, UNIT_DIM)
        self.num_units = len(self.pool)
        self.templates: list[PackedAllyTemplate] = [pack_loadout_template(lo, roster=roster) for lo in self.pool]
        self.spec_costs = np.array(
            [compute_operator_spec_cost(lo.operator, lo.operator.max_phase, lo.operator.max_level) for lo in self.pool],
            dtype=np.float32,
        )
        self.is_healer = np.array([tpl.is_heal == 1 or tpl.skill_is_heal == 1 for tpl in self.templates], dtype=bool)
        self.base_unit_feats = np.zeros((self.num_units, UNIT_DIM), dtype=np.float32)
        for u, (lo, tpl) in enumerate(zip(self.pool, self.templates)):
            op = lo.operator
            f = lo.features
            cyc = lo.cycle
            self.base_unit_feats[u] = np.array(
                [
                    tpl.cost / 35.0,
                    math.log1p(tpl.max_hp) / 9.0,
                    math.log1p(tpl.base_atk) / 8.0,
                    tpl.defense / 1000.0,
                    tpl.res / 100.0,
                    tpl.block_cnt / 4.0,
                    1.0 / max(0.3, tpl.base_interval),
                    1.0 if f.get("is_ranged", 0.0) >= 0.5 else 0.0,
                    float(tpl.can_hit_air),
                    float(tpl.air_priority),
                    1.0 if tpl.base_dmg_type == 1 or tpl.skill_dmg_type == 1 else 0.0,
                    1.0 if tpl.base_dmg_type == 2 or tpl.skill_dmg_type == 2 else 0.0,
                    float(self.is_healer[u]),
                    math.log1p(max(0.0, cyc.cycle_single_dps)) / 8.5,
                    math.log1p(max(0.0, cyc.cycle_multi_dps)) / 9.0,
                    min(1.0, tpl.skill_dp_gain / 20.0),
                    min(1.0, float(tpl.skill_targets) / 5.0),
                    min(1.0, float(f.get("active_range_tiles", 6.0)) / 18.0),
                    0.0,  # dynamic: is_deployed
                    0.0,  # dynamic: deployed row_norm
                    0.0,  # dynamic: deployed col_norm
                    0.0,  # dynamic: deployed dir / 3
                ],
                dtype=np.float32,
            )

        # Legal `(unit, tile)` matrix (Nu, Nt)
        self.unit_tile_legal = np.zeros((self.num_units, self.num_tiles), dtype=bool)
        for u, lo in enumerate(self.pool):
            for t_i, cell in enumerate(self.tiles):
                ok, _ = can_place_loadout_on_cell(lo, cell)
                self.unit_tile_legal[u, t_i] = ok

        # Precompute exact projected base/skill flat cell lists & static dir coverage `(Nu, Nt, 4)`
        self.base_range_flat: list[list[list[list[int]]]] = []
        self.skill_range_flat: list[list[list[list[int]]]] = []
        self.base_range_rc: list[list[list[tuple[tuple[int, int], ...]]]] = []
        self.skill_range_rc: list[list[list[tuple[tuple[int, int], ...]]]] = []
        self.static_dir_danger = np.zeros((self.num_units, self.num_tiles, NUM_DIRS), dtype=np.float32)
        self.static_dir_route = np.zeros((self.num_units, self.num_tiles, NUM_DIRS), dtype=np.float32)

        for u, lo in enumerate(self.pool):
            base_offs, skill_offs, _, _ = get_loadout_range_offsets(lo, phase=lo.operator.max_phase)
            same_range = set(base_offs) == set(skill_offs)
            u_bf: list[list[list[int]]] = []
            u_sf: list[list[list[int]]] = []
            u_brc: list[list[tuple[tuple[int, int], ...]]] = []
            u_src: list[list[tuple[tuple[int, int], ...]]] = []
            for t_i, cell in enumerate(self.tiles):
                t_bf: list[list[int]] = []
                t_sf: list[list[int]] = []
                t_brc: list[tuple[tuple[int, int], ...]] = []
                t_src: list[tuple[tuple[int, int], ...]] = []
                if self.unit_tile_legal[u, t_i]:
                    for d in range(NUM_DIRS):
                        bc = tuple(project_range_to_grid(cell.row, cell.col, d, base_offs, self.rows, self.cols))
                        sc = bc if same_range else tuple(project_range_to_grid(cell.row, cell.col, d, skill_offs, self.rows, self.cols))
                        bf = [r * self.cols + c for r, c in bc]
                        sf = bf if same_range else [r * self.cols + c for r, c in sc]
                        t_bf.append(bf)
                        t_sf.append(sf)
                        t_brc.append(bc)
                        t_src.append(sc)
                        if bf:
                            idx_arr = np.asarray(bf, dtype=np.int32)
                            self.static_dir_danger[u, t_i, d] = float(self.threat_flat[idx_arr].sum()) / self.total_threat
                            self.static_dir_route[u, t_i, d] = min(1.0, float(self.route_binary[idx_arr].sum()) / 6.0)
                else:
                    for _ in range(NUM_DIRS):
                        t_bf.append([])
                        t_sf.append([])
                        t_brc.append(())
                        t_src.append(())
                u_bf.append(t_bf)
                u_sf.append(t_sf)
                u_brc.append(t_brc)
                u_src.append(t_src)
            self.base_range_flat.append(u_bf)
            self.skill_range_flat.append(u_sf)
            self.base_range_rc.append(u_brc)
            self.skill_range_rc.append(u_src)

        # Enemy summary tokens (Ne, ENEMY_DIM), sorted by count * threat
        sorted_en = sorted(
            stage.enemies.entries,
            key=lambda e: -max(1, e.count) * self.enemy_threat_cache.get(e.enemy_id, 1.0),
        )[:max_enemies]
        self.num_enemies = max(1, len(sorted_en))
        self.enemy_feats = np.zeros((self.num_enemies, ENEMY_DIM), dtype=np.float32)
        self.enemy_valid = np.zeros((self.num_enemies,), dtype=bool)
        for i, en in enumerate(sorted_en):
            self.enemy_valid[i] = True
            self.enemy_feats[i] = np.array(
                [
                    math.log1p(en.count) / 4.5,
                    math.log1p(en.max_hp) / 10.5,
                    math.log1p(en.atk) / 8.0,
                    en.defense / 1500.0,
                    en.magic_resistance / 100.0,
                    min(2.0, en.move_speed) / 2.0,
                    1.0 if en.motion == "FLY" else 0.0,
                    1.0 if en.level_type == "BOSS" else 0.0,
                    1.0 if en.level_type == "ELITE" else 0.0,
                    1.0 if en.apply_way in ("RANGED", "ALL") else 0.0,
                    1.0 if en.is_stealth else 0.0,
                    min(1.0, self.enemy_threat_cache.get(en.enemy_id, 1.0) / 10.0),
                ],
                dtype=np.float32,
            )

        # Static global stage descriptor prefix
        es = stage.enemies
        tot_e = max(1.0, float(es.total_enemies))
        self.stage_meta_static = np.array(
            [
                stage.initial_cost / 40.0,
                stage.max_cost / 99.0,
                1.0 / max(0.2, stage.cost_increase_time),
                stage.max_life_point / 10.0,
                stage.character_limit / 10.0,
                math.log1p(tot_e) / 5.0,
                es.aerial_count / tot_e,
                1.0 if es.boss_count > 0 else 0.0,
                es.elite_count / tot_e,
                es.ranged_enemy_count / tot_e,
                es.p90_def / 1500.0,
                es.p90_res / 100.0,
            ],
            dtype=np.float32,
        )


# ------------------------------------------------------------------ Sequential MDP Environment
def compute_rl_reward(
    *,
    cleared: bool,
    stars: int,
    enemies_killed: int,
    total_enemies: int,
    leaked_count: int,
    max_life_points: int,
    ally_deaths: int,
    damage_ratio: float,
    num_deployed: int,
    max_deploy: int,
    duration_sec: float,
    last_spawn_time: float,
) -> float:
    """Smooth, balanced reward aligning PPO with 3★ clears, kill progress, and min-spec parsimony."""
    tot = max(1, total_enemies)
    lp = max(1, max_life_points)
    kill_frac = enemies_killed / tot
    leak_frac = min(2.0, leaked_count / lp)

    star_bonus = {0: 0.0, 1: 0.6, 2: 1.4, 3: 2.4}.get(stars, 0.0)
    reward = (
        1.2 * kill_frac
        + 0.6 * float(np.clip(damage_ratio, 0.0, 1.0))
        + star_bonus
        - 0.75 * leak_frac
        - 0.14 * ally_deaths
    )
    if cleared:
        # Reward compact squads & quick clears once the stage is actually beaten
        saved_slots = max(0, max_deploy - num_deployed) / max(1, max_deploy)
        reward += 0.45 * saved_slots
        overtime = max(0.0, duration_sec - last_spawn_time)
        reward += 0.15 * max(0.0, 1.0 - overtime / 60.0)
    elif num_deployed == 0:
        reward -= 0.5
    return float(reward)


class TacticalDeploymentEnv:
    """Autoregressive sequential placement MDP backed by `fast_sim` (C++) or `battle_sim` (Python)."""

    def __init__(
        self,
        stages: Sequence[PreparedStage],
        *,
        backend: SimBackend = "cpp",
        max_deploy: int | None = None,
        step_shaping: float = 0.25,
        allow_empty_stop: bool = False,
    ) -> None:
        if not stages:
            raise ValueError("TacticalDeploymentEnv requires at least one PreparedStage.")
        self.stages = list(stages)
        self.backend: SimBackend = backend
        self.max_deploy_cap = max_deploy
        self.step_shaping = float(step_shaping)
        self.allow_empty_stop = allow_empty_stop

        # Fixed padded dimensions across all loaded stages for fast batching in PPO
        self.max_tiles = max(s.num_tiles for s in self.stages)
        self.max_units = max(s.num_units for s in self.stages)
        self.max_enemies = max(s.num_enemies for s in self.stages)

        # Active episode state
        self._cur: PreparedStage = self.stages[0]
        self._max_deploy = 1
        self._tile_occupied = np.zeros(self.max_tiles, dtype=bool)
        self._unit_used = np.zeros(self.max_units, dtype=bool)
        self._dmg_cov = np.zeros(1, dtype=np.float32)
        self._heal_cov = np.zeros(1, dtype=np.float32)
        self._ally_cells = np.zeros(1, dtype=np.float32)
        self._chosen: list[tuple[int, int, int]] = []  # (unit_idx, tile_idx, dir_idx)
        self._done = False
        self._unit_feats_buf = np.zeros((self.max_units, UNIT_DIM), dtype=np.float32)
        self._tile_feats_buf = np.zeros((self.max_tiles, TILE_DIM), dtype=np.float32)

    @property
    def current_stage(self) -> PreparedStage:
        return self._cur

    def reset(self, stage_idx: int = 0) -> dict[str, torch.Tensor]:
        self._cur = self.stages[stage_idx % len(self.stages)]
        limit = int(self._cur.stage.character_limit)
        if self.max_deploy_cap is not None:
            limit = min(limit, self.max_deploy_cap)
        self._max_deploy = max(1, min(limit, self._cur.num_units, self._cur.num_tiles))

        self._tile_occupied = np.zeros(self._cur.num_tiles, dtype=bool)
        self._unit_used = np.zeros(self._cur.num_units, dtype=bool)
        self._dmg_cov = np.zeros(self._cur.grid_size, dtype=np.float32)
        self._heal_cov = np.zeros(self._cur.grid_size, dtype=np.float32)
        self._ally_cells = np.zeros(self._cur.grid_size, dtype=np.float32)
        self._chosen = []
        self._done = False
        return self.observe()

    def dir_features(self, u_idx: int, t_idx: int) -> torch.Tensor:
        """Compute exact 4-direction tactical coverage features `(4, 4)` for `(unit, tile)`."""
        cur = self._cur
        out = np.zeros((NUM_DIRS, DIR_FEAT_DIM), dtype=np.float32)
        if not (0 <= u_idx < cur.num_units and 0 <= t_idx < cur.num_tiles):
            return torch.from_numpy(out)
        is_heal = bool(cur.is_healer[u_idx])
        for d in range(NUM_DIRS):
            bf = cur.base_range_flat[u_idx][t_idx][d]
            out[d, 0] = cur.static_dir_danger[u_idx, t_idx, d]
            out[d, 2] = cur.static_dir_route[u_idx, t_idx, d]
            if bf:
                idx = np.asarray(bf, dtype=np.int32)
                if is_heal:
                    ally_cnt = float(self._ally_cells[idx].sum())
                    out[d, 3] = min(1.0, ally_cnt / 3.0)
                    uncovered_allies = float((self._ally_cells[idx] * (self._heal_cov[idx] < 0.5)).sum())
                    out[d, 1] = min(1.0, uncovered_allies / 3.0)
                else:
                    uncovered = np.maximum(0.0, 1.0 - 0.5 * self._dmg_cov[idx])
                    out[d, 1] = float((cur.threat_flat[idx] * uncovered).sum()) / cur.total_threat
                    out[d, 3] = min(1.0, float(self._ally_cells[idx].sum()) / 4.0)
        return torch.from_numpy(out)

    def observe(self) -> dict[str, torch.Tensor]:
        cur = self._cur
        nt, nu, ne = cur.num_tiles, cur.num_units, cur.num_enemies

        tiles = np.zeros((self.max_tiles, TILE_DIM), dtype=np.float32)
        tile_valid = np.zeros((self.max_tiles,), dtype=bool)
        if nt > 0:
            tiles[:nt] = cur.base_tile_feats
            # Encode occupancy & active damage coverage in column 13
            cov_at_tile = np.clip(self._dmg_cov[cur.tile_flat_idx] / 3.0, 0.0, 1.0)
            tiles[:nt, 13] = np.where(self._tile_occupied, -1.0, cov_at_tile)
            tile_valid[:nt] = True

        units = np.zeros((self.max_units, UNIT_DIM), dtype=np.float32)
        unit_valid = np.zeros((self.max_units,), dtype=bool)
        if nu > 0:
            units[:nu] = cur.base_unit_feats
            for u_i, t_i, d_i in self._chosen:
                cell = cur.tiles[t_i]
                units[u_i, 18] = 1.0
                units[u_i, 19] = cell.row / max(1.0, cur.rows - 1.0)
                units[u_i, 20] = cell.col / max(1.0, cur.cols - 1.0)
                units[u_i, 21] = d_i / 3.0
            unit_valid[:nu] = True

        enemies = np.zeros((self.max_enemies, ENEMY_DIM), dtype=np.float32)
        enemy_valid = np.zeros((self.max_enemies,), dtype=bool)
        enemies[:ne] = cur.enemy_feats
        enemy_valid[:ne] = cur.enemy_valid

        # Exact legal action masks
        tile_action_mask = np.zeros((self.max_units, self.max_tiles), dtype=bool)
        free_tiles = ~self._tile_occupied
        for u_i in range(nu):
            if not self._unit_used[u_i]:
                tile_action_mask[u_i, :nt] = cur.unit_tile_legal[u_i] & free_tiles

        unit_action_mask = np.zeros((self.max_units + 1,), dtype=bool)
        unit_action_mask[:nu] = tile_action_mask[:nu].any(axis=1)
        can_stop = self.allow_empty_stop or len(self._chosen) > 0 or not bool(unit_action_mask[:nu].any())
        unit_action_mask[self.max_units] = can_stop

        cov_frac = float((cur.threat_flat * (self._dmg_cov > 0.0)).sum()) / cur.total_threat
        meta = np.zeros((META_DIM,), dtype=np.float32)
        meta[:12] = cur.stage_meta_static
        meta[12] = len(self._chosen) / max(1.0, float(self._max_deploy))
        meta[13] = cov_frac

        return {
            "meta": torch.from_numpy(meta),
            "tiles": torch.from_numpy(tiles),
            "tile_valid": torch.from_numpy(tile_valid),
            "units": torch.from_numpy(units),
            "unit_valid": torch.from_numpy(unit_valid),
            "enemies": torch.from_numpy(enemies),
            "enemy_valid": torch.from_numpy(enemy_valid),
            "unit_action_mask": torch.from_numpy(unit_action_mask),
            "tile_action_mask": torch.from_numpy(tile_action_mask),
        }

    def build_hints(self) -> tuple[TilePlacementHint, ...]:
        cur = self._cur
        hints: list[TilePlacementHint] = []
        for u_i, t_i, d_i in self._chosen:
            cell = cur.tiles[t_i]
            lo = cur.pool[u_i]
            hints.append(
                TilePlacementHint(
                    row=cell.row,
                    col=cell.col,
                    direction=d_i,
                    loadout=lo,
                    role_tag=classify_unit_role(lo),
                    reason="rl-transformer",
                    base_range_cells=cur.base_range_rc[u_i][t_i][d_i],
                    skill_range_cells=cur.skill_range_rc[u_i][t_i][d_i],
                )
            )
        return tuple(hints)

    def evaluate_current(self, backend: SimBackend | None = None) -> EpisodeOutcome:
        cur = self._cur
        be = backend or self.backend
        hints = self.build_hints()
        total_dp_cost = sum(float(cur.templates[u_i].cost) for u_i, _, _ in self._chosen)

        if be == "cpp":
            packed = [
                (
                    cur.tiles[t_i].row,
                    cur.tiles[t_i].col,
                    cur.templates[u_i],
                    cur.base_range_flat[u_i][t_i][d_i],
                    cur.skill_range_flat[u_i][t_i][d_i],
                )
                for u_i, t_i, d_i in self._chosen
            ]
            res: FastSimOutcome = cur.packed_sim.run_packed(packed)
            rew = compute_rl_reward(
                cleared=res.cleared,
                stars=res.stars,
                enemies_killed=res.enemies_killed,
                total_enemies=res.total_enemies,
                leaked_count=res.leaked_count,
                max_life_points=res.max_life_points,
                ally_deaths=res.ally_deaths,
                damage_ratio=res.damage_ratio,
                num_deployed=len(self._chosen),
                max_deploy=self._max_deploy,
                duration_sec=res.duration_sec,
                last_spawn_time=cur.packed_sim.last_spawn_time,
            )
            return EpisodeOutcome(
                stage_code=cur.stage.code,
                backend="cpp",
                cleared=res.cleared,
                stars=res.stars,
                life_points_left=res.life_points_left,
                max_life_points=res.max_life_points,
                enemies_killed=res.enemies_killed,
                total_enemies=res.total_enemies,
                leaked_count=res.leaked_count,
                ally_deaths=res.ally_deaths,
                duration_sec=res.duration_sec,
                damage_ratio=res.damage_ratio,
                num_deployed=len(self._chosen),
                total_dp_cost=total_dp_cost,
                reward=rew,
                placements=hints,
            )

        py_res: BattleSimResult = simulate_stage_battle(
            cur.stage,
            hints,
            level_json=cur.level_json,
            roster=cur.roster,
            respect_input_order=True,
            dt=cur.packed_sim.dt,
            snapshot_interval=1e9,
            _schedule=cur.schedule,
            _danger_map=cur.danger_map,
            _enemy_threat_cache=cur.enemy_threat_cache,
        )
        kill_ratio = py_res.enemies_killed / max(1, py_res.total_enemies)
        rew = compute_rl_reward(
            cleared=py_res.cleared,
            stars=py_res.stars,
            enemies_killed=py_res.enemies_killed,
            total_enemies=py_res.total_enemies,
            leaked_count=py_res.leaked_count,
            max_life_points=py_res.max_life_points,
            ally_deaths=py_res.ally_deaths,
            damage_ratio=kill_ratio,
            num_deployed=len(self._chosen),
            max_deploy=self._max_deploy,
            duration_sec=py_res.duration_sec,
            last_spawn_time=cur.packed_sim.last_spawn_time,
        )
        return EpisodeOutcome(
            stage_code=cur.stage.code,
            backend="python",
            cleared=py_res.cleared,
            stars=py_res.stars,
            life_points_left=py_res.life_points_left,
            max_life_points=py_res.max_life_points,
            enemies_killed=py_res.enemies_killed,
            total_enemies=py_res.total_enemies,
            leaked_count=py_res.leaked_count,
            ally_deaths=py_res.ally_deaths,
            duration_sec=py_res.duration_sec,
            damage_ratio=kill_ratio,
            num_deployed=len(self._chosen),
            total_dp_cost=total_dp_cost,
            reward=rew,
            placements=hints,
        )

    def step(
        self, u_idx: int, t_idx: int, d_idx: int
    ) -> tuple[dict[str, torch.Tensor], float, bool, EpisodeOutcome | None]:
        if self._done:
            raise RuntimeError("Episode already ended; call reset().")
        cur = self._cur
        if u_idx == self.max_units:
            self._done = True
            outcome = self.evaluate_current()
            return self.observe(), outcome.reward, True, outcome

        if not (0 <= u_idx < cur.num_units) or self._unit_used[u_idx]:
            raise ValueError(f"Illegal unit index: {u_idx}")
        if not (0 <= t_idx < cur.num_tiles) or self._tile_occupied[t_idx] or not cur.unit_tile_legal[u_idx, t_idx]:
            raise ValueError(f"Illegal tile index {t_idx} for unit {u_idx}")
        d_idx = int(d_idx) % NUM_DIRS

        # Compute incremental spatial coverage shaping reward before applying placement
        shaping = 0.0
        bf = cur.base_range_flat[u_idx][t_idx][d_idx]
        if self.step_shaping > 0.0 and bf:
            idx = np.asarray(bf, dtype=np.int32)
            if cur.is_healer[u_idx]:
                newly_healed = float((self._ally_cells[idx] * (self._heal_cov[idx] < 0.5)).sum())
                shaping = self.step_shaping * 0.25 * min(1.0, newly_healed / 2.0)
            else:
                prev_cov = float((cur.threat_flat * np.minimum(1.0, self._dmg_cov)).sum())
                new_cov_arr = self._dmg_cov[idx] + 1.0
                delta = float((cur.threat_flat[idx] * (np.minimum(1.0, new_cov_arr) - np.minimum(1.0, self._dmg_cov[idx]))).sum())
                _ = prev_cov
                shaping = self.step_shaping * (delta / cur.total_threat)

        self._unit_used[u_idx] = True
        self._tile_occupied[t_idx] = True
        self._chosen.append((u_idx, t_idx, d_idx))
        self._ally_cells[cur.tile_flat_idx[t_idx]] = 1.0
        if bf:
            idx = np.asarray(bf, dtype=np.int32)
            if cur.is_healer[u_idx]:
                self._heal_cov[idx] += 1.0
            else:
                self._dmg_cov[idx] += 1.0

        reached_cap = len(self._chosen) >= self._max_deploy
        next_obs = self.observe()
        any_unit_left = bool(next_obs["unit_action_mask"][: cur.num_units].any().item())
        if reached_cap or not any_unit_left:
            self._done = True
            outcome = self.evaluate_current()
            return next_obs, shaping + outcome.reward, True, outcome

        return next_obs, shaping, False, None


# ------------------------------------------------------------------ Loading & ASCII Rendering
def load_prepared_stages(
    stage_specs: Sequence[str],
    *,
    pool_size: int = 12,
    pool_seed: int = 0,
    artifacts_dir: Path = ARTIFACTS_DIR,
    dt: float = 0.25,
    max_tiles: int = 40,
) -> tuple[list[PreparedStage], list[OperatorLoadout]]:
    """Load synthetic (`synth:*`) and/or real Arknights stage queries with a shared operator pool."""
    engine = LoadoutSimilarityEngine.from_artifacts(artifacts_dir)
    pool = select_diverse_loadout_pool(engine.bundle.loadouts, pool_size=pool_size, seed=pool_seed)
    repo: StageRepository | None = None
    prepared: list[PreparedStage] = []

    expanded: list[str] = []
    for raw in stage_specs:
        s = raw.strip()
        if s.lower() == "synth:all":
            expanded.extend(SYNTH_STAGE_NAMES)
        elif s:
            expanded.append(s)

    for spec in expanded:
        if spec.lower().startswith("synth:"):
            prof, sched = build_synthetic_stage(spec)
            prepared.append(PreparedStage(prof, pool, schedule=sched, dt=dt, max_tiles=max_tiles))
        else:
            if repo is None:
                repo = StageRepository()
            prof = repo.load_stage(spec)
            lvl = repo.load_level_json_for_stage(prof.stage_id)
            prepared.append(PreparedStage(prof, pool, level_json=lvl, dt=dt, max_tiles=max_tiles))
    return prepared, pool


def render_ascii_map(stage: StageProfile, placements: Sequence[TilePlacementHint] = ()) -> str:
    """Render a compact terminal-friendly ASCII map showing terrain and placed operators."""
    by_rc: dict[tuple[int, int], tuple[int, TilePlacementHint]] = {
        (h.row, h.col): (i + 1, h) for i, h in enumerate(placements)
    }
    lines: list[str] = []
    for r, row_cells in enumerate(stage.tile_grid):
        tokens: list[str] = []
        for c, cell in enumerate(row_cells):
            if (r, c) in by_rc:
                idx, h = by_rc[(r, c)]
                tokens.append(f"{idx}{DIR_ARROWS[h.direction % 4]}")
            elif cell.tile_key == "tile_start":
                tokens.append("SS")
            elif cell.tile_key == "tile_end":
                tokens.append("GG")
            elif cell.tile_key in ("tile_volcano", "tile_toxic", "tile_corrosion"):
                tokens.append("vv")
            elif cell.buildable_type == "MELEE":
                tokens.append("..")
            elif cell.buildable_type == "RANGED":
                tokens.append("HH")
            elif cell.buildable_type == "ALL":
                tokens.append("++")
            else:
                tokens.append("##")
        lines.append(f"r{r:02d} | " + " ".join(tokens))
    if placements:
        lines.append("Deploy order:")
        for i, h in enumerate(placements, 1):
            lines.append(
                f"  {i}. {h.loadout.operator.name} (S{h.loadout.skill_slot}, {h.role_tag}, "
                f"DP {h.loadout.operator.cost}) @ ({h.row},{h.col}) {DIR_ARROWS[h.direction % 4]}"
            )
    return "\n".join(lines)
