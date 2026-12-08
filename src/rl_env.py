"""Real-Time Interactive Arknights Tactical MDP, Low-Rarity Catalog & Multi-Map Suite (v3).

Upgrade over v2:
  - **Live Event-Driven Interactive Actions (`TacticalDeploymentEnv`):**
      - `DEPLOY(u, tile, dir)` (initial deploy OR redeploy after `respawn_time` with `1.0x -> 1.5x -> 2.0x` cost)
      - `SKILL(u)` (activate manual skill at the exact chosen moment when SP is full; `AUTO`/`PASSIVE` stay 0-click)
      - `RETREAT(u)` (voluntary tactical retreat: 50% / 100% Charger DP refund, frees deploy slot, prevents ally death!)
      - `WAIT` (advance live battle in C++17 `SimSession` to next tactical event/window)
      - `HOLD` (hands-free AFK finish to battle completion)
  - **Strictly 3★-Dominant Reward + Dense Event Feedback:**
      - Massive 3★ cliff (`0★=0`, `1★=+0.5`, `2★=+1.2`, **`3★=+6.5`**) plus immediate per-step blame for leaks
        (`-1.5` first, `-0.7` extra) and ally deaths (`-1.8`), so voluntary emergency retreat & defensive/heal
        skill timing are rewarded directly at the tick they save a 3★ clear!
      - Low-complexity bonus (up to `+1.8 * complexity_weight`) is ONLY unlocked on 3★ clears.
  - **Zero-ID Limited-Roster Flexibility (`UnitCatalog`):**
      - Supports any rarity window (default `1..4★`: 94 ops / 155 loadouts), optional `--roster` user box,
        and optional `--auto-only` 0/1-click skill filtering, with per-episode role-stratified sampling.
  - **Exact Python Timeline Verification:**
      - Replays recorded `(time_sec, DEPLOY/RETREAT/REDEPLOY/SKILL)` events inside `src/battle_sim.py`.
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
from src.fast_sim import (
    TRIGGER_AUTO_OR_PASSIVE,
    TRIGGER_MANUAL_INFINITE,
    TRIGGER_MANUAL_TIMED,
    FastSimOutcome,
    InteractiveSimSession,
    PackedAllyTemplate,
    PackedStageSim,
    pack_loadout_template,
)
from src.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.placement import (
    DIR_ARROWS,
    TilePlacementHint,
    classify_unit_role,
    route_passes_cell,
)
from src.ranges import get_loadout_range_offsets, project_range_to_grid
from src.rl_model import (
    DIR_FEAT_DIM,
    ENEMY_DIM,
    META_DIM,
    NUM_DIRS,
    PAIR_TILE_FEAT_DIM,
    TILE_DIM,
    UNIT_DIM,
    UNIT_DYN_DIM,
    UNIT_STATIC_DIM,
)
from src.roster import UserRoster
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
RangeShape = tuple[tuple[int, int], ...]

CORE_ROLES: tuple[str, ...] = ("vanguard", "defender", "healer", "sniper", "caster", "guard")

SYNTH_STAGE_NAMES: tuple[str, ...] = (
    "synth:corridor",
    "synth:split",
    "synth:armor",
    "synth:air",
    "synth:crossfire",
    "synth:boss",
)

# 45 verified non-predefined real combat stages spanning Ch.0-Ch.3, Sub S3 & Daily supply/chip maps
REAL_LOWSTAR_TRAIN_STAGES: tuple[str, ...] = (
    "0-1", "0-2", "0-3", "0-4", "0-6", "0-7", "0-8", "0-9", "0-10",
    "1-1", "1-3", "1-5", "1-6", "1-7", "1-8", "1-9", "1-10",
    "2-1", "2-2", "2-3", "2-5", "2-6", "2-7", "2-9", "2-10",
    "3-1", "3-3", "3-4", "3-7",
    "S3-1", "S3-3", "S3-4",
    "LS-1", "LS-2", "CE-1", "CE-2", "SK-1", "SK-2", "CA-1", "CA-2", "AP-1",
    "PR-A-1", "PR-B-1", "PR-C-1", "PR-D-1",
)

# 12 verified held-out UNSEEN real combat stages (zero overlap with train split!)
REAL_LOWSTAR_VAL_STAGES: tuple[str, ...] = (
    "0-5", "0-11", "1-4", "1-12", "2-4", "2-8", "3-2", "3-6",
    "S3-2", "LS-3", "CE-3", "SK-3",
)

# 31 extra verified non-predefined Ch.2-Ch.4 / S2-S4 / Daily combat stages (zero overlap with val!)
REAL_LOWSTAR_EXTRA_STAGES: tuple[str, ...] = (
    "S2-1", "S2-2", "S2-3", "S2-4", "S2-5", "S2-6",
    "S2-7", "S2-8", "S2-9", "S2-10", "S2-11", "S2-12",
    "3-5", "3-8", "S3-5", "S3-6", "S3-7",
    "4-1", "4-2", "4-3", "4-4", "4-5", "4-6",
    "S4-1", "S4-2", "S4-3",
    "LS-4", "CE-4", "SK-4", "CA-3", "AP-2",
)

# 32 verified early classic Side-Story stages (GT/OF/CB/MB/MN/RI/DH/NL 1..4; rich low-star map diversity!)
REAL_LOWSTAR_SIDESTORY_STAGES: tuple[str, ...] = (
    "GT-1", "GT-2", "GT-3", "GT-4",
    "OF-1", "OF-2", "OF-3", "OF-4",
    "CB-1", "CB-2", "CB-3", "CB-4",
    "MB-1", "MB-2", "MB-3", "MB-4",
    "MN-1", "MN-2", "MN-3", "MN-4",
    "RI-1", "RI-2", "RI-3", "RI-4",
    "DH-1", "DH-2", "DH-3", "DH-4",
    "NL-1", "NL-2", "NL-3", "NL-4",
)

# 12 verified Sub-Ch.2 stages (great mid-tier <=4★ geometry diversity)
REAL_LOWSTAR_S2_STAGES: tuple[str, ...] = (
    "S2-1", "S2-2", "S2-3", "S2-4", "S2-5", "S2-6",
    "S2-7", "S2-8", "S2-9", "S2-10", "S2-11", "S2-12",
)

# Compact 18-stage quick split for fast controlled ablations
REAL_LOWSTAR_QUICK_STAGES: tuple[str, ...] = (
    "0-1", "0-4", "0-8", "0-10",
    "1-1", "1-5", "1-7", "1-8",
    "2-1", "2-5", "2-7", "2-9",
    "3-1", "S3-1", "LS-1", "CE-1", "SK-1", "CA-1",
)

STAGE_PRESETS: dict[str, tuple[str, ...]] = {
    "synth:all": SYNTH_STAGE_NAMES,
    "real:lowstar-train": REAL_LOWSTAR_TRAIN_STAGES,
    "real:lowstar-wide": REAL_LOWSTAR_TRAIN_STAGES + REAL_LOWSTAR_EXTRA_STAGES,
    "real:lowstar-mega": REAL_LOWSTAR_TRAIN_STAGES + REAL_LOWSTAR_S2_STAGES + REAL_LOWSTAR_SIDESTORY_STAGES,
    "real:lowstar-val": REAL_LOWSTAR_VAL_STAGES,
    "real:lowstar-quick": REAL_LOWSTAR_QUICK_STAGES,
    "real:lowstar-all": REAL_LOWSTAR_TRAIN_STAGES + REAL_LOWSTAR_VAL_STAGES,
}


@dataclass(frozen=True)
class TimelineEvent:
    """Single timestamped interactive player command recorded during a battle."""

    time_sec: float
    kind: Literal["DEPLOY", "REDEPLOY", "RETREAT", "SKILL", "HOLD"]
    pool_u_idx: int
    label: str
    row: int = -1
    col: int = -1
    direction: int = 0
    note: str = ""
    hint: TilePlacementHint | None = None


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
    num_deployed: int             # unique operators deployed
    total_deploys: int            # initial deploys + redeploys
    retreat_count: int
    redeploy_count: int
    save_retreat_count: int
    total_dp_cost: float
    manual_skill_casts: int
    auto_unit_ratio: float
    fast_redeploy_count: int
    avg_rarity: float
    min_ally_hp_ratio: float
    peak_dp_wait_sec: float
    decision_steps: int
    complexity_score: float       # lower in [0, 1] = simpler / more AFK-friendly clear
    reward: float
    placements: tuple[TilePlacementHint, ...]
    timeline: tuple[TimelineEvent, ...] = ()


def compute_complexity_score(
    *,
    num_deployed: int,
    max_deploy: int,
    manual_skill_casts: int,
    fast_redeploy_count: int,
    min_ally_hp_ratio: float,
    retreat_count: int = 0,
    redeploy_count: int = 0,
) -> float:
    """Return an interpretable gameplay complexity score in `[0, 1]` (lower = simpler / more AFK)."""
    if num_deployed <= 0:
        return 0.0
    slot_frac = min(1.0, num_deployed / max(1, max_deploy))
    click_frac = min(1.0, manual_skill_casts / (2.5 * max(1, num_deployed)))
    micro_frac = min(1.0, (retreat_count + redeploy_count + 0.5 * fast_redeploy_count) / max(2, num_deployed))
    fragility = 1.0 - float(np.clip(min_ally_hp_ratio, 0.0, 1.0))
    return float(0.35 * slot_frac + 0.30 * click_frac + 0.25 * micro_frac + 0.10 * fragility)


def compute_terminal_star_bonus(
    *,
    cleared: bool,
    stars: int,
    num_deployed: int,
    max_deploy: int,
    manual_skill_casts: int,
    auto_unit_ratio: float,
    fast_redeploy_count: int,
    retreat_count: int,
    redeploy_count: int,
    avg_rarity: float,
    min_ally_hp_ratio: float,
    duration_sec: float,
    last_spawn_time: float,
    complexity_weight: float = 1.0,
) -> float:
    """Terminal 3★-dominant bonus (paired with dense kill/leak/death rewards during interactive stepping)."""
    if cleared and stars == 3:
        n_dep = max(1, num_deployed)
        saved_slots = max(0, max_deploy - num_deployed) / max(1, max_deploy)
        click_ease = 1.0 - min(1.0, manual_skill_casts / (2.0 * n_dep))
        auto_bonus = 0.5 * click_ease + 0.5 * float(np.clip(auto_unit_ratio, 0.0, 1.0))
        low_micro = max(0.0, 1.0 - (retreat_count + redeploy_count + 0.5 * fast_redeploy_count) / max(3.0, float(n_dep)))
        hp_safety = float(np.clip(min_ally_hp_ratio, 0.0, 1.0))
        rarity_bonus = float(np.clip((5.0 - avg_rarity) / 4.0, 0.0, 1.0))
        overtime = max(0.0, duration_sec - last_spawn_time)
        speed_bonus = max(0.0, 1.0 - overtime / 60.0)
        cw = max(0.0, float(complexity_weight))
        return float(
            6.50
            + cw * (
                0.55 * saved_slots
                + 0.45 * auto_bonus
                + 0.35 * low_micro
                + 0.25 * hp_safety
                + 0.12 * rarity_bonus
                + 0.08 * speed_bonus
            )
        )
    if cleared and stars == 2:
        return float(1.20 + 0.08 * float(np.clip(min_ally_hp_ratio, 0.0, 1.0)))
    if cleared and stars == 1:
        return float(0.50 + 0.05 * float(np.clip(min_ally_hp_ratio, 0.0, 1.0)))
    return -0.80 if num_deployed == 0 else 0.0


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
    manual_skill_casts: int,
    auto_unit_ratio: float,
    fast_redeploy_count: int,
    avg_rarity: float,
    min_ally_hp_ratio: float,
    duration_sec: float,
    last_spawn_time: float,
    retreat_count: int = 0,
    redeploy_count: int = 0,
    save_retreat_count: int = 0,
    complexity_weight: float = 1.0,
) -> float:
    """Total episode reward strictly enforcing `fail < 1★ < 2★ << complex 3★ < low-complexity 3★`.

    Matches the exact sum of dense incremental step rewards plus `compute_terminal_star_bonus`.
    """
    _ = max_life_points
    tot = max(1, total_enemies)
    kill_frac = enemies_killed / tot
    dmg = float(np.clip(damage_ratio, 0.0, 1.0))

    leak_pen = 0.0
    if leaked_count > 0:
        leak_pen = 1.50 + 0.70 * float(leaked_count - 1)
    death_pen = 1.80 * float(ally_deaths)
    non_save_ret = max(0, retreat_count - save_retreat_count)
    action_pen = 0.04 * float(non_save_ret) + 0.015 * float(manual_skill_casts) * max(0.0, float(complexity_weight))

    term = compute_terminal_star_bonus(
        cleared=cleared,
        stars=stars,
        num_deployed=num_deployed,
        max_deploy=max_deploy,
        manual_skill_casts=manual_skill_casts,
        auto_unit_ratio=auto_unit_ratio,
        fast_redeploy_count=fast_redeploy_count,
        retreat_count=retreat_count,
        redeploy_count=redeploy_count,
        avg_rarity=avg_rarity,
        min_ally_hp_ratio=min_ally_hp_ratio,
        duration_sec=duration_sec,
        last_spawn_time=last_spawn_time,
        complexity_weight=complexity_weight,
    )
    return float(0.80 * kill_frac + 0.35 * dmg - leak_pen - death_pen - action_pen + term)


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
    """Return one of the 6 built-in offline tactical benchmark stages (calibrated for <=4★ squads)."""
    key = name.lower().strip()
    if key == "synth:corridor":
        slug = StageEnemyEntry(enemy_id="syn_slug", name="Originium Slug", max_hp=1100, atk=160, defense=40, move_speed=1.0, base_attack_time=1.8)
        hound = StageEnemyEntry(enemy_id="syn_hound", name="Rush Hound", max_hp=1500, atk=210, defense=60, move_speed=1.45, base_attack_time=1.5)
        soldier = StageEnemyEntry(enemy_id="syn_soldier", name="Soldier", max_hp=2800, atk=290, defense=180, move_speed=0.82, base_attack_time=2.1)
        layout = [
            "########",
            "#HHHHHH#",
            "S......G",
            "#HHHHHH#",
            "########",
        ]
        routes = {0: _route_pts([(0, 2), (7, 2)])}
        spawns = (
            [SimSpawnEvent(3.5 + i * 2.5, slug, 0) for i in range(6)]
            + [SimSpawnEvent(16.0 + i * 2.2, hound, 0) for i in range(5)]
            + [SimSpawnEvent(26.0 + i * 3.8, soldier, 0) for i in range(4)]
        )
        return _make_grid_stage(stage_id="synth_corridor", code="SYN-1", name="Corridor Rush", layout_rows=layout, routes=routes, spawns=spawns, character_limit=6, initial_cost=16)

    if key == "synth:split":
        grunt = StageEnemyEntry(enemy_id="syn_grunt", name="Raider", max_hp=2200, atk=250, defense=140, move_speed=0.90, base_attack_time=2.0)
        runner = StageEnemyEntry(enemy_id="syn_runner", name="Flank Hound", max_hp=1600, atk=210, defense=70, move_speed=1.35, base_attack_time=1.6)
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
            [SimSpawnEvent(4.0 + i * 3.4, grunt, i % 2) for i in range(10)]
            + [SimSpawnEvent(20.0 + i * 2.8, runner, (i + 1) % 2) for i in range(6)]
        )
        return _make_grid_stage(stage_id="synth_split", code="SYN-2", name="Split Lanes", layout_rows=layout, routes=routes, spawns=spawns, character_limit=6, initial_cost=18)

    if key == "synth:armor":
        shield = StageEnemyEntry(enemy_id="syn_shield", name="Heavy Defender", level_type="ELITE", max_hp=6200, atk=410, defense=880, magic_resistance=10, move_speed=0.56, base_attack_time=2.6, block_cost=2)
        guard = StageEnemyEntry(enemy_id="syn_guard", name="Vanguard Trooper", max_hp=2500, atk=270, defense=260, move_speed=0.88, base_attack_time=2.0)
        layout = [
            "########",
            "#HH##HH#",
            "S..HH..G",
            "#......#",
            "#HHHHHH#",
        ]
        routes = {0: _route_pts([(0, 2), (2, 2), (2, 3), (5, 3), (5, 2), (7, 2)], wait_at={2: 1.5, 3: 1.5})}
        spawns = (
            [SimSpawnEvent(4.0 + i * 3.6, guard, 0) for i in range(6)]
            + [SimSpawnEvent(16.0 + i * 7.0, shield, 0) for i in range(4)]
        )
        return _make_grid_stage(stage_id="synth_armor", code="SYN-3", name="Heavy Armor Line", layout_rows=layout, routes=routes, spawns=spawns, character_limit=6, initial_cost=20)

    if key == "synth:air":
        drone = StageEnemyEntry(enemy_id="syn_drone", name="Assault Drone", motion="FLY", max_hp=1900, atk=175, defense=110, magic_resistance=20, move_speed=1.0, base_attack_time=2.2, apply_way="RANGED", range_radius=1.8)
        heavy_drone = StageEnemyEntry(enemy_id="syn_hdrone", name="Heavy Flyer", level_type="ELITE", motion="FLY", max_hp=4200, atk=240, defense=240, magic_resistance=30, move_speed=0.68, base_attack_time=2.5)
        foot = StageEnemyEntry(enemy_id="syn_foot", name="Scout", max_hp=1800, atk=210, defense=110, move_speed=0.95, base_attack_time=1.9)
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
            [SimSpawnEvent(4.5 + i * 3.2, drone, 0) for i in range(7)]
            + [SimSpawnEvent(6.0 + i * 3.8, foot, 1) for i in range(6)]
            + [SimSpawnEvent(24.0 + i * 6.5, heavy_drone, 0) for i in range(3)]
        )
        return _make_grid_stage(stage_id="synth_air", code="SYN-4", name="Drone Raid", layout_rows=layout, routes=routes, spawns=spawns, character_limit=7, initial_cost=20)

    if key == "synth:crossfire":
        caster = StageEnemyEntry(enemy_id="syn_caster", name="Arts Sniper", level_type="ELITE", apply_way="RANGED", deals_arts=True, max_hp=3100, atk=290, defense=140, magic_resistance=35, move_speed=0.68, base_attack_time=2.8, range_radius=2.2)
        bruiser = StageEnemyEntry(enemy_id="syn_bruiser", name="Butcher", max_hp=4200, atk=390, defense=300, move_speed=0.70, base_attack_time=2.3)
        layout = [
            "#########",
            "#HHHHHHH#",
            "S..V.V..G",
            "#H.....H#",
            "#HHHHHHH#",
        ]
        routes = {0: _route_pts([(0, 2), (8, 2)], wait_at={0: 0.5})}
        spawns = (
            [SimSpawnEvent(4.0 + i * 4.5, bruiser, 0) for i in range(5)]
            + [SimSpawnEvent(9.0 + i * 5.2, caster, 0) for i in range(5)]
        )
        return _make_grid_stage(stage_id="synth_crossfire", code="SYN-5", name="Ranged Crossfire", layout_rows=layout, routes=routes, spawns=spawns, character_limit=7, initial_cost=22)

    if key == "synth:boss":
        escort = StageEnemyEntry(enemy_id="syn_escort", name="Elite Guard", level_type="ELITE", max_hp=3600, atk=340, defense=320, magic_resistance=15, move_speed=0.78, base_attack_time=2.2)
        drone = StageEnemyEntry(enemy_id="syn_bd", name="Spotter Drone", motion="FLY", max_hp=1900, atk=160, defense=110, move_speed=0.95, base_attack_time=2.4)
        boss = StageEnemyEntry(enemy_id="syn_boss", name="Iron Warden", level_type="BOSS", max_hp=11000, atk=560, defense=520, magic_resistance=25, move_speed=0.45, base_attack_time=2.9, block_cost=2, life_point_reduce=2, has_phase_revive=True, phase_revive_duration=3.0)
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
            [SimSpawnEvent(4.5 + i * 4.6, escort, i % 2) for i in range(6)]
            + [SimSpawnEvent(11.0 + i * 5.2, drone, 2) for i in range(4)]
            + [SimSpawnEvent(26.0, boss, 0)]
        )
        return _make_grid_stage(stage_id="synth_boss", code="SYN-6", name="Boss Bastion", layout_rows=layout, routes=routes, spawns=spawns, character_limit=7, initial_cost=24)

    raise ValueError(f"Unknown synthetic stage '{name}'. Choose from {SYNTH_STAGE_NAMES}.")


# ------------------------------------------------------------------ Global Low-Rarity Unit Catalog
class UnitCatalog:
    """Pre-packed immutable registry of all candidate operator loadouts filtered by rarity/roster/complexity."""

    def __init__(
        self,
        loadouts: Sequence[OperatorLoadout],
        *,
        min_rarity: int = 1,
        max_rarity: int = 4,
        auto_only: bool = False,
        roster: UserRoster | None = None,
        allowed_char_ids: set[str] | None = None,
    ) -> None:
        self.min_rarity = int(min_rarity)
        self.max_rarity = int(max_rarity)
        self.auto_only = bool(auto_only)
        self.roster = roster

        filtered: list[OperatorLoadout] = []
        for lo in loadouts:
            op = lo.operator
            if not (self.min_rarity <= op.rarity <= self.max_rarity):
                continue
            if roster is not None and not roster.is_available(op.char_id):
                continue
            if allowed_char_ids is not None and op.char_id not in allowed_char_ids:
                continue
            tpl = pack_loadout_template(lo, roster=roster)
            if self.auto_only and tpl.skill_trigger == TRIGGER_MANUAL_TIMED:
                continue
            filtered.append(lo)

        if not filtered:
            raise ValueError(
                f"No operator loadouts match rarity [{min_rarity}, {max_rarity}] auto_only={auto_only}."
            )

        self.loadouts: list[OperatorLoadout] = filtered
        self.size = len(filtered)
        self.templates: list[PackedAllyTemplate] = [pack_loadout_template(lo, roster=roster) for lo in filtered]
        self.roles: list[str] = []
        self.char_ids: list[str] = [lo.operator.char_id for lo in filtered]
        # True only for dedicated healers (Medics) — healing defenders (Gummy/Spot) score frontline blocking!
        self.is_healer = np.array([tpl.is_heal == 1 for tpl in self.templates], dtype=bool)
        self.is_hybrid_healer = np.array([tpl.is_heal == 0 and tpl.skill_is_heal == 1 for tpl in self.templates], dtype=bool)
        self.is_ranged = np.array([lo.features.get("is_ranged", 0.0) >= 0.5 for lo in filtered], dtype=bool)
        self.can_high_melee = np.array([lo.features.get("high_ground_melee", 0.0) >= 0.5 for lo in filtered], dtype=bool)
        self.base_shapes: list[RangeShape] = []
        self.skill_shapes: list[RangeShape] = []
        self.unique_shapes: set[RangeShape] = set()

        # Static unit feature matrix `(M, UNIT_STATIC_DIM)` — columns 24..43 filled live by C++ `rt_fill_obs`!
        self.static_feats = np.zeros((self.size, UNIT_STATIC_DIM), dtype=np.float32)
        self.role_buckets: dict[str, list[int]] = {r: [] for r in CORE_ROLES}
        self.quality_scores = np.zeros((self.size,), dtype=np.float32)

        for i, (lo, tpl) in enumerate(zip(filtered, self.templates)):
            cyc = lo.cycle
            role = classify_unit_role(lo)
            if role not in self.role_buckets:
                role = "guard"
            self.roles.append(role)
            self.role_buckets[role].append(i)

            b_offs, s_offs, _, _ = get_loadout_range_offsets(lo, phase=lo.operator.max_phase)
            b_shape = tuple(sorted(set(b_offs)))
            s_shape = tuple(sorted(set(s_offs)))
            self.base_shapes.append(b_shape)
            self.skill_shapes.append(s_shape)
            self.unique_shapes.add(b_shape)
            self.unique_shapes.add(s_shape)

            is_auto = 1.0 if tpl.skill_trigger == TRIGGER_AUTO_OR_PASSIVE else 0.0
            is_inf = 1.0 if tpl.skill_trigger == TRIGGER_MANUAL_INFINITE else 0.0
            is_man = 1.0 if tpl.skill_trigger == TRIGGER_MANUAL_TIMED else 0.0

            self.static_feats[i] = np.array(
                [
                    tpl.cost / 35.0,                                           # 0
                    math.log1p(tpl.max_hp) / 9.0,                              # 1
                    math.log1p(tpl.base_atk * tpl.base_hits) / 8.0,            # 2
                    tpl.defense / 1000.0,                                      # 3
                    tpl.skill_defense / 1200.0,                                # 4
                    tpl.res / 100.0,                                           # 5
                    tpl.block_cnt / 4.0,                                       # 6
                    1.0 / max(0.3, tpl.base_interval),                         # 7
                    1.0 if self.is_ranged[i] else 0.0,                         # 8
                    float(tpl.can_hit_air),                                    # 9
                    float(tpl.air_priority),                                   # 10
                    1.0 if tpl.base_dmg_type == 1 or tpl.skill_dmg_type == 1 else 0.0,  # 11 arts
                    float(self.is_healer[i]) + 0.5 * float(self.is_hybrid_healer[i]),   # 12 heal
                    math.log1p(max(0.0, cyc.cycle_single_dps)) / 8.5,          # 13
                    math.log1p(max(0.0, cyc.cycle_multi_dps)) / 9.0,           # 14
                    min(1.0, (tpl.skill_dp_gain + 4.0 * tpl.dp_on_kill) / 20.0),  # 15 UNIT_COL_DP_GEN
                    min(1.0, float(tpl.skill_targets) / 5.0),                  # 16
                    min(1.0, float(len(b_shape)) / 18.0),                      # 17
                    tpl.rarity / 6.0,                                          # 18
                    is_auto,                                                   # 19
                    is_inf,                                                    # 20 UNIT_COL_IS_INF
                    is_man,                                                    # 21
                    min(1.0, tpl.respawn_time / 80.0),                         # 22 respawn_norm
                    float(tpl.retreat_refund_ratio),                           # 23 UNIT_COL_REFUND_RATIO
                ],
                dtype=np.float32,
            )

            has_token = 1.0 if lo.operator.token_for_skill(lo.skill_slot) is not None else 0.0
            ease_bonus = (
                260.0 * is_auto
                + 180.0 * is_inf
                - 110.0 * float(tpl.is_fast_redeploy)
                - 140.0 * has_token
            )
            if role == "healer":
                q = float(cyc.active.single_target_dps) + 120.0 * tpl.rarity + ease_bonus
            elif role == "defender":
                q = 0.22 * tpl.max_hp + 0.65 * tpl.defense + 0.45 * tpl.skill_defense + 220.0 * tpl.block_cnt - 12.0 * tpl.cost + ease_bonus
            elif role == "vanguard":
                q = 50.0 * tpl.skill_dp_gain + 180.0 * tpl.block_cnt + 0.5 * float(cyc.combined_cycle_dps) - 18.0 * tpl.cost + ease_bonus
            elif role == "sniper":
                q = float(cyc.combined_cycle_dps) + 180.0 * tpl.air_priority + 100.0 * tpl.rarity - 8.0 * tpl.cost + ease_bonus
            elif role == "caster":
                q = float(cyc.combined_cycle_dps) + 160.0 * (1.0 if tpl.base_dmg_type == 1 else 0.0) + 80.0 * tpl.rarity + ease_bonus
            else:
                q = float(cyc.combined_cycle_dps) + 140.0 * tpl.block_cnt + 0.12 * tpl.max_hp - 8.0 * tpl.cost + ease_bonus
            self.quality_scores[i] = float(q)

        for r in CORE_ROLES:
            self.role_buckets[r].sort(key=lambda idx: -self.quality_scores[idx])

        self.unique_char_count = len(set(self.char_ids))
        self.auto_loadout_count = sum(1 for t in self.templates if t.skill_trigger == TRIGGER_AUTO_OR_PASSIVE)
        self.inf_loadout_count = sum(1 for t in self.templates if t.skill_trigger == TRIGGER_MANUAL_INFINITE)
        self.costs = np.array([t.cost for t in self.templates], dtype=np.float32)

    @property
    def base_feats(self) -> np.ndarray:
        """Backwards-compatible alias for `static_feats`."""
        return self.static_feats

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path = ARTIFACTS_DIR,
        *,
        min_rarity: int = 1,
        max_rarity: int = 4,
        auto_only: bool = False,
        roster: UserRoster | None = None,
        allowed_char_ids: set[str] | None = None,
    ) -> "UnitCatalog":
        engine = LoadoutSimilarityEngine.from_artifacts(artifacts_dir)
        return cls(
            engine.bundle.loadouts,
            min_rarity=min_rarity,
            max_rarity=max_rarity,
            auto_only=auto_only,
            roster=roster,
            allowed_char_ids=allowed_char_ids,
        )

    def subset_chars(self, char_ids: set[str]) -> "UnitCatalog":
        """Create a limited player-account sub-catalog containing only `char_ids`."""
        return UnitCatalog(
            self.loadouts,
            min_rarity=self.min_rarity,
            max_rarity=self.max_rarity,
            auto_only=self.auto_only,
            roster=self.roster,
            allowed_char_ids=char_ids,
        )

    def sample_pool(
        self,
        pool_size: int = 12,
        *,
        rng: np.random.Generator | None = None,
        canonical: bool = False,
        prefer_auto_bias: float = 0.30,
    ) -> list[int]:
        """Return `<= pool_size` catalog indices with balanced roles and distinct `char_id`s."""
        chosen: list[int] = []
        seen_chars: set[str] = set()
        if rng is None and not canonical:
            rng = np.random.default_rng(0)

        max_rounds = max(1, math.ceil(pool_size / len(CORE_ROLES)) + 2)
        for rnd in range(max_rounds):
            for role in CORE_ROLES:
                if len(chosen) >= pool_size:
                    break
                cands = [idx for idx in self.role_buckets[role] if self.char_ids[idx] not in seen_chars]
                if not cands:
                    continue
                if canonical:
                    pick = cands[0]
                    if rnd == 0 and role == "vanguard":
                        blk2 = [i for i in cands if self.templates[i].block_cnt >= 2 and self.templates[i].cost <= 14]
                        if blk2:
                            pick = blk2[0]
                    elif rnd == 0 and role == "defender":
                        cheap_def = [i for i in cands if self.templates[i].block_cnt >= 3 and self.templates[i].cost <= 24]
                        if cheap_def:
                            pick = cheap_def[0]
                else:
                    assert rng is not None
                    weights = np.ones(len(cands), dtype=np.float64)
                    for k, idx in enumerate(cands):
                        tpl = self.templates[idx]
                        if tpl.skill_trigger == TRIGGER_AUTO_OR_PASSIVE:
                            weights[k] += prefer_auto_bias
                        elif tpl.skill_trigger == TRIGGER_MANUAL_INFINITE:
                            weights[k] += 0.5 * prefer_auto_bias
                        if tpl.rarity >= 3:
                            weights[k] += 0.35
                        if k < max(4, len(cands) // 2):
                            weights[k] += 0.30
                    probs = weights / weights.sum()
                    pick = int(rng.choice(cands, p=probs))
                chosen.append(pick)
                seen_chars.add(self.char_ids[pick])
            if len(chosen) >= pool_size:
                break

        if len(chosen) < pool_size:
            rest = [i for i in range(self.size) if self.char_ids[i] not in seen_chars]
            if not canonical and rng is not None and rest:
                rng.shuffle(rest)
            for idx in rest:
                if len(chosen) >= pool_size:
                    break
                if self.char_ids[idx] not in seen_chars:
                    chosen.append(idx)
                    seen_chars.add(self.char_ids[idx])
        return chosen


def select_diverse_loadout_pool(
    loadouts: Sequence[OperatorLoadout],
    *,
    pool_size: int = 12,
    min_rarity: int = 1,
    max_rarity: int = 4,
    auto_only: bool = False,
    roster: UserRoster | None = None,
    seed: int = 0,
) -> list[OperatorLoadout]:
    cat = UnitCatalog(loadouts, min_rarity=min_rarity, max_rarity=max_rarity, auto_only=auto_only, roster=roster)
    idxs = cat.sample_pool(
        pool_size=pool_size,
        canonical=(seed == 0),
        rng=None if seed == 0 else np.random.default_rng(seed),
    )
    return [cat.loadouts[i] for i in idxs]


# ------------------------------------------------------------------ Shape-Cached Stage Context
@dataclass(frozen=True)
class _RangeProjection:
    flat_lists: list[list[list[int]]]
    flat_arrs: list[list[np.ndarray]]         # contiguous int32 arrays passed straight to C++
    idx_pad: np.ndarray                       # (Nt, 4, K_max) int32 padded with sentinel `grid_size`
    rc_tuples: list[list[tuple[tuple[int, int], ...]]]
    static_danger: np.ndarray                 # (Nt, 4) float32
    static_route: np.ndarray                  # (Nt, 4) float32
    static_danger_max: np.ndarray             # (Nt,) float32
    static_route_max: np.ndarray              # (Nt,) float32


class PreparedStage:
    """Pool-independent stage geometry, schedule, danger map, enemy types, and range-shape cache."""

    def __init__(
        self,
        stage: StageProfile,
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
        self.rows = max(1, int(stage.tiles.rows))
        self.cols = max(1, int(stage.tiles.cols))
        self.grid_size = self.rows * self.cols

        self.schedule = schedule if schedule is not None else extract_battle_schedule(stage, level_json)
        self.danger_map: StageDangerMap = compute_stage_danger_map(stage, level_json)
        self.enemy_threat_cache: dict[str, float] = {
            en.enemy_id: score_enemy_threat_weight(en) for en in stage.enemies.entries
        }

        # Top unique wave threat profiles -> ENEMY tokens (static 12 cols + live 4 cols from C++)
        sorted_en = sorted(
            stage.enemies.entries,
            key=lambda e: -max(1, e.count) * self.enemy_threat_cache.get(e.enemy_id, 1.0),
        )[:max_enemies]
        self.num_enemies = max(1, len(sorted_en))
        self.enemy_static_feats = np.zeros((self.num_enemies, 12), dtype=np.float32)
        self.enemy_valid = np.zeros((self.num_enemies,), dtype=bool)
        enemy_id_to_slot: dict[str, int] = {}
        for i, en in enumerate(sorted_en):
            self.enemy_valid[i] = True
            enemy_id_to_slot[en.enemy_id] = i
            self.enemy_static_feats[i] = np.array(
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

        self.packed_sim = PackedStageSim(
            stage,
            schedule=self.schedule,
            level_json=level_json,
            enemy_id_to_slot=enemy_id_to_slot,
            num_enemy_types=self.num_enemies,
            dt=dt,
        )

        self.threat_flat = self.danger_map.enemy_threat.astype(np.float32).reshape(-1)
        self.threat_pad = np.zeros(self.grid_size + 1, dtype=np.float32)
        self.threat_pad[: self.grid_size] = self.threat_flat
        self.exposure_flat = self.danger_map.tile_exposure.astype(np.float32).reshape(-1)
        self.total_threat = float(np.maximum(self.threat_flat.sum(), 1e-4))

        self.route_flat = np.zeros(self.grid_size, dtype=np.float32)
        ground_flat = np.zeros(self.grid_size, dtype=np.float32)
        fly_flat = np.zeros(self.grid_size, dtype=np.float32)
        walkable = np.zeros((self.rows, self.cols), dtype=bool)
        spawn_pts: list[tuple[int, int]] = []
        goal_pts: list[tuple[int, int]] = []
        for r in range(self.rows):
            for c in range(self.cols):
                cell = stage.tile_grid[r][c]
                if cell.passable_mask == "ALL":
                    walkable[r, c] = True
                if cell.tile_key == "tile_start":
                    spawn_pts.append((r, c))
                elif cell.tile_key == "tile_end":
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

        raw_tiles: list[tuple[float, StageTileCell]] = []
        for r in range(self.rows):
            for c in range(self.cols):
                cell = stage.tile_grid[r][c]
                if cell.buildable_type == "NONE":
                    continue
                idx = r * self.cols + c
                r0, r1 = max(0, r - 2), min(self.rows, r + 3)
                c0, c1 = max(0, c - 2), min(self.cols, c + 3)
                nb_threat = float(self.danger_map.enemy_threat[r0:r1, c0:c1].max())
                prio = float(self.threat_flat[idx]) * 2.0 + nb_threat + 0.55 * float(self.route_binary[idx])
                raw_tiles.append((prio, cell))
        raw_tiles.sort(key=lambda x: (-x[0], x[1].row, x[1].col))
        self.tiles: list[StageTileCell] = [c for _, c in raw_tiles[:max_tiles]]
        self.num_tiles = len(self.tiles)
        self.tile_rows = np.ascontiguousarray([t.row for t in self.tiles], dtype=np.int32)
        self.tile_cols = np.ascontiguousarray([t.col for t in self.tiles], dtype=np.int32)
        self.tile_flat_idx = np.ascontiguousarray([t.row * self.cols + t.col for t in self.tiles], dtype=np.int32)
        self.tile_is_melee = np.array([t.buildable_type in ("MELEE", "ALL") for t in self.tiles], dtype=bool)
        self.tile_is_ranged = np.array([t.buildable_type in ("RANGED", "ALL") for t in self.tiles], dtype=bool)
        self.tile_exposure = self.exposure_flat[self.tile_flat_idx] if self.num_tiles > 0 else np.zeros(0, dtype=np.float32)
        self.tile_ground_route = ground_flat[self.tile_flat_idx] if self.num_tiles > 0 else np.zeros(0, dtype=np.float32)

        # Static tile features `(Nt, 13)` — cols 13..23 filled live by C++ `rt_fill_obs`!
        diag = max(1.0, math.hypot(self.rows, self.cols))
        self.tile_static_feats = np.zeros((self.num_tiles, 13), dtype=np.float32)
        for i, cell in enumerate(self.tiles):
            r, c = cell.row, cell.col
            idx = r * self.cols + c
            d_goal = min((math.hypot(r - gr, c - gc) for gr, gc in goal_pts), default=diag) / diag
            d_spawn = min((math.hypot(r - sr, c - sc) for sr, sc in spawn_pts), default=diag) / diag
            r0, r1 = max(0, r - 1), min(self.rows, r + 2)
            c0, c1 = max(0, c - 1), min(self.cols, c + 2)
            nb_threat = float(self.danger_map.enemy_threat[r0:r1, c0:c1].mean())
            walk_nb = sum(
                1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= r + dr < self.rows and 0 <= c + dc < self.cols and walkable[r + dr, c + dc]
            )
            is_choke = 1.0 if (ground_flat[idx] > 0.5 and walk_nb <= 2) else 0.0
            self.tile_static_feats[i] = np.array(
                [
                    r / max(1.0, self.rows - 1.0),
                    c / max(1.0, self.cols - 1.0),
                    1.0 if self.tile_is_melee[i] else 0.0,
                    1.0 if self.tile_is_ranged[i] else 0.0,
                    min(1.0, self.route_flat[idx] / 3.0),
                    ground_flat[idx],
                    fly_flat[idx],
                    self.threat_flat[idx],
                    self.exposure_flat[idx],
                    nb_threat,
                    d_goal,
                    d_spawn,
                    is_choke,
                ],
                dtype=np.float32,
            )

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
        self._range_cache: dict[RangeShape, _RangeProjection] = {}

    def get_range_proj(self, shape: RangeShape) -> _RangeProjection:
        cached = self._range_cache.get(shape)
        if cached is not None:
            return cached
        nt = self.num_tiles
        flat_lists: list[list[list[int]]] = []
        flat_arrs: list[list[np.ndarray]] = []
        rc_tuples: list[list[tuple[tuple[int, int], ...]]] = []
        st_danger = np.zeros((nt, NUM_DIRS), dtype=np.float32)
        st_route = np.zeros((nt, NUM_DIRS), dtype=np.float32)
        empty_arr = np.zeros(0, dtype=np.int32)
        max_k = 0
        for t_i, cell in enumerate(self.tiles):
            fl_row: list[list[int]] = []
            fa_row: list[np.ndarray] = []
            rc_row: list[tuple[tuple[int, int], ...]] = []
            for d in range(NUM_DIRS):
                rc = tuple(project_range_to_grid(cell.row, cell.col, d, shape, self.rows, self.cols))
                fl = [r * self.cols + c for r, c in rc]
                fa = np.ascontiguousarray(fl, dtype=np.int32) if fl else empty_arr
                fl_row.append(fl)
                fa_row.append(fa)
                rc_row.append(rc)
                if fa.size:
                    if fa.size > max_k:
                        max_k = fa.size
                    st_danger[t_i, d] = float(self.threat_flat[fa].sum()) / self.total_threat
                    st_route[t_i, d] = min(1.0, float(self.route_binary[fa].sum()) / 6.0)
            flat_lists.append(fl_row)
            flat_arrs.append(fa_row)
            rc_tuples.append(rc_row)
        idx_pad = np.full((nt, NUM_DIRS, max_k), self.grid_size, dtype=np.int32)
        if max_k > 0:
            for t_i in range(nt):
                for d in range(NUM_DIRS):
                    fa = flat_arrs[t_i][d]
                    if fa.size:
                        idx_pad[t_i, d, : fa.size] = fa
        proj = _RangeProjection(
            flat_lists,
            flat_arrs,
            idx_pad,
            rc_tuples,
            st_danger,
            st_route,
            st_danger.max(axis=1) if nt > 0 else np.zeros(0, dtype=np.float32),
            st_route.max(axis=1) if nt > 0 else np.zeros(0, dtype=np.float32),
        )
        self._range_cache[shape] = proj
        return proj

    def warm_catalog_ranges(self, catalog: UnitCatalog) -> None:
        for shape in catalog.unique_shapes:
            self.get_range_proj(shape)

    def legal_tiles_for_unit(self, catalog: UnitCatalog, cat_idx: int) -> np.ndarray:
        if catalog.is_ranged[cat_idx]:
            return self.tile_is_ranged
        if catalog.can_high_melee[cat_idx]:
            return self.tile_is_melee | self.tile_is_ranged
        return self.tile_is_melee


# ------------------------------------------------------------------ Real-Time Interactive MDP Environment
class TacticalDeploymentEnv:
    """Real-time event-driven Arknights MDP (`DEPLOY`, `SKILL`, `RETREAT`, `REDEPLOY`, `WAIT`, `HOLD`)."""

    def __init__(
        self,
        stages: Sequence[PreparedStage],
        catalog: UnitCatalog,
        *,
        pool_size: int = 12,
        default_pool_indices: Sequence[int] | None = None,
        backend: SimBackend = "cpp",
        max_deploy: int | None = None,
        max_steps: int = 36,
        wait_max_sec: float = 8.0,
        wait_min_sec: float = 2.0,
        auto_skip_idle_sec: float = 20.0,
        retreat_min_stay_sec: float = 4.0,
        step_shaping: float = 0.05,
        complexity_weight: float = 1.0,
        allow_empty_stop: bool = False,
        max_tiles: int | None = None,
        max_enemies: int | None = None,
    ) -> None:
        if not stages:
            raise ValueError("TacticalDeploymentEnv requires at least one PreparedStage.")
        self.stages = list(stages)
        self.catalog = catalog
        self.pool_size = min(int(pool_size), catalog.unique_char_count)
        self.default_pool: list[int] = (
            list(default_pool_indices)
            if default_pool_indices is not None
            else catalog.sample_pool(pool_size=self.pool_size, canonical=True)
        )
        self.backend: SimBackend = backend
        self.max_deploy_cap = max_deploy
        self.max_steps = max(4, int(max_steps))
        self.wait_max_sec = float(wait_max_sec)
        self.wait_min_sec = float(wait_min_sec)
        self.auto_skip_idle_sec = float(auto_skip_idle_sec)
        self.retreat_min_stay_sec = float(retreat_min_stay_sec)
        self.step_shaping = float(step_shaping)
        self.complexity_weight = float(complexity_weight)
        self.allow_empty_stop = bool(allow_empty_stop)

        self.max_tiles = max(max(s.num_tiles for s in self.stages), int(max_tiles or 1))
        self.max_units = max(self.pool_size, len(self.default_pool))
        self.max_enemies = max(max(s.num_enemies for s in self.stages), int(max_enemies or 1))

        # Reusable native C++ sessions (1 per stage_idx in this env clone)
        self._sessions: dict[int, InteractiveSimSession] = {}
        self._sess: InteractiveSimSession | None = None

        # Active episode state
        self._cur: PreparedStage = self.stages[0]
        self._stage_idx: int = 0
        self._pool_idx: list[int] = list(self.default_pool)
        self._unit_tile_legal = np.zeros((self.max_units, self.max_tiles), dtype=bool)
        self._max_deploy = 1
        self._step_count = 0
        self._leaks_so_far = 0
        self._ever_deployed_u: set[int] = set()
        self._first_hints: dict[int, TilePlacementHint] = {}
        self._first_order: list[int] = []
        self._timeline: list[TimelineEvent] = []
        self._done = False
        self._obs_dirty = True

        # Scratch numpy buffers filled in-place by C++ `rt_fill_obs`
        self._meta_dyn = np.zeros(12, dtype=np.float32)
        self._tile_dyn = np.zeros((self.max_tiles, 11), dtype=np.float32)
        self._unit_dyn = np.zeros((self.max_units, UNIT_DYN_DIM), dtype=np.float32)
        self._enemy_dyn = np.zeros((self.max_enemies, 4), dtype=np.float32)
        self._legal_deploy = np.zeros(self.max_units, dtype=np.uint8)
        self._legal_skill = np.zeros(self.max_units, dtype=np.uint8)
        self._legal_retreat = np.zeros(self.max_units, dtype=np.uint8)
        self._live_enemy_pad = np.zeros(2, dtype=np.float32)
        self._upcoming_enemy_pad = np.zeros(2, dtype=np.float32)
        self._ally_cells_pad = np.zeros(2, dtype=np.float32)
        self._dmg_cov_pad = np.zeros(2, dtype=np.float32)
        self._heal_cov_pad = np.zeros(2, dtype=np.float32)

    # Action ID helpers (matches rl_model.py `3 * Nu + 2`)
    @property
    def act_skill_offset(self) -> int:
        return self.max_units

    @property
    def act_retreat_offset(self) -> int:
        return 2 * self.max_units

    @property
    def act_wait_id(self) -> int:
        return 3 * self.max_units

    @property
    def act_hold_id(self) -> int:
        return 3 * self.max_units + 1

    @property
    def num_primary_actions(self) -> int:
        return 3 * self.max_units + 2

    def clone_shared(self) -> "TacticalDeploymentEnv":
        """Create a sibling env sharing immutable `stages` & `catalog` (with its own C++ sessions)."""
        return TacticalDeploymentEnv(
            self.stages,
            self.catalog,
            pool_size=self.pool_size,
            default_pool_indices=self.default_pool,
            backend=self.backend,
            max_deploy=self.max_deploy_cap,
            max_steps=self.max_steps,
            wait_max_sec=self.wait_max_sec,
            wait_min_sec=self.wait_min_sec,
            auto_skip_idle_sec=self.auto_skip_idle_sec,
            retreat_min_stay_sec=self.retreat_min_stay_sec,
            step_shaping=self.step_shaping,
            complexity_weight=self.complexity_weight,
            allow_empty_stop=self.allow_empty_stop,
            max_tiles=self.max_tiles,
            max_enemies=self.max_enemies,
        )

    def close(self) -> None:
        for ss in self._sessions.values():
            ss.close()
        self._sessions.clear()
        self._sess = None

    @property
    def current_stage(self) -> PreparedStage:
        return self._cur

    @property
    def current_stage_idx(self) -> int:
        return self._stage_idx

    @property
    def active_pool_indices(self) -> list[int]:
        return self._pool_idx

    @property
    def num_active_units(self) -> int:
        return len(self._pool_idx)

    @property
    def current_time(self) -> float:
        return self._sess.cur_time if self._sess is not None else 0.0

    @property
    def current_dp(self) -> float:
        if self._sess is None:
            return 0.0
        if self._obs_dirty:
            self._refresh_cpp_obs()
        return self._sess.cur_dp

    def _get_session(self, stage_idx: int) -> InteractiveSimSession:
        ss = self._sessions.get(stage_idx)
        if ss is None:
            ss = self.stages[stage_idx].packed_sim.create_session()
            self._sessions[stage_idx] = ss
        return ss

    def _ensure_grid_bufs(self, gs: int) -> None:
        if self._live_enemy_pad.size != gs + 1:
            self._live_enemy_pad = np.zeros(gs + 1, dtype=np.float32)
            self._upcoming_enemy_pad = np.zeros(gs + 1, dtype=np.float32)
            self._ally_cells_pad = np.zeros(gs + 1, dtype=np.float32)
            self._dmg_cov_pad = np.zeros(gs + 1, dtype=np.float32)
            self._heal_cov_pad = np.zeros(gs + 1, dtype=np.float32)

    def _refresh_cpp_obs(self) -> None:
        assert self._sess is not None
        cur = self._cur
        nt = cur.num_tiles
        nu = len(self._pool_idx)
        ne = cur.num_enemies
        self._ensure_grid_bufs(cur.grid_size)
        if self._tile_dyn.shape[0] < max(1, nt):
            self._tile_dyn = np.zeros((max(self.max_tiles, nt), 11), dtype=np.float32)
        self._sess.fill_obs(
            cur.tile_rows,
            cur.tile_cols,
            self.retreat_min_stay_sec,
            self._meta_dyn,
            self._tile_dyn[:nt],
            self._unit_dyn[:nu],
            self._enemy_dyn[:ne],
            self._live_enemy_pad,
            self._upcoming_enemy_pad,
            self._ally_cells_pad,
            self._dmg_cov_pad,
            self._heal_cov_pad,
            self._legal_deploy[:nu],
            self._legal_skill[:nu],
            self._legal_retreat[:nu],
        )
        self._obs_dirty = False

    def reset(
        self,
        stage_idx: int = 0,
        *,
        pool_indices: Sequence[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        self._stage_idx = int(stage_idx) % len(self.stages)
        self._cur = self.stages[self._stage_idx]
        self._pool_idx = list(pool_indices) if pool_indices is not None else list(self.default_pool)
        nu = len(self._pool_idx)
        nt = self._cur.num_tiles

        limit = int(self._cur.stage.character_limit)
        if self.max_deploy_cap is not None:
            limit = min(limit, self.max_deploy_cap)
        self._max_deploy = max(1, min(limit, nu, max(1, nt)))

        self._unit_tile_legal = np.zeros((nu, nt), dtype=bool)
        for u_i, c_idx in enumerate(self._pool_idx):
            self._unit_tile_legal[u_i] = self._cur.legal_tiles_for_unit(self.catalog, c_idx)

        self._sess = self._get_session(self._stage_idx)
        self._sess.reset([self.catalog.templates[ci] for ci in self._pool_idx])

        self._step_count = 0
        self._leaks_so_far = 0
        self._ever_deployed_u = set()
        self._first_hints = {}
        self._first_order = []
        self._timeline = []
        self._done = False
        self._obs_dirty = True

        # Skip initial dead time if NO operator is affordable at t=0 (unless allow_empty_stop)
        if not self.allow_empty_stop and nu > 0:
            min_cost = min(self.catalog.templates[ci].cost for ci in self._pool_idx)
            if self._sess.cur_dp + 1e-4 < min_cost:
                d = self._sess.advance(
                    max_wait_sec=25.0, min_wait_sec=0.0, wake_on_events=True, auto_skip_idle_sec=25.0
                )
                self._leaks_so_far += int(d.delta_leaks)
                if self._sess.done:
                    self._done = True
                self._obs_dirty = True

        return self.observe()

    def observe(self) -> dict[str, torch.Tensor]:
        if self._obs_dirty:
            self._refresh_cpp_obs()
        cur = self._cur
        nt = cur.num_tiles
        nu = len(self._pool_idx)
        ne = cur.num_enemies

        tiles = np.zeros((self.max_tiles, TILE_DIM), dtype=np.float32)
        tile_valid = np.zeros((self.max_tiles,), dtype=bool)
        if nt > 0:
            tiles[:nt, :13] = cur.tile_static_feats
            tiles[:nt, 13:24] = self._tile_dyn[:nt]
            tile_valid[:nt] = True

        units = np.zeros((self.max_units, UNIT_DIM), dtype=np.float32)
        unit_valid = np.zeros((self.max_units,), dtype=bool)
        if nu > 0:
            idx_arr = np.asarray(self._pool_idx, dtype=np.int32)
            units[:nu, :UNIT_STATIC_DIM] = self.catalog.static_feats[idx_arr]
            units[:nu, UNIT_STATIC_DIM:UNIT_DIM] = self._unit_dyn[:nu]
            unit_valid[:nu] = True

        enemies = np.zeros((self.max_enemies, ENEMY_DIM), dtype=np.float32)
        enemy_valid = np.zeros((self.max_enemies,), dtype=bool)
        enemies[:ne, :12] = cur.enemy_static_feats
        enemies[:ne, 12:16] = self._enemy_dyn[:ne]
        enemy_valid[:ne] = cur.enemy_valid

        free_tiles = (self._tile_dyn[:nt, 0] < 0.5) if nt > 0 else np.zeros(0, dtype=bool)
        dep_ok_u = self._legal_deploy[:nu].astype(bool)
        if self.max_deploy_cap is not None and nu > 0:
            active_now = int((self._unit_dyn[:nu, 1] > 0.5).sum())
            if active_now >= self.max_deploy_cap:
                dep_ok_u = np.zeros(nu, dtype=bool)

        tile_action_mask = np.zeros((self.max_units, self.max_tiles), dtype=bool)
        if nu > 0 and nt > 0:
            tile_action_mask[:nu, :nt] = self._unit_tile_legal & free_tiles[None, :] & dep_ok_u[:, None]

        action_mask = np.zeros((self.num_primary_actions,), dtype=bool)
        if nu > 0:
            action_mask[:nu] = tile_action_mask[:nu].any(axis=1)
            action_mask[self.act_skill_offset : self.act_skill_offset + nu] = self._legal_skill[:nu].astype(bool)
            action_mask[self.act_retreat_offset : self.act_retreat_offset + nu] = self._legal_retreat[:nu].astype(bool)

        action_mask[self.act_wait_id] = True
        can_hold = self.allow_empty_stop or len(self._ever_deployed_u) > 0
        action_mask[self.act_hold_id] = can_hold

        dmg_cov_frac = float((cur.threat_flat * (self._dmg_cov_pad[: cur.grid_size] > 0.0)).sum()) / cur.total_threat
        ally_cnt = float(self._ally_cells_pad[: cur.grid_size].sum())
        heal_cov_frac = (
            float((self._ally_cells_pad[: cur.grid_size] * (self._heal_cov_pad[: cur.grid_size] > 0.0)).sum())
            / max(1.0, ally_cnt)
        )
        meta = np.zeros((META_DIM,), dtype=np.float32)
        meta[:12] = cur.stage_meta_static
        meta[12:24] = self._meta_dyn
        meta[24] = dmg_cov_frac
        meta[25] = heal_cov_frac
        meta[26] = len(self._ever_deployed_u) / max(1.0, float(self._max_deploy))
        meta[27] = self._step_count / max(1.0, float(self.max_steps))

        return {
            "meta": torch.from_numpy(meta),
            "tiles": torch.from_numpy(tiles),
            "tile_valid": torch.from_numpy(tile_valid),
            "units": torch.from_numpy(units),
            "unit_valid": torch.from_numpy(unit_valid),
            "enemies": torch.from_numpy(enemies),
            "enemy_valid": torch.from_numpy(enemy_valid),
            "action_mask": torch.from_numpy(action_mask),
            "tile_action_mask": torch.from_numpy(tile_action_mask),
        }

    def tile_pair_features(self, u_idx: int) -> torch.Tensor:
        """Vectorized exact best-direction `(max_tiles, 8)` static + LIVE coverage features for `u_idx`."""
        if self._obs_dirty:
            self._refresh_cpp_obs()
        cur = self._cur
        out = np.zeros((self.max_tiles, PAIR_TILE_FEAT_DIM), dtype=np.float32)
        if not (0 <= u_idx < len(self._pool_idx)):
            return torch.from_numpy(out)
        cat_idx = self._pool_idx[u_idx]
        is_heal = bool(self.catalog.is_healer[cat_idx])
        proj = cur.get_range_proj(self.catalog.base_shapes[cat_idx])
        nt = cur.num_tiles
        free_tiles = self._tile_dyn[:nt, 0] < 0.5
        legal_free = self._unit_tile_legal[u_idx] & free_tiles

        out[:nt, 4] = cur.tile_exposure
        out[:nt, 5] = cur.tile_ground_route

        lf_idx = np.flatnonzero(legal_free)
        if lf_idx.size == 0:
            return torch.from_numpy(out)

        out[lf_idx, 0] = proj.static_danger_max[lf_idx]
        out[lf_idx, 2] = proj.static_route_max[lf_idx]
        if proj.idx_pad.shape[2] > 0:
            sub_idx = proj.idx_pad[lf_idx]  # (M, 4, K)
            if is_heal:
                ac = self._ally_cells_pad[sub_idx].sum(axis=2).max(axis=1)
                unc_buf = np.where(self._heal_cov_pad < 0.5, self._ally_cells_pad, 0.0)
                unc = unc_buf[sub_idx].sum(axis=2).max(axis=1)
                out[lf_idx, 1] = np.minimum(1.0, unc * (1.0 / 3.0))
                out[lf_idx, 3] = np.minimum(1.0, ac * (1.0 / 3.0))
            else:
                unc_buf = cur.threat_pad * np.maximum(0.0, 1.0 - 0.5 * self._dmg_cov_pad)
                out[lf_idx, 1] = unc_buf[sub_idx].sum(axis=2).max(axis=1) * (1.0 / cur.total_threat)
                out[lf_idx, 6] = self._live_enemy_pad[sub_idx].sum(axis=2).max(axis=1)
                out[lf_idx, 7] = self._upcoming_enemy_pad[sub_idx].sum(axis=2).max(axis=1)
        return torch.from_numpy(out)

    def dir_features(self, u_idx: int, t_idx: int) -> torch.Tensor:
        """Vectorized exact 4-direction `(4, 6)` static + LIVE tactical coverage for `(unit, tile)`."""
        if self._obs_dirty:
            self._refresh_cpp_obs()
        cur = self._cur
        out = np.zeros((NUM_DIRS, DIR_FEAT_DIM), dtype=np.float32)
        if not (0 <= u_idx < len(self._pool_idx) and 0 <= t_idx < cur.num_tiles):
            return torch.from_numpy(out)
        cat_idx = self._pool_idx[u_idx]
        is_heal = bool(self.catalog.is_healer[cat_idx])
        proj = cur.get_range_proj(self.catalog.base_shapes[cat_idx])
        out[:, 0] = proj.static_danger[t_idx]
        out[:, 2] = proj.static_route[t_idx]
        if proj.idx_pad.shape[2] > 0:
            sub_idx = proj.idx_pad[t_idx]  # (4, K)
            ally_cnt = self._ally_cells_pad[sub_idx].sum(axis=1)
            if is_heal:
                out[:, 3] = np.minimum(1.0, ally_cnt * (1.0 / 3.0))
                unc_buf = np.where(self._heal_cov_pad < 0.5, self._ally_cells_pad, 0.0)
                out[:, 1] = np.minimum(1.0, unc_buf[sub_idx].sum(axis=1) * (1.0 / 3.0))
            else:
                unc_buf = cur.threat_pad * np.maximum(0.0, 1.0 - 0.5 * self._dmg_cov_pad)
                out[:, 1] = unc_buf[sub_idx].sum(axis=1) * (1.0 / cur.total_threat)
                out[:, 3] = np.minimum(1.0, ally_cnt * 0.25)
                out[:, 4] = self._live_enemy_pad[sub_idx].sum(axis=1)
                out[:, 5] = self._upcoming_enemy_pad[sub_idx].sum(axis=1)
        return torch.from_numpy(out)

    def _delta_reward(self, delta_kills: int, delta_leaks: int, delta_deaths: int, delta_dmg: float) -> float:
        tot = max(1, self._cur.packed_sim._num_spawns)
        r = 0.80 * (float(delta_kills) / tot) + 0.35 * float(delta_dmg)
        if delta_leaks > 0:
            if self._leaks_so_far == 0:
                r -= 1.50 + 0.70 * float(delta_leaks - 1)
            else:
                r -= 0.70 * float(delta_leaks)
            self._leaks_so_far += int(delta_leaks)
        if delta_deaths > 0:
            r -= 1.80 * float(delta_deaths)
        return float(r)

    def _make_hint(self, u_idx: int, t_idx: int, d_idx: int) -> TilePlacementHint:
        cur = self._cur
        cell = cur.tiles[t_idx]
        cat_idx = self._pool_idx[u_idx]
        lo = self.catalog.loadouts[cat_idx]
        bp = cur.get_range_proj(self.catalog.base_shapes[cat_idx])
        sp = cur.get_range_proj(self.catalog.skill_shapes[cat_idx])
        return TilePlacementHint(
            row=cell.row,
            col=cell.col,
            direction=d_idx,
            loadout=lo,
            role_tag=self.catalog.roles[cat_idx],
            reason="rl-transformer-v3",
            base_range_cells=bp.rc_tuples[t_idx][d_idx],
            skill_range_cells=sp.rc_tuples[t_idx][d_idx],
        )

    def _squad_static_complexity(self) -> tuple[float, int, float]:
        if not self._ever_deployed_u:
            return 1.0, 0, 0.0
        tpls = [self.catalog.templates[self._pool_idx[u]] for u in self._ever_deployed_u]
        n = len(tpls)
        auto_ratio = sum(1.0 for t in tpls if t.skill_trigger == TRIGGER_AUTO_OR_PASSIVE) / n
        fast_cnt = sum(1 for t in tpls if t.is_fast_redeploy == 1)
        avg_rar = sum(t.rarity for t in tpls) / n
        return auto_ratio, fast_cnt, avg_rar

    def _build_cpp_outcome(self) -> EpisodeOutcome:
        assert self._sess is not None
        res: FastSimOutcome = self._sess.get_result()
        n_uniq = res.unique_deployed_count
        auto_ratio, fast_cnt, avg_rar = self._squad_static_complexity()
        cplx = compute_complexity_score(
            num_deployed=n_uniq,
            max_deploy=self._max_deploy,
            manual_skill_casts=res.manual_skill_casts,
            fast_redeploy_count=fast_cnt,
            min_ally_hp_ratio=res.min_ally_hp_ratio,
            retreat_count=res.retreat_count,
            redeploy_count=res.redeploy_count,
        )
        total_rew = compute_rl_reward(
            cleared=res.cleared,
            stars=res.stars,
            enemies_killed=res.enemies_killed,
            total_enemies=res.total_enemies,
            leaked_count=res.leaked_count,
            max_life_points=res.max_life_points,
            ally_deaths=res.ally_deaths,
            damage_ratio=res.damage_ratio,
            num_deployed=n_uniq,
            max_deploy=self._max_deploy,
            manual_skill_casts=res.manual_skill_casts,
            auto_unit_ratio=auto_ratio,
            fast_redeploy_count=fast_cnt,
            avg_rarity=avg_rar,
            min_ally_hp_ratio=res.min_ally_hp_ratio,
            duration_sec=res.duration_sec,
            last_spawn_time=self._cur.packed_sim.last_spawn_time,
            retreat_count=res.retreat_count,
            redeploy_count=res.redeploy_count,
            save_retreat_count=res.save_retreat_count,
            complexity_weight=self.complexity_weight,
        )
        hints = tuple(self._first_hints[u] for u in self._first_order)
        return EpisodeOutcome(
            stage_code=self._cur.stage.code,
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
            num_deployed=n_uniq,
            total_deploys=res.deployed_count,
            retreat_count=res.retreat_count,
            redeploy_count=res.redeploy_count,
            save_retreat_count=res.save_retreat_count,
            total_dp_cost=res.total_dp_spent,
            manual_skill_casts=res.manual_skill_casts,
            auto_unit_ratio=auto_ratio,
            fast_redeploy_count=fast_cnt,
            avg_rarity=avg_rar,
            min_ally_hp_ratio=res.min_ally_hp_ratio,
            peak_dp_wait_sec=res.peak_dp_wait_sec,
            decision_steps=self._step_count,
            complexity_score=cplx,
            reward=total_rew,
            placements=hints,
            timeline=tuple(self._timeline),
        )

    def evaluate_current(self, backend: SimBackend | None = None) -> EpisodeOutcome:
        """Return current C++ outcome or replay the exact interactive timeline in Python `battle_sim`."""
        be = backend or self.backend
        if be == "cpp":
            assert self._sess is not None
            if not self._sess.done:
                self._sess.run_to_end()
                self._done = True
            return self._build_cpp_outcome()

        cur = self._cur
        hints = tuple(self._first_hints[u] for u in self._first_order)
        u_to_uid = {u: idx for idx, u in enumerate(self._first_order)}
        scripted: list[dict[str, Any]] = []
        manual_casts = 0
        redep_cnt = 0
        for ev in self._timeline:
            if ev.kind == "HOLD":
                continue
            uid = u_to_uid.get(ev.pool_u_idx, -1)
            if uid < 0:
                continue
            if ev.kind in ("DEPLOY", "REDEPLOY"):
                if ev.kind == "REDEPLOY":
                    redep_cnt += 1
                scripted.append({"time_sec": ev.time_sec, "kind": "DEPLOY", "uid": uid, "hint": ev.hint})
            elif ev.kind == "RETREAT":
                scripted.append({"time_sec": ev.time_sec, "kind": "RETREAT", "uid": uid})
            elif ev.kind == "SKILL":
                manual_casts += 1
                scripted.append({"time_sec": ev.time_sec, "kind": "SKILL", "uid": uid})

        py_res: BattleSimResult = simulate_stage_battle(
            cur.stage,
            hints,
            level_json=cur.level_json,
            roster=cur.roster,
            respect_input_order=True,
            scripted_events=scripted,
            dt=cur.packed_sim.dt,
            snapshot_interval=1e9,
            _schedule=cur.schedule,
            _danger_map=cur.danger_map,
            _enemy_threat_cache=cur.enemy_threat_cache,
        )
        n_uniq = len(hints)
        auto_ratio, fast_cnt, avg_rar = self._squad_static_complexity()
        kill_ratio = py_res.enemies_killed / max(1, py_res.total_enemies)
        est_min_hp = 0.0 if (py_res.ally_deaths > 0 or n_uniq == 0) else 0.65
        ret_cnt = int(py_res.retreats)
        save_ret = sum(1 for ev in self._timeline if ev.kind == "RETREAT" and "SAVE" in ev.note)
        cplx = compute_complexity_score(
            num_deployed=n_uniq,
            max_deploy=self._max_deploy,
            manual_skill_casts=manual_casts,
            fast_redeploy_count=fast_cnt,
            min_ally_hp_ratio=est_min_hp,
            retreat_count=ret_cnt,
            redeploy_count=redep_cnt,
        )
        rew = compute_rl_reward(
            cleared=py_res.cleared,
            stars=py_res.stars,
            enemies_killed=py_res.enemies_killed,
            total_enemies=py_res.total_enemies,
            leaked_count=py_res.leaked_count,
            max_life_points=py_res.max_life_points,
            ally_deaths=py_res.ally_deaths,
            damage_ratio=kill_ratio,
            num_deployed=n_uniq,
            max_deploy=self._max_deploy,
            manual_skill_casts=manual_casts,
            auto_unit_ratio=auto_ratio,
            fast_redeploy_count=fast_cnt,
            avg_rarity=avg_rar,
            min_ally_hp_ratio=est_min_hp,
            duration_sec=py_res.duration_sec,
            last_spawn_time=cur.packed_sim.last_spawn_time,
            retreat_count=ret_cnt,
            redeploy_count=redep_cnt,
            save_retreat_count=save_ret,
            complexity_weight=self.complexity_weight,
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
            num_deployed=n_uniq,
            total_deploys=n_uniq + redep_cnt,
            retreat_count=ret_cnt,
            redeploy_count=redep_cnt,
            save_retreat_count=save_ret,
            total_dp_cost=float(sum(h.loadout.operator.cost for h in hints)),
            manual_skill_casts=manual_casts,
            auto_unit_ratio=auto_ratio,
            fast_redeploy_count=fast_cnt,
            avg_rarity=avg_rar,
            min_ally_hp_ratio=est_min_hp,
            peak_dp_wait_sec=float(py_res.peak_dp_wait_sec),
            decision_steps=self._step_count,
            complexity_score=cplx,
            reward=rew,
            placements=hints,
            timeline=tuple(self._timeline),
        )

    def _unit_label(self, u_idx: int) -> str:
        lo = self.catalog.loadouts[self._pool_idx[u_idx]]
        op = lo.operator
        sk = lo.skill
        trig = "S0" if sk is None else ("INF" if sk.is_infinite else str(sk.skill_type or "MAN")[:4])
        return f"{op.appellation or op.name} ({op.rarity}★ S{lo.skill_slot}/{trig})"

    def step(
        self, act_id: int, t_idx: int = 0, d_idx: int = 0
    ) -> tuple[dict[str, torch.Tensor], float, bool, EpisodeOutcome | None]:
        """Execute one live interactive action `(act_id, t_idx, d_idx)` in C++17 `SimSession`."""
        if self._done:
            raise RuntimeError("Episode already ended; call reset().")
        assert self._sess is not None
        if self._obs_dirty:
            self._refresh_cpp_obs()

        cur = self._cur
        nu = len(self._pool_idx)
        step_r = 0.0
        self._step_count += 1

        if act_id == self.act_hold_id:
            self._timeline.append(TimelineEvent(self._sess.cur_time, "HOLD", -1, "AFK Hold"))
            d = self._sess.run_to_end()
            step_r += self._delta_reward(d.delta_kills, d.delta_leaks, d.delta_deaths, d.delta_damage_ratio)
            self._done = True
            self._obs_dirty = True

        elif act_id == self.act_wait_id:
            d = self._sess.advance(
                max_wait_sec=self.wait_max_sec,
                min_wait_sec=self.wait_min_sec,
                wake_on_events=True,
                auto_skip_idle_sec=self.auto_skip_idle_sec,
            )
            step_r += self._delta_reward(d.delta_kills, d.delta_leaks, d.delta_deaths, d.delta_damage_ratio)
            if self._sess.done:
                self._done = True
            self._obs_dirty = True

        elif 0 <= act_id < nu:
            u_idx = int(act_id)
            if not (0 <= t_idx < cur.num_tiles) or not self._unit_tile_legal[u_idx, t_idx]:
                raise ValueError(f"Illegal deploy tile {t_idx} for unit {u_idx}")
            d_idx = int(d_idx) % NUM_DIRS
            cat_idx = self._pool_idx[u_idx]
            cell = cur.tiles[t_idx]
            bp = cur.get_range_proj(self.catalog.base_shapes[cat_idx])
            sp = cur.get_range_proj(self.catalog.skill_shapes[cat_idx])
            b_arr = bp.flat_arrs[t_idx][d_idx]
            s_arr = sp.flat_arrs[t_idx][d_idx]
            is_first = u_idx not in self._ever_deployed_u

            # Gentle initial-deploy-only coverage shaping (never reward redeploy farming!)
            if is_first and self.step_shaping > 0.0 and b_arr.size:
                if bool(self.catalog.is_healer[cat_idx]):
                    newly_h = float((self._ally_cells_pad[b_arr] * (self._heal_cov_pad[b_arr] < 0.5)).sum())
                    step_r += self.step_shaping * 0.35 * min(1.0, newly_h / 2.0)
                else:
                    old_c = self._dmg_cov_pad[b_arr]
                    delta_c = float((cur.threat_flat[b_arr] * (np.minimum(1.0, old_c + 1.0) - np.minimum(1.0, old_c))).sum())
                    step_r += self.step_shaping * (delta_c / cur.total_threat)

            ok = self._sess.deploy(u_idx, t_idx, cell.row, cell.col, d_idx, b_arr, s_arr)
            if not ok:
                raise ValueError(f"C++ rt_deploy rejected unit={u_idx} tile={t_idx} dp={self._sess.cur_dp:.1f}")

            hint = self._make_hint(u_idx, t_idx, d_idx)
            if is_first:
                self._ever_deployed_u.add(u_idx)
                self._first_hints[u_idx] = hint
                self._first_order.append(u_idx)
            self._timeline.append(
                TimelineEvent(
                    time_sec=self._sess.cur_time,
                    kind="DEPLOY" if is_first else "REDEPLOY",
                    pool_u_idx=u_idx,
                    label=self._unit_label(u_idx),
                    row=cell.row,
                    col=cell.col,
                    direction=d_idx,
                    note=f"DP left {self._sess.cur_dp:.0f}",
                    hint=hint,
                )
            )
            self._obs_dirty = True

        elif self.act_skill_offset <= act_id < self.act_skill_offset + nu:
            u_idx = int(act_id - self.act_skill_offset)
            tpl = self.catalog.templates[self._pool_idx[u_idx]]
            e_in = float(self._unit_dyn[u_idx, 12])
            inj_in = float(self._unit_dyn[u_idx, 14])
            ok = self._sess.activate_skill(u_idx)
            if not ok:
                raise ValueError(f"C++ rt_activate_skill rejected unit={u_idx}")
            # Mild complexity cost (tiny extra nudge against wasting non-DP timed skills on empty range)
            if tpl.skill_trigger == TRIGGER_MANUAL_TIMED:
                step_r -= 0.015 * max(0.0, self.complexity_weight)
                if tpl.skill_dp_gain <= 0.0:
                    if (tpl.skill_is_heal != 0 and inj_in <= 0.01) or (tpl.skill_is_heal == 0 and e_in <= 0.01):
                        step_r -= 0.03
            self._timeline.append(
                TimelineEvent(
                    time_sec=self._sess.cur_time,
                    kind="SKILL",
                    pool_u_idx=u_idx,
                    label=self._unit_label(u_idx),
                    note=f"e_in={e_in*4:.0f}",
                )
            )
            self._obs_dirty = True

        elif self.act_retreat_offset <= act_id < self.act_retreat_offset + nu:
            u_idx = int(act_id - self.act_retreat_offset)
            hpr_before = float(self._unit_dyn[u_idx, 6])
            ret_code = self._sess.retreat(u_idx)
            if ret_code == 0:
                raise ValueError(f"C++ rt_retreat rejected unit={u_idx}")
            is_save = ret_code == 2
            if not is_save:
                step_r -= 0.04  # discourage pointless deploy-retreat churn
            self._timeline.append(
                TimelineEvent(
                    time_sec=self._sess.cur_time,
                    kind="RETREAT",
                    pool_u_idx=u_idx,
                    label=self._unit_label(u_idx),
                    note=f"HP {hpr_before*100:.0f}%{' [SAVE]' if is_save else ''}",
                )
            )
            self._obs_dirty = True

        else:
            raise ValueError(f"Illegal primary action id: {act_id}")

        # Cap maximum interactive steps per episode by auto-finishing hands-free
        if not self._done and self._step_count >= self.max_steps:
            d = self._sess.run_to_end()
            step_r += self._delta_reward(d.delta_kills, d.delta_leaks, d.delta_deaths, d.delta_damage_ratio)
            self._done = True
            self._obs_dirty = True

        if self._done:
            outcome = self._build_cpp_outcome()
            auto_ratio, fast_cnt, avg_rar = self._squad_static_complexity()
            step_r += compute_terminal_star_bonus(
                cleared=outcome.cleared,
                stars=outcome.stars,
                num_deployed=outcome.num_deployed,
                max_deploy=self._max_deploy,
                manual_skill_casts=outcome.manual_skill_casts,
                auto_unit_ratio=auto_ratio,
                fast_redeploy_count=fast_cnt,
                retreat_count=outcome.retreat_count,
                redeploy_count=outcome.redeploy_count,
                avg_rarity=avg_rar,
                min_ally_hp_ratio=outcome.min_ally_hp_ratio,
                duration_sec=outcome.duration_sec,
                last_spawn_time=cur.packed_sim.last_spawn_time,
                complexity_weight=self.complexity_weight,
            )
            if self.backend == "python":
                outcome = self.evaluate_current(backend="python")
            return self.observe(), float(step_r), True, outcome

        return self.observe(), float(step_r), False, None


# ------------------------------------------------------------------ Loading & Rendering
def expand_stage_specs(
    stage_specs: Sequence[str],
    *,
    repo: StageRepository | None = None,
) -> list[str]:
    expanded: list[str] = []
    seen: set[str] = set()
    for raw in stage_specs:
        s = raw.strip()
        if not s:
            continue
        low = s.lower()
        if low in STAGE_PRESETS:
            for code in STAGE_PRESETS[low]:
                if code not in seen:
                    seen.add(code)
                    expanded.append(code)
        elif low.startswith("real:auto:"):
            n_req = max(1, int(low.split(":", 2)[2]))
            r = repo or StageRepository()
            entries = [
                e for e in r.list_playable_stages()
                if e.stage_type in ("MAIN", "SUB", "DAILY") and not e.code.upper().startswith("TR")
            ]
            for e in entries:
                if len(expanded) >= n_req:
                    break
                if e.code not in seen:
                    seen.add(e.code)
                    expanded.append(e.code)
        else:
            if s not in seen:
                seen.add(s)
                expanded.append(s)
    return expanded


def load_prepared_stages(
    stage_specs: Sequence[str],
    *,
    catalog: UnitCatalog | None = None,
    min_rarity: int = 1,
    max_rarity: int = 4,
    auto_only: bool = False,
    roster: UserRoster | None = None,
    allowed_char_ids: set[str] | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    dt: float = 0.25,
    max_tiles: int = 40,
    skip_predefined: bool = True,
    warm_ranges: bool = True,
) -> tuple[list[PreparedStage], UnitCatalog]:
    """Load synthetic and/or real Arknights stages alongside a shared `UnitCatalog`."""
    cat = (
        catalog
        if catalog is not None
        else UnitCatalog.from_artifacts(
            artifacts_dir,
            min_rarity=min_rarity,
            max_rarity=max_rarity,
            auto_only=auto_only,
            roster=roster,
            allowed_char_ids=allowed_char_ids,
        )
    )
    repo: StageRepository | None = None
    needs_repo = any(not s.strip().lower().startswith("synth:") for s in stage_specs if s.strip())
    if needs_repo:
        repo = StageRepository()
    codes = expand_stage_specs(stage_specs, repo=repo)

    prepared: list[PreparedStage] = []
    for code in codes:
        if code.lower().startswith("synth:"):
            prof, sched = build_synthetic_stage(code)
            ps = PreparedStage(prof, schedule=sched, dt=dt, max_tiles=max_tiles)
        else:
            assert repo is not None
            prof = repo.load_stage(code)
            if skip_predefined and (prof.is_hard_predefined or prof.is_predefined):
                continue
            if prof.enemies.total_enemies <= 0 or prof.tiles.total_deployable <= 0:
                continue
            lvl = repo.load_level_json_for_stage(prof.stage_id)
            ps = PreparedStage(prof, level_json=lvl, roster=roster, dt=dt, max_tiles=max_tiles)
        if warm_ranges:
            ps.warm_catalog_ranges(cat)
        prepared.append(ps)
    if not prepared:
        raise ValueError(f"No valid playable stages resolved from: {list(stage_specs)}")
    return prepared, cat


def render_ascii_map(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint] = (),
    timeline: Sequence[TimelineEvent] = (),
) -> str:
    """Render compact ASCII terrain + initial placements + optional timestamped interactive timeline."""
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
            elif cell.tile_key == "tile_healing":
                tokens.append("hh")
            elif cell.buildable_type == "MELEE":
                tokens.append("..")
            elif cell.buildable_type == "RANGED":
                tokens.append("HH")
            elif cell.buildable_type == "ALL":
                tokens.append("++")
            else:
                tokens.append("##")
        lines.append(f"r{r:02d} | " + " ".join(tokens))

    if timeline:
        lines.append("Interactive timeline:")
        for ev in timeline:
            mm = int(ev.time_sec // 60)
            ss = ev.time_sec % 60.0
            ts = f"{mm:02d}:{ss:04.1f}"
            if ev.kind in ("DEPLOY", "REDEPLOY"):
                lines.append(
                    f"  {ts} {ev.kind:<8s} {ev.label} @ ({ev.row},{ev.col}) {DIR_ARROWS[ev.direction % 4]}"
                )
            elif ev.kind == "HOLD":
                lines.append(f"  {ts} HOLD     (AFK finish)")
            else:
                note = f" [{ev.note}]" if ev.note else ""
                lines.append(f"  {ts} {ev.kind:<8s} {ev.label}{note}")
    elif placements:
        lines.append("Deploy order:")
        for i, h in enumerate(placements, 1):
            sk = h.loadout.skill
            trig = "S0" if sk is None else ("INF" if sk.is_infinite else str(sk.skill_type or "MAN")[:4])
            op = h.loadout.operator
            lines.append(
                f"  {i}. {op.appellation or op.name} ({op.rarity}★ S{h.loadout.skill_slot}/{trig}, "
                f"{h.role_tag}, DP {op.cost}) @ ({h.row},{h.col}) {DIR_ARROWS[h.direction % 4]}"
            )
    return "\n".join(lines)
