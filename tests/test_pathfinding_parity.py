"""Stage 1 pathfinding bugfix & Python<->Rust parity tests.

Covers:
1. `forbid_locations` (CM red-X tiles) do NOT block ground enemy pathfinding or shift slides.
2. Walkable `tile_deepwater` / `tile_deepsea` tiles carry 0.0 extra pathfinding penalty (Python == Rust).
3. `tile_hole` penalty is 1,000,000.0 so enemies take arbitrarily long detours instead of stepping in.
4. `t=0` pre-deployed roadblock devices (`trap_032_mound`, `trap_020_roadblock`, `trap_272_nomstn`, `trap_097_hstone`)
   reroute ground enemies at t=0 in BOTH Python and Rust.
5. Unwaited `MOVE` checkpoints (`is_checkpoint=True`) are preserved across crate placement and removal.
6. Enemies spawned while a crate is already active inherit `was_detoured=True` and re-path cleanly
   to the shorter route when the crate is removed (including Rust `!any_crate` branch).
7. `tile_empty` (passableMask="ALL") and `HIGHLAND` (passableMask="ALL") walkability matches Python <-> Rust.
"""

from __future__ import annotations

import json

import pytest

from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.battle_sim import (
    _compute_route_cum_dist,
    extract_battle_schedule,
    simulate_stage_battle,
)
from src.sim.battle_sim_models import (
    SimRoute,
    SimRouteStep,
    SimSpawnEvent,
    SimWaveSpec,
    StageBattleSchedule,
)
from src.sim.native_bridge import (
    clear_native_stage_cache,
    compile_full_action_episode_json,
    compile_stage_native,
    is_native_sim_available,
)
from src.sim.stage import (
    StageEnemyEntry,
    StageEnemySummary,
    StagePredefinedDevice,
    StageProfile,
    StageTileCell,
    StageTileSummary,
    _find_ground_path,
    _is_ground_walkable,
    _tile_step_penalty,
)

try:
    import stonefish_sim as _native  # type: ignore[import-not-found]
except Exception:
    _native = None

pytestmark = pytest.mark.skipif(
    not is_native_sim_available(),
    reason="Native Rust extension `stonefish_sim` is not built in this environment",
)


def _make_stage(
    stage_id: str,
    tile_grid: list[list[StageTileCell]],
    *,
    devices: list[StagePredefinedDevice] | None = None,
    life_points: int = 5,
    initial_cost: int = 30,
) -> StageProfile:
    rows = len(tile_grid)
    cols = len(tile_grid[0]) if rows else 1
    return StageProfile(
        stage_id=stage_id,
        code=stage_id,
        name=stage_id,
        level_id=f"test/{stage_id}",
        character_limit=8,
        max_life_point=life_points,
        initial_cost=initial_cost,
        max_cost=99,
        cost_increase_time=1.0,
        route_count=1,
        fly_route_count=0,
        predefined_devices=list(devices or []),
        tiles=StageTileSummary(rows=rows, cols=cols, total_tiles=rows * cols),
        enemies=StageEnemySummary(total_enemies=1),
        tile_grid=tile_grid,
    )


def _road_grid(rows: int, cols: int) -> list[list[StageTileCell]]:
    return [
        [
            StageTileCell(
                row=r,
                col=c,
                tile_key="tile_road",
                buildable_type="MELEE",
                height_type="LOWLAND",
                passable_mask="ALL",
            )
            for c in range(cols)
        ]
        for r in range(rows)
    ]


def _walker(enemy_id: str = "pf_walker", move_speed: float = 1.0) -> StageEnemyEntry:
    return StageEnemyEntry(
        enemy_id=enemy_id,
        name=enemy_id,
        max_hp=1000.0,
        atk=100.0,
        defense=0.0,
        magic_resistance=0.0,
        move_speed=move_speed,
        base_attack_time=2.0,
        apply_way="MELEE",
    )


def _run_route_parity(
    stage: StageProfile,
    schedule: StageBattleSchedule,
    *,
    level_json: dict | None = None,
    challenge_mode: bool = False,
    dt: float = 0.1,
    tol_sec: float = 0.25,
):
    clear_native_stage_cache()
    py_res = simulate_stage_battle(
        stage,
        [],
        level_json=level_json,
        challenge_mode=challenge_mode,
        _schedule=schedule,
        dt=dt,
        snapshot_interval=999.0,
        use_native=False,
    )
    rs_res = simulate_stage_battle(
        stage,
        [],
        level_json=level_json,
        challenge_mode=challenge_mode,
        _schedule=schedule,
        dt=dt,
        snapshot_interval=999.0,
        use_native=True,
    )
    assert py_res.leaked_count == rs_res.leaked_count, (
        f"{stage.stage_id}: leaked py={py_res.leaked_count} rs={rs_res.leaked_count}"
    )
    assert abs(py_res.duration_sec - rs_res.duration_sec) <= tol_sec, (
        f"{stage.stage_id}: duration py={py_res.duration_sec} rs={rs_res.duration_sec}"
    )
    return py_res, rs_res


def test_tile_step_penalties() -> None:
    hole = StageTileCell(row=0, col=0, tile_key="tile_hole", passable_mask="ALL")
    deepwater = StageTileCell(row=0, col=1, tile_key="tile_deepwater", passable_mask="ALL")
    deepsea = StageTileCell(row=0, col=2, tile_key="tile_deepsea", passable_mask="ALL")
    road = StageTileCell(row=0, col=3, tile_key="tile_road", passable_mask="ALL")
    assert _tile_step_penalty(hole) == 1_000_000.0
    assert _tile_step_penalty(deepwater) == 0.0
    assert _tile_step_penalty(deepsea) == 0.0
    assert _tile_step_penalty(road) == 0.0


def test_forbid_locations_do_not_block_ground_enemy_reroute() -> None:
    # 3x5 road; crate on middle (1,2), forbid_locations on upper detour (0,2),
    # wall on bottom (2,2). Both Python and Rust must STILL route through (0,2)!
    grid = _road_grid(3, 5)
    grid[2][2] = StageTileCell(
        row=2, col=2, tile_key="tile_wall", buildable_type="RANGED", height_type="HIGHLAND", passable_mask="FLY_ONLY"
    )
    st = _make_stage(
        "pf_forbid",
        grid,
        devices=[StagePredefinedDevice(device_id="trap_001_crate", row=1, col=2, direction=0)],
    )
    steps = tuple(SimRouteStep(float(c), 1.0, is_checkpoint=(c in (0, 4))) for c in range(5))
    sched = StageBattleSchedule(
        routes={0: SimRoute("WALK", steps, _compute_route_cum_dist(steps))},
        spawns=[SimSpawnEvent(0.0, _walker(move_speed=1.0), 0)],
        waves=(SimWaveSpec(0),),
    )
    lvl = {
        "runes": [
            {
                "key": "global_forbid_location",
                "difficultyMask": "FOUR_STAR",
                "blackboard": [{"key": "location", "valueStr": "(2,2)"}],  # Unity (r=2,c=2) -> top-down (0,2)
            }
        ],
        "mapData": {"tiles": [], "map": [[0] * 5 for _ in range(3)]},
        "routes": [],
        "waves": [],
    }
    py_res, rs_res = _run_route_parity(st, sched, level_json=lvl, challenge_mode=True)
    # Path (0,1)->(1,1)->(1,0)->(2,0)->(3,0)->(3,1)->(4,1) = 6 tiles at 0.5 tiles/s = 12s
    assert 11.5 <= py_res.duration_sec <= 12.8
    assert 11.5 <= rs_res.duration_sec <= 12.8


def test_deepwater_has_zero_extra_pathfinding_penalty_parity() -> None:
    # Two equal-length routes: row 0 is deepwater (3 steps straight + 2 vertical = 5? Wait make strict tie vs 1 shorter):
    # Direct through deepwater (0,1)->(1,1)->(2,1)->(3,1)->(4,1) = 4 tiles; detour via row 0 = 6 tiles.
    # Also test a tiebreak where deepwater is strictly shorter than detour (4 vs 4+2 -> wait even 0.45 penalty
    # previously made 1 deepwater tile cost 1.45). With 3 deepwater tiles, old penalty = +1.35 so Python avoided it
    # for a 1-step-longer dry path, while Rust went straight through deepwater!
    grid = _road_grid(3, 5)
    for c in (1, 2, 3):
        grid[1][c] = StageTileCell(
            row=1, col=c, tile_key="tile_deepwater", buildable_type="ALL", height_type="LOWLAND", passable_mask="ALL"
        )
    # Block top row detour end so row 1 is shorter? Better:
    # Make grid 2x5: start (0,0) -> goal (4,0). Row 0 middle (1..3) is deepwater (direct len 4).
    # Wait old penalty: 3*0.45 = 1.35 -> row 0 cost 5.35, row 1 dry cost = 1+3+1 = 5.0 -> Python went via row 1!
    grid2 = _road_grid(2, 5)
    for c in (1, 2, 3):
        grid2[0][c] = StageTileCell(
            row=0, col=c, tile_key="tile_deepwater", buildable_type="ALL", height_type="LOWLAND", passable_mask="ALL"
        )
    p = _find_ground_path(grid2, (0, 0), (4, 0))
    assert p == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)], f"deepwater must have 0 extra penalty, got {p}"

    # Verify crate reroute parity on deepwater too
    st = _make_stage(
        "pf_deepwater",
        grid2,
        devices=[StagePredefinedDevice(device_id="trap_001_crate", row=1, col=2, direction=0)],
    )
    steps = (
        SimRouteStep(0.0, 0.0, is_checkpoint=True),
        SimRouteStep(0.0, 1.0),
        SimRouteStep(1.0, 1.0),
        SimRouteStep(2.0, 1.0),
        SimRouteStep(3.0, 1.0),
        SimRouteStep(4.0, 1.0),
        SimRouteStep(4.0, 0.0, is_checkpoint=True),
    )
    sched = StageBattleSchedule(
        routes={0: SimRoute("WALK", steps, _compute_route_cum_dist(steps))},
        spawns=[SimSpawnEvent(0.0, _walker(move_speed=2.0), 0)],
        waves=(SimWaveSpec(0),),
    )
    py_res, rs_res = _run_route_parity(st, sched)
    # Rerouted straight across row 0 deepwater = 4 tiles at 1.0 tiles/s = 4s
    assert 3.8 <= py_res.duration_sec <= 4.6
    assert 3.8 <= rs_res.duration_sec <= 4.6


def test_hole_penalty_is_one_million_parity() -> None:
    # Even if a crate forces a very long detour (>1000 tiles would be absurd, so check directly with small detour
    # plus verify exact cost semantics via a route blocked except through hole vs detour).
    grid = _road_grid(3, 5)
    grid[1][2] = StageTileCell(row=1, col=2, tile_key="tile_hole", passable_mask="ALL")
    st = _make_stage(
        "pf_hole",
        grid,
        devices=[StagePredefinedDevice(device_id="trap_001_crate", row=1, col=1, direction=0)],
    )
    steps = tuple(SimRouteStep(float(c), 1.0, is_checkpoint=(c in (0, 4))) for c in range(5))
    sched = StageBattleSchedule(
        routes={0: SimRoute("WALK", steps, _compute_route_cum_dist(steps))},
        spawns=[SimSpawnEvent(0.0, _walker(move_speed=2.0), 0)],
        waves=(SimWaveSpec(0),),
    )
    py_res, rs_res = _run_route_parity(st, sched)
    # Must detour around BOTH crate(1,1) and hole(1,2) -> length 6 tiles at 1.0 tiles/s = 6s
    assert 5.8 <= py_res.duration_sec <= 6.8
    assert 5.8 <= rs_res.duration_sec <= 6.8


@pytest.mark.parametrize(
    "roadblock_id",
    ["trap_032_mound", "trap_020_roadblock", "trap_272_nomstn", "trap_097_hstone"],
)
def test_t0_predeployed_roadblocks_reroute_in_python_and_rust(roadblock_id: str) -> None:
    # 3x5 road; pre-deployed roadblock at (1,2) must force detour of length 6 (12s at speed=1.0 -> 0.5 t/s)
    # instead of straight length 4 (8s).
    grid = _road_grid(3, 5)
    st = _make_stage(
        f"pf_t0_{roadblock_id}",
        grid,
        devices=[StagePredefinedDevice(device_id=roadblock_id, row=1, col=2, direction=0)],
    )
    steps = tuple(SimRouteStep(float(c), 1.0, is_checkpoint=(c in (0, 4))) for c in range(5))
    sched = StageBattleSchedule(
        routes={0: SimRoute("WALK", steps, _compute_route_cum_dist(steps))},
        spawns=[SimSpawnEvent(0.0, _walker(move_speed=1.0), 0)],
        waves=(SimWaveSpec(0),),
    )
    py_res, rs_res = _run_route_parity(st, sched)
    assert py_res.duration_sec >= 11.5, f"{roadblock_id}: Python did not reroute at t=0 ({py_res.duration_sec}s)"
    assert rs_res.duration_sec >= 11.5, f"{roadblock_id}: Rust did not reroute at t=0 ({rs_res.duration_sec}s)"


def test_unwaited_move_checkpoint_preserved_on_crate_reroute() -> None:
    # 5x5 road. Route: start (0,2) -> unwaited MOVE checkpoint (2,0) -> end (4,2).
    # Place crate on (1,0) along the first leg. Reroute MUST still visit (2,0) (NOT shortcut straight to (4,2))!
    grid = _road_grid(5, 5)
    lvl = {
        "options": {"characterLimit": 8, "maxLifePoint": 5, "initialCost": 30},
        "mapData": {
            "map": [[0] * 5 for _ in range(5)],
            "tiles": [{"tileKey": "tile_road", "buildableType": "MELEE", "heightType": "LOWLAND", "passableMask": "ALL"}],
        },
        "routes": [
            {
                "motionMode": "WALK",
                "allowDiagonalMove": True,
                "startPosition": {"row": 2, "col": 0},  # top-down (2,0)
                "endPosition": {"row": 2, "col": 4},    # top-down (2,4)
                "checkpoints": [
                    {"type": "MOVE", "time": 0.0, "position": {"row": 4, "col": 2}}  # top-down (0,2), NO WAIT
                ],
            }
        ],
        "waves": [],
    }
    st = _make_stage(
        "pf_cp_preserve",
        grid,
        devices=[StagePredefinedDevice(device_id="trap_001_crate", row=0, col=1, direction=0)],
    )
    sched = extract_battle_schedule(st, level_json=lvl)
    assert any(s.is_checkpoint and s.col == 2.0 and s.row == 0.0 for s in sched.routes[0].steps)
    sched = StageBattleSchedule(
        routes=sched.routes,
        spawns=[SimSpawnEvent(0.0, _walker(move_speed=1.0), 0)],
        waves=(SimWaveSpec(0),),
    )
    # Distance visiting (0,2) with crate at (0,1) = (0,2)->(2,0) [4] + (2,0)->(4,2) [4] = 8 tiles = 16s at 0.5 t/s!
    # If checkpoint (2,0) were dropped, distance would be only 4 tiles = 8s!
    py_res, rs_res = _run_route_parity(st, sched, level_json=lvl)
    assert py_res.duration_sec >= 15.5, f"Python dropped unwaited MOVE checkpoint: {py_res.duration_sec}s"
    assert rs_res.duration_sec >= 15.5, f"Rust dropped unwaited MOVE checkpoint: {rs_res.duration_sec}s"


def test_enemy_spawned_while_crate_active_unblocks_on_crate_retreat() -> None:
    # 5x5 road. Route goes straight across row 2 from col 0 to col 4 (len 4).
    # Pre-deploy player crate at (2, 2) via script BEFORE enemy spawns? Even simpler:
    # Deploy crate at t=0 on (2,2) -> enemy spawns at t=1.0 (while crate IS active, so inherits was_detoured=True)
    # -> retreat crate at t=2.0 -> enemy is still near (0.5, 2) and must shorten back to row 2 (total ~8-9s)
    # instead of staying on the longer detour!
    grid = _road_grid(5, 5)
    # Block top & bottom rows at col 2 except row 0 (detour = 8 tiles = 16s vs direct = 4 tiles = 8s)
    for r in (1, 3, 4):
        grid[r][2] = StageTileCell(
            row=r, col=2, tile_key="tile_wall", buildable_type="RANGED", height_type="HIGHLAND", passable_mask="FLY_ONLY"
        )
    st = _make_stage("pf_unblock", grid, initial_cost=30)
    steps = tuple(SimRouteStep(float(c), 2.0, is_checkpoint=(c in (0, 4))) for c in range(5))
    sched = StageBattleSchedule(
        routes={0: SimRoute("WALK", steps, _compute_route_cum_dist(steps))},
        spawns=[SimSpawnEvent(1.0, _walker(move_speed=1.0), 0)],
        waves=(SimWaveSpec(0),),
    )
    clear_native_stage_cache()
    eng = LoadoutSimilarityEngine.from_artifacts()
    compiled, _, runes = compile_stage_native(st, use_cache=False)
    # Build schedule directly into compiled stage json? Use compile_stage_native with a minimal level_json!
    lvl = {
        "options": {"characterLimit": 8, "maxLifePoint": 5, "initialCost": 30},
        "mapData": {
            "map": [[1 if grid[r][c].tile_key == "tile_wall" else 0 for c in range(5)] for r in range(5)],
            "tiles": [
                {"tileKey": "tile_road", "buildableType": "MELEE", "heightType": "LOWLAND", "passableMask": "ALL"},
                {"tileKey": "tile_wall", "buildableType": "RANGED", "heightType": "HIGHLAND", "passableMask": "FLY_ONLY"},
            ],
        },
        "routes": [
            {
                "motionMode": "WALK",
                "allowDiagonalMove": True,
                "startPosition": {"row": 2, "col": 0},
                "endPosition": {"row": 2, "col": 4},
                "checkpoints": [],
            }
        ],
        "waves": [
            {
                "preDelay": 0.0,
                "postDelay": 0.0,
                "fragments": [
                    {
                        "preDelay": 0.0,
                        "actions": [
                            {
                                "actionType": "SPAWN",
                                "key": "pf_walker",
                                "count": 1,
                                "preDelay": 1.0,
                                "interval": 1.0,
                                "routeIndex": 0,
                            }
                        ],
                    }
                ],
            }
        ],
        "predefines": {
            "tokenCards": [
                {
                    "inst": {"characterKey": "trap_001_crate", "level": 1},
                    "initialCnt": 1,
                }
            ]
        },
    }
    st_with_e = st.model_copy(update={"enemies": StageEnemySummary(total_enemies=1, entries=[_walker(move_speed=1.0)])})
    sched_lvl = extract_battle_schedule(st_with_e, level_json=lvl)
    compiled_lvl, sched_lvl, runes_lvl = compile_stage_native(st_with_e, level_json=lvl, use_cache=False)
    rec = {
        "stage_id": "pf_unblock",
        "challenge_mode": False,
        "squad": [],
        "actions": [
            {"kind": "deploy", "unit_id": "trap_001_crate", "is_trap": True, "row": 2, "col": 2, "direction": 0},
            {
                "kind": "retreat",
                "unit_id": "trap_001_crate",
                "is_trap": True,
                "row": 2,
                "col": 2,
                "direction": 0,
                "pre_delay_sec": 2.0,
            },
        ],
    }
    ep_json, _ = compile_full_action_episode_json(
        st_with_e, rec, eng=eng, schedule=sched_lvl, runes=runes_lvl, dt=0.1
    )
    ep_obj = json.loads(ep_json)
    assert any(a["kind"] == "retreat" and a["row"] == 2 and a["col"] == 2 for a in ep_obj["script_actions"])
    rs_res = _native.run_episode(compiled_lvl, ep_json, False)
    assert rs_res.leaked_count == 1
    # Spawn at 1.0, crate retreated at ~2.0 while enemy is still on col 0 -> should re-path through (2,2) and arrive ~9-11s,
    # NOT stay on the 8-tile detour (arriving at >=17s)!
    assert rs_res.duration_sec < 12.5, f"Enemy spawned during crate did not re-path on retreat: {rs_res.duration_sec}s"


def test_tile_empty_and_highland_all_walkability_parity() -> None:
    # 3x5 road:
    # - tile_empty with passableMask="ALL" at (1,2) -> NOT walkable in Python; must match Rust!
    # - tile_acshop (HIGHLAND, passableMask="ALL") at (0,2) -> walkable in Python; must match Rust!
    # - wall at (2,2) -> NOT walkable.
    # Place a crate at (1,1) to force rerouting via (0,2) (highland ALL) vs (1,2) (empty ALL).
    grid = _road_grid(3, 5)
    grid[1][2] = StageTileCell(row=1, col=2, tile_key="tile_empty", height_type="LOWLAND", passable_mask="ALL")
    grid[0][2] = StageTileCell(
        row=0, col=2, tile_key="tile_acshop", buildable_type="ALL", height_type="HIGHLAND", passable_mask="ALL"
    )
    grid[2][2] = StageTileCell(
        row=2, col=2, tile_key="tile_wall", buildable_type="RANGED", height_type="HIGHLAND", passable_mask="FLY_ONLY"
    )
    assert _is_ground_walkable(grid[1][2]) is False
    assert _is_ground_walkable(grid[0][2]) is True

    st = _make_stage(
        "pf_walkable_flags",
        grid,
        devices=[StagePredefinedDevice(device_id="trap_001_crate", row=1, col=1, direction=0)],
    )
    steps = tuple(SimRouteStep(float(c), 1.0, is_checkpoint=(c in (0, 4))) for c in range(5))
    sched = StageBattleSchedule(
        routes={0: SimRoute("WALK", steps, _compute_route_cum_dist(steps))},
        spawns=[SimSpawnEvent(0.0, _walker(move_speed=2.0), 0)],
        waves=(SimWaveSpec(0),),
    )
    py_res, rs_res = _run_route_parity(st, sched)
    # Must walk through (0,2) (highland ALL), avoiding (1,2) (empty ALL) -> 6 tiles at 1.0 t/s = 6s
    assert 5.8 <= py_res.duration_sec <= 6.8
    assert 5.8 <= rs_res.duration_sec <= 6.8
