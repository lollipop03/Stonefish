"""Zero-dependency ctypes bridge to the C++17 tactical rollout simulator (`src/fast_sim.cpp`).

Pre-packs a `StageProfile` + `StageBattleSchedule` once into C arrays so each RL episode
only packs the 0..K placed operators and runs the entire battle inside native AVX2 C++.
Tracks gameplay complexity telemetry (`manual_skill_casts`, `min_ally_hp_ratio`, `peak_dp_wait_sec`).
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.battle_sim import StageBattleSchedule, extract_battle_schedule
from src.config import FAST_SIM_SO, PROJECT_ROOT
from src.loadout import OperatorLoadout
from src.placement import TilePlacementHint
from src.roster import UserRoster, resolve_operator_spec
from src.stage import StageProfile

FAST_SIM_CPP = PROJECT_ROOT / "src" / "fast_sim.cpp"

# Skill trigger encodings (must match src/fast_sim.cpp)
TRIGGER_AUTO_OR_PASSIVE = 0  # S0, PASSIVE, or AUTO -> 0 manual clicks
TRIGGER_MANUAL_INFINITE = 1  # MANUAL + infinite duration -> 1 click total
TRIGGER_MANUAL_TIMED = 2     # MANUAL timed/instant -> +1 click per cast


class CRouteStep(ctypes.Structure):
    _fields_ = [
        ("col", ctypes.c_float),
        ("row", ctypes.c_float),
        ("wait_sec", ctypes.c_float),
        ("teleport_jump", ctypes.c_int32),
    ]


class CRouteMeta(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_int32),
        ("length", ctypes.c_int32),
        ("is_fly", ctypes.c_int32),
    ]


class CSpawnSpec(ctypes.Structure):
    _fields_ = [
        ("spawn_time", ctypes.c_float),
        ("route_idx", ctypes.c_int32),
        ("max_hp", ctypes.c_float),
        ("atk", ctypes.c_float),
        ("defense", ctypes.c_float),
        ("res", ctypes.c_float),
        ("move_speed", ctypes.c_float),
        ("attack_interval", ctypes.c_float),
        ("range_radius", ctypes.c_float),
        ("block_cost", ctypes.c_int32),
        ("lp_reduce", ctypes.c_int32),
        ("dmg_type", ctypes.c_int32),
        ("is_aerial", ctypes.c_int32),
        ("is_stealth", ctypes.c_int32),
        ("is_ranged", ctypes.c_int32),
        ("has_revive", ctypes.c_int32),
        ("revive_hp_ratio", ctypes.c_float),
        ("revive_invuln", ctypes.c_float),
        ("splash_radius", ctypes.c_float),
        ("hp_regen", ctypes.c_float),
    ]


class CAllySpec(ctypes.Structure):
    _fields_ = [
        ("row", ctypes.c_int32),
        ("col", ctypes.c_int32),
        ("cost", ctypes.c_float),
        ("max_hp", ctypes.c_float),
        ("defense", ctypes.c_float),
        ("res", ctypes.c_float),
        ("block_cnt", ctypes.c_int32),
        ("skill_block_cnt", ctypes.c_int32),
        ("base_atk", ctypes.c_float),
        ("base_interval", ctypes.c_float),
        ("base_targets", ctypes.c_int32),
        ("base_dmg_type", ctypes.c_int32),
        ("base_splash", ctypes.c_float),
        ("skill_atk", ctypes.c_float),
        ("skill_interval", ctypes.c_float),
        ("skill_targets", ctypes.c_int32),
        ("skill_dmg_type", ctypes.c_int32),
        ("skill_splash", ctypes.c_float),
        ("sp_cost", ctypes.c_float),
        ("init_sp", ctypes.c_float),
        ("sp_mode", ctypes.c_int32),
        ("skill_trigger", ctypes.c_int32),
        ("skill_duration", ctypes.c_float),
        ("skill_dp_gain", ctypes.c_float),
        ("hp_regen", ctypes.c_float),
        ("can_hit_air", ctypes.c_int32),
        ("air_priority", ctypes.c_int32),
        ("is_heal", ctypes.c_int32),
        ("skill_is_heal", ctypes.c_int32),
        ("reveals_stealth", ctypes.c_int32),
        ("is_fast_redeploy", ctypes.c_int32),
        ("base_range_offset", ctypes.c_int32),
        ("base_range_len", ctypes.c_int32),
        ("skill_range_offset", ctypes.c_int32),
        ("skill_range_len", ctypes.c_int32),
    ]


class CStageConfig(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_int32),
        ("cols", ctypes.c_int32),
        ("max_lp", ctypes.c_int32),
        ("char_limit", ctypes.c_int32),
        ("initial_dp", ctypes.c_float),
        ("max_dp", ctypes.c_float),
        ("dp_rate", ctypes.c_float),
        ("dt", ctypes.c_float),
        ("max_time", ctypes.c_float),
    ]


class CSimResult(ctypes.Structure):
    _fields_ = [
        ("cleared", ctypes.c_int32),
        ("stars", ctypes.c_int32),
        ("life_points_left", ctypes.c_int32),
        ("max_life_points", ctypes.c_int32),
        ("enemies_killed", ctypes.c_int32),
        ("total_enemies", ctypes.c_int32),
        ("leaked_count", ctypes.c_int32),
        ("ally_deaths", ctypes.c_int32),
        ("manual_skill_casts", ctypes.c_int32),
        ("deployed_count", ctypes.c_int32),
        ("duration_sec", ctypes.c_float),
        ("damage_ratio", ctypes.c_float),
        ("total_dp_spent", ctypes.c_float),
        ("min_ally_hp_ratio", ctypes.c_float),
        ("peak_dp_wait_sec", ctypes.c_float),
    ]


@dataclass(frozen=True)
class FastSimOutcome:
    cleared: bool
    stars: int
    life_points_left: int
    max_life_points: int
    enemies_killed: int
    total_enemies: int
    leaked_count: int
    ally_deaths: int
    manual_skill_casts: int
    deployed_count: int
    duration_sec: float
    damage_ratio: float
    total_dp_spent: float
    min_ally_hp_ratio: float
    peak_dp_wait_sec: float


_LIB_CACHE: ctypes.CDLL | None = None
_LIB_MTIME: float = 0.0


def compile_fast_sim(force: bool = False, out_path: Path = FAST_SIM_SO) -> Path:
    """Compile `src/fast_sim.cpp` into a native shared library using `g++ -O3 -march=native`."""
    global _LIB_CACHE, _LIB_MTIME
    if not FAST_SIM_CPP.exists():
        raise FileNotFoundError(f"C++ simulator source missing: {FAST_SIM_CPP}")
    if (
        not force
        and out_path.exists()
        and out_path.stat().st_mtime >= FAST_SIM_CPP.stat().st_mtime
    ):
        return out_path
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("No C++ compiler (g++ / clang++) found on PATH.")
    cmd = [
        compiler,
        "-std=c++17",
        "-O3",
        "-march=native",
        "-Wall",
        "-Wextra",
        "-fno-exceptions",
        "-fno-rtti",
        "-shared",
        "-fPIC",
        str(FAST_SIM_CPP),
        "-o",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    _LIB_CACHE = None
    _LIB_MTIME = 0.0
    return out_path


def load_fast_sim_lib(auto_build: bool = False) -> ctypes.CDLL | None:
    """Load `libstonefish_sim.so` if available, rebuilding if stale when `auto_build=True`."""
    global _LIB_CACHE, _LIB_MTIME
    stale = (
        not FAST_SIM_SO.exists()
        or (FAST_SIM_CPP.exists() and FAST_SIM_SO.stat().st_mtime < FAST_SIM_CPP.stat().st_mtime)
    )
    if stale:
        if not auto_build:
            return None
        try:
            compile_fast_sim(force=True)
        except Exception:
            return None
    cur_mtime = FAST_SIM_SO.stat().st_mtime
    if _LIB_CACHE is not None and cur_mtime == _LIB_MTIME:
        return _LIB_CACHE
    lib = ctypes.CDLL(str(FAST_SIM_SO))
    lib.simulate_battle.argtypes = [
        ctypes.POINTER(CStageConfig),
        ctypes.POINTER(CRouteStep),
        ctypes.c_int32,
        ctypes.POINTER(CRouteMeta),
        ctypes.c_int32,
        ctypes.POINTER(CSpawnSpec),
        ctypes.c_int32,
        ctypes.POINTER(CAllySpec),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(CSimResult),
    ]
    lib.simulate_battle.restype = None
    _LIB_CACHE = lib
    _LIB_MTIME = cur_mtime
    return lib


def is_fast_sim_available() -> bool:
    return load_fast_sim_lib(auto_build=False) is not None


def _encode_dmg_type(raw: str) -> int:
    s = str(raw).upper()
    if "TRUE" in s or "ELEM" in s:
        return 2
    if "ART" in s:
        return 1
    return 0


def _encode_sp_mode(raw: str) -> int:
    s = str(raw).upper()
    if "ATTACK" in s:
        return 1
    if "TAKEN" in s or "DEF" in s:
        return 2
    if "PASSIVE" in s:
        return 3
    return 0


def classify_skill_trigger(loadout: OperatorLoadout) -> int:
    """Return skill trigger complexity tier: 0=AUTO/PASSIVE/S0, 1=MANUAL_INFINITE, 2=MANUAL_TIMED."""
    sk = loadout.skill
    if sk is None:
        return TRIGGER_AUTO_OR_PASSIVE
    stype = str(sk.skill_type or "MANUAL").upper()
    if stype in ("AUTO", "PASSIVE") or sk.sp_cost <= 0:
        return TRIGGER_AUTO_OR_PASSIVE
    if sk.is_infinite or sk.duration < 0:
        return TRIGGER_MANUAL_INFINITE
    return TRIGGER_MANUAL_TIMED


@dataclass(frozen=True)
class PackedAllyTemplate:
    """Immutable combat + gameplay-complexity template for an `OperatorLoadout`."""

    cost: float
    rarity: int
    max_hp: float
    defense: float
    res: float
    block_cnt: int
    skill_block_cnt: int
    base_atk: float
    base_interval: float
    base_targets: int
    base_dmg_type: int
    base_splash: float
    skill_atk: float
    skill_interval: float
    skill_targets: int
    skill_dmg_type: int
    skill_splash: float
    sp_cost: float
    init_sp: float
    sp_mode: int
    skill_trigger: int
    skill_duration: float
    skill_dp_gain: float
    hp_regen: float
    can_hit_air: int
    air_priority: int
    is_heal: int
    skill_is_heal: int
    reveals_stealth: int
    is_fast_redeploy: int


def pack_loadout_template(
    loadout: OperatorLoadout,
    roster: UserRoster | None = None,
) -> PackedAllyTemplate:
    """Convert an `OperatorLoadout` into a compact C-ready combat template using cached `loadout.cycle`."""
    op = loadout.operator
    f = loadout.features
    spec = resolve_operator_spec(op, roster) if roster is not None else None
    atk_scale = spec.atk_scale if spec is not None else 1.0
    hp_scale = spec.hp_scale if spec is not None else 1.0
    def_scale = spec.def_scale if spec is not None else 1.0

    cyc = loadout.cycle
    inact = cyc.inactive
    act = cyc.active
    sk = loadout.skill

    sub = (op.sub_profession_id or "").lower()
    is_ranged = f.get("is_ranged", 0.0) >= 0.5
    can_hit_air = int(
        is_ranged
        or f.get("can_hit_air", 0.0) >= 0.5
        or f.get("air_priority", 0.0) >= 0.5
        or sub in ("lord", "agent", "tactician", "hunter", "skybreaker", "skywalker")
    )
    air_prio = int(f.get("air_priority", 0.0) >= 0.5 or sub in ("fastshot", "hunter"))
    reveals_stealth = int(f.get("cap_stealth_reveal", 0.0) >= 0.5)
    is_fast_redeploy = int(
        f.get("cap_fast_redeploy", 0.0) >= 0.5
        or sub in ("executor", "merchant", "agent")
        or op.respawn_time <= 35
    )

    base_splash = 1.0 if sub in ("splashcaster", "aoesniper", "fortress", "bombarder") else 0.0
    skill_splash = max(base_splash, 1.1 if f.get("cap_aoe", 0.0) >= 0.5 and act.max_targets >= 3 else 0.0)
    base_blk = max(0, int(inact.inactive_block))
    sk_blk = max(0, int(act.active_block))

    sp_cost = float(sk.sp_cost) if sk is not None else 0.0
    init_sp = float(sk.init_sp) if sk is not None else 0.0
    sp_mode = _encode_sp_mode(sk.sp_type) if sk is not None else 3
    skill_trigger = classify_skill_trigger(loadout)
    sk_dur = float(sk.duration) if sk is not None and sk.duration > 0 else 0.0
    if sk is not None and (sk.is_infinite or sk.duration < 0):
        sk_dur = 999.0

    dp_gain = 0.0
    if sk is not None and f.get("cap_dp_gen", 0.0) >= 0.5:
        bb = sk.blackboard or {}
        dp_gain = float(bb.get("value", 0.0) or bb.get("cost", 0.0) or 0.0)
        if dp_gain <= 0.0:
            dp_gain = 12.0 if sub == "bearer" else (8.0 if op.profession == "PIONEER" else 4.0)

    inact_atk = (
        0.0
        if not inact.can_attack
        else max(1.0, float(inact.inactive_atk) * atk_scale * max(1, int(inact.inactive_hit_count)))
    )
    act_atk = (
        0.0
        if act.stops_attacking
        else max(1.0, float(act.active_atk_per_hit or act.active_atk) * atk_scale * max(1, int(act.hit_count)))
    )
    inact_int = max(0.20, float(inact.inactive_interval or op.base_attack_time or 1.0))
    act_int = max(0.20, float(act.active_interval or inact_int))

    return PackedAllyTemplate(
        cost=max(1.0, float(op.cost)),
        rarity=int(op.rarity),
        max_hp=max(100.0, float(inact.inactive_hp or op.effective_hp) * hp_scale),
        defense=max(0.0, float(inact.inactive_def or op.effective_def) * def_scale),
        res=max(0.0, float(inact.inactive_res or op.effective_magic_resistance)),
        block_cnt=base_blk,
        skill_block_cnt=sk_blk,
        base_atk=inact_atk,
        base_interval=inact_int,
        base_targets=max(1, int(inact.inactive_max_targets)),
        base_dmg_type=_encode_dmg_type(inact.damage_type),
        base_splash=base_splash,
        skill_atk=act_atk,
        skill_interval=act_int,
        skill_targets=max(1, int(act.max_targets)),
        skill_dmg_type=_encode_dmg_type(act.damage_type),
        skill_splash=skill_splash,
        sp_cost=sp_cost,
        init_sp=init_sp,
        sp_mode=sp_mode,
        skill_trigger=skill_trigger,
        skill_duration=sk_dur,
        skill_dp_gain=dp_gain,
        hp_regen=max(0.0, float(inact.trait_self_hps)),
        can_hit_air=can_hit_air,
        air_priority=air_prio,
        is_heal=int(inact.damage_type == "HEAL" or op.profession == "MEDIC"),
        skill_is_heal=int(act.damage_type == "HEAL" or op.profession == "MEDIC"),
        reveals_stealth=reveals_stealth,
        is_fast_redeploy=is_fast_redeploy,
    )


class PackedStageSim:
    """Pre-packed immutable C buffers for running thousands of fast rollouts on one stage."""

    def __init__(
        self,
        stage: StageProfile,
        schedule: StageBattleSchedule | None = None,
        level_json: dict[str, Any] | None = None,
        dt: float = 0.25,
    ) -> None:
        self.stage = stage
        self.schedule = schedule if schedule is not None else extract_battle_schedule(stage, level_json)
        self.rows = max(1, int(stage.tiles.rows))
        self.cols = max(1, int(stage.tiles.cols))
        self.dt = float(dt)

        route_steps_list: list[CRouteStep] = []
        route_meta_list: list[CRouteMeta] = []
        ridx_map: dict[int, int] = {}
        for orig_idx in sorted(self.schedule.routes.keys()):
            rt = self.schedule.routes[orig_idx]
            ridx_map[orig_idx] = len(route_meta_list)
            off = len(route_steps_list)
            for st in rt.steps:
                route_steps_list.append(
                    CRouteStep(
                        col=float(st.col),
                        row=float(st.row),
                        wait_sec=float(st.wait_sec),
                        teleport_jump=1 if st.teleport_jump else 0,
                    )
                )
            route_meta_list.append(
                CRouteMeta(offset=off, length=len(rt.steps), is_fly=1 if rt.motion_mode == "FLY" else 0)
            )

        sorted_spawns = sorted(self.schedule.spawns, key=lambda s: s.spawn_time)
        spawn_list: list[CSpawnSpec] = []
        for sp in sorted_spawns:
            en = sp.enemy
            dmg_t = 2 if en.deals_true_damage else (1 if en.deals_arts else 0)
            is_air = 1 if (
                en.motion == "FLY"
                or (sp.route_index in self.schedule.routes and self.schedule.routes[sp.route_index].motion_mode == "FLY")
            ) else 0
            rr = float(en.range_radius or 0.0)
            is_rng = 1 if (en.apply_way in ("RANGED", "ALL") or rr > 0.5) else 0
            spawn_list.append(
                CSpawnSpec(
                    spawn_time=float(sp.spawn_time),
                    route_idx=ridx_map.get(sp.route_index, -1),
                    max_hp=max(1.0, float(en.max_hp)),
                    atk=max(0.0, float(en.atk)),
                    defense=max(0.0, float(en.defense)),
                    res=max(0.0, float(en.magic_resistance)),
                    move_speed=max(0.05, float(en.move_speed or 0.8)),
                    attack_interval=max(0.25, float(en.base_attack_time or 2.0)),
                    range_radius=rr if is_rng else 0.0,
                    block_cost=max(0, int(en.block_cost)),
                    lp_reduce=max(1, int(en.life_point_reduce or 1)),
                    dmg_type=dmg_t,
                    is_aerial=is_air,
                    is_stealth=1 if en.is_stealth else 0,
                    is_ranged=is_rng,
                    has_revive=1 if en.has_phase_revive else 0,
                    revive_hp_ratio=float(getattr(en, "phase_revive_hp_ratio", 1.0) or 1.0),
                    revive_invuln=float(en.phase_revive_duration or 3.0),
                    splash_radius=float(en.splash_radius or 0.0),
                    hp_regen=float(en.hp_recovery_per_sec or 0.0),
                )
            )

        self._num_steps = len(route_steps_list)
        self._num_routes = len(route_meta_list)
        self._num_spawns = len(spawn_list)
        self._steps_arr = (CRouteStep * max(1, self._num_steps))(*route_steps_list)
        self._routes_arr = (CRouteMeta * max(1, self._num_routes))(*route_meta_list)
        self._spawns_arr = (CSpawnSpec * max(1, self._num_spawns))(*spawn_list)

        last_t = sorted_spawns[-1].spawn_time if sorted_spawns else 0.0
        self.last_spawn_time = float(last_t)
        self._cfg = CStageConfig(
            rows=self.rows,
            cols=self.cols,
            max_lp=max(1, int(stage.max_life_point)),
            char_limit=max(1, int(stage.character_limit)),
            initial_dp=float(stage.initial_cost),
            max_dp=float(stage.max_cost),
            dp_rate=1.0 / max(0.1, float(stage.cost_increase_time)),
            dt=self.dt,
            max_time=float(last_t + 90.0),
        )

    def run_packed(
        self,
        placements: Sequence[tuple[int, int, PackedAllyTemplate, Sequence[int], Sequence[int]]],
        *,
        lib: ctypes.CDLL | None = None,
    ) -> FastSimOutcome:
        """Run one simulation from pre-indexed `(row, col, template, base_cells, skill_cells)`."""
        so = lib if lib is not None else load_fast_sim_lib(auto_build=True)
        if so is None:
            raise RuntimeError("C++ fast_sim library is not available. Run `stonefish build-accel`.")

        n_allies = len(placements)
        flat_cells: list[int] = []
        ally_specs: list[CAllySpec] = []
        for row, col, tpl, b_cells, s_cells in placements:
            boff = len(flat_cells)
            flat_cells.extend(b_cells)
            blen = len(b_cells)
            if s_cells is b_cells:
                soff, slen = boff, blen
            else:
                soff = len(flat_cells)
                flat_cells.extend(s_cells)
                slen = len(s_cells)
            ally_specs.append(
                CAllySpec(
                    row=row,
                    col=col,
                    cost=tpl.cost,
                    max_hp=tpl.max_hp,
                    defense=tpl.defense,
                    res=tpl.res,
                    block_cnt=tpl.block_cnt,
                    skill_block_cnt=tpl.skill_block_cnt,
                    base_atk=tpl.base_atk,
                    base_interval=tpl.base_interval,
                    base_targets=tpl.base_targets,
                    base_dmg_type=tpl.base_dmg_type,
                    base_splash=tpl.base_splash,
                    skill_atk=tpl.skill_atk,
                    skill_interval=tpl.skill_interval,
                    skill_targets=tpl.skill_targets,
                    skill_dmg_type=tpl.skill_dmg_type,
                    skill_splash=tpl.skill_splash,
                    sp_cost=tpl.sp_cost,
                    init_sp=tpl.init_sp,
                    sp_mode=tpl.sp_mode,
                    skill_trigger=tpl.skill_trigger,
                    skill_duration=tpl.skill_duration,
                    skill_dp_gain=tpl.skill_dp_gain,
                    hp_regen=tpl.hp_regen,
                    can_hit_air=tpl.can_hit_air,
                    air_priority=tpl.air_priority,
                    is_heal=tpl.is_heal,
                    skill_is_heal=tpl.skill_is_heal,
                    reveals_stealth=tpl.reveals_stealth,
                    is_fast_redeploy=tpl.is_fast_redeploy,
                    base_range_offset=boff,
                    base_range_len=blen,
                    skill_range_offset=soff,
                    skill_range_len=slen,
                )
            )

        allies_arr = (CAllySpec * max(1, n_allies))(*ally_specs)
        cells_arr = (ctypes.c_int32 * max(1, len(flat_cells)))(*flat_cells)
        out = CSimResult()
        so.simulate_battle(
            ctypes.byref(self._cfg),
            self._steps_arr,
            self._num_steps,
            self._routes_arr,
            self._num_routes,
            self._spawns_arr,
            self._num_spawns,
            allies_arr,
            n_allies,
            cells_arr,
            len(flat_cells),
            ctypes.byref(out),
        )
        return FastSimOutcome(
            cleared=bool(out.cleared),
            stars=int(out.stars),
            life_points_left=int(out.life_points_left),
            max_life_points=int(out.max_life_points),
            enemies_killed=int(out.enemies_killed),
            total_enemies=int(out.total_enemies),
            leaked_count=int(out.leaked_count),
            ally_deaths=int(out.ally_deaths),
            manual_skill_casts=int(out.manual_skill_casts),
            deployed_count=int(out.deployed_count),
            duration_sec=float(out.duration_sec),
            damage_ratio=float(out.damage_ratio),
            total_dp_spent=float(out.total_dp_spent),
            min_ally_hp_ratio=float(out.min_ally_hp_ratio),
            peak_dp_wait_sec=float(out.peak_dp_wait_sec),
        )

    def run_hints(
        self,
        hints: Sequence[TilePlacementHint],
        *,
        roster: UserRoster | None = None,
        template_cache: dict[str, PackedAllyTemplate] | None = None,
    ) -> FastSimOutcome:
        """Convenience wrapper accepting `TilePlacementHint` objects."""
        packed = []
        cols = self.cols
        for h in hints:
            lid = h.loadout.loadout_id
            if template_cache is not None and lid in template_cache:
                tpl = template_cache[lid]
            else:
                tpl = pack_loadout_template(h.loadout, roster=roster)
                if template_cache is not None:
                    template_cache[lid] = tpl
            b_flat = [r * cols + c for r, c in h.base_range_cells]
            s_flat = (
                b_flat
                if h.skill_range_cells == h.base_range_cells
                else [r * cols + c for r, c in h.skill_range_cells]
            )
            packed.append((h.row, h.col, tpl, b_flat, s_flat))
        return self.run_packed(packed)
