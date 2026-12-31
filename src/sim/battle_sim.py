"""Lightweight 0.2s-tick tactical Arknights battle simulator for placement & squad verification.

Simulates real stage waves from `level_*.json` over the obstacle-avoiding tile grid with:
  - Exact DP economy (`initialCost`, `costIncreaseTime`, Vanguard DP generation) & smart auto-deploy
  - Enemy movement along real Dijkstra ground paths & `WAIT_FOR_SECONDS` / `DISAPPEAR`->`APPEAR` teleports
  - Ground blocking (`block_cnt`), enemy ranged aggro (last-deployed taunt + grass/smog camouflage)
  - Exact Arknights Physical / Arts / True damage formulas, healing, and skill SP/duration cycles
  - Summons, Tactician reinforcement points, Traps, Support Devices, and `stage.character_limit`
  - Common mechanics: Stealth + Reveal, Silence vs Death Explosion, Shift into Pits, Boss Phase 2 Revive,
    and Tile Effects (`tile_defup`, `tile_healing`, `tile_gazebo`, `tile_volcano`/`tile_infection`, `tile_corrosion`)
  - Compact `SimFrameSnapshot` timeline for live 3D playback inside `InteractiveMapCanvas`.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.ml.active_learner import (
    TilePlacementHint,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
)
from src.operators.combat import evaluate_loadout_cycle
from src.core.config import DATA_DIR
from src.core.ranges import (
    AutoSpawnTokenSpec,
    get_range_offsets_by_id,
    project_range_to_grid,
    resolve_auto_spawn_token_spec,
)
from src.core.roster import RosterEntry, UserRoster, resolve_operator_spec
from src.sim.stage import (
    HAZARD_TILE_KEYS,
    StageEnemyEntry,
    StageProfile,
    StageRepository,
    _find_ground_path,
    infer_ground_routes_from_grid,
)

from src.sim.battle_sim_models import (  # noqa: F401
    BLOCK_ENGAGE_RADIUS,
    BLOCK_STOP_OFFSET,
    CAMOUFLAGE_TILE_KEYS,
    RETREAT_POLICY_OPTIONS,
    SHIFT_DIR_VECTORS,
    SHIFT_FRICTION_ACCEL,
    SHIFT_PULL_TABLE,
    SHIFT_PUSH_TABLE,
    SKILL_TIMING_OPTIONS,
    BattleSimResult,
    PlacementOptimizationResult,
    SimEvent,
    SimFrameAlly,
    SimFrameBlast,
    SimFrameEnemy,
    SimFrameSnapshot,
    SimRoute,
    SimRouteStep,
    SimSpawnEvent,
    SimWaveSpec,
    StageBattleSchedule,
    StageRuneModifiers,
    _calc_damage,
    _enemy_in_ally_cells,
    _enemy_tile_rc,
    _segment_circle_entry,
    _sim_objective,
    compute_clear_speed_bonus,
    compute_sim_total_score,
)

_ROADBLOCK_DEVICE_IDS: tuple[str, ...] = (
    "trap_001_crate",
    "trap_027_stone",
    "trap_043_dupilr",
    "trap_141_sheltr",
    "trap_032_mound",
    "trap_020_roadblock",
    "trap_272_nomstn",
    "trap_097_hstone",
)


def _compute_route_cum_dist(steps: Sequence[SimRouteStep]) -> tuple[float, ...]:
    """Precompute exact continuous Euclidean remaining path distance from each step to goal."""
    n = len(steps)
    if n == 0:
        return ()
    dists = [0.0] * n
    for i in range(n - 2, -1, -1):
        nxt = steps[i + 1]
        seg = 0.0 if nxt.teleport_jump else math.hypot(nxt.col - steps[i].col, nxt.row - steps[i].row)
        dists[i] = dists[i + 1] + seg
    return tuple(dists)


_PROF_BIT_NAMES: tuple[tuple[int, str], ...] = (
    (1, "PIONEER"),
    (2, "WARRIOR"),
    (4, "TANK"),
    (8, "SNIPER"),
    (16, "CASTER"),
    (32, "MEDIC"),
    (64, "SUPPORT"),
    (128, "SPECIAL"),
)


def _decode_profession_mask(raw_pmask: Any) -> str:
    """Decode Arknights `professionMask` (integer bitmask or string) into 'ALL' or pipe-separated profession names."""
    if raw_pmask is None:
        return "ALL"
    s = str(raw_pmask).strip().upper()
    if s in ("", "ALL", "NONE", "1023", "255"):
        return "ALL"
    if s.isdigit():
        bits = int(s)
        if bits <= 0 or (bits & 255) == 255:
            return "ALL"
        profs = [pname for bit, pname in _PROF_BIT_NAMES if bits & bit]
        return "|".join(profs) if profs else "ALL"
    return s


def _matches_profession_mask(pmask: str, profession: str) -> bool:
    if not pmask or pmask == "ALL":
        return True
    if "|" in pmask:
        return profession in pmask.split("|")
    return pmask == profession


# Cosmetic / UI-only runes & globalBuffs that have zero effect on battle simulation.
# Still recorded in `StageRuneModifiers.soft_unhandled_runes` for CLI visibility,
# but excluded from GUI solid warnings.
COSMETIC_RUNE_KEYS: frozenset[str] = frozenset(
    {
        "level_bgm_change",
        "level_camera_change",
        "level_ui_hide",
        "level_forbid_dialog",
        "level_forbid_pause",
        "level_forbid_speed",
        "level_hide_stage_name",
        "level_disable_auto_battle",
        "level_ban_char_skill_hint",
        "global_forbid_pause",
        # Non-combat logging / metadata env_gbuff keys
        "act2break_napkgt_log",
        "act49side_enemy_report_info",
        "act49side_character_report_born",
        "act44side_enemy_fall_down_grade",
        "common_char_melee_built",
        "cooperate_get_branch",
    }
)


def _parse_stage_runes(
    level_json: dict[str, Any] | None,
    *,
    challenge_mode: bool = False,
    map_rows: int = 0,
) -> StageRuneModifiers:
    """Parse stage-wide `runes` & `globalBuffs` from `level_*.json` (Normal + optional FOUR_STAR/SIX_STAR Challenge Mode)."""
    if not level_json:
        return StageRuneModifiers()
    allowed_masks = {"ALL", "NORMAL", "THREE_STAR"}
    if challenge_mode:
        allowed_masks.add("FOUR_STAR")
        allowed_masks.add("SIX_STAR")

    g_lp: int | None = None
    cost_mul = 1.0
    init_cost_add = 0.0
    max_cost_ov: float | None = None
    placable_delta = 0
    c_hp = 1.0
    c_atk = 1.0
    c_def = 1.0
    c_hp_add = 0.0
    c_atk_add = 0.0
    c_def_add = 0.0
    c_respawn = 1.0
    c_respawn_add = 0.0
    forbid_locs: set[tuple[int, int]] = set()
    excl_cids: set[str] = set()
    excl_profs: set[str] = set()
    cost_rules: list[tuple[str, str, float]] = []
    cost_add_rules: list[tuple[str, str, float]] = []
    blk_rules: list[tuple[str, str, int]] = []
    skill_cd_rules: list[tuple[str, str, str, float]] = []
    attr_mul_rules: list[tuple[str, str, str, str, float]] = []
    attr_add_rules: list[tuple[str, str, str, str, float]] = []
    g_squad_limit: int | None = None
    tok_cnt_deltas: list[tuple[str, int]] = []
    ally_sp_mul = 1.0
    deploy_dmg_ratio = 0.0
    e_mul: dict[str, dict[str, float]] = {}
    e_add: dict[str, dict[str, float]] = {}
    e_rng: dict[str, float] = {}
    e_wt_add: dict[str, int] = {}
    e_sk_cd_mul: dict[str, float] = {}
    e_sk_init_cd_mul: dict[str, float] = {}
    e_boom_mul = 1.0
    e_bb_add: dict[str, dict[str, float]] = {}
    e_bb_mul: dict[str, dict[str, float]] = {}
    e_replace: dict[str, str] = {}
    e_dyn_ab: dict[str, list[str]] = {}
    e_skill_rad_mul: dict[str, float] = {}
    tile_bb_mul: dict[str, dict[str, float]] = {}
    tile_bb_add: dict[str, dict[str, float]] = {}
    tile_bb_assign: dict[str, dict[str, float]] = {}
    tile_bb_loc_mul: dict[tuple[int, int], dict[str, float]] = {}
    tile_bb_loc_add: dict[tuple[int, int], dict[str, float]] = {}
    tile_bb_loc_assign: dict[tuple[int, int], dict[str, float]] = {}
    night_map_env = False
    magic_circuit_env = False
    magic_circuit_out_sp_ratio = -0.5
    magic_circuit_in_sp_ratio = 0.5
    avalanche_env = False
    avalanche_enemy_dmg = 5000.0
    avalanche_char_dmg_fail = 5000.0
    avalanche_char_dmg_ok = 750.0
    avalanche_stun_sec = 10.0
    avalanche_char_sp = 3.0
    steam_env = False
    steam_ally_dmg_res = 0.75
    steam_pink_ally_dps = 0.0
    steam_pink_ep = 350.0
    steam_pink_enemy_dmg_scale = 1.5
    carnival_env = False
    fountain_env = False
    audio_phases: list[tuple[int, float]] = []
    prism_env = False
    prism_enemy_aspd_debuff = -60.0
    babel_env = False
    babel_stun_sec = 10.0
    mujica_light_env = False
    mujica_light_duration = 75.0
    mujica_ally_aspd_buff = 0.0
    mujica_enemy_aspd_buff = 0.0
    mujica_enemy_ms_buff = 0.0
    print_env = False
    print_init_cd = 25.0
    print_cd = 40.0
    print_enemy_dmg = 3000.0
    print_ally_dmg = 1000.0
    forest_env = False
    theater_env = False
    theater_speed_scale = 0.1
    fate_env = False
    fate_init_score = 0.0
    fate_total_score = 200.0
    fate_duration = 35.0
    fate_respawn_mult = 0.1
    fate_sp_bonus = 100.0
    fate_cost_delta = -99.0
    sleep_env = False
    enemy_cancelable_def_buff = 0.0
    main16_env = False
    farm_pollute_env = False
    farm_regen_hps = 50.0
    farm_blight_dps = 20.0
    farm_init_polluted: list[tuple[int, int]] = []
    dyn_max_cost_init = 0.0
    dyn_max_cost_ceil = 0.0
    enabled_hg: set[str] = set()
    disabled_hg: set[str] = set()
    predef_overrides: dict[str, bool] = {}
    unhandled_solid: list[str] = []
    unhandled_soft: list[str] = []
    stub_runes_list: list[str] = []

    def _record_unhandled(rkey: str, *, force_soft: bool = False) -> None:
        if not rkey:
            return
        base_key = rkey.split("(", 1)[0]
        if force_soft or base_key in COSMETIC_RUNE_KEYS:
            if rkey not in unhandled_soft:
                unhandled_soft.append(rkey)
        else:
            if rkey not in unhandled_solid:
                unhandled_solid.append(rkey)

    def _record_stub(rkey: str) -> None:
        if not rkey:
            return
        if rkey not in stub_runes_list:
            stub_runes_list.append(rkey)

    for r in level_json.get("runes") or []:
        if not isinstance(r, dict):
            continue
        mask = str(r.get("difficultyMask") or "ALL").upper()
        if mask not in allowed_masks:
            continue
        key = str(r.get("key") or "")
        pmask = _decode_profession_mask(r.get("professionMask"))
        bmask = str(r.get("buildableMask") or "ALL").upper()
        bb_num: dict[str, float] = {}
        bb_str: dict[str, str] = {}
        raw_bb = r.get("blackboard")
        if isinstance(raw_bb, dict):
            for bk_raw, bv_raw in raw_bb.items():
                bk = str(bk_raw).lower()
                if isinstance(bv_raw, str):
                    if bv_raw.strip():
                        bb_str[bk] = bv_raw.strip()
                elif bv_raw is not None:
                    try:
                        bb_num[bk] = float(bv_raw)
                    except (TypeError, ValueError):
                        pass
        else:
            for item in raw_bb or []:
                if isinstance(item, dict) and item.get("key") is not None:
                    bk = str(item["key"]).lower()
                    try:
                        bb_num[bk] = float(item.get("value") or 0.0)
                    except (TypeError, ValueError):
                        pass
                    if item.get("valueStr"):
                        bb_str[bk] = str(item["valueStr"]).strip()
        target_eid = bb_str.get("enemy", "")

        if key in ("global_lifepoint", "gbuff_lifepoint") and bb_num.get("value", 0.0) > 0.0:
            g_lp = max(1, int(round(bb_num["value"])))
        elif key in ("global_cost_recovery_mul", "cbuff_cost_recovery"):
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            if sc > 0.05:
                cost_mul *= sc
        elif key in ("global_initial_cost_add", "cbuff_initial_cost"):
            init_cost_add += bb_num.get("value", bb_num.get("cost", 0.0))
        elif key == "cbuff_max_cost":
            # Static max-cost cap (e.g. CC/challenge runes) or Ch.12 dynamic expanding cap (`max_cost_ceil > max_cost`).
            mc_v = bb_num.get("max_cost") or bb_num.get("value") or 0.0
            mc_ceil = bb_num.get("max_cost_ceil") or 0.0
            if mc_v > 0.0 and not (mc_ceil > mc_v):
                max_cost_ov = mc_v
            elif mc_ceil > mc_v and mc_v > 0.0:
                dyn_max_cost_init = mc_v
                dyn_max_cost_ceil = mc_ceil
        elif key in ("global_placable_char_num_add", "gbuff_placable_char_num"):
            placable_delta += int(round(bb_num.get("value", 0.0)))
        elif key == "global_forbid_location":
            loc_str = bb_str.get("location", "")
            for m_rc in re.finditer(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", loc_str):
                u_r, u_c = int(m_rc.group(1)), int(m_rc.group(2))
                top_r = (map_rows - 1 - u_r) if map_rows > 0 else u_r
                if top_r >= 0 and u_c >= 0:
                    forbid_locs.add((top_r, u_c))
        elif key in ("char_exclude", "cbuff_excluded"):
            ch_s = bb_str.get("char", "")
            if ch_s:
                for cid_x in ch_s.split("|"):
                    if cid_x.strip():
                        excl_cids.add(cid_x.strip())
            elif pmask != "ALL":
                for p_part in pmask.split("|"):
                    if p_part:
                        excl_profs.add(p_part)
        elif key in ("char_cost_mul", "cbuff_char_cost"):
            sc = bb_num.get("scale", 1.0)
            if sc > 0.05 and abs(sc - 1.0) > 1e-4:
                cost_rules.append((pmask, bmask, sc))
        elif key == "char_cost_add":
            dv_c = bb_num.get("value", bb_num.get("cost", 0.0))
            if abs(dv_c) > 1e-4:
                cost_add_rules.append((pmask, bmask, dv_c))
        elif key == "char_blockcnt_add":
            dv = int(round(bb_num.get("value", 0.0)))
            if dv != 0:
                blk_rules.append((pmask, bmask, dv))
        elif key in ("char_respawntime_mul", "cbuff_respawn_time"):
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            if sc > 0.05:
                c_respawn *= sc
        elif key == "char_respawntime_add":
            c_respawn_add += bb_num.get("value", 0.0)
        elif key in ("char_attribute_mul", "char_attribute_mulkkk", "cbuff_attribute"):
            c_filt_a = bb_str.get("char", bb_str.get("character", "")).strip()
            is_global_all = (pmask == "ALL" and bmask == "ALL" and not c_filt_a)
            for attr in ("max_hp", "atk", "def", "attack_speed", "magic_resistance"):
                v_a = bb_num.get(attr, 0.0)
                if v_a > 0.0 and abs(v_a - 1.0) > 1e-6:
                    if is_global_all and attr in ("max_hp", "atk", "def"):
                        if attr == "max_hp":
                            c_hp *= v_a
                        elif attr == "atk":
                            c_atk *= v_a
                        else:
                            c_def *= v_a
                    else:
                        attr_mul_rules.append((pmask, bmask, c_filt_a, attr, v_a))
        elif key == "char_attribute_add":
            c_filt_a = bb_str.get("char", bb_str.get("character", "")).strip()
            is_global_all = (pmask == "ALL" and bmask == "ALL" and not c_filt_a)
            for attr in ("max_hp", "atk", "def", "attack_speed", "magic_resistance"):
                v_a = bb_num.get(attr, 0.0)
                if abs(v_a) > 1e-6:
                    if is_global_all and attr in ("max_hp", "atk", "def"):
                        if attr == "max_hp":
                            c_hp_add += v_a
                        elif attr == "atk":
                            c_atk_add += v_a
                        else:
                            c_def_add += v_a
                    else:
                        attr_add_rules.append((pmask, bmask, c_filt_a, attr, v_a))
        elif key == "global_squad_num_limit":
            sq_v = int(round(bb_num.get("value", 0.0)))
            if sq_v > 0:
                g_squad_limit = sq_v
            _record_stub(key)
        elif key in ("cbuff_token_initial_cnt", "global_token_cnt_add"):
            t_cid = bb_str.get("char", bb_str.get("token", "")).strip()
            t_dv = int(round(bb_num.get("value", 0.0)))
            if t_cid and t_dv != 0:
                tok_cnt_deltas.append((t_cid, t_dv))
        elif key in ("enemy_attribute_mul", "ebuff_attribute"):
            bucket = e_mul.setdefault(target_eid, {})
            for attr in ("max_hp", "atk", "def", "magic_resistance", "move_speed", "attack_speed"):
                v = bb_num.get(attr, 0.0)
                if v > 0.0:
                    bucket[attr] = bucket.get(attr, 1.0) * v
        elif key == "enemy_attribute_add":
            bucket = e_add.setdefault(target_eid, {})
            for attr in ("max_hp", "atk", "def", "magic_resistance", "move_speed", "attack_speed"):
                v = bb_num.get(attr, 0.0)
                if v != 0.0:
                    bucket[attr] = bucket.get(attr, 0.0) + v
        elif key in ("enemy_attackradius_mul", "ebuff_attack_radius"):
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            if sc > 0.1:
                e_rng[target_eid] = e_rng.get(target_eid, 1.0) * sc
        elif key in (
            "enemy_talent_blackb_mul",
            "enemy_skill_blackb_mul",
            "enemy_talent_blackb_add",
            "enemy_skill_blackb_add",
            "ebuff_talent_blackb_mul",
            "enemy_talent_blackb_max",
        ):
            is_add = key in ("enemy_talent_blackb_add", "enemy_skill_blackb_add")
            is_max = key == "enemy_talent_blackb_max"
            matched_bb = False
            e_targets = [x.strip() for x in target_eid.split("|") if x.strip()] if target_eid else [""]
            for bk, bv in bb_num.items():
                if bk in ("enemy", "rune_alias", "skill"):
                    continue
                if (not is_add) and (not is_max) and "boom" in bk and "atk_scale" in bk and bv > 0.1:
                    e_boom_mul *= bv
                    matched_bb = True
                    continue
                norm_f = ""
                if "damage_resistance" in bk:
                    norm_f = "damage_reduction"
                elif "ep_damage_ratio" in bk:
                    norm_f = "ep_damage_ratio"
                elif "drown.damage" in bk:
                    norm_f = "drown_dps"
                elif "heal_scale" in bk:
                    norm_f = "heal_scale"
                elif "atk_scale" in bk:
                    norm_f = "skill_atk_scale"
                elif "move_speed" in bk:
                    norm_f = "move_speed"
                elif "attack_speed" in bk:
                    norm_f = "attack_speed"
                elif "max_hp" in bk:
                    norm_f = "max_hp"
                elif bk.endswith(".atk") or bk == "atk":
                    norm_f = "atk"
                elif "magic_resistance" in bk:
                    norm_f = "magic_resistance"
                elif bk.endswith(".def") or bk == "def":
                    norm_f = "defense"
                elif "range_radius" in bk:
                    norm_f = "range_radius"
                elif "shield" in bk or "dynamic" in bk or "shield_add_rate" in bk or "circleshield" in bk:
                    norm_f = "barrier_hp"
                elif "cooldown" in bk:
                    norm_f = "cooldown"
                elif "duration" in bk or "unmove" in bk or "sleep" in bk or "interval" in bk:
                    norm_f = "duration"
                elif "stun" in bk:
                    norm_f = "stun"
                elif "deathrattle.cnt" in bk or "deadspawn.cnt" in bk:
                    norm_f = "death_spawn_count"
                elif "summon.cnt" in bk:
                    norm_f = "summon_count"
                elif bk == "dist" or bk.endswith(".dist"):
                    norm_f = "blink_dist"
                elif "polluted_damage" in bk:
                    norm_f = "ep_damage_ratio"
                elif bk in ("periodic_damage.damage", "bleed.hp_ratio", "bleed.damage"):
                    norm_f = "hp_recovery_per_sec"
                elif bk == "sp" or bk.endswith(".sp"):
                    norm_f = "cooldown"
                elif "attack@def" in bk:
                    norm_f = "defense"
                elif "damage_scale" in bk or bk == "damage" or "boom_atk" in bk:
                    norm_f = "skill_atk_scale"
                elif "attack@cnt" in bk or "add_count" in bk:
                    norm_f = "death_spawn_count"
                elif (
                    bk.endswith(".value")
                    or "hp_ratio" in bk
                    or "max_cost" in bk
                    or "max_respawn_cnt" in bk
                    or "extra_value" in bk
                    or bk == "hit_value"
                    or bk.endswith(".hit_value")
                    or bk in ("force", "boom_value_ally", "blockee_value", "key")
                ):
                    matched_bb = True
                    continue
                if norm_f:
                    matched_bb = True
                    if is_max:
                        # Max-floor tuning (e.g. Rush.move_speed >= 0.5): store in e_bb_add only if additive isn't distorting; skip safely for move_speed
                        if norm_f == "move_speed" and bv > 0.0:
                            for one_eid in e_targets:
                                bkt = e_bb_add.setdefault(one_eid, {})
                                bkt[norm_f] = max(bkt.get(norm_f, 0.0), bv * 0.25)
                    else:
                        store = e_bb_add if is_add else e_bb_mul
                        for one_eid in e_targets:
                            bkt = store.setdefault(one_eid, {})
                            bkt[norm_f] = (bkt.get(norm_f, 0.0) + bv) if is_add else (bkt.get(norm_f, 1.0) * bv)
            if not matched_bb:
                _record_unhandled(key)
        elif key == "env_system_new":
            env_k = bb_str.get("key", "").strip()
            if env_k == "env_037_act46side":
                avalanche_env = True
                avalanche_enemy_dmg = max(0.0, bb_num.get("enemy_avalanche_damage", 5000.0))
                avalanche_char_dmg_fail = max(0.0, bb_num.get("char_avalanche_damage_fail", 5000.0))
                avalanche_char_dmg_ok = max(0.0, bb_num.get("char_avalanche_damage_success", 750.0))
                avalanche_stun_sec = max(0.0, bb_num.get("stun", 10.0))
                avalanche_char_sp = max(0.0, bb_num.get("char_sp", 3.0))
            elif env_k == "env_007_act27side":
                steam_env = True
                steam_ally_dmg_res = min(0.90, max(0.0, bb_num.get("damage_resistance", 0.75)))
                steam_pink_ally_dps = max(0.0, bb_num.get("ally_damage", 250.0) / 5.0)
                steam_pink_ep = max(0.0, bb_num.get("ep_damage", 350.0))
                steam_pink_enemy_dmg_scale = max(1.0, bb_num.get("damage_scale", 1.5))
            elif env_k == "env_020_act38side":
                carnival_env = True
            elif env_k == "env_040_act48side":
                fountain_env = True
            elif env_k == "env_008_act29side_audio_type_switcher":
                for _ait in r.get("blackboard") or []:
                    if not isinstance(_ait, dict):
                        continue
                    _ak = str(_ait.get("key") or "").lower()
                    if _ak in ("none", "enthusiastic", "depressed"):
                        _amode = 0 if _ak == "none" else (1 if _ak == "enthusiastic" else 2)
                        try:
                            _adur = float(_ait.get("value") or 0.0)
                        except (TypeError, ValueError):
                            _adur = 0.0
                        if _adur > 0.0:
                            audio_phases.append((_amode, _adur))
            elif env_k == "env_act44side_level_ctrl":
                fate_env = True
                fate_init_score = max(0.0, bb_num.get("init_score", 0.0))
                fate_total_score = max(50.0, bb_num.get("total_score", 200.0))
                fate_duration = max(5.0, bb_num.get("duration", 35.0))
                fate_respawn_mult = max(0.05, 1.0 + bb_num.get("respawn_dec_racio", -0.9))
                fate_sp_bonus = max(0.0, bb_num.get("sp", 100.0))
                fate_cost_delta = bb_num.get("cost", -99.0)
            elif env_k == "env_act42side_level_ctrl":
                sleep_env = True
            elif env_k == "env_v066_mainline16_ctrl":
                main16_env = True
            elif env_k == "env_010_act31side_pollute":
                farm_pollute_env = True
                farm_regen_hps = max(0.0, bb_num.get("hp_recovery_per_sec", 50.0))
                farm_blight_dps = max(0.0, bb_num.get("basic_damage", 20.0))
                raw_init_p = bb_str.get("init_pollut_value", "").strip()
                if raw_init_p:
                    for part_p in re.split(r"[|;]", raw_init_p):
                        part_p = part_p.strip()
                        if not part_p or ":" not in part_p:
                            continue
                        coord_s, val_s = part_p.split(":", 1)
                        try:
                            if float(val_s) > 0.0 and "," in coord_s:
                                rp_s, cp_s = coord_s.split(",", 1)
                                pr_raw = int(float(rp_s.strip()))
                                pc_raw = int(float(cp_s.strip()))
                                top_pr = (map_rows - 1 - pr_raw) if map_rows > 0 else pr_raw
                                farm_init_polluted.append((top_pr, pc_raw))
                        except (TypeError, ValueError):
                            pass
            elif env_k in (
                "env_005_mainline12_sightSystem",
                "env_v060_mainline15_prtsCtrl",
                "env_035_act1break_boss[hud]",
                "env_038_act47side",
                "env_044_act51side",
                "env_039_act50side",
                "env_v073_mainline17_ctrl",
                "env_v073_mainline17_boss_ctrl",
                "env_v050_mainline14_lrdeadP2Ctrl",
                "env_006_act25side_extra",
                "env_008_lightning_ally_enemy",
                "env_023_act1arcade_car_buff",
                "env_v074_football_cup_mgr",
            ):
                _record_stub(f"env_system_new({env_k})")
            elif env_k == "env_017_act35side":
                prism_env = True
                if "attack_speed" in bb_num:
                    prism_enemy_aspd_debuff = min(prism_enemy_aspd_debuff, float(bb_num["attack_speed"]))
            elif env_k == "env_012_act33side":
                babel_env = True
                babel_stun_sec = max(1.0, float(bb_num.get("stun_duration", 10.0)))
            elif env_k == "env_034_act45side_light":
                mujica_light_env = True
                mujica_light_duration = max(10.0, float(bb_num.get("duration", 75.0)))
            elif env_k in ("env_037_act49side_print_manager", "env_040_act49side_boss_manager"):
                print_env = True
                if "print_initial_sp" in bb_num:
                    print_init_cd = max(1.0, float(bb_num["print_initial_sp"]))
                if "print_sp" in bb_num:
                    print_cd = max(5.0, float(bb_num["print_sp"]))
                if "print_dmg_to_enemy" in bb_num:
                    print_enemy_dmg = max(0.0, float(bb_num["print_dmg_to_enemy"]))
                if "print_dmg_to_ally" in bb_num:
                    print_ally_dmg = max(0.0, float(bb_num["print_dmg_to_ally"]))
            elif env_k in ("env_026_act41side", "env_028_act41side_boss"):
                forest_env = True
                _record_stub(f"env_system_new({env_k})")
            elif env_k == "env_031_act43side":
                theater_env = True
                theater_speed_scale = max(0.0, float(bb_num.get("speed_scale", 0.1)))
                _record_stub(f"env_system_new({env_k})")
            else:
                _record_unhandled(f"env_system_new({env_k})" if env_k else key)
        elif key in ("env_gbuff_new", "env_gbuff_new_with_verify"):
            gb_k = bb_str.get("key", "").strip()
            if gb_k == "defense_buff_add_if_cancelable_buff[enemy]":
                enemy_cancelable_def_buff = max(enemy_cancelable_def_buff, bb_num.get("def", 100.0) or 100.0)
            elif gb_k in (
                "cooperate_get_branch",
                "act44side_enemy_fall_down_grade",
                "common_char_melee_built",
                "act49side_enemy_report_info",
                "act49side_character_report_born",
                "act2break_napkgt_log",
            ):
                _record_unhandled(f"{key}({gb_k})", force_soft=True)
            elif gb_k in (
                "mainline16_enemy_target_free",
                "act45side_mujica_special",
                "character_not_withdrawable",
            ):
                _record_stub(f"{key}({gb_k})")
            elif gb_k == "act45side_enemy_global_buff":
                if bb_num.get("attack_speed", 0.0) != 0.0:
                    mujica_enemy_aspd_buff = max(mujica_enemy_aspd_buff, float(bb_num["attack_speed"]))
                if bb_num.get("move_speed", 0.0) != 0.0:
                    mujica_enemy_ms_buff = max(mujica_enemy_ms_buff, float(bb_num["move_speed"]))
            elif gb_k == "act45side_ally_global_buff":
                if bb_num.get("attack_speed", 0.0) != 0.0:
                    mujica_ally_aspd_buff = max(mujica_ally_aspd_buff, float(bb_num["attack_speed"]))
            elif gb_k == "sp_recovery_reduction":
                ally_sp_mul *= max(0.1, 1.0 + float(bb_num.get("sp_recover_ratio", -0.3)))
            elif gb_k == "deploy_damage":
                deploy_dmg_ratio = max(deploy_dmg_ratio, abs(float(bb_num.get("hp_ratio", 0.0))))
                _record_stub(f"{key}({gb_k})")
            elif gb_k == "heal_scale":
                _record_stub(f"{key}({gb_k})")
            else:
                # Generic stat-modifier env_gbuff_new handling
                matched_gb = False
                for attr in ("max_hp", "atk", "def", "magic_resistance", "move_speed", "attack_speed"):
                    if attr in bb_num and bb_num[attr] != 0.0:
                        if "enemy" in gb_k:
                            bkt = e_add.setdefault(target_eid, {}) if abs(bb_num[attr]) > 2.5 else e_mul.setdefault(target_eid, {})
                            bkt[attr] = (bkt.get(attr, 0.0) + bb_num[attr]) if abs(bb_num[attr]) > 2.5 else (bkt.get(attr, 1.0) * (1.0 + bb_num[attr]))
                            matched_gb = True
                if not matched_gb:
                    _record_unhandled(f"{key}({gb_k})" if gb_k else key, force_soft=key == "env_gbuff_new_with_verify")
        elif key == "level_hidden_group_enable":
            hg_k = bb_str.get("key", "").strip()
            if hg_k:
                enabled_hg.add(hg_k)
        elif key == "level_hidden_group_disable":
            hg_k = bb_str.get("key", "").strip()
            if hg_k:
                disabled_hg.add(hg_k)
        elif key in ("enemy_weight_add", "ebuff_weight"):
            dw = int(round(bb_num.get("value", bb_num.get("mass_level", 0.0))))
            if dw != 0:
                e_targets = [x.strip() for x in target_eid.split("|") if x.strip()] if target_eid else [""]
                for one_eid in e_targets:
                    e_wt_add[one_eid] = e_wt_add.get(one_eid, 0) + dw
        elif key in ("enemy_skill_cd_mul", "ebuff_skill_cd"):
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            if sc > 0.05 and abs(sc - 1.0) > 1e-4:
                e_targets = [x.strip() for x in target_eid.split("|") if x.strip()] if target_eid else [""]
                for one_eid in e_targets:
                    e_sk_cd_mul[one_eid] = e_sk_cd_mul.get(one_eid, 1.0) * sc
        elif key == "enemy_skill_init_cd_mul":
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            if sc > 0.05 and abs(sc - 1.0) > 1e-4:
                e_targets = [x.strip() for x in target_eid.split("|") if x.strip()] if target_eid else [""]
                for one_eid in e_targets:
                    e_sk_init_cd_mul[one_eid] = e_sk_init_cd_mul.get(one_eid, 1.0) * sc
        elif key == "level_predefines_enable":
            for it_p in r.get("blackboard") or []:
                if isinstance(it_p, dict) and it_p.get("key") is not None:
                    pk_raw = str(it_p["key"]).strip()
                    if pk_raw:
                        try:
                            predef_overrides[pk_raw] = float(it_p.get("value") or 0.0) >= 0.5
                        except (TypeError, ValueError):
                            pass
        elif key == "level_enemy_replace":
            src_eid = bb_str.get("key", "").strip()
            dst_eid = bb_str.get("value", "").strip()
            if src_eid and dst_eid:
                e_replace[src_eid] = dst_eid
        elif key == "enemy_dynamic_ability_new":
            ab_k = bb_str.get("key", "").strip().lower()
            if ab_k:
                e_targets = [x.strip() for x in target_eid.split("|") if x.strip()] if target_eid else [""]
                for one_eid in e_targets:
                    e_dyn_ab.setdefault(one_eid, []).append(ab_k)
        elif key in ("enemy_skill_radius_mul", "ebuff_skill_radius"):
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            if sc > 0.05 and abs(sc - 1.0) > 1e-4:
                e_targets = [x.strip() for x in target_eid.split("|") if x.strip()] if target_eid else [""]
                for one_eid in e_targets:
                    e_skill_rad_mul[one_eid] = e_skill_rad_mul.get(one_eid, 1.0) * sc
        elif key in ("map_tile_blackb_mul", "map_tile_blackb_add", "map_tile_blackb_assign"):
            t_raw = bb_str.get("tile", "").strip()
            loc_raw = bb_str.get("location", "").strip()
            t_targets = [x.strip() for x in t_raw.split("|") if x.strip()] if t_raw else [""]
            loc_targets: list[tuple[int, int]] = []
            if loc_raw:
                for m_rc in re.finditer(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", loc_raw):
                    u_r, u_c = int(m_rc.group(1)), int(m_rc.group(2))
                    top_r = (map_rows - 1 - u_r) if map_rows > 0 else u_r
                    if top_r >= 0 and u_c >= 0:
                        loc_targets.append((top_r, u_c))
            if loc_targets:
                tl_store = (
                    tile_bb_loc_mul
                    if key == "map_tile_blackb_mul"
                    else (tile_bb_loc_add if key == "map_tile_blackb_add" else tile_bb_loc_assign)
                )
                for tbk, tbv in bb_num.items():
                    if tbk in ("tile", "location", "rune_alias"):
                        continue
                    for lrc in loc_targets:
                        tl_store.setdefault(lrc, {})[tbk] = tbv
            else:
                t_store = tile_bb_mul if key == "map_tile_blackb_mul" else (tile_bb_add if key == "map_tile_blackb_add" else tile_bb_assign)
                for tbk, tbv in bb_num.items():
                    if tbk in ("tile", "location", "rune_alias"):
                        continue
                    for ot in t_targets:
                        t_store.setdefault(ot, {})[tbk] = tbv
        elif key in (
            "char_skill_blackb_add",
            "char_skill_blackb_mul",
            "global_enemy_taunt_level_pow",
            "char_talent_blackb_assign",
            "assign_global_blackboard",
            "mainline14_enemy_sign_effect",
            "level_input_card_delete",
            "cooperate_enemy_side_shared",
        ):
            _record_stub(key)
        elif key == "enemy_damage_scale_when_whether_blocked":
            _sc_blk = bb_num.get("scale", 1.0)
            if 0.2 <= _sc_blk <= 3.0 and abs(_sc_blk - 1.0) > 1e-4:
                _bkt_blk = e_mul.setdefault(target_eid, {})
                _bkt_blk["atk"] = _bkt_blk.get("atk", 1.0) * (1.0 + (_sc_blk - 1.0) * 0.5)
        elif key == "char_skill_cd_mul":
            sc = bb_num.get("scale", bb_num.get("value", 1.0))
            c_filt = bb_str.get("char", bb_str.get("character", "")).strip()
            if sc > 0.05 and abs(sc - 1.0) > 1e-4:
                skill_cd_rules.append((pmask, bmask, c_filt, sc))
        elif key:
            # Automatically capture any rune key not implemented above (SSOT!)
            _record_unhandled(key)

    # Parse `globalBuffs` (toxic mist `periodic_damage`, DP-on-kill `kill_to_add_cost`)
    g_toxic_dps = 0.0
    g_kill_dp = 0.0
    disable_nat_dp = False
    for gb in level_json.get("globalBuffs") or []:
        if not isinstance(gb, dict):
            continue
        pk = str(gb.get("prefabKey") or "")
        gbb: dict[str, float] = {}
        raw_gbb = gb.get("blackboard")
        if isinstance(raw_gbb, dict):
            for gk_raw, gv_raw in raw_gbb.items():
                if gv_raw is not None:
                    try:
                        gbb[str(gk_raw).lower()] = float(gv_raw)
                    except (TypeError, ValueError):
                        pass
        else:
            for it in raw_gbb or []:
                if isinstance(it, dict) and it.get("key") is not None and it.get("value") is not None:
                    try:
                        gbb[str(it["key"]).lower()] = float(it["value"])
                    except (TypeError, ValueError):
                        pass
        if pk == "periodic_damage":
            dmg_v = max(0.0, gbb.get("damage", 10.0))
            int_v = max(0.2, gbb.get("interval", 0.5))
            g_toxic_dps += dmg_v / int_v
        elif pk == "kill_to_add_cost":
            g_kill_dp += max(1.0, gbb.get("cost", 2.0))
            disable_nat_dp = True
        elif pk in ("night_map_default", "night_map_default_new"):
            night_map_env = True
        elif pk == "character_in_magiccircuit_env":
            magic_circuit_env = True
            if "sp_recover_ratio" in gbb:
                magic_circuit_out_sp_ratio = float(gbb["sp_recover_ratio"])
            if "character_in_magiccircuit[normal].sp_recover_ratio" in gbb:
                magic_circuit_in_sp_ratio = float(gbb["character_in_magiccircuit[normal].sp_recover_ratio"])
        elif pk in (
            "act27sisde_enemy_global_buff",
            "mainline12_sightManager",
            "strife_mode_feature",
            "mainline14_enemy_sign_effect",
            "game_city_mode_feature",
            "character_not_withdrawable",
        ):
            _record_stub(pk)
        elif pk:
            _record_unhandled(pk)

    # Inspect inactive-difficulty runes (e.g. FOUR_STAR/SIX_STAR CM runes in Normal mode)
    # as soft warnings so CLI can see them without raising a GUI solid warning.
    if not challenge_mode and any(
        isinstance(r, dict) and str(r.get("difficultyMask") or "ALL").upper() not in allowed_masks
        for r in (level_json.get("runes") or [])
    ):
        cm_runes = _parse_stage_runes(level_json, challenge_mode=True, map_rows=map_rows)
        for rk_cm in cm_runes.unhandled_runes:
            if rk_cm not in unhandled_solid:
                _record_unhandled(f"{rk_cm}(CM)", force_soft=True)

    return StageRuneModifiers(
        global_lifepoint=g_lp,
        cost_recovery_mul=cost_mul,
        global_initial_cost_add=init_cost_add,
        global_max_cost=max_cost_ov,
        global_placable_delta=placable_delta,
        char_hp_mul=c_hp,
        char_atk_mul=c_atk,
        char_def_mul=c_def,
        char_hp_add=c_hp_add,
        char_atk_add=c_atk_add,
        char_def_add=c_def_add,
        char_respawn_mul=c_respawn,
        char_respawn_add=c_respawn_add,
        forbid_locations=frozenset(forbid_locs),
        excluded_char_ids=frozenset(excl_cids),
        excluded_professions=frozenset(excl_profs),
        char_cost_rules=tuple(cost_rules),
        char_cost_add_rules=tuple(cost_add_rules),
        char_block_rules=tuple(blk_rules),
        char_skill_cd_rules=tuple(skill_cd_rules),
        char_attr_mul_rules=tuple(attr_mul_rules),
        char_attr_add_rules=tuple(attr_add_rules),
        global_squad_num_limit=g_squad_limit,
        token_cnt_deltas=tuple(tok_cnt_deltas),
        ally_sp_recovery_mul=ally_sp_mul,
        deploy_damage_ratio=deploy_dmg_ratio,
        enemy_mul=e_mul,
        enemy_add=e_add,
        enemy_range_mul=e_rng,
        enemy_weight_add=e_wt_add,
        enemy_skill_cd_mul=e_sk_cd_mul,
        enemy_skill_init_cd_mul=e_sk_init_cd_mul,
        enemy_boom_mul=e_boom_mul,
        enemy_bb_add=e_bb_add,
        enemy_bb_mul=e_bb_mul,
        enemy_replace=e_replace,
        enemy_dynamic_abilities={k: tuple(dict.fromkeys(v)) for k, v in e_dyn_ab.items()},
        enemy_skill_radius_mul=e_skill_rad_mul,
        night_map_env=night_map_env,
        magic_circuit_env=magic_circuit_env,
        magic_circuit_out_sp_ratio=magic_circuit_out_sp_ratio,
        magic_circuit_in_sp_ratio=magic_circuit_in_sp_ratio,
        tile_bb_mul=tile_bb_mul,
        tile_bb_add=tile_bb_add,
        tile_bb_assign=tile_bb_assign,
        tile_bb_loc_mul=tile_bb_loc_mul,
        tile_bb_loc_add=tile_bb_loc_add,
        tile_bb_loc_assign=tile_bb_loc_assign,
        avalanche_env=avalanche_env,
        avalanche_enemy_dmg=avalanche_enemy_dmg,
        avalanche_char_dmg_fail=avalanche_char_dmg_fail,
        avalanche_char_dmg_ok=avalanche_char_dmg_ok,
        avalanche_stun_sec=avalanche_stun_sec,
        avalanche_char_sp=avalanche_char_sp,
        steam_env=steam_env,
        steam_ally_dmg_res=steam_ally_dmg_res,
        steam_pink_ally_dps=steam_pink_ally_dps,
        steam_pink_ep=steam_pink_ep,
        steam_pink_enemy_dmg_scale=steam_pink_enemy_dmg_scale,
        carnival_env=carnival_env,
        fountain_env=fountain_env,
        audio_phases=tuple(audio_phases),
        prism_env=prism_env,
        prism_enemy_aspd_debuff=prism_enemy_aspd_debuff,
        babel_env=babel_env,
        babel_stun_sec=babel_stun_sec,
        mujica_light_env=mujica_light_env,
        mujica_light_duration=mujica_light_duration,
        mujica_ally_aspd_buff=mujica_ally_aspd_buff,
        mujica_enemy_aspd_buff=mujica_enemy_aspd_buff,
        mujica_enemy_ms_buff=mujica_enemy_ms_buff,
        print_env=print_env,
        print_init_cd=print_init_cd,
        print_cd=print_cd,
        print_enemy_dmg=print_enemy_dmg,
        print_ally_dmg=print_ally_dmg,
        forest_env=forest_env,
        theater_env=theater_env,
        theater_speed_scale=theater_speed_scale,
        fate_env=fate_env,
        fate_init_score=fate_init_score,
        fate_total_score=fate_total_score,
        fate_duration=fate_duration,
        fate_respawn_mult=fate_respawn_mult,
        fate_sp_bonus=fate_sp_bonus,
        fate_cost_delta=fate_cost_delta,
        sleep_env=sleep_env,
        enemy_cancelable_def_buff=enemy_cancelable_def_buff,
        main16_env=main16_env,
        farm_pollute_env=farm_pollute_env,
        farm_regen_hps=farm_regen_hps,
        farm_blight_dps=farm_blight_dps,
        farm_init_polluted=tuple(dict.fromkeys(farm_init_polluted)),
        dynamic_max_cost_init=dyn_max_cost_init,
        dynamic_max_cost_ceil=dyn_max_cost_ceil,
        global_periodic_true_dps=g_toxic_dps,
        global_kill_dp_gain=g_kill_dp,
        disable_natural_dp=disable_nat_dp,
        enabled_hidden_groups=frozenset(enabled_hg - disabled_hg),
        disabled_hidden_groups=frozenset(disabled_hg),
        predef_enable_overrides=predef_overrides,
        unhandled_runes=tuple(unhandled_solid),
        soft_unhandled_runes=tuple(unhandled_soft),
        stub_runes=tuple(stub_runes_list),
    )


def _apply_runes_to_enemy_spec(spec: StageEnemyEntry, runes: StageRuneModifiers) -> StageEnemyEntry:
    """Apply matching global + enemy-specific `runes` attribute modifiers cleanly to a `StageEnemyEntry`."""
    if (
        not (
            runes.enemy_mul
            or runes.enemy_add
            or runes.enemy_range_mul
            or runes.enemy_weight_add
            or runes.enemy_skill_cd_mul
            or runes.enemy_skill_init_cd_mul
            or runes.enemy_dynamic_abilities
            or runes.enemy_skill_radius_mul
            or runes.enemy_bb_add
            or runes.enemy_bb_mul
        )
        and runes.enemy_boom_mul == 1.0
    ):
        return spec
    updates: dict[str, Any] = {}
    attr_field_map = {
        "max_hp": "max_hp",
        "atk": "atk",
        "def": "defense",
        "magic_resistance": "magic_resistance",
        "move_speed": "move_speed",
        "attack_speed": "attack_speed",
    }
    for scope_key in ("", spec.enemy_id):
        muls = runes.enemy_mul.get(scope_key)
        if muls:
            for ak, fname in attr_field_map.items():
                if ak in muls:
                    cur = float(updates.get(fname, getattr(spec, fname)))
                    updates[fname] = max(0.0, cur * muls[ak])
        adds = runes.enemy_add.get(scope_key)
        if adds:
            for ak, fname in attr_field_map.items():
                if ak in adds:
                    cur = float(updates.get(fname, getattr(spec, fname)))
                    updates[fname] = max(0.0, cur + adds[ak])
        rmul = runes.enemy_range_mul.get(scope_key)
        if rmul and spec.range_radius > 0.0:
            cur_r = float(updates.get("range_radius", spec.range_radius))
            updates["range_radius"] = max(0.0, cur_r * rmul)
        dw = runes.enemy_weight_add.get(scope_key, 0)
        if dw:
            cur_w = int(updates.get("mass_level", spec.mass_level))
            updates["mass_level"] = max(0, cur_w + dw)
        cd_m = runes.enemy_skill_cd_mul.get(scope_key)
        if cd_m:
            for cdf in (
                "aoe_skill_cooldown",
                "power_skill_cooldown",
                "dot_skill_cooldown",
                "summon_cooldown",
                "blink_cooldown",
                "bind_cooldown",
                "heal_cooldown",
                "enemy_shield_cooldown",
            ):
                cur_cd = float(updates.get(cdf, getattr(spec, cdf)))
                if cur_cd > 0.0:
                    updates[cdf] = max(0.5, cur_cd * cd_m)
        icd_m = runes.enemy_skill_init_cd_mul.get(scope_key)
        if icd_m:
            for icdf in ("aoe_skill_init_cd", "power_skill_init_cd", "dot_skill_init_cd", "summon_init_cd"):
                cur_icd = float(updates.get(icdf, getattr(spec, icdf)))
                if cur_icd > 0.0:
                    updates[icdf] = max(0.0, cur_icd * icd_m)
        dyn_abs = runes.enemy_dynamic_abilities.get(scope_key)
        if dyn_abs:
            for ab_k in dyn_abs:
                if ab_k == "invisible":
                    updates["is_stealth"] = True
                elif ab_k in ("silenceimmue", "silence_immune"):
                    updates["silence_immune"] = True
                elif ab_k in ("frozenimmue", "frozen_immune"):
                    updates["frozen_immune"] = True
                elif ab_k in ("stunimmue", "stun_immune"):
                    updates["stun_immune"] = True
                elif ab_k in ("sleepimmue", "sleep_immune"):
                    updates["sleep_immune"] = True
                elif ab_k in ("levitateimmue", "levitate_immune"):
                    updates["levitate_immune"] = True
                elif ab_k in ("fearedimmue", "feared_immune"):
                    updates["feared_immune"] = True
                elif ab_k in ("unbalancedimmue", "shiftimmue", "shift_immune"):
                    updates["mass_level"] = int(updates.get("mass_level", spec.mass_level)) + 10
                elif ab_k == "unblockable":
                    updates["block_cost"] = 0
                elif ab_k in ("camouflage", "camo"):
                    updates["is_stealth"] = True
    if runes.enemy_skill_radius_mul:
        for _rk_sr in ("", spec.enemy_id):
            _sc_sr = runes.enemy_skill_radius_mul.get(_rk_sr)
            if _sc_sr and _sc_sr > 0.05:
                for _rf_sr in ("aoe_skill_radius", "death_boom_radius", "bind_range", "heal_radius"):
                    _rv_sr = float(updates.get(_rf_sr, getattr(spec, _rf_sr)))
                    if _rv_sr > 0.0:
                        if _rf_sr == "aoe_skill_radius" and _sc_sr > 1.0:
                            # Cross/line skill multipliers (e.g. NL-S-3 ChargeAttack scale=3.0) must not
                            # inflate circular AoE approximations into full-map disc nukes.
                            updates[_rf_sr] = max(_rv_sr, min(2.6, _rv_sr * min(1.25, _sc_sr)))
                        else:
                            updates[_rf_sr] = _rv_sr * _sc_sr
    if "magic_resistance" in updates:
        updates["magic_resistance"] = min(100.0, max(0.0, float(updates["magic_resistance"])))
    if "attack_speed" in updates:
        updates["attack_speed"] = max(10.0, float(updates["attack_speed"]))
    if runes.enemy_boom_mul != 1.0:
        if spec.death_boom_atk_scale > 0.0:
            updates["death_boom_atk_scale"] = max(0.0, spec.death_boom_atk_scale * runes.enemy_boom_mul)
        if aura := spec.boom_aura:
            updates["boom_aura"] = aura.model_copy(update={
                "normal": tuple(v * runes.enemy_boom_mul for v in aura.normal),
                "strong": tuple(v * runes.enemy_boom_mul for v in aura.strong),
            })
    # Apply generalized blackboard add/mul modifiers
    for scope_key in ("", spec.enemy_id):
        bb_adds = runes.enemy_bb_add.get(scope_key)
        if bb_adds:
            for fk, dv in bb_adds.items():
                if fk == "damage_reduction":
                    updates["damage_reduction"] = min(0.95, max(0.0, float(updates.get("damage_reduction", spec.damage_reduction)) + dv))
                elif fk == "ep_damage_ratio":
                    updates["ep_damage_ratio"] = max(0.0, float(updates.get("ep_damage_ratio", spec.ep_damage_ratio)) + dv)
                elif fk == "death_spawn_count":
                    updates["death_spawn_count"] = min(4, max(0, int(round(float(updates.get("death_spawn_count", spec.death_spawn_count)) + dv))))
                elif fk == "summon_count":
                    updates["summon_count"] = min(6, max(0, int(round(float(updates.get("summon_count", spec.summon_count)) + dv))))
                elif fk in ("defense", "magic_resistance", "move_speed", "range_radius", "barrier_hp", "drown_dps", "attack_speed", "max_hp", "atk"):
                    updates[fk] = max(0.0, float(updates.get(fk, getattr(spec, fk))) + dv)
                elif fk == "hp_recovery_per_sec":
                    cur_hr = float(updates.get("hp_recovery_per_sec", spec.hp_recovery_per_sec))
                    if abs(dv) < 1.0 and cur_hr < 0.0:
                        # bleed.hp_ratio delta (e.g. -0.02 lowers bleed drain by 2% max HP/s)
                        updates["hp_recovery_per_sec"] = min(0.0, cur_hr - dv * float(updates.get("max_hp", spec.max_hp)))
                    else:
                        updates["hp_recovery_per_sec"] = cur_hr + dv
        bb_muls = runes.enemy_bb_mul.get(scope_key)
        if bb_muls:
            for fk, mv in bb_muls.items():
                if fk == "skill_atk_scale":
                    for sf in ("power_skill_atk_scale", "aoe_skill_atk_scale", "death_boom_atk_scale"):
                        cur = float(updates.get(sf, getattr(spec, sf)))
                        if cur > 0.0:
                            updates[sf] = max(0.0, cur * mv)
                elif fk == "cooldown":
                    for cdf in ("aoe_skill_cooldown", "power_skill_cooldown", "dot_skill_cooldown", "blink_cooldown"):
                        cur = float(updates.get(cdf, getattr(spec, cdf)))
                        if cur > 0.0:
                            updates[cdf] = max(0.5, cur * mv)
                elif fk == "hp_recovery_per_sec":
                    cur = float(updates.get(fk, spec.hp_recovery_per_sec))
                    if cur < 0.0:
                        updates[fk] = cur * mv
                elif fk in ("ep_damage_ratio", "drown_dps", "heal_scale", "move_speed", "range_radius", "barrier_hp", "blink_dist", "attack_speed", "max_hp", "atk"):
                    cur = float(updates.get(fk, getattr(spec, fk)))
                    if cur > 0.0:
                        updates[fk] = max(0.0, cur * mv)
    return spec.model_copy(update=updates) if updates else spec


def _apply_char_attr_runes(unit: _AllyUnit, runes: StageRuneModifiers) -> None:
    """Apply scoped `char_attribute_mul`/`add`, `attack_speed`, `magic_resistance`, and SP recovery runes."""
    if unit.is_trap:
        return
    if runes.char_hp_mul != 1.0 or runes.char_hp_add != 0.0:
        unit.max_hp = max(100.0, unit.max_hp * runes.char_hp_mul + runes.char_hp_add)
        unit.hp = unit.max_hp
    if runes.char_atk_mul != 1.0 or runes.char_atk_add != 0.0:
        unit.base_atk = max(10.0, unit.base_atk * runes.char_atk_mul + runes.char_atk_add)
        unit.active_atk = max(10.0, unit.active_atk * runes.char_atk_mul + runes.char_atk_add)
    if runes.char_def_mul != 1.0 or runes.char_def_add != 0.0:
        unit.base_def = max(0.0, unit.base_def * runes.char_def_mul + runes.char_def_add)
        unit.active_def = max(0.0, unit.active_def * runes.char_def_mul + runes.char_def_add)
    if runes.char_respawn_mul != 1.0 or runes.char_respawn_add != 0.0:
        unit.respawn_time = max(1.0, unit.respawn_time * runes.char_respawn_mul + runes.char_respawn_add)
    b_side = "RANGED" if unit.is_ranged else "MELEE"
    cid_u = unit.hint.loadout.operator.char_id
    for pm_r, bm_r, cf_r, attr_r, val_r in runes.char_attr_mul_rules:
        if cf_r:
            if cid_u not in {x.strip() for x in cf_r.split("|") if x.strip()}:
                continue
        elif not (_matches_profession_mask(pm_r, unit.profession) and (bm_r == "ALL" or bm_r == b_side)):
            continue
        if attr_r == "max_hp":
            unit.max_hp = max(100.0, unit.max_hp * val_r)
            unit.hp = unit.max_hp
        elif attr_r == "atk":
            unit.base_atk = max(10.0, unit.base_atk * val_r)
            unit.active_atk = max(10.0, unit.active_atk * val_r)
        elif attr_r == "def":
            unit.base_def = max(0.0, unit.base_def * val_r)
            unit.active_def = max(0.0, unit.active_def * val_r)
        elif attr_r == "magic_resistance":
            unit.res = max(0.0, min(95.0, unit.res * val_r))
        elif attr_r == "attack_speed" and 0.05 < val_r < 5.0:
            unit.base_bat = max(0.20, unit.base_bat / val_r)
            unit.active_bat = max(0.20, unit.active_bat / val_r)
    for pm_r, bm_r, cf_r, attr_r, dv_r in runes.char_attr_add_rules:
        if cf_r:
            if cid_u not in {x.strip() for x in cf_r.split("|") if x.strip()}:
                continue
        elif not (_matches_profession_mask(pm_r, unit.profession) and (bm_r == "ALL" or bm_r == b_side)):
            continue
        if attr_r == "max_hp":
            unit.max_hp = max(100.0, unit.max_hp + dv_r)
            unit.hp = unit.max_hp
        elif attr_r == "atk":
            unit.base_atk = max(10.0, unit.base_atk + dv_r)
            unit.active_atk = max(10.0, unit.active_atk + dv_r)
        elif attr_r == "def":
            unit.base_def = max(0.0, unit.base_def + dv_r)
            unit.active_def = max(0.0, unit.active_def + dv_r)
        elif attr_r == "magic_resistance":
            unit.res = max(0.0, min(95.0, unit.res + dv_r))
        elif attr_r == "attack_speed":
            unit.tile_aspd_bonus += dv_r
    for pm_r, bm_r, sc_r in runes.char_cost_rules:
        if _matches_profession_mask(pm_r, unit.profession) and (bm_r == "ALL" or bm_r == b_side):
            unit.deploy_cost = float(max(0, int(round(unit.deploy_cost * sc_r))))
    for pm_r, bm_r, dc_r in runes.char_cost_add_rules:
        if _matches_profession_mask(pm_r, unit.profession) and (bm_r == "ALL" or bm_r == b_side):
            unit.deploy_cost = float(max(0, int(round(unit.deploy_cost + dc_r))))
    for pm_r, bm_r, dv_r in runes.char_block_rules:
        if _matches_profession_mask(pm_r, unit.profession) and (bm_r == "ALL" or bm_r == b_side):
            unit.base_block = max(0, unit.base_block + dv_r)
            unit.active_block = max(0, unit.active_block + dv_r)
    for pm_r, bm_r, cf_r, sc_r in runes.char_skill_cd_rules:
        if cf_r:
            if cid_u not in {x.strip() for x in cf_r.split("|") if x.strip()}:
                continue
        elif not (_matches_profession_mask(pm_r, unit.profession) and (bm_r == "ALL" or bm_r == b_side)):
            continue
        if unit.sp_cost > 0.0:
            unit.sp_cost = max(1.0, unit.sp_cost * sc_r)
    if runes.ally_sp_recovery_mul != 1.0 and unit.sp_cost > 0.0:
        unit.sp_cost = max(1.0, unit.sp_cost / max(0.1, runes.ally_sp_recovery_mul))


# ------------------------------------------------------------------ Schedule Extraction
def extract_battle_schedule(
    stage: StageProfile,
    level_json: dict[str, Any] | None = None,
    *,
    challenge_mode: bool = False,
) -> StageBattleSchedule:
    """Build exact timed enemy spawns, wave gating specs, runes, and pathfinding-resolved routes."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    runes = _parse_stage_runes(level_json, challenge_mode=challenge_mode, map_rows=rows)
    enemy_by_id = {e.enemy_id: _apply_runes_to_enemy_spec(e, runes) for e in stage.enemies.entries}

    routes: dict[int, SimRoute] = {}
    spawns: list[SimSpawnEvent] = []
    wave_specs: list[SimWaveSpec] = []
    predef_unlock_times: dict[str, float] = {}
    predef_unlock_wave: dict[str, tuple[int, float]] = {}
    branch_spawns: dict[str, list[SimSpawnEvent]] = {}

    if level_json and rows > 0 and cols > 0:
        path_memo: dict[tuple[tuple[int, int], tuple[int, int], bool], list[tuple[int, int]]] = {}
        raw_routes = level_json.get("routes") or []
        raw_extra_routes = level_json.get("extraRoutes") or []
        has_any_end_tile = any(cell.tile_key == "tile_end" for row in grid for cell in row)

        def _parse_raw_route(rt: Any) -> tuple[SimRoute, dict[int, float], dict[int, float]] | None:
            if not isinstance(rt, dict):
                return None
            mm = str(rt.get("motionMode") or "")
            if mm in ("E_NUM", ""):
                return None
            is_fly = mm in ("FLY", "E_FLY")
            allow_diag = bool(rt.get("allowDiagonalMove", True))

            steps: list[SimRouteStep] = []
            frag_waits: dict[int, float] = {}
            wave_waits: dict[int, float] = {}
            sp = rt.get("startPosition")
            cur_xy: tuple[int, int] | None = None
            if isinstance(sp, dict) and "col" in sp and "row" in sp:
                cur_xy = (int(sp["col"]), (rows - 1) - int(sp["row"]))
                steps.append(SimRouteStep(float(cur_xy[0]), float(cur_xy[1])))

            def _append_move(target_xy: tuple[int, int], wait_t: float = 0.0, *, is_checkpoint: bool = False) -> None:
                nonlocal cur_xy
                if cur_xy is None:
                    cur_xy = target_xy
                    steps.append(
                        SimRouteStep(
                            float(target_xy[0]),
                            float(target_xy[1]),
                            wait_sec=wait_t,
                            is_checkpoint=is_checkpoint,
                        )
                    )
                    return
                if target_xy == cur_xy:
                    if (wait_t > 0.0 or is_checkpoint) and steps:
                        last = steps[-1]
                        steps[-1] = SimRouteStep(
                            last.col,
                            last.row,
                            last.wait_sec + wait_t,
                            last.teleport_jump,
                            last.wait_until_play_time,
                            last.is_checkpoint or is_checkpoint,
                        )
                    return
                if is_fly:
                    steps.append(
                        SimRouteStep(
                            float(target_xy[0]),
                            float(target_xy[1]),
                            wait_sec=wait_t,
                            is_checkpoint=is_checkpoint,
                        )
                    )
                else:
                    mkey = (cur_xy, target_xy, allow_diag)
                    sub = path_memo.get(mkey)
                    if sub is None:
                        sub = _find_ground_path(grid, cur_xy, target_xy, allow_diagonal=allow_diag)
                        path_memo[mkey] = sub
                    for pt_i, pt in enumerate(sub[1:]):
                        is_last = pt_i == len(sub) - 2
                        w = wait_t if is_last else 0.0
                        steps.append(
                            SimRouteStep(
                                float(pt[0]),
                                float(pt[1]),
                                wait_sec=w,
                                is_checkpoint=is_checkpoint if is_last else False,
                            )
                        )
                cur_xy = target_xy

            disappeared = False
            pending_disappear_wait = 0.0
            pending_disappear_until = 0.0
            pending_disappear_frag = 0.0
            pending_disappear_wave = 0.0
            raw_cps = rt.get("checkpoints")
            for cp in raw_cps if isinstance(raw_cps, list) else []:
                if not isinstance(cp, dict):
                    continue
                ctype = str(cp.get("type") or "")
                t_val = max(0.0, float(cp.get("time") or 0.0))
                if ctype == "WAIT_FOR_PLAY_TIME":
                    if disappeared:
                        pending_disappear_until = max(pending_disappear_until, t_val)
                    elif steps:
                        last = steps[-1]
                        steps[-1] = SimRouteStep(
                            last.col,
                            last.row,
                            last.wait_sec,
                            last.teleport_jump,
                            max(last.wait_until_play_time, t_val),
                            last.is_checkpoint,
                        )
                    continue
                if ctype == "WAIT_CURRENT_FRAGMENT_TIME":
                    w_sec = min(1800.0, t_val)
                    if disappeared:
                        pending_disappear_frag = max(pending_disappear_frag, w_sec)
                    elif steps:
                        si = len(steps) - 1
                        frag_waits[si] = max(frag_waits.get(si, 0.0), w_sec)
                    continue
                if ctype == "WAIT_CURRENT_WAVE_TIME":
                    w_sec = min(1800.0, t_val)
                    if disappeared:
                        pending_disappear_wave = max(pending_disappear_wave, w_sec)
                    elif steps:
                        si = len(steps) - 1
                        wave_waits[si] = max(wave_waits.get(si, 0.0), w_sec)
                    continue
                if ctype == "WAIT_FOR_SECONDS":
                    w_sec = min(1800.0, t_val)
                    if disappeared:
                        pending_disappear_wait += w_sec
                    elif steps:
                        last = steps[-1]
                        steps[-1] = SimRouteStep(
                            last.col,
                            last.row,
                            last.wait_sec + w_sec,
                            last.teleport_jump,
                            last.wait_until_play_time,
                            last.is_checkpoint,
                        )
                    continue
                if ctype == "DISAPPEAR":
                    disappeared = True
                    pending_disappear_wait = 0.0
                    pending_disappear_until = 0.0
                    pending_disappear_frag = 0.0
                    pending_disappear_wave = 0.0
                    continue
                if ctype == "APPEAR_AT_POS":
                    pos = cp.get("position")
                    if isinstance(pos, dict) and "col" in pos and "row" in pos:
                        pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                        steps.append(
                            SimRouteStep(
                                float(pt[0]),
                                float(pt[1]),
                                wait_sec=pending_disappear_wait,
                                teleport_jump=True,
                                wait_until_play_time=pending_disappear_until,
                                is_checkpoint=True,
                            )
                        )
                        si_a = len(steps) - 1
                        if pending_disappear_frag > 0.0:
                            frag_waits[si_a] = max(frag_waits.get(si_a, 0.0), pending_disappear_frag)
                        if pending_disappear_wave > 0.0:
                            wave_waits[si_a] = max(wave_waits.get(si_a, 0.0), pending_disappear_wave)
                        cur_xy = pt
                        disappeared = False
                        pending_disappear_wait = 0.0
                        pending_disappear_until = 0.0
                        pending_disappear_frag = 0.0
                        pending_disappear_wave = 0.0
                    continue
                if ctype not in ("MOVE", "PATROL_MOVE", ""):
                    continue
                pos = cp.get("position")
                if isinstance(pos, dict) and "col" in pos and "row" in pos:
                    pt = (int(pos["col"]), (rows - 1) - int(pos["row"]))
                    if disappeared:
                        steps.append(
                            SimRouteStep(
                                float(pt[0]),
                                float(pt[1]),
                                wait_sec=pending_disappear_wait,
                                teleport_jump=True,
                                wait_until_play_time=pending_disappear_until,
                                is_checkpoint=True,
                            )
                        )
                        si_m = len(steps) - 1
                        if pending_disappear_frag > 0.0:
                            frag_waits[si_m] = max(frag_waits.get(si_m, 0.0), pending_disappear_frag)
                        if pending_disappear_wave > 0.0:
                            wave_waits[si_m] = max(wave_waits.get(si_m, 0.0), pending_disappear_wave)
                        cur_xy = pt
                        disappeared = False
                        pending_disappear_wait = 0.0
                        pending_disappear_until = 0.0
                        pending_disappear_frag = 0.0
                        pending_disappear_wave = 0.0
                    else:
                        _append_move(pt, is_checkpoint=True)

            ep = rt.get("endPosition")
            ends_at_goal = True
            if isinstance(ep, dict) and "col" in ep and "row" in ep:
                ept = (int(ep["col"]), (rows - 1) - int(ep["row"]))
                _append_move(ept, is_checkpoint=True)
                if has_any_end_tile:
                    ends_at_goal = (
                        0 <= ept[1] < rows
                        and 0 <= ept[0] < cols
                        and grid[ept[1]][ept[0]].tile_key == "tile_end"
                    )

            if len(steps) >= 2:
                stps_t = tuple(steps)
                return (
                    SimRoute(
                        motion_mode="FLY" if is_fly else "WALK",
                        steps=stps_t,
                        cum_dist_from_end=_compute_route_cum_dist(stps_t),
                        ends_at_defense_goal=ends_at_goal,
                    ),
                    frag_waits,
                    wave_waits,
                )
            return None

        route_frag_waits: dict[int, dict[int, float]] = {}
        route_wave_waits: dict[int, dict[int, float]] = {}
        for r_idx, rt in enumerate(raw_routes):
            parsed_rt = _parse_raw_route(rt)
            if parsed_rt is not None:
                rt_obj, fw_map, ww_map = parsed_rt
                routes[r_idx] = rt_obj
                if fw_map:
                    route_frag_waits[r_idx] = fw_map
                if ww_map:
                    route_wave_waits[r_idx] = ww_map

        # Arknights `branches` index into `extraRoutes` (kept under disjoint keys in `routes` for Python/Rust parity).
        extra_route_key_map: dict[int, int] = {}
        extra_base = len(raw_routes)
        for er_idx, ert in enumerate(raw_extra_routes):
            parsed_ert = _parse_raw_route(ert)
            if parsed_ert is not None:
                rt_obj, fw_map, ww_map = parsed_ert
                mapped_key = extra_base + er_idx
                # Branch routes don't belong to a static wave/fragment clock -> preserve relative wait_sec fallback
                if fw_map or ww_map:
                    stps_b = list(rt_obj.steps)
                    for si_b, wt_b in fw_map.items():
                        s_old = stps_b[si_b]
                        stps_b[si_b] = SimRouteStep(
                            s_old.col, s_old.row, s_old.wait_sec + wt_b, s_old.teleport_jump, s_old.wait_until_play_time, s_old.is_checkpoint
                        )
                    for si_b, wt_b in ww_map.items():
                        s_old = stps_b[si_b]
                        stps_b[si_b] = SimRouteStep(
                            s_old.col, s_old.row, s_old.wait_sec + wt_b, s_old.teleport_jump, s_old.wait_until_play_time, s_old.is_checkpoint
                        )
                    rt_obj = SimRoute(rt_obj.motion_mode, tuple(stps_b), rt_obj.cum_dist_from_end, rt_obj.ends_at_defense_goal)
                routes[mapped_key] = rt_obj
                extra_route_key_map[er_idx] = mapped_key

        spec_route_cache: dict[tuple[int, int, int], int] = {}
        next_spec_route_key = max(routes.keys(), default=-1) + 1

        def _resolve_timed_route(base_ridx: int, frag_start_abs: float, wave_start_abs: float) -> int:
            nonlocal next_spec_route_key
            fw_m = route_frag_waits.get(base_ridx)
            ww_m = route_wave_waits.get(base_ridx)
            if not fw_m and not ww_m:
                return base_ridx
            ck = (base_ridx, int(round(frag_start_abs * 10)), int(round(wave_start_abs * 10)))
            cached_k = spec_route_cache.get(ck)
            if cached_k is not None:
                return cached_k
            base_rt = routes[base_ridx]
            new_steps = list(base_rt.steps)
            if fw_m:
                for si_f, fw_t in fw_m.items():
                    s_old = new_steps[si_f]
                    new_steps[si_f] = SimRouteStep(
                        s_old.col,
                        s_old.row,
                        s_old.wait_sec,
                        s_old.teleport_jump,
                        max(s_old.wait_until_play_time, frag_start_abs + fw_t),
                        s_old.is_checkpoint,
                    )
            if ww_m:
                for si_w, ww_t in ww_m.items():
                    s_old = new_steps[si_w]
                    new_steps[si_w] = SimRouteStep(
                        s_old.col,
                        s_old.row,
                        s_old.wait_sec,
                        s_old.teleport_jump,
                        max(s_old.wait_until_play_time, wave_start_abs + ww_t),
                        s_old.is_checkpoint,
                    )
            rk_new = next_spec_route_key
            next_spec_route_key += 1
            routes[rk_new] = SimRoute(
                base_rt.motion_mode, tuple(new_steps), base_rt.cum_dist_from_end, base_rt.ends_at_defense_goal
            )
            spec_route_cache[ck] = rk_new
            return rk_new

        # Extract authentic SPAWN timeline across waves -> fragments -> actions
        # (Exact sequential fragment timing without artificial +2/+3s padding + real wave gating specs!)
        est_wave_start = 0.0
        for w_idx, wave in enumerate(level_json.get("waves") or []):
            if not isinstance(wave, dict):
                continue
            w_pre = max(0.0, float(wave.get("preDelay") or 0.0))
            w_post = max(0.0, float(wave.get("postDelay") or 0.0))
            raw_mw = wave.get("maxTimeWaitingForNextWave")
            max_wait = float(raw_mw) if raw_mw is not None else -1.0
            wave_specs.append(
                SimWaveSpec(wave_idx=w_idx, pre_delay=w_pre, post_delay=w_post, max_wait_sec=max_wait)
            )
            est_wave_start += w_pre
            rel_frag_t = 0.0
            for frag in wave.get("fragments") or []:
                if not isinstance(frag, dict):
                    continue
                rel_frag_t += max(0.0, float(frag.get("preDelay") or 0.0))
                frag_end_rel = rel_frag_t
                seen_random_groups: set[str] = set()
                for act in frag.get("actions") or []:
                    if not isinstance(act, dict):
                        continue
                    act_pre = max(0.0, float(act.get("preDelay") or 0.0))
                    act_type = str(act.get("actionType") or "")
                    if act_type in ("ACTIVATE_PREDEFINED", "TRIGGER_PREDEFINED"):
                        ak = str(act.get("key") or "")
                        if ak:
                            rel_in_wave = rel_frag_t + act_pre
                            t_unl = est_wave_start + rel_in_wave
                            if ak not in predef_unlock_times or t_unl < predef_unlock_times[ak]:
                                predef_unlock_times[ak] = t_unl
                            if ak not in predef_unlock_wave or (w_idx, rel_in_wave) < predef_unlock_wave[ak]:
                                predef_unlock_wave[ak] = (w_idx, rel_in_wave)
                        if rel_frag_t + act_pre > frag_end_rel:
                            frag_end_rel = rel_frag_t + act_pre
                        continue
                    if act_type != "SPAWN":
                        # Non-spawn actions (e.g. PREVIEW_CURSOR) still define fragment elapsed span
                        if rel_frag_t + act_pre > frag_end_rel:
                            frag_end_rel = rel_frag_t + act_pre
                        continue
                    if act.get("isUnharmfulAndAlwaysCountAsKilled") and str(act.get("key") or "") != "enemy_1313_wdfmr":
                        continue
                    hg_act = str(act.get("hiddenGroup") or "").strip()
                    if hg_act and (hg_act in runes.disabled_hidden_groups or hg_act not in runes.enabled_hidden_groups):
                        continue
                    rgrp = act.get("randomSpawnGroupKey")
                    if rgrp:
                        rg_str = str(rgrp)
                        if rg_str in seen_random_groups:
                            continue
                        seen_random_groups.add(rg_str)
                    eid_raw = str(act.get("key") or "")
                    eid = runes.enemy_replace.get(eid_raw, eid_raw)
                    ent = enemy_by_id.get(eid) or (
                        _apply_runes_to_enemy_spec(stage.enemies.spawn_pool[eid], runes)
                        if eid in (stage.enemies.spawn_pool or {})
                        else None
                    )
                    if ent is None and eid != eid_raw:
                        ent = enemy_by_id.get(eid_raw)
                    if ent is None:
                        continue
                    cnt = max(0, int(act.get("count") or 0))
                    interval = max(0.1, float(act.get("interval") or 1.0))
                    ridx = int(act.get("routeIndex") or 0)
                    if ridx not in routes and routes:
                        want_m = "FLY" if ent.motion == "FLY" else "WALK"
                        ridx = next((k for k, v in routes.items() if v.motion_mode == want_m), next(iter(routes)))
                    eff_ridx = _resolve_timed_route(ridx, est_wave_start + rel_frag_t, est_wave_start)
                    for i in range(cnt):
                        rel_t = rel_frag_t + act_pre + i * interval
                        spawns.append(
                            SimSpawnEvent(
                                spawn_time=est_wave_start + rel_t,
                                enemy=ent,
                                route_index=eff_ridx,
                                wave_idx=w_idx,
                                rel_spawn_time=rel_t,
                            )
                        )
                        if rel_t > frag_end_rel:
                            frag_end_rel = rel_t
                # Authentic Arknights fragment chaining: next fragment starts immediately after previous fragment ends
                rel_frag_t = frag_end_rel
            est_wave_start += rel_frag_t + w_post + (max(0.0, min(30.0, max_wait)) if max_wait >= 0.0 else 5.0)

        # Parse dynamic `branches` (boss phase / trigger-linked spawn waves & device activations)
        raw_branches = level_json.get("branches") or {}
        if isinstance(raw_branches, dict):
            for b_key, b_obj in raw_branches.items():
                if not isinstance(b_obj, dict):
                    continue
                b_list: list[SimSpawnEvent] = []
                b_t = 0.0
                for ph_b in b_obj.get("phases") or []:
                    if not isinstance(ph_b, dict):
                        continue
                    b_t += max(0.0, float(ph_b.get("preDelay") or 0.0))
                    for act_b in ph_b.get("actions") or []:
                        if not isinstance(act_b, dict):
                            continue
                        a_pre_b = max(0.0, float(act_b.get("preDelay") or 0.0))
                        if str(act_b.get("actionType") or "") != "SPAWN":
                            continue
                        eid_b_raw = str(act_b.get("key") or "")
                        eid_b = runes.enemy_replace.get(eid_b_raw, eid_b_raw)
                        ent_b = enemy_by_id.get(eid_b) or (
                            _apply_runes_to_enemy_spec(stage.enemies.spawn_pool[eid_b], runes)
                            if eid_b in (stage.enemies.spawn_pool or {})
                            else None
                        )
                        if ent_b is None and eid_b != eid_b_raw:
                            ent_b = enemy_by_id.get(eid_b_raw) or (
                                _apply_runes_to_enemy_spec(stage.enemies.spawn_pool[eid_b_raw], runes)
                                if eid_b_raw in (stage.enemies.spawn_pool or {})
                                else None
                            )
                        if ent_b is None:
                            continue
                        cnt_b = max(0, int(act_b.get("count") or 0))
                        iv_b = max(0.1, float(act_b.get("interval") or 1.0))
                        raw_ridx_b = int(act_b.get("routeIndex") or 0)
                        if raw_ridx_b in extra_route_key_map:
                            ridx_b = extra_route_key_map[raw_ridx_b]
                        elif not extra_route_key_map and raw_ridx_b in routes:
                            ridx_b = raw_ridx_b
                        elif routes:
                            want_mb = "FLY" if ent_b.motion == "FLY" else "WALK"
                            ridx_b = next((k for k, v in routes.items() if v.motion_mode == want_mb), next(iter(routes)))
                        else:
                            ridx_b = raw_ridx_b
                        for bi in range(cnt_b):
                            rt_b = b_t + a_pre_b + bi * iv_b
                            b_list.append(
                                SimSpawnEvent(
                                    spawn_time=rt_b,
                                    enemy=ent_b,
                                    route_index=ridx_b,
                                    wave_idx=-1,
                                    rel_spawn_time=rt_b,
                                )
                            )
                if b_list:
                    branch_spawns[str(b_key)] = b_list

    # Fallback schedule when raw `level_*.json` is unavailable (synthetic / unseen stages)
    if not routes:
        preview_routes = stage.routes_preview or infer_ground_routes_from_grid(grid)
        for idx, rt in enumerate(preview_routes):
            stps = tuple(SimRouteStep(float(c), float(r)) for c, r in rt.points)
            if len(stps) >= 2:
                routes[idx] = SimRoute(
                    motion_mode=rt.motion_mode,
                    steps=stps,
                    cum_dist_from_end=_compute_route_cum_dist(stps),
                )

    if not spawns and routes and stage.enemies.entries:
        cur_t = 3.0
        walk_ids = [k for k, v in routes.items() if v.motion_mode != "FLY"] or list(routes.keys())
        fly_ids = [k for k, v in routes.items() if v.motion_mode == "FLY"] or list(routes.keys())
        for ent in stage.enemies.entries:
            pool = fly_ids if ent.motion == "FLY" else walk_ids
            for i in range(max(1, ent.count)):
                st_t = cur_t + i * 2.2
                spawns.append(
                    SimSpawnEvent(
                        spawn_time=st_t,
                        enemy=ent,
                        route_index=pool[i % len(pool)],
                        wave_idx=0,
                        rel_spawn_time=st_t,
                    )
                )
            cur_t += 6.0

    spawns.sort(key=lambda s: (s.wave_idx, s.rel_spawn_time, s.spawn_time))
    return StageBattleSchedule(
        routes=routes,
        spawns=spawns,
        waves=tuple(wave_specs),
        runes=runes,
        predef_unlock_times=predef_unlock_times,
        predef_unlock_wave=predef_unlock_wave,
        branch_spawns=branch_spawns,
    )


# ------------------------------------------------------------------ Internal Mutable Sim Entities
@dataclass
class _AllyUnit:
    uid: int
    hint: TilePlacementHint
    label: str
    is_token: bool
    uses_deploy_limit: bool
    deploy_cost: float
    max_hp: float
    hp: float
    base_atk: float
    active_atk: float
    base_def: float
    active_def: float
    res: float
    base_bat: float
    active_bat: float
    base_block: int
    active_block: int
    base_targets: int
    active_targets: int
    hit_count: int
    damage_type: str  # "PHYSICAL" | "ARTS" | "TRUE" | "HEAL"
    active_damage_type: str
    is_pure_heal: bool
    is_hybrid_heal: bool
    is_ranged: bool
    ground_only: bool
    air_priority: bool
    can_stealth_reveal: bool
    can_silence: bool
    can_shift: bool
    dp_gen_amount: float
    self_hps: float
    respawn_time: float
    taunt: int
    sp_cost: float
    init_sp: float
    duration: float
    is_infinite: bool
    is_power_strike: bool
    is_trap: bool
    trap_stock: int
    base_cells: frozenset[tuple[int, int]]
    skill_cells: frozenset[tuple[int, int]]
    profession: str = ""
    can_deploy_melee: bool = True
    can_deploy_ranged: bool = False
    owner_uid: int = -1
    is_ammo_skill: bool = False
    ammo_max: int = 0
    dp_on_hit: float = 0.0
    dp_on_kill: float = 0.0
    retreat_refund_ratio: float = 0.5
    is_fast_redeploy: bool = False
    squad_respawn_mult: float = 1.0
    robot_respawn_mult: float = 1.0
    no_redeploy_cost_inflation: bool = False
    token_respawn_delta: float = 0.0
    retreat_policy: str = "auto"  # "auto" | "keep" | "swap_out" | "after_skill" | "lane_clear"
    skill_timing: str = "auto"  # "auto" | "immediate" | "save_high_threat" | "save_emergency"
    redeploy_hint: TilePlacementHint | None = None
    relocated_once: bool = False
    original_rc: tuple[int, int] = (-1, -1)
    requires_owner_range: bool = False
    is_kaltsit: bool = False
    is_mon3tr: bool = False
    is_ling_owner: bool = False
    is_ling_dragon: bool = False
    is_skadi2_seaborn: bool = False
    token_duration_sec: float = 0.0
    skill_usage_mode: int = -1  # -1=Stonefish heuristic, 0=MAA manual, 1=MAA auto, 2=MAA cast N times
    skill_times_limit: int = 1
    is_wandering_medic: bool = False
    # Authentic SP recovery, sub-profession traits, talent & skill mechanics
    sp_type: str = "INCREASE_WITH_TIME"
    cannot_be_healed_by_allies: bool = False
    lifesteal_flat_per_hit: float = 0.0
    lifesteal_max_targets: int = 1
    berserk_max_aspd: float = 0.0
    berserk_min_hp_ratio: float = 0.3
    lord_ranged_penalty: bool = False
    on_kill_aspd_step: float = 0.0
    on_kill_aspd_max_stacks: int = 0
    shield_init_stacks: int = 0
    shield_max_stacks: int = 0
    shield_interval: float = 0.0
    shield_break_heal_ratio: float = 0.0
    shield_break_sp: float = 0.0
    barrier_on_deploy_ratio: float = 0.0
    barrier_on_kill_ratio: float = 0.0
    barrier_max_ratio: float = 0.0
    barrier_thorns_atk_scale: float = 0.0
    unblocked_regen_hps: float = 0.0
    global_regen_hps: float = 0.0
    sp_aura_bonus: float = 0.0
    dmg_reduction: float = 0.0
    race_dmg_reduction: float = 0.0
    race_dmg_reduction_tag: str = ""
    dodge_prob: float = 0.0
    talent_res_ignore_flat: float = 0.0
    talent_def_ignore_flat: float = 0.0
    talent_crit_mult: float = 1.0
    talent_undying_duration: float = 0.0
    talent_undying_heal_ratio: float = 0.0  # Blaze T1: heal 50% HP at <=25% HP & floor at 50% HP for 7s (no retreat)
    skill_stops_attacking: bool = False
    skill_def_shred_flat: float = 0.0
    skill_def_shred_pct: float = 0.0
    skill_res_shred_flat: float = 0.0
    skill_res_shred_pct: float = 0.0
    skill_regen_hps: float = 0.0
    skill_cast_heal_ratio: float = 0.0
    skill_cast_barrier_ratio: float = 0.0
    skill_dmg_reduction: float = 0.0
    skill_undying: bool = False
    skill_hp_bonus: float = 0.0
    skill_hp_drain_hps: float = 0.0
    skill_hp_drain_ramp_sec: float = 0.0
    skill_zone_dps_ratio: float = 0.0
    skill_invuln_startup: float = 0.0
    skill_invuln_slow_pct: float = 0.0  # Mudrock S3: -60% move speed aura ONLY during sleep/invuln startup
    skill_invuln_wakeup_stun_sec: float = 0.0  # Mudrock S3: 1-time 5s ground stun in skill_cells when sleep ends
    skill_attacks_use_base_cells: bool = False  # Aura/summon/cast skill_cells; normal skill attacks stay melee base_cells
    skill_end_self_stun_sec: float = 0.0  # Self-stun applied to caster when skill ends (Amiya S2, Specter S2, Eunectes S3, etc.)
    skill_cast_aoe_atk_scale: float = 0.0  # One-time AoE damage burst on skill cast/summon (Beeswax S2, Saileach S3, Nearl2 S3, Yu S2)
    skill_cast_aoe_stun_sec: float = 0.0  # One-time AoE stun on skill cast/summon (Rosmontis S3, Beeswax S2, Saileach S3, Nearl2 S3)
    skill_cast_aoe_ground_only: bool = False
    # Extended authentic sub-profession, talent & skill combat parameters (all 71 branches!)
    sub_profession_id: str = ""
    profession: str = ""
    # Sub-profession trait flags
    is_liberator: bool = False  # Mlynar/Tequila: 0-block & no-attack off-skill, +200% ATK ramp over 40s
    liberator_skill_trait_mult: float = 1.0  # e.g. Mlynar S3 trait_up = 2.0
    liberator_init_charge: float = 0.0  # Mlynar Module X: starts at +100% (0.5 of 40s ramp) on deploy
    is_phalanx: bool = False  # Lin/Carnelian/Beeswax: no-attack off-skill, +200% DEF & +20 RES off-skill
    is_dollkeeper: bool = False  # Specter Alt/Kazemaru/Bena: swaps to 20s Substitute instead of dying!
    doll_aura_dps_ratio: float = 0.0
    doll_aura_slow_pct: float = 0.0
    is_bard: bool = False  # Skadi Alt/Sora/Heidi: passive range regen (incl. unhealables) + Inspiration ATK/DEF
    bard_passive_regen_ratio: float = 0.10
    bard_skill_regen_ratio: float = 0.0
    bard_insp_atk_ratio: float = 0.0  # e.g. Skadi Alt S2: +60% of Bard's ATK to all allies in range
    bard_insp_def_ratio: float = 0.0
    is_merchant: bool = False  # Jaye/Lee/Swire Alt: -3 DP (or -2 DP w/ Module X) every 3s
    merchant_dp_cost: float = 3.0
    is_geek: bool = False  # Aak/Spuria: -3% max HP/sec drain
    is_therapist: bool = False  # Lumen/Whisperain: grants Status Resistance (halves Stun/Cold/Freeze)
    is_fortress: bool = False  # Horn/Ashlock: long-range splash when unblocked, melee single when blocked
    is_chain_caster: bool = False  # Passenger/Leizi: jumps 4 targets (-15%/jump) + 0.5s Sluggish
    is_chain_medic: bool = False  # Papyrus: heals 3 allies (-25%/jump)
    is_mystic_caster: bool = False  # Ebenholz/Iris: stores up to 3 attack charges when idle
    mystic_charge_scale: float = 1.0  # e.g. Ebenholz T1 1.35x stored charge dmg
    is_funnel_caster: bool = False  # Goldenglow/Click: drone lock-on damage ramp
    is_spreadshooter: bool = False  # Ch'en Alt/Pinecone: 150% ATK to enemies directly in front
    is_deadeye: bool = False  # Targets lowest-DEF enemy
    is_besieger: bool = False  # Typhon/Rosa: targets heaviest enemy
    ally_splash_radius: float = 0.0  # True spatial AoE splash around primary target (aoesniper/splashcaster/fortress)
    # Ally CC & debuffs applied to enemies
    basic_sluggish_sec: float = 0.0  # Decel Binder (0.8s) / Chain (0.5s) / Gnosis etc.
    skill_sluggish_sec: float = 0.0
    basic_cold_sec: float = 0.0  # Gnosis T1 (1.0s) / Kjera
    skill_cold_sec: float = 0.0
    first_hit_bind_sec: float = 0.0  # Ines T1 (5.0s bind on first hit)
    first_hit_atk_mult: float = 1.0  # Typhon T2 (1.7x/1.8x ATK on first skill hit per enemy)
    first_hit_sluggish_sec: float = 0.0  # Typhon T2 (3.0s Slow on first skill hit per enemy)
    focus_multi_target_on_single: bool = False  # Typhon S2 (fires all 2 arrows at single target if alone)
    basic_bind_sec: float = 0.0  # Ethan T1 (expected on-hit Bind duration)
    on_attack_sp: float = 0.0  # Amiya T1 (+3 SP per attack)
    on_kill_sp: float = 0.0  # Amiya T1 (+10 SP per kill)
    kill_in_range_sp: float = 0.0  # Warfarin T1 (+2 SP to self & 1 ally in range on enemy death)
    heal_hot_atk_ratio: float = 0.0  # Eyja Alter T1 (10% ATK/s HoT + elem recovery on heal)
    heal_hot_dur: float = 0.0
    heal_hot_max_stacks: int = 1
    skill_range_ally_elem_ratio: float = 0.0  # Eyja Alter S1 (+8% ATK/s elem recovery aura in range)
    range_ally_elem_dr: float = 0.0  # Eyja Alter T2 (-12% elemental damage taken in range)
    skill_stun_sec: float = 0.0  # Stun on skill hit (Texas Alt, Ash, Mudrock S2, Typhon, W)
    skill_stun_prob: float = 1.0
    skill_bind_sec: float = 0.0
    skill_levitate_sec: float = 0.0
    shift_push_dist: float = 0.0  # Pusher / Hookmaster route knockback (tiles)
    # Shared enemy debuffs (benefit ALL allies attacking that enemy!)
    range_res_shred_pct: float = 0.0  # Ifrit T1 (-44% RES in range!)
    range_def_shred_flat: float = 0.0
    range_slow_pct: float = 0.0  # Ines T2 (-30%), Saria S3 (-60%)
    skill_range_slow_pct: float = 0.0
    talent_fragile_pct: float = 0.0  # Suzuran T2 (+23% on Sluggish), Gnosis T1 (+27% Cold / +54% Frozen)
    skill_fragile_mult: float = 1.0  # Suzuran S3 (2.0x T2 fragile!)
    skill_arts_fragile_pct: float = 0.0  # Saria S3 (+55% Arts fragile!)
    talent_def_ignore_pct: float = 0.0  # Typhon T1 (up to 50% DEF ignore!), Schwarz
    talent_res_ignore_pct: float = 0.0
    # Ally elemental damage vs enemies (Ritualist Virtuosa / Primal Caster)
    ally_elem_type: str = ""  # "" | "NECROSIS" | "BURN"
    ally_ep_per_hit_ratio: float = 0.0
    ally_ep_aura_ratio: float = 0.0  # Virtuosa T1 (0.10 * ATK/s Necrosis in range!)
    ally_ep_scale: float = 1.0  # Virtuosa T2 (1.22x, S3 2.5x!)
    skill_ep_scale_mult: float = 1.0
    # Ally DoT / bleed / burn on enemies
    skill_enemy_dot_dps: float = 0.0
    skill_enemy_dot_dur: float = 0.0
    talent_enemy_dot_dps: float = 0.0
    talent_enemy_dot_dur: float = 0.0
    talent_on_hit_slow_pct: float = 0.0
    talent_on_hit_slow_dur: float = 0.0
    skill_dp_on_hit: float = 0.0
    skill_dodge_prob: float = 0.0
    skill_dodge_phys_only: bool = False
    skill_splash_radius: float = 0.0
    skill_evolve_cast_cnt: int = 0
    skill_death_explode_scale: float = 0.0
    skill_death_explode_radius: float = 1.7
    skill_end_freeze_shatter_scale: float = 0.0
    on_skill_kill_sp: float = 0.0
    # Team & Range Ally Buff Auras (Shining, Nightingale, Suzuran, Horn, Saria)
    range_ally_def_flat: float = 0.0  # Shining T1 (+65 DEF)
    skill_range_ally_def_pct: float = 0.0  # Shining S3 (+100% DEF)
    skill_range_ally_atk_pct: float = 0.0  # Castle-3 (+20% ATK), Shu S3 (+25% ATK), Swire/Whislash S1
    range_ally_res_flat: float = 0.0  # Nightingale T1 (+17 RES)
    skill_range_ally_res_pct: float = 0.0  # Nightingale S3 (+150% RES)
    skill_range_ally_arts_dodge: float = 0.0  # Nightingale S3 (+25% Arts dodge)
    skill_range_ally_heal_ratio: float = 0.0  # Suzuran S3 (0.20 ATK/s), Saria S3 (0.35 ATK/s)
    squad_prof_atk_pct: float = 0.0  # Horn T1 (+23% ATK to Defenders), Siege T1 (+10% ATK to Vanguards)
    squad_prof_def_pct: float = 0.0  # Siege T1 (+10% DEF to Vanguards)
    squad_prof_atk_target: str = ""  # Profession filter (e.g. "TANK", "PIONEER")
    squad_prof_sp_aura: float = 0.0  # Suzuran T1 (+0.4 SP/s to Supporters)
    squad_prof_sp_target: str = ""  # e.g. "SUPPORT"
    squad_init_dp_bonus: float = 0.0  # Texas T2 (+2 initial DP at battle start)
    squad_prof_init_sp: float = 0.0  # Bagpipe T2 (+6/+8 initial SP to all Vanguards)
    squad_prof_init_sp_target: str = ""  # e.g. "PIONEER"
    squad_prof_cost_delta: float = 0.0  # Zima T1 (-1 DP cost to all Vanguards)
    squad_prof_cost_target: str = ""  # e.g. "PIONEER"
    squad_prof_hp_pct: float = 0.0  # Nian T1 (+20% max HP to all Defenders)
    squad_prof_hp_target: str = ""  # e.g. "TANK"
    bench_only: bool = False  # Undeployed squad-passive bearer (never deployed, contributes squad passives)
    next_deploy_cost_delta: float = 0.0  # Saileach T2 (-2 DP cost to next deployed operator)
    deployed_prof_cost_delta: float = 0.0  # Elysium T1 (-2 DP cost to Snipers while deployed)
    deployed_prof_cost_target: str = ""  # e.g. "SNIPER"
    heal_sp_bonus: float = 0.0  # Saria T2 (+1 SP on heal!)
    # Special talent / passive / on-deploy mechanics
    talent_dmg_threshold: float = 0.0  # Lin T1 glass shield (negates hits <= 200; S3 3x = 600!)
    skill_dmg_threshold_mult: float = 1.0
    talent_reflect_atk_scale: float = 0.0  # Mlynar T2 (0.18 * ATK True reflect) / Hoshiguma S2 (1.0 * ATK Physical reflect)
    talent_reflect_is_physical: bool = False
    talent_reflect_is_true: bool = False
    talent_low_hp_arts_scale: float = 0.0  # Mizuki T1 bonus Arts hit on lowest-HP enemy
    skill_low_hp_arts_mult: float = 1.0  # Mizuki S1 talent_scale multiplier
    talent_low_hp_enemy_atk_pct: float = 0.0  # Mizuki T2 +ATK when enemy in range < 50% HP
    talent_atk_scale_base: float = 1.0  # Mlynar T1 1.13x base ATK scale
    talent_atk_scale_crowd: float = 1.0  # Mlynar T1 1.18x when >= cnt enemies in range
    talent_atk_scale_crowd_cnt: int = 3
    merchant_cc_negate_dp: float = 0.0  # Lee T2 extra DP to cancel stun/freeze
    merchant_cc_counter_stun: float = 0.0  # Lee T2 stun attacker sec
    merchant_cc_cd: float = 0.0  # internal 1.0s cooldown
    skill_elapsed_sec: float = 0.0  # Surtr S3 HP drain ramp parity
    skill_reflect_atk_scale: float = 0.0  # Active/infinite skill thorns reflect (Hoshiguma Alt S1, Nian S2, Bubble S2)
    skill_reflect_is_physical: bool = False
    skill_reflect_uses_def: bool = False
    second_cast_infinite: bool = False  # 2nd-cast permanent skills (Thorns S3, Typhon S2, Haruka S2, Poncirus S2, Zima Alt S2)
    second_cast_atk: float = 0.0
    second_cast_def: float = 0.0
    second_cast_bat: float = 0.0
    infinite_dp_per_sec: float = 0.0  # Ongoing DP/s while infinite_on (Poncirus S2 2nd cast)
    heal_barrier_atk_scale: float = 0.0  # Nightingale S2 power-strike barrier
    heal_counter_atk_scale: float = 0.0  # Haruka S2 heal-triggered Arts counter
    heal_counter_targets: int = 3
    heal_counter_radius: float = 1.7
    ammo_per_attack: int = 1  # Chen Alter S3 consumes 2 ammo per 2-hit attack
    ammo_only_on_status_heal: bool = False  # Lumen S3 consumes ammo only when cleansing status
    spreadshooter_full_range_skill: bool = False  # Chen Alter S3 applies 1.5x trait to whole range
    skill_fragile_pct: float = 0.0  # Direct skill fragile on hit (SilverAsh Alter S3 +30%)
    passive_zone_dps_ratio: float = 0.0  # Passive ground Arts zone DPS even off-skill (Pramanix Alter T1 Snowfall)
    skill_bonus_true_atk_scale: float = 0.0  # Bonus True damage on skill hit (Mlynar S3 +12% True)
    talent_revive_once: bool = False  # Horn T2 second-life revive (-50% max HP, +ASPD, +DEF)
    talent_revive_hp_mult: float = 0.5
    talent_revive_aspd: float = 0.0
    talent_revive_def_pct: float = 0.0
    talent_revive_freeze_sec: float = 0.0  # Pramanix Alter T2: freeze all enemies in range on lethal revive
    talent_on_damaged_cold_sec: float = 0.0  # Pramanix Alter T2: apply Cold to attacker when hit
    deploy_auto_spawned: bool = False
    periodic_sp_gain: float = 0.0  # Ifrit T2 (+2 SP every 5.5s!)
    periodic_sp_interval: float = 0.0
    time_stack_interval: float = 0.0  # Saria T1 (+6% ATK / +5% DEF every 20s up to 5)
    time_stack_max: int = 0
    time_stack_atk_pct: float = 0.0
    time_stack_def_pct: float = 0.0
    innate_stealth: bool = False  # Passive stealth/camo
    skill_stealth: bool = False  # Ines S2 / Firewatch S1 stealth during skill
    on_deploy_aoe_atk_scale: float = 0.0  # Texas Alt S2/S3 / Ines S3 instant deploy burst!
    on_deploy_aoe_hits: int = 1
    on_deploy_global_heal: float = 0.0  # Lancet-2 (+500 HP global heal on deploy)
    on_deploy_fragile_pct: float = 0.0  # THRM-EX (+30% fragile on deploy AoE)
    on_deploy_fragile_dur: float = 0.0  # THRM-EX (8s fragile)
    on_deploy_stun_sec: float = 0.0
    on_deploy_res_shred_pct: float = 0.0
    on_deploy_barrier_ratio: float = 0.0  # Gravel S2 (+250% decaying barrier on deploy)
    on_deploy_def_pct: float = 0.0  # Gravel S1 (+400% decaying DEF on deploy)
    on_deploy_buff_dur: float = 0.0
    free_first_deploy: bool = False  # Ines S3 (0 DP first deploy!)
    # Tile buffs/hazards at placement
    tile_def_mult: float = 1.0
    tile_regen_hps: float = 0.0
    tile_hazard_dps: float = 0.0
    tile_air_atk_mult: float = 1.0
    tile_camouflage: bool = False
    # Live mutable state
    deployed: bool = False
    deploy_order: int = 0
    deploy_count: int = 0
    last_paid_cost: float = 0.0
    deployed_at_sec: float = 0.0
    has_cast_skill: bool = False
    skill_cast_count: int = 0
    retreat_count: int = 0
    permanently_retired: bool = False
    cooldown_left: float = 0.0
    atk_cd: float = 0.0
    sp: float = 0.0
    skill_left: float = 0.0
    ammo_left: int = 0
    infinite_on: bool = False
    def_debuff_pct: float = 0.0
    def_debuff_left: float = 0.0
    def_debuff_flat: float = 0.0
    def_debuff_flat_left: float = 0.0
    # Elemental damage, Cold/Freeze, ASPD debuff, Burn DoT, & Bind state
    elem_gauge: float = 0.0
    elem_type_active: str = ""
    corrosion_def_loss: float = 0.0
    burn_res_debuff_left: float = 0.0
    necrosis_left: float = 0.0
    cold_left: float = 0.0
    frozen_left: float = 0.0
    aspd_debuff: float = 0.0
    aspd_debuff_left: float = 0.0
    dot_burn_dps: float = 0.0
    dot_burn_left: float = 0.0
    dot_burn_burst: float = 0.0
    bound_by_eid: int = -1
    bind_left: float = 0.0
    bind_dps: float = 0.0
    shield_stacks: int = 0
    shield_timer: float = 0.0
    barrier_hp: float = 0.0
    kill_aspd_stacks: int = 0
    undying_left: float = 0.0
    undying_triggered: bool = False
    skill_invuln_left: float = 0.0
    skill_hp_applied: float = 0.0
    stun_left: float = 0.0
    # Live mutable state for new ally mechanics
    status_res_left: float = 0.0  # Therapist Medic Status Resistance (halves Stun/Cold/Freeze!)
    liberator_charge: float = 0.0  # 0.0 .. 1.0 over 40s off-skill
    doll_left: float = 0.0  # Dollkeeper Substitute active timer (>0 -> 0 block, unhealable, AoE DoT/slow)
    revived_second_life: bool = False  # Horn T2 triggered once per deploy
    mystic_charges: int = 0  # Mystic Caster stored charges (0..3)
    mystic_charge_cd: float = 0.0
    funnel_target_eid: int = -1
    funnel_ramp_hits: int = 0
    merchant_dp_timer: float = 3.0
    periodic_sp_timer: float = 0.0
    time_stacks: int = 0
    time_stack_timer: float = 0.0
    deploy_def_buff_left: float = 0.0
    deploy_def_buff_total: float = 0.0
    first_hit_eids: set[int] = field(default_factory=set)
    hot_hps: float = 0.0
    hot_elem_hps: float = 0.0
    hot_left: float = 0.0
    hot_stacks: int = 0
    blocked_enemy_ids: list[int] = field(default_factory=list)
    # Multi-charge, AUTO/MANUAL skill type, remaining 12 sub-professions, tile blackboards & frontswing
    skill_type: str = "MANUAL"  # "MANUAL" | "AUTO" | "PASSIVE"
    max_charges: int = 1
    is_incantation_medic: bool = False  # Deals Arts dmg & heals lowest-HP ally in range for 50% of dmg!
    is_abjurer: bool = False  # blessing: heals on skill + 15% Sanctuary DR for allies <40% HP
    is_duelist: bool = False  # SP only recovers while blocking an enemy
    is_hunter: bool = False  # Ammo-based basic attacks; reloads +1 ammo per BAT when idle
    hunter_ammo_max: int = 8
    hunter_ammo: int = 8
    is_loopshooter: bool = False  # Boomerang travel-time scaling (faster vs close targets)
    is_crusher: bool = False
    is_primal_melee: bool = False  # primprotector / primguard
    is_skywalker: bool = False
    is_soulcaster: bool = False
    is_alchemist: bool = False
    is_craftsman: bool = False
    skill_sleep_sec: float = 0.0
    skill_fear_sec: float = 0.0
    tile_volcano_dmg: float = 0.0
    tile_volcano_cd: float = 0.0
    tile_volcano_timer: float = 0.0
    tile_aspd_bonus: float = 0.0
    tile_atk_mult: float = 1.0
    tile_regen_pct_per_sec: float = 0.0
    frontswing_sec: float = 0.0
    was_engaging: bool = False
    unlock_at_sec: float = 0.0
    # Authentic Arknights Shift (Forced Movement) mechanics
    shift_mode: str = ""  # "" | "PUSH" | "PUSH_RADIAL" | "PULL"
    shift_force_level: int = -99  # Exact Force Level from skill_table blackboard (0..3)
    shift_on_cast_instant: bool = False  # Instant AoE/multi-target shift on skill cast (Shaw S2, Weedy S3, Rope S2...)
    shift_on_deploy: bool = False  # On-deploy radial shift (Phantom S3)
    shift_wall_stun_sec: float = 0.0  # Wall/highland collision stun (Enforcer S1/S2)
    shift_move_true_dmg_per_tile: float = 0.0  # Distance-moved True DMG (Weedy S3: 1200 True / tile)
    shift_move_true_dmg_dur: float = 0.0
    shift_global_weightless: bool = False  # Global -1 enemy weight during skill (Angelina S3)
    tile_force_bonus: int = 0  # +1 Force on `tile_bigforce`
    shift_race_force_bonus: int = 0  # +1 Force vs Infected Creatures (Snowsant T1)
    is_global_skill_range: bool = False
    skill_splash_scale: float = 1.0
    skill_taunt_delta: int = 0
    skill_ignore_dodge: bool = False
    shift_push_other_in_range: bool = False
    # Authentic Ulpianus (and similar) mechanics: on-damaged flat heal, kill stat stacks, Abyssal share, anchor dash S3
    on_damaged_heal_flat: float = 0.0  # Ulpianus T1: 100 HP per hit taken
    on_damaged_heal_low_hp_flat: float = 0.0  # Ulpianus T1 (<50% HP): 160 HP per hit taken
    on_damaged_heal_low_hp_ratio: float = 0.5
    skill_on_damaged_heal_mult: float = 1.0  # Ulpianus S2: 2.0x -> 200 / 320 HP per hit taken
    on_damaged_dot_cd: float = 0.0
    on_kill_hp_flat: float = 0.0  # Ulpianus T2: +120 max HP per kill (up to 9 stacks)
    on_kill_atk_flat: float = 0.0  # Ulpianus T2: +30 base ATK per kill (up to 9 stacks)
    on_kill_stat_max_stacks: int = 0
    on_kill_abyssal_share: float = 0.0  # 0.5 -> other Abyssal Hunters gain 50% of stacks
    is_abyssal_hunter: bool = False
    abyssal_aura_regen_pct: float = 0.0  # Gladiia T1 / Mod X: +2.5%/+3.5% max HP/sec to ALL Abyssal Hunters
    abyssal_aura_dmg_red: float = 0.0  # Gladiia Mod X: -30% Phys & Arts dmg taken for ALL Abyssal Hunters
    skill_lifesteal_ratio: float = 0.0  # e.g., Hoshiguma Alter S2: heals % of skill damage dealt
    kill_stat_stacks: int = 0
    abyssal_bonus_hp_applied: float = 0.0
    abyssal_bonus_atk_flat: float = 0.0
    is_anchor_dash_skill: bool = False  # Ulpianus S3: 1-time 6-tile anchor throw AoE+stun+dash, melee 1-1 during 25s, return on end
    anchor_impact_atk_scale: float = 0.0
    anchor_impact_stun_sec: float = 0.0
    anchor_impact_radius: float = 1.8
    anchor_dashed: bool = False
    anchor_origin_hint: TilePlacementHint | None = None
    # Dynamic runtime auto-spawned token support (return markers, skill summons, auto-planted traps)
    auto_spawn_spec: AutoSpawnTokenSpec | None = None
    is_auto_spawned: bool = False
    despawn_on_owner_skill_end: bool = False
    despawn_at_sec: float = 0.0
    auto_trap_stun_sec: float = 0.0
    auto_trap_sluggish_sec: float = 0.0
    audio_buff_mode: int = 0
    audio_buff_left: float = 0.0
    devoured_by_eid: int = -1

    def current_deploy_cost(self) -> float:
        """Authentic Arknights redeploy cost scaling: 1.0x -> 1.5x -> 2.0x (tokens & no-inflation talents stay flat)."""
        if self.free_first_deploy and self.deploy_count == 0:
            return 0.0
        if self.is_token or self.deploy_count <= 0 or self.no_redeploy_cost_inflation:
            return self.deploy_cost
        if self.deploy_count == 1:
            return float(int(math.floor(self.deploy_cost * 1.5)))
        return float(int(self.deploy_cost * 2.0))

    def retreat_refund_dp(self) -> float:
        """DP refunded on voluntary tactical retreat (50% normal, 100% Charger vanguard)."""
        if self.is_trap or self.last_paid_cost <= 0.0:
            return 0.0
        return float(int(math.floor(self.last_paid_cost * self.retreat_refund_ratio)))


@dataclass
class _EnemyUnit:
    eid: int
    spec: StageEnemyEntry
    route: SimRoute
    col: float
    row: float
    hp: float
    max_hp: float
    wave_idx: int = 0
    step_idx: int = 0
    wait_left: float = 0.0
    wait_until_play_time: float = 0.0
    invisible: bool = False
    alive: bool = True
    leaked: bool = False
    blocked_by_uid: int = -1
    atk_cd: float = 0.0
    revived_once: bool = False
    revive_invuln: float = 0.0
    revive_invuln_total: float = 0.0
    silenced_left: float = 0.0
    slow_left: float = 0.0
    slow_pct: float = 0.0
    # Authentic Ally-to-Enemy CC, Shared Debuffs, DoT & Elemental Gauge
    stun_left: float = 0.0
    bind_left: float = 0.0
    sluggish_left: float = 0.0  # -80% move speed!
    cold_left: float = 0.0
    frozen_left: float = 0.0  # Stopped + cannot attack + -15 RES!
    levitate_left: float = 0.0
    sleep_left: float = 0.0  # Stopped + cannot attack + wakes on damage (unless sleep_immune)
    fear_left: float = 0.0  # Unblockable retreat/halt (unless feared_immune)
    # Authentic Shift / Unbalance 2D sliding kinematics & Weedy S3 distance-moved True DMG
    unbalance_left: float = 0.0
    shift_vx: float = 0.0
    shift_vy: float = 0.0
    shift_is_pull: bool = False
    shift_rem_dist: float = 0.0
    shift_wall_stun_sec: float = 0.0
    shift_source_label: str = ""
    pit_killed: bool = False
    move_true_dmg_per_tile: float = 0.0
    move_true_dmg_left: float = 0.0
    def_shred_flat: float = 0.0
    def_shred_pct: float = 0.0
    res_shred_flat: float = 0.0
    res_shred_pct: float = 0.0
    shred_left: float = 0.0
    fragile_pct: float = 0.0
    arts_fragile_pct: float = 0.0
    fragile_left: float = 0.0
    dot_dps: float = 0.0
    dot_left: float = 0.0
    dot_sources: dict[int, list[float]] = field(default_factory=dict)  # attacker_uid -> [dps, time_left]
    elem_gauge: float = 0.0
    elem_type_active: str = ""
    necrosis_left: float = 0.0  # 800 Elemental DPS + -50% enemy ATK for 15s!
    burn_res_debuff_left: float = 0.0  # -20 enemy RES for 10s!
    aoe_skill_cd: float = 0.0
    power_skill_cd: float = 0.0
    dot_skill_cd: float = 0.0
    heal_skill_cd: float = 0.0
    bind_cd: float = 0.0
    summon_cd: float = 0.0
    summon_casts: int = 0
    shield_stacks: int = 0
    shield_refresh_cd: float = 0.0
    firing_halt_left: float = 0.0
    barrier_hp: float = 0.0
    blink_cd: float = 0.0
    stun_cd: float = 0.0
    charge_time: float = 0.0
    is_spawned_child: bool = False
    altar_enhanced: bool = False
    devoured_once: bool = False
    devoured_ally_uid: int = -1
    evade_left: float = 0.0
    evade_hp_triggered: bool = False
    dormant_left: float = 0.0
    dormant_awake: bool = False
    death_spawn_cnt_left: int = 0
    quicksand_sec: float = 0.0
    # Wave g6 P0 event/chapter enemy states
    souls_absorbed: int = 0
    land_cnt: int = 0
    land_cd: float = 0.0
    land_wait_left: float = 0.0
    is_landed: bool = False
    elk_charge_cd_left: float = 0.0
    elk_charge_progress: float = 0.0
    hole_timer: float = 0.0
    hole_awake: bool = True
    def_perm_mult: float = 1.0
    def_res_stripped: bool = False
    spy_first_hit_done: bool = False
    first_hit_boom_done: bool = False
    civilian_verified: bool = False
    yin_yang: int = -1
    last_yy_switch_rc: tuple[int, int] = (-1, -1)
    barrier_refresh_timer: float = 0.0
    black_fog_stage: int = 0
    last_attacker_rc: tuple[float, float] = (-1.0, -1.0)
    storm_boost_stacks: int = 0
    miner_blockers_cnt: int = 0
    mark_explode_uid: int = -1
    mark_explode_left: float = 0.0
    mark_explode_atk: float = 0.0
    mark_explode_scale: float = 0.0
    mark_explode_radius: float = 1.7
    # Wave g7 enemy ammo / reload state
    ammo_left: int = 0
    reload_cd: float = 0.0
    # Wave g11 Dublinn ember hit-count revive
    ember_hp_left: int = 0
    ember_timer: float = 0.0
    # Wave g12 dynamic rerouting, conditional DR, prism debuff, high-freq skills
    was_detoured: bool = False
    barrel_dr_stripped: bool = False
    prism_debuff_left: float = 0.0
    courage_cd_left: float = 0.0
    courage_left: float = 0.0
    spin_aoe_cd_left: float = 0.0
    spin_aoe_left: float = 0.0
    spin_aoe_tick: float = 0.0
    sky_proj_cd_left: float = 0.0

    @property
    def remaining_steps(self) -> float:
        """Exact continuous Euclidean remaining distance along route to defense goal."""
        n = len(self.route.steps)
        if self.step_idx >= n - 1:
            return 0.0
        nxt = self.route.steps[self.step_idx + 1]
        cur_seg = 0.0 if nxt.teleport_jump else math.hypot(nxt.col - self.col, nxt.row - self.row)
        tail = (
            self.route.cum_dist_from_end[self.step_idx + 1]
            if len(self.route.cum_dist_from_end) == n
            else float(max(0, n - 2 - self.step_idx))
        )
        return max(0.0, cur_seg + tail)


@dataclass
class _BattleDevice:
    """Live battlefield gimmick device parsed from `predefines.tokenInsts` or deployed from `predefines.tokenCards` (Altar, Mine, Ballista, Gramophone, Blizzard, etc.)."""

    device_id: str
    alias: str
    row: int
    col: int
    direction: int  # 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
    level: int = 1
    active: bool = True
    unlock_at_sec: float = 0.0
    unlock_wave_idx: int = -1
    unlock_rel_sec: float = 0.0
    cd_left: float = 0.0
    triggered: bool = False
    charge: float = 0.0
    arm_left: float = 0.0
    arm_total: float = 0.0
    is_player_card: bool = False
    hp: float = 0.0
    max_hp: float = 0.0
    defense: float = 0.0
    duration: float = 0.0
    duration_left: float = 0.0
    value: float = 0.0
    blackboard: dict[str, float] = field(default_factory=dict)


# Cached game-table lookups for exact skill level (Lv.1..10), phase talents, potentials, and modules
_SKILL_TABLE_CACHE: dict[str, Any] | None = None
_CHAR_TABLE_CACHE: dict[str, Any] | None = None
_BATTLE_EQUIP_CACHE: dict[str, Any] | None = None


def _load_excel_json_cached(filename: str) -> dict[str, Any]:
    primary_lang = ""
    data: dict[str, Any] = {}
    for lang in ("kr", "en", "cn"):
        p = DATA_DIR / lang / "gamedata" / "excel" / filename
        if p.exists():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
                    primary_lang = lang
                    break
            except Exception:
                return {}
    if not primary_lang:
        return {}
    if primary_lang != "cn":
        cn_p = DATA_DIR / "cn" / "gamedata" / "excel" / filename
        if cn_p.exists():
            try:
                cn_data = json.loads(cn_p.read_text(encoding="utf-8"))
                if isinstance(cn_data, dict):
                    use_nested = filename == "uniequip_table.json"
                    for k, v in cn_data.items():
                        if k not in data:
                            data[k] = v
                        elif use_nested and isinstance(data[k], dict) and isinstance(v, dict):
                            for sk, sv in v.items():
                                data[k].setdefault(sk, sv)
            except Exception:
                pass
    return data


_STAGE_CARD_LOADOUT_CACHE: dict[str, Any] = {}


def make_stage_card_hint(
    device_id: str,
    row: int,
    col: int,
    *,
    token_name: str = "",
) -> TilePlacementHint:
    """Create a synthetic `TilePlacementHint` for a deployable stage token card (e.g., `trap_012_mine`)."""
    cid = str(device_id).strip()
    label = token_name or ("방해지뢰" if cid == "trap_012_mine" else ("폭탄" if cid == "trap_018_bomb" else cid))
    lo = _STAGE_CARD_LOADOUT_CACHE.get(cid)
    if lo is None:
        from src.core.models import OperatorStats
        from src.operators.loadout import build_all_loadouts

        op = OperatorStats(
            char_id=cid,
            name=label,
            rarity=3,
            profession="SPECIAL",
            sub_profession_id="trap",
            position="MELEE",
            max_phase=0,
            max_level=1,
            max_hp=100,
            atk=2000,
            defense=0,
            magic_resistance=0,
            cost=5,
            block_cnt=0,
            attack_speed=100.0,
            base_attack_time=1.0,
            respawn_time=5,
        )
        lo = build_all_loadouts([op])[0]
        _STAGE_CARD_LOADOUT_CACHE[cid] = lo
    if cid == "trap_012_mine":
        # Authentic `trap_012_mine` (방해지뢰): rangeId `0-1`, explosion radius 0.55 tiles (its own tile).
        blast_cells: tuple[tuple[int, int], ...] = ((int(row), int(col)),)
    elif cid == "trap_018_bomb":
        # Authentic `trap_018_bomb` (미스터 럼블): rangeId `x-5` (center + 4 cardinal neighbors).
        blast_cells = (
            (int(row), int(col)),
            (int(row) - 1, int(col)),
            (int(row) + 1, int(col)),
            (int(row), int(col) - 1),
            (int(row), int(col) + 1),
        )
    else:
        blast_cells = ((int(row), int(col)),)
    return TilePlacementHint(
        row=int(row),
        col=int(col),
        direction=0,
        loadout=lo,
        role_tag="방해지뢰" if cid == "trap_012_mine" else "스테이지 장치",
        reason="스테이지 제공 지뢰/장치 설치",
        base_range_cells=((int(row), int(col)),),
        skill_range_cells=blast_cells,
        is_token=True,
        token_name=label,
        token_index=1,
        token_total=1,
        uses_deploy_limit=False,
        owner_rc=None,
        pre_deployed=False,
    )


def _lookup_skill_level_data(skill_id: str, skill_level: int) -> dict[str, Any] | None:
    """Return exact `levels[skill_level - 1]` dict from `skill_table.json` if available."""
    global _SKILL_TABLE_CACHE
    if _SKILL_TABLE_CACHE is None:
        _SKILL_TABLE_CACHE = _load_excel_json_cached("skill_table.json")
    entry = _SKILL_TABLE_CACHE.get(skill_id)
    if not isinstance(entry, dict):
        return None
    levels = entry.get("levels")
    if not isinstance(levels, list) or not levels:
        return None
    idx = max(0, min(len(levels) - 1, int(skill_level) - 1))
    lv = levels[idx]
    return lv if isinstance(lv, dict) else None


def _lookup_char_table_data(char_id: str) -> dict[str, Any] | None:
    """Return raw `character_table.json` entry for exact phase talents & potential bonuses."""
    global _CHAR_TABLE_CACHE
    if _CHAR_TABLE_CACHE is None:
        _CHAR_TABLE_CACHE = _load_excel_json_cached("character_table.json")
    entry = _CHAR_TABLE_CACHE.get(char_id)
    return entry if isinstance(entry, dict) else None


def _parse_phase_int(val: Any) -> int:
    if isinstance(val, int):
        return max(0, min(2, val))
    s = str(val or "PHASE_0").upper()
    if s.endswith("2"):
        return 2
    if s.endswith("1"):
        return 1
    return 0


def _lookup_potential_bonuses(char_id: str, potential_rank: int) -> dict[str, float]:
    """Sum exact `attributeModifiers` from `potentialRanks[0:potential_rank]` in `character_table.json`."""
    bonuses: dict[str, float] = {}
    if potential_rank <= 0:
        return bonuses
    ct = _lookup_char_table_data(char_id)
    if ct is None:
        return bonuses
    ranks = ct.get("potentialRanks") or []
    for pr in ranks[: max(0, min(5, int(potential_rank)))]:
        if not isinstance(pr, dict):
            continue
        buff = pr.get("buff") or {}
        attrs = buff.get("attributes") or {}
        for mod in attrs.get("attributeModifiers") or []:
            if not isinstance(mod, dict):
                continue
            atype = str(mod.get("attributeType") or "").upper()
            try:
                val = float(mod.get("value") or 0.0)
            except (TypeError, ValueError):
                continue
            if atype and val != 0.0:
                bonuses[atype] = bonuses.get(atype, 0.0) + val
    return bonuses


def _lookup_module_attr_bonuses(equip_id: str, equip_level: int) -> dict[str, float]:
    """Return exact `attributeBlackboard` bonuses for `(equip_id, equip_level)` from `battle_equip_table.json`."""
    global _BATTLE_EQUIP_CACHE
    bonuses: dict[str, float] = {}
    if not equip_id or equip_level <= 0:
        return bonuses
    if _BATTLE_EQUIP_CACHE is None:
        _BATTLE_EQUIP_CACHE = _load_excel_json_cached("battle_equip_table.json")
    eq = _BATTLE_EQUIP_CACHE.get(equip_id)
    if not isinstance(eq, dict):
        return bonuses
    chosen_phase: dict[str, Any] | None = None
    for ph in eq.get("phases") or []:
        if not isinstance(ph, dict):
            continue
        lv = int(ph.get("equipLevel") or 0)
        if lv <= equip_level and (chosen_phase is None or lv > int(chosen_phase.get("equipLevel") or 0)):
            chosen_phase = ph
    if chosen_phase is None:
        return bonuses
    for item in chosen_phase.get("attributeBlackboard") or []:
        if isinstance(item, dict) and item.get("key") is not None and item.get("value") is not None:
            try:
                bonuses[str(item["key"])] = float(item["value"])
            except (TypeError, ValueError):
                pass
    return bonuses


def _resolve_phase_talents(
    op: OperatorStats,
    phase: int,
    level: int,
    potential_rank: int,
) -> list[Any]:
    """Return exact unlocked talent descriptions & blackboards for `(phase, level, potential_rank)`."""
    from src.core.models import TalentSummary

    ct = _lookup_char_table_data(op.char_id)
    if ct is not None and isinstance(ct.get("talents"), list):
        resolved: list[TalentSummary] = []
        for idx_t, tal in enumerate(ct.get("talents") or []):
            if not isinstance(tal, dict):
                continue
            best_cand: dict[str, Any] | None = None
            best_key = (-1, -1, -1)
            for cand in tal.get("candidates") or []:
                if not isinstance(cand, dict) or cand.get("isHideTalent"):
                    continue
                uc = cand.get("unlockCondition") or {}
                req_p = _parse_phase_int(uc.get("phase"))
                req_lv = int(uc.get("level") or 1)
                req_pot = int(cand.get("requiredPotentialRank") or 0)
                if phase < req_p or (phase == req_p and level < req_lv) or potential_rank < req_pot:
                    continue
                ckey = (req_p, req_lv, req_pot)
                if ckey >= best_key:
                    best_key = ckey
                    best_cand = cand
            if best_cand is None:
                continue
            desc = re.sub(r"<[^>]+>", "", str(best_cand.get("description") or "")).strip()
            bb: dict[str, float] = {}
            for item in best_cand.get("blackboard") or []:
                if isinstance(item, dict) and item.get("key") is not None and item.get("value") is not None:
                    try:
                        bb[str(item["key"])] = float(item["value"])
                    except (TypeError, ValueError):
                        pass
            if not desc and not bb:
                continue
            resolved.append(
                TalentSummary(
                    name=str(best_cand.get("name") or f"재능 {idx_t + 1}"),
                    description=desc,
                    blackboard=bb,
                )
            )
        return resolved
    # Fallback when character_table.json is absent: gate by phase
    if phase >= 1 or (op.max_phase == 0 and (op.rarity <= 1 or level >= 30)):
        return [t for t in op.talents if int(getattr(t, "unlock_phase", 1)) <= phase]
    return []


def _lookup_module_part_overrides(
    equip_id: str,
    equip_level: int,
    phase: int,
    level: int,
    potential_rank: int,
) -> tuple[list[Any], dict[str, float], str]:
    """Extract module `parts` (`TRAIT` & `TALENT` overrides) from `battle_equip_table.json`."""
    from src.core.models import TalentSummary

    global _BATTLE_EQUIP_CACHE
    extra_talents: list[TalentSummary] = []
    trait_bb_add: dict[str, float] = {}
    trait_desc_add: list[str] = []
    if not equip_id or equip_level <= 0:
        return extra_talents, trait_bb_add, ""
    if _BATTLE_EQUIP_CACHE is None:
        _BATTLE_EQUIP_CACHE = _load_excel_json_cached("battle_equip_table.json")
    eq = _BATTLE_EQUIP_CACHE.get(equip_id)
    if not isinstance(eq, dict):
        return extra_talents, trait_bb_add, ""
    chosen_phase: dict[str, Any] | None = None
    for ph in eq.get("phases") or []:
        if not isinstance(ph, dict):
            continue
        lv = int(ph.get("equipLevel") or 0)
        if lv <= equip_level and (chosen_phase is None or lv > int(chosen_phase.get("equipLevel") or 0)):
            chosen_phase = ph
    if chosen_phase is None:
        return extra_talents, trait_bb_add, ""

    for pt in chosen_phase.get("parts") or []:
        if not isinstance(pt, dict):
            continue
        tr_bundle = pt.get("overrideTraitDataBundle") or {}
        if isinstance(tr_bundle, dict) and tr_bundle.get("candidates"):
            best_c = None
            best_k = (-1, -1, -1)
            for c in tr_bundle["candidates"]:
                if not isinstance(c, dict):
                    continue
                uc = c.get("unlockCondition") or {}
                rp, rlv, rpot = _parse_phase_int(uc.get("phase")), int(uc.get("level") or 1), int(c.get("requiredPotentialRank") or 0)
                if phase < rp or (phase == rp and level < rlv) or potential_rank < rpot:
                    continue
                if (rp, rlv, rpot) >= best_k:
                    best_k = (rp, rlv, rpot)
                    best_c = c
            if best_c is not None:
                add_d = re.sub(r"<[^>]+>", "", str(best_c.get("additionalDescription") or best_c.get("overrideDescripton") or "")).strip()
                if add_d:
                    trait_desc_add.append(add_d)
                for b in best_c.get("blackboard") or []:
                    if isinstance(b, dict) and b.get("key") is not None and b.get("value") is not None:
                        try:
                            trait_bb_add[str(b["key"])] = float(b["value"])
                        except (TypeError, ValueError):
                            pass

        tal_bundle = pt.get("addOrOverrideTalentDataBundle") or {}
        if isinstance(tal_bundle, dict) and tal_bundle.get("candidates"):
            best_c = None
            best_k = (-1, -1, -1)
            for c in tal_bundle["candidates"]:
                if not isinstance(c, dict):
                    continue
                uc = c.get("unlockCondition") or {}
                rp, rlv, rpot = _parse_phase_int(uc.get("phase")), int(uc.get("level") or 1), int(c.get("requiredPotentialRank") or 0)
                if phase < rp or (phase == rp and level < rlv) or potential_rank < rpot:
                    continue
                if (rp, rlv, rpot) >= best_k:
                    best_k = (rp, rlv, rpot)
                    best_c = c
            if best_c is not None:
                udesc = re.sub(r"<[^>]+>", "", str(best_c.get("upgradeDescription") or best_c.get("description") or "")).strip()
                ubb: dict[str, float] = {}
                for b in best_c.get("blackboard") or []:
                    if isinstance(b, dict) and b.get("key") is not None and b.get("value") is not None:
                        try:
                            ubb[str(b["key"])] = float(b["value"])
                        except (TypeError, ValueError):
                            pass
                if udesc or ubb:
                    extra_talents.append(
                        TalentSummary(
                            name=str(best_c.get("name") or f"모듈강화({equip_id})"),
                            description=udesc or " ".join(trait_desc_add),
                            blackboard=ubb,
                        )
                    )
    return extra_talents, trait_bb_add, " ".join(trait_desc_add)


_ENEMY_DOT_DESC_RE = re.compile(r"(초당.{0,28}(?:마법|물리|트루)\s*대미지|중독|출혈)")


def _extract_enemy_dot_from_bb(
    desc: str,
    bb: dict[str, Any],
    base_atk: float,
    *,
    is_skill: bool = False,
) -> tuple[float, float]:
    """Extract `(dot_dps, dot_dur)` for enemy-directed DoTs across all Arknights blackboard key conventions."""
    if not bb:
        return (0.0, 0.0)
    low_bb: dict[str, float] = {}
    for k, v in bb.items():
        try:
            low_bb[str(k).lower()] = float(v)
        except (TypeError, ValueError):
            pass

    dot_dps = 0.0
    dot_dur = 0.0

    def _pick_dur(prefix: str = "", default: float = 3.0) -> float:
        cands: list[str] = []
        if prefix:
            cands.extend([f"{prefix}.duration", f"{prefix}@duration"])
        cands.extend(
            [
                "dot_duration",
                "debuff_duration",
                "attack@duration",
                "bleed_duration",
                "burn_duration",
                "duration",
                "projectile_delay_time",
                "max_duration",
                "hit_duration",
                "attack@sluggish",
            ]
        )
        for ck in cands:
            val = low_bb.get(ck, 0.0)
            if val >= 1.0:
                return min(30.0, val)
        return default

    dot_iv = max(
        0.5,
        float(
            next(
                (
                    v
                    for k, v in low_bb.items()
                    if (k == "interval" or k.endswith(".interval") or k.endswith("@interval")) and v > 0.0
                ),
                1.0,
            )
        ),
    )
    m_stk = max(
        1.0,
        float(
            low_bb.get("max_stack_cnt")
            or low_bb.get("attack@max_stack_cnt")
            or low_bb.get("max_cnt")
            or 1.0
        ),
    )
    exp_stk = min(3.5, max(1.0, m_stk * 0.7)) if m_stk >= 2.0 else 1.0

    # 1) Explicit DoT / Poison / Bleed / Burn keys (unambiguous enemy DoT regardless of phrasing)
    for bk, bv in low_bb.items():
        if bv <= 0.0:
            continue
        if bk == "poison_damage" or bk.endswith(".poison_damage") or bk.endswith("@poison_damage"):
            pref = bk.rsplit(".", 1)[0] if "." in bk else (bk.rsplit("@", 1)[0] if "@" in bk else "")
            dot_dps = max(dot_dps, bv / dot_iv)
            dot_dur = max(dot_dur, _pick_dur(pref, 3.0))
        elif bk == "dot_damage" or bk.endswith(".dot_damage") or bk.endswith("@dot_damage"):
            pref = bk.rsplit(".", 1)[0] if "." in bk else (bk.rsplit("@", 1)[0] if "@" in bk else "")
            dot_dps = max(dot_dps, bv / dot_iv)
            dot_dur = max(dot_dur, _pick_dur(pref, 6.0))
        elif bk == "bleed_atk_scale" or bk.endswith(".bleed_atk_scale"):
            dot_dps = max(dot_dps, base_atk * bv / dot_iv)
            dot_dur = max(dot_dur, _pick_dur("", 3.0))
        elif bk == "burn.atk_scale" or bk.endswith(".burn.atk_scale") or bk.endswith("@burn.atk_scale"):
            dot_dps = max(dot_dps, base_atk * bv / dot_iv)
            dot_dur = max(dot_dur, _pick_dur("", 3.0))
        elif "[dot]." in bk and (bk.endswith(".atk_scale") or bk.endswith(".atk_ratio")):
            pref = bk.rsplit(".", 1)[0]
            dot_dps = max(dot_dps, base_atk * bv / dot_iv)
            dot_dur = max(dot_dur, _pick_dur(pref, 4.0))

    if dot_dps > 0.0:
        return (dot_dps, dot_dur)

    # 2) Contextual enemy-DoT keys backed by description cues (excludes Dollkeeper substitute & self-HP drain)
    if not desc or "<대역>" in desc or not _ENEMY_DOT_DESC_RE.search(desc):
        return (0.0, 0.0)
    if ("자신의 HP" in desc or "초당 HP가" in desc) and not any(
        k in desc for k in ("적에게 초당", "목표에게 초당", "목표에 초당", "중독", "출혈")
    ):
        return (0.0, 0.0)
    is_attack_or_debuff = any(
        k in desc
        for k in (
            "공격 시",
            "공격이",
            "공격할 때마다",
            "공격받은",
            "명중",
            "중독",
            "출혈",
            "바둑돌",
            "저지한 적",
            "포자 범위",
            "연금 유닛",
            "지정해",
        )
    )
    if not is_attack_or_debuff:
        return (0.0, 0.0)

    for fk in ("damage[normal]", "magic_value", "attack@value", "damage"):
        fv = low_bb.get(fk, 0.0)
        if fv >= 10.0:
            dur = _pick_dur("", 0.0)
            if dur >= 1.0:
                dot_dps = max(dot_dps, fv * exp_stk / dot_iv)
                dot_dur = max(dot_dur, dur)
                break
    if dot_dps > 0.0:
        return (dot_dps, dot_dur)

    if low_bb.get("atk_ratio", 0.0) > 0.0:
        dur = _pick_dur("", 0.0)
        if dur >= 2.0:
            dot_dps = max(dot_dps, base_atk * low_bb["atk_ratio"] * exp_stk / dot_iv)
            dot_dur = max(dot_dur, dur)
    elif low_bb.get("damage_addition", 0.0) > 0.0:
        cap_r = max(low_bb["damage_addition"], low_bb.get("attack@max_cnt", 0.0), low_bb.get("max_cnt", 0.0))
        dot_dps = max(dot_dps, base_atk * min(cap_r, low_bb["damage_addition"] * 3.0))
        dot_dur = max(dot_dur, _pick_dur("", 5.0))
    else:
        for bk, bv in low_bb.items():
            if bv <= 0.0 or bv > 3.0:
                continue
            if "[enemy].atk_scale" in bk:
                dot_dps = max(dot_dps, base_atk * bv / dot_iv)
                dot_dur = max(dot_dur, _pick_dur("", 2.0))
            elif (not is_skill) and bk in ("atk_scale", "attack@atk_scale"):
                dur = _pick_dur("", 0.0)
                if dur >= 2.0:
                    dot_dps = max(dot_dps, base_atk * bv * exp_stk / dot_iv)
                    dot_dur = max(dot_dur, dur)
            elif is_skill and bk in ("atk_scale", "attack@atk_scale") and any(
                k in desc for k in ("포자 범위", "연금 유닛", "바둑돌", "회전 수리검", "지정해")
            ):
                dur = _pick_dur("", 0.0)
                if dur >= 1.0:
                    dot_dps = max(dot_dps, base_atk * bv / dot_iv)
                    dot_dur = max(dot_dur, dur)

    return (dot_dps, dot_dur)


def _build_shieldguard_ally(
    uid: int,
    pdev: Any,
    rows: int,
    cols: int,
    base_lo: Any,
) -> _AllyUnit:
    dr_s, dc_s = ((0, 1), (1, 0), (0, -1), (-1, 0))[int(pdev.direction) % 4]
    nr_s, nc_s = pdev.row + dr_s, pdev.col + dc_s
    cells_s = (
        ((pdev.row, pdev.col), (nr_s, nc_s))
        if (0 <= nr_s < rows and 0 <= nc_s < cols)
        else ((pdev.row, pdev.col),)
    )
    sh_hint = TilePlacementHint(
        row=pdev.row,
        col=pdev.col,
        direction=int(pdev.direction) % 4,
        loadout=base_lo,
        role_tag="방패병",
        reason="우르수스 방패병",
        base_range_cells=cells_s,
        skill_range_cells=cells_s,
        is_token=True,
        uses_deploy_limit=False,
        pre_deployed=True,
    )
    return _AllyUnit(
        uid=uid,
        hint=sh_hint,
        label="방패병",
        profession="DEFENDER",
        is_token=True,
        uses_deploy_limit=False,
        deploy_cost=0.0,
        max_hp=20000.0,
        hp=20000.0,
        base_atk=700.0,
        active_atk=700.0,
        base_def=1000.0,
        active_def=1000.0,
        res=0.0,
        base_bat=1.2,
        active_bat=1.2,
        base_block=3,
        active_block=3,
        base_targets=1,
        active_targets=1,
        hit_count=1,
        damage_type="PHYSICAL",
        active_damage_type="PHYSICAL",
        is_pure_heal=False,
        is_hybrid_heal=False,
        is_ranged=False,
        ground_only=True,
        air_priority=False,
        can_stealth_reveal=False,
        can_silence=False,
        can_shift=False,
        dp_gen_amount=0.0,
        self_hps=0.0,
        respawn_time=999.0,
        taunt=1,
        sp_cost=0.0,
        init_sp=0.0,
        duration=0.0,
        is_infinite=False,
        is_power_strike=False,
        is_trap=False,
        trap_stock=0,
        base_cells=frozenset(cells_s),
        skill_cells=frozenset(cells_s),
        cannot_be_healed_by_allies=True,
        retreat_policy="keep",
        skill_usage_mode=-1,
    )


def _build_ally_unit(
    uid: int,
    hint: TilePlacementHint,
    stage: StageProfile,
    roster: UserRoster | None,
) -> _AllyUnit:
    lo = hint.loadout
    op = lo.operator
    f = lo.features
    cell = stage.tile_grid[hint.row][hint.col]
    tk = cell.tile_key
    tbb_cell = cell.blackboard or {}

    # Exact tile blackboard parsing (healing %, volcano periodic damage/CD, corrosion DEF, gazebo ASPD/air ATK, toxic, yinyang, deepsea)
    tile_def_m = 1.25 if tk == "tile_defup" else (
        max(0.25, 1.0 + float(tbb_cell.get("def", -0.25)))
        if tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak") and float(tbb_cell.get("def", -0.25)) < 0.0 and abs(float(tbb_cell.get("def", -0.25))) <= 1.0
        else (0.75 if tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak") else 1.0)
    )
    tile_regen_pct = float(tbb_cell.get("HP_RECOVERY_PER_SEC_BY_MAX_HP_RATIO", 0.0)) if tk == "tile_healing" else 0.0
    tile_regen = 0.0 if tile_regen_pct > 0.0 else (45.0 if tk == "tile_healing" else 0.0)
    tile_volc_dmg = float(tbb_cell.get("damage", 0.0)) if tk in ("tile_volcano", "tile_volspread") else 0.0
    tile_volc_cd = (
        0.5 * (float(tbb_cell.get("cd_min", 10.0)) + float(tbb_cell.get("cd_max", 10.0)))
        if tile_volc_dmg > 0.0
        else 0.0
    )
    if tile_volc_dmg > 0.0:
        tile_haz = 0.0  # Handled via periodic volcanic eruption burst instead of flat DoT!
    elif tk == "tile_infection":
        _inf_dmg = float(tbb_cell.get("damage", 0.0))
        tile_haz = min(80.0, _inf_dmg) if _inf_dmg > 0.0 else 35.0
    elif tk == "tile_poison":
        _p_dmg = float(tbb_cell.get("damage", 0.0))
        _p_int = max(0.1, float(tbb_cell.get("interval", 1.0)))
        tile_haz = (_p_dmg / _p_int) if _p_dmg > 0.0 else 30.0
    else:
        # Only tiles with explicit positive blackboard `damage` deal permanent tile DoT
        # (Ch.14 `tile_toxic*`, SN `tile_creep*`, DH `tile_deepsea`, BI `tile_ice*`, Ch.13 `tile_pollution*`, Shu `tile_ftplant*` have NO permanent DoT!)
        _raw_tdmg = float(tbb_cell.get("damage", 0.0)) if tk not in ("tile_volcano", "tile_volspread") else 0.0
        _raw_tint = max(0.1, float(tbb_cell.get("interval", 1.0)))
        tile_haz = (_raw_tdmg / _raw_tint) if _raw_tdmg > 0.0 else 0.0
    tile_air_m = (
        max(1.0, float(tbb_cell.get("atk_scale", 1.20)))
        if tk == "tile_gazebo"
        else 1.0
    )
    tile_aspd_b = (
        float(tbb_cell.get("attack_speed", 0.0))
        if tk in ("tile_gazebo", "tile_infection")
        else (-30.0 if tk in ("tile_deepwater", "tile_deepsea") else 0.0)
    )
    tile_atk_m = (
        1.0 + max(0.0, float(tbb_cell.get("atk", 0.0)))
        if tk == "tile_infection"
        else 1.0
    )
    tile_camo = tk in CAMOUFLAGE_TILE_KEYS

    if hint.is_token:
        tok = None
        if hint.token_name:
            tkey = hint.token_name.strip().lower()
            for cand in op.tokens:
                if cand.token_id.lower() == tkey or cand.name.strip().lower() == tkey:
                    tok = cand
                    break
        if tok is None:
            tok = op.token_for_skill(lo.skill_slot)
        assert tok is not None
        is_trap = tok.kind == "TRAP"
        is_tactician_tok = op.sub_profession_id == "tactician"
        is_skadi2_seaborn = tok.token_id == "token_10017_skadi2_dedant"
        is_ling_dragon = tok.token_id == "token_10020_ling_soul3"
        is_cgbird_cage = tok.token_id == "token_10003_cgbird_bird"
        hp = float(max(200, tok.max_hp)) if not (is_trap or is_skadi2_seaborn) else 99999.0
        atk = float(tok.atk)
        if is_trap and lo.skill is not None:
            # Trap detonation scales from operator ATK & skill multiplier
            cyc = evaluate_loadout_cycle(op, skill_slot=lo.skill_slot, enemy_def=0.0, enemy_res=0.0)
            atk = max(atk, cyc.active.active_atk_per_hit * 1.15)
        dmg_t = "ARTS" if tok.damage_type == "ARTS" else ("TRUE" if tok.damage_type == "TRUE" else "PHYSICAL")
        is_mon3tr = "mon3tr" in tok.name.lower() or op.char_id == "char_003_kalts"
        can_rev = "촬영" in tok.name or "lens" in tok.token_id.lower()
        tok_cost = 0.0 if is_tactician_tok else float(max(0, tok.cost))
        if tok.token_id.startswith("token_10020_ling_soul"):
            # Authentic Ling Module Y (`LIN-Y` Stage 3): -5 DP cost on all Ling summons (23->18 for S3 dragon!)
            spec_ling = resolve_operator_spec(op, roster)
            if spec_ling.phase >= 2 and spec_ling.level >= 60:
                tok_cost = float(max(4, int(tok.cost) - 5))
        tok_dur = 25.0 if is_skadi2_seaborn else (33.0 if is_cgbird_cage else 0.0)
        tok_taunt = max(1, int(tok.taunt_level)) if is_cgbird_cage else int(tok.taunt_level)
        tok_uses_lim = False if (is_skadi2_seaborn or is_cgbird_cage or is_trap or is_tactician_tok) else bool(hint.uses_deploy_limit)
        return _AllyUnit(
            uid=uid,
            hint=hint,
            label=hint.token_name or tok.name,
            is_token=True,
            uses_deploy_limit=tok_uses_lim,
            deploy_cost=tok_cost,
            max_hp=hp,
            hp=hp,
            base_atk=0.0 if is_skadi2_seaborn else atk,
            active_atk=0.0 if is_skadi2_seaborn else atk,
            base_def=float(tok.defense),
            active_def=float(tok.defense),
            res=float(tok.magic_resistance),
            base_bat=max(0.4, float(tok.base_attack_time)),
            active_bat=max(0.4, float(tok.base_attack_time)),
            base_block=0 if is_skadi2_seaborn else int(tok.block_cnt),
            active_block=0 if is_skadi2_seaborn else int(tok.block_cnt),
            base_targets=3 if tok.is_aoe else 1,
            active_targets=3 if tok.is_aoe else 1,
            hit_count=1,
            damage_type=dmg_t,
            active_damage_type=dmg_t,
            is_pure_heal=False,
            is_hybrid_heal=False,
            is_ranged=(tok.position == "RANGED"),
            can_deploy_melee=(str(tok.position or "MELEE").upper() in ("MELEE", "ALL")),
            can_deploy_ranged=(str(tok.position or "MELEE").upper() in ("RANGED", "ALL")),
            ground_only=(tok.position == "MELEE" and tok.range_tiles <= 2 and not tok.is_aoe),
            air_priority=False,
            can_stealth_reveal=can_rev,
            can_silence=False,
            can_shift=False,
            dp_gen_amount=0.0,
            self_hps=0.0,
            respawn_time=float(tok.respawn_time) if tok.respawn_time and tok.respawn_time > 0 else (5.0 if is_trap else 20.0),
            taunt=tok_taunt,
            sp_cost=0.0,
            init_sp=0.0,
            duration=0.0,
            is_infinite=False,
            is_power_strike=False,
            is_trap=is_trap,
            trap_stock=3 if is_trap else 0,
            base_cells=frozenset(hint.base_range_cells or ((hint.row, hint.col),)),
            skill_cells=frozenset(hint.skill_range_cells or hint.base_range_cells or ((hint.row, hint.col),)),
            requires_owner_range=is_mon3tr,
            is_mon3tr=is_mon3tr,
            is_ling_dragon=is_ling_dragon,
            is_skadi2_seaborn=is_skadi2_seaborn,
            token_duration_sec=tok_dur,
            tile_def_mult=tile_def_m,
            tile_regen_hps=tile_regen,
            tile_hazard_dps=0.0 if (is_trap or is_skadi2_seaborn) else tile_haz,
            tile_air_atk_mult=tile_air_m,
            tile_camouflage=tile_camo,
        )

    spec = resolve_operator_spec(op, roster)
    cyc = evaluate_loadout_cycle(op, skill_slot=lo.skill_slot, enemy_def=0.0, enemy_res=0.0)
    inact = cyc.inactive
    act = cyc.active
    no_skill_forced = (spec.skill_slot_override == 0)
    sk = None if no_skill_forced else lo.skill

    use_exact_phase_stats = bool(
        op.phases
        and (
            spec.phase < op.max_phase
            or spec.level < op.max_level
            or spec.favor_percent != 100
            or spec.skill_level is not None
            or spec.potential_rank > 0
            or spec.equip_level > 0
            or no_skill_forced
        )
    )
    eff_cost = float(op.cost)
    eff_base_blk = int(round(f["inactive_block"]))
    eff_respawn = max(1.0, float(op.respawn_time))

    if use_exact_phase_stats:
        cur_st = op.stats_at(spec.phase, spec.level, spec.favor_percent)
        # Authentic Arknights Unity Mathf.RoundToInt integer stats (prevents fractional breakpoints like 306.33 vs 306!)
        hp = max(300.0, float(round(float(cur_st["hp"]))))
        b_atk = max(50.0, float(round(float(cur_st["atk"]))))
        b_def = float(round(float(cur_st["defense"])))
        res = float(round(float(cur_st["magic_resistance"])))
        b_bat = max(0.35, float(cur_st["base_attack_time"]))
        eff_cost = float(cur_st["cost"])
        eff_base_blk = int(round(cur_st["block_cnt"]))
        eff_respawn = max(1.0, float(cur_st["respawn_time"]))

        # Apply exact Potential Rank (Pot 2..6) stat modifiers from character_table.json
        pot_aspd = 0.0
        if spec.potential_rank > 0:
            pbon = _lookup_potential_bonuses(op.char_id, spec.potential_rank)
            hp = max(300.0, hp + pbon.get("MAX_HP", 0.0))
            b_atk = max(50.0, b_atk + pbon.get("ATK", 0.0))
            b_def = max(0.0, b_def + pbon.get("DEF", 0.0))
            res = max(0.0, res + pbon.get("MAGIC_RESISTANCE", 0.0))
            eff_cost = max(0.0, eff_cost + pbon.get("COST", 0.0))
            eff_respawn = max(1.0, eff_respawn + pbon.get("RESPAWN_TIME", 0.0))
            pot_aspd += pbon.get("ATTACK_SPEED", 0.0)

        # Apply exact fixed Module (uniEquipIds) attribute bonuses from battle_equip_table.json
        if spec.equip_id and spec.equip_level > 0:
            ebon = _lookup_module_attr_bonuses(spec.equip_id, spec.equip_level)
            hp = max(300.0, hp + ebon.get("max_hp", 0.0))
            b_atk = max(50.0, b_atk + ebon.get("atk", 0.0))
            b_def = max(0.0, b_def + ebon.get("def", 0.0))
            res = max(0.0, res + ebon.get("magic_resistance", 0.0))
            eff_cost = max(0.0, eff_cost + ebon.get("cost", 0.0))
            eff_base_blk = max(0, eff_base_blk + int(round(ebon.get("block_cnt", 0.0))))
            eff_respawn = max(1.0, eff_respawn + ebon.get("respawn_time", 0.0))
            pot_aspd += ebon.get("attack_speed", 0.0)

        if abs(pot_aspd) > 1e-6:
            b_bat = max(0.25, b_bat / max(0.2, 1.0 + pot_aspd / 100.0))

        if no_skill_forced:
            a_atk = b_atk
            a_def = b_def
            a_bat = b_bat
        else:
            atk_ratio = float(act.active_atk_per_hit) / max(1.0, float(inact.inactive_atk))
            def_ratio = float(act.active_def) / max(1.0, float(inact.inactive_def)) if float(inact.inactive_def) > 1.0 else 1.0
            a_atk = max(b_atk * 0.5, b_atk * atk_ratio)
            a_def = b_def * def_ratio
            a_bat = max(0.25, float(act.active_interval) * (b_bat / max(0.35, float(inact.inactive_interval))))
    else:
        hp = max(300.0, float(inact.inactive_hp) * spec.hp_scale)
        b_atk = max(50.0, float(inact.inactive_atk) * spec.atk_scale)
        a_atk = max(b_atk * 0.5, float(act.active_atk_per_hit) * spec.atk_scale)
        b_def = float(inact.inactive_def) * spec.def_scale
        a_def = float(act.active_def) * spec.def_scale
        res = float(max(act.active_res, op.effective_magic_resistance))
        b_bat = max(0.35, float(inact.inactive_interval))
        a_bat = max(0.25, float(act.active_interval))

    b_dmg = op.basic_damage_type
    a_dmg = b_dmg if no_skill_forced else act.damage_type
    # Guard Medics (Nightingale S2, RoseSalt S2, Kal'tsit S1) against false ARTS/PHYSICAL override from shield/DR text
    if (
        (not no_skill_forced)
        and op.profession == "MEDIC"
        and op.sub_profession_id != "incantationmedic"
        and op.char_id != "char_4179_monstr"
        and not (op.char_id == "char_003_kalts" and lo.skill_slot == 3)
        and (sk is None or "적 우선 선택" not in (sk.description or ""))
    ):
        a_dmg = "HEAL"
    # Guard Physical operators (Lee S3, Asbestos S1, Tippi S2, Ethan S1, Saria S3) against false ARTS override from dodge/DR/DoT text
    if (
        (not no_skill_forced)
        and b_dmg == "PHYSICAL"
        and a_dmg == "ARTS"
        and sk is not None
    ):
        _sdesc_g = sk.description or ""
        _real_arts_switch = any(
            w in _sdesc_g
            for w in (
                "마법 대미지로 변경",
                "마법 대미지로 전환",
                "마법 공격으로",
                "마법 피해를 입",
                "공격이 마법",
                "피해가 마법",
            )
        )
        _false_arts_phrase = any(
            w in _sdesc_g
            for w in (
                "물리 및 마법 대미지 회피",
                "물리 또는 마법 대미지 회피",
                "받는 마법 대미지",
                "초당",
            )
        )
        if _false_arts_phrase and not _real_arts_switch:
            a_dmg = "HEAL" if ("HP를 초당" in _sdesc_g or ("회복" in _sdesc_g and "적" not in _sdesc_g[:30])) else "PHYSICAL"
    is_pure_heal = (b_dmg == "HEAL") and (a_dmg == "HEAL")
    is_hybrid_heal = (not is_pure_heal) and (f["hybrid_healer"] >= 0.5 or a_dmg == "HEAL" or b_dmg == "HEAL")

    # Estimate Vanguard DP generation per skill cast (only when the skill itself actually generates DP!)
    dp_gen = 0.0
    has_dp_skill = False
    if f["cap_dp_gen"] >= 0.5 and sk is not None:
        sdesc_dp = sk.description or ""
        bb = sk.blackboard
        has_dp_skill = (
            op.sub_profession_id == "bearer"
            or "코스트" in sdesc_dp
            or "部署费用" in sdesc_dp
            or ("cost" in bb and float(bb.get("cost") or 0.0) > 0.0)
        )
        if has_dp_skill:
            dp_gen = float(bb.get("value") or bb.get("cost") or (14.0 if op.sub_profession_id == "bearer" else 9.0))
            if "svash2_s_3[start_cost].cost" in bb:
                sc0 = float(bb.get("svash2_s_3[start_cost].cost") or 9.0)
                sc_tick = float(bb.get("svash2_s_3[cost].cost") or 1.0)
                sc_iv = max(0.5, float(bb.get("svash2_s_3[cost].interval") or 2.0))
                dp_gen = sc0 + (sc_tick / sc_iv) * max(0.0, float(sk.duration or 48.0))
            else:
                dp_gen = max(4.0, min(30.0, dp_gen))

    # Gate talents & blackboards accurately by (phase, level, potential_rank) + merge fixed Module `parts` overrides!
    mod_trait_bb: dict[str, float] = {}
    mod_trait_desc = ""
    if use_exact_phase_stats:
        active_talents = _resolve_phase_talents(op, spec.phase, spec.level, spec.potential_rank)
        if spec.equip_id and spec.equip_level > 0:
            m_tals, mod_trait_bb, mod_trait_desc = _lookup_module_part_overrides(
                spec.equip_id, spec.equip_level, spec.phase, spec.level, spec.potential_rank
            )
            active_talents = active_talents + m_tals
        # Apply unconditional passive stat talents (ATK / HP / DEF / ASPD / RES) for phase-exact units!
        tal_aspd_add = 0.0
        for tal_p in active_talents:
            td_p = tal_p.description or ""
            tbb_p = tal_p.blackboard or {}
            if any(
                kw in td_p
                for kw in (
                    "적", "범위 내", "편성", "배치 후", "스택", "중첩", "처치", "저지", "스킬",
                    "HP가", "초마다", "대역", "확률", "공격 시", "피격", "소환",
                )
            ):
                continue
            if 0.0 < float(tbb_p.get("atk", 0.0)) <= 0.35 and "공격력" in td_p:
                b_atk = round(b_atk * (1.0 + float(tbb_p["atk"])))
                a_atk = round(a_atk * (1.0 + float(tbb_p["atk"])))
            if 0.0 < float(tbb_p.get("max_hp", 0.0)) <= 0.35 and "HP" in td_p:
                hp = round(hp * (1.0 + float(tbb_p["max_hp"])))
            if 0.0 < float(tbb_p.get("def", 0.0)) <= 0.40 and "방어력" in td_p:
                b_def = round(b_def * (1.0 + float(tbb_p["def"])))
                a_def = round(a_def * (1.0 + float(tbb_p["def"])))
            if 0.0 < float(tbb_p.get("attack_speed", 0.0)) <= 30.0 and "공격 속도" in td_p:
                tal_aspd_add += float(tbb_p["attack_speed"])
            if 0.0 < float(tbb_p.get("magic_resistance", 0.0)) <= 30.0 and "마법 저항" in td_p:
                res = min(95.0, res + float(tbb_p["magic_resistance"]))
        if tal_aspd_add > 0.0:
            b_bat = max(0.25, b_bat / (1.0 + tal_aspd_add / 100.0))
            a_bat = max(0.25, a_bat / (1.0 + tal_aspd_add / 100.0))
    else:
        active_talents = list(op.talents)
    from src.operators.loadout import text_has_silence, text_has_stealth_reveal
    kit_txt = (sk.description if sk else "") + " " + " ".join(t.description for t in active_talents) + " " + mod_trait_desc
    can_sil = text_has_silence(kit_txt)

    sp_cost = float(sk.sp_cost) if sk is not None else 0.0
    init_sp = float(sk.init_sp) if sk is not None else 0.0
    sp_type = str(sk.sp_type) if sk is not None else "INCREASE_WITH_TIME"
    eff_skill_type = "MANUAL"
    eff_max_charges = 1
    sk_lv_probe = None
    if sk is not None:
        sk_lv_probe = _lookup_skill_level_data(sk.skill_id, spec.skill_level if spec.skill_level is not None else 10)
        if sk_lv_probe is not None:
            st_raw = str(sk_lv_probe.get("skillType") or "MANUAL").upper()
            if st_raw in ("AUTO", "MANUAL", "PASSIVE"):
                eff_skill_type = st_raw
            mct = int((sk_lv_probe.get("spData") or {}).get("maxChargeTime") or 1)
            if mct >= 2:
                eff_max_charges = min(5, mct)
    is_ammo_sk = bool(sk is not None and sk.is_ammo and sk.ammo_count > 0)
    ammo_max = int(sk.ammo_count) if is_ammo_sk and sk is not None else 0
    dur = 0.0 if is_ammo_sk else (float(sk.duration) if sk is not None and sk.duration > 0 else 0.0)
    is_inf = bool(sk and sk.is_infinite and not is_ammo_sk)
    is_ps = (not no_skill_forced) and cyc.archetype == "POWER_STRIKE" and not is_ammo_sk
    eff_base_targets = (
        max(1, eff_base_blk)
        if op.sub_profession_id in ("centurion", "reaper")
        else max(1, int(inact.inactive_max_targets))
    )
    eff_active_targets = eff_base_targets if no_skill_forced else max(1, int(act.max_targets))
    eff_hit_count = 1 if no_skill_forced else max(1, int(act.hit_count))
    bb_lv_override: dict[str, float] | None = None

    # Apply exact `skill_table.json` level override ONLY when skill_level is below max (e.g. Lv.1..7
    # on predefined tutorial/story stages); at max skill level (M3=10, or 7 for <=3★), keep
    # `evaluate_loadout_cycle`'s exact parsed multipliers (e.g. Wiš'adel S3 `attack@atk_scale_3=2.2`).
    max_sk_lv = 10 if op.rarity >= 4 else 7
    if spec.skill_level is not None and spec.skill_level < max_sk_lv and sk is not None:
        lv_data = _lookup_skill_level_data(sk.skill_id, spec.skill_level)
        if lv_data is not None:
            sp_d = lv_data.get("spData") or {}
            if "spCost" in sp_d:
                sp_cost = float(sp_d["spCost"])
            if "initSp" in sp_d:
                init_sp = float(sp_d["initSp"])
            lv_dur = float(lv_data.get("duration") or 0.0)
            if not is_ammo_sk:
                dur = lv_dur if lv_dur > 0.0 else 0.0
            bb_lv: dict[str, float] = {}
            for item in lv_data.get("blackboard") or []:
                if isinstance(item, dict) and item.get("key") is not None and item.get("value") is not None:
                    try:
                        bb_lv[str(item["key"])] = float(item["value"])
                    except (TypeError, ValueError):
                        pass
            bb_lv_override = bb_lv
            atk_pct = float(bb_lv.get("atk", 0.0))
            if is_pure_heal:
                heal_sc = float(bb_lv.get("heal_scale", 1.0))
                if heal_sc <= 0.0:
                    heal_sc = 1.0
                elif heal_sc < 1.0:
                    # HoT skills like Gavial S1 store per-second heal_scale (e.g. 0.26/s for 4s) on top of 100% direct heal
                    hot_dur = float(bb_lv.get("duration", 0.0))
                    heal_sc = (1.0 + heal_sc * min(4.0, hot_dur)) if ("초당" in (sk.description or "") and hot_dur > 0.0) else 1.0
                a_atk = max(b_atk * 0.5, b_atk * (1.0 + max(-0.5, atk_pct)) * heal_sc)
            else:
                atk_sc_raw = float(
                    bb_lv.get("attack@atk_scale_3")
                    or bb_lv.get("attack@atk_scale_2")
                    or bb_lv.get("attack@atk_scale")
                    or bb_lv.get("atk_scale")
                    or 1.0
                )
                atk_sc = atk_sc_raw if atk_sc_raw > 0.0 else 1.0
                lib_m = (1.0 + 2.0 * max(1.0, float(bb_lv.get("trait_up", 1.0)))) if op.sub_profession_id == "librator" else 1.0
                a_atk = max(b_atk * 0.5, b_atk * lib_m * (1.0 + max(-0.5, atk_pct)) * atk_sc)
            def_pct = float(bb_lv.get("def", 0.0))
            a_def = max(0.0, b_def * (1.0 + max(-0.8, def_pct)))
            aspd_add = float(bb_lv.get("attack_speed", 0.0))
            bat_add = float(bb_lv.get("base_attack_time", 0.0))
            a_bat = max(0.25, (b_bat + bat_add) / max(0.2, 1.0 + aspd_add / 100.0))
            lv_max_t = int(round(float(bb_lv.get("attack@max_target") or bb_lv.get("max_target") or 0.0)))
            if lv_max_t >= 1:
                eff_active_targets = lv_max_t
            lv_hits = int(round(float(bb_lv.get("attack@times") or bb_lv.get("times") or 0.0)))
            if lv_hits >= 1:
                eff_hit_count = lv_hits
            if is_ammo_sk:
                lv_ammo = int(round(float(bb_lv.get("bullet") or bb_lv.get("ammo") or 0.0)))
                if lv_ammo >= 1:
                    ammo_max = lv_ammo
            if has_dp_skill:
                if "svash2_s_3[start_cost].cost" in bb_lv:
                    sc0 = float(bb_lv.get("svash2_s_3[start_cost].cost") or 9.0)
                    sc_tick = float(bb_lv.get("svash2_s_3[cost].cost") or 1.0)
                    sc_iv = max(0.5, float(bb_lv.get("svash2_s_3[cost].interval") or 2.0))
                    dp_gen = sc0 + (sc_tick / sc_iv) * max(0.0, dur)
                else:
                    lv_dp = float(bb_lv.get("value") or bb_lv.get("cost") or dp_gen)
                    dp_gen = max(4.0, min(30.0, lv_dp))

    # --- Data-driven extraction of Sub-Profession Traits, Talents (blackboard), and Skill Modifiers ---
    subp = op.sub_profession_id or ""
    prof = op.profession or ""
    trait_desc = getattr(op, "trait_description", "") or ""
    cannot_be_healed = (
        subp in ("unyield", "musha", "reaper")
        or ("치료 대상이 되지" in trait_desc)
        or ("아군의 치료를 받지" in trait_desc)
    )
    if subp == "musha":
        lifesteal_flat = 70.0 if spec.phase >= 2 else (50.0 if spec.phase == 1 else 30.0)
    elif subp == "reaper":
        lifesteal_flat = 50.0 if spec.phase >= 1 else 30.0
    else:
        lifesteal_flat = 0.0
    lifesteal_max_t = max(1, eff_base_blk) if subp == "reaper" else 1
    lord_ranged_pen = subp == "lord"

    # Authentic 71-branch sub-profession traits
    is_liberator = subp == "librator"
    lib_sk_trait_mult = 1.0
    is_phalanx = subp == "phalanx"
    is_dollkeeper = subp == "dollkeeper"
    doll_aura_dps = 0.0
    doll_aura_slow = 0.0
    is_bard = subp == "bard"
    bard_passive_reg = 0.10 if is_bard else 0.0
    bard_skill_reg = 0.0
    bard_insp_atk = 0.0
    bard_insp_def = 0.0
    is_merchant = subp == "merchant"
    merchant_dp_c = 2.0 if (is_merchant and spec.equip_level >= 1) else 3.0
    is_geek = subp == "geek"
    is_therapist = subp == "healer"
    is_fortress = subp == "fortress"
    is_chain_caster = subp == "chain"
    is_chain_medic = subp == "chainhealer"
    is_mystic_caster = subp == "mystic"
    mystic_scale = 1.0
    is_funnel_caster = subp == "funnel"
    is_incantation_medic = subp == "incantationmedic"
    is_abjurer = subp == "blessing"
    is_duelist = subp == "duelist"
    is_hunter = subp == "hunter"
    is_loopshooter = subp == "loopshooter"
    is_crusher = subp == "crusher"
    is_primal_melee = subp in ("primprotector", "primguard")
    is_skywalker = subp == "skywalker"
    is_soulcaster = subp == "soulcaster"
    is_alchemist = subp == "alchemist"
    is_craftsman = subp == "craftsman"
    sk_sleep = 0.0
    sk_fear = 0.0
    frontswing_s = 0.0 if (is_pure_heal or is_bard) else (0.20 if f["is_ranged"] >= 0.5 else 0.22)
    is_spreadshooter = subp == "reaperrange"
    is_deadeye = subp == "longrange"
    is_besieger = subp == "siegesniper"
    ally_splash_r = (
        1.25
        if subp in ("aoesniper", "bombarder")
        else (1.15 if subp in ("splashcaster", "fortress") else 0.0)
    )
    basic_sluggish = 0.8 if subp == "slower" else (0.5 if subp == "chain" else 0.0)
    shift_push = 1.35 if subp in ("pusher", "hookmaster") else 0.0

    # Ambusher (stalker): innate 50% physical & arts dodge + low taunt
    dodge_prob = 0.50 if subp == "stalker" else 0.0
    eff_taunt = int(op.taunt_level)
    if subp == "stalker" and eff_taunt >= 0:
        eff_taunt = -1

    berserk_max_aspd = 0.0
    berserk_min_hp = 0.3
    on_kill_aspd_step = 0.0
    on_kill_aspd_max = 0
    shield_init = 0
    shield_max = 0
    shield_interval = 0.0
    shield_break_heal = 0.0
    shield_break_sp = 0.0
    barrier_deploy = 0.0
    barrier_kill = 0.0
    barrier_max = 0.0
    barrier_thorns = 0.0
    unblocked_regen = 0.0
    global_regen = 0.0
    sp_aura = 0.0
    dmg_red = 0.0
    race_dmg_red = 0.0
    race_dmg_tag = ""
    res_ignore_flat = 0.0
    def_ignore_flat = 0.0
    def_ignore_pct = 0.0
    res_ignore_pct = 0.0
    crit_mult = 1.0
    talent_undying_dur = 0.0
    talent_undying_heal_r = 0.0
    talent_self_hps = float(f["trait_self_hps"])
    squad_rsp_mult = 1.0
    robot_rsp_mult = 1.0
    no_redep_cost_inc = False
    tok_rsp_delta = 0.0
    sq_init_dp_bon = 0.0
    sq_prof_init_sp = 0.0
    sq_prof_init_sp_tgt = ""
    sq_prof_cost_d = 0.0
    sq_prof_cost_tgt = ""
    sq_prof_hp_p = 0.0
    sq_prof_hp_tgt = ""
    sq_prof_def_p = 0.0
    next_dep_cost_d = 0.0
    dep_prof_cost_d = 0.0
    dep_prof_cost_tgt = ""
    dep_rand_sp_mid = 0.0
    sow_self_hps = 0.0
    basic_cold = 0.0
    basic_bind = 0.0
    first_hit_bind = 0.0
    first_hit_atk_m = 1.0
    first_hit_slug = 0.0
    focus_multi_single = False
    on_atk_sp = 0.0
    on_kill_sp_v = 0.0
    kill_in_rng_sp = 0.0
    heal_hot_r = 0.0
    heal_hot_d = 0.0
    heal_hot_max = 1
    sk_range_ally_elem_r = 0.0
    range_ally_elem_dr_v = 0.0
    range_res_shred_p = 0.0
    range_def_shred_f = 0.0
    range_slow_p = 0.0
    tal_fragile = 0.0
    ally_elem_type = "NECROSIS" if subp == "ritualist" else ""
    ally_ep_hit_r = 0.0
    ally_ep_aura_r = 0.0
    ally_ep_scale = 1.0
    range_ally_def_f = 0.0
    range_ally_res_f = 0.0
    sq_prof_atk_p = 0.0
    sq_prof_atk_tgt = ""
    sq_prof_sp_a = 0.0
    sq_prof_sp_tgt = ""
    heal_sp_b = 0.0
    tal_dmg_thresh = 0.0
    tal_reflect_sc = 0.0
    tal_reflect_phys = False
    tal_reflect_true = False
    tal_low_hp_arts_sc = 0.0
    sk_low_hp_arts_m = 1.0
    tal_low_hp_enemy_atk_p = 0.0
    tal_atk_sc_base = 1.0
    tal_atk_sc_crowd = 1.0
    tal_atk_sc_crowd_cnt = 3
    merch_cc_negate_dp = 0.0
    merch_cc_counter_stun = 0.0
    tal_revive_once = False
    tal_revive_hp_m = 0.5
    tal_revive_aspd = 0.0
    tal_revive_def_p = 0.0
    tal_revive_freeze = 0.0
    tal_on_dmg_cold = 0.0
    passive_zone_dps_r = 0.0
    sk_bonus_true_sc = 0.0
    per_sp_gain = 0.0
    per_sp_int = 0.0
    t_stk_int = 0.0
    t_stk_max = 0
    on_dmg_heal_f = 0.0
    on_dmg_heal_low_f = 0.0
    on_dmg_heal_low_r = 0.5
    sk_on_dmg_heal_mult = 1.0
    on_kill_hp_f = 0.0
    on_kill_atk_f = 0.0
    on_kill_stat_max = 0
    on_kill_abyssal_sh = 0.0
    abyssal_aura_regen_p = 0.0
    abyssal_aura_dmg_r = 0.0
    sk_lifesteal_r = 0.0
    is_abyssal_h = op.char_id in (
        "char_4145_ulpia",
        "char_474_glady",
        "char_263_skadi",
        "char_143_ghost",
        "char_1023_ghost2",
        "char_218_cuttle",
    )
    is_anchor_dash_sk = False
    anchor_imp_scale = 0.0
    anchor_imp_stun = 0.0
    anchor_imp_rad = 1.8
    t_stk_atk = 0.0
    t_stk_def = 0.0
    innate_stealth = False

    prof_kr_map = {
        "디펜더": "TANK",
        "가드": "WARRIOR",
        "스나이퍼": "SNIPER",
        "캐스터": "CASTER",
        "메딕": "MEDIC",
        "서포터": "SUPPORT",
        "뱅가드": "PIONEER",
        "스페셜리스트": "SPECIAL",
    }

    for tal in active_talents:
        td = tal.description or ""
        tbb = tal.blackboard or {}

        # 1) Hit-blocking Shield stacks ("실드" — e.g., Mudrock, Nian, Archetto)
        if "실드" in td:
            t_times = int(round(float(tbb.get("times", 0.0))))
            t_max = int(round(float(tbb.get("max_times", 0.0))))
            t_int = float(tbb.get("interval", 0.0))
            if t_int > 0.0 and t_max > 0:
                shield_interval = t_int
                shield_max = max(shield_max, t_max)
                shield_init = max(shield_init, t_times if t_times > 0 else 1)
            elif "배치 즉시" in td:
                cnt = t_times if t_times > 0 else 1
                shield_init = max(shield_init, cnt)
                shield_max = max(shield_max, cnt)
            if "파괴" in td and float(tbb.get("hp_ratio", 0.0)) > 0.0:
                shield_break_heal = max(shield_break_heal, float(tbb["hp_ratio"]))
            if "파괴" in td and float(tbb.get("sp", 0.0)) > 0.0:
                shield_break_sp = max(shield_break_sp, float(tbb["sp"]))

        # 2) Absorb Barrier ("보호막" — e.g., Penance, Humus)
        if "보호막" in td:
            if float(tbb.get("born_hp_ratio", 0.0)) > 0.0:
                barrier_deploy = max(barrier_deploy, float(tbb["born_hp_ratio"]))
            if float(tbb.get("kill_hp_ratio", 0.0)) > 0.0:
                barrier_kill = max(barrier_kill, float(tbb["kill_hp_ratio"]))
            if float(tbb.get("max_hp_ratio", 0.0)) > 0.0:
                barrier_max = max(barrier_max, float(tbb["max_hp_ratio"]))
            if ("공격을 받을 때마다" in td or "피격" in td) and float(tbb.get("atk_scale", 0.0)) > 0.0:
                barrier_thorns = max(barrier_thorns, float(tbb["atk_scale"]))

        # 3) Musha / HP-loss berserk ASPD (e.g., Hellagur)
        if float(tbb.get("min_attack_speed", 0.0)) > 0.0:
            berserk_max_aspd = max(berserk_max_aspd, float(tbb["min_attack_speed"]))
            if float(tbb.get("min_hp_ratio", 0.0)) > 0.0:
                berserk_min_hp = float(tbb["min_hp_ratio"])

        # 4) On-kill ASPD stacking (e.g., La Pluma) & On-kill HP/ATK stacking (e.g., Ulpianus T2)
        if ("처치" in td) and float(tbb.get("attack_speed", 0.0)) > 0.0 and int(tbb.get("max_stack_cnt", 0.0)) > 0:
            on_kill_aspd_step = max(on_kill_aspd_step, float(tbb["attack_speed"]))
            on_kill_aspd_max = max(on_kill_aspd_max, int(round(float(tbb["max_stack_cnt"]))))
        if ("처치할 때마다" in td) and int(tbb.get("max_stack_cnt", 0.0)) >= 2 and (float(tbb.get("max_hp", 0.0)) >= 10.0 or float(tbb.get("atk", 0.0)) >= 5.0):
            on_kill_hp_f = max(on_kill_hp_f, float(tbb.get("max_hp", 0.0)))
            on_kill_atk_f = max(on_kill_atk_f, float(tbb.get("atk", 0.0)))
            on_kill_stat_max = max(on_kill_stat_max, int(round(float(tbb["max_stack_cnt"]))))
            if "어비설 헌터스" in td:
                on_kill_abyssal_sh = max(on_kill_abyssal_sh, 0.5)

        # 4.5) On-damaged flat HP heal (e.g., Ulpianus T1: 100 HP / 160 HP when HP < 50% per hit taken)
        if ("대미지를 받을 때마다" in td or "피격 시" in td) and ("회복" in td) and float(tbb.get("value1", 0.0)) >= 10.0:
            on_dmg_heal_f = max(on_dmg_heal_f, float(tbb["value1"]))
            on_dmg_heal_low_f = max(on_dmg_heal_low_f, float(tbb.get("value2", tbb["value1"])))
            if 0.0 < float(tbb.get("hp_ratio", 0.0)) < 1.0:
                on_dmg_heal_low_r = float(tbb["hp_ratio"])

        # 5) Continuous HP regen (self, unblocked, or global aura)
        hp_rec_ratio = 0.0
        hp_rec_flat = 0.0
        for bk, bv in tbb.items():
            bkl = bk.lower()
            if "hp_recovery_per_sec_by_max_hp_ratio" in bkl and bv > 0.0:
                hp_rec_ratio = max(hp_rec_ratio, float(bv))
            elif bkl.endswith("hp_recovery_per_sec") and bv > 0.0:
                hp_rec_flat = max(hp_rec_flat, float(bv))
        atk_rec_ratio = float(tbb.get("atk_to_hp_recovery_ratio", 0.0))
        if ("모든 아군" in td or "전장" in td) and (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0 or atk_rec_ratio > 0.0):
            global_regen += hp_rec_flat + hp * hp_rec_ratio + b_atk * atk_rec_ratio
        elif "어비설 헌터스" in td and hp_rec_ratio > 0.0:
            abyssal_aura_regen_p = max(abyssal_aura_regen_p, min(0.10, hp_rec_ratio))
        elif ("저지하고 있지 않을 때" in td) and (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0):
            unblocked_regen += hp_rec_flat + hp * hp_rec_ratio
        elif (hp_rec_flat > 0.0 or hp_rec_ratio > 0.0) and ("쓰러지면" not in td):
            talent_self_hps += hp_rec_flat + hp * hp_rec_ratio

        # 6) Global & Class-specific SP recovery aura (Ptilopsis, Suzuran T1, Mostima) + Periodic self SP (Ifrit T2)
        if float(tbb.get("sp_recovery_per_sec", 0.0)) > 0.0:
            sp_v = float(tbb["sp_recovery_per_sec"])
            matched_prof = next((code for kr, code in prof_kr_map.items() if f"[{kr}]" in td), "")
            if matched_prof:
                sq_prof_sp_a = max(sq_prof_sp_a, sp_v)
                sq_prof_sp_tgt = matched_prof
            elif "모든 아군" in td:
                sp_aura = max(sp_aura, sp_v)
        if float(tbb.get("sp", 0.0)) > 0.0 and float(tbb.get("interval", 0.0)) > 0.5 and "실드" not in td:
            per_sp_gain = max(per_sp_gain, float(tbb["sp"]))
            per_sp_int = float(tbb["interval"])
        if "회복시킬 때마다" in td or "치료할 때마다" in td:
            hsp_v = float(tbb.get("sp", tbb.get("demkni_e_sp.sp", 0.0)))
            if hsp_v <= 0.0:
                hsp_v = max(
                    (float(bv) for bk, bv in tbb.items() if bk.endswith(".sp") and "[" not in bk and float(bv) > 0.0),
                    default=0.0,
                )
            if hsp_v > 0.0:
                heal_sp_b = max(heal_sp_b, hsp_v)

        # 7) Damage reduction & race-specific / faction resistance (Mudrock T2, Mlynar T1, Texas Alt T2, Gladiia Mod X)
        if float(tbb.get("damage_resistance", 0.0)) > 0.0:
            dr_val = min(0.75, float(tbb["damage_resistance"]))
            if "어비설 헌터스" in td:
                if "바다 괴물" not in td:
                    abyssal_aura_dmg_r = max(abyssal_aura_dmg_r, dr_val)
            elif "살카즈" in td:
                race_dmg_red = max(race_dmg_red, dr_val)
                race_dmg_tag = "살카즈"
            elif any(k in td for k in ("받는 대미지", "받는 물리 및 마법 대미지", "피해", "피격 대미지")):
                dmg_red = max(dmg_red, dr_val)

        # 8) Physical/Arts dodge (Hoshiguma, Mountain)
        if ("회피" in td or "저항" in td) and ("물리" in td or "마법" in td) and 0.0 < float(tbb.get("prob", 0.0)) <= 0.75:
            dodge_prob = max(dodge_prob, float(tbb["prob"]))

        # 9) Flat & Percentage RES / DEF penetration (Surtr T1, Goldenglow T2, Typhon T1, Schwarz, Sakiko T1)
        if float(tbb.get("magic_resist_penetrate_fixed", 0.0)) > 0.0:
            res_ignore_flat += float(tbb["magic_resist_penetrate_fixed"])
        if float(tbb.get("def_penetrate_fixed", 0.0)) > 0.0:
            def_ignore_flat += float(tbb["def_penetrate_fixed"])
        if float(tbb.get("def_penetrate", 0.0)) > 0.0:
            dp_v = float(tbb["def_penetrate"])
            dp_stks = max(1.0, float(tbb.get("max_stack_cnt", 1.0)))
            def_ignore_pct = max(def_ignore_pct, min(0.80, dp_v * min(5.0, dp_stks)))
        if float(tbb.get("def_penetrate_ratio", 0.0)) > 0.0:
            dp_v = float(tbb["def_penetrate_ratio"])
            dp_stks = max(1.0, float(tbb.get("max_stack_cnt", tbb.get("max_cnt", 1.0))))
            def_ignore_pct = max(def_ignore_pct, min(0.80, dp_v * min(10.0, dp_stks)))
        if float(tbb.get("magic_resist_penetrate", 0.0)) > 0.0:
            res_ignore_pct = max(res_ignore_pct, min(0.80, float(tbb["magic_resist_penetrate"])))
        if float(tbb.get("magic_resist_penetrate_ratio", 0.0)) > 0.0:
            rp_v = float(tbb["magic_resist_penetrate_ratio"])
            rp_stks = max(1.0, float(tbb.get("max_stack_cnt", tbb.get("max_cnt", 1.0))))
            res_ignore_pct = max(res_ignore_pct, min(0.80, rp_v * min(10.0, rp_stks)))

        # 10) Talent critical strike (Mountain T1, Bagpipe T1), extra bolt (Logos T1), flat Arts addition (Logos T2), steal ATK (Ines T1), Ch'en2 T1/T2 & Mystic charge
        if ("공격 시" in td or "공격할 때마다" in td) and 0.0 < float(tbb.get("prob", 0.0)) <= 1.0 and float(tbb.get("atk_scale", 0.0)) > 1.0:
            p_c = float(tbb["prob"])
            s_c = float(tbb["atk_scale"])
            crit_mult *= 1.0 + p_c * (s_c - 1.0)
        elif (
            ("공격 시" in td or "공격할 때마다" in td)
            and ("다른" in td or "추가" in td)
            and 0.0 < float(tbb.get("prob", 0.0)) <= 1.0
            and 0.15 <= float(tbb.get("atk_scale", 0.0)) <= 1.0
        ):
            p_b = float(tbb["prob"])
            s_b = float(tbb["atk_scale"])
            crit_mult *= 1.0 + p_b * s_b
            if float(tbb.get("sluggish", 0.0)) > 0.0:
                basic_sluggish = max(basic_sluggish, min(1.0, p_b * float(tbb["sluggish"])))
        if is_ammo_sk and ammo_max > 0 and "탄약" in td and "소모하지" in td:
            sp_p = float(tbb.get("spareshot_chen.prob", tbb.get("prob", 0.0)))
            if 0.05 <= sp_p < 0.85:
                ammo_max = int(round(ammo_max / max(0.5, 1.0 - sp_p)))
        for bk_as, bv_as in tbb.items():
            if bk_as.endswith("[common].attack_speed") and float(bv_as) > 0.0:
                as_m = 1.0 + float(bv_as) / 100.0
                b_bat = max(0.25, b_bat / as_m)
                a_bat = max(0.25, a_bat / as_m)
        if "공격" in td and float(tbb.get("magic_resistance", 0.0)) < -1.0:
            res_ignore_flat += min(30.0, abs(float(tbb["magic_resistance"])))
        if float(tbb.get("atk_addition", 0.0)) >= 20.0 and "마법 대미지" in td:
            add_v = min(400.0, float(tbb["atk_addition"]))
            b_atk += add_v
            a_atk += add_v
        if float(tbb.get("steal_atk", 0.0)) >= 10.0:
            st_atk = min(150.0, float(tbb["steal_atk"]))
            b_atk += st_atk
            a_atk += st_atk
        if is_mystic_caster and "저장된" in td and float(tbb.get("atk_scale", 0.0)) > 1.0:
            mystic_scale = max(mystic_scale, float(tbb["atk_scale"]))

        # 11) Lethal undying passive (Surtr T2), Emergency Defibrillation (Blaze T1) & Second-Life Revive (Horn T2)
        if ("치명상" in td or "HP 최소 1" in td) and ("퇴각" in td):
            for bk, bv in tbb.items():
                if "interval" in bk.lower() and bv > 0.0:
                    talent_undying_dur = max(talent_undying_dur, float(bv))
        if ("회복" in td) and ("감소하지" in td or "이하로" in td):
            lock_dur = 0.0
            heal_r = 0.0
            for bk, bv in tbb.items():
                bkl = bk.lower()
                if "lock" in bkl and "duration" in bkl and float(bv) > 0.0:
                    lock_dur = max(lock_dur, float(bv))
                elif "heal" in bkl and "hp_ratio" in bkl and float(bv) > 0.0:
                    heal_r = max(heal_r, float(bv))
            if lock_dur > 0.0 and heal_r > 0.0:
                talent_undying_dur = max(talent_undying_dur, lock_dur)
                talent_undying_heal_r = max(talent_undying_heal_r, min(1.0, heal_r))
        if ("쓰러져도 퇴각하지 않으며" in td or "치명상을 입을 시" in td) and float(tbb.get("hp_ratio", 0.0)) >= 0.5:
            tal_revive_once = True
            tal_revive_hp_m = max(0.3, float(tbb.get("max_hp", tbb.get("hp_ratio", 0.5))))
            tal_revive_aspd = max(0.0, float(tbb.get("attack_speed", 0.0)))
            tal_revive_def_p = max(0.0, float(tbb.get("def", 0.0)))
            if float(tbb.get("c2e_freeze", 0.0)) > 0.0:
                tal_revive_freeze = max(tal_revive_freeze, min(10.0, float(tbb["c2e_freeze"])))
        if ("대미지를 받을 시" in td or "피격 시" in td) and "냉기" in td and float(tbb.get("cold", 0.0)) > 0.0:
            tal_on_dmg_cold = max(tal_on_dmg_cold, min(5.0, float(tbb["cold"])))
        # Generic berserk ATK/RES scaling (`min_atk` / `min_magic_resistance`, e.g. Hoshiguma Alter T2)
        if float(tbb.get("min_atk", 0.0)) > 0.0 and float(tbb.get("min_hp_ratio", 0.0)) > 0.0:
            b_atk_m = 1.0 + 0.55 * float(tbb["min_atk"])
            b_atk = round(b_atk * b_atk_m)
            a_atk = round(a_atk * b_atk_m)
        if float(tbb.get("min_magic_resistance", 0.0)) > 0.0 and float(tbb.get("min_hp_ratio", 0.0)) > 0.0:
            res = min(95.0, res + 0.55 * float(tbb["min_magic_resistance"]))
        if float(tbb.get("talent_magic_scale", 0.0)) > 0.0 and float(tbb.get("interval", 0.0)) >= 1.0:
            # Passive periodic ground Arts zone (e.g., Pramanix Alter T1 Snowfall: 0.85 * ATK every 5.5s!)
            passive_zone_dps_r = max(passive_zone_dps_r, float(tbb["talent_magic_scale"]) / float(tbb["interval"]))
            if float(tbb.get("move_speed", 0.0)) < 0.0:
                snow_stks = max(1.0, min(5.0, float(tbb.get("max_cast_cnt", 1.0))))
                range_slow_p = max(range_slow_p, min(0.65, abs(float(tbb["move_speed"])) * snow_stks * 0.6))

        # 12) Redeploy cooldown & cost modifiers
        if "respawn_time" in tbb:
            rv = float(tbb["respawn_time"])
            if -1.0 < rv < 0.0:
                if "모든 아군" in td or "편성 시" in td:
                    squad_rsp_mult = min(squad_rsp_mult, max(0.5, 1.0 + rv))
                else:
                    eff_respawn = max(1.0, eff_respawn * max(0.25, 1.0 + rv))
            elif 0.0 < rv < 1.0:
                if "로봇" in td:
                    robot_rsp_mult = min(robot_rsp_mult, max(0.15, rv))
                else:
                    eff_respawn = max(1.0, eff_respawn * rv)
            elif abs(rv) >= 1.0:
                eff_respawn = max(1.0, eff_respawn + rv)
        if float(tbb.get("not_add_respawn_cost_cnt", 0.0)) >= 0.5:
            no_redep_cost_inc = True
        if "환영의 재배치 시간" in td and "-10" in td:
            tok_rsp_delta = min(tok_rsp_delta, -10.0)

        # 13) Talent Taunt, Glass Shield Threshold (Lin T1), Arts/True Reflect (Mlynar T2), Innate Stealth
        if float(tbb.get("taunt_level", 0.0)) != 0.0:
            eff_taunt += int(round(float(tbb["taunt_level"])))
        if ("유리 장벽" in td or "대미지를 무효화" in td) and float(tbb.get("value", 0.0)) >= 50.0:
            tal_dmg_thresh = max(tal_dmg_thresh, float(tbb["value"]))
        if ("공격을 받을 때마다" in td or "피격" in td) and ("보호막" not in td) and ("마법 대미지" in td or "트루 대미지" in td or "반사" in td) and float(tbb.get("atk_scale", 0.0)) > 0.0 and "파괴" not in td:
            tal_reflect_sc = max(tal_reflect_sc, float(tbb["atk_scale"]))
            if "트루" in td:
                tal_reflect_true = True
        # Mlynar T1 (`협객`): atk_scale_base=1.13, atk_scale_up=1.18, cnt=3
        if float(tbb.get("atk_scale_base", 0.0)) > 1.0:
            tal_atk_sc_base = max(tal_atk_sc_base, float(tbb["atk_scale_base"]))
            tal_atk_sc_crowd = max(tal_atk_sc_crowd, float(tbb.get("atk_scale_up", tbb["atk_scale_base"])))
            if float(tbb.get("cnt", 0.0)) >= 1.0:
                tal_atk_sc_crowd_cnt = int(round(float(tbb["cnt"])))
        # Mizuki T1 (`외상성 히스테리`): bonus Arts hit on lowest-HP enemy
        if "hp가 가장 낮은 적" in td.lower() and float(tbb.get("attack@mizuki_t_1.atk_scale", 0.0)) > 0.0:
            tal_low_hp_arts_sc = max(tal_low_hp_arts_sc, float(tbb["attack@mizuki_t_1.atk_scale"]))
        # Mizuki T2 (`뒤바뀐 마음`): +ATK when enemy in range < 50% HP
        if "hp가 50% 미만인 적" in td.lower() and float(tbb.get("atk", 0.0)) > 0.0:
            tal_low_hp_enemy_atk_p = max(tal_low_hp_enemy_atk_p, float(tbb["atk"]))
        # Lee T2 (`유비무환`): spend DP to negate stun/freeze & counter-stun attacker
        if float(tbb.get("extra_cost", 0.0)) < 0.0 and "기절" in td and "빙결" in td and float(tbb.get("stun", 0.0)) > 0.0:
            merch_cc_negate_dp = 2.0
            merch_cc_counter_stun = max(merch_cc_counter_stun, float(tbb["stun"]))
        if "배치 후" in td and ("위장" in td or "은신" in td) and ("지속" not in td):
            innate_stealth = True

        # 14) Ally-to-Enemy Talent CC, Range Debuffs, Fragile, Elemental & Dollkeeper Substitute Aura
        if float(tbb.get("cold", 0.0)) > 0.0:
            basic_cold = max(basic_cold, float(tbb["cold"]))
        # Ethan T1: probabilistic on-hit Bind (`속박` + `prob` + `frozen_duration`/`duration`)
        if "속박" in td and "공격 시" in td and float(tbb.get("prob", 0.0)) > 0.0:
            b_dur_t = float(tbb.get("frozen_duration") or tbb.get("duration") or 0.0)
            if b_dur_t > 0.0:
                basic_bind = max(basic_bind, min(2.0, float(tbb["prob"]) * b_dur_t))
        if ("최초로 대미지를 입힐 때마다" in td or "처음" in td) and "속박" in td and float(tbb.get("duration", 0.0)) > 0.0:
            first_hit_bind = max(first_hit_bind, float(tbb["duration"]))
        # Typhon T2: first skill hit on each enemy deals 1.7x/1.8x ATK + 3.0s Slow
        if "스킬 지속 시간" in td and "처음 대미지를 입힐 때마다" in td and float(tbb.get("atk_scale", 0.0)) > 1.0:
            first_hit_atk_m = max(first_hit_atk_m, float(tbb["atk_scale"]))
            if float(tbb.get("sluggish", 0.0)) > 0.0:
                first_hit_slug = max(first_hit_slug, float(tbb["sluggish"]))
        # Warfarin T1: enemy death in attack range grants SP to self + 1 ally in range
        if "공격 범위 내 적이 쓰러졌을 때" in td:
            for bk_w, bv_w in tbb.items():
                if bk_w.endswith(".sp") and float(bv_w) > 0.0:
                    kill_in_rng_sp = max(kill_in_rng_sp, float(bv_w))
        # Amiya T1: +SP per attack & +SP per kill (`[atk].sp`, `[kill].sp`)
        for bk_sp, bv_sp in tbb.items():
            if bk_sp.endswith("[atk].sp") and float(bv_sp) > 0.0:
                on_atk_sp = max(on_atk_sp, float(bv_sp))
            if bk_sp.endswith("[kill].sp") and float(bv_sp) > 0.0:
                on_kill_sp_v = max(on_kill_sp_v, float(bv_sp))
        # Lee T1: self ASPD bonus when blocking (`[self].attack_speed`, doubled when 1v1 -> conservative +1.25x)
        for bk_lm, bv_lm in tbb.items():
            if bk_lm.endswith("[self].attack_speed") and float(bv_lm) > 0.0:
                as_lm = 1.0 + (float(bv_lm) * 1.25) / 100.0
                b_bat = max(0.25, b_bat / as_lm)
                a_bat = max(0.25, a_bat / as_lm)
        # Skadi Alter T2: +9% ATK when ally in range (`[atk][1].atk`)
        for bk_sk2, bv_sk2 in tbb.items():
            if bk_sk2.endswith("[atk][1].atk") and 0.0 < float(bv_sk2) <= 0.50:
                b_atk = round(b_atk * (1.0 + float(bv_sk2)), 2)
                a_atk = round(a_atk * (1.0 + float(bv_sk2)), 2)
        # Eyjafjalla the Hvit Aska T1 (stacking HoT on heal) & T2 (range Elem DR)
        if is_pure_heal and "치료 시" in td and float(tbb.get("heal_scale", 0.0)) > 0.0 and float(tbb.get("duration", 0.0)) > 0.0:
            heal_hot_r = max(heal_hot_r, float(tbb["heal_scale"]))
            heal_hot_d = max(heal_hot_d, float(tbb["duration"]))
            heal_hot_max = max(heal_hot_max, int(round(float(tbb.get("max_stack_cnt", 1.0)))))
        if float(tbb.get("ep_damage_resistance", 0.0)) > 0.0 and "공격 범위 내" in td:
            range_ally_elem_dr_v = max(range_ally_elem_dr_v, min(0.60, float(tbb["ep_damage_resistance"])))
        if "공격 범위 내 적" in td and float(tbb.get("magic_resistance", 0.0)) < 0.0:
            mr_v = abs(float(tbb["magic_resistance"]))
            if mr_v <= 1.0:
                range_res_shred_p = max(range_res_shred_p, mr_v)
        if "공격 범위 내 적" in td and float(tbb.get("def", 0.0)) < 0.0:
            df_v = abs(float(tbb["def"]))
            if df_v > 1.0:
                range_def_shred_f = max(range_def_shred_f, df_v)
        if ("공격 범위 내" in td or "<대역>" in td) and float(tbb.get("move_speed", 0.0)) < 0.0:
            ms_slow = min(0.75, abs(float(tbb["move_speed"])))
            if is_dollkeeper and "<대역>" in td:
                doll_aura_slow = max(doll_aura_slow, ms_slow)
                if float(tbb.get("atk_scale", 0.0)) > 0.0:
                    doll_aura_dps = max(doll_aura_dps, float(tbb["atk_scale"]))
            else:
                range_slow_p = max(range_slow_p, ms_slow)
        if "취약" in td:
            for bk in ("damage_scale", "damage_scale_cold", "weak[limit]"):
                bv = float(tbb.get(bk, 0.0))
                if bv > 1.0:
                    tal_fragile = max(tal_fragile, min(1.0, bv - 1.0))
                elif 0.05 <= bv < 1.0 and bk == "weak[limit]":
                    tal_fragile = max(tal_fragile, bv)
        if float(tbb.get("ep_damage_ratio", 0.0)) > 0.0:
            if "쇠약" in td:
                ally_elem_type = "NECROSIS"
            elif "소각" in td:
                ally_elem_type = "BURN"
            elif not ally_elem_type:
                ally_elem_type = "NECROSIS"
            if "초당" in td or "공격 범위 내 적에게" in td:
                ally_ep_aura_r = max(ally_ep_aura_r, float(tbb["ep_damage_ratio"]))
            else:
                ally_ep_hit_r = max(ally_ep_hit_r, float(tbb["ep_damage_ratio"]))
        if float(tbb.get("ep_damage_scale", 0.0)) > 1.0:
            ally_ep_scale = max(ally_ep_scale, float(tbb["ep_damage_scale"]))

        # 15) Range Ally DEF/RES Aura (Shining T1 +65 DEF, Nightingale T1 +17 RES) & Squad Opening / Class Talents (Horn, Siege, Bagpipe, Texas, Zima, Saileach, Elysium)
        if "공격 범위 내 아군" in td:
            if float(tbb.get("def", 0.0)) >= 5.0:
                range_ally_def_f = max(range_ally_def_f, float(tbb["def"]))
            if float(tbb.get("magic_resistance", 0.0)) >= 2.0:
                range_ally_res_f = max(range_ally_res_f, float(tbb["magic_resistance"]))
        if ("모든 [" in td or "아군 [" in td) and (float(tbb.get("atk", 0.0)) > 0.0 or float(tbb.get("def", 0.0)) > 0.0):
            m_prof = next((code for kr, code in prof_kr_map.items() if f"[{kr}]" in td), "")
            if m_prof:
                if float(tbb.get("atk", 0.0)) > 0.0:
                    sq_prof_atk_p = max(sq_prof_atk_p, float(tbb["atk"]))
                    sq_prof_atk_tgt = m_prof
                if float(tbb.get("def", 0.0)) > 0.0:
                    sq_prof_def_p = max(sq_prof_def_p, float(tbb["def"]))
                    if not sq_prof_atk_tgt:
                        sq_prof_atk_tgt = m_prof
        if "편성 시" in td:
            if "초기" in td and "코스트" in td and float(tbb.get("cost", 0.0)) > 0.0:
                sq_init_dp_bon = max(sq_init_dp_bon, float(tbb["cost"]))
            if "초기 SP" in td and float(tbb.get("sp", 0.0)) > 0.0:
                m_prof = next((code for kr, code in prof_kr_map.items() if f"[{kr}]" in td), "")
                if m_prof:
                    sq_prof_init_sp = max(sq_prof_init_sp, float(tbb["sp"]))
                    sq_prof_init_sp_tgt = m_prof
            if "배치 코스트" in td and float(tbb.get("cost", 0.0)) < 0.0:
                m_prof = next((code for kr, code in prof_kr_map.items() if f"[{kr}]" in td), "")
                if m_prof:
                    sq_prof_cost_d = min(sq_prof_cost_d, float(tbb["cost"]))
                    sq_prof_cost_tgt = m_prof
            if ("최대 HP" in td or "HP" in td) and float(tbb.get("max_hp", 0.0)) > 0.0:
                m_prof = next((code for kr, code in prof_kr_map.items() if f"[{kr}]" in td), "")
                if m_prof:
                    sq_prof_hp_p = max(sq_prof_hp_p, min(0.50, float(tbb["max_hp"])))
                    sq_prof_hp_tgt = m_prof
        if ("다음 차례" in td or "다음 오퍼레이터" in td) and "배치 코스트" in td:
            nd_v = float(tbb.get("value", tbb.get("cost", 0.0)))
            if nd_v < 0.0:
                next_dep_cost_d = min(next_dep_cost_d, nd_v)
        if "배치되어 있을 때" in td and "배치 코스트" in td:
            m_prof = next((code for kr, code in prof_kr_map.items() if f"[{kr}]" in td), "")
            dc_v = float(tbb.get("value", tbb.get("cost", 0.0)))
            if m_prof and dc_v < 0.0:
                dep_prof_cost_d = min(dep_prof_cost_d, dc_v)
                dep_prof_cost_tgt = m_prof
        # Eyjafjalla T2 (Chaos Flame: random sp_min..sp_max on deploy -> expected midpoint initial SP)
        if (
            "배치 즉시" in td
            and "SP" in td
            and float(tbb.get("sp_min", 0.0)) > 0.0
            and float(tbb.get("sp_max", 0.0)) > 0.0
            and sp_cost > 0.0
        ):
            dep_rand_sp_mid = max(dep_rand_sp_mid, round((float(tbb["sp_min"]) + float(tbb["sp_max"])) / 2.0))
        # Shu T1 (Sowing tile self regen & Sanctuary DR)
        if "파종" in td and float(tbb.get("hp_recovery_per_sec", 0.0)) > 0.0:
            sow_self_hps = max(sow_self_hps, float(tbb["hp_recovery_per_sec"]))
            if float(tbb.get("damage_resistance", 0.0)) > 0.0:
                dmg_red = max(dmg_red, min(0.50, float(tbb["damage_resistance"])))

        # 16) Time-Stacking Talent (Saria T1: +6% ATK & +5% DEF every 20s up to 5 stacks; Blaze T2 Mod X: +6% ATK at 30s)
        if "배치 후" in td and float(tbb.get("interval", 0.0)) >= 5.0 and int(tbb.get("max_stack_cnt", 0.0)) >= 2:
            if float(tbb.get("atk", 0.0)) > 0.0 or float(tbb.get("def", 0.0)) > 0.0:
                t_stk_int = float(tbb["interval"])
                t_stk_max = int(round(float(tbb["max_stack_cnt"])))
                t_stk_atk = max(0.0, float(tbb.get("atk", 0.0)))
                t_stk_def = max(0.0, float(tbb.get("def", 0.0)))
        if float(tbb.get("huang_t_2[e_002_atk].atk", 0.0)) > 0.0 and t_stk_max == 0:
            t_stk_int = float(tbb.get("huang_t_2[e_002_atk].interval", 30.0))
            t_stk_max = 1
            t_stk_atk = max(t_stk_atk, float(tbb["huang_t_2[e_002_atk].atk"]))
        if float(tbb.get("huang_t_2[e_002_atk_speed].attack_speed", 0.0)) > 0.0:
            # Blaze Mod X Lv3: +12 ASPD after 45s (conservative 65% avg over typical battle)
            bl_as = 1.0 + 0.65 * float(tbb["huang_t_2[e_002_atk_speed].attack_speed"]) / 100.0
            b_bat = max(0.25, b_bat / bl_as)
            a_bat = max(0.25, a_bat / bl_as)

    if barrier_deploy > 0.0 or barrier_kill > 0.0:
        barrier_max = max(barrier_max, barrier_deploy, 1.0)
    if dep_rand_sp_mid > 0.0 and sp_cost > 0.0:
        init_sp = min(sp_cost, init_sp + dep_rand_sp_mid)
    if sow_self_hps > 0.0:
        talent_self_hps += sow_self_hps

    # Apply authentic Module Lv1 Trait upgrades (`overrideTraitDataBundle` -> `mod_trait_bb` + `mod_trait_desc`)
    dp_on_kill_val = 1.0 if subp == "charger" else 0.0
    retreat_refund_val = 1.0 if subp == "charger" else 0.5
    lib_init_charge = 0.0
    if mod_trait_bb:
        if float(mod_trait_bb.get("magic_resist_penetrate_fixed", 0.0)) > 0.0:
            res_ignore_flat += min(30.0, float(mod_trait_bb["magic_resist_penetrate_fixed"]))
        if subp == "charger" and "처치 시" in mod_trait_desc and float(mod_trait_bb.get("cost", 0.0)) > dp_on_kill_val:
            dp_on_kill_val = float(mod_trait_bb["cost"])
        if is_merchant and float(mod_trait_bb.get("cost", 0.0)) < 0.0:
            merchant_dp_c = min(merchant_dp_c, abs(float(mod_trait_bb["cost"])))
        if float(mod_trait_bb.get("withdraw_cost_recover_ratio", 0.0)) > retreat_refund_val:
            retreat_refund_val = min(1.0, float(mod_trait_bb["withdraw_cost_recover_ratio"]))
        if float(mod_trait_bb.get("taunt_level", 0.0)) != 0.0:
            eff_taunt += int(round(float(mod_trait_bb["taunt_level"])))
        if subp == "reaper" and float(mod_trait_bb.get("value", 0.0)) > lifesteal_flat:
            lifesteal_flat = float(mod_trait_bb["value"])
        if float(mod_trait_bb.get("ep_damage_scale", 0.0)) > 1.0:
            ally_ep_scale = max(ally_ep_scale, float(mod_trait_bb["ep_damage_scale"]))
        ds_m = float(mod_trait_bb.get("damage_scale", 0.0))
        if 0.50 <= ds_m < 1.0 and ("받는 대미지" in mod_trait_desc or "피해" in mod_trait_desc):
            dmg_red = min(0.80, 1.0 - (1.0 - dmg_red) * ds_m)
        elif 0.0 < ds_m <= 0.30 and ("대미지가 높" in mod_trait_desc or "대미지 증가" in mod_trait_desc):
            crit_mult *= 1.0 + 0.65 * ds_m
        sc_m = float(mod_trait_bb.get("atk_scale", 0.0))
        if 1.0 < sc_m <= 1.35 and "저지한 적" in mod_trait_desc:
            crit_mult *= 1.0 + 0.85 * (sc_m - 1.0)
        sc_arts_m = float(mod_trait_bb.get("atk_scale_m", 0.0))
        if 0.05 <= sc_arts_m <= 0.30 and "추가로" in mod_trait_desc:
            crit_mult *= 1.0 + sc_arts_m
        aspd_m = float(mod_trait_bb.get("attack_speed", 0.0))
        if 0.0 < aspd_m <= 25.0 and "공격 속도" in mod_trait_desc:
            eff_aspd_m = aspd_m * (0.85 if "50%" in mod_trait_desc else 0.60)
            as_fac_m = 1.0 + eff_aspd_m / 100.0
            b_bat = max(0.25, b_bat / as_fac_m)
            a_bat = max(0.25, a_bat / as_fac_m)
        if "저지 시" in mod_trait_desc:
            if 0.0 < float(mod_trait_bb.get("def", 0.0)) <= 0.30:
                dm_b = 1.0 + float(mod_trait_bb["def"])
                b_def = round(b_def * dm_b)
                a_def = round(a_def * dm_b)
            if 0.0 < float(mod_trait_bb.get("atk", 0.0)) <= 0.30:
                am_b = 1.0 + float(mod_trait_bb["atk"])
                b_atk = round(b_atk * am_b)
                a_atk = round(a_atk * am_b)
        hs_m = float(mod_trait_bb.get("heal_scale", 0.0))
        if 1.0 < hs_m <= 1.35:
            if is_pure_heal and "지상의 아군" in mod_trait_desc:
                hf = 1.0 + 0.85 * (hs_m - 1.0)
                b_atk = round(b_atk * hf)
                a_atk = round(a_atk * hf)
            elif is_hybrid_heal and "50%" in mod_trait_desc and (sk is not None and "50%" in (sk.description or "")):
                a_atk = round(a_atk * hs_m)
        if is_liberator and float(mod_trait_bb.get("init_atk", 0.0)) > 0.0:
            lib_init_charge = min(1.0, float(mod_trait_bb["init_atk"]) / 2.0)

    # Fallback modest self-heal only if no explicit talent regen/shield/barrier/lifesteal/on-damaged heal was parsed
    if (
        talent_self_hps <= 0.0
        and abyssal_aura_regen_p <= 0.0
        and shield_break_heal <= 0.0
        and barrier_deploy <= 0.0
        and lifesteal_flat <= 0.0
        and on_dmg_heal_f <= 0.0
        and f["cap_self_heal"] >= 0.5
    ):
        talent_self_hps = 40.0

    # --- Skill-specific combat modifiers & special effects ---
    sk_stops = bool(sk.modifiers.stops_attacking) if sk is not None else False
    sk_def_flat = float(sk.modifiers.enemy_def_shred_flat) if sk is not None else 0.0
    sk_def_pct = float(sk.modifiers.enemy_def_shred_pct) if sk is not None else 0.0
    sk_res_flat = float(sk.modifiers.enemy_res_shred_flat) if sk is not None else 0.0
    sk_res_pct = float(sk.modifiers.enemy_res_shred_pct) if sk is not None else 0.0
    sk_zone_ratio = float(sk.modifiers.zone_dps_atk_ratio) if sk is not None else 0.0
    sk_hp_bonus = 0.0
    sk_regen_hps = 0.0
    sk_cast_heal = 0.0
    sk_cast_barrier = 0.0
    sk_dmg_red = 0.0
    sk_undying = False
    sk_hp_drain = 0.0
    sk_hp_drain_ramp = 0.0
    sk_invuln_start = 0.0
    sk_invuln_slow = 0.0
    sk_invuln_wakeup_stun = 0.0
    sk_attacks_use_base_cells = False
    sk_end_self_stun = 0.0
    sk_cast_aoe_scale = 0.0
    sk_cast_aoe_stun = 0.0
    sk_cast_aoe_ground = False
    sk_sluggish = 0.0
    sk_cold = 0.0
    sk_stun = 0.0
    sk_stun_prob = 1.0
    sk_bind = 0.0
    sk_levitate = 0.0
    sk_range_slow = 0.0
    sk_fragile_mult = 1.0
    sk_arts_fragile = 0.0
    sk_ep_scale_m = 1.0
    sk_enemy_dot_dps = 0.0
    sk_enemy_dot_dur = 0.0
    tal_enemy_dot_dps = 0.0
    tal_enemy_dot_dur = 0.0
    tal_hit_slow_p = 0.0
    tal_hit_slow_d = 0.0
    sk_dp_on_hit = 0.0
    sk_dodge_prob = 0.0
    sk_dodge_phys_only = False
    sk_splash_rad = 0.0
    sk_splash_scale = 1.0
    sk_evolve_cnt = 0
    is_global_sk_range = False
    sk_taunt_delta = 0
    sk_ignore_dodge = False
    shift_push_other = False

    for tal_dot in active_talents:
        td_d = tal_dot.description or ""
        tbb_d = tal_dot.blackboard or {}
        t_dps, t_dur = _extract_enemy_dot_from_bb(td_d, tbb_d, b_atk, is_skill=False)
        if t_dps > 0.0 and t_dur > 0.0:
            tal_enemy_dot_dps = max(tal_enemy_dot_dps, t_dps)
            tal_enemy_dot_dur = max(tal_enemy_dot_dur, t_dur)
        if "공격 시" in td_d:
            d_dur = float(tbb_d.get("debuff_duration") or tbb_d.get("duration") or 0.0)
            m_stk = max(1.0, float(tbb_d.get("max_stack_cnt") or tbb_d.get("max_cnt") or 1.0))
            exp_stk = min(3.5, max(1.0, m_stk * 0.7)) if m_stk >= 2.0 else 1.0
            if d_dur >= 1.0 and float(tbb_d.get("move_speed", 0.0)) < 0.0:
                tal_hit_slow_p = max(tal_hit_slow_p, min(0.65, abs(float(tbb_d["move_speed"])) * exp_stk))
                tal_hit_slow_d = max(tal_hit_slow_d, min(30.0, d_dur))
    sk_range_ally_def_p = 0.0
    sk_range_ally_atk_p = 0.0
    sk_range_ally_res_p = 0.0
    sk_range_ally_arts_d = 0.0
    sk_range_ally_heal_r = 0.0
    sk_dmg_thresh_m = 1.0
    sk_death_explode_scale = 0.0
    sk_death_explode_rad = 1.7
    sk_end_freeze_shatter = 0.0
    on_sk_kill_sp = 0.0
    sk_stealth = False
    sk_reflect_sc = 0.0
    sk_reflect_phys = False
    sk_reflect_def = False
    sec_cast_inf = False
    sec_cast_atk = 0.0
    sec_cast_def = 0.0
    sec_cast_bat = 0.0
    inf_dp_ps = 0.0
    heal_bar_sc = 0.0
    heal_cnt_sc = 0.0
    heal_cnt_tgts = 3
    heal_cnt_rad = 1.7
    ammo_per_atk = 1
    ammo_only_status = False
    spread_full_rng = False
    sk_fragile_pct = 0.0
    dep_aoe_sc = 0.0
    dep_aoe_hits = 1
    dep_global_heal = 0.0
    dep_fragile_p = 0.0
    dep_fragile_d = 0.0
    dep_stun = 0.0
    dep_res_shred = 0.0
    dep_barrier_r = 0.0
    dep_def_p = 0.0
    dep_buff_dur = 0.0
    free_first_dep = False

    if sk is not None:
        sbb = bb_lv_override if bb_lv_override is not None else (sk.blackboard or {})
        sdesc = sk.description or ""
        # Override / backfill shred modifiers from skill blackboard (fixes M3 Eyja S2 `-25%` RES shred; excludes self-DEF penalties like SilverAsh S3!)
        if (
            "def" in sbb
            and float(sbb["def"]) < 0.0
            and float(sk.modifiers.def_pct) >= -1e-6
            and any(k in sdesc for k in ("적의 방어력", "대상의 방어력", "목표의 방어력", "명중된 목표", "방어력 감소", "방어력을", "지상의 적이"))
        ):
            dv_s = abs(float(sbb["def"]))
            if dv_s > 1.0:
                sk_def_flat = dv_s if bb_lv_override is not None else max(sk_def_flat, dv_s)
            else:
                sk_def_pct = min(0.85, dv_s) if bb_lv_override is not None else max(sk_def_pct, min(0.85, dv_s))
        # Mizuki S1 (`talent_scale = 3.0`): amplify T1 bonus Arts hit
        if (not no_skill_forced) and float(sbb.get("talent_scale", 0.0)) > 1.0:
            sk_low_hp_arts_m = max(sk_low_hp_arts_m, float(sbb["talent_scale"]))
        if "magic_resistance" in sbb and float(sbb["magic_resistance"]) < 0.0 and ("마법 저항" in sdesc):
            rv_s = abs(float(sbb["magic_resistance"]))
            if rv_s > 1.0:
                sk_res_flat = rv_s if bb_lv_override is not None else max(sk_res_flat, rv_s)
            else:
                sk_res_pct = min(0.85, rv_s) if bb_lv_override is not None else max(sk_res_pct, min(0.85, rv_s))
        # Wave g8: Eyjafjalla S2 (`fk` primary vs `atk_scale` half-damage splash)
        if (not no_skill_forced) and ("fk" in sbb) and ("atk_scale" in sbb):
            fk_v = float(sbb["fk"])
            as_v = float(sbb["atk_scale"])
            if fk_v > as_v and fk_v > 0.0:
                atk_pct_fk = float(sbb.get("atk", 0.0))
                a_atk = max(a_atk, round(b_atk * (1.0 + max(-0.5, atk_pct_fk)) * fk_v))
                sk_splash_rad = max(sk_splash_rad, 1.25)
                if "절반" in sdesc and as_v > 0.0:
                    sk_splash_scale = min(1.0, as_v / fk_v)
        # Wave g8: Togawa Sakiko S1 (`atk_scale` + `atk_scale_2..N` sequential multi-note burst)
        if (not no_skill_forced) and ("atk_scale_3" in sbb) and ("fk" not in sbb):
            seq_sum = sum(
                float(v)
                for k, v in sbb.items()
                if (k == "atk_scale" or re.fullmatch(r"atk_scale_\d+", str(k))) and float(v) > 0.0
            )
            if seq_sum > 1.0:
                a_atk = max(a_atk, round(b_atk * (1.0 + max(-0.5, float(sbb.get("atk", 0.0)))) * seq_sum))
        # Wave g8: Lemuen S2 (`attack@main_atk_scale` & dodge ignore)
        if (not no_skill_forced) and float(sbb.get("attack@main_atk_scale", 0.0)) > 1.0:
            a_atk = max(
                a_atk,
                round(b_atk * (1.0 + max(-0.5, float(sbb.get("atk", 0.0)))) * float(sbb["attack@main_atk_scale"])),
            )
        if (not no_skill_forced) and ("회피를 무시" in sdesc or "회피 무시" in sdesc):
            sk_ignore_dodge = True
        # Wave g8: Global-range skills (`rangeId is None` + battlefield-wide description)
        if (
            (not no_skill_forced)
            and sk_lv_probe is not None
            and sk_lv_probe.get("rangeId") is None
            and ("전장 전체" in sdesc or "전장에 수배 상태의 적이 존재" in sdesc)
        ):
            is_global_sk_range = True
        # Wave g8: Skill-active self taunt delta (e.g. Lee S3, Bubble S2, Ascalon S3, Lin S2)
        if (not no_skill_forced) and ("taunt_level" in sbb) and float(sbb["taunt_level"]) != 0.0:
            if (
                ("표기" not in sdesc)
                and ("최대 HP가 가장 높은 아군" not in sdesc)
                and ("아군에게" not in sdesc)
                and (
                    any(k in sdesc for k in ("쉽게 피격", "적의 공격 목표", "피격되지 않"))
                    or sk.skill_id == "skchr_lmlee_3"
                )
            ):
                sk_taunt_delta = int(round(float(sbb["taunt_level"])))
        if bb_lv_override is not None and float(sbb.get("max_hp", 0.0)) > 0.0:
            mhp_lv = float(sbb["max_hp"])
            sk_hp_bonus += mhp_lv if mhp_lv >= 100.0 else hp * mhp_lv
        elif sk.modifiers.hp_pct > 0.0:
            sk_hp_bonus += hp * float(sk.modifiers.hp_pct)
        elif sk.modifiers.hp_flat > 0.0:
            sk_hp_bonus += float(sk.modifiers.hp_flat)
        elif float(sbb.get("max_hp", 0.0)) >= 100.0:
            sk_hp_bonus += float(sbb["max_hp"])
        if float(sbb.get("hp_recovery_per_sec_by_max_hp_ratio", 0.0)) > 0.0:
            sk_regen_hps += hp * float(sbb["hp_recovery_per_sec_by_max_hp_ratio"])
        if float(sbb.get("hp_recovery_per_sec", 0.0)) > 0.0:
            sk_regen_hps += float(sbb["hp_recovery_per_sec"])
        if "즉시 HP 전부 회복" in sdesc or "HP를 전부 회복" in sdesc:
            sk_cast_heal = max(sk_cast_heal, 1.0)
        elif ("회복" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0 and ("감소" not in sdesc):
            sk_cast_heal = float(sbb["hp_ratio"])
        if ("보호막" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0:
            if "배치 즉시" in sdesc:
                dep_barrier_r = max(dep_barrier_r, float(sbb["hp_ratio"]))
                dep_buff_dur = max(dep_buff_dur, float(sbb.get("duration", 10.0)))
                barrier_max = max(barrier_max, dep_barrier_r, 3.0)
            else:
                sk_cast_barrier = float(sbb["hp_ratio"])
                barrier_max = max(barrier_max, sk_cast_barrier, 3.0)
        if float(sbb.get("damage_resistance", 0.0)) > 0.0:
            sk_dmg_red = min(0.75, float(sbb["damage_resistance"]))
        if "HP가 1 미만으로" in sdesc or "전투 불능 상태가 되지" in sdesc or "HP가 최소 1 유지" in sdesc:
            sk_undying = True
        if ("HP가 점차 감소" in sdesc or "초당 최대 HP의" in sdesc or "초당 HP" in sdesc) and ("감소" in sdesc) and float(sbb.get("hp_ratio", 0.0)) > 0.0:
            if "점차 감소" in sdesc:
                # Authentic Surtr S3 linear ramp: 0 -> hp_ratio (20%/s) over duration (60s)
                sk_hp_drain = (hp + sk_hp_bonus) * min(0.30, float(sbb["hp_ratio"]))
                sk_hp_drain_ramp = max(10.0, float(sbb.get("duration", 60.0)))
            else:
                sk_hp_drain = (hp + sk_hp_bonus) * min(0.12, float(sbb["hp_ratio"]) * 0.5)
        if (
            sk.skill_id == "skchr_mudrok_3"
            or (
                any(k in sdesc for k in ("무적", "공격하지 않으며", "대미지를 받지 않", "행동 불가"))
                and float(sbb.get("sleep", 0.0)) > 0.0
            )
        ):
            sk_invuln_start = float(sbb.get("sleep", 10.0))

        # Liberator S3 trait_up (Mlynar S3 doubles trait ramp!)
        if is_liberator and float(sbb.get("trait_up", 0.0)) > 1.0:
            lib_sk_trait_mult = float(sbb["trait_up"])

        # Bard Inspiration, Skill Regen & Skadi Alter S3 True-Damage Zone
        if is_bard:
            if "격려" in sdesc:
                if float(sbb.get("atk", 0.0)) > 0.0:
                    bard_insp_atk = max(bard_insp_atk, float(sbb["atk"]))
                if float(sbb.get("def", 0.0)) > 0.0:
                    bard_insp_def = max(bard_insp_def, float(sbb["def"]))
            if float(sbb.get("attack@atk_to_hp_recovery_ratio", 0.0)) > 0.0:
                bard_skill_reg = max(bard_skill_reg, float(sbb["attack@atk_to_hp_recovery_ratio"]))
            if "트루 대미지" in sdesc and "초당" in sdesc and float(sbb.get("atk_scale", 0.0)) > 0.0:
                sk_zone_ratio = max(sk_zone_ratio, float(sbb["atk_scale"]))
                a_dmg = "TRUE"

        # Eyja Alter S1 elemental recovery aura (`[aura].ep_heal_ratio`)
        for bk_ep, bv_ep in sbb.items():
            if bk_ep.endswith(".ep_heal_ratio") and float(bv_ep) > 0.0:
                sk_range_ally_elem_r = max(sk_range_ally_elem_r, float(bv_ep))
        # Typhon S2 2-arrow single-target focus ("화살 2발 발사(다른 목표 우선 공격)")
        if "화살 2발" in sdesc or ("다른 목표 우선 공격" in sdesc and eff_active_targets >= 2):
            focus_multi_single = True

        if "공격 중지" in sdesc or "停止攻击" in sdesc:
            # Exclude skills that STILL attack/heal during skill duration:
            # drone/funnel skills (Goldenglow S3), post-skill self-stun (Gitano S2),
            # reload/cooking startup (Ray S3, Gummy S2), ammo firing (Lemuen S3, Rmixer S3),
            # summon-only stop (Mitm S2), and channeling AoE (Penance S2, Entelechia S2).
            _false_stop = (
                (not act.stops_attacking and subp in ("funnel", "hunter", "sniper", "longrange", "guardian", "unyield", "reaper"))
                or (("종료 후" in sdesc and "공격 중지" in sdesc) or ("结束后" in sdesc and "停止攻击" in sdesc))
                or ("재장전이 끝날 때까지" in sdesc)
                or ("요리 시작 후" in sdesc)
                or ("공중 유닛을 사용하여" in sdesc)
                or ("탄약" in sdesc and ("소모하여" in sdesc or "재장전" in sdesc))
                or ("체리 3호" in sdesc)
            )
            if _false_stop:
                sk_stops = False
            else:
                sk_stops = True
        # Fallback for active ATK buffs missed by precomputed modifiers (Specter Alter S3 +260%, Gitano S2 +100%, Mitm S2 +80%, Rmixer S3 +220%)
        if (
            not no_skill_forced
            and not sk_stops
            and not is_pure_heal
            and not is_bard
            and float(sbb.get("atk", 0.0)) >= 0.15
            and a_atk <= b_atk * 1.02
            and "haruka_s_2[first].atk" not in sbb
        ):
            a_atk = max(a_atk, round(b_atk * (1.0 + float(sbb["atk"]))))
        # Nightingale S2 Arts Shield RES bonus (+20 RES for 5s on healed targets -> conservative +10 range aura)
        if (
            not no_skill_forced
            and is_pure_heal
            and float(sbb.get("magic_resistance", 0.0)) >= 10.0
            and "마법 저항" in sdesc
            and "보호막" in sdesc
        ):
            range_ally_res_f += min(20.0, float(sbb["magic_resistance"]) * 0.5)

        # Range Ally Buffs during skill (Shining S3 +100% DEF, Nightingale S3 +150% RES & 25% Arts dodge, Suzuran/Saria S3 heal, Nian S3 +80% DEF)
        if any(
            k in sdesc
            for k in (
                "공격 범위 내 모든 아군",
                "주변 모든 아군",
                "범위 내 모든 아군",
                "주변 다른 아군",
                "주변 기타 아군",
            )
        ):
            if not is_bard:
                if "방어력" in sdesc:
                    ally_def_v = float(sbb.get("def", 0.0))
                    if ally_def_v <= 0.0:
                        ally_def_v = max((float(bv) for bk, bv in sbb.items() if bk.endswith(".def") and bv > 0.0), default=0.0)
                    if ally_def_v > 0.0:
                        sk_range_ally_def_p = max(sk_range_ally_def_p, ally_def_v)
                if "마법 저항" in sdesc:
                    ally_res_v = float(sbb.get("magic_resistance", 0.0))
                    if ally_res_v <= 0.0:
                        ally_res_v = max(
                            (float(bv) for bk, bv in sbb.items() if bk.endswith(".magic_resistance") and bv > 0.0),
                            default=0.0,
                        )
                    if ally_res_v > 0.0:
                        sk_range_ally_res_p = max(sk_range_ally_res_p, ally_res_v)
                if "마법 회피" in sdesc and float(sbb.get("prob", 0.0)) > 0.0:
                    sk_range_ally_arts_d = max(sk_range_ally_arts_d, min(0.60, float(sbb["prob"])))
            if "회복" in sdesc:
                h_r = max(
                    float(sbb.get("attack@atk_to_hp_recovery_ratio", 0.0)),
                    float(sbb.get("attack@heal_scale", 0.0)),
                )
                if 0.05 <= h_r <= 1.5 and "초당" in sdesc:
                    sk_range_ally_heal_r = max(sk_range_ally_heal_r, h_r)

        # Skill CC: Sluggish, Cold, Stun, Bind, Levitate, Range Slow
        for bk in ("sluggish", "attack@sluggish"):
            if float(sbb.get(bk, 0.0)) > 0.0:
                sk_sluggish = max(sk_sluggish, float(sbb[bk]))
        if float(sbb.get("cold", 0.0)) > 0.0:
            sk_cold = max(sk_cold, float(sbb["cold"]))

        # Distinguish end-of-skill SELF-STUN (Amiya S2, Specter S2, Liskarm S2, Broca S2, Eunectes S3, Aurora S1, Bryophyta S2, Corroserum S1)
        # and summon-end stun (Scene S2) from enemy on-hit stun!
        bare_stun_is_self = bool(
            re.search(r"(?:종료\s*후[^.。\n]{0,24}기절|结束后[^.。\n]{0,16}晕眩)", sdesc)
        ) and (
            "해당 상태 종료 후" not in sdesc
            and "주변의 지상 적" not in sdesc
            and not any(k in sdesc for k in ("종료 후 적", "종료 후 목표", "종료 후 주변"))
        )
        bare_stun_is_trap = ("함정 발동 시" in sdesc and "기절" in sdesc)
        bare_stun_is_one_time_cast = (
            not bare_stun_is_self
            and not bare_stun_is_trap
            and sk_invuln_start <= 0.0
            and float(sbb.get("stun", 0.0)) > 0.0
            and float(sbb.get("attack@stun", 0.0)) <= 0.0
            and (dur >= 8.0 or is_inf)
            and any(
                k in sdesc
                for k in (
                    "출현 시",
                    "배치 후 주변",
                    "군기를 지상의 적에게 던져",
                    "눈부신 태양",
                )
            )
        )
        if bare_stun_is_self and float(sbb.get("stun", 0.0)) > 0.0:
            if "촬영차가" not in sdesc:
                sk_end_self_stun = max(sk_end_self_stun, min(12.0, float(sbb["stun"])))
        if bare_stun_is_one_time_cast:
            sk_cast_aoe_stun = max(sk_cast_aoe_stun, min(8.0, float(sbb["stun"])))
            sk_cast_aoe_ground = ("지상의 적" in sdesc or "지상 적" in sdesc)
            if float(sbb.get("atk_scale", 0.0)) > 0.0:
                sk_cast_aoe_scale = max(sk_cast_aoe_scale, float(sbb["atk_scale"]))

        stun_keys = (
            ("attack@stun", "attack@s2_stun", "attack@s3_stun")
            if (bare_stun_is_self or bare_stun_is_trap or bare_stun_is_one_time_cast)
            else ("stun", "attack@stun", "attack@s2_stun", "attack@s3_stun", "stun_duration")
        )
        for bk in stun_keys:
            if float(sbb.get(bk, 0.0)) > 0.0:
                sk_stun = max(sk_stun, min(8.0, float(sbb[bk])))
        if sk_stun > 0.0:
            for pk in ("attack@prob", "attack@buff_prob", "attack@s2_buff_prob", "prob"):
                pv = float(sbb.get(pk, 0.0))
                if 0.0 < pv < 1.0:
                    sk_stun_prob = pv
                    break
        # Crownslayer S3 (`skchr_crosly_3`): 2.0s strike interval, 0-block in smoke, 6s per-target stun ICD
        if sk.skill_id == "skchr_crosly_3":
            if float(sbb.get("attack@s3_cd", 0.0)) > 0.0:
                a_bat = max(a_bat, float(sbb["attack@s3_cd"]))
            sk_stun_prob = min(sk_stun_prob, 0.35)
        # One-time cast AoE damage without stun (e.g. Yu S2 `skchr_yu_2`: instant 100% Arts AoE around self)
        if sk.skill_id == "skchr_yu_2" and float(sbb.get("atk_scale", 0.0)) > 0.0:
            sk_cast_aoe_scale = max(sk_cast_aoe_scale, float(sbb["atk_scale"]))
        if ("속박" in sdesc or "束缚" in sdesc) and float(sbb.get("duration", 0.0)) > 0.0 and "배치" not in sdesc:
            sk_bind = max(sk_bind, min(6.0, float(sbb["duration"])))
        if ("부양" in sdesc or "浮空" in sdesc) and float(sbb.get("duration", 0.0)) > 0.0:
            sk_levitate = max(sk_levitate, min(6.0, float(sbb["duration"])))
        if ("수면" in sdesc or "沉睡" in sdesc) and float(sbb.get("sleep", sbb.get("duration", 0.0))) > 0.0 and "무적" not in sdesc:
            sk_sleep = max(sk_sleep, min(8.0, float(sbb.get("sleep", sbb.get("duration", 0.0)))))
        if ("공포" in sdesc or "恐惧" in sdesc) and float(sbb.get("fear", sbb.get("duration", 0.0))) > 0.0:
            sk_fear = max(sk_fear, min(6.0, float(sbb.get("fear", sbb.get("duration", 0.0)))))
        if is_primal_melee and not ally_elem_type:
            ally_elem_type = "BURN" if "소각" in (sdesc + kit_txt) else "NECROSIS"
            ally_ep_hit_r = max(ally_ep_hit_r, 0.25)
        if mod_trait_desc and ("쇠약 손상" in mod_trait_desc or "소각 손상" in mod_trait_desc):
            if not ally_elem_type:
                ally_elem_type = "BURN" if "소각" in mod_trait_desc else "NECROSIS"
            ally_ep_hit_r = max(ally_ep_hit_r, 0.08)
        for bk, bv in sbb.items():
            if bk.endswith(".move_speed") and bv < 0.0:
                sk_range_slow = max(sk_range_slow, min(0.80, abs(float(bv))))
            if bk.endswith(".damage_scale") and bv > 1.0 and "마법 대미지" in sdesc:
                sk_arts_fragile = max(sk_arts_fragile, min(1.0, float(bv) - 1.0))
        if "범위 내 모든 적에게 정지" in sdesc:
            sk_range_slow = max(sk_range_slow, 0.80)

        # Talent multiplier skills (Suzuran S3 2x fragile, Virtuosa S3 2.5x ep scale, Lin S3 3x glass shield!)
        if float(sbb.get("scale_delta_to_one", 0.0)) > 1.0:
            if tal_fragile > 0.0:
                sk_fragile_mult = max(sk_fragile_mult, float(sbb["scale_delta_to_one"]))
            if ally_ep_scale > 1.0:
                sk_ep_scale_m = max(sk_ep_scale_m, float(sbb["scale_delta_to_one"]))
        if float(sbb.get("talent_scale", 0.0)) > 1.0 and tal_dmg_thresh > 0.0:
            sk_dmg_thresh_m = max(sk_dmg_thresh_m, float(sbb["talent_scale"]))
        if float(sbb.get("talent_scale", 0.0)) > 1.0 and on_dmg_heal_f > 0.0:
            sk_on_dmg_heal_mult = max(sk_on_dmg_heal_mult, float(sbb["talent_scale"]))

        # Ally elemental damage on skill (Virtuosa S1/S2, Primal Casters)
        if float(sbb.get("ep_damage_ratio", 0.0)) > 0.0:
            ally_ep_hit_r = max(ally_ep_hit_r, float(sbb["ep_damage_ratio"]))
            if not ally_elem_type:
                ally_elem_type = "BURN" if "소각" in sdesc else "NECROSIS"

        # Skill enemy DoT / poison / bleed / burn (Ethan S1, Texas Alt S1, Ifrit S2, Ines S1, Liesel S2, Podenco S2, etc.)
        s_dps, s_dur = _extract_enemy_dot_from_bb(sdesc, sbb, b_atk, is_skill=True)
        if s_dps > 0.0 and s_dur > 0.0:
            sk_enemy_dot_dps = max(sk_enemy_dot_dps, s_dps)
            sk_enemy_dot_dur = max(sk_enemy_dot_dur, s_dur)
        # Active-skill continuous Arts zone DPS when atk_scale wasn't already folded into active_atk (Harmonie S2, Kirara S2, Umiri S2)
        if sk_zone_ratio <= 0.0 and sk_enemy_dot_dps <= 0.0 and abs(a_atk - b_atk) < 1.0 and "초당" in sdesc and "마법 대미지" in sdesc:
            if float(sbb.get("damage_value", 0.0)) >= 10.0:
                sk_zone_ratio = max(sk_zone_ratio, float(sbb["damage_value"]) / max(1.0, a_atk))
            elif float(sbb.get("attack@atk_scale", 0.0)) > 0.0 and "공격 범위 내" in sdesc:
                sk_zone_ratio = max(sk_zone_ratio, float(sbb["attack@atk_scale"]))

        # Generic multi-hit ("3연 공격"), spinning shield scale (`shield_atk_scale`), and skill lifesteal (`heal_ratio`)
        m_nhit = re.search(r"([2-5])연\s*공격", sdesc)
        if m_nhit:
            eff_hit_count = max(eff_hit_count, int(m_nhit.group(1)))
        if float(sbb.get("shield_atk_scale", 0.0)) >= 1.0 and not no_skill_forced:
            a_atk = max(a_atk, b_atk * float(sbb["shield_atk_scale"]))
        if float(sbb.get("heal_ratio", 0.0)) >= 0.05 and "입힌 대미지" in sdesc and "회복" in sdesc:
            sk_lifesteal_r = max(sk_lifesteal_r, min(0.80, float(sbb["heal_ratio"])))

        # Skill stealth (Ines S2, Firewatch S1)
        if ("은신 효과 획득" in sdesc or "위장 효과 획득" in sdesc) and "무효화" not in sdesc:
            sk_stealth = True

        # Authentic Arknights Shift (Forced Movement) skill parameters from exact skill-level blackboard
        shift_mode_val = ""
        shift_force_lv = -99
        shift_instant_cast = False
        shift_on_dep = False
        shift_wall_stun = 0.0
        shift_move_tdmg = 0.0
        shift_move_tdur = 0.0
        shift_weightless = "무중력" in sdesc
        for fk in ("force", "attack@force", "base_force_level", "e_force", "p_force", "force_level"):
            if fk in sbb:
                try:
                    shift_force_lv = int(round(float(sbb[fk])))
                    break
                except (TypeError, ValueError):
                    pass
        if shift_force_lv > -99 and any(w in sdesc for w in ("밀어", "밀쳐", "튕겨", "끌어당", "강제 이동")):
            if "끌어당" in sdesc or subp == "hookmaster":
                shift_mode_val = "PULL"
            elif (
                any(k in sdesc for k in ("주변의 적", "주변의 모든 적", "범위 내 목표 외", "튕겨낸"))
                and subp != "pusher"
                and "직선" not in sdesc
            ):
                shift_mode_val = "PUSH_RADIAL"
                if "목표 외" in sdesc:
                    shift_push_other = True
            else:
                shift_mode_val = "PUSH"
            if "함정 발동" in sdesc:
                # Trapmaster shift (e.g. Robin S2): triggered by deployed traps, NOT by caster's own attack!
                shift_instant_cast = False
                shift_on_dep = False
            elif "배치 즉시" in sdesc:
                shift_on_dep = True
            elif (
                "즉시 " in sdesc
                or "즉시 전방" in sdesc
                or "즉시 범위" in sdesc
                or "즉시 압축" in sdesc
                or "즉시 견인" in sdesc
                or (dur <= 0.0 and eff_skill_type == "MANUAL" and not is_inf and not is_ammo_sk)
                or (dur <= 0.0 and not is_ps and not is_inf and not is_ammo_sk)
            ):
                shift_instant_cast = True
                is_ps = False
            if "고지대에 부딪힐 경우" in sdesc and float(sbb.get("stun", 0.0)) > 0.0:
                shift_wall_stun = float(sbb["stun"])
            if "이동 거리에 비례" in sdesc and float(sbb.get("value", 0.0)) > 0.0:
                shift_move_tdmg = float(sbb["value"]) / max(0.25, float(sbb.get("dist", 1.0)))
                shift_move_tdur = float(sbb.get("duration", 8.0))
                if shift_instant_cast:
                    # Weedy S3 `duration` in JSON is the 8s movement-damage debuff, not an 8s active stance!
                    dur = 0.0

        # On-deploy passive bursts (Texas Alt S2/S3, Gravel S1/S2, Ines S3!)
        if "최초 배치 시 배치 코스트를 소모하지 않" in sdesc:
            free_first_dep = True
        if "배치 즉시" in sdesc:
            if float(sbb.get("appear.atk_scale", 0.0)) > 0.0:
                dep_aoe_sc = max(dep_aoe_sc, float(sbb["appear.atk_scale"]))
                dep_aoe_hits = 2 if "2회" in sdesc else 1
                dep_stun = max(dep_stun, float(sbb.get("appear.stun", 0.0)))
            elif float(sbb.get("atk_scale", 0.0)) >= 1.2 and ("주변의 모든 적" in sdesc or "범위 내 모든 적" in sdesc):
                dep_aoe_sc = max(dep_aoe_sc, float(sbb["atk_scale"]))
                if float(sbb.get("magic_resistance", 0.0)) < 0.0:
                    dep_res_shred = max(dep_res_shred, min(0.80, abs(float(sbb["magic_resistance"]))))
            if "방어력" in sdesc and float(sbb.get("def", 0.0)) >= 1.0:
                dep_def_p = max(dep_def_p, float(sbb["def"]))
                dep_buff_dur = max(dep_buff_dur, float(sbb.get("duration", 12.0)))

        # Authentic Anchor Throw + Dash + Return skill (Ulpianus S3 `skchr_ulpia_3`):
        # `atk_scale` (1.6x) and `stun` (6.0s) apply ONCE on the 6-tile anchor throw impact,
        # NOT on every normal attack during the 25s duration; normal attacks stay 1-1 melee with `+atk`% and block-count targets!
        if sk.skill_id == "skchr_ulpia_3" or ("닻을 던져" in sdesc and "이동" in sdesc and "원래 위치로 복귀" in sdesc):
            is_anchor_dash_sk = True
            anchor_imp_scale = max(1.0, float(sbb.get("atk_scale", 1.6)))
            anchor_imp_stun = max(0.0, float(sbb.get("stun", 6.0)))
            anchor_imp_rad = max(1.0, float(sbb.get("projectile_range", 1.8)))
            sk_stun = 0.0  # Stun applies ONLY on the 1-time anchor throw impact, never on normal swings!
            eff_active_targets = max(1, eff_base_blk)
            if not no_skill_forced:
                a_atk_pct_u = float(sbb.get("atk", 2.6))
                a_atk = max(b_atk * 0.5, b_atk * (1.0 + max(-0.5, a_atk_pct_u)))

        # Authentic Mudrock S3 (`skchr_mudrok_3`, Bloodline of Desecration):
        # 1) 10s sleep startup: invulnerable, 0-block, unactionable, -60% move speed aura in `x-1` (`skill_cells`)
        # 2) Wake-up shockwave at end of 10s sleep: ONE-TIME 5s ground stun in `x-1` (NOT per-hit!)
        # 3) Remaining 20s awake rampage: +140% ATK, +80% DEF, -0.3s BAT, restores 3-block & attacks all blocked enemies in melee `base_cells`
        if sk_invuln_start > 0.0 and not no_skill_forced:
            if float(sbb.get("move_speed", 0.0)) < 0.0:
                sk_invuln_slow = max(sk_invuln_slow, min(0.85, abs(float(sbb["move_speed"]))))
            if float(sbb.get("stun", 0.0)) > 0.0 and ("종료 후" in sdesc or sk.skill_id == "skchr_mudrok_3"):
                sk_invuln_wakeup_stun = max(sk_invuln_wakeup_stun, min(8.0, float(sbb["stun"])))
                sk_stun = 0.0  # One-time wake-up stun only, never on normal swings!
            if "저지하고 있는 모든 적" in sdesc or sk.skill_id == "skchr_mudrok_3":
                sk_attacks_use_base_cells = True
                eff_active_targets = max(eff_active_targets, max(1, eff_base_blk))

        # Generalized melee aura / ally-buff / one-time-cast range separation:
        # On sustained MELEE skills whose `skill_cells` is a large non-attack aura/heal/cast radius (>=6 tiles vs <=3 base),
        # keep normal skill attacks strictly on melee `base_cells` unless the skill explicitly expands attack range!
        if (
            not no_skill_forced
            and not sk_attacks_use_base_cells
            and f["is_ranged"] < 0.5
            and not is_pure_heal
            and not sk_stops
            and not is_ps
            and (dur > 0.0 or is_inf)
            and sk_zone_ratio <= 0.0
            and len(hint.skill_range_cells or ()) >= 6
            and len(hint.base_range_cells or ()) <= 3
            and not any(
                k in sdesc
                for k in (
                    "공격 범위 확대",
                    "공격 거리",
                    "범위 내의 적",
                    "범위 내 최대",
                    "연막 내의",
                    "검의 비",
                    "전방으로 방향 전환",
                )
            )
            and any(
                k in sdesc
                for k in (
                    "주변 다른 아군",
                    "주변 기타 아군",
                    "주변 아군",
                    "주변 1명 아군",
                    "주변의 모든 아군",
                    "저지하고 있는 모든 적",
                    "발동 즉시",
                    "배치 즉시",
                    "즉시 주변",
                    "즉시 10초간",
                    "스킬 발동 시 자신 주변",
                    "최대 HP 비율 교환",
                    "공격을 받으면 버프는",
                    "동시에 자신 주변",
                )
            )
        ):
            sk_attacks_use_base_cells = True

        # Permanent PASSIVE skills (e.g., Hoshiguma S2 +30% DEF & 100% Physical Thorns, Verdant S1, Ethan S1)
        is_fast_redep_probe = (op.sub_profession_id == "executor") or (eff_respawn <= 22.0)
        if eff_skill_type == "PASSIVE" and sp_cost <= 0.0 and dur <= 0.0 and not is_fast_redep_probe and not no_skill_forced:
            is_inf = True
            if float(sbb.get("atk_scale", 0.0)) > 0.0 and any(
                k in sdesc for k in ("반사", "되돌려", "공격한 적에게", "공격을 받을 때마다", "공격받을 때마다")
            ):
                tal_reflect_sc = max(tal_reflect_sc, float(sbb["atk_scale"]))
                tal_reflect_phys = ("물리" in sdesc)

        # Guardian / Healing Defender instant charge-heal skills (Saria S1/S2, Shu S1, Nearl S1, Gummy S1, Blemishine S1)
        h_sc_sk = float(sbb.get("heal_scale", 0.0))
        if (not is_pure_heal) and (not no_skill_forced) and h_sc_sk > 0.0 and dur <= 0.0 and sp_cost > 0.0:
            is_hybrid_heal = True
            is_ps = True
            a_dmg = "HEAL"
            a_atk = max(b_atk * 0.8, b_atk * h_sc_sk)
            if any(k in sdesc for k in ("주변의 모든 아군", "범위 내 모든 아군", "범위 내의 모든 아군")):
                eff_active_targets = max(eff_active_targets, 8)

        # --- Patch 2: Systemic skill parsing (multi-target, multi-hit, active reflect, 2nd-cast infinite, special kits) ---
        if not no_skill_forced:
            # 1) Missed extra-target descriptions (Eyja Alt S1, Lappland S2, Typhon S2, Narantuya S1, Lemuen S1, Whisperain S1, Warmy S2)
            m_add_t = re.search(
                r"(?:추가로\s*(?:아군\s*유닛|적|목표)\s*(\d+)명|(\d+)명을\s*추가로\s*(?:공격|치료)|(?:치료|공격)\s*목표\s*수\s*\+(\d+))",
                sdesc,
            )
            if m_add_t:
                add_n = int(next(g for g in m_add_t.groups() if g is not None))
                eff_active_targets = max(eff_active_targets, eff_base_targets + add_n)
            m_sim_t = re.search(r"동시에\s*목표\s*(\d+)개", sdesc)
            if m_sim_t:
                eff_active_targets = max(eff_active_targets, int(m_sim_t.group(1)))
            m_arr_t = re.search(r"화살\s*(\d+)발\s*발사", sdesc)
            if m_arr_t:
                eff_active_targets = max(eff_active_targets, int(m_arr_t.group(1)))
            if "회 튕김" in sdesc and float(sbb.get("attack@times", 0.0)) >= 1.0:
                bnc_n = int(round(float(sbb["attack@times"])))
                eff_active_targets = max(eff_active_targets, 1 + bnc_n)
                eff_hit_count = 1
            if "직선 범위 내 적에게" in sdesc:
                eff_active_targets = max(eff_active_targets, 4)

            # 2) Missed multi-hit descriptions (Chen Alter S3, Ascalon S1, Pallas S1)
            m_hits = re.search(r"(?:연속\s*([2-9])회\s*공격|공격이\s*([2-9])회\s*대미지|([2-9])연타|([2-9])회\s*연속\s*공격)", sdesc)
            if m_hits:
                h_n = int(next(g for g in m_hits.groups() if g is not None))
                eff_hit_count = max(eff_hit_count, h_n)

            # 3) Chen Alter S3 & attack@def / attack@move_speed / 2-ammo-per-attack / full-range trait
            if float(sbb.get("attack@def", 0.0)) < 0.0:
                adv = abs(float(sbb["attack@def"]))
                if adv > 1.0:
                    sk_def_flat = max(sk_def_flat, adv)
                else:
                    sk_def_pct = max(sk_def_pct, min(0.85, adv))
            if float(sbb.get("attack@move_speed", 0.0)) < 0.0:
                sk_range_slow = max(sk_range_slow, min(0.80, abs(float(sbb["attack@move_speed"]))))
            if is_ammo_sk and ("공격당 탄약 2발" in sdesc or "탄약 2발씩" in sdesc):
                ammo_per_atk = 2
            if is_spreadshooter and "공격 범위 내 모든 적에게 특성 효과 적용" in sdesc:
                spread_full_rng = True

            # 4) Nightingale S2 shield on power-strike heal (keep full 100% heal ATK; atk_scale=0.9 is Arts barrier!)
            if is_pure_heal and "보호막은" in sdesc and "흡수" in sdesc and float(sbb.get("atk_scale", 0.0)) > 0.0:
                heal_bar_sc = max(heal_bar_sc, float(sbb["atk_scale"]))
                a_atk = max(b_atk, b_atk * (1.0 + max(-0.5, float(sbb.get("atk", 0.0)))))

            # 5) Lumen S3 conditional ammo (only consumes ammo when cleansing status!)
            if is_ammo_sk and is_pure_heal and "때만 탄약을 소모" in sdesc:
                ammo_only_status = True

            # 6) Direct skill fragile on hit (SilverAsh Alter S3 +30% fragile)
            if "취약 효과 부여" in sdesc and float(sbb.get("damage_scale_display", 0.0)) > 0.0:
                sk_fragile_pct = max(sk_fragile_pct, min(0.80, float(sbb["damage_scale_display"])))
            elif "취약 효과 부여" in sdesc and float(sbb.get("damage_scale", 0.0)) > 1.0:
                sk_fragile_pct = max(sk_fragile_pct, min(0.80, float(sbb["damage_scale"]) - 1.0))

            # 7) Active / Infinite skill thorns reflect (Hoshiguma Alt S1, Nian S2, Bubble S2, Thorns S2)
            if (
                tal_reflect_sc <= 0.0
                and any(k in sdesc for k in ("공격을 받을 때마다", "공격받을 때마다"))
                and ("대미지를 입힘" in sdesc or "대미지를 입히" in sdesc)
            ):
                r_sc = float(sbb.get("atk_scale", 0.0))
                if r_sc <= 0.0 and "방어력의" in sdesc:
                    m_dr = re.search(r"방어력의\s*(\d+)%", sdesc)
                    if m_dr:
                        r_sc = float(m_dr.group(1)) / 100.0
                        sk_reflect_def = True
                if r_sc > 0.0:
                    sk_reflect_sc = max(sk_reflect_sc, r_sc)
                    sk_reflect_phys = ("물리" in sdesc)
                    # Do not inflate normal active_atk by the reflect-only atk_scale!
                    if not sk_reflect_def and "atk_scale" in sbb and "공격 시" not in sdesc and "공격할 때마다" not in sdesc:
                        a_atk = max(b_atk * 0.5, b_atk * (1.0 + max(-0.5, float(sbb.get("atk", 0.0)))))
            elif (
                tal_reflect_sc <= 0.0
                and "일반 공격을 받을 때" in sdesc
                and ("반격" in sdesc or "원거리 공격" in sdesc)
            ):
                sk_reflect_sc = max(sk_reflect_sc, max(1.0, float(sbb.get("atk_scale", 1.0))))
                sk_reflect_phys = ("마법" not in sdesc)
                a_atk = max(b_atk, b_atk * (1.0 + max(-0.5, float(sbb.get("atk", 0.0)))))

            # 8) Abjurer heal-counter kit (Haruka S2: heals 2 allies & blasts 3 enemies within 1.7 tiles for 200% heal!)
            if is_abjurer and "치료받을 시" in sdesc and float(sbb.get("atk_scale_extra", 0.0)) > 0.0:
                is_hybrid_heal = True
                a_dmg = "HEAL"
                eff_active_targets = max(eff_active_targets, eff_base_targets + int(round(float(sbb.get("attack@max_target_heal_add", 1.0)))))
                heal_cnt_sc = float(sbb.get("atk_scale_extra", 2.0))
                heal_cnt_tgts = max(1, int(round(float(sbb.get("max_target_extra", 3.0)))))
                heal_cnt_rad = max(0.8, float(sbb.get("ability_range_radius", 1.7)))

            # 9) 2nd-Cast Infinite skills (Thorns S3, Typhon S2, Haruka S2, Poncirus S2, Zima Alter S2)
            if ("2회차부터" in sdesc or "두 번째" in sdesc) and "무한 지속" in sdesc and (not is_inf) and (not is_ammo_sk):
                sec_cast_inf = True
                if "thorns_s_3[b].atk" in sbb:
                    atk1 = float(sbb.get("atk", 0.6))
                    aspd1 = float(sbb.get("attack_speed", 25.0))
                    atk2 = float(sbb.get("thorns_s_3[b].atk", 1.2))
                    aspd2 = float(sbb.get("thorns_s_3[b].attack_speed", 50.0))
                    a_atk = max(b_atk * 0.5, b_atk * (1.0 + atk1))
                    a_bat = max(0.25, b_bat / max(0.2, 1.0 + aspd1 / 100.0))
                    sec_cast_atk = max(b_atk * 0.5, b_atk * (1.0 + atk2))
                    sec_cast_bat = max(0.25, b_bat / max(0.2, 1.0 + aspd2 / 100.0))
                elif "haruka_s_2[first].atk" in sbb:
                    a_atk = max(b_atk * 0.5, b_atk * (1.0 + float(sbb.get("haruka_s_2[first].atk", 0.0))))
                    sec_cast_atk = max(b_atk * 0.5, b_atk * (1.0 + float(sbb.get("atk", 0.4))))
                elif "초기 상태의 2배" in sdesc:
                    atk1 = float(sbb.get("atk", 0.0))
                    def1 = float(sbb.get("def", 0.0))
                    if atk1 > 0.0:
                        a_atk = max(b_atk * 0.5, b_atk * (1.0 + atk1))
                        sec_cast_atk = max(b_atk * 0.5, b_atk * (1.0 + 2.0 * atk1))
                    if def1 > 0.0:
                        a_def = max(0.0, b_def * (1.0 + def1))
                        sec_cast_def = max(0.0, b_def * (1.0 + 2.0 * def1))
                elif "4초당 배치 코스트 1" in sdesc:
                    inf_dp_ps = 0.25

            # 10) Patch 3: Pramanix Alter S2 Snowfall zone + Cold, Lumen S1 AoE HoT burst, Mlynar S3 bonus True dmg
            if float(sbb.get("talent@s2_magic_scale", 0.0)) > 0.0:
                # Pramanix Alter S2 `active_atk` is 3.8x base_atk, while `talent@s2_magic_scale=0.2` is 0.2 * base_atk/s
                sk_zone_ratio = max(sk_zone_ratio, float(sbb["talent@s2_magic_scale"]) * (b_atk / max(1.0, a_atk)))
            if float(sbb.get("talent@cold", 0.0)) > 0.0:
                sk_cold = max(sk_cold, min(5.0, float(sbb["talent@cold"])))
            if is_pure_heal and float(sbb.get("aura.heal_scale", 0.0)) > 0.0:
                # Lumen S1: direct heal + 5s AoE HoT around target
                eff_active_targets = max(eff_active_targets, 3)
                a_atk = max(a_atk, b_atk * (1.0 + float(sbb["aura.heal_scale"]) * 2.5))
            if is_liberator and "트루 대미지를 받음" in sdesc and float(sbb.get("atk_scale", 0.0)) > 0.0:
                sk_bonus_true_sc = max(sk_bonus_true_sc, min(0.50, float(sbb["atk_scale"])))

            # 11) Patch 4: Power-Strike DP gain (Ines S1), Hoshiguma Alter S2 spinning shield + T1/T2,
            #     Togawa Sakiko S2 infinite Piano/Organ toggle, Wiš'adel Camouflage & S1 aftershock splash
            if is_ps and "배치 코스트" in sdesc and float(sbb.get("cost", 0.0)) > 0.0:
                dp_gen = max(dp_gen, float(sbb["cost"]))
            # Generic on-hit DP during sustained/infinite/ammo skills (Ines S2, Cantabile, Puzzle, etc.)
            if (
                not is_ps
                and (dur > 0.0 or is_inf or is_ammo_sk)
                and ("공격할 때마다" in sdesc or "공격 시" in sdesc)
                and "코스트" in sdesc
                and float(sbb.get("cost", 0.0)) > 0.0
            ):
                sk_dp_on_hit = max(sk_dp_on_hit, float(sbb["cost"]))
                dp_gen = 0.0
            # Generic prefixed skill ASPD (`attack@attack_speed`) & stolen ASPD (`attack@steal_atk_speed`)
            if float(sbb.get("attack@attack_speed", 0.0)) > 0.0 and a_bat >= b_bat - 1e-3:
                atk_aspd_v = float(sbb["attack@attack_speed"])
                if "전환" in sdesc or "또는" in sdesc:
                    atk_aspd_v *= 0.5
                a_bat = max(0.25, a_bat / max(0.2, 1.0 + atk_aspd_v / 100.0))
            st_aspd_v = float(sbb.get("attack@steal_atk_speed") or sbb.get("steal_atk_speed") or 0.0)
            if st_aspd_v > 0.0:
                st_aspd_max = float(
                    sbb.get("attack@steal_atk_speed_max")
                    or sbb.get("steal_atk_speed_max")
                    or (st_aspd_v * 5.0)
                )
                a_bat = max(0.25, a_bat / max(0.2, 1.0 + 0.6 * st_aspd_max / 100.0))
            # Generic skill-active physical/arts dodge (`prob` + "물리 대미지 무효화" / "회피", e.g. Lappland S1)
            if (
                0.0 < float(sbb.get("prob", 0.0)) <= 0.85
                and any(k in sdesc for k in ("물리 대미지 무효화", "물리 회피", "물리 및 마법 회피", "회피"))
                and not any(k in sdesc for k in ("공격 시", "기절", "치명타", "주변 아군", "아군에게", "범위 내 아군"))
            ):
                sk_dodge_prob = max(sk_dodge_prob, float(sbb["prob"]))
                sk_dodge_phys_only = ("물리" in sdesc and "마법" not in sdesc)
            # Generic AoE power-strike splash ("목표 및 주변" / "주변 적에게", e.g. Chongyue S3)
            if is_ps and any(k in sdesc for k in ("목표 및 주변", "대상 및 주변", "주변의 모든 적", "주변 적에게")):
                sk_splash_rad = max(sk_splash_rad, 1.25)
            # Generic cumulative-cast power-strike evolution (`cast_cnt`, e.g. Chongyue S3 after 5 casts)
            if is_ps and float(sbb.get("cast_cnt", 0.0)) >= 2.0 and "누적" in sdesc and "발동 후" in sdesc:
                sk_evolve_cnt = int(round(float(sbb["cast_cnt"])))
            if op.char_id == "char_1044_hsgma2":
                # T1 (`업화` / 아집): undying state up to 200% max HP accumulated damage; T2 (`오니의 자세`) handled generically above
                talent_undying_dur = max(talent_undying_dur, 12.0)
                if float(sbb.get("shield_atk_scale", 0.0)) > 0.0:
                    # S2: 3x 90% cleave + spinning shield ~4x 130% Arts AoE + Sluggish + 15% self-heal
                    a_atk = max(a_atk, b_atk * 1.15)
                    eff_hit_count = max(eff_hit_count, 6)
                    eff_active_targets = max(eff_active_targets, 4)
                    sk_sluggish = max(sk_sluggish, 2.5)
                    sk_cast_heal = max(sk_cast_heal, float(sbb.get("heal_ratio", 0.15)))
            if op.char_id == "char_4182_oblvns" and is_inf and float(sbb.get("attack@atk", 0.0)) > 0.0:
                # Togawa Sakiko S2 Piano/Organ infinite mode: +110% ATK piercing notes
                a_atk = max(a_atk, b_atk * (1.0 + float(sbb["attack@atk"])))
                eff_active_targets = max(eff_active_targets, 3)
            if op.char_id == "char_1035_wisdel":
                # T2 (`레버넌트의 잔천`): spawns Revenant's Shadow on deploy -> Camouflage
                innate_stealth = True
                if lo.skill_slot == 1:
                    # S1: main 115% + 3 aftershocks * 120% + T1 ~38.6% detonation * 160% -> ~537% across 4 hits (~1.34x/hit)
                    a_atk = max(a_atk, b_atk * 1.34)
                    ally_splash_r = max(ally_splash_r, 1.65)
            # Wave g10: Reed Alter S3 (death explosion + burn DoT), Gnosis S3 (+130 ASPD & end shatter), Chongyue T1/T2
            if op.char_id == "char_1020_reed2" and lo.skill_slot == 3:
                _r2_atk_add = float(sbb.get("reed2_skil_3[switch_mode].atk", 0.6) or 0.6)
                a_atk = max(a_atk, b_atk * (1.0 + _r2_atk_add))
                eff_active_targets = max(eff_active_targets, int(round(float(sbb.get("max_target", 2.0) or 2.0))))
                sk_death_explode_scale = float(sbb.get("talent@aoe_scale", 1.4) or 1.4)
                sk_death_explode_rad = float(sbb.get("talent@range_radius", 1.7) or 1.7)
                _r2_dot_sc = float(sbb.get("talent@s3_atk_scale", 0.6) or 0.6)
                sk_enemy_dot_dps = max(sk_enemy_dot_dps, a_atk * _r2_dot_sc)
                sk_enemy_dot_dur = max(sk_enemy_dot_dur, 4.0)
            if op.char_id == "char_206_gnosis" and lo.skill_slot == 3:
                # Fix: atk_scale=6.0 is end-of-skill shatter on Frozen enemies, NOT per-attack multiplier!
                a_atk = b_atk
                _gn_aspd = float(sbb.get("attack_speed", 130.0) or 130.0)
                a_bat = max(0.25, b_bat / max(0.2, 1.0 + _gn_aspd / 100.0))
                eff_active_targets = max(eff_active_targets, int(round(float(sbb.get("max_target", 2.0) or 2.0))))
                sk_end_freeze_shatter = float(sbb.get("atk_scale", 6.0) or 6.0)
            if op.char_id == "char_2024_chyue":
                crit_mult = max(crit_mult, 1.175)  # T1: 25% * 1.7x expected
                if lo.skill_slot == 3:
                    on_sk_kill_sp = max(on_sk_kill_sp, 3.0)  # T2: +3 SP on skill kill
            # Wave g19: high-ROI core skill fixes & ZERO_PARSED_EFFECT blackboard keys
            if sk.skill_id == "skchr_blkkgt_3":
                # Degenbrecher S3: 10 rapid 245% Phys AoE slashes over 3s (6 targets) + instant pull
                dur = 3.0
                a_bat = 0.3
                a_atk = max(a_atk, b_atk * 2.45)
                eff_hit_count = 1
                eff_active_targets = max(eff_active_targets, 6)
                is_ps = False
                shift_instant_cast = True
            elif sk.skill_id == "skchr_shu_3":
                # Shu S3: simultaneous AoE heal + ATK aura + sowed-tile teleport loop stall
                sk_range_ally_heal_r = max(sk_range_ally_heal_r, 0.80)
                sk_range_ally_atk_p = max(sk_range_ally_atk_p, float(sbb.get("e_atk") or 0.25))
                sk_range_slow = max(sk_range_slow, 0.65)
            elif sk.skill_id == "skchr_lemuen_2":
                # Lemuen S2: midpoint of main_atk_scale (1.8) & fin_atk_scale (4.25) = 3.025
                _lm_atk_b = 1.0 + float(sbb.get("atk", 0.7) or 0.7)
                _lm_mid = 0.5 * (float(sbb.get("attack@main_atk_scale", 1.8) or 1.8) + float(sbb.get("attack@fin_atk_scale", 4.25) or 4.25))
                a_atk = max(a_atk, b_atk * _lm_atk_b * _lm_mid)
            elif sk.skill_id == "skchr_oxi_3":
                # Wave g20: Talulah (char_4247_oxi) S3 sweeps 5->13 row fire waves across map (Overload 2.0s, T1 +18% ramp, T2 footprints, Burn burst)
                sk_stops = False
                b_dmg = "ARTS"
                a_dmg = "ARTS"
                is_global_sk_range = True
                a_atk = max(
                    a_atk,
                    round(b_atk * (1.0 + float(sbb.get("atk", 1.4))) * float(sbb.get("heatwave_atk_scale", 2.5)) * 1.18),
                )
                a_bat = max(0.5, float(sbb.get("overload_interval", 2.0)))
                eff_active_targets = max(eff_active_targets, 20)
                ally_splash_r = max(ally_splash_r, float(sbb.get("range_radius", 1.5)))
                sk_bonus_true_sc = max(sk_bonus_true_sc, 0.35)
            elif sk.skill_id == "skchr_oxi_2":
                # Wave g20: Talulah S2 retaliation + 5s stacking buff (up to 5 stacks)
                dur = 5.0
                is_ps = False
                b_dmg = "ARTS"
                a_dmg = "ARTS"
                a_atk = max(a_atk, round(b_atk * 2.5))
                a_def = max(a_def, round(b_def * 2.2))
                sk_dmg_red = max(sk_dmg_red, 0.50)
                eff_active_targets = max(eff_active_targets, 2)
            elif sk.skill_id == "skchr_oxi_1":
                b_dmg = "ARTS"
                a_dmg = "ARTS"
            elif sk.skill_id in ("skchr_makoto_1", "skchr_makoto_2", "skchr_makoto_3"):
                # Wave g20: Makoto Yuki (char_4217_makoto) skills enter 20s <替身> Persona state (T1 +85% ATK/+35% HP/+0.4s BAT/8s sluggish, T2 450% True AoE)
                dur = 20.0
                is_ps = False
                sk_hp_bonus += hp * 0.35
                sk_sluggish = max(sk_sluggish, 8.0)
                _mk_atk_base = b_atk * (1.0 + 0.85)
                _mk_bat_base = b_bat + 0.4
                sk_cast_aoe_scale = max(sk_cast_aoe_scale, 4.5)
                a_dmg = "ARTS"
                if sk.skill_id == "skchr_makoto_1":
                    a_atk = max(a_atk, round(_mk_atk_base * float(sbb.get("attack@atk_scale", 2.8))))
                    a_bat = _mk_bat_base
                    sk_range_ally_heal_r = max(sk_range_ally_heal_r, float(sbb.get("attack@heal_scale", 0.6)))
                elif sk.skill_id == "skchr_makoto_2":
                    a_atk = max(a_atk, round(_mk_atk_base * float(sbb.get("attack@atk_scale", 2.5))))
                    a_bat = _mk_bat_base
                    eff_active_targets = max(eff_active_targets, int(round(float(sbb.get("attack@max_target", 4.0)))))
                    sk_fear = max(sk_fear, float(sbb.get("attack@fear", 1.5)))
                else:
                    a_atk = max(a_atk, round(_mk_atk_base * float(sbb.get("attack@atk_scale", 2.3))))
                    a_bat = max(
                        0.25,
                        _mk_bat_base / max(0.2, 1.0 + float(sbb.get("talent@attack_speed", 60.0)) / 100.0),
                    )
                    eff_active_targets = max(eff_active_targets, int(round(float(sbb.get("attack@max_target", 4.0)))))
                    sk_range_ally_heal_r = max(sk_range_ally_heal_r, float(sbb.get("attack@heal_scale", 0.35)))
                    sk_dodge_prob = max(sk_dodge_prob, float(sbb.get("attack@prob", 0.4)))
            elif sk.skill_id == "skchr_clemnt_2":
                # Wave g20: Clementia (char_4231_clemnt) S2 +100 ASPD, 250% AoE (5 targets), vortex 300%/s Phys DoT
                a_atk = max(a_atk, round(b_atk * float(sbb.get("attack@aoe_atk_scale", 2.5))))
                a_bat = max(0.25, b_bat / max(0.2, 1.0 + float(sbb.get("attack_speed", 100.0)) / 100.0))
                eff_active_targets = max(eff_active_targets, 5)
                ally_splash_r = max(ally_splash_r, 1.25)
                sk_zone_ratio = max(sk_zone_ratio, 0.60)
            elif sk.skill_id == "skchr_clemnt_3":
                # Wave g20: Clementia S3 trigger_time=10 ammo (was parsed as 1), 235% + burst Erosion damage
                ammo_max = max(ammo_max, int(round(float(sbb.get("trigger_time", 10.0)))))
                a_atk = max(
                    a_atk,
                    round(b_atk * (float(sbb.get("attack@atk_scale", 2.35)) + 0.45 * float(sbb.get("s3_atk_scale", 3.0)))),
                )
                eff_active_targets = max(eff_active_targets, 3)
                sk_bonus_true_sc = max(sk_bonus_true_sc, 0.35)
            elif sk.skill_id == "skchr_tocka_2":
                # Wave g20: Tocka (char_4244_tocka) S2 trigger +50 ASPD buff
                dur = float(sbb.get("buff_duration", 15.0))
                is_ps = False
                sk_range_ally_atk_p = max(sk_range_ally_atk_p, 0.25)
                a_bat = max(0.25, b_bat / 1.5)
            if op.char_id == "char_4247_oxi":
                b_dmg = "ARTS"
                if a_dmg == "PHYSICAL":
                    a_dmg = "ARTS"
            elif op.char_id == "char_4231_clemnt":
                dmg_red = max(dmg_red, 0.30)
            if "광역 공격으로 변경" in sdesc:
                ally_splash_r = max(ally_splash_r, 1.0)
                eff_active_targets = max(eff_active_targets, 6)
            if (is_pure_heal or is_hybrid_heal) and float(sbb.get("heal_scale", 0.0) or 0.0) > 1.0:
                a_atk = max(a_atk, b_atk * float(sbb["heal_scale"]))
            if float(sbb.get("chain.max_target", 0.0) or 0.0) > 1.0:
                eff_active_targets = max(eff_active_targets, int(round(float(sbb["chain.max_target"]))))
            if float(sbb.get("talent_scale", 0.0) or 0.0) > 1.0:
                _ts_v = float(sbb["talent_scale"])
                if op.char_id == "char_4179_monstr":
                    a_atk = max(a_atk, b_atk * 1.35)
                    eff_active_targets = max(eff_active_targets, 4)
                elif op.char_id in ("char_308_swire", "char_265_sophia"):
                    sk_range_ally_atk_p = max(sk_range_ally_atk_p, min(0.40, 0.16 * _ts_v / 2.0))
            if float(sbb.get("attack@atk", 0.0) or 0.0) > 0.0:
                a_atk = max(a_atk, b_atk * (1.0 + float(sbb["attack@atk"])))
            if float(sbb.get("attack@def", 0.0) or 0.0) > 0.0:
                a_def = max(a_def, b_def * (1.0 + float(sbb["attack@def"])))
            if float(sbb.get("attack@atk_scale", 0.0) or 0.0) > 1.0:
                a_atk = max(a_atk, b_atk * float(sbb["attack@atk_scale"]))
            if float(sbb.get("s1_atk", 0.0) or 0.0) > 0.0:
                a_atk = max(a_atk, b_atk * (1.0 + float(sbb["s1_atk"])))
            if float(sbb.get("s1_def", 0.0) or 0.0) > 0.0:
                a_def = max(a_def, b_def * (1.0 + float(sbb["s1_def"])))
            if float(sbb.get("peak_performance.atk", 0.0) or 0.0) > 0.0:
                a_atk = max(a_atk, b_atk * (1.0 + float(sbb["peak_performance.atk"])))
            if float(sbb.get("attack@tomimi_s_2.atk_scale", 0.0) or 0.0) > 1.0:
                a_atk = max(a_atk, b_atk * float(sbb["attack@tomimi_s_2.atk_scale"]))
            if float(sbb.get("attack@tomimi_s_2.stun", 0.0) or 0.0) > 0.0:
                sk_stun = max(sk_stun, float(sbb["attack@tomimi_s_2.stun"]))
            if float(sbb.get("attack@atk_to_hp_recovery_ratio", 0.0) or 0.0) > 0.0 and is_bard:
                bard_skill_reg = max(bard_skill_reg, float(sbb["attack@atk_to_hp_recovery_ratio"]))
            _ds_red = float(sbb.get("damage_scale", 0.0) or 0.0)
            if 0.2 <= _ds_red < 1.0:
                sk_dmg_red = max(sk_dmg_red, 1.0 - _ds_red)
            _asu_v = float(sbb.get("atk_scale_up", 0.0) or 0.0)
            if _asu_v > 1.0:
                a_atk = max(a_atk, b_atk * (1.0 + 0.5 * (_asu_v - 1.0)))
            if op.char_id in ("char_137_brownb", "char_110_deepcl", "char_242_otter") and float(sbb.get("prob", 0.0) or 0.0) > 0.0:
                sk_dodge_prob = max(sk_dodge_prob, min(0.75, float(sbb["prob"])))
            if op.char_id == "char_215_mantic" and float(sbb.get("move_speed", 0.0) or 0.0) < 0.0:
                sk_range_slow = max(sk_range_slow, min(0.80, abs(float(sbb["move_speed"]))))
            if float(sbb.get("attack@sluggish", 0.0) or 0.0) > 0.0 or float(sbb.get("sluggish", 0.0) or 0.0) > 0.0:
                _slg_v = max(float(sbb.get("attack@sluggish", 0.0) or 0.0), float(sbb.get("sluggish", 0.0) or 0.0))
                sk_range_slow = max(sk_range_slow, min(0.80, 0.35 if _slg_v > 0.0 else 0.0))
    else:
        shift_mode_val = ""
        shift_force_lv = -99
        shift_instant_cast = False
        shift_on_dep = False
        shift_wall_stun = 0.0
        shift_move_tdmg = 0.0
        shift_move_tdur = 0.0
        shift_weightless = False

    tile_force_b = int(round(float(tbb_cell.get("base_force_level", 1.0)))) if tk == "tile_bigforce" else 0
    shift_race_fb = 0
    for tal_sf in active_talents:
        tbb_sf = tal_sf.blackboard or {}
        if float(tbb_sf.get("skill@delta_force", 0.0)) > 0.0:
            shift_race_fb = max(shift_race_fb, int(round(float(tbb_sf["skill@delta_force"]))))

    blk_delta = (
        0
        if no_skill_forced
        else (
            int(round(float(bb_lv_override["block_cnt"])))
            if (bb_lv_override is not None and "block_cnt" in bb_lv_override)
            else (int(round(f["active_block"])) - int(round(f["inactive_block"])))
        )
    )
    eff_active_blk = (
        0
        if (
            subp == "bearer"
            or (sk is not None and ("저지 가능 수가 0" in (sk.description or "") or "저지 불가" in (sk.description or "")))
        )
        else max(0, eff_base_blk + blk_delta)
    )
    # Liberator authentic rule: 0 block when skill inactive, normal block (2..3) when skill active!
    if is_liberator:
        eff_active_blk = max(2, eff_base_blk, eff_active_blk)
        eff_base_blk = 0
    if sk is not None and sk.skill_id == "skchr_makoto_3":
        eff_active_blk = max(eff_active_blk, 2)

    # Wave g19: authentic 1-star robot on-deploy talents (uses_deploy_limit=False below)
    if op.char_id == "char_285_medic2":
        dep_global_heal = 500.0
    elif op.char_id == "char_376_therex":
        sp_cost = 0.0
        dep_aoe_sc = 4.0
        dep_aoe_hits = 1
        a_dmg = "PHYSICAL"
        dep_fragile_p = 0.30
        dep_fragile_d = 8.0
    elif op.char_id == "char_286_cast3":
        sp_cost = 0.0
        dur = 20.0
        sk_range_ally_atk_p = max(sk_range_ally_atk_p, 0.20)
        sk_range_ally_def_p = max(sk_range_ally_def_p, 0.20)
        is_global_sk_range = True
    elif op.char_id == "char_4093_frston":
        sp_cost = 0.0
        dur = 10.0
        sk_range_ally_def_p = max(sk_range_ally_def_p, 0.20)
    elif op.char_id == "char_4188_confes":
        dp_gen = max(dp_gen, 4.0)

    eff_skill_cells_g19 = (
        frozenset((r_g, c_g) for r_g in range(stage.tiles.rows) for c_g in range(stage.tiles.cols))
        if is_global_sk_range
        else frozenset(hint.skill_range_cells or hint.base_range_cells or ((hint.row, hint.col),))
    )
    if (not is_global_sk_range) and sk is not None and float(sbb.get("ability_range_forward_extend", 0.0) or 0.0) >= 1.0:
        _ext_n = int(round(float(sbb["ability_range_forward_extend"])))
        _ext_dr, _ext_dc = ((0, 1), (1, 0), (0, -1), (-1, 0))[int(hint.direction) % 4]
        _ext_set = set(eff_skill_cells_g19)
        for _er0, _ec0 in list(eff_skill_cells_g19):
            for _step_e in range(1, _ext_n + 1):
                _nr_e = _er0 + _ext_dr * _step_e
                _nc_e = _ec0 + _ext_dc * _step_e
                if 0 <= _nr_e < stage.tiles.rows and 0 <= _nc_e < stage.tiles.cols:
                    _ext_set.add((_nr_e, _nc_e))
        eff_skill_cells_g19 = frozenset(_ext_set)

    return _AllyUnit(
        uid=uid,
        hint=hint,
        label=f"{op.name} S{lo.skill_slot}" if (lo.skill_slot > 0 and not no_skill_forced) else op.name,
        is_token=False,
        uses_deploy_limit=(op.rarity > 1),
        deploy_cost=eff_cost,
        max_hp=hp,
        hp=hp,
        base_atk=b_atk,
        active_atk=a_atk,
        base_def=b_def,
        active_def=a_def,
        res=res,
        base_bat=b_bat,
        active_bat=a_bat,
        base_block=eff_base_blk,
        active_block=eff_active_blk,
        base_targets=eff_base_targets,
        active_targets=eff_active_targets,
        hit_count=eff_hit_count,
        damage_type=b_dmg,
        active_damage_type=a_dmg,
        is_pure_heal=is_pure_heal,
        is_hybrid_heal=is_hybrid_heal,
        is_ranged=(f["is_ranged"] >= 0.5),
        can_deploy_melee=((f["is_ranged"] < 0.5) or (f.get("high_ground_melee", 0.0) >= 0.5)),
        can_deploy_ranged=((f["is_ranged"] >= 0.5) or (f.get("high_ground_melee", 0.0) >= 0.5)),
        ground_only=(f["ground_only_attack"] >= 0.5),
        air_priority=(f["air_priority"] >= 0.5 or f["can_takeoff"] >= 0.5),
        can_stealth_reveal=(
            (f["cap_stealth_reveal"] >= 0.5)
            or any(text_has_stealth_reveal(t.description or "") for t in active_talents)
        ),
        can_silence=can_sil,
        can_shift=(f["cap_shift"] >= 0.5),
        dp_gen_amount=dp_gen,
        self_hps=talent_self_hps,
        respawn_time=eff_respawn,
        taunt=eff_taunt,
        sp_cost=sp_cost,
        init_sp=init_sp,
        duration=dur,
        is_infinite=is_inf,
        is_power_strike=is_ps,
        is_trap=False,
        trap_stock=0,
        base_cells=frozenset(hint.base_range_cells or ((hint.row, hint.col),)),
        skill_cells=eff_skill_cells_g19,
        is_ammo_skill=is_ammo_sk,
        ammo_max=ammo_max,
        dp_on_hit=1.0 if op.sub_profession_id == "agent" else 0.0,
        dp_on_kill=dp_on_kill_val,
        retreat_refund_ratio=retreat_refund_val,
        is_fast_redeploy=(op.sub_profession_id == "executor" or eff_respawn <= 22.0),
        squad_respawn_mult=squad_rsp_mult,
        robot_respawn_mult=robot_rsp_mult,
        no_redeploy_cost_inflation=no_redep_cost_inc,
        token_respawn_delta=tok_rsp_delta,
        is_kaltsit=(op.char_id == "char_003_kalts"),
        is_ling_owner=(op.char_id == "char_2023_ling"),
        is_wandering_medic=(op.sub_profession_id == "wandermedic"),
        sp_type=sp_type,
        cannot_be_healed_by_allies=cannot_be_healed,
        lifesteal_flat_per_hit=lifesteal_flat,
        lifesteal_max_targets=lifesteal_max_t,
        berserk_max_aspd=berserk_max_aspd,
        berserk_min_hp_ratio=berserk_min_hp,
        lord_ranged_penalty=lord_ranged_pen,
        on_kill_aspd_step=on_kill_aspd_step,
        on_kill_aspd_max_stacks=on_kill_aspd_max,
        shield_init_stacks=shield_init,
        shield_max_stacks=shield_max,
        shield_interval=shield_interval,
        shield_break_heal_ratio=shield_break_heal,
        shield_break_sp=shield_break_sp,
        barrier_on_deploy_ratio=barrier_deploy,
        barrier_on_kill_ratio=barrier_kill,
        barrier_max_ratio=barrier_max,
        barrier_thorns_atk_scale=barrier_thorns,
        unblocked_regen_hps=unblocked_regen,
        global_regen_hps=global_regen,
        sp_aura_bonus=sp_aura,
        dmg_reduction=dmg_red,
        race_dmg_reduction=race_dmg_red,
        race_dmg_reduction_tag=race_dmg_tag,
        dodge_prob=dodge_prob,
        talent_res_ignore_flat=res_ignore_flat,
        talent_def_ignore_flat=def_ignore_flat,
        talent_crit_mult=crit_mult,
        talent_undying_duration=talent_undying_dur,
        talent_undying_heal_ratio=talent_undying_heal_r,
        skill_stops_attacking=sk_stops,
        skill_def_shred_flat=sk_def_flat,
        skill_def_shred_pct=sk_def_pct,
        skill_res_shred_flat=sk_res_flat,
        skill_res_shred_pct=sk_res_pct,
        skill_regen_hps=sk_regen_hps,
        skill_cast_heal_ratio=sk_cast_heal,
        skill_cast_barrier_ratio=sk_cast_barrier,
        skill_dmg_reduction=sk_dmg_red,
        skill_undying=sk_undying,
        skill_hp_bonus=sk_hp_bonus,
        skill_hp_drain_hps=sk_hp_drain,
        skill_hp_drain_ramp_sec=sk_hp_drain_ramp,
        skill_zone_dps_ratio=sk_zone_ratio,
        skill_invuln_startup=sk_invuln_start,
        skill_invuln_slow_pct=sk_invuln_slow,
        skill_invuln_wakeup_stun_sec=sk_invuln_wakeup_stun,
        skill_attacks_use_base_cells=sk_attacks_use_base_cells,
        skill_end_self_stun_sec=sk_end_self_stun,
        skill_cast_aoe_atk_scale=sk_cast_aoe_scale,
        skill_cast_aoe_stun_sec=sk_cast_aoe_stun,
        skill_cast_aoe_ground_only=sk_cast_aoe_ground,
        sub_profession_id=subp,
        profession=prof,
        is_liberator=is_liberator,
        liberator_skill_trait_mult=lib_sk_trait_mult,
        liberator_init_charge=lib_init_charge,
        is_phalanx=is_phalanx,
        is_dollkeeper=is_dollkeeper,
        doll_aura_dps_ratio=doll_aura_dps,
        doll_aura_slow_pct=doll_aura_slow,
        is_bard=is_bard,
        bard_passive_regen_ratio=bard_passive_reg,
        bard_skill_regen_ratio=bard_skill_reg,
        bard_insp_atk_ratio=bard_insp_atk,
        bard_insp_def_ratio=bard_insp_def,
        is_merchant=is_merchant,
        merchant_dp_cost=merchant_dp_c,
        is_geek=is_geek,
        is_therapist=is_therapist,
        is_fortress=is_fortress,
        is_chain_caster=is_chain_caster,
        is_chain_medic=is_chain_medic,
        is_mystic_caster=is_mystic_caster,
        mystic_charge_scale=mystic_scale,
        is_funnel_caster=is_funnel_caster,
        is_spreadshooter=is_spreadshooter,
        is_deadeye=is_deadeye,
        is_besieger=is_besieger,
        ally_splash_radius=ally_splash_r,
        basic_sluggish_sec=basic_sluggish,
        skill_sluggish_sec=sk_sluggish,
        basic_cold_sec=basic_cold,
        skill_cold_sec=sk_cold,
        basic_bind_sec=basic_bind,
        first_hit_bind_sec=first_hit_bind,
        first_hit_atk_mult=first_hit_atk_m,
        first_hit_sluggish_sec=first_hit_slug,
        focus_multi_target_on_single=focus_multi_single,
        on_attack_sp=on_atk_sp,
        on_kill_sp=on_kill_sp_v,
        kill_in_range_sp=kill_in_rng_sp,
        heal_hot_atk_ratio=heal_hot_r,
        heal_hot_dur=heal_hot_d,
        heal_hot_max_stacks=heal_hot_max,
        skill_range_ally_elem_ratio=sk_range_ally_elem_r,
        range_ally_elem_dr=range_ally_elem_dr_v,
        skill_stun_sec=sk_stun,
        skill_stun_prob=sk_stun_prob,
        skill_bind_sec=sk_bind,
        skill_levitate_sec=sk_levitate,
        shift_push_dist=shift_push,
        range_res_shred_pct=range_res_shred_p,
        range_def_shred_flat=range_def_shred_f,
        range_slow_pct=range_slow_p,
        skill_range_slow_pct=sk_range_slow,
        talent_fragile_pct=tal_fragile,
        skill_fragile_mult=sk_fragile_mult,
        skill_arts_fragile_pct=sk_arts_fragile,
        talent_def_ignore_pct=def_ignore_pct,
        talent_res_ignore_pct=res_ignore_pct,
        ally_elem_type=ally_elem_type,
        ally_ep_per_hit_ratio=ally_ep_hit_r,
        ally_ep_aura_ratio=ally_ep_aura_r,
        ally_ep_scale=ally_ep_scale,
        skill_ep_scale_mult=sk_ep_scale_m,
        skill_enemy_dot_dps=sk_enemy_dot_dps,
        skill_enemy_dot_dur=sk_enemy_dot_dur,
        talent_enemy_dot_dps=tal_enemy_dot_dps,
        talent_enemy_dot_dur=tal_enemy_dot_dur,
        talent_on_hit_slow_pct=tal_hit_slow_p,
        talent_on_hit_slow_dur=tal_hit_slow_d,
        skill_dp_on_hit=sk_dp_on_hit,
        skill_dodge_prob=sk_dodge_prob,
        skill_dodge_phys_only=sk_dodge_phys_only,
        skill_splash_radius=sk_splash_rad,
        skill_evolve_cast_cnt=sk_evolve_cnt,
        skill_death_explode_scale=sk_death_explode_scale,
        skill_death_explode_radius=sk_death_explode_rad,
        skill_end_freeze_shatter_scale=sk_end_freeze_shatter,
        on_skill_kill_sp=on_sk_kill_sp,
        range_ally_def_flat=range_ally_def_f,
        skill_range_ally_def_pct=sk_range_ally_def_p,
        skill_range_ally_atk_pct=sk_range_ally_atk_p,
        range_ally_res_flat=range_ally_res_f,
        skill_range_ally_res_pct=sk_range_ally_res_p,
        skill_range_ally_arts_dodge=sk_range_ally_arts_d,
        skill_range_ally_heal_ratio=sk_range_ally_heal_r,
        squad_prof_atk_pct=sq_prof_atk_p,
        squad_prof_def_pct=sq_prof_def_p,
        squad_prof_atk_target=sq_prof_atk_tgt,
        squad_prof_sp_aura=sq_prof_sp_a,
        squad_prof_sp_target=sq_prof_sp_tgt,
        squad_init_dp_bonus=sq_init_dp_bon,
        squad_prof_init_sp=sq_prof_init_sp,
        squad_prof_init_sp_target=sq_prof_init_sp_tgt,
        squad_prof_cost_delta=sq_prof_cost_d,
        squad_prof_cost_target=sq_prof_cost_tgt,
        squad_prof_hp_pct=sq_prof_hp_p,
        squad_prof_hp_target=sq_prof_hp_tgt,
        bench_only=bool(getattr(hint, "bench_only", False)),
        next_deploy_cost_delta=next_dep_cost_d,
        deployed_prof_cost_delta=dep_prof_cost_d,
        deployed_prof_cost_target=dep_prof_cost_tgt,
        heal_sp_bonus=heal_sp_b,
        talent_dmg_threshold=tal_dmg_thresh,
        skill_dmg_threshold_mult=sk_dmg_thresh_m,
        talent_reflect_atk_scale=tal_reflect_sc,
        talent_reflect_is_physical=tal_reflect_phys,
        talent_reflect_is_true=tal_reflect_true,
        talent_low_hp_arts_scale=tal_low_hp_arts_sc,
        skill_low_hp_arts_mult=sk_low_hp_arts_m,
        talent_low_hp_enemy_atk_pct=tal_low_hp_enemy_atk_p,
        talent_atk_scale_base=tal_atk_sc_base,
        talent_atk_scale_crowd=tal_atk_sc_crowd,
        talent_atk_scale_crowd_cnt=tal_atk_sc_crowd_cnt,
        merchant_cc_negate_dp=merch_cc_negate_dp,
        merchant_cc_counter_stun=merch_cc_counter_stun,
        skill_reflect_atk_scale=sk_reflect_sc,
        skill_reflect_is_physical=sk_reflect_phys,
        skill_reflect_uses_def=sk_reflect_def,
        second_cast_infinite=sec_cast_inf,
        second_cast_atk=sec_cast_atk,
        second_cast_def=sec_cast_def,
        second_cast_bat=sec_cast_bat,
        infinite_dp_per_sec=inf_dp_ps,
        heal_barrier_atk_scale=heal_bar_sc,
        heal_counter_atk_scale=heal_cnt_sc,
        heal_counter_targets=heal_cnt_tgts,
        heal_counter_radius=heal_cnt_rad,
        ammo_per_attack=ammo_per_atk,
        ammo_only_on_status_heal=ammo_only_status,
        spreadshooter_full_range_skill=spread_full_rng,
        skill_fragile_pct=sk_fragile_pct,
        passive_zone_dps_ratio=passive_zone_dps_r,
        skill_bonus_true_atk_scale=sk_bonus_true_sc,
        talent_revive_once=tal_revive_once,
        talent_revive_hp_mult=tal_revive_hp_m,
        talent_revive_aspd=tal_revive_aspd,
        talent_revive_def_pct=tal_revive_def_p,
        talent_revive_freeze_sec=tal_revive_freeze,
        talent_on_damaged_cold_sec=tal_on_dmg_cold,
        periodic_sp_gain=per_sp_gain,
        periodic_sp_interval=per_sp_int,
        time_stack_interval=t_stk_int,
        time_stack_max=t_stk_max,
        time_stack_atk_pct=t_stk_atk,
        time_stack_def_pct=t_stk_def,
        innate_stealth=innate_stealth,
        skill_stealth=sk_stealth,
        on_deploy_aoe_atk_scale=dep_aoe_sc,
        on_deploy_aoe_hits=dep_aoe_hits,
        on_deploy_global_heal=dep_global_heal,
        on_deploy_fragile_pct=dep_fragile_p,
        on_deploy_fragile_dur=dep_fragile_d,
        on_deploy_stun_sec=dep_stun,
        on_deploy_res_shred_pct=dep_res_shred,
        on_deploy_barrier_ratio=dep_barrier_r,
        on_deploy_def_pct=dep_def_p,
        on_deploy_buff_dur=dep_buff_dur,
        free_first_deploy=free_first_dep,
        tile_def_mult=tile_def_m,
        tile_regen_hps=tile_regen,
        tile_hazard_dps=tile_haz,
        tile_air_atk_mult=tile_air_m,
        tile_camouflage=tile_camo,
        original_rc=(hint.row, hint.col),
        skill_type=eff_skill_type,
        max_charges=eff_max_charges,
        is_incantation_medic=is_incantation_medic,
        is_abjurer=is_abjurer,
        is_duelist=is_duelist,
        is_hunter=is_hunter,
        is_loopshooter=is_loopshooter,
        is_crusher=is_crusher,
        is_primal_melee=is_primal_melee,
        is_skywalker=is_skywalker,
        is_soulcaster=is_soulcaster,
        is_alchemist=is_alchemist,
        is_craftsman=is_craftsman,
        skill_sleep_sec=sk_sleep,
        skill_fear_sec=sk_fear,
        tile_volcano_dmg=tile_volc_dmg,
        tile_volcano_cd=tile_volc_cd,
        tile_volcano_timer=tile_volc_cd * 0.5 if tile_volc_cd > 0.0 else 0.0,
        tile_aspd_bonus=tile_aspd_b,
        tile_atk_mult=tile_atk_m,
        tile_regen_pct_per_sec=tile_regen_pct,
        frontswing_sec=frontswing_s,
        shift_mode=shift_mode_val,
        shift_force_level=shift_force_lv,
        shift_on_cast_instant=shift_instant_cast,
        shift_on_deploy=shift_on_dep,
        on_damaged_heal_flat=on_dmg_heal_f,
        on_damaged_heal_low_hp_flat=on_dmg_heal_low_f,
        on_damaged_heal_low_hp_ratio=on_dmg_heal_low_r,
        skill_on_damaged_heal_mult=sk_on_dmg_heal_mult,
        on_kill_hp_flat=on_kill_hp_f,
        on_kill_atk_flat=on_kill_atk_f,
        on_kill_stat_max_stacks=on_kill_stat_max,
        on_kill_abyssal_share=on_kill_abyssal_sh,
        is_abyssal_hunter=is_abyssal_h,
        abyssal_aura_regen_pct=abyssal_aura_regen_p,
        abyssal_aura_dmg_red=abyssal_aura_dmg_r,
        skill_lifesteal_ratio=sk_lifesteal_r,
        is_anchor_dash_skill=is_anchor_dash_sk,
        anchor_impact_atk_scale=anchor_imp_scale,
        anchor_impact_stun_sec=anchor_imp_stun,
        anchor_impact_radius=anchor_imp_rad,
        anchor_origin_hint=hint if is_anchor_dash_sk else None,
        auto_spawn_spec=resolve_auto_spawn_token_spec(lo),
        shift_wall_stun_sec=shift_wall_stun,
        shift_move_true_dmg_per_tile=shift_move_tdmg,
        shift_move_true_dmg_dur=shift_move_tdur,
        shift_global_weightless=shift_weightless,
        tile_force_bonus=tile_force_b,
        shift_race_force_bonus=shift_race_fb,
        is_global_skill_range=is_global_sk_range,
        skill_splash_scale=sk_splash_scale,
        skill_taunt_delta=sk_taunt_delta,
        skill_ignore_dodge=sk_ignore_dodge,
        shift_push_other_in_range=shift_push_other,
    )


def _relocate_ally_to_hint(a: _AllyUnit, new_hint: TilePlacementHint, stage: StageProfile) -> None:
    """Re-target a retreated/redeploying operator onto a new tile/direction & refresh exact tile blackboard effects."""
    grid = stage.tile_grid
    cell = grid[new_hint.row][new_hint.col]
    tk = cell.tile_key
    tbb = cell.blackboard or {}
    a.hint = new_hint
    a.base_cells = frozenset(new_hint.base_range_cells or ((new_hint.row, new_hint.col),))
    a.skill_cells = (
        frozenset((r_g, c_g) for r_g in range(stage.tiles.rows) for c_g in range(stage.tiles.cols))
        if a.is_global_skill_range
        else frozenset(new_hint.skill_range_cells or new_hint.base_range_cells or ((new_hint.row, new_hint.col),))
    )
    if tk == "tile_defup":
        a.tile_def_mult = 1.0 + float(tbb.get("def", 0.25))
    elif tk in ("tile_corrosion", "tile_corrosion_2", "tile_defbreak"):
        corr_v = abs(float(tbb.get("def", 0.25)))
        a.tile_def_mult = max(0.20, 1.0 - corr_v) if corr_v <= 1.0 else max(0.20, 1.0 - corr_v / max(100.0, a.base_def))
    else:
        a.tile_def_mult = 1.0
    if tk == "tile_healing":
        hv = float(tbb.get("value", 0.0))
        a.tile_regen_hps = (a.max_hp * hv) if (0.0 < hv <= 0.50) else (hv if hv > 1.0 else max(45.0, a.max_hp * 0.03))
    else:
        a.tile_regen_hps = 0.0
    a.tile_volcano_dmg = 0.0
    a.tile_volcano_cd = 0.0
    a.tile_volcano_timer = 0.0
    if tk in ("tile_volcano", "tile_volspread"):
        a.tile_volcano_dmg = float(tbb.get("damage", 800.0))
        cd_lo = float(tbb.get("cd_min", tbb.get("interval", 8.0)))
        cd_hi = float(tbb.get("cd_max", cd_lo))
        a.tile_volcano_cd = max(2.0, 0.5 * (cd_lo + cd_hi))
        a.tile_volcano_timer = a.tile_volcano_cd * 0.5
        a.tile_hazard_dps = 0.0
    elif tk == "tile_infection":
        _inf_dmg = float(tbb.get("damage", 0.0))
        a.tile_hazard_dps = min(80.0, _inf_dmg) if _inf_dmg > 0.0 else 35.0
    elif tk == "tile_poison":
        dmg_bb = float(tbb.get("damage", 0.0))
        int_bb = max(0.1, float(tbb.get("interval", 1.0)))
        a.tile_hazard_dps = (dmg_bb / int_bb) if dmg_bb > 0.0 else 30.0
    else:
        dmg_bb = float(tbb.get("damage", 0.0))
        int_bb = max(0.1, float(tbb.get("interval", 1.0)))
        a.tile_hazard_dps = (dmg_bb / int_bb) if dmg_bb > 0.0 else 0.0
    a.tile_air_atk_mult = float(tbb.get("atk_scale", 1.20)) if tk == "tile_gazebo" else 1.0
    a.tile_aspd_bonus = (
        float(tbb.get("attack_speed", 30.0))
        if tk == "tile_gazebo"
        else (
            float(tbb.get("attack_speed", 0.0))
            if tk == "tile_infection"
            else (-abs(float(tbb.get("attack_speed", 30.0))) if tk in ("tile_deepwater", "tile_deepsea") else 0.0)
        )
    )
    a.tile_atk_mult = (
        1.0 + max(0.0, float(tbb.get("atk", 0.0)))
        if tk == "tile_infection"
        else 1.0
    )
    a.tile_force_bonus = int(round(float(tbb.get("base_force_level", 1.0)))) if tk == "tile_bigforce" else 0
    a.tile_camouflage = tk in CAMOUFLAGE_TILE_KEYS


# ------------------------------------------------------------------ Deploy Ordering & Core Simulator
def _estimate_unit_wave_windows(
    allies: Sequence[_AllyUnit],
    schedule: StageBattleSchedule,
) -> tuple[dict[int, float], dict[int, float]]:
    """Estimate earliest enemy arrival & latest enemy presence time inside each ally's coverage."""
    first_t: dict[int, float] = {a.uid: 9999.0 for a in allies}
    last_t: dict[int, float] = {a.uid: 0.0 for a in allies}
    if not schedule.spawns:
        return first_t, last_t

    # Map each route_index -> earliest/latest spawn times and average real move speed
    rt_first_sp: dict[int, float] = {}
    rt_last_sp: dict[int, float] = {}
    rt_spd_sum: dict[int, float] = {}
    rt_spd_cnt: dict[int, int] = {}
    for sp in schedule.spawns:
        r_idx = sp.route_index
        if r_idx not in rt_first_sp or sp.spawn_time < rt_first_sp[r_idx]:
            rt_first_sp[r_idx] = sp.spawn_time
        if r_idx not in rt_last_sp or sp.spawn_time > rt_last_sp[r_idx]:
            rt_last_sp[r_idx] = sp.spawn_time
        rt_spd_sum[r_idx] = rt_spd_sum.get(r_idx, 0.0) + max(0.15, float(sp.enemy.move_speed) * 0.5)
        rt_spd_cnt[r_idx] = rt_spd_cnt.get(r_idx, 0) + 1

    # Precompute route cell arrival offsets (seconds after spawn) per route_index
    route_cell_times: dict[int, list[tuple[int, int, float]]] = {}
    for r_idx, rt in schedule.routes.items():
        avg_spd = rt_spd_sum.get(r_idx, 0.45) / max(1, rt_spd_cnt.get(r_idx, 1))
        pts: list[tuple[int, int, float]] = []
        elapsed = 0.0
        for i, stp in enumerate(rt.steps):
            if i > 0:
                prev = rt.steps[i - 1]
                if not stp.teleport_jump:
                    elapsed += math.hypot(stp.col - prev.col, stp.row - prev.row) / avg_spd
            pts.append((int(round(stp.row)), int(round(stp.col)), elapsed))
            elapsed += stp.wait_sec
        route_cell_times[r_idx] = pts

    for a in allies:
        cov = a.base_cells | a.skill_cells | {(a.hint.row, a.hint.col)}
        for r_idx, pts in route_cell_times.items():
            if r_idx not in rt_first_sp:
                continue
            sp0 = rt_first_sp[r_idx]
            sp1 = rt_last_sp[r_idx]
            for pr, pc, off in pts:
                if (pr, pc) in cov:
                    t0 = sp0 + off
                    t1 = sp1 + off + 8.0
                    if t0 < first_t[a.uid]:
                        first_t[a.uid] = t0
                    if t1 > last_t[a.uid]:
                        last_t[a.uid] = t1

    # Pure healers inherit the earliest/latest combat window of allies they actually cover
    for a in allies:
        if not a.is_pure_heal:
            continue
        h_cov = a.base_cells | a.skill_cells
        cov_firsts = [
            first_t[al.uid]
            for al in allies
            if al.uid != a.uid and (not al.is_trap) and (al.hint.row, al.hint.col) in h_cov and first_t[al.uid] < 9000.0
        ]
        cov_lasts = [
            last_t[al.uid]
            for al in allies
            if al.uid != a.uid and (not al.is_trap) and (al.hint.row, al.hint.col) in h_cov and last_t[al.uid] > 0.0
        ]
        if cov_firsts:
            first_t[a.uid] = min(cov_firsts)
        if cov_lasts:
            last_t[a.uid] = max(cov_lasts)
    return first_t, last_t


def _auto_deploy_sort_key(
    u: _AllyUnit,
    *,
    first_arrival: dict[int, float],
    has_ranged_threat: bool,
    earliest_arrival: float = 0.0,
) -> tuple[int, int, float, float]:
    """Compute tactical auto-deploy order (temporal lane phase -> wave urgency -> ranged aggro)."""
    arr = first_arrival.get(u.uid, 9999.0)
    # Temporally separated late lanes (e.g., Phase-2 lane starting 16s+ after Phase-1) deploy AFTER early-lane ops,
    # except pure DP-generating vanguards (Pioneer/Flagbearer) which always start early!
    is_late_lane = (arr < 9000.0) and (earliest_arrival < 9000.0) and (arr >= earliest_arrival + 16.0)
    wave_phase = 1 if (is_late_lane and u.dp_gen_amount <= 0.0) else 0

    if u.is_token:
        if u.deploy_cost <= 0.1 and not u.is_trap:
            return (wave_phase, 0, arr, 0.0)
        if not u.is_ranged and not u.is_trap and u.base_block >= 1:
            return (wave_phase, 1, arr, u.deploy_cost)
        if not u.is_trap:
            return (wave_phase, 2, arr, u.deploy_cost)
        return (wave_phase, 4, arr, u.deploy_cost)

    if u.hint.role_tag == "뱅가드":
        return (wave_phase, 0, arr, u.deploy_cost)

    if has_ranged_threat:
        # Authentic Arknights ranged-aggro order:
        # urgent early blocker (<22s) -> ranged DPS -> main tank (deployed LATER to absorb ranged hits!) -> healer -> 0-block burst
        if not u.is_ranged and u.base_block >= 1 and arr <= 22.0:
            return (wave_phase, 1, arr, u.deploy_cost)
        if u.hint.role_tag in ("대공/원딜", "원거리/마딜"):
            return (wave_phase, 2, arr, u.deploy_cost)
        if not u.is_ranged and u.base_block >= 2:
            return (wave_phase, 3, arr, u.deploy_cost)
        if not u.is_ranged and u.base_block >= 1:
            return (wave_phase, 3, arr + 5.0, u.deploy_cost)
        if u.is_pure_heal:
            return (wave_phase, 4, arr, u.deploy_cost)
        return (wave_phase, 5, arr, u.deploy_cost)

    if not u.is_ranged and u.base_block >= 2:
        return (wave_phase, 1, arr, u.deploy_cost)
    if not u.is_ranged and u.base_block >= 1:
        return (wave_phase, 2, arr, u.deploy_cost)
    if u.hint.role_tag in ("대공/원딜", "원거리/마딜"):
        return (wave_phase, 2, arr, u.deploy_cost)
    if u.is_pure_heal:
        return (wave_phase, 3, arr, u.deploy_cost)
    return (wave_phase, 4, arr, u.deploy_cost)


def compute_default_deploy_order(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
) -> list[TilePlacementHint]:
    """Order `placements` into the recommended tactical deployment sequence for UI & simulation."""
    if not placements:
        return []
    if level_json is None and stage_repo is not None:
        level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
    schedule = extract_battle_schedule(stage, level_json)
    allies = [_build_ally_unit(i, h, stage, roster) for i, h in enumerate(placements)]
    first_arr, _ = _estimate_unit_wave_windows(allies, schedule)
    valid_arrs = [v for v in first_arr.values() if v < 9000.0]
    earliest_arr = min(valid_arrs) if valid_arrs else 0.0
    has_ranged_threat = (float(stage.enemies.ranged_enemy_count) / max(1, int(stage.enemies.total_enemies))) >= 0.12
    op_allies = [u for u in allies if not u.is_token]
    tok_allies = [u for u in allies if u.is_token]
    ordered_ops = sorted(
        op_allies,
        key=lambda u: _auto_deploy_sort_key(
            u, first_arrival=first_arr, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
        ),
    )
    ordered_toks = sorted(
        tok_allies,
        key=lambda u: _auto_deploy_sort_key(
            u, first_arrival=first_arr, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
        ),
    )
    # Strictly place each summon/trap AFTER its owning operator (never before owner, and never orphan!)
    stage_card_ids = (
        "trap_012_mine",
        "trap_018_bomb",
        "trap_145_edd",
        "trap_001_crate",
        "trap_060_bouncy",
        "trap_081_turngear",
        "trap_119_rdrepair",
        "trap_046_oxygen",
        "trap_267_xdmac1",
        "trap_268_xdmac2",
        "trap_269_xdmac3",
        "trap_186_cnvfwks",
    )
    result: list[TilePlacementHint] = []
    used_tok_uids: set[int] = set()
    for op_u in ordered_ops:
        result.append(op_u.hint)
        op_rc = (op_u.hint.row, op_u.hint.col)
        op_cid = op_u.hint.loadout.operator.char_id
        for tu in ordered_toks:
            if tu.uid in used_tok_uids:
                continue
            if tu.hint.loadout.operator.char_id in stage_card_ids:
                continue
            if tu.hint.loadout.operator.char_id == op_cid:
                used_tok_uids.add(tu.uid)
                if tu.hint.owner_rc != op_rc:
                    result.append(
                        TilePlacementHint(
                            row=tu.hint.row,
                            col=tu.hint.col,
                            direction=tu.hint.direction,
                            loadout=tu.hint.loadout,
                            role_tag=tu.hint.role_tag,
                            reason=tu.hint.reason,
                            base_range_cells=tu.hint.base_range_cells,
                            skill_range_cells=tu.hint.skill_range_cells,
                            base_range_id=tu.hint.base_range_id,
                            skill_range_label=tu.hint.skill_range_label,
                            is_token=True,
                            token_name=tu.hint.token_name,
                            token_index=tu.hint.token_index,
                            token_total=tu.hint.token_total,
                            uses_deploy_limit=tu.hint.uses_deploy_limit,
                            owner_rc=op_rc,
                            pre_deployed=tu.hint.pre_deployed,
                        )
                    )
                else:
                    result.append(tu.hint)
    for tu in ordered_toks:
        if tu.uid not in used_tok_uids and tu.hint.loadout.operator.char_id in stage_card_ids:
            result.append(tu.hint)
    return result


def build_predefined_roster(stage: StageProfile) -> UserRoster | None:
    """Construct an exact `UserRoster` reflecting fixed `(phase, level, favor_percent, skill_level, potential, module)`."""
    if not stage.predefined_units:
        return None
    # Include ALL predefined units (even `hidden=True` scripted unlocks like TR-5 Durin / 1-11 Adnachiel)
    # so no predefined unit ever silently falls back to E2 Lv90 MAX! Prefer non-hidden if duplicate char_id.
    entries: dict[str, RosterEntry] = {}
    entry_hidden: dict[str, bool] = {}
    for pu in stage.predefined_units:
        prev = entries.get(pu.char_id)
        prev_hid = entry_hidden.get(pu.char_id, True)
        should_set = (
            prev is None
            or (prev_hid and not pu.hidden)
            or (prev_hid == pu.hidden and (pu.phase, pu.level) > (prev.phase, prev.level))
        )
        if should_set:
            entries[pu.char_id] = RosterEntry(
                char_id=pu.char_id,
                owned=True,
                phase=pu.phase,
                level=pu.level,
                favor_percent=pu.favor_percent,
                skill_level=pu.main_skill_lvl,
                potential_rank=pu.potential_rank,
                equip_id=pu.equip_id,
                equip_level=pu.equip_level,
                skill_slot_override=pu.skill_slot,
            )
            entry_hidden[pu.char_id] = pu.hidden
    return UserRoster(restrict_to_owned=bool(stage.is_predefined), entries=entries) if entries else None


def apply_predefined_roster_overlay(
    stage: StageProfile,
    roster: UserRoster | None = None,
) -> UserRoster | None:
    """Enforce exact fixed stage specs on predefined stages & overlay pre-deployed story guests on normal stages."""
    if not stage.predefined_units:
        return roster
    pre_r = build_predefined_roster(stage)
    if pre_r is None:
        return roster
    # On official fixed-squad stages, fixed specs ALWAYS override any caller/user roster!
    if stage.is_predefined:
        return pre_r
    # On normal stages with pre-deployed story guest units (e.g. 14-20 Logos), overlay fixed specs on user roster
    base = roster or UserRoster()
    merged = dict(base.entries)
    merged.update(pre_r.entries)
    return base.model_copy(update={"entries": merged})


def simulate_stage_battle(
    stage: StageProfile,
    placements: Sequence[TilePlacementHint],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    challenge_mode: bool = False,
    respect_input_order: bool = False,
    retreat_policies: dict[tuple[int, int], str] | None = None,
    skill_timings: dict[tuple[int, int], str] | None = None,
    redeploy_targets: dict[tuple[int, int], TilePlacementHint] | None = None,
    redeploy_specs: dict[tuple[int, int], dict[str, Any]] | None = None,
    mine_timings: dict[tuple[int, int], tuple[float, int]] | None = None,
    pre_deployed_rcs: set[tuple[int, int]] | None = None,
    dt: float = 0.20,
    snapshot_interval: float = 0.60,
    _schedule: StageBattleSchedule | None = None,
    use_native: bool | None = None,
) -> BattleSimResult:
    """Run a tactical battle simulation using the Rust `stonefish_sim` kernel by default (Python fallback if unavailable)."""
    # An empty mapping carries no redeploy instruction, so treat it exactly like None
    # (otherwise every optimizer eval would silently pay the ~10-50x slower Python path).
    if use_native is not False and not redeploy_targets:
        from src.sim.native_bridge import is_native_sim_available, simulate_stage_battle_native

        if is_native_sim_available():
            return simulate_stage_battle_native(
                stage,
                placements,
                level_json=level_json,
                stage_repo=stage_repo,
                roster=roster,
                challenge_mode=challenge_mode,
                respect_input_order=respect_input_order,
                retreat_policies=retreat_policies,
                skill_timings=skill_timings,
                redeploy_specs=redeploy_specs,
                mine_timings=mine_timings,
                pre_deployed_rcs=pre_deployed_rcs,
                dt=dt,
                snapshot_interval=snapshot_interval,
                record_events=True,
                _schedule=_schedule,
            )

    if _schedule is not None:
        schedule = _schedule
    else:
        if level_json is None and stage_repo is not None:
            level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
        schedule = extract_battle_schedule(stage, level_json, challenge_mode=challenge_mode)

    from src.sim.danger_zone import compute_stage_danger_map, score_enemy_threat_weight

    danger_map = compute_stage_danger_map(stage, level_json)
    _enemy_threat_cache: dict[str, float] = {
        en.enemy_id: score_enemy_threat_weight(en) for en in stage.enemies.entries
    }
    _stage_ref_threat = max(3.2, max(_enemy_threat_cache.values(), default=2.0) * 1.35)
    _stage_rows = stage.tiles.rows
    _stage_cols = stage.tiles.cols

    # Always enforce exact fixed stage specs on predefined stages (and overlay story guests on normal stages)!
    roster = apply_predefined_roster_overlay(stage, roster)

    runes = (
        _parse_stage_runes(level_json, challenge_mode=challenge_mode, map_rows=stage.tiles.rows)
        if (_schedule is not None and level_json is not None and schedule.runes == StageRuneModifiers())
        else schedule.runes
    )
    scheduled_spawns_count = len(schedule.spawns)
    total_enemies = sum(1 for sp in schedule.spawns if not sp.enemy.not_count_in_total)
    max_lp = max(1, int(runes.global_lifepoint if runes.global_lifepoint is not None else stage.max_life_point))
    life_points = max_lp
    dp = max(0.0, float(stage.initial_cost) + float(runes.global_initial_cost_add))
    max_dp = float(
        runes.dynamic_max_cost_init
        if (runes.dynamic_max_cost_ceil > runes.dynamic_max_cost_init > 0.0)
        else (runes.global_max_cost if runes.global_max_cost is not None else stage.max_cost)
    )
    dp_rate = (
        0.0
        if runes.disable_natural_dp
        else (1.0 / max(0.1, float(stage.cost_increase_time))) * max(0.1, float(runes.cost_recovery_mul))
    )
    char_limit = max(1, int(stage.character_limit) + int(runes.global_placable_delta))

    # Initialize battlefield gimmick devices (`predefines.tokenInsts`: Altar, Ballista, Mine, Gramophone, Blizzard, Electric, Crate)
    battle_devices: list[_BattleDevice] = []
    stage_card_stock: dict[str, int] = {}
    _blizzard_idx = 0
    for pdev in stage.predefined_devices:
        if pdev.is_card:
            if not pdev.hidden and pdev.initial_cnt > 0:
                stage_card_stock[pdev.device_id] = stage_card_stock.get(pdev.device_id, 0) + int(pdev.initial_cnt)
            continue
        if pdev.row < 0 or pdev.col < 0:
            continue
        if pdev.device_id == "trap_024_npcsld":
            if allies and (not pdev.hidden) and pdev.row >= 0 and pdev.col >= 0:
                _sh_u = _build_shieldguard_ally(len(allies), pdev, rows, cols, allies[0].hint.loadout)
                allies.append(_sh_u)
                deploy_queue.append(_sh_u)
            continue
        dev_key = pdev.alias or pdev.device_id
        has_unlock = dev_key in schedule.predef_unlock_times
        unl_t = float(schedule.predef_unlock_times.get(dev_key, 0.0))
        uw_pair = schedule.predef_unlock_wave.get(dev_key)
        bb_d = pdev.blackboard or {}
        dev_dur = 0.0
        dev_val = float(bb_d.get("value", 0.0) or 0.0)
        if pdev.device_id == "trap_050_blizzard":
            init_cd = 0.5
            dev_dur = float(bb_d.get("duration", 25.0) or 25.0)
        elif pdev.device_id == "trap_011_ore":
            init_cd = 7.0
        elif pdev.device_id == "trap_007_ballis":
            init_cd = 3.0
        elif pdev.device_id == "trap_019_electric":
            init_cd = 5.0
        elif pdev.device_id == "trap_010_frosts":
            init_cd = 15.0
        elif pdev.device_id == "trap_134_condtr":
            init_cd = 10.0
        elif pdev.device_id == "trap_042_tidectrl":
            dev_val = float(
                bb_d.get("sea_drown[enemy].damage")
                or (100.0 if (pdev.level >= 2 or float(bb_d.get("sea_drown[ally].value", 0.0) or 0.0) >= 60.0) else 40.0)
            )
            raw_dur = bb_d.get("duration")
            if raw_dur is not None and float(raw_dur) > 0.0:
                dev_dur = float(raw_dur)
            elif not pdev.hidden:
                dev_dur = 0.0
            else:
                dev_dur = 20.0
            init_cd = dev_dur
        elif pdev.device_id == "trap_212_cjbtow":
            init_cd = 25.0
            dev_dur = float(bb_d.get("duration", 10.0) or 10.0)
        elif pdev.device_id == "trap_038_dsbell":
            init_cd = 3.0
            dev_dur = float(bb_d.get("duration", 10.0) or 10.0)
        elif pdev.device_id == "trap_196_cnnon":
            init_cd = 16.0
            dev_dur = float(bb_d.get("duration", 10.0) or 10.0)
        elif pdev.device_id in ("trap_155_aegiret", "trap_124_eradio", "trap_160_lrlgun"):
            init_cd = 0.0
            dev_dur = 0.0
        elif pdev.device_id == "trap_023_ore_friend":
            init_cd = 15.0
            dev_dur = float(bb_d.get("duration", 10.0) or 10.0)
        elif pdev.device_id == "trap_022_frosts_friend":
            init_cd = 15.0
            dev_dur = float(bb_d.get("duration", 10.0) or 10.0)
        elif pdev.device_id == "trap_127_bldore":
            init_cd = 15.0
            dev_dur = float(bb_d.get("duration", 10.0) or 10.0)
        else:
            init_cd = 0.0
            dev_dur = float(bb_d.get("duration", 10.0) or 10.0)
        init_charge = (
            (60.0 if pdev.level >= 3 else (40.0 if pdev.level == 2 else 0.0))
            if pdev.device_id == "trap_058_gunctrl"
            else 0.0
        )
        dev_max_hp = (
            5000.0
            if pdev.device_id == "trap_043_dupilr"
            else (
                8000.0
                if pdev.device_id == "trap_111_wdfarm"
                else (
                    4500.0
                    if pdev.device_id == "trap_032_mound"
                    else (10000.0 if pdev.device_id == "trap_279_pirene" else 0.0)
                )
            )
        )
        dev_init_hp = dev_max_hp
        if pdev.device_id == "trap_279_pirene":
            _hp_r_f = float(bb_d.get("hp_ratio", 0.5) if bb_d.get("hp_ratio") is not None else 0.5)
            dev_init_hp = max(0.0, min(dev_max_hp, dev_max_hp * _hp_r_f))
        dev_def = 100.0 if pdev.device_id == "trap_111_wdfarm" else (200.0 if pdev.device_id == "trap_032_mound" else 0.0)
        _uw_imm = (uw_pair is not None and uw_pair[0] == 0 and uw_pair[1] <= 0.0)
        is_dev_active = (
            runes.predef_enable_overrides[pdev.alias]
            if (pdev.alias and pdev.alias in runes.predef_enable_overrides)
            else ((not pdev.hidden) or _uw_imm or (has_unlock and uw_pair is None and unl_t <= 0.0))
        )
        _unl_w_idx = -1
        _unl_w_rel = 0.0
        _unl_at = 0.0
        if pdev.hidden and not is_dev_active:
            if uw_pair is not None:
                _unl_w_idx, _unl_w_rel = int(uw_pair[0]), float(uw_pair[1])
                _unl_at = unl_t
            elif has_unlock and unl_t > 0.0:
                _unl_at = unl_t
        battle_devices.append(
            _BattleDevice(
                device_id=pdev.device_id,
                alias=pdev.alias,
                row=pdev.row,
                col=pdev.col,
                direction=pdev.direction,
                level=pdev.level,
                active=is_dev_active,
                unlock_at_sec=_unl_at,
                unlock_wave_idx=_unl_w_idx,
                unlock_rel_sec=_unl_w_rel,
                cd_left=init_cd,
                charge=init_charge,
                hp=dev_init_hp,
                max_hp=dev_max_hp,
                defense=dev_def,
                duration=dev_dur,
                duration_left=dev_dur,
                value=dev_val,
                blackboard=dict(bb_d),
            )
        )
    pending_card_devices: list[tuple[str, int, int, int, int, float]] = []  # (device_id, row, col, dir, cost, arm_sec)
    pending_instant_devices: list[_BattleDevice] = []
    triggered_branches: set[str] = set()
    pending_branch_spawns: list[tuple[float, SimSpawnEvent]] = []

    # Child spawn pool (with stage runes applied!) for authentic death-split & periodic summon skills
    spawn_pool_runed: dict[str, StageEnemyEntry] = {
        eid: _apply_runes_to_enemy_spec(ent, runes)
        for eid, ent in (stage.enemies.spawn_pool or {}).items()
    }
    for ent in stage.enemies.entries:
        if ent.enemy_id not in spawn_pool_runed:
            spawn_pool_runed[ent.enemy_id] = _apply_runes_to_enemy_spec(ent, runes)

    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    hole_set = {
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].tile_key == "tile_hole"
    }
    legal_melee_tiles: list[tuple[int, int]] = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].buildable_type in ("MELEE", "ALL") and (r, c) not in runes.forbid_locations
    ]
    legal_ranged_tiles: list[tuple[int, int]] = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if grid[r][c].buildable_type in ("RANGED", "ALL") and (r, c) not in runes.forbid_locations
    ]
    legal_flex_tiles: list[tuple[int, int]] = list(dict.fromkeys([*legal_melee_tiles, *legal_ranged_tiles]))

    # Build ally entities & strictly link every summon/trap to its owning operator
    allies: list[_AllyUnit] = []
    owner_uid_by_rc: dict[tuple[int, int], int] = {}
    owner_uid_by_char: dict[str, int] = {}
    pol_map = retreat_policies or {}
    sk_timing_map = skill_timings or {}
    redep_map = redeploy_targets or {}
    for hint in placements:
        h_cid = hint.loadout.operator.char_id
        if h_cid in (
            "trap_012_mine",
            "trap_018_bomb",
            "trap_145_edd",
            "trap_001_crate",
            "trap_060_bouncy",
            "trap_081_turngear",
            "trap_119_rdrepair",
            "trap_046_oxygen",
            "trap_049_candle",
            "trap_040_canoe",
            "trap_026_inverter",
            "trap_267_xdmac1",
            "trap_268_xdmac2",
            "trap_269_xdmac3",
            "trap_186_cnvfwks",
        ):
            stock_left = stage_card_stock.get(h_cid, 0)
            if stock_left > 0 and 0 <= hint.row < rows and 0 <= hint.col < cols:
                stage_card_stock[h_cid] = stock_left - 1
                arm_sec = 25.0 if h_cid == "trap_012_mine" else 0.0
                c_cost = 10 if h_cid in ("trap_119_rdrepair", "trap_267_xdmac1", "trap_268_xdmac2", "trap_269_xdmac3") else 5
                pending_card_devices.append((h_cid, hint.row, hint.col, int(hint.direction) % 4, c_cost, arm_sec))
            continue
        # Never deploy static pre-placed copies of return markers or skill auto-spawned tokens;
        # they are dynamically spawned at runtime when their owner's skill/attack/kill triggers!
        if hint.is_token and resolve_auto_spawn_token_spec(hint.loadout) is not None:
            continue
        uid = len(allies)
        unit = _build_ally_unit(uid, hint, stage, roster)
        if not unit.is_trap:
            _apply_char_attr_runes(unit, runes)
            cid_u = hint.loadout.operator.char_id
            # Honor scripted ACTIVATE_PREDEFINED unlock timestamps for hidden predefined cards
            if cid_u in schedule.predef_unlock_times and any(
                pu.char_id == cid_u and pu.hidden and not pu.pre_deployed for pu in stage.predefined_units
            ):
                unit.unlock_at_sec = float(schedule.predef_unlock_times[cid_u])
        rc_key = (hint.row, hint.col)
        pol = pol_map.get(rc_key, "auto")
        if pol in ("auto", "keep", "swap_out", "after_skill", "lane_clear"):
            unit.retreat_policy = pol
        sk_tm = sk_timing_map.get(rc_key, "auto")
        if sk_tm in ("auto", "immediate", "save_high_threat", "save_emergency"):
            unit.skill_timing = sk_tm
        if rc_key in redep_map and not hint.is_token:
            unit.redeploy_hint = redep_map[rc_key]
        allies.append(unit)
        if not hint.is_token:
            owner_uid_by_rc[rc_key] = uid
            owner_uid_by_char[hint.loadout.operator.char_id] = uid

    for u in allies:
        if u.is_token:
            tok_owner_cid = u.hint.loadout.operator.char_id
            resolved_uid = -1
            if u.hint.owner_rc is not None:
                cand_uid = owner_uid_by_rc.get(u.hint.owner_rc, -1)
                if cand_uid >= 0 and allies[cand_uid].hint.loadout.operator.char_id == tok_owner_cid:
                    resolved_uid = cand_uid
            if resolved_uid < 0:
                resolved_uid = owner_uid_by_char.get(tok_owner_cid, -1)
            u.owner_uid = resolved_uid
            if resolved_uid >= 0 and allies[resolved_uid].token_respawn_delta != 0.0:
                u.respawn_time = max(1.0, u.respawn_time + allies[resolved_uid].token_respawn_delta)

    # Squad-wide passive respawn reduction (e.g., SilverAsh T2: -10%/-12% to ALL allies in squad)
    squad_respawn_mult = min((u.squad_respawn_mult for u in allies if not u.is_token), default=1.0)
    # Squad opening talents (Texas T2 +initial DP, Bagpipe T2 +VG initial SP, Zima T1 -VG DP cost, Nian T1 +DEF HP)
    sq_init_dp_add = 0.0
    sq_prof_sp_add: dict[str, float] = {}
    sq_prof_cost_add: dict[str, float] = {}
    sq_prof_hp_add: dict[str, float] = {}
    for u in allies:
        if u.is_token or u.is_trap:
            continue
        cid_sq = u.hint.loadout.operator.char_id
        if cid_sq in runes.excluded_char_ids or u.profession in runes.excluded_professions:
            continue
        if u.squad_init_dp_bonus > 0.0:
            sq_init_dp_add += u.squad_init_dp_bonus
        if u.squad_prof_init_sp > 0.0 and u.squad_prof_init_sp_target:
            sq_prof_sp_add[u.squad_prof_init_sp_target] = (
                sq_prof_sp_add.get(u.squad_prof_init_sp_target, 0.0) + u.squad_prof_init_sp
            )
        if u.squad_prof_cost_delta < 0.0 and u.squad_prof_cost_target:
            sq_prof_cost_add[u.squad_prof_cost_target] = (
                sq_prof_cost_add.get(u.squad_prof_cost_target, 0.0) + u.squad_prof_cost_delta
            )
        if u.squad_prof_hp_pct > 0.0 and u.squad_prof_hp_target:
            sq_prof_hp_add[u.squad_prof_hp_target] = (
                sq_prof_hp_add.get(u.squad_prof_hp_target, 0.0) + u.squad_prof_hp_pct
            )
    if sq_init_dp_add > 0.0:
        dp = min(max_dp, dp + sq_init_dp_add)
    for u in allies:
        if u.bench_only:
            u.permanently_retired = True
        if u.is_token or u.is_trap or not u.profession:
            continue
        sp_bon = sq_prof_sp_add.get(u.profession, 0.0)
        if sp_bon > 0.0 and u.sp_cost > 0.0:
            u.init_sp = min(u.sp_cost, u.init_sp + sp_bon)
        c_del = sq_prof_cost_add.get(u.profession, 0.0)
        if c_del < 0.0:
            u.deploy_cost = max(0.0, u.deploy_cost + c_del)
        hp_p = sq_prof_hp_add.get(u.profession, 0.0)
        if hp_p > 0.0:
            u.max_hp *= 1.0 + hp_p
            u.hp = u.max_hp
    next_deploy_cost_discount = 0.0
    fate_blessing_left = 0.0

    def _effective_deploy_cost(u: _AllyUnit) -> float:
        base_c = u.current_deploy_cost()
        if base_c <= 0.0 or u.is_token or u.is_trap:
            return base_c
        delta = next_deploy_cost_discount
        if fate_blessing_left > 0.0 and runes.fate_cost_delta < 0.0:
            delta += float(runes.fate_cost_delta)
        if u.profession:
            for al_d in allies:
                if (
                    al_d.deployed
                    and not al_d.is_trap
                    and al_d.deployed_prof_cost_delta < 0.0
                    and al_d.deployed_prof_cost_target == u.profession
                ):
                    delta += al_d.deployed_prof_cost_delta
        return max(0.0, base_c + delta)

    first_arrival, last_presence = _estimate_unit_wave_windows(allies, schedule)
    valid_arrs = [v for v in first_arrival.values() if v < 9000.0]
    earliest_arr = min(valid_arrs) if valid_arrs else 0.0
    has_ranged_threat = (float(stage.enemies.ranged_enemy_count) / max(1, int(stage.enemies.total_enemies))) >= 0.12

    # Precompute per-route cell sets & stage enemy threat thresholds for live lane-clear & skill-timing decisions
    route_cells_set: dict[int, frozenset[tuple[int, int]]] = {}
    route_steps_rc: dict[int, tuple[tuple[int, int], ...]] = {}
    for r_idx, rt in schedule.routes.items():
        pts_rc = tuple((int(round(s.row)), int(round(s.col))) for s in rt.steps)
        route_steps_rc[r_idx] = pts_rc
        route_cells_set[r_idx] = frozenset(pts_rc)

    if schedule.spawns:
        hp_sorted = sorted(float(sp.enemy.max_hp) for sp in schedule.spawns)
        median_enemy_hp = hp_sorted[len(hp_sorted) // 2]
        max_enemy_hp_stage = hp_sorted[-1]
    else:
        median_enemy_hp = 2000.0
        max_enemy_hp_stage = 2000.0
    high_hp_thresh = max(2400.0, median_enemy_hp * 1.55)
    has_distinct_high_hp = max_enemy_hp_stage >= high_hp_thresh

    if respect_input_order:
        # Follow explicit user ordering for operators; ensure tokens always sit after their owner
        ops_q = [u for u in allies if not u.is_token and not u.bench_only]
        toks_q = [u for u in allies if u.is_token and not u.bench_only]
        deploy_queue = []
        used_t: set[int] = set()
        for op_u in ops_q:
            deploy_queue.append(op_u)
            for tu in toks_q:
                if tu.uid not in used_t and tu.owner_uid == op_u.uid:
                    deploy_queue.append(tu)
                    used_t.add(tu.uid)
    else:
        ops_q = sorted(
            [u for u in allies if not u.is_token and not u.bench_only],
            key=lambda u: _auto_deploy_sort_key(
                u, first_arrival=first_arrival, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
            ),
        )
        toks_q = sorted(
            [u for u in allies if u.is_token and not u.bench_only],
            key=lambda u: _auto_deploy_sort_key(
                u, first_arrival=first_arrival, has_ranged_threat=has_ranged_threat, earliest_arrival=earliest_arr
            ),
        )
        deploy_queue = []
        used_t = set()
        for op_u in ops_q:
            deploy_queue.append(op_u)
            for tu in toks_q:
                if tu.uid not in used_t and tu.owner_uid == op_u.uid:
                    deploy_queue.append(tu)
                    used_t.add(tu.uid)

    deploy_order_labels = [u.label for u in deploy_queue if not u.is_token]
    deploy_counter = 0

    enemies: list[_EnemyUnit] = []
    next_spawn_idx = 0
    next_eid = 0
    killed = 0
    leaked = 0
    ally_deaths = 0
    retreats = 0
    events: list[SimEvent] = []
    frames: list[SimFrameSnapshot] = []
    active_blasts: list[tuple[float, float, SimFrameBlast]] = []
    next_blast_id = 1

    def _emit_blast(
        start_t: float,
        dur: float,
        col: float,
        row: float,
        radius: float,
        is_arts: bool,
        actor: str,
        shape: str = "circle",
    ) -> None:
        nonlocal next_blast_id
        d_clamped = max(0.15, float(dur))
        bid = next_blast_id
        next_blast_id += 1
        active_blasts.append(
            (
                float(start_t),
                float(start_t) + d_clamped,
                SimFrameBlast(
                    col=float(col),
                    row=float(row),
                    radius=float(radius),
                    is_arts=bool(is_arts),
                    actor=str(actor),
                    shape=str(shape),
                    id=bid,
                    progress=0.0,
                    dur=round(d_clamped, 2),
                ),
            )
        )
    pending_booms: list[tuple[float, _EnemyUnit, tuple[float, float, float], float]] = []
    peak_dp_wait = 0.0

    max_t = 7200.0
    stalemate_next_check_t = 5.0
    stalemate_sec = 0.0
    stalemate_last_killed = 0
    stalemate_last_spawn_idx = 0
    stalemate_last_lp = max_lp
    stalemate_min_hp_sum = float("inf")
    stalemate_last_dist_sum = float("inf")
    stalemate_triggered = False

    def _active_deploy_used() -> int:
        return sum(1 for a in allies if a.deployed and a.uses_deploy_limit)

    def _is_high_threat_spec(spec: StageEnemyEntry, a: _AllyUnit) -> bool:
        if spec.level_type in ("BOSS", "ELITE"):
            return True
        if has_distinct_high_hp and float(spec.max_hp) >= high_hp_thresh:
            return True
        if float(spec.atk) >= a.max_hp * 0.42:
            return True
        if a.active_damage_type == "ARTS" and float(spec.defense) >= 220.0:
            return True
        return False

    def _unit_lane_cov(a: _AllyUnit) -> set[tuple[int, int]]:
        if not a.is_pure_heal:
            return set(a.base_cells) | set(a.skill_cells) | {(a.hint.row, a.hint.col)}
        h_cov = a.base_cells | a.skill_cells
        combined: set[tuple[int, int]] = set()
        for al in allies:
            if al.uid == a.uid or al.is_trap or al.permanently_retired:
                continue
            if (al.hint.row, al.hint.col) in h_cov:
                if al.deployed or al.deploy_count == 0:
                    combined.update(al.base_cells)
                    combined.update(al.skill_cells)
                    combined.add((al.hint.row, al.hint.col))
        return combined

    def _is_unit_lane_finished(a: _AllyUnit, cur_live_enemies: Sequence[_EnemyUnit], cur_t: float) -> bool:
        """Return True iff ZERO alive enemies and ZERO future spawns will ever intersect `a`'s lane/coverage."""
        if a.blocked_enemy_ids:
            return False
        cov = _unit_lane_cov(a)
        if not cov:
            # Healer with no active or future allies inside its range
            return a.is_pure_heal and (cur_t - a.deployed_at_sec >= 5.0)
        # 1) Check any unspawned enemies whose route intersects `cov`
        for si in range(next_spawn_idx, total_enemies):
            sp_rem = schedule.spawns[si]
            rc_set = route_cells_set.get(sp_rem.route_index)
            if rc_set and not rc_set.isdisjoint(cov):
                return False
        # 2) Check any currently alive enemies whose remaining route intersects `cov`
        for en_l in cur_live_enemies:
            if not en_l.alive:
                continue
            if (int(round(en_l.row)), int(round(en_l.col))) in cov:
                return False
            stp_list = en_l.route.steps
            for s_i in range(en_l.step_idx, len(stp_list)):
                stp = stp_list[s_i]
                if (int(round(stp.row)), int(round(stp.col))) in cov:
                    return False
        return True

    def _high_threat_approaching(
        a: _AllyUnit,
        cur_live_enemies: Sequence[_EnemyUnit],
        cur_t: float,
        horizon_sec: float = 12.0,
    ) -> bool:
        """True if a high-threat enemy (not yet in skill_cells) will reach `a`'s coverage within `horizon_sec`."""
        cov = _unit_lane_cov(a) if a.is_pure_heal else a.skill_cells
        if not cov:
            return False
        for en_l in cur_live_enemies:
            if not en_l.alive or en_l.invisible:
                continue
            if a.ground_only and en_l.spec.motion == "FLY":
                continue
            if not _is_high_threat_spec(en_l.spec, a):
                continue
            if (int(round(en_l.row)), int(round(en_l.col))) in cov:
                continue
            spd = max(0.15, float(en_l.spec.move_speed) * 0.5)
            dist = 0.0
            px, py = en_l.col, en_l.row
            for s_i in range(en_l.step_idx, len(en_l.route.steps)):
                stp = en_l.route.steps[s_i]
                if not stp.teleport_jump:
                    dist += math.hypot(stp.col - px, stp.row - py)
                px, py = stp.col, stp.row
                if dist / spd > horizon_sec:
                    break
                if (int(round(stp.row)), int(round(stp.col))) in cov:
                    return True
        # Also check imminent unspawned high-threat enemies
        for si in range(next_spawn_idx, total_enemies):
            sp_rem = schedule.spawns[si]
            if sp_rem.spawn_time > cur_t + horizon_sec:
                break
            if a.ground_only and sp_rem.enemy.motion == "FLY":
                continue
            if not _is_high_threat_spec(sp_rem.enemy, a):
                continue
            rc_set = route_cells_set.get(sp_rem.route_index)
            if rc_set and not rc_set.isdisjoint(cov):
                return True
        return False

    # Cache per-unit range offsets once so dynamic multi-tile redeployment is microsecond-fast
    from src.ml.active_learner import get_loadout_range_offsets, project_range_to_grid

    unit_range_offsets: dict[int, tuple[list[tuple[int, int]], list[tuple[int, int]], str, str]] = {}
    for u_ro in allies:
        if u_ro.is_token or u_ro.is_trap:
            continue
        eff_ph_ro = u_ro.hint.loadout.operator.max_phase
        if roster is not None:
            sp_ro = resolve_operator_spec(u_ro.hint.loadout.operator, roster)
            if sp_ro.available:
                eff_ph_ro = sp_ro.phase
        unit_range_offsets[u_ro.uid] = get_loadout_range_offsets(u_ro.hint.loadout, phase=eff_ph_ro)

    def _select_dynamic_redeploy_hint(
        u: _AllyUnit,
        occupied_set: set[tuple[int, int]],
        cur_live_enemies: Sequence[_EnemyUnit],
        deployed_list: Sequence[_AllyUnit],
        cur_t: float,
    ) -> TilePlacementHint | None:
        """Pick the highest-value unoccupied tile & facing direction for a redeploying or blocked bench unit.

        Returns `None` when a Fast-Redeploy / Helidrop has no active target worth dropping on yet
        or when zero legal unoccupied tiles exist on the map.
        """
        if u.is_token or u.is_trap or u.hint.pre_deployed:
            return u.hint
        ro_info = unit_range_offsets.get(u.uid)
        if ro_info is None:
            return u.hint
        b_offs, s_offs, b_rid, s_lbl = ro_info
        has_dist_sk = set(s_offs) != set(b_offs)

        can_high_m = u.hint.loadout.features.get("high_ground_melee", 0.0) >= 0.5
        cand_pool = (
            legal_ranged_tiles
            if u.is_ranged
            else (legal_flex_tiles if can_high_m else legal_melee_tiles)
        )
        avail_tiles = [rc for rc in cand_pool if rc not in occupied_set]
        if not avail_tiles:
            return None

        # Fast-redeploy / helidrop units wait in hand until a live or imminent (<=3s) threat exists
        is_helidrop = u.is_fast_redeploy or u.on_deploy_aoe_atk_scale > 0.0
        if is_helidrop and u.deploy_count >= 1 and not cur_live_enemies:
            imminent = any(
                schedule.spawns[si].spawn_time <= cur_t + 3.0
                for si in range(next_spawn_idx, min(total_enemies, next_spawn_idx + 4))
            )
            if not imminent:
                return None

        # Build live ground & aerial threat heatmaps (heavily prioritizing unblocked & near-goal enemies)
        g_heat: dict[tuple[int, int], float] = {}
        a_heat: dict[tuple[int, int], float] = {}
        for en_h in cur_live_enemies:
            if not en_h.alive or en_h.invisible:
                continue
            base_w = 11.0 if en_h.spec.level_type == "BOSS" else (6.0 if en_h.spec.level_type == "ELITE" else 2.5)
            if en_h.blocked_by_uid < 0:
                base_w *= 2.8
            base_w *= 1.0 + 3.0 / max(1.0, float(en_h.remaining_steps))
            tgt_map = a_heat if en_h.spec.motion == "FLY" else g_heat
            erc_h = _enemy_tile_rc(en_h)
            tgt_map[erc_h] = tgt_map.get(erc_h, 0.0) + base_w
            stps_h = en_h.route.steps
            for off_i, decay in ((0, 0.85), (1, 0.65), (2, 0.45)):
                si_h = en_h.step_idx + off_i
                if si_h < len(stps_h):
                    pt_h = (int(round(stps_h[si_h].row)), int(round(stps_h[si_h].col)))
                    tgt_map[pt_h] = max(tgt_map.get(pt_h, 0.0), base_w * decay)

        # Light upcoming-wave heat if board is quiet
        f_heat: dict[tuple[int, int], float] = {}
        if len(g_heat) + len(a_heat) < 3:
            for si_f in range(next_spawn_idx, min(total_enemies, next_spawn_idx + 12)):
                sp_f = schedule.spawns[si_f]
                if sp_f.spawn_time > cur_t + 20.0:
                    break
                rc_f = route_cells_set.get(sp_f.route_index)
                if rc_f:
                    wf = 1.6 if sp_f.enemy.level_type in ("BOSS", "ELITE") else 0.7
                    for pt_f in rc_f:
                        f_heat[pt_f] = f_heat.get(pt_f, 0.0) + wf

        orig_rc = (u.hint.row, u.hint.col)
        orig_dir = u.hint.direction % 4
        deployed_by_rc = {(al.hint.row, al.hint.col): al for al in deployed_list if not al.is_trap}

        best_choice: tuple[float, int, int, int, list[tuple[int, int]], list[tuple[int, int]]] | None = None
        for r_c, c_c in avail_tiles:
            tk_c = grid[r_c][c_c].tile_key
            base_sc = 0.0
            if tk_c in HAZARD_TILE_KEYS and tk_c not in ("tile_mire", "tile_quicksand", "tile_icestr"):
                base_sc -= 3.2
            elif tk_c == "tile_defup" and not u.is_ranged:
                base_sc += 1.4
            elif tk_c == "tile_healing":
                base_sc += 1.1
            elif tk_c == "tile_gazebo" and u.air_priority:
                base_sc += 1.8

            for d_c in range(4):
                b_cells = project_range_to_grid(r_c, c_c, d_c, b_offs, rows, cols)
                s_cells = project_range_to_grid(r_c, c_c, d_c, s_offs, rows, cols) if has_dist_sk else b_cells
                sc = base_sc
                if u.is_pure_heal:
                    for pt_c in b_cells:
                        al_c = deployed_by_rc.get(pt_c)
                        if al_c is not None and not al_c.cannot_be_healed_by_allies:
                            hp_r = al_c.hp / max(1.0, al_c.max_hp)
                            sc += (7.5 if hp_r < 0.75 else (4.0 if hp_r < 0.95 else 2.0))
                            if not al_c.is_ranged:
                                sc += 1.8
                elif not u.is_ranged:
                    # Melee / blocker / helidrop: strong reward for dropping directly onto an active ground threat!
                    here_g = g_heat.get((r_c, c_c), 0.0)
                    here_f = f_heat.get((r_c, c_c), 0.0)
                    sc += here_g * 4.5 + here_f * 1.4
                    for pt_c in b_cells:
                        sc += g_heat.get(pt_c, 0.0) * 0.9 + (0.0 if u.ground_only else a_heat.get(pt_c, 0.0) * 0.6)
                        sc += f_heat.get(pt_c, 0.0) * 0.25
                    if is_helidrop and has_dist_sk:
                        for pt_c in s_cells:
                            sc += g_heat.get(pt_c, 0.0) * 0.55 + a_heat.get(pt_c, 0.0) * 0.45
                else:
                    air_w = 2.6 if u.air_priority else 1.25
                    for pt_c in b_cells:
                        sc += g_heat.get(pt_c, 0.0) * 1.4 + a_heat.get(pt_c, 0.0) * air_w + f_heat.get(pt_c, 0.0) * 0.30
                    if has_dist_sk:
                        for pt_c in s_cells:
                            sc += g_heat.get(pt_c, 0.0) * 0.45 + a_heat.get(pt_c, 0.0) * (air_w * 0.4)

                # Mild stability preference for previous tile ONLY when it still has active value
                if (r_c, c_c) == orig_rc and sc > 0.8:
                    sc += 1.5 + (0.3 if d_c == orig_dir else 0.0)

                if best_choice is None or sc > best_choice[0]:
                    best_choice = (sc, r_c, c_c, d_c, b_cells, s_cells)

        if best_choice is None:
            return None
        best_sc, br_c, bc_c, bd_c, bb_cells, bs_cells = best_choice
        # For helidrops on redeploy, don't waste a drop if no meaningful threat exists anywhere
        if is_helidrop and u.deploy_count >= 1 and best_sc < 1.5:
            return None
        if (br_c, bc_c) == orig_rc and bd_c == orig_dir:
            return u.hint
        return TilePlacementHint(
            row=br_c,
            col=bc_c,
            direction=bd_c,
            loadout=u.hint.loadout,
            role_tag=u.hint.role_tag,
            reason="동적 전술 재배치",
            base_range_cells=tuple(bb_cells),
            skill_range_cells=tuple(bs_cells),
            base_range_id=b_rid,
            skill_range_label=s_lbl,
            is_token=False,
            uses_deploy_limit=u.hint.uses_deploy_limit,
            pre_deployed=False,
        )

    def _is_shift_wall_cell(rr: int, cc: int) -> bool:
        """True if `(rr, cc)` is an impassable wall/highland obstacle (NOT a passable road and NOT a pit hole)."""
        if not (0 <= rr < rows and 0 <= cc < cols):
            return True
        if (rr, cc) in hole_set:
            return False
        cell_w = grid[rr][cc]
        return (
            cell_w.height_type == "HIGHLAND"
            or cell_w.passable_mask == "FLY_ONLY"
            or cell_w.tile_key in ("tile_wall", "tile_forbidden")
        )

    def _apply_shift_impulse(
        caster: _AllyUnit,
        en_s: _EnemyUnit,
        *,
        weight_reduction: int = 0,
        cur_t: float = 0.0,
    ) -> None:
        """Apply authentic Arknights Push / Pull kinematics (Force - Weight, 2D vector, friction, Unbalance)."""
        if not en_s.alive or en_s.spec.motion == "FLY" or en_s.revive_invuln > 0.0:
            return
        if not caster.shift_mode or caster.shift_force_level <= -90:
            return

        force_lv = int(caster.shift_force_level) + int(caster.tile_force_bonus)
        if caster.shift_race_force_bonus > 0 and "감염" in (en_s.spec.race or ""):
            force_lv += int(caster.shift_race_force_bonus)
        eff_weight = max(0, int(en_s.spec.mass_level) - max(0, int(weight_reduction)))
        final_force = force_lv - eff_weight

        # Weedy S3 distance-moved True Damage debuff applies on hit even before displacement
        if caster.shift_move_true_dmg_per_tile > 0.0 and caster.shift_move_true_dmg_dur > 0.0:
            en_s.move_true_dmg_per_tile = max(en_s.move_true_dmg_per_tile, caster.shift_move_true_dmg_per_tile)
            en_s.move_true_dmg_left = max(en_s.move_true_dmg_left, caster.shift_move_true_dmg_dur)

        # Final Force <= -3 -> completely immune to forced movement & unbalance!
        if final_force <= -3:
            return
        ff = min(3, final_force)

        # Enter Unbalance State: releases blocker, breaks charge & interrupts attack wind-up
        if en_s.blocked_by_uid >= 0:
            blk_u = allies[en_s.blocked_by_uid]
            if en_s.eid in blk_u.blocked_enemy_ids:
                blk_u.blocked_enemy_ids.remove(en_s.eid)
            en_s.blocked_by_uid = -1
        en_s.charge_time = 0.0
        en_s.elk_charge_progress = 0.0
        en_s.atk_cd = max(en_s.atk_cd, 0.35)
        en_s.shift_source_label = caster.label
        en_s.shift_wall_stun_sec = max(en_s.shift_wall_stun_sec, caster.shift_wall_stun_sec)
        if en_s.hole_timer > 0.0 and not en_s.hole_awake:
            en_s.hole_timer = 0.0
            en_s.hole_awake = True
        if en_s.spec.stun_after_shift_sec > 0.0 and not en_s.spec.stun_immune:
            en_s.stun_left = max(en_s.stun_left, en_s.spec.stun_after_shift_sec)
        if en_s.spec.shift_breaks_shield_def_pct > 0.0:
            en_s.barrier_hp = 0.0
            en_s.def_perm_mult = min(en_s.def_perm_mult, max(0.05, 1.0 - en_s.spec.shift_breaks_shield_def_pct))
        if runes.fate_env:
            _add_fate_score(10.0)

        if caster.shift_mode == "PULL":
            dx_p = float(caster.hint.col) - en_s.col
            dy_p = float(caster.hint.row) - en_s.row
            dist_p = math.hypot(dx_p, dy_p)
            if dist_p <= 0.06:
                return
            ux, uy = dx_p / dist_p, dy_p / dist_p
            max_pull_d, pull_spd, min_dur = SHIFT_PULL_TABLE[ff]
            rem_d = min(max_pull_d, max(0.0, dist_p - 0.05))
            if rem_d <= 1e-4:
                return
            en_s.shift_is_pull = True
            en_s.shift_vx = ux * pull_spd
            en_s.shift_vy = uy * pull_spd
            en_s.shift_rem_dist = rem_d
            en_s.unbalance_left = max(en_s.unbalance_left, max(min_dur, rem_d / max(0.2, pull_spd)))
        else:
            if caster.shift_mode == "PUSH_RADIAL":
                dx_r = en_s.col - float(caster.hint.col)
                dy_r = en_s.row - float(caster.hint.row)
                d_r = math.hypot(dx_r, dy_r)
                if d_r > 1e-4:
                    ux, uy = dx_r / d_r, dy_r / d_r
                else:
                    ux, uy = SHIFT_DIR_VECTORS[caster.hint.direction % 4]
            else:
                ux, uy = SHIFT_DIR_VECTORS[caster.hint.direction % 4]
            _p_dist, p_v0, p_dur = SHIFT_PUSH_TABLE[ff]
            if en_s.unbalance_left > 0.0 and not en_s.shift_is_pull:
                # Stack vector velocity when hit by a combo shift mid-slide (clamped to authentic max slide speed)
                nvx = en_s.shift_vx + ux * p_v0
                nvy = en_s.shift_vy + uy * p_v0
                nspd = math.hypot(nvx, nvy)
                if nspd > 7.5:
                    nvx = (nvx / nspd) * 7.5
                    nvy = (nvy / nspd) * 7.5
                    nspd = 7.5
                en_s.shift_vx = nvx
                en_s.shift_vy = nvy
                en_s.unbalance_left = max(en_s.unbalance_left, nspd / SHIFT_FRICTION_ACCEL)
            else:
                en_s.shift_is_pull = False
                en_s.shift_vx = ux * p_v0
                en_s.shift_vy = uy * p_v0
                en_s.shift_rem_dist = 0.0
                en_s.unbalance_left = max(en_s.unbalance_left, p_dur)

    def _reanchor_enemy_route_step(en_a: _EnemyUnit) -> None:
        """Smoothly re-anchor `step_idx` to the closest non-teleport waypoint after a 2D shift slide."""
        stps = en_a.route.steps
        if len(stps) < 2:
            return
        best_i = en_a.step_idx
        best_d = 1e9
        for idx_s in range(len(stps) - 1):
            if stps[idx_s].teleport_jump:
                continue
            d_s = math.hypot(stps[idx_s].col - en_a.col, stps[idx_s].row - en_a.row)
            if d_s < best_d:
                best_d = d_s
                best_i = idx_s
        en_a.step_idx = best_i

    def _next_waiting_unit() -> _AllyUnit | None:
        # Prioritize fresh bench/queue operators first, then ready redeployable operators
        redeploy_cand: _AllyUnit | None = None
        for u in deploy_queue:
            if u.deployed or u.permanently_retired or u.cooldown_left > 0.0:
                continue
            if u.unlock_at_sec > 0.0 and t < u.unlock_at_sec - 1e-6:
                continue
            if (not u.is_token) and (
                u.hint.loadout.operator.char_id in runes.excluded_char_ids
                or u.profession in runes.excluded_professions
            ):
                continue
            if u.is_trap and u.trap_stock <= 0:
                continue
            if u.is_token and (u.owner_uid < 0 or not allies[u.owner_uid].deployed):
                continue
            if u.deploy_count == 0:
                return u
            if redeploy_cand is None:
                redeploy_cand = u
        return redeploy_cand

    def _dismiss_unit(
        a: _AllyUnit,
        enemy_by_eid_map: dict[int, _EnemyUnit],
        *,
        voluntary: bool,
        reason: str,
        cur_t: float,
    ) -> float:
        nonlocal dp, retreats, ally_deaths
        if not a.deployed:
            return 0.0
        a.deployed = False
        a.skill_left = 0.0
        a.infinite_on = False
        a.has_cast_skill = False
        eff_cd = a.respawn_time
        if not a.is_token and not a.is_trap:
            if squad_respawn_mult < 1.0:
                eff_cd *= squad_respawn_mult
            if a.respawn_time >= 180.0:
                rob_mults = [al.robot_respawn_mult for al in allies if al.deployed and al.robot_respawn_mult < 1.0]
                if rob_mults:
                    eff_cd *= min(rob_mults)
        a.cooldown_left = max(1.0, round(eff_cd, 1))
        for eid in a.blocked_enemy_ids:
            en_obj = enemy_by_eid_map.get(eid)
            if en_obj is not None and en_obj.blocked_by_uid == a.uid:
                en_obj.blocked_by_uid = -1
        a.blocked_enemy_ids.clear()
        if a.devoured_by_eid >= 0:
            en_dev = enemy_by_eid_map.get(a.devoured_by_eid)
            if en_dev is not None and en_dev.devoured_ally_uid == a.uid:
                en_dev.devoured_ally_uid = -1
            a.devoured_by_eid = -1
        if a.is_anchor_dash_skill and a.anchor_origin_hint is not None and (a.anchor_dashed or a.hint is not a.anchor_origin_hint):
            _relocate_ally_to_hint(a, a.anchor_origin_hint, stage)
            a.anchor_dashed = False
        # Despawn any runtime auto-spawned summons/traps owned by this operator
        for child_al in allies:
            if child_al.is_auto_spawned and child_al.deployed and child_al.owner_uid == a.uid:
                child_al.deployed = False
                child_al.permanently_retired = True
                for eid_c in child_al.blocked_enemy_ids:
                    en_c = enemy_by_eid_map.get(eid_c)
                    if en_c is not None and en_c.blocked_by_uid == child_al.uid:
                        en_c.blocked_by_uid = -1
                child_al.blocked_enemy_ids.clear()

        refund = 0.0
        if voluntary:
            refund = a.retreat_refund_dp()
            dp = min(max_dp, dp + refund)
            a.retreat_count += 1
            if not a.is_token:
                retreats += 1
                if len(events) < 80:
                    events.append(
                        SimEvent(
                            round(cur_t, 1),
                            "RETREAT",
                            a.label,
                            (a.hint.col, a.hint.row),
                            f"전술 퇴각 (DP +{refund:.0f} · 쿨 {a.cooldown_left:.0f}s · {reason})",
                        )
                    )
        else:
            if not a.is_token:
                ally_deaths += 1
                events.append(
                    SimEvent(
                        round(cur_t, 1),
                        "ALLY_DOWN",
                        a.label,
                        (a.hint.col, a.hint.row),
                        f"HP 0 퇴각 (재배치 쿨 {a.cooldown_left:.0f}s)",
                    )
                )

        # Authentic Arknights rule: when an owner leaves the field, their summons leave too
        if not a.is_token:
            for tok in allies:
                if tok.is_token and tok.owner_uid == a.uid and tok.deployed and not tok.is_trap:
                    _dismiss_unit(tok, enemy_by_eid_map, voluntary=True, reason="소환자 퇴각", cur_t=cur_t)
        return refund

    def _record_frame(cur_t: float) -> None:
        fr_e = tuple(
            SimFrameEnemy(
                col=round(e.col, 2),
                row=round(e.row, 2),
                hp_ratio=round(max(0.0, min(1.0, e.hp / max(1.0, e.max_hp))), 2),
                is_fly=(e.spec.motion == "FLY"),
                is_boss=(e.spec.level_type == "BOSS"),
                is_stealth=e.spec.is_stealth,
                name=e.spec.name,
                is_reviving=(e.revive_invuln > 0.0),
                enemy_id=e.spec.enemy_id,
            )
            for e in enemies
            if e.alive and not e.invisible
        )
        def _is_skill_active(u: _AllyUnit) -> bool:
            return u.skill_left > 0.0 or u.infinite_on or u.ammo_left > 0

        fr_a_list: list[SimFrameAlly] = []
        for a in allies:
            if not a.deployed:
                continue
            own_active = _is_skill_active(a)
            tok_owner_active = (
                a.is_token
                and a.owner_uid >= 0
                and _is_skill_active(allies[a.owner_uid])
            )
            sk_act = own_active or tok_owner_active
            has_sk = (not a.is_token) and (not a.is_trap) and (a.sp_cost > 0.0 or a.is_ammo_skill or a.duration > 0.0)
            sp_r = (
                round(max(0.0, min(1.0, a.sp / a.sp_cost)), 2)
                if (has_sk and a.sp_cost > 0.0 and not own_active)
                else 0.0
            )
            sp_rdy = bool(has_sk and a.sp_cost > 0.0 and (not own_active) and a.sp >= a.sp_cost - 1e-6)
            if a.ammo_left > 0 and a.ammo_max > 0:
                sk_r = round(max(0.0, min(1.0, a.ammo_left / float(a.ammo_max))), 2)
            elif a.skill_left > 0.0 and a.duration > 0.0:
                sk_r = round(max(0.0, min(1.0, a.skill_left / a.duration)), 2)
            elif a.infinite_on:
                sk_r = 1.0
            else:
                sk_r = 0.0
            a_icon_id = a.hint.loadout.operator.char_id
            if a.is_token:
                tok_m = next(
                    (t for t in a.hint.loadout.operator.tokens if t.name == a.hint.token_name),
                    a.hint.loadout.operator.tokens[0] if a.hint.loadout.operator.tokens else None,
                )
                if tok_m is not None:
                    a_icon_id = tok_m.token_id
            fr_a_list.append(
                SimFrameAlly(
                    col=a.hint.col,
                    row=a.hint.row,
                    hp_ratio=round(max(0.0, min(1.0, a.hp / max(1.0, a.max_hp))), 2),
                    skill_active=sk_act,
                    is_token=a.is_token,
                    label=a.label,
                    direction=a.hint.direction,
                    role_tag=a.hint.role_tag,
                    deploy_order=a.deploy_order,
                    owner_rc=a.hint.owner_rc,
                    shield_stacks=a.shield_stacks,
                    barrier_ratio=round(max(0.0, min(3.0, a.barrier_hp / max(1.0, a.max_hp))), 2),
                    has_skill=has_sk,
                    sp_ratio=sp_r,
                    sp_ready=sp_rdy,
                    skill_ratio=sk_r,
                    ammo_left=a.ammo_left,
                    ammo_max=a.ammo_max if a.is_ammo_skill else 0,
                    is_infinite_active=a.infinite_on,
                    icon_id=a_icon_id,
                )
            )
            # Render Ulpianus S3 / return-position marker ONLY while dashed away from original tile!
            if a.is_anchor_dash_skill and a.anchor_dashed and a.anchor_origin_hint is not None:
                orig_m = a.anchor_origin_hint
                marker_tok = a.auto_spawn_spec.token if (a.auto_spawn_spec and a.auto_spawn_spec.trigger == "RETURN_MARKER") else None
                fr_a_list.append(
                    SimFrameAlly(
                        col=orig_m.col,
                        row=orig_m.row,
                        hp_ratio=1.0,
                        skill_active=True,
                        is_token=True,
                        label=marker_tok.name if marker_tok else "헷갈리지 않는 방향",
                        direction=orig_m.direction,
                        role_tag="복귀 위치",
                        deploy_order=0,
                        owner_rc=(a.hint.row, a.hint.col),
                        icon_id=marker_tok.token_id if marker_tok else "token_10039_ulpia_block",
                    )
                )
        for dev in battle_devices:
            if dev.active and (not dev.triggered) and dev.is_player_card and dev.device_id in ("trap_012_mine", "trap_018_bomb"):
                arm_r = (
                    1.0
                    if dev.arm_total <= 0.0
                    else round(max(0.0, min(1.0, 1.0 - dev.arm_left / dev.arm_total)), 2)
                )
                fr_a_list.append(
                    SimFrameAlly(
                        col=dev.col,
                        row=dev.row,
                        hp_ratio=1.0,
                        skill_active=(dev.arm_left <= 1e-6),
                        is_token=True,
                        label="지뢰" if dev.device_id == "trap_012_mine" else "폭탄",
                        direction=0,
                        role_tag="방해지뢰",
                        deploy_order=0,
                        has_skill=True,
                        sp_ratio=arm_r,
                        sp_ready=(dev.arm_left <= 1e-6),
                        skill_ratio=1.0 if dev.arm_left <= 1e-6 else 0.0,
                        icon_id=dev.device_id,
                    )
                )
        fr_a = tuple(fr_a_list)
        nxt_u = _next_waiting_unit()
        cur_blasts = tuple(
            SimFrameBlast(
                col=b.col,
                row=b.row,
                radius=b.radius,
                is_arts=b.is_arts,
                actor=b.actor,
                shape=b.shape,
                id=b.id,
                progress=round(max(0.0, min(1.0, (cur_t - st_t) / max(0.15, exp_t - st_t))), 3),
                dur=b.dur,
            )
            for st_t, exp_t, b in active_blasts
            if exp_t >= cur_t - 1e-6
        )
        cur_cds = tuple(
            sorted(
                (
                    (u.label, round(u.cooldown_left, 1))
                    for u in allies
                    if (not u.deployed) and (not u.is_token) and (not u.is_trap) and u.cooldown_left > 1e-6
                ),
                key=lambda pair: pair[1],
            )
        )
        # Compute live dynamic Danger Zone cells at `cur_t` from currently active/waiting/clustered enemies
        dyn_th: dict[tuple[int, int], float] = {}
        dyn_ex: dict[tuple[int, int], float] = {}
        for e in enemies:
            if not e.alive or e.invisible:
                continue
            er, ec = int(round(e.row)), int(round(e.col))
            if not (0 <= er < _stage_rows and 0 <= ec < _stage_cols):
                continue
            w_e = _enemy_threat_cache.get(e.spec.enemy_id)
            if w_e is None:
                w_e = score_enemy_threat_weight(e.spec)
                _enemy_threat_cache[e.spec.enemy_id] = w_e
            # Stopped/hovering enemies (e.g., CA-5 drones waiting mid-map) or blocked clusters create intense danger zones!
            state_mult = 1.45 if e.wait_left > 0.0 else (1.25 if e.blocked_by_uid >= 0 else 1.0)
            val_th = w_e * state_mult
            dyn_th[(er, ec)] = dyn_th.get((er, ec), 0.0) + val_th
            # Mild adjacent aura for visual cluster continuity
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = er + dr, ec + dc
                if 0 <= nr < _stage_rows and 0 <= nc < _stage_cols:
                    dyn_th[(nr, nc)] = dyn_th.get((nr, nc), 0.0) + val_th * 0.28

            # Live incoming ally exposure from this enemy's attack / ranged / splash / AoE radius
            if e.spec.apply_way != "NONE":
                e_atk_f = (float(e.spec.atk) / 350.0) * (1.35 if (e.spec.deals_arts or e.spec.deals_true_damage) else 1.0)
                e_atk_f *= 1.0 + (0.6 if e.spec.splash_radius > 0.0 else 0.0) + (0.5 if e.spec.aoe_skill_radius > 0.0 else 0.0)
                dyn_ex[(er, ec)] = dyn_ex.get((er, ec), 0.0) + e_atk_f * (1.8 if e.spec.level_type == "BOSS" else 0.9)
                is_r_e = e.spec.apply_way in ("RANGED", "ALL") and e.spec.range_radius > 0.5
                p_rad = max(
                    float(e.spec.range_radius) if is_r_e else 0.0,
                    float(e.spec.aoe_skill_radius),
                    float(e.spec.aura_radius),
                )
                if p_rad >= 0.9:
                    r_int = int(math.ceil(min(4.0, p_rad)))
                    for nr in range(max(0, er - r_int), min(_stage_rows, er + r_int + 1)):
                        for nc in range(max(0, ec - r_int), min(_stage_cols, ec + r_int + 1)):
                            d_pt = math.hypot(nr - er, nc - ec)
                            if d_pt <= p_rad + 0.15:
                                fall = 1.0 - 0.35 * (d_pt / max(1.0, p_rad + 0.15))
                                dyn_ex[(nr, nc)] = dyn_ex.get((nr, nc), 0.0) + e_atk_f * 0.55 * fall

        dyn_cells_list: list[tuple[int, int, float, float]] = []
        all_dyn_rcs = set(dyn_th.keys()) | set(dyn_ex.keys())
        for rr, cc in all_dyn_rcs:
            tn = min(1.0, dyn_th.get((rr, cc), 0.0) / _stage_ref_threat)
            en_v = min(1.0, dyn_ex.get((rr, cc), 0.0) / 3.0)
            if max(tn, en_v) >= 0.24:
                dyn_cells_list.append((rr, cc, round(tn, 2), round(en_v, 2)))

        frames.append(
            SimFrameSnapshot(
                time_sec=round(cur_t, 1),
                dp=round(dp, 1),
                life_points=life_points,
                killed=killed,
                total_enemies=total_enemies,
                enemies=fr_e,
                allies=fr_a,
                deploy_used=_active_deploy_used(),
                deploy_limit=char_limit,
                next_deploy_label=nxt_u.label if nxt_u is not None else "",
                next_deploy_cost=int(round(_effective_deploy_cost(nxt_u))) if nxt_u is not None else 0,
                retreat_count=retreats,
                blasts=cur_blasts,
                cooldowns=cur_cds,
                danger_cells=tuple(dyn_cells_list),
            )
        )

    # Pre-deployed story units (`predefines.characterInsts`) start on the field at t=0.0s for 0 DP
    pre_dep_set = set(pre_deployed_rcs or ())
    for u in deploy_queue:
        if u.hint.pre_deployed or (u.hint.row, u.hint.col) in pre_dep_set:
            u.deployed = True
            u.last_paid_cost = 0.0
            u.deploy_count = 1
            u.deployed_at_sec = 0.0
            u.hp = u.max_hp
            u.sp = u.init_sp
            u.shield_stacks = u.shield_init_stacks
            u.barrier_hp = u.max_hp * u.barrier_on_deploy_ratio if u.barrier_on_deploy_ratio > 0.0 else 0.0
            deploy_counter += 1
            u.deploy_order = deploy_counter
            events.append(
                SimEvent(0.0, "DEPLOY", u.label, (u.hint.col, u.hint.row), "사전 배치 (고정)")
            )

    t = 0.0
    _record_frame(0.0)
    next_snap_t = snapshot_interval

    # Authentic multi-wave gating state (honors wave preDelay, postDelay, and maxTimeWaitingForNextWave!)
    use_dynamic_waves = len(schedule.waves) >= 2
    wave_spec_by_idx: dict[int, SimWaveSpec] = {ws.wave_idx: ws for ws in schedule.waves}
    active_wave_idx = 0
    wave_start_t = wave_spec_by_idx[0].pre_delay if 0 in wave_spec_by_idx else 0.0
    wave_spawns_done = False
    wave_done_at_t = 0.0

    def _spawn_enemy_unit(
        ent: StageEnemyEntry,
        rt: SimRoute,
        *,
        col: float,
        row: float,
        step_idx: int = 0,
        wave_idx: int = 0,
        wait_left: float = 0.0,
        wait_until_play_time: float = 0.0,
        is_child: bool = False,
        was_detoured: bool = False,
    ) -> _EnemyUnit:
        nonlocal next_eid
        aoe_init = (
            float(ent.aoe_skill_init_cd)
            if ent.aoe_skill_init_cd > 0.0
            else (max(4.0, ent.aoe_skill_cooldown * 0.6) if ent.aoe_skill_cooldown > 0.0 else 0.0)
        )
        pwr_init = (
            float(ent.power_skill_init_cd)
            if ent.power_skill_init_cd > 0.0
            else (float(ent.power_skill_cooldown) if ent.power_skill_cooldown > 0.0 else 0.0)
        )
        dot_init = (
            float(ent.dot_skill_init_cd)
            if ent.dot_skill_init_cd > 0.0
            else (float(ent.dot_skill_cooldown) if ent.dot_skill_cooldown > 0.0 else 0.0)
        )
        sum_init = (
            float(ent.summon_init_cd)
            if ent.summon_init_cd > 0.0
            else (float(ent.summon_cooldown) if ent.summon_cooldown > 0.0 else 0.0)
        )
        sr_i, sc_i = int(round(row)), int(round(col))
        on_spawn_box = (
            0 <= sr_i < rows
            and 0 <= sc_i < cols
            and grid[sr_i][sc_i].tile_key in ("tile_start", "tile_flystart", "tile_ftstart")
        )
        en_u = _EnemyUnit(
            eid=next_eid,
            spec=ent,
            route=rt,
            col=col,
            row=row,
            hp=max(1.0, float(ent.max_hp)),
            max_hp=max(1.0, float(ent.max_hp)),
            wave_idx=wave_idx,
            step_idx=step_idx,
            wait_left=wait_left,
            wait_until_play_time=wait_until_play_time,
            invisible=ent.is_untargetable or (on_spawn_box and (wait_left > 0.0 or wait_until_play_time > 0.0)),
            aoe_skill_cd=aoe_init,
            power_skill_cd=pwr_init,
            dot_skill_cd=dot_init,
            heal_skill_cd=0.0,
            bind_cd=max(3.0, ent.bind_cooldown * 0.5) if ent.bind_duration > 0.0 else 0.0,
            summon_cd=sum_init,
            shield_stacks=int(ent.enemy_shield_stacks),
            shield_refresh_cd=float(ent.enemy_shield_cooldown),
            barrier_hp=float(ent.barrier_hp),
            is_spawned_child=is_child,
            evade_left=float(ent.evade_duration_sec) if (ent.evade_duration_sec > 0.0 and ent.evade_trigger_hp_ratio <= 0.0) else 0.0,
            evade_hp_triggered=False,
            dormant_left=float(ent.dormant_duration_sec) if not is_child else 0.0,
            dormant_awake=False,
            death_spawn_cnt_left=int(ent.death_spawn_count),
            elk_charge_cd_left=8.0 if ent.elk_charge_cd > 0.0 else 0.0,
            hole_timer=float(ent.hole_disguise_sec),
            hole_awake=ent.hole_disguise_sec <= 0.0,
            ammo_left=int(ent.enemy_max_ammo),
            reload_cd=0.0,
            yin_yang=int(ent.yin_yang),
            last_yy_switch_rc=(-1, -1),
            barrier_refresh_timer=float(ent.barrier_refresh_cd),
            black_fog_stage=0,
            last_attacker_rc=(-1.0, -1.0),
            courage_cd_left=float(ent.courage_init_cd if ent.courage_init_cd > 0.0 else ent.courage_cd),
            spin_aoe_cd_left=float(ent.spin_aoe_init_cd if ent.spin_aoe_init_cd > 0.0 else ent.spin_aoe_cd),
            sky_proj_cd_left=float(ent.sky_proj_init_cd if ent.sky_proj_init_cd > 0.0 else ent.sky_proj_cd),
            was_detoured=was_detoured,
        )
        next_eid += 1
        enemies.append(en_u)
        return en_u

    global_enemy_atk_aura_pct = 0.0
    global_enemy_def_aura_flat = 0.0
    global_enemy_aura_source_eids: set[int] = set()
    sentinel_alerted = False
    sentinel_alert_atk_pct = 0.0
    sentinel_alert_def_pct = 0.0
    sentinel_atk_buff_pct_unused = 0.0
    tide_dev = next((d for d in battle_devices if d.device_id == "trap_042_tidectrl"), None)
    has_tide_controller = tide_dev is not None
    tide_period_low = max(10.0, float((tide_dev.blackboard or {}).get("duration", 35.0))) if tide_dev is not None else 35.0
    tide_cycle_total = tide_period_low + 25.0
    black_fog_zones: list[tuple[float, float, float, float]] = []  # (row, col, radius, aspd_debuff)

    def _active_tide_info() -> tuple[bool, float]:
        ht_on = False
        ht_dps = 0.0
        for _td in battle_devices:
            if _td.device_id == "trap_042_tidectrl" and _td.active and not _td.triggered:
                ht_on = True
                ht_dps = max(ht_dps, float(_td.value or 40.0))
        return (ht_on, ht_dps)

    def _is_sandstorm_sheltered(r_s: int, c_s: int, wind_dir: int) -> bool:
        _wdr, _wdc = _DIR_VECS_G6[int(wind_dir) % 4]
        _blockers = {
            (_bd.row, _bd.col)
            for _bd in battle_devices
            if _bd.active and (not _bd.triggered) and _bd.device_id in ("trap_032_mound", "trap_034_machst")
        }
        if (r_s, c_s) in _blockers:
            return True
        _kr, _kc = r_s - _wdr, c_s - _wdc
        while 0 <= _kr < rows and 0 <= _kc < cols:
            if (_kr, _kc) in _blockers:
                return True
            _tks = grid[_kr][_kc].tile_key
            if _tks in ("tile_wall", "tile_forbidden"):
                return True
            _kr -= _wdr
            _kc -= _wdc
        return False

    def _enemy_eff_stats(en: _EnemyUnit) -> tuple[float, float, float, float, float]:
        """Compute live effective `(atk, def, res, attack_interval, move_speed)` including Phase 1/2, Altar buffs & Patriot aura."""
        sp = en.spec
        hp_ratio = en.hp / max(1.0, en.max_hp)
        atk_m = 1.0
        def_m = 1.0
        def_flat_add = 0.0
        res_m = 1.0
        aspd_v = float(sp.attack_speed)
        spd_v = float(sp.move_speed)
        if en.prism_debuff_left > 0.0 and runes.prism_enemy_aspd_debuff < 0.0:
            aspd_v += float(runes.prism_enemy_aspd_debuff)
        if en.courage_left > 0.0:
            aspd_v += float(sp.courage_aspd)
            spd_v += float(sp.courage_ms)
        if runes.mujica_light_env and not _is_mujica_lit(en.row, en.col, t):
            aspd_v += float(runes.mujica_enemy_aspd_buff)
            spd_v += float(runes.mujica_enemy_ms_buff)
        bat_base = float(sp.base_attack_time)

        if sp.has_phase_revive and not en.revived_once:
            # Phase 1 stance (e.g., Patriot Marching Stance: +200% DEF, +100% RES, +50% ATK!)
            atk_m += float(sp.phase1_atk_bonus)
            def_m += float(sp.phase1_def_bonus)
            res_m += float(sp.phase1_res_bonus)
        elif en.revived_once:
            atk_m += float(sp.phase_revive_atk_bonus)
            def_m = max(0.1, def_m + float(sp.phase2_def_bonus))
            def_flat_add += float(sp.phase2_def_flat_bonus)
            res_m = max(0.0, res_m + float(sp.phase2_res_bonus))
            aspd_v = max(20.0, aspd_v + float(sp.phase2_aspd_bonus))
            spd_v = max(0.05, spd_v + float(sp.phase2_move_speed_bonus))
            bat_base = max(0.5, bat_base + float(sp.phase2_bat_delta))

        # Originium Altar (`trap_011_ore`) shockwave enhancements (Guerrilla units!)
        if en.altar_enhanced:
            atk_m += float(sp.altar_buff_atk_pct)
            aspd_v = max(20.0, aspd_v + float(sp.altar_buff_aspd))
            spd_v = max(0.05, spd_v + float(sp.altar_buff_move_speed))

        # Patriot battlefield-wide Guerrilla buff aura (+20% ATK, +200 DEF to other enemies while Patriot is alive)
        if en.eid not in global_enemy_aura_source_eids:
            atk_m += global_enemy_atk_aura_pct
            def_flat_add += global_enemy_def_aura_flat
        # Sarkaz Sentinel Alert buff (+ATK/+DEF to all enemies) & Dormant awake speed boost
        if sentinel_alerted:
            atk_m += sentinel_alert_atk_pct
            def_m += sentinel_alert_def_pct
        if en.dormant_awake and sp.dormant_awake_speed_mult > 1.0:
            spd_v = max(0.05, spd_v * float(sp.dormant_awake_speed_mult))

        # Devourer active buff while holding a swallowed operator (e.g., Sarkaz Rot Eater +700 DEF, -30% move speed)
        if en.devoured_ally_uid >= 0:
            def_flat_add += float(sp.devour_def_bonus)
            spd_v = max(0.05, spd_v * max(0.10, 1.0 + float(sp.devour_move_speed_delta)))

        if sp.enrage_hp_ratio > 0.0 and hp_ratio <= sp.enrage_hp_ratio:
            atk_m += float(sp.enrage_atk_bonus)
        if hp_ratio <= 0.5:
            # Half-HP defensive stance (e.g., Talulah +100% DEF / +80% RES below 50% HP!)
            def_m += float(sp.halfhp_def_bonus)
            res_m += float(sp.halfhp_res_bonus)

        eff_atk = max(0.0, float(sp.atk) * atk_m)
        if en.necrosis_left > 0.0:
            eff_atk *= 0.50  # Necrosis elemental burst: -50% enemy ATK!
        eff_def = max(0.0, float(sp.defense) * def_m + def_flat_add)
        if runes.enemy_cancelable_def_buff > 0.0 and (
            en.altar_enhanced
            or sentinel_alerted
            or (sp.enrage_hp_ratio > 0.0 and hp_ratio <= sp.enrage_hp_ratio)
            or en.souls_absorbed > 0
        ):
            eff_def += float(runes.enemy_cancelable_def_buff)
        if en.def_res_stripped:
            eff_def = 0.0
        else:
            eff_def *= max(0.05, en.def_perm_mult)
        if en.shred_left > 0.0:
            eff_def = max(0.0, (eff_def - en.def_shred_flat) * max(0.0, 1.0 - en.def_shred_pct))
        refrac = (
            float(sp.refraction_res)
            if (
                en.silenced_left <= 0.0
                and en.stun_left <= 0.0
                and en.frozen_left <= 0.0
                and en.sleep_left <= 0.0
                and en.levitate_left <= 0.0
            )
            else 0.0
        )
        eff_res = 0.0 if en.def_res_stripped else (float(sp.magic_resistance) * res_m + refrac)
        if en.shred_left > 0.0:
            eff_res = max(0.0, (eff_res - en.res_shred_flat) * max(0.0, 1.0 - en.res_shred_pct))
        if en.frozen_left > 0.0:
            eff_res = max(0.0, eff_res - 15.0)
        if en.burn_res_debuff_left > 0.0:
            eff_res = max(0.0, eff_res - 20.0)
        eff_res = min(95.0, max(0.0, eff_res))
        if en.cold_left > 0.0:
            aspd_v = max(20.0, aspd_v - 30.0)
        _ht_aspd, _ = _active_tide_info()
        if _ht_aspd and sp.motion != "FLY":
            aspd_v = max(20.0, aspd_v - 60.0)
        if en.barrier_hp > 0.0 and sp.barrier_aspd_bonus > 0.0:
            aspd_v = max(20.0, aspd_v + float(sp.barrier_aspd_bonus))
        eff_bat = max(0.35, bat_base / max(0.2, aspd_v / 100.0))
        return (eff_atk, eff_def, eff_res, eff_bat, spd_v)

    def _apply_enemy_hp_loss(en: _EnemyUnit, dmg: float, *, hits: float = 1.0, is_dot: bool = False) -> None:
        if dmg <= 0.0:
            return
        if en.ember_hp_left > 0:
            if not is_dot:
                en.ember_hp_left -= max(1, int(round(hits)))
                if en.ember_hp_left <= 0:
                    en.ember_hp_left = 0
                    en.revived_once = True
                    en.hp = 0.0
            return
        if en.spec.takes_one_damage_per_hit:
            en.hp -= min(dmg, hits) if is_dot else hits
        else:
            en.hp -= dmg

    def _arm_boom(source: _EnemyUnit, strong: bool) -> None:
        aura = source.spec.boom_aura
        eff_atk = _enemy_eff_stats(source)[0]
        source.hp = 0.0  # The standard death pass handles kill counts and DP.
        if aura and source.silenced_left <= 0.0:
            pending_booms.append((t + aura.delay_sec, source, aura.strong if strong else aura.normal, eff_atk))

    def _find_boom_contact(
        source: _EnemyUnit,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
    ) -> tuple[float, float, float] | None:
        """Sweep the movement segment for contact with a valid ally, returning `(u, hx, hy)`."""
        aura = source.spec.boom_aura
        if aura is None or source.invisible or source.hp <= 0.0:
            return None
        first = math.inf
        for ally in deployed_allies:
            if (
                not ally.deployed
                or ally.hp <= 0
                or ally.is_trap
                or ally.is_skadi2_seaborn
                or ally.devoured_by_eid >= 0
                or ally.skill_invuln_left > 0.0
            ):
                continue
            hit = _segment_circle_entry(x0, y0, x1, y1, ally.hint.col, ally.hint.row, aura.trigger_radius)
            if hit:
                first = min(first, hit[0])
        if first == math.inf:
            return None
        # Use the entry point, not the radial displacement used for blocking.
        return (first, x0 + first * (x1 - x0), y0 + first * (y1 - y0))

    def _resolve_boom_tracks(
        tracks: list[dict[str, Any]],
        finish_route_end: Any,
    ) -> None:
        # Resolve opposite-color pair collisions and ally contacts over the same tick by earliest `u`.
        pair_hits: list[tuple[float, int, int]] = []
        for i, ta in enumerate(tracks):
            a: _EnemyUnit = ta["enemy"]
            if not ta["can_pair"] or not a.alive or a.hp <= 0.0 or a.invisible:
                continue
            left = a.spec.boom_aura
            a_max_u = ta["ally_hit"][0] if ta["ally_hit"] is not None else 1.0
            for j in range(i + 1, len(tracks)):
                tb = tracks[j]
                b: _EnemyUnit = tb["enemy"]
                if not tb["can_pair"] or not b.alive or b.hp <= 0.0 or b.invisible:
                    continue
                right = b.spec.boom_aura
                if left.prefab_key != right.prefab_key or left.yin_yang == right.yin_yang:
                    continue
                max_u = min(a_max_u, tb["ally_hit"][0] if tb["ally_hit"] is not None else 1.0)
                hit = _segment_circle_entry(
                    ta["sx"] - tb["sx"],
                    ta["sy"] - tb["sy"],
                    ta["ex"] - tb["ex"],
                    ta["ey"] - tb["ey"],
                    0.0,
                    0.0,
                    max(left.pair_radius, right.pair_radius),
                )
                if hit and hit[0] <= max_u + 1e-9:
                    pair_hits.append((min(hit[0], max_u), i, j))

        pair_hits.sort(key=lambda item: (item[0], item[1], item[2]))
        armed_u: list[float | None] = [None] * len(tracks)
        for u, i, j in pair_hits:
            if (armed_u[i] is not None and u > armed_u[i] + 1e-6) or (
                armed_u[j] is not None and u > armed_u[j] + 1e-6
            ):
                continue
            for idx in (i, j):
                if armed_u[idx] is None:
                    tr = tracks[idx]
                    unit: _EnemyUnit = tr["enemy"]
                    if unit.alive and unit.hp > 0.0:
                        armed_u[idx] = u
                        unit.col = tr["sx"] + u * (tr["ex"] - tr["sx"])
                        unit.row = tr["sy"] + u * (tr["ey"] - tr["sy"])
                        _arm_boom(unit, strong=True)

        for idx, tr in enumerate(tracks):
            if armed_u[idx] is not None:
                continue
            unit = tr["enemy"]
            if not unit.alive or unit.hp <= 0.0:
                continue
            if tr["ally_hit"] is not None:
                _, hx, hy = tr["ally_hit"]
                unit.col = hx
                unit.row = hy
                _arm_boom(unit, strong=False)
            elif tr["deferred_end"]:
                finish_route_end(unit)

    routes_live: dict[int, SimRoute] = dict(schedule.routes)
    detoured_route_indices: set[int] = set()

    def _reroute_steps_around_crates(
        orig_steps: tuple[SimRouteStep, ...],
        start_idx: int,
        start_xy_override: tuple[int, int] | None,
        crate_tiles: set[tuple[int, int]],
        force_recompute: bool = False,
    ) -> tuple[SimRouteStep, ...] | None:
        rem = orig_steps[start_idx:]
        if len(rem) < 2:
            return None
        anchors: list[int] = [0]
        for i in range(1, len(rem) - 1):
            st = rem[i]
            if st.teleport_jump and (i - 1) > anchors[-1]:
                anchors.append(i - 1)
            if st.is_checkpoint or st.wait_sec > 0.0 or st.wait_until_play_time > 0.0 or st.teleport_jump:
                if (int(round(st.row)), int(round(st.col))) not in crate_tiles:
                    if i > anchors[-1]:
                        anchors.append(i)
        if rem[-1].teleport_jump and (len(rem) - 2) > anchors[-1]:
            anchors.append(len(rem) - 2)
        if (len(rem) - 1) > anchors[-1]:
            anchors.append(len(rem) - 1)

        out_steps: list[SimRouteStep] = []
        for ai in range(len(anchors) - 1):
            i0 = anchors[ai]
            i1 = anchors[ai + 1]
            seg = rem[i0 : i1 + 1]
            a0 = seg[0]
            a1 = seg[-1]
            is_live_start = ai == 0 and start_xy_override is not None
            p0 = start_xy_override if is_live_start else (int(round(a0.col)), int(round(a0.row)))
            p1 = (int(round(a1.col)), int(round(a1.row)))
            w0 = 0.0 if is_live_start else a0.wait_sec
            wu0 = 0.0 if is_live_start else a0.wait_until_play_time

            if a1.teleport_jump and len(seg) == 2:
                sub = [
                    SimRouteStep(
                        float(p0[0]),
                        float(p0[1]),
                        wait_sec=w0,
                        wait_until_play_time=wu0,
                        is_checkpoint=(False if is_live_start else a0.is_checkpoint),
                    ),
                    a1,
                ]
            else:
                seg_hits = any((int(round(s.row)), int(round(s.col))) in crate_tiles for s in seg)
                if (not force_recompute) and (not seg_hits) and (not is_live_start or p0 == (int(round(a0.col)), int(round(a0.row)))):
                    sub = list(seg)
                    if is_live_start:
                        sub[0] = SimRouteStep(
                            float(p0[0]),
                            float(p0[1]),
                            wait_sec=0.0,
                            wait_until_play_time=0.0,
                            is_checkpoint=False,
                        )
                else:
                    new_pts = _find_ground_path(grid, p0, p1, allow_diagonal=True, extra_blocked=crate_tiles)
                    if len(new_pts) < 2 or new_pts[-1] != p1:
                        return None
                    sub = []
                    for k, pt in enumerate(new_pts):
                        if k == 0:
                            sub.append(
                                SimRouteStep(
                                    float(pt[0]),
                                    float(pt[1]),
                                    wait_sec=w0,
                                    wait_until_play_time=wu0,
                                    is_checkpoint=(False if is_live_start else a0.is_checkpoint),
                                )
                            )
                        elif k == len(new_pts) - 1:
                            sub.append(
                                SimRouteStep(
                                    float(pt[0]),
                                    float(pt[1]),
                                    wait_sec=a1.wait_sec,
                                    teleport_jump=a1.teleport_jump,
                                    wait_until_play_time=a1.wait_until_play_time,
                                    is_checkpoint=a1.is_checkpoint,
                                )
                            )
                        else:
                            sub.append(SimRouteStep(float(pt[0]), float(pt[1])))
            if not out_steps:
                out_steps.extend(sub)
            else:
                out_steps.extend(sub[1:])
        return tuple(out_steps) if len(out_steps) >= 2 else None

    # Lone Trail (`act25side`): Gravity Controller (`trap_121_gractrl`), Planetary Debris (`enemy_1334_ristar`) roadblocks & Gravity Sensors (`tile_grvtybtn`)
    _GRAV_VECS = ((0, 1), (1, 0), (0, -1), (-1, 0))  # 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
    _AK_TO_SIM_DIR = {0: 3, 1: 0, 2: 1, 3: 2}
    gravity_dir = -1
    for _gd in battle_devices:
        if _gd.device_id == "trap_121_gractrl" and _gd.active:
            gravity_dir = int(_gd.direction) % 4
            break
    debris_positions: list[tuple[int, int]] = []
    if gravity_dir >= 0:
        for _sp_r in schedule.spawns:
            if _sp_r.spawn_time <= 1.0 and _sp_r.enemy.enemy_id == "enemy_1334_ristar":
                _rt_r = schedule.routes.get(_sp_r.route_index)
                if _rt_r and _rt_r.steps:
                    _dr0 = max(0, min(rows - 1, int(round(_rt_r.steps[0].row))))
                    _dc0 = max(0, min(cols - 1, int(round(_rt_r.steps[0].col))))
                    debris_positions.append((_dr0, _dc0))

    def _slide_debris(gdir: int) -> None:
        if gdir < 0 or not debris_positions:
            return
        gdr, gdc = _GRAV_VECS[gdir % 4]
        order = sorted(
            range(len(debris_positions)),
            key=lambda i: -(debris_positions[i][0] * gdr + debris_positions[i][1] * gdc),
        )
        occupied: set[tuple[int, int]] = set()
        traversed: list[tuple[int, int]] = []
        new_pos: list[tuple[int, int]] = list(debris_positions)
        for idx_d in order:
            r_d, c_d = new_pos[idx_d]
            while True:
                nr_d, nc_d = r_d + gdr, c_d + gdc
                if (
                    0 <= nr_d < rows
                    and 0 <= nc_d < cols
                    and grid[nr_d][nc_d].tile_key in ("tile_ristar_road", "tile_ristar_road_forbidden")
                    and (nr_d, nc_d) not in occupied
                ):
                    r_d, c_d = nr_d, nc_d
                    if (r_d, c_d) not in traversed:
                        traversed.append((r_d, c_d))
                else:
                    break
            new_pos[idx_d] = (r_d, c_d)
            occupied.add((r_d, c_d))
        debris_positions[:] = new_pos
        if t > 0.0 and traversed:
            _hit_dr: set[int] = set()
            for _tr, _tc in traversed:
                for _ed in enemies:
                    if _ed.alive and (not _ed.spec.is_untargetable) and (not _ed.invisible) and _ed.revive_invuln <= 0.0 and _ed.eid not in _hit_dr:
                        if math.hypot(_ed.row - _tr, _ed.col - _tc) <= 0.85:
                            _hit_dr.add(_ed.eid)
                            _d_dmg = 750.0 if _ed.spec.enemy_id.startswith("enemy_1543_cstlrs") else 1500.0
                            _damage_enemy(_ed, _d_dmg, "TRUE")
                            if not _ed.spec.stun_immune:
                                _ed.stun_left = max(_ed.stun_left, 3.0)

    has_carnival_env = bool(runes.carnival_env) or any(
        cell.tile_key in ("tile_cnvfuse", "tile_cnvfuse_fbd")
        for row_cells in grid
        for cell in row_cells
    ) or any(d.device_id == "trap_186_cnvfwks" for d in battle_devices)
    _fuse_idxs = [
        int(round(float((cell.blackboard or {}).get("line_inedex", (cell.blackboard or {}).get("line_index", -1.0)))))
        for row_cells in grid
        for cell in row_cells
        if cell.tile_key in ("tile_cnvfuse", "tile_cnvfuse_fbd")
        and float((cell.blackboard or {}).get("line_inedex", (cell.blackboard or {}).get("line_index", -1.0))) >= 0
    ]
    carnival_start_t = max(15.0, min(45.0, (max(_fuse_idxs) + 1) * 2.5)) if _fuse_idxs else 20.0
    steam_grid: dict[tuple[int, int], int] = {}
    steam_fountain_cells: set[tuple[int, int]] = set()
    for _sd in battle_devices:
        if _sd.device_id == "trap_122_stmpq" and _sd.active:
            for _dr_s, _dc_s in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                _nr_s, _nc_s = _sd.row + _dr_s, _sd.col + _dc_s
                if 0 <= _nr_s < rows and 0 <= _nc_s < cols:
                    steam_fountain_cells.add((_nr_s, _nc_s))
                    steam_grid[(_nr_s, _nc_s)] = 1

    def _paint_steam(r_s: int, c_s: int, st_val: int) -> None:
        if not (0 <= r_s < rows and 0 <= c_s < cols):
            return
        if st_val == 2 and (r_s, c_s) in steam_fountain_cells:
            return
        prev_st = steam_grid.get((r_s, c_s), 0)
        steam_grid[(r_s, c_s)] = st_val
        if st_val == 2 and prev_st not in (1, 2) and runes.steam_env:
            _b_dmg = float(runes.steam_pink_ally_dps) * 5.0 if runes.steam_pink_ally_dps > 0.0 else 250.0
            _b_ep = max(0.0, float(runes.steam_pink_ep))
            for _al_pb in allies:
                if _al_pb.deployed and (not _al_pb.is_trap) and _al_pb.skill_invuln_left <= 0.0 and _al_pb.devoured_by_eid < 0:
                    if _al_pb.hint.row == r_s and _al_pb.hint.col == c_s:
                        _apply_damage_to_ally(_al_pb, _b_dmg, "ARTS", cur_t=t, ep_buildup=_b_ep, ep_type="BURN")

    def _is_in_beacon_zone(r_b: float, c_b: float) -> bool:
        return any(
            eb.alive and eb.spec.is_storm_beacon and math.hypot(eb.row - r_b, eb.col - c_b) <= 2.2
            for eb in enemies
        )

    def _apply_highland_hit(en_h: _EnemyUnit) -> None:
        if en_h.spec.is_untargetable or (not en_h.alive) or en_h.revive_invuln > 0.0:
            return
        if en_h.spec.highland_hit_dmg > 0.0:
            _, _hdef, _hres, _, _ = _enemy_eff_stats(en_h)
            _damage_enemy(en_h, _calc_damage(en_h.spec.highland_hit_dmg, "PHYSICAL", _hdef, _hres), "PHYSICAL")
        if en_h.spec.highland_hit_strip_def:
            en_h.def_res_stripped = True
            en_h.bind_left = max(en_h.bind_left, 5.0)

    _DIR_VECS_G6 = ((0, 1), (1, 0), (0, -1), (-1, 0))

    def _tile_elev(r_e: int, c_e: int) -> int:
        if 0 <= r_e < rows and 0 <= c_e < cols:
            cl_e = grid[r_e][c_e]
            if cl_e.height_type == "HIGHLAND" or cl_e.tile_key in ("tile_wall", "tile_forbidden", "tile_passable_wall", "tile_passable_wall_forbidden"):
                return 1
        return 0

    def _ally_yinyang(al_y: _AllyUnit) -> int:
        if 0 <= al_y.hint.row < rows and 0 <= al_y.hint.col < cols:
            yy = grid[al_y.hint.row][al_y.hint.col].yin_yang
            if yy is not None:
                return int(yy)
        return -1

    def _trigger_avalanche_lane(r0: int, c0: int, d_av: int) -> None:
        dr_a, dc_a = _DIR_VECS_G6[d_av % 4]
        pdr_a, pdc_a = -dc_a, dr_a
        e_raw = max(1.0, float(runes.avalanche_enemy_dmg))
        c_fail = max(0.0, float(runes.avalanche_char_dmg_fail))
        c_ok = max(0.0, float(runes.avalanche_char_dmg_ok))
        st_s = max(0.0, float(runes.avalanche_stun_sec))
        c_sp = max(0.0, float(runes.avalanche_char_sp))
        hit_e: set[int] = set()
        hit_a: set[int] = set()
        shelter_step: list[int | None] = [None, None, None]
        step_k = 0
        sr_a, sc_a = r0, c0
        while 0 <= sr_a < rows and 0 <= sc_a < cols:
            for po_a in (-1, 0, 1):
                l_idx = po_a + 1
                if shelter_step[l_idx] is not None and step_k > shelter_step[l_idx]:  # type: ignore[operator]
                    continue
                zr_a, zc_a = sr_a + pdr_a * po_a, sc_a + pdc_a * po_a
                if not (0 <= zr_a < rows and 0 <= zc_a < cols):
                    continue
                for _sh_d in battle_devices:
                    if _sh_d.active and (not _sh_d.triggered) and _sh_d.device_id == "trap_269_xdmac3" and _sh_d.row == zr_a and _sh_d.col == zc_a:
                        shelter_step[l_idx] = step_k
                        _sh_d.triggered = True
                        _sh_d.active = False
                for _ea in enemies:
                    if _ea.alive and (not _ea.invisible) and _ea.revive_invuln <= 0.0 and _ea.eid not in hit_e:
                        if math.hypot(_ea.row - zr_a, _ea.col - zc_a) <= 0.85:
                            hit_e.add(_ea.eid)
                            if _ea.spec.avalanche_shelter_behind:
                                shelter_step[l_idx] = step_k
                            _damage_enemy(_ea, e_raw, "TRUE")
                            if (not _ea.spec.stun_immune) and st_s > 0.0:
                                _ea.stun_left = max(_ea.stun_left, st_s)
                            if _ea.alive and _ea.spec.mass_level <= 4:
                                eff_f_av = 3 - _ea.spec.mass_level
                                if eff_f_av >= -1:
                                    _spd_av = max(2.2, 4.5 + eff_f_av * 2.0)
                                    _ea.shift_vx = dc_a * _spd_av
                                    _ea.shift_vy = dr_a * _spd_av
                                    _ea.unbalance_left = max(_ea.unbalance_left, 0.8)
                                    _ea.shift_is_pull = False
                for _al_a in allies:
                    if _al_a.deployed and (not _al_a.is_trap) and _al_a.hint.row == zr_a and _al_a.hint.col == zc_a and _al_a.uid not in hit_a:
                        hit_a.add(_al_a.uid)
                        on_plat = any(
                            dp_d.active and dp_d.device_id == "trap_264_xdplat"
                            and abs(dp_d.row - zr_a) <= 1 and abs(dp_d.col - zc_a) <= 1
                            for dp_d in battle_devices
                        )
                        is_hl = grid[zr_a][zc_a].height_type == "HIGHLAND"
                        nr_av, nc_av = zr_a + dr_a, zc_a + dc_a
                        dest_open = (
                            0 <= nr_av < rows
                            and 0 <= nc_av < cols
                            and grid[nr_av][nc_av].tile_key not in ("tile_wall", "tile_forbidden", "tile_hole")
                            and str(grid[nr_av][nc_av].passable_mask).upper() != "FLY_ONLY"
                            and not any(
                                _oa.deployed and (not _oa.is_trap) and _oa.hint.row == nr_av and _oa.hint.col == nc_av
                                for _oa in allies
                            )
                        )
                        if on_plat or is_hl or dest_open:
                            _apply_damage_to_ally(_al_a, c_ok, "TRUE", cur_t=t)
                            if _al_a.hp > 0.0 and c_sp > 0.0 and _al_a.sp_cost > 0.0 and _al_a.skill_left <= 0.0 and not _al_a.infinite_on:
                                _al_a.sp = min(_al_a.sp_cost * max(1, _al_a.max_charges), _al_a.sp + c_sp)
                        else:
                            _apply_damage_to_ally(_al_a, c_fail, "TRUE", cur_t=t)
                            if _al_a.hp > 0.0 and st_s > 0.0:
                                _al_a.stun_left = max(_al_a.stun_left, st_s)
            sr_a += dr_a
            sc_a += dc_a
            step_k += 1

    fate_score = float(runes.fate_init_score)
    fate_next_threshold = max(50.0, float(runes.fate_total_score))
    debris_push_cds: list[float] = [0.0] * len(debris_positions)
    toxic_polluted_timers: dict[tuple[int, int], float] = {}
    avalanche_gauges: list[float] = [0.0] * len(battle_devices)
    avalanche_cds: list[float] = [0.0] * len(battle_devices)
    sleep_statue_awoken: list[bool] = [False] * len(battle_devices)
    miner_spawn_cds: list[float] = [5.0] * len(battle_devices)
    miners_live: list[dict[str, Any]] = []
    mcreep_route_obj = None
    _mc_evs = schedule.branch_spawns.get("mcreep_route") or []
    if _mc_evs:
        mcreep_route_obj = schedule.routes.get(_mc_evs[0].route_index)
    max_dp_ceil = (
        float(runes.dynamic_max_cost_ceil)
        if runes.dynamic_max_cost_ceil > runes.dynamic_max_cost_init > 0.0
        else max_dp
    )
    char_limit_bonus = 0

    def _add_fate_score(amt: float) -> None:
        nonlocal fate_score, fate_next_threshold, fate_blessing_left
        if (not runes.fate_env) or amt <= 0.0:
            return
        fate_score += amt
        while fate_score >= fate_next_threshold:
            fate_next_threshold += max(50.0, float(runes.fate_total_score))
            fate_blessing_left = max(10.0, float(runes.fate_duration))
            for _fa in allies:
                if _fa.deployed and (not _fa.is_trap) and _fa.skill_left <= 0.0 and not _fa.infinite_on and _fa.sp_cost > 0.0:
                    _fa.sp = min(_fa.sp_cost * max(1, _fa.max_charges), _fa.sp + float(runes.fate_sp_bonus))
                elif (not _fa.deployed) and _fa.cooldown_left > 0.0:
                    _fa.cooldown_left *= max(0.05, min(1.0, float(runes.fate_respawn_mult)))

    def _trigger_fate_puck(r0: int, c0: int, d_fk: int) -> None:
        dr_f, dc_f = _DIR_VECS_G6[d_fk % 4]
        sr_f, sc_f = r0, c0
        hit_any = False
        while 0 <= sr_f < rows and 0 <= sc_f < cols:
            _cl_f = grid[sr_f][sc_f]
            if _cl_f.tile_key in ("tile_wall", "tile_forbidden") and (sr_f != r0 or sc_f != c0):
                break
            for _ef in enemies:
                if _ef.alive and (not _ef.spec.is_untargetable) and math.hypot(_ef.row - sr_f, _ef.col - sc_f) <= 0.85:
                    hit_any = True
                    if _ef.hole_timer > 0.0 and not _ef.hole_awake:
                        _ef.hole_timer = 0.0
                        _ef.hole_awake = True
                    if _ef.spec.stun_after_shift_sec > 0.0 and not _ef.spec.stun_immune:
                        _ef.stun_left = max(_ef.stun_left, _ef.spec.stun_after_shift_sec)
                    if _ef.spec.shift_breaks_shield_def_pct > 0.0:
                        _ef.barrier_hp = 0.0
                        _ef.def_perm_mult = min(_ef.def_perm_mult, max(0.05, 1.0 - _ef.spec.shift_breaks_shield_def_pct))
            sr_f += dr_f
            sc_f += dc_f
        if hit_any:
            _add_fate_score(20.0)
    has_camera_dev = any(d.device_id == "trap_247_crfilm" for d in battle_devices)
    has_terrain_dmg_ctrl = any(d.device_id == "trap_103_ymdgct" for d in battle_devices)
    has_fountain_dev = any(d.device_id == "trap_279_pirene" for d in battle_devices)
    fragrance_tiles: set[tuple[int, int]] = set()
    def _current_audio_mode(cur_t_a: float) -> int:
        if not runes.audio_phases:
            return 0
        acc_a = 0.0
        for _am, _ad in runes.audio_phases:
            acc_a += _ad
            if cur_t_a < acc_a:
                return int(_am)
        return int(runes.audio_phases[-1][0])

    def _is_mujica_lit(r_m: float, c_m: float, cur_t_m: float) -> bool:
        if not runes.mujica_light_env:
            return False
        dur_m = max(10.0, float(runes.mujica_light_duration))
        ang = 2.0 * math.pi * ((cur_t_m % dur_m) / dur_m)
        cr_m = (rows - 1) * 0.5
        cc_m = (cols - 1) * 0.5
        return ((c_m - cc_m) * math.cos(ang) + (r_m - cr_m) * math.sin(ang)) >= 0.0

    print_timer = float(runes.print_init_cd) if runes.print_env else 0.0
    cleaned_creep_tiles: set[tuple[int, int]] = set()
    active_creep_tiles: set[tuple[int, int]] = {
        (r_c, c_c)
        for r_c in range(rows)
        for c_c in range(cols)
        if grid[r_c][c_c].tile_key in ("tile_creep", "tile_creepf") and grid[r_c][c_c].creep_init
    }
    _all_creep_tiles: set[tuple[int, int]] = {
        (r_c, c_c)
        for r_c in range(rows)
        for c_c in range(cols)
        if grid[r_c][c_c].tile_key in ("tile_creep", "tile_creepf")
    }
    _has_creep_ctrl = any(d.device_id == "trap_061_creep" for d in battle_devices)
    for _dc_cr in battle_devices:
        if _dc_cr.active and _dc_cr.device_id == "trap_061_creep" and (_dc_cr.row, _dc_cr.col) in _all_creep_tiles:
            active_creep_tiles.add((_dc_cr.row, _dc_cr.col))
    if _all_creep_tiles and (not active_creep_tiles) and (not _has_creep_ctrl):
        # Compatibility fallback ONLY for synthetic unit-test maps without trap_061_creep
        active_creep_tiles = set(_all_creep_tiles)
    _creep_cds = [
        float(grid[r_c][c_c].creep_spread_cd)
        for (r_c, c_c) in _all_creep_tiles
        if grid[r_c][c_c].creep_spread_cd > 0.0
    ]
    creep_spread_cd = min(_creep_cds) if _creep_cds else (15.0 if _all_creep_tiles else 0.0)
    creep_spread_timer = creep_spread_cd
    polluted_farm_tiles: set[tuple[int, int]] = {
        (r_p, c_p)
        for (r_p, c_p) in runes.farm_init_polluted
        if 0 <= r_p < rows and 0 <= c_p < cols
    }
    waterproof_tiles: set[tuple[int, int]] = {
        (d_wp.row, d_wp.col)
        for d_wp in battle_devices
        if d_wp.active and d_wp.device_id == "trap_040_canoe" and d_wp.row >= 0 and d_wp.col >= 0
    }
    camera_zone_tiles: set[tuple[int, int]] = set()
    broken_woodrd_tiles: set[tuple[int, int]] = {
        (r_w, c_w)
        for r_w in range(rows)
        for c_w in range(cols)
        if grid[r_w][c_w].tile_key == "tile_woodrd"
        and float((grid[r_w][c_w].blackboard or {}).get("dynamic", 1.0)) <= 0.0
    }

    def _is_active_creep(r_c: int, c_c: int) -> bool:
        return (r_c, c_c) in active_creep_tiles and (r_c, c_c) not in cleaned_creep_tiles

    def _reroute_for_crates() -> None:
        crate_tiles = {
            (d.row, d.col)
            for d in battle_devices
            if d.active
            and (not d.triggered)
            and d.device_id in _ROADBLOCK_DEVICE_IDS
        }
        if debris_positions:
            crate_tiles.update(debris_positions)
        if broken_woodrd_tiles:
            crate_tiles.update(broken_woodrd_tiles)
        # 1) Reroute template routes from ORIGINAL base routes so opened pillars/moved debris unblock cleanly!
        detoured_route_indices.clear()
        for r_idx, rt_base in schedule.routes.items():
            if rt_base.motion_mode != "WALK" or len(rt_base.steps) < 2:
                routes_live[r_idx] = rt_base
                continue
            if (not crate_tiles) or (
                not any((int(round(st_p.row)), int(round(st_p.col))) in crate_tiles for st_p in rt_base.steps)
            ):
                routes_live[r_idx] = rt_base
                continue
            new_steps = _reroute_steps_around_crates(rt_base.steps, 0, None, crate_tiles)
            if new_steps is not None:
                routes_live[r_idx] = SimRoute(
                    motion_mode="WALK",
                    steps=new_steps,
                    cum_dist_from_end=_compute_route_cum_dist(new_steps),
                    ends_at_defense_goal=rt_base.ends_at_defense_goal,
                )
                detoured_route_indices.add(r_idx)
            else:
                routes_live[r_idx] = rt_base
        # 2) Reroute live enemies: handle both newly blocked routes AND unblocked/retreated crates!
        for en_r in enemies:
            if not en_r.alive or en_r.route.motion_mode != "WALK" or en_r.invisible:
                continue
            rem_steps = en_r.route.steps[en_r.step_idx :]
            if len(rem_steps) < 2:
                continue
            hits_crate = bool(crate_tiles) and any(
                (int(round(st_p.row)), int(round(st_p.col))) in crate_tiles for st_p in rem_steps[1:]
            )
            if (not hits_crate) and (not en_r.was_detoured):
                continue
            cur_xy = (int(round(en_r.col)), int(round(en_r.row)))
            new_steps = _reroute_steps_around_crates(
                en_r.route.steps,
                en_r.step_idx,
                cur_xy,
                crate_tiles,
                force_recompute=en_r.was_detoured,
            )
            if new_steps is not None:
                en_r.route = SimRoute(
                    motion_mode="WALK",
                    steps=new_steps,
                    cum_dist_from_end=_compute_route_cum_dist(new_steps),
                    ends_at_defense_goal=en_r.route.ends_at_defense_goal,
                )
                en_r.step_idx = 0
                en_r.was_detoured = bool(crate_tiles)

    if gravity_dir >= 0 and debris_positions:
        _slide_debris(gravity_dir)
    if (
        any(d.active and (not d.triggered) and d.device_id in _ROADBLOCK_DEVICE_IDS for d in battle_devices)
        or bool(debris_positions)
        or bool(broken_woodrd_tiles)
    ):
        _reroute_for_crates()

    while t <= max_t and life_points > 0:
        # 1) DP regeneration & redeploy cooldown ticks for all off-field units
        dp = min(max_dp, dp + dp_rate * dt)
        for u in allies:
            if not u.deployed and u.cooldown_left > 0.0:
                u.cooldown_left = max(0.0, u.cooldown_left - dt)
                if u.cooldown_left <= 1e-6:
                    u.cooldown_left = 0.0

        # 2) Spawn scheduled enemies (with authentic dynamic wave gating when stage has multiple waves)
        if use_dynamic_waves:
            # Check if current wave finished spawning and should unlock next wave
            if not wave_spawns_done:
                if next_spawn_idx >= scheduled_spawns_count or schedule.spawns[next_spawn_idx].wave_idx > active_wave_idx:
                    wave_spawns_done = True
                    wave_done_at_t = t
            if wave_spawns_done and next_spawn_idx < scheduled_spawns_count:
                cur_ws = wave_spec_by_idx.get(active_wave_idx, SimWaveSpec(active_wave_idx))
                wave_alive = any(
                    e.alive and (not e.is_spawned_child) and e.wave_idx <= active_wave_idx
                    for e in enemies
                )
                wait_expired = (
                    cur_ws.max_wait_sec >= 0.0
                    and (t - wave_done_at_t) >= cur_ws.max_wait_sec - 1e-6
                )
                if (not wave_alive) or wait_expired:
                    next_w_idx = schedule.spawns[next_spawn_idx].wave_idx
                    nxt_ws = wave_spec_by_idx.get(next_w_idx, SimWaveSpec(next_w_idx))
                    active_wave_idx = next_w_idx
                    wave_start_t = t + cur_ws.post_delay + nxt_ws.pre_delay
                    wave_spawns_done = False
                    rem_rel = max(
                        (sp.rel_spawn_time for sp in schedule.spawns[next_spawn_idx:] if sp.wave_idx == active_wave_idx),
                        default=0.0,
                    )
                    max_t = max(max_t, min(2200.0, wave_start_t + rem_rel + 180.0))

            while next_spawn_idx < scheduled_spawns_count:
                sp_ev = schedule.spawns[next_spawn_idx]
                if sp_ev.wave_idx > active_wave_idx:
                    break
                if wave_start_t + sp_ev.rel_spawn_time > t + 1e-6:
                    break
                next_spawn_idx += 1
                rt = routes_live.get(sp_ev.route_index)
                if rt is None or not rt.steps:
                    continue
                s0 = rt.steps[0]
                _spawn_enemy_unit(
                    sp_ev.enemy,
                    rt,
                    col=s0.col,
                    row=s0.row,
                    step_idx=0,
                    wave_idx=sp_ev.wave_idx,
                    wait_left=s0.wait_sec,
                    wait_until_play_time=s0.wait_until_play_time,
                    was_detoured=(sp_ev.route_index in detoured_route_indices),
                )
                if sp_ev.enemy.level_type == "BOSS":
                    events.append(
                        SimEvent(round(t, 1), "BOSS_SPAWN", sp_ev.enemy.name, (int(s0.col), int(s0.row)), "보스 출현")
                    )
        else:
            while next_spawn_idx < scheduled_spawns_count and schedule.spawns[next_spawn_idx].spawn_time <= t + 1e-6:
                sp_ev = schedule.spawns[next_spawn_idx]
                next_spawn_idx += 1
                rt = routes_live.get(sp_ev.route_index)
                if rt is None or not rt.steps:
                    continue
                s0 = rt.steps[0]
                _spawn_enemy_unit(
                    sp_ev.enemy,
                    rt,
                    col=s0.col,
                    row=s0.row,
                    step_idx=0,
                    wave_idx=sp_ev.wave_idx,
                    wait_left=s0.wait_sec,
                    wait_until_play_time=s0.wait_until_play_time,
                    was_detoured=(sp_ev.route_index in detoured_route_indices),
                )
                if sp_ev.enemy.level_type == "BOSS":
                    events.append(
                        SimEvent(round(t, 1), "BOSS_SPAWN", sp_ev.enemy.name, (int(s0.col), int(s0.row)), "보스 출현")
                    )

        live_enemies = [e for e in enemies if e.alive]
        enemy_by_eid = {e.eid: e for e in live_enemies}

        # Refresh global allied-enemy buff aura (e.g., Patriot +20% ATK / +200 DEF to all other enemies)
        global_enemy_atk_aura_pct = 0.0
        global_enemy_def_aura_flat = 0.0
        global_enemy_aura_source_eids = set()
        for e_au in live_enemies:
            if e_au.spec.ally_enemy_atk_buff_pct > 0.0 or e_au.spec.ally_enemy_def_buff_flat > 0.0:
                global_enemy_atk_aura_pct = max(global_enemy_atk_aura_pct, float(e_au.spec.ally_enemy_atk_buff_pct))
                global_enemy_def_aura_flat = max(global_enemy_def_aura_flat, float(e_au.spec.ally_enemy_def_buff_flat))
                global_enemy_aura_source_eids.add(e_au.eid)

        # Deploy player stage token cards (e.g., 7-18 `trap_012_mine`: 5 DP, 0 deploy limit, 25s arming!)
        # Do not starve operators of DP: deploy mines immediately if no operator is waiting,
        # or once DP has headroom above the next waiting operator's cost.
        if pending_card_devices:
            nxt_op_wait = _next_waiting_unit()
            op_dp_reserve = float(_effective_deploy_cost(nxt_op_wait)) if nxt_op_wait is not None else 0.0
            still_card: list[tuple[str, int, int, int, int, float]] = []
            crate_added_now = False
            for c_id, c_r, c_c, c_dir, c_cost, c_arm in pending_card_devices:
                occupied_mine = any(
                    d.active and (not d.triggered) and d.row == c_r and d.col == c_c and d.device_id == c_id
                    for d in battle_devices
                )
                eff_reserve = 0.0 if c_id in ("trap_001_crate", "trap_119_rdrepair", "trap_046_oxygen", "trap_049_candle", "trap_040_canoe", "trap_026_inverter") else op_dp_reserve
                if dp >= float(c_cost) + eff_reserve and not occupied_mine:
                    dp -= float(c_cost)
                    new_dev = _BattleDevice(
                        device_id=c_id,
                        alias=f"{c_id}@{c_r},{c_c}",
                        row=c_r,
                        col=c_c,
                        direction=c_dir % 4,
                        active=True,
                        arm_left=c_arm,
                        arm_total=c_arm,
                        is_player_card=True,
                    )
                    battle_devices.append(new_dev)
                    if c_id in _ROADBLOCK_DEVICE_IDS:
                        crate_added_now = True
                    elif c_id in ("trap_060_bouncy", "trap_267_xdmac1", "trap_268_xdmac2", "trap_269_xdmac3", "trap_026_inverter"):
                        pending_instant_devices.append(new_dev)
                    elif c_id == "trap_119_rdrepair":
                        new_dev.triggered = True
                        new_dev.active = False
                        broken_woodrd_tiles.discard((c_r, c_c))
                        crate_added_now = True
                    elif c_id in ("trap_046_oxygen", "trap_040_canoe"):
                        waterproof_tiles.add((c_r, c_c))
                        for _al_w in allies:
                            if _al_w.deployed and _al_w.hint.row == c_r and _al_w.hint.col == c_c and _al_w.tile_aspd_bonus < 0.0:
                                _al_w.tile_aspd_bonus = 0.0
                    events.append(
                        SimEvent(
                            round(t, 1),
                            "DEPLOY",
                            "방해지뢰" if c_id == "trap_012_mine" else c_id,
                            (c_c, c_r),
                            f"방해지뢰 설치 (DP -{c_cost} · 기동 {int(c_arm)}s 대기)" if c_arm > 0 else f"장치 설치 (DP -{c_cost})",
                        )
                    )
                else:
                    still_card.append((c_id, c_r, c_c, c_dir, c_cost, c_arm))
            pending_card_devices = still_card
            if crate_added_now:
                _reroute_for_crates()

        # 2.5) Tactical Retreats (helldrop cycle, Phase-2 redeploy relocation, lane-finished DP refund, vanguard swap-out)
        def _finish_tactical_retreat(u_ret: _AllyUnit, reason_txt: str, *, allow_retire: bool = True) -> None:
            _dismiss_unit(u_ret, enemy_by_eid, voluntary=True, reason=reason_txt, cur_t=t)
            if u_ret.redeploy_hint is not None and not u_ret.relocated_once:
                _relocate_ally_to_hint(u_ret, u_ret.redeploy_hint, stage)
                u_ret.relocated_once = True
                u_ret.permanently_retired = False
            elif allow_retire:
                u_ret.permanently_retired = True

        for a in list(allies):
            if not a.deployed or a.is_trap or a.is_token or a.retreat_policy == "keep":
                continue
            on_field_a = t - a.deployed_at_sec
            # (A) After-skill / fast-redeploy helldrop cycle
            auto_helldrop = a.retreat_policy == "auto" and a.is_fast_redeploy and a.dp_on_hit <= 0.0
            if (a.retreat_policy == "after_skill" or auto_helldrop) and a.has_cast_skill:
                if a.skill_left <= 0.0 and a.ammo_left <= 0 and not a.infinite_on and on_field_a >= 3.0:
                    if not a.blocked_enemy_ids or on_field_a >= max(8.0, a.duration + 2.0):
                        _finish_tactical_retreat(a, "스킬 종료 재배치", allow_retire=False)
                        continue
            # (B) Planned Phase-2 relocation or explicit `lane_clear` retreat the moment this lane has 0 live/future enemies!
            if on_field_a >= 4.0 and not a.blocked_enemy_ids:
                if a.redeploy_hint is not None and not a.relocated_once and _is_unit_lane_finished(a, live_enemies, t):
                    _finish_tactical_retreat(a, "라인 종료 · 재배치 이동", allow_retire=False)
                    continue
                if a.retreat_policy == "lane_clear" and _is_unit_lane_finished(a, live_enemies, t):
                    _finish_tactical_retreat(a, "담당 라인 종료 · DP 환급", allow_retire=True)
                    continue
            # (C) Authentic Vanguard safe handoff retreat: dying vanguard with no healer & rear blocker on same route
            if (
                a.retreat_policy in ("auto", "swap_out")
                and a.hint.role_tag == "뱅가드"
                and a.hp < a.max_hp * 0.28
                and a.blocked_enemy_ids
                and on_field_a >= 6.0
            ):
                covered_by_healer = any(
                    al.deployed and al.is_pure_heal and (a.hint.row, a.hint.col) in al.base_cells
                    for al in allies
                )
                if not covered_by_healer:
                    # Verify every blocked enemy has another deployed blocker with spare block further along its route
                    safe_handoff = True
                    for b_eid in a.blocked_enemy_ids:
                        b_en = enemy_by_eid.get(b_eid)
                        if b_en is None:
                            continue
                        rem_rcs = {
                            (int(round(stp.row)), int(round(stp.col)))
                            for stp in b_en.route.steps[b_en.step_idx + 1 :]
                        }
                        has_rear = any(
                            al.deployed
                            and al.uid != a.uid
                            and (not al.is_ranged)
                            and (not al.is_trap)
                            and (al.hint.row, al.hint.col) in rem_rcs
                            and len(al.blocked_enemy_ids) < al.base_block
                            for al in allies
                        )
                        if not has_rear:
                            safe_handoff = False
                            break
                    if safe_handoff:
                        _finish_tactical_retreat(a, "위기 회피 교대", allow_retire=(a.redeploy_hint is None))
                        continue

        # (D) Smart Deploy-Cap & DP-Funding Tactical Retreat:
        # When deploy cap is full (`_active_deploy_used() >= char_limit`) and a new/redeploying operator
        # needs to enter the field, evaluate every deployed operator's live necessity and retreat the
        # LEAST NEEDED unit so the incoming operator can deploy!
        def _unit_power_proxy(u_p: _AllyUnit) -> float:
            if u_p.is_pure_heal:
                return u_p.base_atk * 2.1 + u_p.max_hp * 0.2
            return u_p.base_atk * (1.0 + 0.35 * max(0, u_p.base_block)) + u_p.max_hp * 0.25

        def _deployed_necessity_score(
            a_u: _AllyUnit,
            w_u: _AllyUnit,
            dep_now: Sequence[_AllyUnit],
        ) -> float:
            on_f = t - a_u.deployed_at_sec
            nec = 0.0
            # Blocking enemies (especially Elites/Bosses or sole blocker on route) = highest necessity
            if a_u.blocked_enemy_ids:
                nec += 65.0 + 25.0 * len(a_u.blocked_enemy_ids)
                for b_id in a_u.blocked_enemy_ids:
                    b_en = enemy_by_eid.get(b_id)
                    if b_en is not None and b_en.spec.level_type in ("BOSS", "ELITE"):
                        nec += 50.0
            # Active burst skill running
            if a_u.skill_left > 0.0 or a_u.ammo_left > 0:
                nec += 35.0
            # Live enemies currently inside attack range
            if not a_u.is_pure_heal:
                in_rng_l = [
                    en_r for en_r in live_enemies
                    if en_r.alive and (not en_r.invisible) and _enemy_in_ally_cells(en_r, a_u, a_u.base_cells)
                ]
                nec += 20.0 * min(3, len(in_rng_l))
                if any(en_r.spec.level_type in ("BOSS", "ELITE") for en_r in in_rng_l):
                    nec += 28.0
                # Upcoming live enemies heading into this unit's range
                if not in_rng_l:
                    approaching_here = False
                    for en_ap in live_enemies:
                        if not en_ap.alive:
                            continue
                        for s_ap in en_ap.route.steps[en_ap.step_idx : en_ap.step_idx + 6]:
                            if (int(round(s_ap.row)), int(round(s_ap.col))) in a_u.base_cells:
                                approaching_here = True
                                break
                        if approaching_here:
                            break
                    if approaching_here:
                        nec += 14.0
            else:
                # Healer necessity: allies & injured allies covered in range
                cov_allies = [
                    al_c for al_c in dep_now
                    if (not al_c.is_trap) and (not al_c.cannot_be_healed_by_allies) and (al_c.hint.row, al_c.hint.col) in a_u.base_cells
                ]
                inj_allies = [al_c for al_c in cov_allies if al_c.hp < al_c.max_hp * 0.80]
                nec += 10.0 * min(4, len(cov_allies)) + 32.0 * len(inj_allies)
                other_healers = sum(1 for al_c in dep_now if al_c.uid != a_u.uid and al_c.is_pure_heal)
                if other_healers == 0 and any(not al_c.is_ranged for al_c in cov_allies):
                    nec += 35.0
            # Early-game Vanguard obsolescence once DP/board is established
            if a_u.hint.role_tag == "뱅가드" and (not a_u.blocked_enemy_ids) and on_f >= 16.0 and (t >= 25.0 or dp >= 24.0):
                nec -= 35.0
            # Duplicate role redundancy on field
            same_role_others = sum(
                1 for al_c in dep_now if al_c.uid != a_u.uid and (not al_c.is_token) and al_c.hint.role_tag == a_u.hint.role_tag
            )
            if same_role_others >= 1:
                nec -= 10.0 * min(2, same_role_others)
            # Power comparison against incoming operator
            a_pw = _unit_power_proxy(a_u)
            w_pw = _unit_power_proxy(w_u)
            if w_pw > a_pw:
                nec -= min(22.0, 18.0 * (w_pw - a_pw) / max(1.0, w_pw))
            # Mild preference to rotate out older idle units first
            nec -= min(8.0, on_f * 0.06)
            return nec

        def _incoming_urgency_score(w_u: _AllyUnit, dep_now: Sequence[_AllyUnit]) -> float:
            urg = 45.0 if w_u.deploy_count == 0 else 15.0
            unblocked_urgent = any(
                en_u.alive and (not en_u.invisible) and en_u.blocked_by_uid < 0 and en_u.remaining_steps <= 6.5
                for en_u in live_enemies
            )
            boss_or_elite_live = any(
                en_u.alive and (not en_u.invisible) and en_u.spec.level_type in ("BOSS", "ELITE")
                for en_u in live_enemies
            )
            if unblocked_urgent and not w_u.is_pure_heal:
                urg += 42.0 if w_u.deploy_count >= 1 else 28.0
            if boss_or_elite_live and (w_u.is_fast_redeploy or w_u.on_deploy_aoe_atk_scale > 0.0 or w_u.base_atk >= 650.0):
                urg += 32.0
            if w_u.is_pure_heal:
                unhealed_inj = any(
                    (not al_c.is_trap) and (not al_c.cannot_be_healed_by_allies) and al_c.hp < al_c.max_hp * 0.72
                    and not any(h_c.is_pure_heal and (al_c.hint.row, al_c.hint.col) in h_c.base_cells for h_c in dep_now)
                    for al_c in dep_now
                )
                if unhealed_inj:
                    urg += 45.0
            return urg

        for _ret_iter in range(len(allies)):
            waiting_op = _next_waiting_unit()
            if waiting_op is None or waiting_op.is_token:
                break
            need_slot = waiting_op.uses_deploy_limit and (_active_deploy_used() >= char_limit)
            w_cost = _effective_deploy_cost(waiting_op)
            need_dp = dp < w_cost
            if not (need_slot or need_dp):
                break
            dep_now_snap = [al_s for al_s in allies if al_s.deployed and not al_s.is_trap]
            inc_urg = _incoming_urgency_score(waiting_op, dep_now_snap) if need_slot else 0.0
            swap_cands: list[tuple[int, float, _AllyUnit, str, bool]] = []
            for a in allies:
                if not a.deployed or a.is_trap or a.is_token or a.retreat_policy == "keep" or a.hint.pre_deployed:
                    continue
                on_field = t - a.deployed_at_sec
                lane_done = (on_field >= 4.0) and (not a.blocked_enemy_ids) and _is_unit_lane_finished(a, live_enemies, t)
                if lane_done:
                    # Prefer refunding highest-refund units first (e.g., 100%-refund Charger Vanguards!)
                    swap_cands.append((0, -a.retreat_refund_dp(), a, "담당 라인 종료 · DP 환급", True))
                elif a.retreat_policy == "swap_out" and on_field >= 10.0:
                    if need_slot or (not a.blocked_enemy_ids and (dp + a.retreat_refund_dp() >= w_cost or a.retreat_refund_dp() >= 5.0)):
                        swap_cands.append((1, a.deployed_at_sec, a, f"배치상한 교대 ({waiting_op.label} 투입)" if need_slot else "코스트 확보 교대", False))
                elif need_slot and on_field >= 8.0 and (dp + a.retreat_refund_dp() >= w_cost):
                    # General least-needed evaluation across ALL deployed units when deploy cap is full!
                    nec_sc = _deployed_necessity_score(a, waiting_op, dep_now_snap)
                    if inc_urg > nec_sc + 18.0:
                        swap_cands.append((2, nec_sc, a, f"배치상한 교대 · 최소 필요도 ({waiting_op.label} 투입)", False))
                elif (
                    need_dp
                    and a.retreat_policy == "auto"
                    and a.retreat_refund_ratio >= 0.95
                    and on_field >= 10.0
                    and not a.blocked_enemy_ids
                    and dp + a.retreat_refund_dp() >= w_cost
                    and waiting_op.base_block >= a.base_block
                ):
                    # Charger Vanguard (100% DP refund!) can safely cash out when idle and funding a blocker
                    near_threat = any(
                        math.hypot(en_l.col - a.hint.col, en_l.row - a.hint.row) <= 2.2
                        for en_l in live_enemies
                        if en_l.alive and not en_l.invisible
                    )
                    if not near_threat:
                        swap_cands.append((3, a.deployed_at_sec, a, "킬뱅 DP 전액 환급", False))
            if not swap_cands:
                break
            swap_cands.sort(key=lambda item: (item[0], item[1]))
            _, _, chosen, r_why, retire_flag = swap_cands[0]
            _finish_tactical_retreat(chosen, r_why, allow_retire=retire_flag)

        # 3) Deployment Loop (strictly honors DP cost, redeploy inflation, deploy order, owner presence & char_limit)
        any_injured = any(a.deployed and (not a.is_trap) and a.hp < a.max_hp * 0.72 for a in allies)
        if respect_input_order or not any_injured:
            cur_order = deploy_queue
        else:
            cur_order = sorted(
                deploy_queue,
                key=lambda u: (0 if u.is_pure_heal else 1, deploy_queue.index(u)),
            )

        occupied_now = {(a.hint.row, a.hint.col) for a in allies if a.deployed and not a.is_trap and a.devoured_by_eid < 0}
        for a_mk in allies:
            if a_mk.deployed and a_mk.is_anchor_dash_skill and a_mk.anchor_dashed and a_mk.anchor_origin_hint is not None:
                occupied_now.add((a_mk.anchor_origin_hint.row, a_mk.anchor_origin_hint.col))
        deployed_snapshot_3 = [a for a in allies if a.deployed and not a.is_trap]
        for u in cur_order:
            if u.deployed or u.permanently_retired or u.cooldown_left > 0.0:
                continue
            if u.unlock_at_sec > 0.0 and t < u.unlock_at_sec - 1e-6:
                continue
            if (not u.is_token) and (
                u.hint.loadout.operator.char_id in runes.excluded_char_ids
                or u.profession in runes.excluded_professions
            ):
                continue
            if u.is_trap and u.trap_stock <= 0:
                continue
            if u.is_token and (u.owner_uid < 0 or not allies[u.owner_uid].deployed):
                continue
            req_cost = _effective_deploy_cost(u)

            # Explicit same-tile operator swap (e.g., early Vanguard/bait replaced by Carry on identical `(row, col)`!)
            prev_rc_before_dep = (u.hint.row, u.hint.col)
            if (
                (not u.is_token)
                and (not u.is_trap)
                and u.deploy_count == 0
                and prev_rc_before_dep in occupied_now
            ):
                occ_u = next(
                    (
                        a_o
                        for a_o in allies
                        if a_o.deployed
                        and (not a_o.is_trap)
                        and (not a_o.is_token)
                        and (a_o.hint.row, a_o.hint.col) == prev_rc_before_dep
                        and a_o is not u
                    ),
                    None,
                )
                if occ_u is not None:
                    min_stay = 6.0 if (occ_u.profession == "PIONEER" or occ_u.has_cast_skill) else 10.0
                    slot_after = _active_deploy_used() - (1 if occ_u.uses_deploy_limit else 0) + (1 if u.uses_deploy_limit else 0)
                    if (
                        (t - occ_u.deployed_at_sec) >= min_stay
                        and (dp + occ_u.retreat_refund_dp()) >= req_cost
                        and slot_after <= char_limit
                    ):
                        _finish_tactical_retreat(occ_u, f"동일 타일 교대 ({u.label} 투입)", allow_retire=True)
                        occupied_now.discard(prev_rc_before_dep)
                        deployed_snapshot_3 = [a for a in deployed_snapshot_3 if a is not occ_u]
                    else:
                        if respect_input_order:
                            break
                        continue

            if u.uses_deploy_limit and _active_deploy_used() >= char_limit + char_limit_bonus:
                if not u.is_token:
                    break
                continue
            if dp < req_cost:
                # Wait for DP for the next queued operator before spending DP on later units
                if not u.is_token:
                    break
                continue

            def _tile_buildable_ok(rc_chk: tuple[int, int]) -> bool:
                rr_c, cc_c = rc_chk
                if not (0 <= rr_c < rows and 0 <= cc_c < cols):
                    return False
                if (not u.is_token) and rc_chk in runes.forbid_locations:
                    return False
                bt_c = grid[rr_c][cc_c].buildable_type
                if bt_c == "MELEE":
                    return u.can_deploy_melee
                if bt_c == "RANGED":
                    return u.can_deploy_ranged
                if bt_c == "ALL":
                    return u.can_deploy_melee or u.can_deploy_ranged
                return False

            cur_tile_ok = _tile_buildable_ok(prev_rc_before_dep)
            # Dynamic Multi-Tile Redeployment (for ALL redeploys OR when planned tile is occupied/forbidden!)
            # Honor an explicit caller-provided `redeploy_hint` on its first execution if that tile is free.
            explicit_planned_ok = (
                u.redeploy_hint is not None
                and u.relocated_once
                and u.deploy_count == 1
                and prev_rc_before_dep not in occupied_now
                and cur_tile_ok
            )
            # Honor tile buildability & `global_forbid_location` strictly on initial placement (`deploy_count == 0`)
            if u.deploy_count == 0 and not cur_tile_ok:
                continue
            need_dyn_tile = (
                (not u.is_token)
                and (not u.is_trap)
                and (not u.hint.pre_deployed)
                and (not explicit_planned_ok)
                and (
                    u.deploy_count >= 1
                    or prev_rc_before_dep in occupied_now
                )
            )
            if need_dyn_tile:
                dyn_hint = _select_dynamic_redeploy_hint(u, occupied_now, live_enemies, deployed_snapshot_3, t)
                if dyn_hint is None:
                    continue
                if dyn_hint is not u.hint:
                    _relocate_ally_to_hint(u, dyn_hint, stage)
                    if (u.hint.row, u.hint.col) != prev_rc_before_dep:
                        u.relocated_once = True
            elif not _tile_buildable_ok((u.hint.row, u.hint.col)):
                continue
            elif (not u.is_trap) and (u.hint.row, u.hint.col) in occupied_now:
                continue

            if True:
                dp -= req_cost
                if not u.is_token and not u.is_trap:
                    next_deploy_cost_discount = 0.0
                    if u.next_deploy_cost_delta < 0.0:
                        next_deploy_cost_discount = u.next_deploy_cost_delta
                u.deployed = True
                if not u.is_trap:
                    occupied_now.add((u.hint.row, u.hint.col))
                    deployed_snapshot_3.append(u)
                u.last_paid_cost = req_cost
                u.deploy_count += 1
                u.deployed_at_sec = t
                u.has_cast_skill = False
                u.skill_cast_count = 0
                if u.skill_hp_applied > 0.0:
                    u.max_hp = max(300.0, u.max_hp - u.skill_hp_applied)
                    u.skill_hp_applied = 0.0
                u.hp = u.max_hp
                u.sp = u.init_sp
                u.skill_left = 0.0
                u.ammo_left = 0
                u.infinite_on = (u.skill_type == "PASSIVE" and u.is_infinite and u.sp_cost <= 0.0)
                u.shield_stacks = u.shield_init_stacks
                u.shield_timer = u.shield_interval
                u.barrier_hp = u.max_hp * u.barrier_on_deploy_ratio if u.barrier_on_deploy_ratio > 0.0 else 0.0
                u.kill_aspd_stacks = 0
                u.undying_left = 0.0
                u.undying_triggered = False
                u.skill_invuln_left = 0.0
                u.stun_left = 0.0
                u.def_debuff_pct = 0.0
                u.def_debuff_left = 0.0
                u.def_debuff_flat = 0.0
                u.def_debuff_flat_left = 0.0
                u.elem_gauge = 0.0
                u.elem_type_active = ""
                u.corrosion_def_loss = 0.0
                u.burn_res_debuff_left = 0.0
                u.necrosis_left = 0.0
                u.cold_left = 0.0
                u.frozen_left = 0.0
                u.aspd_debuff = 0.0
                u.aspd_debuff_left = 0.0
                u.dot_burn_dps = 0.0
                u.dot_burn_left = 0.0
                u.dot_burn_burst = 0.0
                u.bound_by_eid = -1
                u.bind_left = 0.0
                u.bind_dps = 0.0
                u.status_res_left = 0.0
                u.liberator_charge = u.liberator_init_charge
                u.doll_left = 0.0
                u.devoured_by_eid = -1
                u.revived_second_life = False
                u.mystic_charges = 0
                u.mystic_charge_cd = 0.0
                u.funnel_target_eid = -1
                u.funnel_ramp_hits = 0
                u.merchant_dp_timer = 3.0
                u.periodic_sp_timer = u.periodic_sp_interval
                u.time_stacks = 0
                u.time_stack_timer = u.time_stack_interval
                u.deploy_def_buff_left = 0.0
                u.deploy_def_buff_total = 0.0
                u.deploy_auto_spawned = False
                u.first_hit_eids.clear()
                u.hot_hps = 0.0
                u.hot_elem_hps = 0.0
                u.hot_left = 0.0
                u.hot_stacks = 0
                # Authentic Arknights on-deploy skills (Texas Alt S2/S3, Yato Alt, Gravel S1/S2, Ines S3!)
                if not u.is_token and not u.is_trap and u.sp_cost <= 0.0 and (u.duration > 0.0 or u.is_fast_redeploy or u.on_deploy_barrier_ratio > 0.0 or u.on_deploy_def_pct > 0.0 or u.on_deploy_aoe_atk_scale > 0.0 or u.on_deploy_global_heal > 0.0):
                    u.skill_left = u.duration if u.duration > 0.0 else (u.on_deploy_buff_dur if u.on_deploy_buff_dur > 0.0 else 6.0)
                    u.has_cast_skill = True
                    if u.on_deploy_barrier_ratio > 0.0:
                        cap_b = u.max_hp * max(u.barrier_max_ratio, u.on_deploy_barrier_ratio, 3.0)
                        u.barrier_hp = min(cap_b, u.barrier_hp + u.max_hp * u.on_deploy_barrier_ratio)
                    if u.on_deploy_def_pct > 0.0 and u.on_deploy_buff_dur > 0.0:
                        u.deploy_def_buff_left = u.on_deploy_buff_dur
                        u.deploy_def_buff_total = u.on_deploy_buff_dur
                    if u.on_deploy_global_heal > 0.0:
                        for al_gh in deployed_allies:
                            if not al_gh.is_trap and not al_gh.cannot_be_healed_by_allies:
                                al_gh.hp = min(al_gh.max_hp, al_gh.hp + u.on_deploy_global_heal)
                    if u.on_deploy_aoe_atk_scale > 0.0:
                        dep_cells = u.skill_cells or u.base_cells
                        dep_dmg_t = u.active_damage_type if u.active_damage_type != "HEAL" else "ARTS"
                        for en_d in live_enemies:
                            if not en_d.alive or en_d.invisible or en_d.revive_invuln > 0.0:
                                continue
                            if _enemy_tile_rc(en_d) in dep_cells or math.hypot(en_d.col - u.hint.col, en_d.row - u.hint.row) <= 1.65:
                                if u.on_deploy_res_shred_pct > 0.0:
                                    en_d.res_shred_pct = max(en_d.res_shred_pct, u.on_deploy_res_shred_pct)
                                    en_d.shred_left = max(en_d.shred_left, 10.0)
                                _ea_d, e_def_d, e_res_d, _eb_d, _es_d = _enemy_eff_stats(en_d)
                                hit_d = _calc_damage(u.base_atk * u.on_deploy_aoe_atk_scale, dep_dmg_t, e_def_d, e_res_d)
                                aoe_hits_d = max(1, int(u.on_deploy_aoe_hits))
                                _apply_enemy_hp_loss(en_d, hit_d * aoe_hits_d, hits=float(aoe_hits_d))
                                if u.on_deploy_stun_sec > 0.0 and not en_d.spec.stun_immune:
                                    en_d.stun_left = max(en_d.stun_left, u.on_deploy_stun_sec)
                                if u.on_deploy_fragile_pct > 0.0 and u.on_deploy_fragile_dur > 0.0:
                                    en_d.fragile_pct = max(en_d.fragile_pct, u.on_deploy_fragile_pct)
                                    en_d.fragile_left = max(en_d.fragile_left, u.on_deploy_fragile_dur)
                                if u.shift_on_deploy and en_d.hp > 0.0:
                                    w_red_dep = 1 if any(al_w.deployed and al_w.shift_global_weightless and (al_w.skill_left > 0.0 or al_w.infinite_on) for al_w in allies) else 0
                                    _apply_shift_impulse(u, en_d, weight_reduction=w_red_dep, cur_t=t)
                u.atk_cd = 0.0
                if (u.hint.row, u.hint.col) in waterproof_tiles and u.tile_aspd_bonus < 0.0:
                    u.tile_aspd_bonus = 0.0
                if (not u.is_token) and (not u.is_trap):
                    for _di_ad, _dav_ad in enumerate(battle_devices):
                        if _dav_ad.active and _dav_ad.device_id == "trap_265_xdice1" and avalanche_cds[_di_ad] <= 0.0:
                            _dr_ad, _dc_ad = _DIR_VECS_G6[int(_dav_ad.direction) % 4]
                            _fwd_ad = (u.hint.row - _dav_ad.row) * _dr_ad + (u.hint.col - _dav_ad.col) * _dc_ad
                            _perp_ad = abs((u.hint.row - _dav_ad.row) * (-_dc_ad) + (u.hint.col - _dav_ad.col) * _dr_ad)
                            if _fwd_ad >= 0 and _perp_ad <= 1:
                                avalanche_gauges[_di_ad] += 35.0
                                if avalanche_gauges[_di_ad] >= 100.0:
                                    avalanche_gauges[_di_ad] = 0.0
                                    avalanche_cds[_di_ad] = 15.0
                                    _trigger_avalanche_lane(_dav_ad.row, _dav_ad.col, int(_dav_ad.direction) % 4)
                u.blocked_enemy_ids.clear()
                deploy_counter += 1
                u.deploy_order = deploy_counter
                if u.is_trap:
                    u.trap_stock -= 1
                if t > peak_dp_wait and not u.is_token and u.deploy_count == 1:
                    peak_dp_wait = t
                if len(events) < 80 and not u.is_trap:
                    if u.deploy_count > 1 and not u.is_token:
                        ev_kind = "REDEPLOY"
                        if prev_rc_before_dep != (u.hint.row, u.hint.col):
                            tag = f"이동 재배치 ({prev_rc_before_dep[1]},{prev_rc_before_dep[0]})→({u.hint.col},{u.hint.row})"
                        elif u.relocated_once and u.original_rc != (u.hint.row, u.hint.col):
                            tag = f"이동 재배치 ({u.original_rc[1]},{u.original_rc[0]})→({u.hint.col},{u.hint.row})"
                        else:
                            tag = f"재배치 ({u.deploy_count}회)"
                    else:
                        ev_kind = "DEPLOY"
                        tag = "소환 배치" if u.is_token else f"#{deploy_counter} 배치"
                    cost_txt = "DP 0" if req_cost <= 0.0 else f"DP -{req_cost:.0f}"
                    events.append(
                        SimEvent(
                            round(t, 1),
                            ev_kind,
                            u.label,
                            (u.hint.col, u.hint.row),
                            f"{tag} ({cost_txt})",
                        )
                    )

        # 4) Ally tile effects, team/range buff auras (Shining/Nightingale/Skadi Alt/Suzuran/Horn), shields & skills
        stealth_reveal_cells: set[tuple[int, int]] = set()
        deployed_allies = [a for a in allies if a.deployed]
        if has_camera_dev:
            camera_zone_tiles.clear()
            for _cam_d in battle_devices:
                if not _cam_d.active or _cam_d.triggered or _cam_d.device_id != "trap_247_crfilm":
                    continue
                _cr_p, _cc_p = _cam_d.row, _cam_d.col
                for _al_cm in deployed_allies:
                    if _al_cm.is_trap:
                        continue
                    _ar_m, _ac_m = _al_cm.hint.row, _al_cm.hint.col
                    if abs(_ar_m - _cr_p) + abs(_ac_m - _cc_p) != 1:
                        continue
                    _fdr, _fdc = _GRAV_VECS[_al_cm.hint.direction % 4]
                    if _ar_m + _fdr == _cr_p and _ac_m + _fdc == _cc_p:
                        _pdr, _pdc = -_fdc, _fdr
                        _sr_m, _sc_m = _cr_p, _cc_p
                        while 0 <= _sr_m < rows and 0 <= _sc_m < cols:
                            for _po in (-1, 0, 1):
                                _zr, _zc = _sr_m + _pdr * _po, _sc_m + _pdc * _po
                                if 0 <= _zr < rows and 0 <= _zc < cols:
                                    camera_zone_tiles.add((_zr, _zc))
                            _sr_m += _fdr
                            _sc_m += _fdc
        if has_fountain_dev:
            fragrance_tiles.clear()
            for _fd in battle_devices:
                if _fd.active and not _fd.triggered and _fd.device_id == "trap_279_pirene" and _fd.hp >= _fd.max_hp - 1.0:
                    for _fdr2 in (-1, 0, 1):
                        for _fdc2 in (-1, 0, 1):
                            _fr2, _fc2 = _fd.row + _fdr2, _fd.col + _fdc2
                            if 0 <= _fr2 < rows and 0 <= _fc2 < cols:
                                fragrance_tiles.add((_fr2, _fc2))
        for _al_ab in deployed_allies:
            if _al_ab.audio_buff_left > 0.0:
                _al_ab.audio_buff_left = max(0.0, _al_ab.audio_buff_left - dt)
                if _al_ab.audio_buff_left <= 0.0:
                    _al_ab.audio_buff_mode = 0
        # Wave g12: act49side periodic printing press on tile_character / tile_characterf
        if runes.print_env:
            print_timer -= dt
            if print_timer <= 1e-6:
                print_timer = max(5.0, float(runes.print_cd))
                for _ep_pr in live_enemies:
                    if not _ep_pr.alive or _ep_pr.invisible or _ep_pr.revive_invuln > 0.0:
                        continue
                    _pr_r, _pr_c = _enemy_tile_rc(_ep_pr)
                    if 0 <= _pr_r < rows and 0 <= _pr_c < cols and grid[_pr_r][_pr_c].tile_key in ("tile_character", "tile_characterf"):
                        _damage_enemy(_ep_pr, float(runes.print_enemy_dmg), "TRUE")
                for _al_pr in deployed_allies:
                    if _al_pr.is_trap or _al_pr.skill_invuln_left > 0.0 or _al_pr.devoured_by_eid >= 0:
                        continue
                    _ar_p, _ac_p = _al_pr.hint.row, _al_pr.hint.col
                    if 0 <= _ar_p < rows and 0 <= _ac_p < cols and grid[_ar_p][_ac_p].tile_key in ("tile_character", "tile_characterf"):
                        _apply_damage_to_ally(_al_pr, float(runes.print_ally_dmg), "PHYSICAL", cur_t=t)
        # Wave g12: high-frequency enemy skills (courage, spin_aoe, sky_proj) & prism debuff decay
        for _eg12 in live_enemies:
            if not _eg12.alive:
                continue
            if _eg12.prism_debuff_left > 0.0:
                _eg12.prism_debuff_left = max(0.0, _eg12.prism_debuff_left - dt)
            if _eg12.courage_left > 0.0:
                _eg12.courage_left = max(0.0, _eg12.courage_left - dt)
            if _eg12.spec.courage_cd > 0.0 and _eg12.silenced_left <= 0.0 and _eg12.stun_left <= 0.0 and _eg12.frozen_left <= 0.0:
                _eg12.courage_cd_left -= dt
                if _eg12.courage_cd_left <= 1e-6:
                    _eg12.courage_cd_left = float(_eg12.spec.courage_cd)
                    _eg12.courage_left = max(_eg12.courage_left, float(_eg12.spec.courage_dur))
            if _eg12.spec.spin_aoe_cd > 0.0 and _eg12.silenced_left <= 0.0 and _eg12.stun_left <= 0.0 and _eg12.frozen_left <= 0.0:
                if _eg12.spin_aoe_left > 0.0:
                    _eg12.spin_aoe_left = max(0.0, _eg12.spin_aoe_left - dt)
                    _eg12.spin_aoe_tick -= dt
                    if _eg12.spin_aoe_tick <= 1e-6:
                        _eg12.spin_aoe_tick = 1.0
                        _s_rad = max(0.8, float(_eg12.spec.spin_aoe_radius))
                        _s_dmg = float(_eg12.spec.atk) * max(0.5, float(_eg12.spec.spin_aoe_scale))
                        for _al_sp in deployed_allies:
                            if not _al_sp.is_trap and _al_sp.skill_invuln_left <= 0.0 and _al_sp.devoured_by_eid < 0:
                                if math.hypot(_al_sp.hint.row - _eg12.row, _al_sp.hint.col - _eg12.col) <= _s_rad + 0.4:
                                    _apply_damage_to_ally(_al_sp, _s_dmg, "PHYSICAL", cur_t=t)
                else:
                    _eg12.spin_aoe_cd_left -= dt
                    if _eg12.spin_aoe_cd_left <= 1e-6:
                        _eg12.spin_aoe_cd_left = float(_eg12.spec.spin_aoe_cd)
                        _eg12.spin_aoe_left = float(_eg12.spec.spin_aoe_dur)
                        _eg12.spin_aoe_tick = 0.0
            if _eg12.spec.sky_proj_cd > 0.0 and _eg12.silenced_left <= 0.0 and _eg12.stun_left <= 0.0 and _eg12.frozen_left <= 0.0 and not _eg12.invisible:
                _eg12.sky_proj_cd_left -= dt
                if _eg12.sky_proj_cd_left <= 1e-6:
                    _eg12.sky_proj_cd_left = float(_eg12.spec.sky_proj_cd)
                    _sp_tgts = [
                        _al_sk for _al_sk in deployed_allies
                        if not _al_sk.is_trap and _al_sk.skill_invuln_left <= 0.0 and _al_sk.devoured_by_eid < 0
                        and math.hypot(_al_sk.hint.row - _eg12.row, _al_sk.hint.col - _eg12.col) <= max(2.5, float(_eg12.spec.range_radius) + 1.0)
                    ]
                    _sp_tgts.sort(key=lambda _a: (-_a.taunt_level, -_a.deploy_order))
                    _sp_dmg = float(_eg12.spec.atk) * max(0.3, float(_eg12.spec.sky_proj_scale))
                    for _al_sk in _sp_tgts[:3]:
                        _apply_damage_to_ally(_al_sk, _sp_dmg, "PHYSICAL", cur_t=t)
        if gravity_dir >= 0:
            _held_dirs: set[int] = set()
            for _al_g in deployed_allies:
                if _al_g.is_trap:
                    continue
                _cell_g = grid[_al_g.hint.row][_al_g.hint.col]
                if _cell_g.tile_key == "tile_grvtybtn":
                    _req_b = max(1, int(round(float((_cell_g.blackboard or {}).get("activate_block_cnt", 1.0)))))
                    _cur_b = _al_g.active_block if (_al_g.skill_left > 0.0 or _al_g.infinite_on) else _al_g.base_block
                    if _cur_b >= _req_b:
                        _ak_d = int(round(float((_cell_g.blackboard or {}).get("source_direction", 2.0))))
                        _held_dirs.add(_AK_TO_SIM_DIR.get(_ak_d, 1))
            if _held_dirs and gravity_dir not in _held_dirs:
                gravity_dir = next(iter(_held_dirs))
                _slide_debris(gravity_dir)
                _reroute_for_crates()
        global_aura_hps = 0.0
        max_abyssal_regen_pct = 0.0
        max_abyssal_dmg_red = 0.0
        max_sp_aura = 0.0
        prof_sp_aura: dict[str, float] = {}
        prof_atk_bonus: dict[str, float] = {}
        prof_def_bonus: dict[str, float] = {}
        # Per-ally live buff accumulators computed from deployed aura/bard/medic units
        ally_def_flat_buff: dict[int, float] = {}
        ally_def_pct_buff: dict[int, float] = {}
        ally_atk_pct_buff: dict[int, float] = {}
        ally_res_flat_buff: dict[int, float] = {}
        ally_res_pct_buff: dict[int, float] = {}
        ally_arts_dodge_buff: dict[int, float] = {}
        ally_insp_atk_buff: dict[int, float] = {}
        ally_insp_def_buff: dict[int, float] = {}
        ally_blower_atk_mult: dict[int, float] = {}
        ally_range_regen_hps: dict[int, float] = {}  # Heals ALL allies in range (incl. unhealables for Bard!)
        ally_range_heal_hps: dict[int, float] = {}   # Heals healable allies in range (Suzuran/Saria S3!)
        ally_range_elem_hps: dict[int, float] = {}   # Elemental recovery aura (Eyja Alter S1)
        ally_range_elem_dr: dict[int, float] = {}    # Elemental damage taken reduction aura (Eyja Alter T2)
        _flux_sp_mult: dict[int, float] = {}
        if runes.magic_circuit_env:
            _in_flux_m = max(0.1, 1.0 + float(runes.magic_circuit_in_sp_ratio))
            _out_flux_m = max(0.1, 1.0 + float(runes.magic_circuit_out_sp_ratio))
            _ally_by_rc_f: dict[tuple[int, int], _AllyUnit] = {
                (_af.hint.row, _af.hint.col): _af
                for _af in deployed_allies
                if not _af.is_trap
            }
            _turn_by_rc_f: dict[tuple[int, int], int] = {
                (_df.row, _df.col): int(_df.direction) % 4
                for _df in battle_devices
                if _df.active and _df.device_id == "trap_063_magicturn"
            }
            _flux_uids: set[int] = set()
            _max_fsteps = (rows + cols) * 2
            for _ds in battle_devices:
                if _ds.active and _ds.device_id == "trap_062_magicstart":
                    _fr, _fc = _ds.row, _ds.col
                    _fd = int(_ds.direction) % 4
                    _vis_f: set[tuple[int, int, int]] = set()
                    for _ in range(_max_fsteps):
                        _dr_f, _dc_f = _DIR_VECS_G6[_fd]
                        _fr += _dr_f
                        _fc += _dc_f
                        if not (0 <= _fr < rows and 0 <= _fc < cols):
                            break
                        if (_fr, _fc, _fd) in _vis_f:
                            break
                        _vis_f.add((_fr, _fc, _fd))
                        _hit_al = _ally_by_rc_f.get((_fr, _fc))
                        if _hit_al is not None:
                            _flux_uids.add(_hit_al.uid)
                            _fd = int(_hit_al.hint.direction) % 4
                        elif (_fr, _fc) in _turn_by_rc_f:
                            _fd = _turn_by_rc_f[(_fr, _fc)]
            for _af_u in deployed_allies:
                if not _af_u.is_trap:
                    _flux_sp_mult[_af_u.uid] = _in_flux_m if _af_u.uid in _flux_uids else _out_flux_m

        def _award_ally_kill_stacks(killer: _AllyUnit) -> None:
            if killer.on_kill_stat_max_stacks <= 0 or killer.kill_stat_stacks >= killer.on_kill_stat_max_stacks:
                return
            killer.kill_stat_stacks += 1
            if killer.on_kill_hp_flat > 0.0:
                killer.max_hp += killer.on_kill_hp_flat
                killer.hp += killer.on_kill_hp_flat
            # Share 50% of Ulpianus T2 kill stacks to other Abyssal Hunters!
            if killer.on_kill_abyssal_share > 0.0:
                sh_hp = killer.on_kill_hp_flat * killer.on_kill_abyssal_share
                sh_atk = killer.on_kill_atk_flat * killer.on_kill_abyssal_share
                for other_al in allies:
                    if other_al.uid != killer.uid and other_al.is_abyssal_hunter:
                        if sh_hp > 0.0:
                            other_al.max_hp += sh_hp
                            if other_al.deployed:
                                other_al.hp += sh_hp
                            other_al.abyssal_bonus_hp_applied += sh_hp
                        if sh_atk > 0.0:
                            other_al.abyssal_bonus_atk_flat += sh_atk

        def _despawn_auto_unit(au: _AllyUnit) -> None:
            if not au.deployed:
                return
            au.deployed = False
            au.permanently_retired = True
            for eid_au in list(au.blocked_enemy_ids):
                en_au = enemy_by_eid.get(eid_au)
                if en_au is not None and en_au.blocked_by_uid == au.uid:
                    en_au.blocked_by_uid = -1
            au.blocked_enemy_ids.clear()

        def _spawn_auto_token_for_owner(
            owner: _AllyUnit,
            *,
            target_rc: tuple[int, int] | None = None,
            cur_t: float = 0.0,
            count_override: int | None = None,
        ) -> list[_AllyUnit]:
            spec = owner.auto_spawn_spec
            if spec is None or spec.trigger == "RETURN_MARKER":
                return []
            tok = spec.token
            tok_pos = str(tok.position or "MELEE").upper()
            if tok_pos == "RANGED":
                valid_bt = ("RANGED", "ALL")
            elif tok_pos == "ALL":
                valid_bt = ("MELEE", "RANGED", "ALL")
            else:
                valid_bt = ("MELEE", "ALL")

            occ_tiles = {(al_x.hint.row, al_x.hint.col) for al_x in allies if al_x.deployed and (not al_x.is_trap or spec.is_trap)}
            for al_mk in allies:
                if al_mk.deployed and al_mk.is_anchor_dash_skill and al_mk.anchor_dashed and al_mk.anchor_origin_hint is not None:
                    occ_tiles.add((al_mk.anchor_origin_hint.row, al_mk.anchor_origin_hint.col))
            for dev_c in battle_devices:
                if dev_c.active and (not dev_c.triggered) and dev_c.device_id == "trap_001_crate":
                    occ_tiles.add((dev_c.row, dev_c.col))

            orow, ocol = owner.hint.row, owner.hint.col
            cands: list[tuple[int, int]] = []
            if target_rc is not None:
                tr_t, tc_t = target_rc
                for dr_t, dc_t in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)):
                    nr_t, nc_t = tr_t + dr_t, tc_t + dc_t
                    if 0 <= nr_t < rows and 0 <= nc_t < cols:
                        cands.append((nr_t, nc_t))
            elif spec.adjacent_only:
                for dr_a, dc_a in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    nr_a, nc_a = orow + dr_a, ocol + dc_a
                    if 0 <= nr_a < rows and 0 <= nc_a < cols:
                        cands.append((nr_a, nc_a))
            elif spec.in_owner_range:
                pool_cells = owner.skill_cells | owner.base_cells
                cands = sorted(pool_cells)
            else:
                cands = [(r, c) for r in range(rows) for c in range(cols)]

            legal_cands = [
                (r, c)
                for (r, c) in dict.fromkeys(cands)
                if (r, c) not in occ_tiles
                and (r, c) not in runes.forbid_locations
                and grid[r][c].buildable_type in valid_bt
            ]
            if not legal_cands:
                return []

            # Rank candidate tiles authentically:
            # - Traps / blockers prefer tiles with/nearest live enemies or enemy path
            # - Wis'adel shadows prefer adjacent tiles (for camouflage!)
            def _tile_rank(rc: tuple[int, int]) -> tuple[float, float]:
                r, c = rc
                d_owner = abs(r - orow) + abs(c - ocol)
                min_en = min(
                    (math.hypot(e.row - r, e.col - c) for e in live_enemies if e.alive and not e.invisible),
                    default=99.0,
                )
                if spec.prefer_adjacent:
                    return (0.0 if d_owner == 1 else 1.0, min_en)
                if target_rc is not None:
                    return (math.hypot(r - target_rc[0], c - target_rc[1]), float(d_owner))
                if spec.is_trap or tok.block_cnt > 0:
                    return (min_en, float(d_owner))
                return (float(d_owner), min_en)

            legal_cands.sort(key=_tile_rank)

            existing = [
                al_e
                for al_e in allies
                if al_e.is_auto_spawned and al_e.deployed and al_e.owner_uid == owner.uid
            ]
            spawned: list[_AllyUnit] = []
            rid = tok.range_id or ("1-1" if (tok_pos == "MELEE" and tok.range_tiles >= 2) else "0-1")
            tok_offs = get_range_offsets_by_id(rid)
            for idx_s in range(count_override if count_override is not None else spec.spawn_count):
                if idx_s >= len(legal_cands):
                    break
                while len(existing) >= max(1, spec.max_active):
                    oldest = existing.pop(0)
                    _despawn_auto_unit(oldest)
                sr, sc = legal_cands[idx_s]
                occ_tiles.add((sr, sc))
                if tok.token_id == "token_10035_wisdel_wward":
                    t_cells = tuple(sorted(owner.skill_cells | owner.base_cells))
                else:
                    t_cells = tuple(project_range_to_grid(sr, sc, owner.hint.direction, tok_offs, rows, cols)) or ((sr, sc),)
                thint = TilePlacementHint(
                    row=sr,
                    col=sc,
                    direction=owner.hint.direction,
                    loadout=owner.hint.loadout,
                    role_tag=spec.role_tag,
                    reason=f"{owner.label} 스킬 자동 배치",
                    base_range_cells=t_cells,
                    skill_range_cells=t_cells,
                    is_token=True,
                    token_name=tok.name,
                    token_index=len(existing) + 1,
                    token_total=spec.max_active,
                    uses_deploy_limit=False,
                    owner_rc=(orow, ocol),
                    pre_deployed=False,
                )
                su = _build_ally_unit(len(allies), thint, stage, roster)
                su.owner_uid = owner.uid
                su.deployed = True
                su.deployed_at_sec = cur_t
                su.is_auto_spawned = True
                su.despawn_on_owner_skill_end = not spec.persist_after_skill
                su.despawn_at_sec = (cur_t + spec.duration_sec) if spec.duration_sec > 0.0 else 0.0
                if spec.is_trap:
                    su.is_trap = True
                    su.base_atk = owner.base_atk * max(1.0, spec.trap_atk_scale)
                    su.active_atk = su.base_atk
                    su.damage_type = spec.trap_dmg_type
                    su.active_damage_type = spec.trap_dmg_type
                    su.auto_trap_stun_sec = spec.trap_stun_sec
                    su.auto_trap_sluggish_sec = spec.trap_sluggish_sec
                allies.append(su)
                deployed_allies.append(su)
                existing.append(su)
                spawned.append(su)

                # One-time AoE damage / stun on summon spawn (Nearl Alter S3, Beeswax S2, Rosmontis S3)
                if spec.spawn_aoe_atk_scale > 0.0 or spec.spawn_stun_sec > 0.0:
                    for en_sp in live_enemies:
                        if not en_sp.alive or en_sp.invisible or en_sp.revive_invuln > 0.0:
                            continue
                        if math.hypot(en_sp.col - sc, en_sp.row - sr) <= 1.35:
                            if spec.spawn_aoe_atk_scale > 0.0:
                                _ea_sp, ed_sp, er_sp, _eb_sp, _es_sp = _enemy_eff_stats(en_sp)
                                dm_sp = _calc_damage(owner.base_atk * spec.spawn_aoe_atk_scale, spec.spawn_aoe_dmg_type, ed_sp, er_sp)
                                _apply_enemy_hp_loss(en_sp, dm_sp * (1.0 + en_sp.fragile_pct))
                            if spec.spawn_stun_sec > 0.0 and not en_sp.spec.stun_immune:
                                en_sp.stun_left = max(en_sp.stun_left, spec.spawn_stun_sec)
                    _emit_blast(
                        cur_t,
                        0.6,
                        float(sc),
                        float(sr),
                        1.25,
                        (spec.spawn_aoe_dmg_type in ("ARTS", "TRUE")),
                        tok.name,
                    )
            return spawned

        for a in list(deployed_allies):
            if a.is_auto_spawned and a.despawn_at_sec > 0.0 and t >= a.despawn_at_sec:
                _despawn_auto_unit(a)
                continue
            if (
                a.auto_spawn_spec is not None
                and a.auto_spawn_spec.spawn_on_deploy_count > 0
                and not a.deploy_auto_spawned
            ):
                a.deploy_auto_spawned = True
                _spawn_auto_token_for_owner(
                    a, cur_t=t, count_override=a.auto_spawn_spec.spawn_on_deploy_count
                )
            if a.is_trap:
                continue
            sk_on_a = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            a_cells = a.skill_cells if sk_on_a else a.base_cells
            if a.global_regen_hps > 0.0:
                global_aura_hps += a.global_regen_hps
            if a.devoured_by_eid < 0:
                if a.abyssal_aura_regen_pct > max_abyssal_regen_pct:
                    max_abyssal_regen_pct = a.abyssal_aura_regen_pct
                if a.abyssal_aura_dmg_red > max_abyssal_dmg_red:
                    max_abyssal_dmg_red = a.abyssal_aura_dmg_red
            if a.sp_aura_bonus > max_sp_aura:
                max_sp_aura = a.sp_aura_bonus
            if a.squad_prof_sp_aura > 0.0 and a.squad_prof_sp_target:
                prof_sp_aura[a.squad_prof_sp_target] = max(prof_sp_aura.get(a.squad_prof_sp_target, 0.0), a.squad_prof_sp_aura)
            if a.squad_prof_atk_pct > 0.0 and a.squad_prof_atk_target:
                prof_atk_bonus[a.squad_prof_atk_target] = prof_atk_bonus.get(a.squad_prof_atk_target, 0.0) + a.squad_prof_atk_pct
            if a.squad_prof_def_pct > 0.0 and a.squad_prof_atk_target:
                prof_def_bonus[a.squad_prof_atk_target] = prof_def_bonus.get(a.squad_prof_atk_target, 0.0) + a.squad_prof_def_pct
            if a.can_stealth_reveal:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        stealth_reveal_cells.add((a.hint.row + dr, a.hint.col + dc))
                for pt in a.base_cells:
                    stealth_reveal_cells.add(pt)

            # Range Ally Buff Auras: Shining DEF, Nightingale RES/Arts-dodge, Bard Regen+Inspiration, Suzuran/Saria S3 heal
            has_range_ally_buff = (
                a.range_ally_def_flat > 0.0
                or a.range_ally_res_flat > 0.0
                or a.is_bard
                or a.range_ally_elem_dr > 0.0
                or (
                    sk_on_a
                    and (
                        a.skill_range_ally_def_pct > 0.0
                        or a.skill_range_ally_atk_pct > 0.0
                        or a.skill_range_ally_res_pct > 0.0
                        or a.skill_range_ally_arts_dodge > 0.0
                        or a.skill_range_ally_heal_ratio > 0.0
                        or a.skill_range_ally_elem_ratio > 0.0
                    )
                )
            )
            if has_range_ally_buff:
                for al in deployed_allies:
                    if al.is_trap or (al.hint.row, al.hint.col) not in a_cells:
                        continue
                    if a.range_ally_def_flat > 0.0:
                        ally_def_flat_buff[al.uid] = ally_def_flat_buff.get(al.uid, 0.0) + a.range_ally_def_flat
                    if a.range_ally_res_flat > 0.0:
                        ally_res_flat_buff[al.uid] = ally_res_flat_buff.get(al.uid, 0.0) + a.range_ally_res_flat
                    if sk_on_a and a.skill_range_ally_def_pct > 0.0:
                        ally_def_pct_buff[al.uid] = ally_def_pct_buff.get(al.uid, 0.0) + a.skill_range_ally_def_pct
                    if sk_on_a and a.skill_range_ally_atk_pct > 0.0:
                        ally_atk_pct_buff[al.uid] = ally_atk_pct_buff.get(al.uid, 0.0) + a.skill_range_ally_atk_pct
                    if sk_on_a and a.skill_range_ally_res_pct > 0.0:
                        ally_res_pct_buff[al.uid] = ally_res_pct_buff.get(al.uid, 0.0) + a.skill_range_ally_res_pct
                    if sk_on_a and a.skill_range_ally_arts_dodge > 0.0:
                        ally_arts_dodge_buff[al.uid] = max(ally_arts_dodge_buff.get(al.uid, 0.0), a.skill_range_ally_arts_dodge)
                    if a.is_bard:
                        b_reg_r = a.bard_skill_regen_ratio if (sk_on_a and a.bard_skill_regen_ratio > 0.0) else a.bard_passive_regen_ratio
                        b_atk_now = a.active_atk if sk_on_a else a.base_atk
                        ally_range_regen_hps[al.uid] = ally_range_regen_hps.get(al.uid, 0.0) + b_atk_now * b_reg_r
                        if sk_on_a and a.bard_insp_atk_ratio > 0.0:
                            ally_insp_atk_buff[al.uid] = max(ally_insp_atk_buff.get(al.uid, 0.0), a.base_atk * a.bard_insp_atk_ratio)
                        if sk_on_a and a.bard_insp_def_ratio > 0.0:
                            ally_insp_def_buff[al.uid] = max(ally_insp_def_buff.get(al.uid, 0.0), a.base_def * a.bard_insp_def_ratio)
                    if sk_on_a and a.skill_range_ally_heal_ratio > 0.0:
                        ally_range_heal_hps[al.uid] = ally_range_heal_hps.get(al.uid, 0.0) + a.base_atk * a.skill_range_ally_heal_ratio
                    if sk_on_a and a.skill_range_ally_elem_ratio > 0.0:
                        ally_range_elem_hps[al.uid] = ally_range_elem_hps.get(al.uid, 0.0) + a.active_atk * a.skill_range_ally_elem_ratio
                    if a.range_ally_elem_dr > 0.0:
                        ally_range_elem_dr[al.uid] = max(ally_range_elem_dr.get(al.uid, 0.0), a.range_ally_elem_dr)

            # Continuous Range Enemy Debuff & Elemental Auras (Ifrit T1 -44% RES, Ines T2 -30% slow, Suzuran S3, Saria S3, Virtuosa T1!)
            has_enemy_aura = (
                a.range_res_shred_pct > 0.0
                or a.range_def_shred_flat > 0.0
                or a.range_slow_pct > 0.0
                or a.ally_ep_aura_ratio > 0.0
                or (a.is_dollkeeper and a.doll_left > 0.0 and (a.doll_aura_dps_ratio > 0.0 or a.doll_aura_slow_pct > 0.0))
                or (a.skill_invuln_left > 0.0 and a.skill_invuln_slow_pct > 0.0)
                or (
                    sk_on_a
                    and (
                        a.skill_range_slow_pct > 0.0
                        or a.skill_arts_fragile_pct > 0.0
                        or (a.talent_fragile_pct > 0.0 and a.skill_fragile_mult > 1.0)
                    )
                )
            )
            if has_enemy_aura:
                for en_a in live_enemies:
                    if not en_a.alive or en_a.invisible or en_a.revive_invuln > 0.0:
                        continue
                    in_a = (
                        math.hypot(en_a.col - a.hint.col, en_a.row - a.hint.row) <= 1.55
                        if (a.is_dollkeeper and a.doll_left > 0.0)
                        else _enemy_in_ally_cells(en_a, a, a_cells)
                    )
                    if not in_a:
                        continue
                    if a.range_res_shred_pct > 0.0:
                        en_a.res_shred_pct = max(en_a.res_shred_pct, a.range_res_shred_pct)
                        en_a.shred_left = max(en_a.shred_left, dt * 2.5)
                    if a.range_def_shred_flat > 0.0:
                        en_a.def_shred_flat = max(en_a.def_shred_flat, a.range_def_shred_flat)
                        en_a.shred_left = max(en_a.shred_left, dt * 2.5)
                    if a.range_slow_pct > 0.0 or (sk_on_a and a.skill_range_slow_pct > 0.0):
                        en_a.slow_left = max(en_a.slow_left, dt * 2.5)
                    if a.skill_invuln_left > 0.0 and a.skill_invuln_slow_pct > 0.0:
                        en_a.slow_left = max(en_a.slow_left, dt * 2.5)
                        en_a.slow_pct = max(en_a.slow_pct, a.skill_invuln_slow_pct)
                    if sk_on_a and a.skill_fragile_mult > 1.0 and a.talent_fragile_pct > 0.0:
                        # e.g., Suzuran S3 applies Sluggish + doubled Fragile to ALL enemies in range!
                        en_a.sluggish_left = max(en_a.sluggish_left, dt * 2.5)
                        en_a.fragile_pct = max(en_a.fragile_pct, a.talent_fragile_pct * a.skill_fragile_mult)
                        en_a.fragile_left = max(en_a.fragile_left, dt * 2.5)
                    if sk_on_a and a.skill_arts_fragile_pct > 0.0:
                        en_a.arts_fragile_pct = max(en_a.arts_fragile_pct, a.skill_arts_fragile_pct)
                        en_a.fragile_left = max(en_a.fragile_left, dt * 2.5)
                    if a.is_dollkeeper and a.doll_left > 0.0:
                        if a.doll_aura_slow_pct > 0.0:
                            en_a.slow_left = max(en_a.slow_left, dt * 2.5)
                        if a.doll_aura_dps_ratio > 0.0:
                            _ea_dk, _ed_dk, e_res_dk, _eb_dk, _es_dk = _enemy_eff_stats(en_a)
                            _apply_enemy_hp_loss(en_a, _calc_damage(a.base_atk * a.doll_aura_dps_ratio * dt, "ARTS", 0.0, e_res_dk), hits=dt, is_dot=True)
                    if a.ally_ep_aura_ratio > 0.0 and a.ally_elem_type:
                        # Ritualist passive elemental aura (e.g., Virtuosa T1 + S3 boosted Necrosis!)
                        ep_atk_v = a.active_atk if sk_on_a else a.base_atk
                        ep_m = a.ally_ep_scale * (a.skill_ep_scale_mult if sk_on_a else 1.0)
                        ep_res_m = max(0.05, 1.0 - float(en_a.spec.ep_resistance) / 100.0)
                        ep_add = ep_atk_v * a.ally_ep_aura_ratio * ep_m * ep_res_m * dt
                        en_a.elem_type_active = a.ally_elem_type
                        en_a.elem_gauge += ep_add
                        ep_thresh = 2000.0 if en_a.spec.level_type == "BOSS" else 1000.0
                        if en_a.elem_gauge >= ep_thresh:
                            en_a.elem_gauge = 0.0
                            if a.ally_elem_type == "NECROSIS":
                                en_a.necrosis_left = max(en_a.necrosis_left, 15.0)
                            elif a.ally_elem_type == "BURN":
                                _apply_enemy_hp_loss(en_a, 7000.0)
                                en_a.burn_res_debuff_left = max(en_a.burn_res_debuff_left, 10.0)

        # Device passive ally buffs (GiantMushroom DEF +150, AirflowBlower ATK +/-30%)
        for _dev_ab in battle_devices:
            if not _dev_ab.active or _dev_ab.triggered:
                continue
            if _dev_ab.device_id == "trap_015_tree":
                for _al_gm in deployed_allies:
                    if not _al_gm.is_trap and abs(_al_gm.hint.row - _dev_ab.row) + abs(_al_gm.hint.col - _dev_ab.col) <= 1:
                        ally_def_flat_buff[_al_gm.uid] = ally_def_flat_buff.get(_al_gm.uid, 0.0) + 150.0
            elif _dev_ab.device_id == "trap_013_blower":
                _b_dir = int(_dev_ab.direction) % 4
                _bfdr, _bfdc = _DIR_VECS_G6[_b_dir]
                for _al_bw in deployed_allies:
                    if _al_bw.is_trap or _al_bw.uid in ally_blower_atk_mult:
                        continue
                    _bw_dr = _al_bw.hint.row - _dev_ab.row
                    _bw_dc = _al_bw.hint.col - _dev_ab.col
                    _bw_fwd = _bw_dr * _bfdr + _bw_dc * _bfdc
                    _bw_lat = abs(_bw_dr * _bfdc - _bw_dc * _bfdr)
                    if 0.0 <= _bw_fwd <= 3.5 and _bw_lat <= 0.65:
                        _al_dir = int(_al_bw.hint.direction) % 4
                        if _al_dir == _b_dir:
                            ally_blower_atk_mult[_al_bw.uid] = 1.30
                        elif _al_dir == (_b_dir + 2) % 4:
                            ally_blower_atk_mult[_al_bw.uid] = 0.70

        def _is_ally_untargetable_ranged(al: _AllyUnit) -> bool:
            if al.devoured_by_eid >= 0:
                return True
            if al.tile_camouflage or al.innate_stealth:
                return True
            if al.skill_stealth and (al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0):
                return True
            return False

        def _ally_eff_def(al: _AllyUnit) -> float:
            sk_on_al = al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0
            eff_act_def = al.second_cast_def if (al.infinite_on and al.second_cast_def > 0.0) else al.active_def
            d_val = (eff_act_def if sk_on_al else al.base_def) * al.tile_def_mult
            # Phalanx Caster trait: +200% DEF while skill is INACTIVE!
            if al.is_phalanx and not sk_on_al:
                d_val *= 3.0
            # Time-stacking DEF (e.g., Saria T1) & Second-Life DEF (Horn T2)
            if al.time_stacks > 0 and al.time_stack_def_pct > 0.0:
                d_val *= 1.0 + al.time_stacks * al.time_stack_def_pct
            if al.revived_second_life and al.talent_revive_def_pct > 0.0:
                d_val *= 1.0 + al.talent_revive_def_pct
            # Decaying on-deploy DEF buff (e.g., Gravel S1 +400% decaying over 12s)
            if al.deploy_def_buff_left > 0.0 and al.deploy_def_buff_total > 0.0 and al.on_deploy_def_pct > 0.0:
                d_val *= 1.0 + al.on_deploy_def_pct * (al.deploy_def_buff_left / al.deploy_def_buff_total)
            # Shining S3 % DEF aura + Squad class DEF buff (Siege T1) + Shining T1 flat DEF + Bard Inspiration DEF
            d_val *= 1.0 + ally_def_pct_buff.get(al.uid, 0.0) + (prof_def_bonus.get(al.profession, 0.0) if al.profession else 0.0)
            d_val += ally_def_flat_buff.get(al.uid, 0.0) + ally_insp_def_buff.get(al.uid, 0.0)
            if al.def_debuff_left > 0.0 and al.def_debuff_pct > 0.0:
                d_val *= max(0.10, 1.0 - al.def_debuff_pct)
            if al.def_debuff_flat_left > 0.0 and al.def_debuff_flat > 0.0:
                d_val -= al.def_debuff_flat
            if al.corrosion_def_loss > 0.0:
                d_val -= al.corrosion_def_loss
            d_val = max(0.0, d_val)
            if al.is_mon3tr and al.owner_uid >= 0:
                kal = allies[al.owner_uid]
                if (not kal.deployed) or ((al.hint.row, al.hint.col) not in kal.base_cells):
                    d_val = 0.0
            return d_val

        def _ally_eff_res(al: _AllyUnit) -> float:
            sk_on_al = al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0
            r_val = float(al.res)
            # Phalanx Caster trait: +20 RES while skill is INACTIVE!
            if al.is_phalanx and not sk_on_al:
                r_val += 20.0
            # Nightingale T1 flat RES + Nightingale S3 +150% RES aura!
            r_val = (r_val + ally_res_flat_buff.get(al.uid, 0.0)) * (1.0 + ally_res_pct_buff.get(al.uid, 0.0))
            if al.frozen_left > 0.0:
                r_val -= 15.0
            if al.burn_res_debuff_left > 0.0:
                r_val -= 20.0
            return max(0.0, min(95.0, r_val))

        def _apply_cold_to_ally(al: _AllyUnit, dur: float, attacker: _EnemyUnit | None = None) -> None:
            nonlocal dp
            if al.is_trap or not al.deployed or dur <= 0.0:
                return
            # Authentic Arknights: Cold does NOT refresh or extend an active Freeze!
            if al.frozen_left > 0.0:
                return
            eff_dur = min(5.0, dur) * (0.5 if al.status_res_left > 0.0 else 1.0)
            if al.cold_left > 0.0:
                # Lee T2 (`유비무환`): spend DP to negate incoming Freeze & counter-stun attacker!
                if al.merchant_cc_negate_dp > 0.0 and al.merchant_cc_cd <= 0.0 and dp >= 5.0:
                    dp -= al.merchant_cc_negate_dp
                    al.merchant_cc_cd = 1.0
                    al.cold_left = 0.0
                    if attacker is not None and attacker.alive and not attacker.spec.stun_immune:
                        attacker.stun_left = max(attacker.stun_left, al.merchant_cc_counter_stun)
                    return
                # Cold + Cold -> Frozen (drops block, cannot attack, -15 RES!)
                al.frozen_left = max(al.frozen_left, eff_dur)
                al.cold_left = 0.0
            else:
                al.cold_left = max(al.cold_left, eff_dur)

        def _apply_stun_to_ally(al: _AllyUnit, dur: float, attacker: _EnemyUnit | None = None) -> None:
            nonlocal dp
            if al.is_trap or not al.deployed or dur <= 0.0:
                return
            if al.merchant_cc_negate_dp > 0.0 and al.merchant_cc_cd <= 0.0 and dp >= 5.0:
                dp -= al.merchant_cc_negate_dp
                al.merchant_cc_cd = 1.0
                if attacker is not None and attacker.alive and not attacker.spec.stun_immune:
                    attacker.stun_left = max(attacker.stun_left, al.merchant_cc_counter_stun)
                return
            al.stun_left = max(al.stun_left, dur)

        def _apply_damage_to_ally(
            al: _AllyUnit,
            raw_atk: float,
            dmg_type: str,
            *,
            attacker: _EnemyUnit | None = None,
            cur_t: float = 0.0,
            def_ignore_pct: float = 0.0,
            res_ignore_flat: float = 0.0,
            ep_buildup: float = 0.0,
            ep_type: str = "",
            is_dot_tick: bool = False,
        ) -> None:
            if al.is_trap or not al.deployed or al.devoured_by_eid >= 0:
                return
            # 1) Invulnerability startup (e.g., Mudrock S3 10s sleep)
            if al.skill_invuln_left > 0.0:
                return
            sk_on_al = al.skill_left > 0.0 or al.infinite_on or al.ammo_left > 0
            # 2) Hit-blocking Shield stacks (e.g., Mudrock T1, Nian T2, Archetto T1)
            if al.shield_stacks > 0:
                al.shield_stacks -= 1
                if al.shield_break_heal_ratio > 0.0:
                    al.hp = min(al.max_hp, al.hp + al.max_hp * al.shield_break_heal_ratio)
                if al.shield_break_sp > 0.0 and not sk_on_al and al.sp_cost > 0.0:
                    al.sp = min(al.sp_cost, al.sp + al.shield_break_sp)
                return

            eff_def = 0.0 if dmg_type == "ARTS" else _ally_eff_def(al) * max(0.0, 1.0 - def_ignore_pct)
            eff_res = max(0.0, _ally_eff_res(al) - res_ignore_flat)
            eff_raw = raw_atk
            if al.frozen_left > 0.0 and attacker is not None and attacker.spec.frozen_target_atk_mult > 1.0:
                eff_raw *= float(attacker.spec.frozen_target_atk_mult)
            if attacker is not None and attacker.spec.is_norport_spy and (not attacker.spy_first_hit_done) and attacker.spec.spy_first_hit_scale > 1.0:
                eff_raw *= float(attacker.spec.spy_first_hit_scale)
                attacker.spy_first_hit_done = True
            if runes.steam_env and attacker is not None:
                if steam_grid.get(_enemy_tile_rc(attacker), 0) == 2:
                    eff_raw *= 1.25
            dmg = _calc_damage(eff_raw, dmg_type, eff_def, eff_res)
            if dmg_type != "TRUE" and attacker is not None:
                if has_terrain_dmg_ctrl:
                    _er_e, _ec_e = _enemy_tile_rc(attacker)
                    _el_e = _tile_elev(_er_e, _ec_e)
                    _el_a = _tile_elev(al.hint.row, al.hint.col)
                    if _el_e > _el_a:
                        dmg *= 1.30
                    elif _el_e < _el_a:
                        dmg *= 0.70
                _eyy = attacker.yin_yang
                _ayy = _ally_yinyang(al)
                if _eyy >= 0 and _ayy >= 0:
                    dmg *= 0.60 if _eyy == _ayy else 1.40
            if runes.steam_env and (not is_dot_tick) and steam_grid.get((al.hint.row, al.hint.col), 0) == 1:
                dmg *= 0.65
            if has_fountain_dev and (not is_dot_tick) and attacker is not None and _enemy_tile_rc(attacker) in fragrance_tiles:
                dmg *= 0.60
            # 2.5) Glass shield flat damage threshold negation (e.g., Lin T1 <=200, S3 <=600!)
            if al.talent_dmg_threshold > 0.0 and dmg_type != "TRUE":
                eff_thresh = al.talent_dmg_threshold * (al.skill_dmg_threshold_mult if sk_on_al else 1.0)
                if dmg <= eff_thresh:
                    return
            # 2.6) Passive & Active/Infinite skill reflect on hit (Mlynar T2, Hoshiguma S2, Hoshiguma Alt S1, Nian S2, Bubble S2!)
            if attacker is not None and attacker.alive:
                if al.talent_on_damaged_cold_sec > 0.0 and not attacker.spec.frozen_immune:
                    if attacker.frozen_left <= 0.0:
                        eff_dc = min(5.0, al.talent_on_damaged_cold_sec)
                        if attacker.cold_left > 0.0:
                            attacker.frozen_left = max(attacker.frozen_left, eff_dc)
                            attacker.cold_left = 0.0
                        else:
                            attacker.cold_left = max(attacker.cold_left, eff_dc)
                if al.talent_reflect_atk_scale > 0.0:
                    _ra, r_def, r_res, _rb, _rs = _enemy_eff_stats(attacker)
                    r_atk_base = (
                        al.base_atk * (1.0 + 2.0 * al.liberator_charge * (al.liberator_skill_trait_mult if sk_on_al else 1.0))
                        if al.is_liberator
                        else al.base_atk
                    )
                    r_dmg_t = "TRUE" if al.talent_reflect_is_true else ("PHYSICAL" if al.talent_reflect_is_physical else "ARTS")
                    _apply_enemy_hp_loss(attacker, _calc_damage(r_atk_base * al.talent_reflect_atk_scale, r_dmg_t, r_def, r_res))
                if sk_on_al and al.skill_reflect_atk_scale > 0.0:
                    _ra, r_def, r_res, _rb, _rs = _enemy_eff_stats(attacker)
                    if al.skill_reflect_uses_def:
                        r_base_s = _ally_eff_def(al)
                    else:
                        r_base_s = (al.second_cast_atk if (al.infinite_on and al.second_cast_atk > 0.0) else al.active_atk) * ally_blower_atk_mult.get(al.uid, 1.0) + ally_insp_atk_buff.get(al.uid, 0.0)
                    r_dmg_t_s = "PHYSICAL" if al.skill_reflect_is_physical else "ARTS"
                    _apply_enemy_hp_loss(attacker, _calc_damage(r_base_s * al.skill_reflect_atk_scale, r_dmg_t_s, r_def, r_res))
            # 3) Damage reduction (general + race-specific + active skill) & deterministic dodge (incl. Nightingale S3 Arts dodge)
            if dmg_type != "TRUE":
                if al.dmg_reduction > 0.0:
                    dmg *= max(0.20, 1.0 - al.dmg_reduction)
                if (
                    al.race_dmg_reduction > 0.0
                    and attacker is not None
                    and any(al.race_dmg_reduction_tag in r for r in attacker.spec.races)
                ):
                    dmg *= max(0.20, 1.0 - al.race_dmg_reduction)
                if sk_on_al and al.skill_dmg_reduction > 0.0:
                    dmg *= max(0.20, 1.0 - al.skill_dmg_reduction)
                if al.is_abyssal_hunter and max_abyssal_dmg_red > 0.0:
                    dmg *= max(0.15, 1.0 - max_abyssal_dmg_red)
                # Abjurer (blessing) Sanctuary: 15% DR for allies in range below 40% HP!
                if al.hp < al.max_hp * 0.40 and any(
                    ab.is_abjurer and (al.hint.row, al.hint.col) in (ab.skill_cells if (ab.skill_left > 0.0 or ab.infinite_on) else ab.base_cells)
                    for ab in deployed_allies
                ):
                    dmg *= 0.85
                eff_dodge = al.dodge_prob
                if sk_on_al and al.skill_dodge_prob > 0.0 and ((not al.skill_dodge_phys_only) or dmg_type == "PHYSICAL"):
                    eff_dodge = max(eff_dodge, al.skill_dodge_prob)
                if dmg_type == "ARTS":
                    eff_dodge = max(eff_dodge, ally_arts_dodge_buff.get(al.uid, 0.0))
                if eff_dodge > 0.0:
                    dmg *= max(0.25, 1.0 - eff_dodge)

            # 4) Absorb Barrier (e.g., Penance T1 + T2 Arts thorns reflect using effective ATK)
            if al.barrier_hp > 0.0:
                if al.barrier_thorns_atk_scale > 0.0 and attacker is not None and attacker.alive:
                    _a_atk, _a_def, a_res, _a_bat, _a_spd = _enemy_eff_stats(attacker)
                    _th_atk_base = (al.active_atk if sk_on_al else al.base_atk) * ally_blower_atk_mult.get(al.uid, 1.0) + ally_insp_atk_buff.get(al.uid, 0.0)
                    thorns_dmg = _calc_damage(
                        _th_atk_base * al.barrier_thorns_atk_scale,
                        "ARTS",
                        0.0,
                        a_res,
                    )
                    _apply_enemy_hp_loss(attacker, thorns_dmg)
                if al.barrier_hp >= dmg:
                    al.barrier_hp -= dmg
                    dmg = 0.0
                else:
                    dmg -= al.barrier_hp
                    al.barrier_hp = 0.0

            al.hp -= dmg

            # 4.2) On-damaged flat HP heal (e.g., Ulpianus T1: 100 HP / 160 HP below 50% HP, doubled by S2!)
            if dmg > 0.0 and al.hp > 0.0 and al.on_damaged_heal_flat > 0.0 and al.doll_left <= 0.0:
                can_trigger_heal = True
                if is_dot_tick:
                    if al.on_damaged_dot_cd > 1e-6:
                        can_trigger_heal = False
                    else:
                        al.on_damaged_dot_cd = 0.8
                if can_trigger_heal:
                    hp_r_dmg = al.hp / max(1.0, al.max_hp)
                    h_base = (
                        al.on_damaged_heal_low_hp_flat
                        if hp_r_dmg < al.on_damaged_heal_low_hp_ratio
                        else al.on_damaged_heal_flat
                    )
                    h_mult = al.skill_on_damaged_heal_mult if sk_on_al else 1.0
                    al.hp = min(al.max_hp, al.hp + h_base * h_mult)

            # 4.5) Elemental Damage Buildup & 1000-Gauge Burst (Nervous / Corrosion / Burn / Necrosis)
            if ep_buildup > 0.0 and ep_type:
                ep_dr = ally_range_elem_dr.get(al.uid, 0.0)
                al.elem_type_active = ep_type
                al.elem_gauge += ep_buildup * max(0.0, 1.0 - ep_dr)
                if al.elem_gauge >= 1000.0:
                    al.elem_gauge = 0.0
                    if ep_type == "NERVOUS":
                        al.hp -= 1000.0
                        al.stun_left = max(al.stun_left, 10.0)
                    elif ep_type == "CORROSION":
                        al.hp -= _calc_damage(800.0, "PHYSICAL", _ally_eff_def(al), _ally_eff_res(al))
                        al.corrosion_def_loss = min(500.0, al.corrosion_def_loss + 100.0)
                    elif ep_type == "BURN":
                        al.hp -= _calc_damage(1200.0, "ARTS", 0.0, _ally_eff_res(al))
                        al.burn_res_debuff_left = max(al.burn_res_debuff_left, 10.0)
                    elif ep_type == "NECROSIS":
                        al.necrosis_left = max(al.necrosis_left, 15.0)

            # 5) Defensive SP recovery (e.g., Mudrock S2, Liskarm, Penance S3)
            if al.sp_type == "INCREASE_WHEN_TAKEN_DAMAGE" and not sk_on_al and al.sp_cost > 0.0:
                al.sp = min(al.sp_cost, al.sp + 1.0)

            # 6) Emergency Defibrillation (Blaze T1) / Undying / Dollkeeper Substitute / Horn Second-Life Revive
            if (
                al.talent_undying_heal_ratio > 0.0
                and al.talent_undying_duration > 0.0
                and not al.undying_triggered
                and al.hp <= al.max_hp * 0.25
            ):
                al.undying_triggered = True
                al.undying_left = al.talent_undying_duration
                al.hp = min(al.max_hp, max(0.0, al.hp) + al.max_hp * al.talent_undying_heal_ratio)
            if al.undying_left > 0.0 and al.talent_undying_heal_ratio > 0.0:
                al.hp = max(al.hp, max(1.0, al.max_hp * 0.5))
            if al.hp <= 0.0:
                if (sk_on_al and al.skill_undying) or al.undying_left > 0.0:
                    al.hp = 1.0
                elif al.talent_undying_duration > 0.0 and not al.undying_triggered:
                    al.undying_triggered = True
                    al.undying_left = al.talent_undying_duration
                    al.hp = 1.0
                    if len(events) < 60:
                        events.append(
                            SimEvent(round(cur_t, 1), "SKILL", al.label, (al.hint.col, al.hint.row), f"불사 발동 ({al.talent_undying_duration:.0f}s)")
                        )
                elif al.is_dollkeeper and al.doll_left <= 0.0:
                    # Dollkeeper swaps into 20s Substitute instead of dying!
                    al.doll_left = 20.0
                    al.hp = al.max_hp
                    al.skill_left = 0.0
                    if al.blocked_enemy_ids:
                        for eid_dk in list(al.blocked_enemy_ids):
                            en_dk = enemy_by_eid.get(eid_dk)
                            if en_dk is not None and en_dk.blocked_by_uid == al.uid:
                                en_dk.blocked_by_uid = -1
                        al.blocked_enemy_ids.clear()
                    if len(events) < 60:
                        events.append(
                            SimEvent(round(cur_t, 1), "SKILL", al.label, (al.hint.col, al.hint.row), "대체 인형 전환 (20s)")
                        )
                elif al.talent_revive_once and not al.revived_second_life:
                    # Second-life revive (e.g., Horn T2: -50% max HP, full heal, +ASPD, +DEF; Pramanix Alter T2: 8s range freeze!)
                    al.revived_second_life = True
                    al.max_hp = max(300.0, al.max_hp * al.talent_revive_hp_mult)
                    al.hp = al.max_hp
                    if al.talent_revive_freeze_sec > 0.0:
                        rf_cells = al.skill_cells or al.base_cells
                        for en_rf in live_enemies:
                            if en_rf.alive and (not en_rf.invisible) and (not en_rf.spec.frozen_immune) and _enemy_in_ally_cells(en_rf, al, rf_cells):
                                en_rf.frozen_left = max(en_rf.frozen_left, al.talent_revive_freeze_sec)
                                en_rf.cold_left = 0.0
                    if len(events) < 60:
                        events.append(
                            SimEvent(round(cur_t, 1), "SKILL", al.label, (al.hint.col, al.hint.row), "혈전 부활 발동")
                        )

        def _award_ally_kill_stacks(killer: _AllyUnit) -> None:
            if killer.on_kill_stat_max_stacks <= 0 or killer.kill_stat_stacks >= killer.on_kill_stat_max_stacks:
                return
            killer.kill_stat_stacks += 1
            if killer.on_kill_hp_flat > 0.0:
                killer.max_hp += killer.on_kill_hp_flat
                killer.hp += killer.on_kill_hp_flat
            # Share 50% of Ulpianus T2 kill stacks to other Abyssal Hunters!
            if killer.on_kill_abyssal_share > 0.0:
                sh_hp = killer.on_kill_hp_flat * killer.on_kill_abyssal_share
                sh_atk = killer.on_kill_atk_flat * killer.on_kill_abyssal_share
                for other_al in allies:
                    if other_al.uid != killer.uid and other_al.is_abyssal_hunter:
                        if sh_hp > 0.0:
                            other_al.max_hp += sh_hp
                            if other_al.deployed:
                                other_al.hp += sh_hp
                            other_al.abyssal_bonus_hp_applied += sh_hp
                        if sh_atk > 0.0:
                            other_al.abyssal_bonus_atk_flat += sh_atk

        def _despawn_auto_unit(au: _AllyUnit) -> None:
            if not au.deployed:
                return
            au.deployed = False
            au.permanently_retired = True
            for eid_au in list(au.blocked_enemy_ids):
                en_au = enemy_by_eid.get(eid_au)
                if en_au is not None and en_au.blocked_by_uid == au.uid:
                    en_au.blocked_by_uid = -1
            au.blocked_enemy_ids.clear()

        def _spawn_auto_token_for_owner(
            owner: _AllyUnit,
            *,
            target_rc: tuple[int, int] | None = None,
            cur_t: float = 0.0,
            count_override: int | None = None,
        ) -> list[_AllyUnit]:
            spec = owner.auto_spawn_spec
            if spec is None or spec.trigger == "RETURN_MARKER":
                return []
            tok = spec.token
            tok_pos = str(tok.position or "MELEE").upper()
            if tok_pos == "RANGED":
                valid_bt = ("RANGED", "ALL")
            elif tok_pos == "ALL":
                valid_bt = ("MELEE", "RANGED", "ALL")
            else:
                valid_bt = ("MELEE", "ALL")

            occ_tiles = {(al_x.hint.row, al_x.hint.col) for al_x in allies if al_x.deployed and (not al_x.is_trap or spec.is_trap)}
            for al_mk in allies:
                if al_mk.deployed and al_mk.is_anchor_dash_skill and al_mk.anchor_dashed and al_mk.anchor_origin_hint is not None:
                    occ_tiles.add((al_mk.anchor_origin_hint.row, al_mk.anchor_origin_hint.col))
            for dev_c in battle_devices:
                if dev_c.active and (not dev_c.triggered) and dev_c.device_id == "trap_001_crate":
                    occ_tiles.add((dev_c.row, dev_c.col))

            orow, ocol = owner.hint.row, owner.hint.col
            cands: list[tuple[int, int]] = []
            if target_rc is not None:
                tr_t, tc_t = target_rc
                for dr_t, dc_t in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)):
                    nr_t, nc_t = tr_t + dr_t, tc_t + dc_t
                    if 0 <= nr_t < rows and 0 <= nc_t < cols:
                        cands.append((nr_t, nc_t))
            elif spec.adjacent_only:
                for dr_a, dc_a in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    nr_a, nc_a = orow + dr_a, ocol + dc_a
                    if 0 <= nr_a < rows and 0 <= nc_a < cols:
                        cands.append((nr_a, nc_a))
            elif spec.in_owner_range:
                pool_cells = owner.skill_cells | owner.base_cells
                cands = sorted(pool_cells)
            else:
                cands = [(r, c) for r in range(rows) for c in range(cols)]

            legal_cands = [
                (r, c)
                for (r, c) in dict.fromkeys(cands)
                if (r, c) not in occ_tiles
                and (r, c) not in runes.forbid_locations
                and grid[r][c].buildable_type in valid_bt
            ]
            if not legal_cands:
                return []

            # Rank candidate tiles authentically:
            # - Traps / blockers prefer tiles with/nearest live enemies or enemy path
            # - Wis'adel shadows prefer adjacent tiles (for camouflage!)
            def _tile_rank(rc: tuple[int, int]) -> tuple[float, float]:
                r, c = rc
                d_owner = abs(r - orow) + abs(c - ocol)
                min_en = min(
                    (math.hypot(e.row - r, e.col - c) for e in live_enemies if e.alive and not e.invisible),
                    default=99.0,
                )
                if spec.prefer_adjacent:
                    return (0.0 if d_owner == 1 else 1.0, min_en)
                if target_rc is not None:
                    return (math.hypot(r - target_rc[0], c - target_rc[1]), float(d_owner))
                if spec.is_trap or tok.block_cnt > 0:
                    return (min_en, float(d_owner))
                return (float(d_owner), min_en)

            legal_cands.sort(key=_tile_rank)

            existing = [
                al_e
                for al_e in allies
                if al_e.is_auto_spawned and al_e.deployed and al_e.owner_uid == owner.uid
            ]
            spawned: list[_AllyUnit] = []
            rid = tok.range_id or ("1-1" if (tok_pos == "MELEE" and tok.range_tiles >= 2) else "0-1")
            tok_offs = get_range_offsets_by_id(rid)
            for idx_s in range(count_override if count_override is not None else spec.spawn_count):
                if idx_s >= len(legal_cands):
                    break
                while len(existing) >= max(1, spec.max_active):
                    oldest = existing.pop(0)
                    _despawn_auto_unit(oldest)
                sr, sc = legal_cands[idx_s]
                occ_tiles.add((sr, sc))
                if tok.token_id == "token_10035_wisdel_wward":
                    t_cells = tuple(sorted(owner.skill_cells | owner.base_cells))
                else:
                    t_cells = tuple(project_range_to_grid(sr, sc, owner.hint.direction, tok_offs, rows, cols)) or ((sr, sc),)
                thint = TilePlacementHint(
                    row=sr,
                    col=sc,
                    direction=owner.hint.direction,
                    loadout=owner.hint.loadout,
                    role_tag=spec.role_tag,
                    reason=f"{owner.label} 스킬 자동 배치",
                    base_range_cells=t_cells,
                    skill_range_cells=t_cells,
                    is_token=True,
                    token_name=tok.name,
                    token_index=len(existing) + 1,
                    token_total=spec.max_active,
                    uses_deploy_limit=False,
                    owner_rc=(orow, ocol),
                    pre_deployed=False,
                )
                su = _build_ally_unit(len(allies), thint, stage, roster)
                su.owner_uid = owner.uid
                su.deployed = True
                su.deployed_at_sec = cur_t
                su.is_auto_spawned = True
                su.despawn_on_owner_skill_end = not spec.persist_after_skill
                su.despawn_at_sec = (cur_t + spec.duration_sec) if spec.duration_sec > 0.0 else 0.0
                if spec.is_trap:
                    su.is_trap = True
                    su.base_atk = owner.base_atk * max(1.0, spec.trap_atk_scale)
                    su.active_atk = su.base_atk
                    su.damage_type = spec.trap_dmg_type
                    su.active_damage_type = spec.trap_dmg_type
                    su.auto_trap_stun_sec = spec.trap_stun_sec
                    su.auto_trap_sluggish_sec = spec.trap_sluggish_sec
                allies.append(su)
                deployed_allies.append(su)
                existing.append(su)
                spawned.append(su)

                # One-time AoE damage / stun on summon spawn (Nearl Alter S3, Beeswax S2, Rosmontis S3)
                if spec.spawn_aoe_atk_scale > 0.0 or spec.spawn_stun_sec > 0.0:
                    for en_sp in live_enemies:
                        if not en_sp.alive or en_sp.invisible or en_sp.revive_invuln > 0.0:
                            continue
                        if math.hypot(en_sp.col - sc, en_sp.row - sr) <= 1.35:
                            if spec.spawn_aoe_atk_scale > 0.0:
                                _ea_sp, ed_sp, er_sp, _eb_sp, _es_sp = _enemy_eff_stats(en_sp)
                                dm_sp = _calc_damage(owner.base_atk * spec.spawn_aoe_atk_scale, spec.spawn_aoe_dmg_type, ed_sp, er_sp)
                                _apply_enemy_hp_loss(en_sp, dm_sp * (1.0 + en_sp.fragile_pct))
                            if spec.spawn_stun_sec > 0.0 and not en_sp.spec.stun_immune:
                                en_sp.stun_left = max(en_sp.stun_left, spec.spawn_stun_sec)
                    _emit_blast(
                        cur_t,
                        0.6,
                        float(sc),
                        float(sr),
                        1.25,
                        (spec.spawn_aoe_dmg_type in ("ARTS", "TRUE")),
                        tok.name,
                    )
            return spawned

        for a in list(deployed_allies):
            if a.is_auto_spawned and a.despawn_at_sec > 0.0 and t >= a.despawn_at_sec:
                _despawn_auto_unit(a)
                continue
            if (
                a.auto_spawn_spec is not None
                and a.auto_spawn_spec.spawn_on_deploy_count > 0
                and not a.deploy_auto_spawned
            ):
                a.deploy_auto_spawned = True
                _spawn_auto_token_for_owner(
                    a, cur_t=t, count_override=a.auto_spawn_spec.spawn_on_deploy_count
                )
            if a.is_trap:
                continue
            if a.def_debuff_left > 0.0:
                a.def_debuff_left = max(0.0, a.def_debuff_left - dt)
                if a.def_debuff_left <= 0.0:
                    a.def_debuff_pct = 0.0
            if a.def_debuff_flat_left > 0.0:
                a.def_debuff_flat_left = max(0.0, a.def_debuff_flat_left - dt)
                if a.def_debuff_flat_left <= 0.0:
                    a.def_debuff_flat = 0.0
            if a.cold_left > 0.0:
                a.cold_left = max(0.0, a.cold_left - dt)
            if a.frozen_left > 0.0:
                a.frozen_left = max(0.0, a.frozen_left - dt)
            if a.aspd_debuff_left > 0.0:
                a.aspd_debuff_left = max(0.0, a.aspd_debuff_left - dt)
                if a.aspd_debuff_left <= 0.0:
                    a.aspd_debuff = 0.0
            if a.on_damaged_dot_cd > 0.0:
                a.on_damaged_dot_cd = max(0.0, a.on_damaged_dot_cd - dt)
            if a.burn_res_debuff_left > 0.0:
                a.burn_res_debuff_left = max(0.0, a.burn_res_debuff_left - dt)
            if a.necrosis_left > 0.0:
                a.necrosis_left = max(0.0, a.necrosis_left - dt)
                _apply_damage_to_ally(a, 100.0 * dt, "ARTS", cur_t=t, is_dot_tick=True)
            if a.dot_burn_left > 0.0:
                a.dot_burn_left = max(0.0, a.dot_burn_left - dt)
                if a.dot_burn_dps > 0.0:
                    _apply_damage_to_ally(a, a.dot_burn_dps * dt, "ARTS", cur_t=t, is_dot_tick=True)
                if a.dot_burn_left <= 0.0 and a.dot_burn_burst > 0.0:
                    # Burning brand expiration burst (e.g., Talulah DragonFire)
                    b_dmg = a.dot_burn_burst
                    a.dot_burn_burst = 0.0
                    a.dot_burn_dps = 0.0
                    for al_b in deployed_allies:
                        if (not al_b.is_trap) and math.hypot(al_b.hint.col - a.hint.col, al_b.hint.row - a.hint.row) <= 1.15:
                            _apply_damage_to_ally(al_b, b_dmg, "ARTS", cur_t=t)
            if a.bind_left > 0.0:
                caster_alive = a.bound_by_eid in enemy_by_eid and enemy_by_eid[a.bound_by_eid].alive
                if not caster_alive:
                    a.bind_left = 0.0
                    a.bound_by_eid = -1
                    a.bind_dps = 0.0
                else:
                    a.bind_left = max(0.0, a.bind_left - dt)
                    if a.bind_dps > 0.0:
                        _apply_damage_to_ally(a, a.bind_dps * dt, "ARTS", cur_t=t, is_dot_tick=True)
                    if a.bind_left <= 0.0:
                        a.bound_by_eid = -1
                        a.bind_dps = 0.0
            if a.skill_invuln_left > 0.0:
                a.skill_invuln_left = max(0.0, a.skill_invuln_left - dt)
                if a.skill_invuln_left <= 1e-6:
                    a.skill_invuln_left = 0.0
                    # Wake-up ground AoE stun when sleep startup ends (Mudrock S3: 5s ground stun in x-1!)
                    if a.skill_invuln_wakeup_stun_sec > 0.0:
                        stunned_n = 0
                        for en_w in live_enemies:
                            if (
                                not en_w.alive
                                or en_w.invisible
                                or en_w.revive_invuln > 0.0
                                or en_w.spec.motion == "FLY"
                                or en_w.spec.stun_immune
                            ):
                                continue
                            if _enemy_in_ally_cells(en_w, a, a.skill_cells):
                                en_w.stun_left = max(en_w.stun_left, a.skill_invuln_wakeup_stun_sec)
                                stunned_n += 1
                        if stunned_n > 0 and len(events) < 80:
                            events.append(
                                SimEvent(
                                    round(t, 1),
                                    "SKILL",
                                    a.label,
                                    (a.hint.col, a.hint.row),
                                    f"각성 기절 {stunned_n}체 ({a.skill_invuln_wakeup_stun_sec:.0f}s)",
                                )
                            )
            if a.stun_left > 0.0:
                a.stun_left = max(0.0, a.stun_left - dt)
            if a.stun_left > 0.0 or a.frozen_left > 0.0 or a.skill_invuln_left > 0.0:
                if a.blocked_enemy_ids:
                    for eid in list(a.blocked_enemy_ids):
                        en_b = enemy_by_eid.get(eid)
                        if en_b is not None and en_b.blocked_by_uid == a.uid:
                            en_b.blocked_by_uid = -1
                    a.blocked_enemy_ids.clear()

            # Periodic Shield regeneration (e.g., Mudrock T1: +1 shield every 9s up to max 3)
            if a.shield_interval > 0.0 and a.shield_stacks < a.shield_max_stacks:
                a.shield_timer -= dt
                if a.shield_timer <= 1e-6:
                    a.shield_stacks = min(a.shield_max_stacks, a.shield_stacks + 1)
                    a.shield_timer = a.shield_interval

            if a.status_res_left > 0.0:
                a.status_res_left = max(0.0, a.status_res_left - dt)
            if a.merchant_cc_cd > 0.0:
                a.merchant_cc_cd = max(0.0, a.merchant_cc_cd - dt)
            if a.deploy_def_buff_left > 0.0:
                a.deploy_def_buff_left = max(0.0, a.deploy_def_buff_left - dt)
            if a.doll_left > 0.0:
                a.doll_left = max(0.0, a.doll_left - dt)
                if a.doll_left <= 0.0:
                    a.hp = a.max_hp  # Dollkeeper revives to 100% HP after 20s Substitute!
            # Merchant trait: consumes 3 DP (or 2 DP w/ Module X) every 3.0s (retreats if out of DP)
            if a.is_merchant:
                a.merchant_dp_timer -= dt
                if a.merchant_dp_timer <= 1e-6:
                    a.merchant_dp_timer = 3.0
                    m_cost = max(0.0, a.merchant_dp_cost)
                    if dp >= m_cost:
                        dp -= m_cost
                    else:
                        _dismiss_unit(a, enemy_by_eid, voluntary=True, reason="상인 DP 부족 퇴각", cur_t=t)
                        continue
            # Periodic SP talent (e.g., Ifrit T2 +2 SP every 5.5s) & Time-stacking talent (Saria T1)
            if a.periodic_sp_interval > 0.0 and a.periodic_sp_gain > 0.0 and a.sp_cost > 0.0:
                if a.skill_left <= 0.0 and not a.infinite_on and a.ammo_left <= 0:
                    a.periodic_sp_timer -= dt
                    if a.periodic_sp_timer <= 1e-6:
                        a.sp = min(a.sp_cost, a.sp + a.periodic_sp_gain)
                        a.periodic_sp_timer = a.periodic_sp_interval
            if a.time_stack_interval > 0.0 and a.time_stacks < a.time_stack_max:
                a.time_stack_timer -= dt
                if a.time_stack_timer <= 1e-6:
                    a.time_stacks += 1
                    a.time_stack_timer = a.time_stack_interval

            sk_on_now = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            # Liberator trait ramp: charges 0.0 -> 1.0 (+200% ATK) over 40s while skill is INACTIVE!
            if a.is_liberator and not sk_on_now:
                a.liberator_charge = min(1.0, a.liberator_charge + dt / 40.0)
            # Self-regen + unblocked regen + global aura regen + Bard range regen (heals even unhealables!) + skill heal aura
            unblk_hps = a.unblocked_regen_hps if not a.blocked_enemy_ids else 0.0
            sk_hps = a.skill_regen_hps if sk_on_now else 0.0
            range_reg = ally_range_regen_hps.get(a.uid, 0.0)
            range_heal = 0.0 if a.cannot_be_healed_by_allies else ally_range_heal_hps.get(a.uid, 0.0)
            hot_h = 0.0
            hot_el = 0.0
            if a.hot_left > 0.0:
                hot_h = 0.0 if a.cannot_be_healed_by_allies else a.hot_hps
                hot_el = a.hot_elem_hps
                a.hot_left = max(0.0, a.hot_left - dt)
                if a.hot_left <= 1e-6:
                    a.hot_hps = 0.0
                    a.hot_elem_hps = 0.0
                    a.hot_stacks = 0
            elem_rec = ally_range_elem_hps.get(a.uid, 0.0) + hot_el
            if elem_rec > 0.0 and a.elem_gauge > 0.0:
                a.elem_gauge = max(0.0, a.elem_gauge - elem_rec * dt)
            tile_pct_hps = a.max_hp * a.tile_regen_pct_per_sec if a.tile_regen_pct_per_sec > 0.0 else 0.0
            abyssal_hps = (a.max_hp * max_abyssal_regen_pct) if (a.is_abyssal_hunter and max_abyssal_regen_pct > 0.0) else 0.0
            total_hps = a.tile_regen_hps + tile_pct_hps + a.self_hps + abyssal_hps + unblk_hps + global_aura_hps + range_reg + range_heal + hot_h + sk_hps
            if total_hps > 0.0 and a.doll_left <= 0.0 and a.devoured_by_eid < 0:
                a.hp = min(a.max_hp, a.hp + total_hps * dt)
            if a.is_geek and a.skill_invuln_left <= 0.0 and a.devoured_by_eid < 0:
                a.hp -= a.max_hp * 0.03 * dt
            if a.tile_hazard_dps > 0.0 and a.skill_invuln_left <= 0.0 and a.devoured_by_eid < 0:
                _on_wp_safe = (a.hint.row, a.hint.col) in waterproof_tiles and (
                    0 <= a.hint.row < rows and 0 <= a.hint.col < cols and grid[a.hint.row][a.hint.col].tile_key in ("tile_deepwater", "tile_deepsea")
                )
                if not _on_wp_safe:
                    a.hp -= a.tile_hazard_dps * dt
            # Wave g7: Here A People Sows (act31side) clean farmland regen vs blight
            if runes.farm_pollute_env and (not a.is_trap) and a.devoured_by_eid < 0:
                _fr_a, _fc_a = a.hint.row, a.hint.col
                if 0 <= _fr_a < rows and 0 <= _fc_a < cols and grid[_fr_a][_fc_a].tile_key in ("tile_ftplant_road", "tile_ftplant_roadf", "tile_ftplant_wall"):
                    if (_fr_a, _fc_a) in polluted_farm_tiles:
                        if a.skill_invuln_left <= 0.0:
                            _apply_damage_to_ally(a, runes.farm_blight_dps * dt, "ARTS", cur_t=t, is_dot_tick=True)
                    elif not a.cannot_be_healed_by_allies and runes.farm_regen_hps > 0.0:
                        a.hp = min(a.max_hp, a.hp + runes.farm_regen_hps * dt)
            if runes.global_periodic_true_dps > 0.0 and a.skill_invuln_left <= 0.0 and a.doll_left <= 0.0 and a.devoured_by_eid < 0:
                a.hp -= runes.global_periodic_true_dps * dt
            if a.tile_volcano_dmg > 0.0 and a.tile_volcano_cd > 0.0 and a.skill_invuln_left <= 0.0:
                a.tile_volcano_timer -= dt
                if a.tile_volcano_timer <= 1e-6:
                    a.tile_volcano_timer = a.tile_volcano_cd
                    _apply_damage_to_ally(a, a.tile_volcano_dmg, "TRUE", cur_t=t)
            if sk_on_now:
                a.skill_elapsed_sec += dt
            else:
                a.skill_elapsed_sec = 0.0
            if sk_on_now and a.skill_hp_drain_hps > 0.0:
                _drain_ramp = (
                    min(1.0, max(0.0, a.skill_elapsed_sec / a.skill_hp_drain_ramp_sec))
                    if a.skill_hp_drain_ramp_sec > 0.0
                    else 1.0
                )
                a.hp -= a.skill_hp_drain_hps * _drain_ramp * dt
                if a.hp <= 0.0:
                    if a.skill_undying or a.undying_left > 0.0:
                        a.hp = 1.0
                    elif a.talent_undying_duration > 0.0 and not a.undying_triggered:
                        a.undying_triggered = True
                        a.undying_left = a.talent_undying_duration
                        a.hp = 1.0

            # Undying timer expiration (Surtr T2 forced retreat after 9s; Blaze T1 keeps remaining HP!)
            if a.undying_left > 0.0:
                a.undying_left = max(0.0, a.undying_left - dt)
                if a.undying_left <= 0.0 and a.talent_undying_heal_ratio <= 0.0:
                    a.hp = 0.0

            # Active skill zone DPS & Passive ground Arts zone DPS (e.g., Pramanix Alter T1 Snowfall!)
            if sk_on_now and a.skill_zone_dps_ratio > 0.0:
                z_dmg = a.active_atk * a.skill_zone_dps_ratio * dt
                for e in live_enemies:
                    if not e.alive or e.invisible or e.revive_invuln > 0.0:
                        continue
                    if _enemy_in_ally_cells(e, a, a.skill_cells):
                        _za, z_def, z_res, _zb, _zs = _enemy_eff_stats(e)
                        z_hit = _calc_damage(z_dmg, a.active_damage_type, z_def, z_res)
                        z_frag = 1.0 + e.fragile_pct + (e.arts_fragile_pct if a.active_damage_type == "ARTS" else 0.0)
                        _apply_enemy_hp_loss(e, z_hit * z_frag, hits=dt, is_dot=True)
            elif (not sk_on_now) and a.passive_zone_dps_ratio > 0.0:
                pz_dmg = a.base_atk * a.passive_zone_dps_ratio * dt
                for e in live_enemies:
                    if not e.alive or e.invisible or e.revive_invuln > 0.0 or e.spec.motion == "FLY":
                        continue
                    if _enemy_in_ally_cells(e, a, a.base_cells):
                        _za, z_def, z_res, _zb, _zs = _enemy_eff_stats(e)
                        z_hit = _calc_damage(pz_dmg, "ARTS", z_def, z_res)
                        z_frag = 1.0 + e.fragile_pct + e.arts_fragile_pct
                        _apply_enemy_hp_loss(e, z_hit * z_frag, hits=dt, is_dot=True)

            # Skill timer & authentic SP regeneration (including class-specific SP auras like Suzuran T1!)
            if a.infinite_on and a.infinite_dp_per_sec > 0.0:
                dp = min(max_dp, dp + a.infinite_dp_per_sec * dt)
            if a.skill_left > 0.0:
                a.skill_left = max(0.0, a.skill_left - dt)
                if a.dp_gen_amount > 0.0 and a.duration > 0.0:
                    dp = min(max_dp, dp + (a.dp_gen_amount / a.duration) * dt)
                # Wave g10: Gnosis S3 extends Frozen state on enemies in range while skill is active
                if a.skill_end_freeze_shatter_scale > 0.0 and a.skill_left > 0.0:
                    for _eg in live_enemies:
                        if _eg.alive and _eg.frozen_left > 0.0 and _enemy_in_ally_cells(_eg, a, a.skill_cells):
                            _eg.frozen_left = max(_eg.frozen_left, 0.25)
                if a.skill_left <= 0.0:
                    # Wave g10: Gnosis S3 end-of-skill shatter on all Frozen enemies in skill range
                    if a.skill_end_freeze_shatter_scale > 0.0:
                        _sh_raw = a.base_atk * a.skill_end_freeze_shatter_scale * a.talent_crit_mult * a.tile_atk_mult
                        for _eg in live_enemies:
                            if _eg.alive and (not _eg.invisible) and _eg.revive_invuln <= 0.0 and _eg.frozen_left > 0.0 and _enemy_in_ally_cells(_eg, a, a.skill_cells):
                                _eg.frozen_left = 0.0
                                _ea_g, _ed_g, _er_g, _, _ = _enemy_eff_stats(_eg)
                                _sh_frag = 1.0 + _eg.fragile_pct + _eg.arts_fragile_pct
                                _apply_enemy_hp_loss(_eg, _calc_damage(_sh_raw, "ARTS", _ed_g, _er_g) * _sh_frag)
                    if a.is_liberator:
                        a.liberator_charge = 0.0  # Liberator resets trait ramp when skill ends!
                        if a.blocked_enemy_ids:
                            for eid_l in list(a.blocked_enemy_ids):
                                en_l = enemy_by_eid.get(eid_l)
                                if en_l is not None and en_l.blocked_by_uid == a.uid:
                                    en_l.blocked_by_uid = -1
                            a.blocked_enemy_ids.clear()
                    if a.skill_hp_applied > 0.0:
                        a.max_hp = max(300.0, a.max_hp - a.skill_hp_applied)
                        a.hp = min(a.hp, a.max_hp)
                        a.skill_hp_applied = 0.0
                    if a.skill_end_self_stun_sec > 0.0:
                        a.stun_left = max(a.stun_left, a.skill_end_self_stun_sec)
                        if a.blocked_enemy_ids:
                            for eid_ss in list(a.blocked_enemy_ids):
                                en_ss = enemy_by_eid.get(eid_ss)
                                if en_ss is not None and en_ss.blocked_by_uid == a.uid:
                                    en_ss.blocked_by_uid = -1
                            a.blocked_enemy_ids.clear()
                    for child_se in allies:
                        if (
                            child_se.is_auto_spawned
                            and child_se.deployed
                            and child_se.owner_uid == a.uid
                            and child_se.despawn_on_owner_skill_end
                        ):
                            _despawn_auto_unit(child_se)
                    if a.is_anchor_dash_skill and a.anchor_origin_hint is not None:
                        orig_h = a.anchor_origin_hint
                        was_dashed = a.anchor_dashed
                        if was_dashed and a.blocked_enemy_ids:
                            for eid_u in list(a.blocked_enemy_ids):
                                en_u = enemy_by_eid.get(eid_u)
                                if en_u is not None and en_u.blocked_by_uid == a.uid:
                                    en_u.blocked_by_uid = -1
                            a.blocked_enemy_ids.clear()
                        _relocate_ally_to_hint(a, orig_h, stage)
                        a.anchor_dashed = False
                        if was_dashed and len(events) < 80:
                            events.append(
                                SimEvent(
                                    round(t, 1),
                                    "SKILL",
                                    a.label,
                                    (orig_h.col, orig_h.row),
                                    "S3 종료 — 원래 위치로 복귀",
                                )
                            )
            elif a.ammo_left > 0:
                # Ammo skill stays armed until all rounds are fired (no SP regen while loaded)
                pass
            elif not a.infinite_on and a.sp_cost > 0.0 and a.doll_left <= 0.0 and a.devoured_by_eid < 0:
                sp_cap = a.sp_cost * max(1, a.max_charges)
                if a.sp_type == "INCREASE_WITH_TIME":
                    # Duelist Defender trait: SP ONLY recovers while blocking an enemy!
                    if (not a.is_duelist) or bool(a.blocked_enemy_ids):
                        eff_sp_bonus = max(max_sp_aura, prof_sp_aura.get(a.profession, 0.0))
                        _storm_sp_m = 1.0
                        if not _is_in_beacon_zone(float(a.hint.row), float(a.hint.col)):
                            if toxic_polluted_timers.get((a.hint.row, a.hint.col), 0.0) > 0.0:
                                _storm_sp_m = 0.5
                            for _es_p in live_enemies:
                                if _es_p.alive and _es_p.spec.storm_aura_dps > 0.0 and _es_p.spec.storm_sp_recover_ratio < 0.0:
                                    _srad = min(3.0, max(0.8, _es_p.spec.storm_aura_radius) + 0.2 * _es_p.storm_boost_stacks)
                                    if math.hypot(a.hint.row - _es_p.row, a.hint.col - _es_p.col) <= _srad:
                                        _storm_sp_m = max(0.1, min(1.0, 1.0 + _es_p.spec.storm_sp_recover_ratio))
                                        break
                        a.sp = min(sp_cap, a.sp + dt * (1.0 + eff_sp_bonus) * _storm_sp_m * _flux_sp_mult.get(a.uid, 1.0))
                        if has_fountain_dev and (a.hint.row, a.hint.col) in fragrance_tiles:
                            a.sp = min(sp_cap, a.sp + 2.0 * dt)
                if a.sp >= a.sp_cost:
                    # Guardian / Hybrid instant charge-heal skills (Saria S1/S2, Shu S1, Nearl S1, Gummy S1):
                    # Fires immediately in Step 4 whenever an ally in `skill_cells` drops below threshold,
                    # without interrupting normal melee attacks!
                    if a.is_hybrid_heal and a.is_power_strike and a.active_damage_type == "HEAL":
                        hp_thr = 0.82 if a.active_targets >= 2 else 0.58
                        heal_cands = [
                            al
                            for al in deployed_allies
                            if (not al.is_trap)
                            and (not al.cannot_be_healed_by_allies)
                            and al.doll_left <= 0.0
                            and al.hp < al.max_hp * hp_thr
                            and (al.hint.row, al.hint.col) in a.skill_cells
                        ]
                        if heal_cands:
                            heal_cands.sort(key=lambda al: al.hp / max(1.0, al.max_hp))
                            for tgt in heal_cands[: max(1, a.active_targets)]:
                                was_hurt = tgt.hp < tgt.max_hp
                                tgt.hp = min(tgt.max_hp, tgt.hp + a.active_atk)
                                if a.heal_sp_bonus > 0.0 and was_hurt and tgt.sp_cost > 0.0 and tgt.skill_left <= 0.0 and not tgt.infinite_on:
                                    tgt.sp = min(tgt.sp_cost * max(1, tgt.max_charges), tgt.sp + a.heal_sp_bonus)
                            a.sp = max(0.0, a.sp - a.sp_cost) if a.max_charges > 1 else 0.0
                            a.has_cast_skill = True
                        continue
                    # Tactical skill activation timing: DP-gen/infinite/AUTO immediate; manual heal/tank/DPS honor `skill_timing`
                    should_cast = False
                    timing = a.skill_timing
                    if a.dp_gen_amount > 0.0 or a.is_infinite or a.second_cast_infinite:
                        should_cast = True
                    elif a.skill_dp_on_hit > 0.0:
                        # On-hit DP skills (Ines S2, Cantabile, Puzzle): cast immediately once any enemy is in skill range!
                        should_cast = any(
                            (not e.invisible)
                            and e.revive_invuln <= 0.0
                            and _enemy_in_ally_cells(e, a, a.skill_cells)
                            and (not a.ground_only or e.spec.motion != "FLY")
                            for e in live_enemies
                        )
                    elif a.skill_type == "AUTO" and (not a.is_power_strike) and (not a.shift_on_cast_instant) and (not a.is_pure_heal) and (not a.is_hybrid_heal):
                        should_cast = True
                    elif a.is_pure_heal or (a.is_hybrid_heal and a.active_damage_type == "HEAL"):
                        healables = [
                            al
                            for al in deployed_allies
                            if (not al.is_trap)
                            and (not al.cannot_be_healed_by_allies)
                            and (al.hint.row, al.hint.col) in a.skill_cells
                        ]
                        if healables:
                            if timing == "immediate":
                                should_cast = any(al.hp < al.max_hp * 0.85 for al in healables)
                            else:
                                crit_low = any(al.hp < al.max_hp * (0.55 if timing in ("save_emergency", "save_high_threat") else 0.62) for al in healables)
                                multi_inj = sum(1 for al in healables if al.hp < al.max_hp * 0.78) >= 2
                                heavy_under_fire = any(
                                    al.hp < al.max_hp * 0.84
                                    and any(
                                        (en_b := enemy_by_eid.get(eid)) is not None
                                        and _calc_damage(
                                            float(en_b.spec.atk),
                                            "ARTS" if en_b.spec.deals_arts else "PHYSICAL",
                                            _ally_eff_def(al),
                                            al.res,
                                        )
                                        >= al.max_hp * 0.18
                                        for eid in al.blocked_enemy_ids
                                    )
                                    for al in healables
                                )
                                if crit_low or multi_inj or heavy_under_fire:
                                    should_cast = True
                                elif timing == "auto" and any(al.hp < al.max_hp * 0.72 for al in healables):
                                    should_cast = not _high_threat_approaching(a, live_enemies, t, horizon_sec=14.0)
                        # Offensive support / sanctuary pure-heal skills (Suzuran S3, Saria S3, Shining S3, Nightingale S3)
                        if not should_cast and (
                            a.skill_fragile_mult > 1.0
                            or a.skill_arts_fragile_pct > 0.0
                            or a.skill_range_slow_pct > 0.0
                        ):
                            amp_targets = [
                                e
                                for e in live_enemies
                                if (not e.invisible)
                                and e.revive_invuln <= 0.0
                                and _enemy_in_ally_cells(e, a, a.skill_cells)
                            ]
                            if amp_targets and (
                                timing == "immediate"
                                or any(_is_high_threat_spec(e.spec, a) for e in amp_targets)
                                or len(amp_targets) >= 2
                                or any(e.remaining_steps <= 3.0 for e in amp_targets)
                            ):
                                should_cast = True
                        if not should_cast and (
                            a.skill_range_ally_def_pct > 0.0 or a.skill_range_ally_res_pct > 0.0
                        ) and healables:
                            # Cast sanctuary defensively when a boss or heavy enemy is attacking allies in range!
                            if any(
                                (not e.invisible)
                                and e.revive_invuln <= 0.0
                                and (e.spec.level_type in ("BOSS", "ELITE") or e.spec.aoe_skill_radius > 0.0)
                                and any(math.hypot(e.col - al.hint.col, e.row - al.hint.row) <= max(2.2, e.spec.range_radius) for al in healables)
                                for e in live_enemies
                            ):
                                should_cast = True
                    elif not a.is_power_strike:
                        in_sk_targets = [
                            e
                            for e in live_enemies
                            if (not e.invisible)
                            and e.revive_invuln <= 0.0
                            and _enemy_in_ally_cells(e, a, a.skill_cells)
                            and (not a.ground_only or e.spec.motion != "FLY")
                        ]
                        _has_supply_sk = (
                            max_dp < max_dp_ceil
                            and any(
                                d_s.active and (not d_s.triggered) and d_s.device_id == "trap_111_wdfarm" and (d_s.row, d_s.col) in a.skill_cells
                                for d_s in battle_devices
                            )
                        )
                        is_def_skill = (
                            (not a.is_ranged)
                            and (a.active_def > a.base_def * 1.15 or a.skill_dmg_reduction > 0.0 or a.skill_undying)
                            and a.active_atk <= a.base_atk * 1.15
                        )
                        if in_sk_targets or _has_supply_sk:
                            if not in_sk_targets and _has_supply_sk:
                                should_cast = True
                            elif timing == "immediate":
                                should_cast = True
                            elif is_def_skill:
                                blk_heavy = any(
                                    (en_b := enemy_by_eid.get(eid)) is not None
                                    and _calc_damage(
                                        float(en_b.spec.atk),
                                        "ARTS" if en_b.spec.deals_arts else "PHYSICAL",
                                        _ally_eff_def(a),
                                        a.res,
                                    )
                                    >= a.max_hp * 0.14
                                    for eid in a.blocked_enemy_ids
                                )
                                high_in = any(_is_high_threat_spec(e.spec, a) for e in in_sk_targets)
                                if timing == "save_emergency":
                                    should_cast = a.hp < a.max_hp * 0.60 or blk_heavy or len(a.blocked_enemy_ids) >= 2
                                elif timing == "save_high_threat":
                                    should_cast = high_in or a.hp < a.max_hp * 0.55 or len(a.blocked_enemy_ids) >= 2
                                else:  # auto
                                    should_cast = (
                                        a.hp < a.max_hp * 0.65
                                        or blk_heavy
                                        or high_in
                                        or len(a.blocked_enemy_ids) >= 2
                                        or not _high_threat_approaching(a, live_enemies, t, horizon_sec=14.0)
                                    )
                            else:
                                high_in = any(_is_high_threat_spec(e.spec, a) for e in in_sk_targets)
                                urgent_in = any(e.remaining_steps <= 3.0 for e in in_sk_targets)
                                multi_in = len(in_sk_targets) >= 2
                                danger_in = any(
                                    danger_map.threat_at(int(round(e.row)), int(round(e.col))) >= 0.65
                                    for e in in_sk_targets
                                )
                                if timing == "save_high_threat":
                                    should_cast = high_in or urgent_in or multi_in or danger_in or (next_spawn_idx >= total_enemies and len(live_enemies) <= len(in_sk_targets))
                                elif timing == "save_emergency":
                                    ally_low = any(
                                        (not al.is_trap) and (al.hint.row, al.hint.col) in a.skill_cells and al.hp < al.max_hp * 0.55
                                        for al in deployed_allies
                                    )
                                    should_cast = high_in or urgent_in or ally_low or (next_spawn_idx >= total_enemies and len(live_enemies) <= len(in_sk_targets))
                                else:  # auto: fire on high threat / danger zone / urgent / multi, OR when no bigger threat approaches soon!
                                    long_cd_burst = a.sp_cost >= 60.0
                                    if long_cd_burst:
                                        should_cast = (
                                            high_in
                                            or danger_in
                                            or urgent_in
                                            or len(in_sk_targets) >= 3
                                            or (next_spawn_idx >= total_enemies and len(live_enemies) <= len(in_sk_targets))
                                            or not _high_threat_approaching(a, live_enemies, t, horizon_sec=22.0)
                                        )
                                    else:
                                        should_cast = (
                                            high_in
                                            or danger_in
                                            or urgent_in
                                            or multi_in
                                            or not _high_threat_approaching(a, live_enemies, t, horizon_sec=12.0)
                                        )
                    if should_cast:
                        # Consume 1 charge worth of SP (preserving overflow multi-charge stacks!)
                        a.sp = max(0.0, a.sp - a.sp_cost) if a.max_charges > 1 else 0.0
                        a.has_cast_skill = True
                        a.skill_cast_count += 1
                        if a.skill_hp_bonus > 0.0 and a.skill_hp_applied <= 0.0:
                            a.max_hp += a.skill_hp_bonus
                            a.hp += a.skill_hp_bonus
                            a.skill_hp_applied = a.skill_hp_bonus
                        if a.skill_cast_heal_ratio > 0.0:
                            a.hp = min(a.max_hp, a.hp + a.max_hp * a.skill_cast_heal_ratio)
                        if a.skill_cast_barrier_ratio > 0.0:
                            cap_b = a.max_hp * max(a.barrier_max_ratio, a.skill_cast_barrier_ratio, 3.0)
                            a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.skill_cast_barrier_ratio)
                        if a.skill_invuln_startup > 0.0:
                            a.skill_invuln_left = a.skill_invuln_startup
                            if a.blocked_enemy_ids:
                                for eid_inv in list(a.blocked_enemy_ids):
                                    en_inv = enemy_by_eid.get(eid_inv)
                                    if en_inv is not None and en_inv.blocked_by_uid == a.uid:
                                        en_inv.blocked_by_uid = -1
                                a.blocked_enemy_ids.clear()
                        if a.is_ammo_skill and a.ammo_max > 0:
                            a.ammo_left = a.ammo_max
                        elif a.is_infinite or (a.second_cast_infinite and a.skill_cast_count >= 2):
                            a.infinite_on = True
                            a.skill_left = 0.0
                        elif a.duration > 0.0:
                            a.skill_left = a.duration
                        elif a.dp_gen_amount > 0.0:
                            dp = min(max_dp, dp + a.dp_gen_amount)
                        # One-time AoE damage / stun burst on skill cast or summon (Beeswax S2, Saileach S3, Rosmontis S3, Nearl2 S3, Yu S2)
                        if a.skill_cast_aoe_atk_scale > 0.0 or a.skill_cast_aoe_stun_sec > 0.0:
                            cast_dmg_t = a.active_damage_type if a.active_damage_type != "HEAL" else a.damage_type
                            for en_c in live_enemies:
                                if (
                                    not en_c.alive
                                    or en_c.invisible
                                    or en_c.revive_invuln > 0.0
                                    or (a.skill_cast_aoe_ground_only and en_c.spec.motion == "FLY")
                                ):
                                    continue
                                if not _enemy_in_ally_cells(en_c, a, a.skill_cells):
                                    continue
                                if a.skill_cast_aoe_atk_scale > 0.0:
                                    _ca, c_def, c_res, _cb, _cs = _enemy_eff_stats(en_c)
                                    c_raw = _calc_damage(a.base_atk * a.skill_cast_aoe_atk_scale, cast_dmg_t, c_def, c_res)
                                    c_frag = 1.0 + en_c.fragile_pct + (en_c.arts_fragile_pct if cast_dmg_t == "ARTS" else 0.0)
                                    _damage_enemy(en_c, c_raw * c_frag, cast_dmg_t)
                                if a.skill_cast_aoe_stun_sec > 0.0 and en_c.alive and not en_c.spec.stun_immune:
                                    en_c.stun_left = max(en_c.stun_left, a.skill_cast_aoe_stun_sec)
                        # Authentic Anchor Throw + Dash (Ulpianus S3): 1-time 6-tile throw -> 160% AoE + 6s Stun + dash to deployable tile!
                        if a.is_anchor_dash_skill:
                            if a.anchor_origin_hint is None:
                                a.anchor_origin_hint = a.hint
                            orig_r, orig_c = a.hint.row, a.hint.col
                            dir_vecs = ((0, 1), (1, 0), (0, -1), (-1, 0))
                            dr_a, dc_a = dir_vecs[a.hint.direction % 4]
                            land_r, land_c = orig_r, orig_c
                            hit_enemy_stop = False
                            for step_k in range(1, 7):
                                nr_a = orig_r + dr_a * step_k
                                nc_a = orig_c + dc_a * step_k
                                if not (0 <= nr_a < rows and 0 <= nc_a < cols):
                                    break
                                land_r, land_c = nr_a, nc_a
                                if any(
                                    en_p.alive
                                    and (not en_p.invisible)
                                    and en_p.revive_invuln <= 0.0
                                    and (not a.ground_only or en_p.spec.motion != "FLY")
                                    and math.hypot(en_p.col - nc_a, en_p.row - nr_a) <= 0.78
                                    for en_p in live_enemies
                                ):
                                    hit_enemy_stop = True
                                    break
                            # 1-time AoE burst (160% buffed ATK + 6.0s Stun around landing tile!)
                            atk_flat_add = a.kill_stat_stacks * a.on_kill_atk_flat + a.abyssal_bonus_atk_flat
                            atk_ratio_s3 = a.active_atk / max(1.0, a.base_atk)
                            buffed_s3_atk = (a.base_atk + atk_flat_add) * atk_ratio_s3 * a.talent_crit_mult * a.tile_atk_mult
                            if a.profession and prof_atk_bonus.get(a.profession, 0.0) > 0.0:
                                buffed_s3_atk *= 1.0 + prof_atk_bonus[a.profession]
                            if ally_atk_pct_buff.get(a.uid, 0.0) > 0.0:
                                buffed_s3_atk *= 1.0 + ally_atk_pct_buff[a.uid]
                            buffed_s3_atk *= ally_blower_atk_mult.get(a.uid, 1.0)
                            buffed_s3_atk += ally_insp_atk_buff.get(a.uid, 0.0)
                            imp_atk = buffed_s3_atk * a.anchor_impact_atk_scale
                            imp_rad = a.anchor_impact_radius + 0.10
                            imp_hits = 0
                            for en_a in live_enemies:
                                if (
                                    not en_a.alive
                                    or en_a.invisible
                                    or en_a.revive_invuln > 0.0
                                    or (a.ground_only and en_a.spec.motion == "FLY")
                                ):
                                    continue
                                if math.hypot(en_a.col - land_c, en_a.row - land_r) <= imp_rad:
                                    imp_hits += 1
                                    if en_a.shield_stacks > 0 and en_a.silenced_left <= 0.0:
                                        en_a.shield_stacks -= 1
                                    else:
                                        _ea_a, e_def_a, e_res_a, _eb_a, _es_a = _enemy_eff_stats(en_a)
                                        was_alive_a = en_a.hp > 0.0
                                        dmg_a = _calc_damage(imp_atk, "PHYSICAL", e_def_a, e_res_a) * (1.0 + en_a.fragile_pct)
                                        _apply_enemy_hp_loss(en_a, dmg_a)
                                        if was_alive_a and en_a.hp <= 0.0:
                                            _award_ally_kill_stacks(a)
                                    if a.anchor_impact_stun_sec > 0.0 and not en_a.spec.stun_immune:
                                        en_a.stun_left = max(en_a.stun_left, a.anchor_impact_stun_sec)
                            _emit_blast(
                                t,
                                0.8,
                                float(land_c),
                                float(land_r),
                                a.anchor_impact_radius,
                                False,
                                a.label,
                            )
                            # Teleport to landing tile if deployable melee & unoccupied; restrict 25s active range to 1-1 melee!
                            land_cell = stage.tile_grid[land_r][land_c]
                            can_dash_tile = (
                                (land_r, land_c) != (orig_r, orig_c)
                                and land_cell.buildable_type in ("MELEE", "ALL")
                                and (land_r, land_c) not in runes.forbid_locations
                                and not any(
                                    al_o.uid != a.uid and (not al_o.is_trap) and (al_o.hint.row, al_o.hint.col) == (land_r, land_c)
                                    for al_o in deployed_allies
                                )
                                and not any(
                                    dev_c.active and (not dev_c.triggered) and dev_c.device_id == "trap_001_crate" and (dev_c.row, dev_c.col) == (land_r, land_c)
                                    for dev_c in battle_devices
                                )
                            )
                            if can_dash_tile:
                                if a.blocked_enemy_ids:
                                    for eid_d in list(a.blocked_enemy_ids):
                                        en_d = enemy_by_eid.get(eid_d)
                                        if en_d is not None and en_d.blocked_by_uid == a.uid:
                                            en_d.blocked_by_uid = -1
                                    a.blocked_enemy_ids.clear()
                                melee_cells_list = [(land_r, land_c)]
                                fr_m, fc_m = land_r + dr_a, land_c + dc_a
                                if 0 <= fr_m < rows and 0 <= fc_m < cols:
                                    melee_cells_list.append((fr_m, fc_m))
                                melee_cells_tup = tuple(melee_cells_list)
                                dash_hint = TilePlacementHint(
                                    row=land_r,
                                    col=land_c,
                                    direction=a.hint.direction,
                                    loadout=a.hint.loadout,
                                    role_tag=a.hint.role_tag,
                                    reason=a.hint.reason,
                                    base_range_cells=melee_cells_tup,
                                    skill_range_cells=melee_cells_tup,
                                    base_range_id=a.hint.base_range_id,
                                    skill_range_label=a.hint.skill_range_label,
                                    is_token=a.hint.is_token,
                                    pre_deployed=a.hint.pre_deployed,
                                )
                                _relocate_ally_to_hint(a, dash_hint, stage)
                                a.anchor_dashed = True
                            else:
                                # Even when anchor lands on non-deployable tile, 25s active attacks stay 1-1 melee!
                                a.skill_cells = a.base_cells
                            if len(events) < 80:
                                move_txt = (
                                    f"({orig_c},{orig_r})→({land_c},{land_r}) 이동"
                                    if a.anchor_dashed
                                    else f"({land_c},{land_r}) 착탄(제자리)"
                                )
                                events.append(
                                    SimEvent(
                                        round(t, 1),
                                        "SKILL",
                                        a.label,
                                        (land_c, land_r),
                                        f"닻 투척 {move_txt} · {imp_hits}기 {int(round(a.anchor_impact_atk_scale * 100))}% 광역·{a.anchor_impact_stun_sec:.0f}s 기절",
                                    )
                                )
                        # Dynamic runtime auto-spawned summons/traps on skill cast (Wis'adel S3, Nearl2 S3, Rosmontis S3, Swire2 S2, etc.)
                        if a.auto_spawn_spec is not None and a.auto_spawn_spec.trigger == "ON_SKILL_CAST":
                            _spawn_auto_token_for_owner(a, cur_t=t)
                        # Instant-cast Shift skills (Shaw S2, Rope S2, Cliffheart S2, FEater S2, Enforcer S2, Weedy S3, Croissant S2, Ash S3)
                        if a.shift_on_cast_instant and a.shift_mode:
                            w_red_inst = 1 if any(
                                al_w.deployed and al_w.shift_global_weightless and (al_w.skill_left > 0.0 or al_w.infinite_on)
                                for al_w in deployed_allies
                            ) else 0
                            sk_en_cands = [
                                en_s for en_s in live_enemies
                                if en_s.alive and (not en_s.invisible) and en_s.revive_invuln <= 0.0
                                and _enemy_in_ally_cells(en_s, a, a.skill_cells)
                            ]
                            if a.shift_mode == "PULL":
                                # Hookmasters (e.g. Rope S2, Cliffheart S2) prioritize farthest enemies in range!
                                sk_en_cands.sort(key=lambda en_s: -math.hypot(en_s.col - a.hint.col, en_s.row - a.hint.row))
                            else:
                                sk_en_cands.sort(key=lambda en_s: en_s.remaining_steps)
                            hit_cap_s = max(1, int(a.active_targets))
                            for en_s in sk_en_cands[:hit_cap_s]:
                                _ea_s, e_def_s, e_res_s, _eb_s, _es_s = _enemy_eff_stats(en_s)
                                dmg_t_s = a.active_damage_type if a.active_damage_type != "HEAL" else a.damage_type
                                dmg_s = _calc_damage(a.active_atk, dmg_t_s, e_def_s, e_res_s)
                                _apply_enemy_hp_loss(en_s, dmg_s)
                                if a.skill_stun_sec > 0.0 and a.shift_wall_stun_sec <= 0.0 and not en_s.spec.stun_immune:
                                    en_s.stun_left = max(en_s.stun_left, a.skill_stun_sec)
                                if a.skill_sluggish_sec > 0.0:
                                    en_s.sluggish_left = max(en_s.sluggish_left, a.skill_sluggish_sec)
                                if en_s.hp > 0.0:
                                    _apply_shift_impulse(a, en_s, weight_reduction=w_red_inst, cur_t=t)

        def _damage_enemy(
            en: _EnemyUnit,
            raw_dmg: float,
            dmg_type: str,
            *,
            attacker_ally: _AllyUnit | None = None,
            ignore_dodge: bool = False,
        ) -> None:
            nonlocal sentinel_alerted, sentinel_alert_atk_pct, sentinel_alert_def_pct
            # 1) Hit-blocking enemy shield stacks (e.g., FrostNova IceShield, Recharging Shield)
            if en.shield_stacks > 0 and en.silenced_left <= 0.0:
                en.shield_stacks -= 1
                if (
                    en.spec.reflect_damage_scale > 0.0
                    and attacker_ally is not None
                    and attacker_ally.deployed
                    and not attacker_ally.is_trap
                ):
                    _apply_damage_to_ally(
                        attacker_ally,
                        max(50.0, raw_dmg * float(en.spec.reflect_damage_scale)),
                        "ARTS",
                        attacker=en,
                        cur_t=t,
                    )
                return

            dmg_eff = raw_dmg
            _status_disables_evade = (
                en.spec.dodge_disabled_by_status
                and (
                    en.stun_left > 0.0
                    or en.frozen_left > 0.0
                    or en.bind_left > 0.0
                    or en.sleep_left > 0.0
                    or en.silenced_left > 0.0
                )
            )
            _unblk_evade_off = en.spec.evade_only_unblocked and en.blocked_by_uid >= 0
            _timed_evade_off = en.spec.evade_duration_sec > 0.0 and en.evade_left <= 0.0
            _evade_active = (
                (not ignore_dodge)
                and (not _status_disables_evade)
                and (not _unblk_evade_off)
                and (not _timed_evade_off)
            )
            if dmg_type == "PHYSICAL":
                if _evade_active:
                    dmg_eff *= float(en.spec.phys_hitrate)
            elif dmg_type == "ARTS":
                if _evade_active:
                    dmg_eff *= float(en.spec.arts_hitrate)
            _en_rc_dm = _enemy_tile_rc(en)
            _in_cam_dm = bool(camera_zone_tiles) and (_en_rc_dm in camera_zone_tiles)
            if dmg_type != "TRUE" and attacker_ally is not None:
                if has_terrain_dmg_ctrl:
                    _el_a_d = _tile_elev(attacker_ally.hint.row, attacker_ally.hint.col)
                    _er_e_d, _ec_e_d = _enemy_tile_rc(en)
                    _el_e_d = _tile_elev(_er_e_d, _ec_e_d)
                    if _el_a_d > _el_e_d:
                        dmg_eff *= 1.30
                    elif _el_a_d < _el_e_d:
                        dmg_eff *= 0.70
                _ayy_d = _ally_yinyang(attacker_ally)
                _eyy_d = en.yin_yang
                if _ayy_d >= 0 and _eyy_d >= 0:
                    dmg_eff *= 0.60 if _ayy_d == _eyy_d else 1.40
            if en.spec.has_black_fog and attacker_ally is not None and black_fog_zones:
                if any(math.hypot(attacker_ally.hint.row - zr, attacker_ally.hint.col - zc) <= zrad for zr, zc, zrad, _za in black_fog_zones):
                    dmg_eff *= max(0.05, 1.0 - float(en.spec.black_fog_dmg_res))
            if (
                dmg_type != "TRUE"
                and en.spec.damage_reduction > 0.0
                and en.silenced_left <= 0.0
                and not (en.spec.dmg_red_only_unblocked and en.blocked_by_uid >= 0)
                and not (en.spec.dmg_red_requires_gems and not any(_eg.alive and _eg.spec.is_crystal_gem for _eg in enemies))
                and not (en.spec.dmg_red_only_after_revive and not en.revived_once)
                and not (en.spec.dmg_red_only_with_barrier and en.barrier_hp <= 0.0)
                and not (en.spec.dmg_red_only_dormant and en.dormant_left <= 0.0)
                and not (en.spec.barrel_disables_dr and en.barrel_dr_stripped)
                and not (has_carnival_env and t >= carnival_start_t and en.spec.carnival_disables_dr)
                and not (en.spec.camera_zone_disables_dr and _in_cam_dm)
            ):
                dmg_eff *= max(0.10, 1.0 - float(en.spec.damage_reduction))
            if en.spec.camera_zone_freezes and _in_cam_dm:
                dmg_eff *= 1.50
            if (
                en.spec.reflect_damage_scale > 0.0
                and en.silenced_left <= 0.0
                and attacker_ally is not None
                and attacker_ally.deployed
                and not attacker_ally.is_trap
            ):
                _apply_damage_to_ally(
                    attacker_ally,
                    dmg_eff * float(en.spec.reflect_damage_scale),
                    "ARTS",
                    attacker=en,
                    cur_t=t,
                )
            if en.barrier_hp > 0.0:
                if en.barrier_hp >= dmg_eff:
                    en.barrier_hp -= dmg_eff
                    return
                dmg_eff -= en.barrier_hp
                en.barrier_hp = 0.0
            if en.sleep_left > 0.0 and dmg_eff > 0.0:
                en.sleep_left = 0.0  # Damage wakes sleeping enemies (authentic Arknights!)
            if en.dormant_left > 0.0 and dmg_eff > 0.0:
                en.dormant_left = 0.0
                en.dormant_awake = True
            if en.spec.is_sentinel and dmg_eff > 0.0 and not sentinel_alerted:
                sentinel_alerted = True
                sentinel_alert_atk_pct = max(sentinel_alert_atk_pct, float(en.spec.sentinel_atk_buff))
                sentinel_alert_def_pct = max(sentinel_alert_def_pct, float(en.spec.sentinel_def_buff))
                for en_w in enemies:
                    if en_w.alive and en_w.dormant_left > 0.0:
                        en_w.dormant_left = 0.0
                        en_w.dormant_awake = True
            _apply_enemy_hp_loss(en, dmg_eff)
            if attacker_ally is not None and dmg_eff > 0.0:
                en.last_attacker_rc = (float(attacker_ally.hint.row), float(attacker_ally.hint.col))
            if en.spec.has_black_fog and en.hp > 0.0:
                _bf_hr = en.hp / max(1.0, en.max_hp)
                _bf_drop = False
                if not en.revived_once:
                    if en.black_fog_stage == 0 and _bf_hr <= 0.50:
                        en.black_fog_stage = 1
                        _bf_drop = True
                else:
                    _p2_thr = (0.75, 0.50, 0.25)
                    if en.black_fog_stage < 2:
                        en.black_fog_stage = 2
                    _idx_p2 = en.black_fog_stage - 2
                    if _idx_p2 < len(_p2_thr) and _bf_hr <= _p2_thr[_idx_p2]:
                        en.black_fog_stage += 1
                        _bf_drop = True
                if _bf_drop:
                    _bfr, _bfc = en.last_attacker_rc if en.last_attacker_rc[0] >= 0.0 else (en.row, en.col)
                    black_fog_zones.append((_bfr, _bfc, max(1.0, float(en.spec.black_fog_radius)), float(en.spec.black_fog_aspd)))
            if (
                en.spec.evade_duration_sec > 0.0
                and en.spec.evade_trigger_hp_ratio > 0.0
                and (not en.evade_hp_triggered)
                and en.hp > 0.0
                and (en.hp / max(1.0, en.max_hp)) <= en.spec.evade_trigger_hp_ratio
            ):
                en.evade_hp_triggered = True
                en.evade_left = float(en.spec.evade_duration_sec)

        # 4.5) Tick battlefield gimmick devices (Ballista, Mine/Bomb, Gramophone, Blizzard, Electric) & pending branch spawns
        if pending_instant_devices:
            for _idev in pending_instant_devices:
                _idev.triggered = True
                _idev.active = False
                _ir, _ic, _idir = _idev.row, _idev.col, _idev.direction % 4
                _idr, _idc = _GRAV_VECS[_idir]
                if _idev.device_id == "trap_060_bouncy":
                    _sr_b, _sc_b = _ir, _ic
                    _hit_b: set[int] = set()
                    while 0 <= _sr_b < rows and 0 <= _sc_b < cols:
                        cleaned_creep_tiles.add((_sr_b, _sc_b))
                        active_creep_tiles.discard((_sr_b, _sc_b))
                        for _eb in live_enemies:
                            if _eb.alive and (not _eb.invisible) and _eb.revive_invuln <= 0.0 and _eb.eid not in _hit_b:
                                if math.hypot(_eb.row - _sr_b, _eb.col - _sc_b) <= 0.85:
                                    _hit_b.add(_eb.eid)
                                    _damage_enemy(_eb, 2000.0, "TRUE")
                                    if not _eb.spec.stun_immune:
                                        _eb.stun_left = max(_eb.stun_left, 3.0)
                        _sr_b += _idr
                        _sc_b += _idc
                elif _idev.device_id == "trap_123_stmbot":
                    for _dr_b in (-1, 0, 1):
                        for _dc_b in (-1, 0, 1):
                            _paint_steam(_ir + _dr_b, _ic + _dc_b, 1)
                elif _idev.device_id == "trap_267_xdmac1":
                    _trigger_avalanche_lane(_ir, _ic, int(_idev.direction) % 4)
                elif _idev.device_id == "trap_268_xdmac2":
                    _idev.triggered = False
                    _idev.active = True
                    _idev.duration = 30.0
                    battle_devices.append(_idev)
                elif _idev.device_id == "trap_269_xdmac3":
                    _idev.triggered = False
                    _idev.active = True
                    _idev.duration = 9999.0
                    battle_devices.append(_idev)
                elif _idev.device_id == "trap_026_inverter":
                    for _einv in live_enemies:
                        if _einv.alive and _einv.yin_yang >= 0 and math.hypot(_einv.row - _ir, _einv.col - _ic) <= 2.5:
                            _einv.yin_yang = 1 - _einv.yin_yang
            pending_instant_devices.clear()
        if pending_branch_spawns:
            still_pend: list[tuple[float, SimSpawnEvent]] = []
            for fire_t, b_ev in pending_branch_spawns:
                if t >= fire_t - 1e-6:
                    rt_b = routes_live.get(b_ev.route_index)
                    if rt_b is not None and rt_b.steps:
                        s0_b = rt_b.steps[0]
                        _spawn_enemy_unit(
                            b_ev.enemy,
                            rt_b,
                            col=s0_b.col,
                            row=s0_b.row,
                            step_idx=0,
                            wave_idx=active_wave_idx,
                            wait_left=s0_b.wait_sec,
                            wait_until_play_time=s0_b.wait_until_play_time,
                            is_child=True,
                            was_detoured=(b_ev.route_index in detoured_route_indices),
                        )
                        if not b_ev.enemy.not_count_in_total:
                            total_enemies += 1
                else:
                    still_pend.append((fire_t, b_ev))
            pending_branch_spawns = still_pend

        for dev in battle_devices:
            if not dev.active:
                _should_unl = False
                if use_dynamic_waves and dev.unlock_wave_idx >= 1:
                    _should_unl = (
                        active_wave_idx > dev.unlock_wave_idx
                        or (active_wave_idx == dev.unlock_wave_idx and t >= wave_start_t + dev.unlock_rel_sec - 1e-6)
                    )
                elif dev.unlock_wave_idx == 0 or dev.unlock_at_sec > 0.0:
                    _should_unl = t >= dev.unlock_at_sec - 1e-6
                if _should_unl:
                    dev.active = True
                    dev.unlock_at_sec = 0.0
                    dev.unlock_wave_idx = -1
                    if dev.duration > 0.0:
                        dev.duration_left = dev.duration
                else:
                    continue
            if dev.triggered:
                continue
            if dev.device_id == "trap_011_ore":
                # Originium Altar (`sktok_ore`): every 7s fires x-1 diamond shockwave -> 500 TRUE dmg to allies & enemies + enhances Guerrillas!
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 7.0
                    ore_dmg = float(dev.blackboard.get("value") or 500.0)
                    for al_o in deployed_allies:
                        if not al_o.is_trap and abs(al_o.hint.row - dev.row) + abs(al_o.hint.col - dev.col) <= 2:
                            _apply_damage_to_ally(al_o, ore_dmg, "TRUE", cur_t=t)
                    for en_o in live_enemies:
                        if en_o.alive and (abs(en_o.row - dev.row) + abs(en_o.col - dev.col) <= 2.35):
                            en_o.altar_enhanced = True
                            if not en_o.spec.altar_immune_and_arts:
                                _damage_enemy(en_o, ore_dmg, "TRUE")
                    _emit_blast(
                        t,
                        0.8,
                        float(dev.col),
                        float(dev.row),
                        2.0,
                        True,
                        "오리지늄 제단",
                        "diamond",
                    )
            elif dev.device_id == "trap_007_ballis":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 5.0
                    b_dmg = 400.0 + 80.0 * max(0, dev.level - 1)
                    for al_d in deployed_allies:
                        if al_d.is_trap:
                            continue
                        on_ray = (
                            (dev.direction == 0 and al_d.hint.row == dev.row and al_d.hint.col > dev.col)
                            or (dev.direction == 2 and al_d.hint.row == dev.row and al_d.hint.col < dev.col)
                            or (dev.direction == 1 and al_d.hint.col == dev.col and al_d.hint.row > dev.row)
                            or (dev.direction == 3 and al_d.hint.col == dev.col and al_d.hint.row < dev.row)
                        )
                        if on_ray:
                            _apply_damage_to_ally(al_d, b_dmg, "PHYSICAL", cur_t=t)
            elif dev.device_id in ("trap_012_mine", "trap_018_bomb", "trap_145_edd"):
                # Authentic `trap_012_mine`: arms for 25s after placement; triggers on its tile (`0-1`),
                # detonates in a 0.55-tile radius circle -> 2000 TRUE dmg + 15s +50% Fragile!
                if dev.arm_left > 0.0:
                    dev.arm_left = max(0.0, dev.arm_left - dt)
                    continue
                is_mine = dev.device_id == "trap_012_mine"
                trig_rad = 0.55 if is_mine else 0.65
                if any(
                    en_m.alive and (not en_m.invisible) and en_m.revive_invuln <= 0.0 and en_m.spec.motion != "FLY"
                    and math.hypot(en_m.col - dev.col, en_m.row - dev.row) <= trig_rad
                    for en_m in live_enemies
                ):
                    dev.triggered = True
                    m_dmg = 2000.0
                    hit_cnt = 0
                    for en_m in live_enemies:
                        if not en_m.alive or en_m.revive_invuln > 0.0:
                            continue
                        in_blast = (
                            math.hypot(en_m.col - dev.col, en_m.row - dev.row) <= 0.55
                            if is_mine
                            else (abs(en_m.col - dev.col) + abs(en_m.row - dev.row) <= 1.35)
                        )
                        if in_blast:
                            hit_cnt += 1
                            if is_mine:
                                en_m.fragile_pct = max(en_m.fragile_pct, 0.50)
                                en_m.fragile_left = max(en_m.fragile_left, 15.0)
                            else:
                                en_m.def_shred_pct = max(en_m.def_shred_pct, 0.50)
                                en_m.shred_left = max(en_m.shred_left, 10.0)
                            _damage_enemy(en_m, m_dmg, "TRUE")
                    events.append(
                        SimEvent(
                            round(t, 1),
                            "MINE",
                            "방해지뢰" if is_mine else "폭탄",
                            (dev.col, dev.row),
                            f"폭발 ({hit_cnt}기 · 2000 트루딜 · 15초 취약+50%)",
                        )
                    )
                    _emit_blast(
                        t,
                        0.75,
                        float(dev.col),
                        float(dev.row),
                        0.55 if is_mine else 1.0,
                        False,
                        "방해지뢰" if is_mine else "폭탄",
                        "circle" if is_mine else "diamond",
                    )
            elif dev.device_id == "trap_014_tower":
                # L-44 Gramophone: ally presence charges tower; once charged fires 1200 Arts bolt or heals allies!
                adj_allies = sum(
                    1 for al_g in deployed_allies
                    if (not al_g.is_trap) and abs(al_g.hint.row - dev.row) + abs(al_g.hint.col - dev.col) <= 1
                )
                if adj_allies > 0:
                    dev.charge = min(100.0, dev.charge + 18.0 * adj_allies * dt)
                if dev.charge >= 100.0:
                    dev.cd_left -= dt
                    if dev.cd_left <= 1e-6:
                        dev.cd_left = 2.5
                        in_g = [
                            en_g for en_g in live_enemies
                            if en_g.alive and (not en_g.invisible) and math.hypot(en_g.col - dev.col, en_g.row - dev.row) <= 2.35
                        ]
                        if in_g:
                            in_g.sort(key=lambda x: x.remaining_steps)
                            _ea_g, _ed_g, er_g, _eb_g, _es_g = _enemy_eff_stats(in_g[0])
                            _damage_enemy(in_g[0], _calc_damage(1200.0, "ARTS", 0.0, er_g), "ARTS")
                        else:
                            for al_g in deployed_allies:
                                if (not al_g.is_trap) and (not al_g.cannot_be_healed_by_allies) and math.hypot(al_g.hint.col - dev.col, al_g.hint.row - dev.row) <= 2.35:
                                    al_g.hp = min(al_g.max_hp, al_g.hp + 500.0)
            elif dev.device_id == "trap_058_gunctrl":
                # Londinium Secondary Defense Artillery (Ch10/Ch13): 1.0/s base + 0.5/s per unsilenced `dmech` technician,
                # 3x3 blast (~1.55 radius) of 3000 True damage centered on highest-block ally (incl. Sanguinarch +block bonus)!
                max_gun_sp = 100.0 if dev.level >= 2 else 120.0
                dmech_cnt = sum(
                    1
                    for en_dm in live_enemies
                    if en_dm.alive and en_dm.silenced_left <= 0.0 and "dmech" in en_dm.spec.enemy_id
                )
                sp_rate = min(2.0, 1.0 + 0.5 * dmech_cnt)
                dev.charge += sp_rate * dt
                if dev.charge >= max_gun_sp:
                    dev.charge = 0.0
                    gun_targets = [al_g for al_g in deployed_allies if not al_g.is_trap and al_g.doll_left <= 0.0 and al_g.devoured_by_eid < 0]
                    if gun_targets:
                        def _gun_blk(al_x: _AllyUnit) -> tuple[int, int]:
                            sk_x = al_x.skill_left > 0.0 or al_x.infinite_on or al_x.ammo_left > 0
                            base_b = al_x.active_block if sk_x else al_x.base_block
                            extra_b = min(
                                6,
                                sum(
                                    1
                                    for beid in al_x.blocked_enemy_ids
                                    if (en_bx := enemy_by_eid.get(beid)) is not None and en_bx.alive and en_bx.spec.grants_blocker_block
                                ),
                            )
                            return (base_b + extra_b, al_x.deploy_order)
                        tgt_gun = max(gun_targets, key=_gun_blk)
                        gr_i, gc_i = int(tgt_gun.hint.row), int(tgt_gun.hint.col)
                        # Authentic Londinium Secondary Defense Artillery AoE (`x-2`, 21 tiles: 5x5 minus 4 corners)
                        for en_g in live_enemies:
                            if en_g.alive and (not en_g.invisible) and en_g.revive_invuln <= 0.0:
                                er_g, ec_g = _enemy_tile_rc(en_g)
                                dr_g, dc_g = abs(er_g - gr_i), abs(ec_g - gc_i)
                                if dr_g <= 2 and dc_g <= 2 and (dr_g + dc_g) <= 3:
                                    _damage_enemy(en_g, 3000.0, "TRUE")
                        for al_g in gun_targets:
                            dr_a, dc_a = abs(al_g.hint.row - gr_i), abs(al_g.hint.col - gc_i)
                            if dr_a <= 2 and dc_a <= 2 and (dr_a + dc_a) <= 3:
                                _apply_damage_to_ally(al_g, 3000.0, "TRUE", cur_t=t)
            elif dev.device_id == "trap_236_hlnpcs":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    _npc_tgts = [
                        en_n for en_n in live_enemies
                        if en_n.alive and (not en_n.invisible) and en_n.revive_invuln <= 0.0
                        and math.hypot(en_n.row - dev.row, en_n.col - dev.col) <= 3.2
                    ]
                    if _npc_tgts:
                        _npc_tgts.sort(key=lambda en_n: (0 if en_n.spec.motion == "FLY" else 1, en_n.remaining_steps))
                        _nt = _npc_tgts[0]
                        _, _nt_def, _nt_res, _, _ = _enemy_eff_stats(_nt)
                        _damage_enemy(_nt, _calc_damage(400.0, "PHYSICAL", _nt_def, _nt_res), "PHYSICAL")
                        dev.cd_left = 1.0
            elif dev.device_id == "trap_186_cnvfwks" and has_carnival_env and t >= carnival_start_t:
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 10.0
                    for _efw in live_enemies:
                        if _efw.alive and (not _efw.invisible) and _efw.revive_invuln <= 0.0 and math.hypot(_efw.row - dev.row, _efw.col - dev.col) <= 1.55:
                            _, _, _fw_res, _, _ = _enemy_eff_stats(_efw)
                            _damage_enemy(_efw, _calc_damage(150.0, "ARTS", 0.0, _fw_res), "ARTS")
                            _ep_b = 75.0 * (1.0 - min(0.95, max(0.0, _efw.spec.ep_resistance / 100.0)))
                            if _efw.elem_type_active == "BURN" or _efw.elem_gauge <= 0.0:
                                _efw.elem_type_active = "BURN"
                                _efw.elem_gauge += _ep_b
                                if _efw.elem_gauge >= 1000.0:
                                    _efw.elem_gauge = 0.0
                                    _efw.burn_res_debuff_left = 10.0
                                    _apply_enemy_hp_loss(_efw, 1200.0, hits=1.0, is_dot=False)
            elif dev.device_id == "trap_042_tidectrl":
                if dev.duration > 0.0:
                    dev.cd_left -= dt
                    if dev.cd_left <= 1e-6:
                        dev.active = False
                        dev.triggered = True
            elif dev.device_id == "trap_134_condtr":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 20.0
                    _am_c = _current_audio_mode(t)
                    if _am_c in (1, 2):
                        for _al_cd in deployed_allies:
                            if not _al_cd.is_trap and max(abs(_al_cd.hint.row - dev.row), abs(_al_cd.hint.col - dev.col)) <= 2:
                                _al_cd.audio_buff_mode = _am_c
                                _al_cd.audio_buff_left = 20.0
            elif dev.device_id == "trap_036_storm":
                for _al_ss in deployed_allies:
                    if (
                        (not _al_ss.is_trap)
                        and _al_ss.skill_invuln_left <= 0.0
                        and _al_ss.devoured_by_eid < 0
                        and not _is_sandstorm_sheltered(_al_ss.hint.row, _al_ss.hint.col, int(dev.direction) % 4)
                    ):
                        _apply_damage_to_ally(_al_ss, 50.0 * dt, "TRUE", cur_t=t, is_dot_tick=True)
            elif dev.device_id == "trap_142_barrel":
                # act32side Explosive Barrel: detonates when enemy approaches, deals 3500 Phys + 3s stun & strips Mateo DR
                if any(
                    _eb.alive and (not _eb.invisible) and math.hypot(_eb.row - dev.row, _eb.col - dev.col) <= 1.5
                    for _eb in live_enemies
                ):
                    dev.triggered = True
                    dev.active = False
                    for _eb in live_enemies:
                        if _eb.alive and (not _eb.invisible) and math.hypot(_eb.row - dev.row, _eb.col - dev.col) <= 2.2:
                            _eb.barrel_dr_stripped = True
                            _damage_enemy(_eb, _calc_damage(3500.0, "PHYSICAL", _eb.spec.defense, _eb.spec.magic_resistance), "PHYSICAL")
                            if not _eb.spec.stun_immune:
                                _eb.stun_left = max(_eb.stun_left, 3.0)
            elif dev.device_id in ("trap_181_sgray", "trap_182_sglink"):
                # act35side / act1break Refraction Prism Ray: damages enemies along ray, shatters sggem crystals, applies ASPD debuff
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 1.0
                    _pdr, _pdc = _DIR_VECS_G6[int(dev.direction) % 4]
                    for _ep in live_enemies:
                        if not _ep.alive or _ep.invisible or _ep.revive_invuln > 0.0:
                            continue
                        _drp = _ep.row - dev.row
                        _dcp = _ep.col - dev.col
                        _along = _drp * _pdr + _dcp * _pdc
                        _perp = abs(_drp * _pdc - _dcp * _pdr)
                        if -0.4 <= _along <= 8.5 and _perp <= 0.85:
                            if _ep.spec.is_crystal_gem:
                                _damage_enemy(_ep, 5000.0, "TRUE")
                            else:
                                _damage_enemy(_ep, _calc_damage(250.0, "ARTS", _ep.spec.defense, _ep.spec.magic_resistance), "ARTS")
                                _ep.prism_debuff_left = max(_ep.prism_debuff_left, 3.0)
            elif dev.device_id in ("trap_148_amblls", "trap_147_spblls"):
                # act33side Babel Ballista: fires directional piercing bolt every 8s
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 8.0
                    _bdr, _bdc = _DIR_VECS_G6[int(dev.direction) % 4]
                    for _eb2 in live_enemies:
                        if not _eb2.alive or _eb2.invisible or _eb2.revive_invuln > 0.0:
                            continue
                        _drb = _eb2.row - dev.row
                        _dcb = _eb2.col - dev.col
                        _along = _drb * _bdr + _dcb * _bdc
                        _perp = abs(_drb * _bdc - _dcb * _bdr)
                        if 0.0 <= _along <= 10.0 and _perp <= 0.65:
                            _damage_enemy(_eb2, _calc_damage(500.0, "PHYSICAL", _eb2.spec.defense, _eb2.spec.magic_resistance), "PHYSICAL")
                    for _ab2 in deployed_allies:
                        if _ab2.is_trap or _ab2.skill_invuln_left > 0.0 or _ab2.devoured_by_eid >= 0:
                            continue
                        _drb = _ab2.hint.row - dev.row
                        _dcb = _ab2.hint.col - dev.col
                        _along = _drb * _bdr + _dcb * _bdc
                        _perp = abs(_drb * _bdc - _dcb * _bdr)
                        if 0.0 <= _along <= 10.0 and _perp <= 0.65:
                            _apply_damage_to_ally(_ab2, 500.0, "PHYSICAL", cur_t=t)
            elif dev.device_id == "trap_125_bonore":
                # Ch.13 Blood Altar: periodically deals 150 Arts damage to nearby allies
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 5.0
                    for _al_ba in deployed_allies:
                        if not _al_ba.is_trap and _al_ba.skill_invuln_left <= 0.0 and _al_ba.devoured_by_eid < 0:
                            if math.hypot(_al_ba.hint.row - dev.row, _al_ba.hint.col - dev.col) <= 1.6:
                                _apply_damage_to_ally(_al_ba, 150.0, "ARTS", cur_t=t)
            elif dev.device_id == "trap_140_dhsb":
                # act31side Water Pump: cleanses polluted farm tiles in 3x3 and up to 4 tiles ahead + heals allies
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 5.0
                    _clean_zone_wp: set[tuple[int, int]] = set()
                    for _dr_wp in (-1, 0, 1):
                        for _dc_wp in (-1, 0, 1):
                            _pt = (dev.row + _dr_wp, dev.col + _dc_wp)
                            polluted_farm_tiles.discard(_pt)
                            _clean_zone_wp.add(_pt)
                    _wdr, _wdc = _DIR_VECS_G6[int(dev.direction) % 4]
                    for _step_w in range(1, 5):
                        _pt = (dev.row + _wdr * _step_w, dev.col + _wdc * _step_w)
                        polluted_farm_tiles.discard(_pt)
                        _clean_zone_wp.add(_pt)
                    for _al_wp in deployed_allies:
                        if not _al_wp.is_trap and not _al_wp.cannot_be_healed_by_allies:
                            if (_al_wp.hint.row, _al_wp.hint.col) in _clean_zone_wp:
                                _al_wp.hp = min(_al_wp.max_hp, _al_wp.hp + 250.0)
            elif dev.device_id == "trap_087_allady":
                # Ch.11 Allerdale's Protection: heals nearby allies every 10s
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 10.0
                    for _al_ag in deployed_allies:
                        if not _al_ag.is_trap and not _al_ag.cannot_be_healed_by_allies:
                            if math.hypot(_al_ag.hint.row - dev.row, _al_ag.hint.col - dev.col) <= 2.5:
                                _al_ag.hp = min(_al_ag.max_hp, _al_ag.hp + 300.0)
            elif dev.device_id == "trap_117_ltstat":
                # act26side Monastery Statue: periodic minor heal
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 10.0
                    for _al_ms in deployed_allies:
                        if not _al_ms.is_trap and not _al_ms.cannot_be_healed_by_allies:
                            if math.hypot(_al_ms.hint.row - dev.row, _al_ms.hint.col - dev.col) <= 2.0:
                                _al_ms.hp = min(_al_ms.max_hp, _al_ms.hp + 100.0)
            elif dev.device_id == "trap_006_antidr":
                # Anti-drone jammer: damages & slows FLY enemies within 3.5 tiles every 3s
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 3.0
                    for _e_ad in live_enemies:
                        if _e_ad.alive and not _e_ad.invisible and _e_ad.revive_invuln <= 0.0 and _e_ad.spec.motion == "FLY":
                            if math.hypot(_e_ad.row - dev.row, _e_ad.col - dev.col) <= 3.5:
                                _damage_enemy(_e_ad, _calc_damage(300.0, "ARTS", _e_ad.spec.defense, _e_ad.spec.magic_resistance), "ARTS")
                                _e_ad.sluggish_left = max(_e_ad.sluggish_left, 2.0)
            elif dev.device_id in ("trap_078_rmtarms", "trap_076_bgarms", "trap_075_bgarmn", "trap_077_rmtarmn"):
                # R-11a Power Armor: fires at nearest enemy within 2.0 tiles every 2.5s
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 2.5
                    _pa_cands = [
                        _e_pa for _e_pa in live_enemies
                        if _e_pa.alive and not _e_pa.invisible and _e_pa.revive_invuln <= 0.0
                        and math.hypot(_e_pa.row - dev.row, _e_pa.col - dev.col) <= 2.0
                    ]
                    if _pa_cands:
                        _pa_tgt = min(_pa_cands, key=lambda _ep: math.hypot(_ep.row - dev.row, _ep.col - dev.col))
                        _damage_enemy(_pa_tgt, _calc_damage(400.0, "PHYSICAL", _pa_tgt.spec.defense, _pa_tgt.spec.magic_resistance), "PHYSICAL")
            elif dev.device_id == "trap_139_dhtl":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 5.0
                    for _dr_v in (-1, 0, 1):
                        for _dc_v in (-1, 0, 1):
                            polluted_farm_tiles.discard((dev.row + _dr_v, dev.col + _dc_v))
                    for _al_vl in deployed_allies:
                        if not _al_vl.is_trap and not _al_vl.cannot_be_healed_by_allies:
                            if abs(_al_vl.hint.row - dev.row) <= 1 and abs(_al_vl.hint.col - dev.col) <= 1:
                                _al_vl.hp = min(_al_vl.max_hp, _al_vl.hp + 250.0)
            elif dev.device_id == "trap_057_wpnsts":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 2.0
                    for _al_gl in deployed_allies:
                        if not _al_gl.is_trap and _al_gl.sp_cost > 0.0 and not (_al_gl.skill_left > 0.0):
                            if math.hypot(_al_gl.hint.row - dev.row, _al_gl.hint.col - dev.col) <= 1.8:
                                _al_gl.sp = min(_al_gl.sp_cost, _al_gl.sp + 1.0)
            elif dev.device_id == "trap_212_cjbtow":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 30.0
                    _fdr_e, _fdc_e = _DIR_VECS_G6[int(dev.direction) % 4]
                    for _al_ef in deployed_allies:
                        if not _al_ef.is_trap and _al_ef.skill_invuln_left <= 0.0 and _al_ef.devoured_by_eid < 0:
                            _drf = _al_ef.hint.row - dev.row
                            _dcf = _al_ef.hint.col - dev.col
                            if (_drf * _fdr_e + _dcf * _fdc_e) >= 0.0 and abs(_drf * _fdc_e - _dcf * _fdr_e) <= 0.65:
                                _apply_damage_to_ally(_al_ef, 200.0, "ARTS", cur_t=t)
            elif dev.device_id == "trap_118_rockfl":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 20.0
                    _rdr_f, _rdc_f = _DIR_VECS_G6[int(dev.direction) % 4]
                    _rf_cands = [
                        ((_al_r.hint.row - dev.row) * _rdr_f + (_al_r.hint.col - dev.col) * _rdc_f, _al_r)
                        for _al_r in deployed_allies
                        if (not _al_r.is_trap) and (not _al_r.is_ranged) and _al_r.skill_invuln_left <= 0.0 and _al_r.devoured_by_eid < 0
                        and ((_al_r.hint.row - dev.row) * _rdr_f + (_al_r.hint.col - dev.col) * _rdc_f) >= 0.0
                        and abs((_al_r.hint.row - dev.row) * _rdc_f - (_al_r.hint.col - dev.col) * _rdr_f) <= 0.65
                    ]
                    if _rf_cands:
                        _, _rf_tgt = min(_rf_cands, key=lambda x: x[0])
                        _apply_damage_to_ally(_rf_tgt, 500.0, "PHYSICAL", cur_t=t)
                        for _al_rs in deployed_allies:
                            if _al_rs.uid != _rf_tgt.uid and not _al_rs.is_trap and _al_rs.skill_invuln_left <= 0.0:
                                if abs(_al_rs.hint.row - _rf_tgt.hint.row) + abs(_al_rs.hint.col - _rf_tgt.hint.col) <= 1:
                                    _apply_damage_to_ally(_al_rs, 250.0, "PHYSICAL", cur_t=t)
            elif dev.device_id == "trap_037_airsup":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 6.0
                    _as_cands = [
                        _e_as for _e_as in live_enemies
                        if _e_as.alive and not _e_as.invisible and _e_as.revive_invuln <= 0.0
                        and math.hypot(_e_as.row - dev.row, _e_as.col - dev.col) <= 3.5
                    ]
                    if _as_cands:
                        _as_tgt = min(_as_cands, key=lambda _ea: math.hypot(_ea.row - dev.row, _ea.col - dev.col))
                        _damage_enemy(_as_tgt, _calc_damage(300.0, "PHYSICAL", _as_tgt.spec.defense, _as_tgt.spec.magic_resistance), "PHYSICAL")
            elif dev.device_id == "trap_086_larva":
                for _al_lv in deployed_allies:
                    if not _al_lv.is_trap and _al_lv.skill_invuln_left <= 0.0 and _al_lv.devoured_by_eid < 0:
                        if math.hypot(_al_lv.hint.row - dev.row, _al_lv.hint.col - dev.col) <= 1.2:
                            _apply_damage_to_ally(_al_lv, 10.0 * dt, "ARTS", cur_t=t, is_dot_tick=True)
            elif dev.device_id == "trap_155_aegiret":
                if dev.duration_left > 0.0:
                    for _e_rb in live_enemies:
                        if _e_rb.alive and not _e_rb.invisible and _e_rb.revive_invuln <= 0.0:
                            if math.hypot(_e_rb.row - dev.row, _e_rb.col - dev.col) <= 2.5:
                                _e_rb.slow_left = max(_e_rb.slow_left, dt + 0.5)
                                _e_rb.slow_pct = max(_e_rb.slow_pct, 0.60)
                                _damage_enemy(_e_rb, _calc_damage(50.0 * dt, "ARTS", _e_rb.spec.defense, _e_rb.spec.magic_resistance), "ARTS")
            elif dev.device_id == "trap_284_ctlzog":
                _zdr, _zdc = _DIR_VECS_G6[int(dev.direction) % 4]
                for _e_zc in live_enemies:
                    if _e_zc.alive and not _e_zc.invisible and _e_zc.revive_invuln <= 0.0:
                        _z_fwd = (_e_zc.row - dev.row) * _zdr + (_e_zc.col - dev.col) * _zdc
                        _z_lat = abs((_e_zc.row - dev.row) * _zdc - (_e_zc.col - dev.col) * _zdr)
                        if 0.0 <= _z_fwd <= 6.0 and _z_lat <= 0.85:
                            _damage_enemy(_e_zc, _calc_damage(2000.0, "PHYSICAL", _e_zc.spec.defense, _e_zc.spec.magic_resistance), "PHYSICAL")
                            if not _e_zc.spec.stun_immune:
                                _e_zc.stun_left = max(_e_zc.stun_left, 3.0)
                dev.active = False
            elif dev.device_id == "trap_038_dsbell":
                _has_adj_fa = any(
                    (not _a_fa.is_trap) and _a_fa.devoured_by_eid < 0
                    and abs(_a_fa.hint.row - dev.row) + abs(_a_fa.hint.col - dev.col) <= 1
                    for _a_fa in deployed_allies
                )
                if _has_adj_fa:
                    dev.cd_left -= dt
                    if dev.cd_left <= 1e-6:
                        dev.cd_left = 3.0
                        for _a_fb in deployed_allies:
                            if not _a_fb.is_trap and math.hypot(_a_fb.hint.row - dev.row, _a_fb.hint.col - dev.col) <= 2.5:
                                _a_fb.elem_gauge = max(0.0, _a_fb.elem_gauge - 150.0)
                                if not _a_fb.cannot_be_healed_by_allies:
                                    _a_fb.hp = min(_a_fb.max_hp, _a_fb.hp + 80.0)
            elif dev.device_id == "trap_196_cnnon":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    _bc_cands = [
                        _e_bc for _e_bc in live_enemies
                        if _e_bc.alive and _e_bc.spec.motion != "FLY" and not _e_bc.invisible and _e_bc.revive_invuln <= 0.0
                        and math.hypot(_e_bc.row - dev.row, _e_bc.col - dev.col) <= 4.5
                    ]
                    if _bc_cands:
                        dev.cd_left = 16.0
                        _bc_tgt = min(_bc_cands, key=lambda _eb: math.hypot(_eb.row - dev.row, _eb.col - dev.col))
                        _tr_bc, _tc_bc = _bc_tgt.row, _bc_tgt.col
                        for _e_bs in live_enemies:
                            if _e_bs.alive and _e_bs.spec.motion != "FLY" and not _e_bs.invisible and _e_bs.revive_invuln <= 0.0:
                                if math.hypot(_e_bs.row - _tr_bc, _e_bs.col - _tc_bc) <= 1.2:
                                    _damage_enemy(_e_bs, _calc_damage(400.0, "PHYSICAL", _e_bs.spec.defense, _e_bs.spec.magic_resistance), "PHYSICAL")
                    else:
                        dev.cd_left = 1.0
            elif dev.device_id == "trap_124_eradio":
                if dev.duration_left > 0.0:
                    dev.duration_left = max(0.0, dev.duration_left - dt)
                    for _e_wh in live_enemies:
                        if _e_wh.alive and _e_wh.spec.motion != "FLY" and not _e_wh.invisible and _e_wh.revive_invuln <= 0.0:
                            if math.hypot(_e_wh.row - dev.row, _e_wh.col - dev.col) <= 2.0:
                                _e_wh.slow_left = max(_e_wh.slow_left, dt + 0.5)
                                _e_wh.slow_pct = max(_e_wh.slow_pct, 0.70)
                                _damage_enemy(_e_wh, _calc_damage(200.0 * dt, "ARTS", _e_wh.spec.defense, _e_wh.spec.magic_resistance), "ARTS")
                    for _a_wh in deployed_allies:
                        if not _a_wh.is_trap and not _a_wh.is_ranged and _a_wh.skill_invuln_left <= 0.0 and _a_wh.devoured_by_eid < 0:
                            if math.hypot(_a_wh.hint.row - dev.row, _a_wh.hint.col - dev.col) <= 2.0:
                                _apply_damage_to_ally(_a_wh, 200.0 * dt, "ARTS", cur_t=t, is_dot_tick=True)
            elif dev.device_id == "trap_137_winfire":
                for _a_eh in deployed_allies:
                    if not _a_eh.is_trap and abs(_a_eh.hint.row - dev.row) <= 1 and abs(_a_eh.hint.col - dev.col) <= 1:
                        _a_eh.cold_left = 0.0
                        _a_eh.frozen_left = 0.0
            elif dev.device_id == "trap_005_sensor":
                for _e_sd in live_enemies:
                    if _e_sd.alive and math.hypot(_e_sd.row - dev.row, _e_sd.col - dev.col) <= 2.5:
                        _e_sd.invisible = False
            elif dev.device_id == "trap_002_emp":
                dev.cd_left = max(0.0, dev.cd_left - dt)
            elif dev.device_id == "trap_023_ore_friend":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 15.0
                    for _e_fa in live_enemies:
                        if _e_fa.alive and not _e_fa.invisible and _e_fa.revive_invuln <= 0.0:
                            if math.hypot(_e_fa.row - dev.row, _e_fa.col - dev.col) <= 2.5:
                                _damage_enemy(_e_fa, 2000.0, "TRUE")
            elif dev.device_id == "trap_022_frosts_friend":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 15.0
                    for _e_ff in live_enemies:
                        if _e_ff.alive and not _e_ff.invisible and not _e_ff.spec.frozen_immune:
                            if math.hypot(_e_ff.row - dev.row, _e_ff.col - dev.col) <= 2.5:
                                if _e_ff.cold_left > 0.0:
                                    _e_ff.frozen_left = max(_e_ff.frozen_left, 4.0)
                                    _e_ff.cold_left = 0.0
                                else:
                                    _e_ff.cold_left = max(_e_ff.cold_left, 10.0)
            elif dev.device_id == "trap_255_pckzhn":
                for _e_sc in live_enemies:
                    if _e_sc.alive and not _e_sc.invisible and _e_sc.revive_invuln <= 0.0:
                        if math.hypot(_e_sc.row - dev.row, _e_sc.col - dev.col) <= 2.0:
                            _damage_enemy(_e_sc, _calc_damage(1500.0, "PHYSICAL", _e_sc.spec.defense, _e_sc.spec.magic_resistance), "PHYSICAL")
                dev.active = False
            elif dev.device_id == "trap_127_bldore":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 15.0
                    for _a_bt in deployed_allies:
                        if not _a_bt.is_trap and _a_bt.skill_invuln_left <= 0.0 and _a_bt.devoured_by_eid < 0:
                            if math.hypot(_a_bt.hint.row - dev.row, _a_bt.hint.col - dev.col) <= 1.7:
                                _apply_damage_to_ally(_a_bt, 200.0, "ARTS", cur_t=t)
            elif dev.device_id == "trap_160_lrlgun":
                if dev.duration_left > 0.0:
                    dev.duration_left = max(0.0, dev.duration_left - dt)
                    _tg_dr, _tg_dc = _DIR_VECS_G6[int(dev.direction) % 4]
                    for _e_tg in live_enemies:
                        if _e_tg.alive and not _e_tg.invisible and _e_tg.revive_invuln <= 0.0:
                            _tg_fwd = (_e_tg.row - dev.row) * _tg_dr + (_e_tg.col - dev.col) * _tg_dc
                            _tg_lat = abs((_e_tg.row - dev.row) * _tg_dc - (_e_tg.col - dev.col) * _tg_dr)
                            if 0.0 <= _tg_fwd <= 4.5 and _tg_lat <= 1.2:
                                _damage_enemy(_e_tg, _calc_damage(250.0 * dt, "ARTS", _e_tg.spec.defense, _e_tg.spec.magic_resistance), "ARTS")
            elif dev.device_id == "trap_053_airbomb":
                for _e_ab in live_enemies:
                    if _e_ab.alive and not _e_ab.invisible and _e_ab.revive_invuln <= 0.0:
                        if math.hypot(_e_ab.row - dev.row, _e_ab.col - dev.col) <= 2.0:
                            _damage_enemy(_e_ab, _calc_damage(500.0, "PHYSICAL", _e_ab.spec.defense, _e_ab.spec.magic_resistance), "PHYSICAL")
                            if not _e_ab.spec.stun_immune:
                                _e_ab.stun_left = max(_e_ab.stun_left, 1.5)
                dev.active = False
            elif dev.device_id == "trap_009_battery":
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 4.0
                    for _al_bat in deployed_allies:
                        if not _al_bat.is_trap and _al_bat.sp_cost > 0.0 and not (_al_bat.skill_left > 0.0):
                            if abs(_al_bat.hint.row - dev.row) + abs(_al_bat.hint.col - dev.col) <= 1:
                                _al_bat.sp = min(_al_bat.sp_cost, _al_bat.sp + 3.0)
            elif dev.device_id == "trap_184_vtarsn":
                # Arsenal Platform: heals nearby allies every 10s
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 10.0
                    for _al_ap in deployed_allies:
                        if not _al_ap.is_trap and not _al_ap.cannot_be_healed_by_allies:
                            if math.hypot(_al_ap.hint.row - dev.row, _al_ap.hint.col - dev.col) <= 1.5:
                                _al_ap.hp = min(_al_ap.max_hp, _al_ap.hp + 200.0)
            elif dev.device_id in ("trap_050_blizzard", "trap_019_electric"):
                if dev.device_id == "trap_050_blizzard" and dev.duration > 0.0:
                    dev.duration_left -= dt
                    if dev.duration_left <= 1e-6:
                        dev.active = False
                        dev.triggered = True
                        continue
                dev.cd_left -= dt
                if dev.cd_left <= 1e-6:
                    dev.cd_left = 10.0 if dev.device_id == "trap_050_blizzard" else max(4.0, float(dev.blackboard.get("duration", 10.0)))
                    for al_b in deployed_allies:
                        if not al_b.is_trap:
                            if dev.device_id == "trap_050_blizzard":
                                _apply_cold_to_ally(al_b, 4.0)
                            else:
                                al_b.stun_left = max(al_b.stun_left, 2.0)
                    if dev.device_id == "trap_050_blizzard":
                        _wdr, _wdc = _DIR_VECS_G6[int(dev.direction) % 4]
                        for _eb_bl in live_enemies:
                            if not _eb_bl.alive or _eb_bl.spec.is_untargetable:
                                continue
                            if not _eb_bl.spec.frozen_immune:
                                if _eb_bl.cold_left > 0.0:
                                    _eb_bl.frozen_left = max(_eb_bl.frozen_left, 4.0)
                                    _eb_bl.cold_left = 0.0
                                else:
                                    _eb_bl.cold_left = max(_eb_bl.cold_left, 5.0)
                            if _eb_bl.spec.motion != "FLY":
                                _er_bl, _ec_bl = _enemy_tile_rc(_eb_bl)
                                _on_ice_bl = 0 <= _er_bl < rows and 0 <= _ec_bl < cols and grid[_er_bl][_ec_bl].tile_key in ("tile_icestr", "tile_ice", "tile_icetur_lb", "tile_icetur_lt", "tile_icetur_rb", "tile_icetur_rt")
                                _wf_bl = 2 if (_eb_bl.frozen_left > 0.0 or _on_ice_bl) else 1
                                _eff_bl = _wf_bl - _eb_bl.spec.mass_level
                                if _eff_bl >= -1:
                                    _spd_bl = max(2.0, 4.5 + _eff_bl * 2.0)
                                    _eb_bl.shift_vx = _wdc * _spd_bl
                                    _eb_bl.shift_vy = _wdr * _spd_bl
                                    _eb_bl.unbalance_left = max(_eb_bl.unbalance_left, 0.7)
                                    _eb_bl.shift_is_pull = False

        # Wave g7: Stultifera Navis dynamic creep spread
        if creep_spread_cd > 0.0 and active_creep_tiles:
            creep_spread_timer -= dt
            if creep_spread_timer <= 1e-6:
                creep_spread_timer = creep_spread_cd
                _new_cr: list[tuple[int, int]] = []
                for _cr_r, _cr_c in active_creep_tiles:
                    for _dr_c, _dc_c in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        _nr_c, _nc_c = _cr_r + _dr_c, _cr_c + _dc_c
                        if (
                            (_nr_c, _nc_c) in _all_creep_tiles
                            and (_nr_c, _nc_c) not in active_creep_tiles
                            and (_nr_c, _nc_c) not in cleaned_creep_tiles
                            and not any(
                                _al_c.deployed and (not _al_c.is_trap) and (not _al_c.is_ranged) and _al_c.hint.row == _nr_c and _al_c.hint.col == _nc_c
                                for _al_c in deployed_allies
                            )
                        ):
                            _new_cr.append((_nr_c, _nc_c))
                active_creep_tiles.update(_new_cr)

        # Wave g6 tick systems (devices + environment)
        _avalanche_locked = False
        for _dg_lk in battle_devices:
            if _dg_lk.active and (not _dg_lk.triggered) and _dg_lk.device_id == "trap_268_xdmac2":
                _dg_lk.duration -= dt
                if _dg_lk.duration <= 0.0:
                    _dg_lk.active = False
                    _dg_lk.triggered = True
                else:
                    _avalanche_locked = True
        if fate_blessing_left > 0.0:
            fate_blessing_left = max(0.0, fate_blessing_left - dt)
        for _di_p in range(len(debris_push_cds)):
            if debris_push_cds[_di_p] > 0.0:
                debris_push_cds[_di_p] = max(0.0, debris_push_cds[_di_p] - dt)
        for _tk_k in list(toxic_polluted_timers.keys()):
            toxic_polluted_timers[_tk_k] -= dt
            if toxic_polluted_timers[_tk_k] <= 0.0:
                del toxic_polluted_timers[_tk_k]
        for _di_g, _dg in enumerate(battle_devices):
            if not _dg.active or _dg.triggered:
                continue
            if _dg.device_id == "trap_122_stmpq":
                _dg.cd_left -= dt
                if _dg.cd_left <= 1e-6:
                    _dg.cd_left = 10.0
                    for _dr_f, _dc_f in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                        _paint_steam(_dg.row + _dr_f, _dg.col + _dc_f, 1)
            elif _dg.device_id == "trap_252_pckstp":
                _dg.cd_left -= dt
                if _dg.cd_left <= 1e-6:
                    _dg.cd_left = 18.0
                    _trigger_fate_puck(_dg.row, _dg.col, int(_dg.direction) % 4)
            elif _dg.device_id == "trap_235_hlnpcm" and not sleep_statue_awoken[_di_g]:
                if t >= 25.0 or any((not _al_s.is_trap) and abs(_al_s.hint.row - _dg.row) <= 1 and abs(_al_s.hint.col - _dg.col) <= 1 for _al_s in deployed_allies):
                    sleep_statue_awoken[_di_g] = True
                    dp = min(max_dp, dp + 5.0)
                    char_limit_bonus += 1
            elif _dg.device_id == "trap_237_hlnpcb":
                _dg.cd_left -= dt
                if _dg.cd_left <= 1e-6:
                    _dg.cd_left = 3.0
                    _h_cands = [
                        _al_h for _al_h in deployed_allies
                        if (not _al_h.is_trap) and (not _al_h.cannot_be_healed_by_allies) and _al_h.hp < _al_h.max_hp
                        and math.hypot(_al_h.hint.row - _dg.row, _al_h.hint.col - _dg.col) <= 2.5
                    ]
                    if _h_cands:
                        _h_cands.sort(key=lambda _x: _x.hp / max(1.0, _x.max_hp))
                        _h_cands[0].hp = min(_h_cands[0].max_hp, _h_cands[0].hp + 300.0)
            elif _dg.device_id == "trap_270_spawnp":
                miner_spawn_cds[_di_g] -= dt
                if miner_spawn_cds[_di_g] <= 1e-6:
                    miner_spawn_cds[_di_g] = 15.0
                    if sum(1 for _mn in miners_live if _mn["alive"] and _mn["tunnel_idx"] == _di_g) < 3:
                        _ms0 = mcreep_route_obj.steps[0] if (mcreep_route_obj and mcreep_route_obj.steps) else None
                        miners_live.append({
                            "tunnel_idx": _di_g,
                            "route": mcreep_route_obj,
                            "step_idx": 0,
                            "col": float(_ms0.col) if _ms0 else float(_dg.col),
                            "row": float(_ms0.row) if _ms0 else float(_dg.row),
                            "hp": 3000.0,
                            "max_hp": 3000.0,
                            "atk": 500.0,
                            "def": 150.0,
                            "atk_cd": 0.0,
                            "engaged_eid": None,
                            "alive": True,
                        })
            elif _dg.device_id == "trap_271_fowstn":
                for _al_p in deployed_allies:
                    if (not _al_p.is_trap) and _al_p.skill_invuln_left <= 0.0 and _al_p.devoured_by_eid < 0 and (abs(_al_p.hint.row - _dg.row) + abs(_al_p.hint.col - _dg.col)) <= 2:
                        _apply_damage_to_ally(_al_p, 40.0 * dt, "ARTS", cur_t=t, is_dot_tick=True)
            elif _dg.device_id == "trap_010_frosts":
                _dg.cd_left -= dt
                if _dg.cd_left <= 1e-6:
                    _dg.cd_left = 15.0
                    for _al_fr in deployed_allies:
                        if (not _al_fr.is_trap) and max(abs(_al_fr.hint.row - _dg.row), abs(_al_fr.hint.col - _dg.col)) <= 1:
                            _apply_cold_to_ally(_al_fr, 10.0)
            elif _dg.device_id == "trap_265_xdice1":
                if _avalanche_locked:
                    continue
                if avalanche_cds[_di_g] > 0.0:
                    avalanche_cds[_di_g] = max(0.0, avalanche_cds[_di_g] - dt)
                else:
                    _dr_av, _dc_av = _DIR_VECS_G6[int(_dg.direction) % 4]
                    _pdr_av, _pdc_av = -_dc_av, _dr_av
                    _inc_av = 0.0
                    for _ea_g in live_enemies:
                        if _ea_g.alive and not _ea_g.spec.is_untargetable:
                            _fwd = (_ea_g.row - _dg.row) * _dr_av + (_ea_g.col - _dg.col) * _dc_av
                            _perp = abs((_ea_g.row - _dg.row) * _pdr_av + (_ea_g.col - _dg.col) * _pdc_av)
                            if _fwd >= -0.5 and _perp <= 1.5:
                                _inc_av += max(1, _ea_g.spec.mass_level + 1) * 4.0 * dt
                    if _inc_av > 0.0:
                        avalanche_gauges[_di_g] += _inc_av
                        if avalanche_gauges[_di_g] >= 100.0:
                            avalanche_gauges[_di_g] = 0.0
                            _bad_d = float((_dg.blackboard or {}).get("bad_duration", 0.0))
                            avalanche_cds[_di_g] = min(_bad_d, 45.0) if _bad_d > 0.0 else 25.0
                            _trigger_avalanche_lane(_dg.row, _dg.col, int(_dg.direction) % 4)
        # Ch.14 Storm pollution + Soul Vortex absorption
        _storm_pos: list[tuple[float, float, float, float]] = []
        for _es_g in live_enemies:
            if _es_g.alive and _es_g.spec.storm_aura_dps > 0.0:
                _srad_g = min(3.0, max(0.8, _es_g.spec.storm_aura_radius) + 0.2 * _es_g.storm_boost_stacks)
                _storm_pos.append((_es_g.row, _es_g.col, _srad_g, _es_g.spec.storm_aura_dps))
                _sr_g, _sc_g = _enemy_tile_rc(_es_g)
                if 0 <= _sr_g < rows and 0 <= _sc_g < cols:
                    toxic_polluted_timers[(_sr_g, _sc_g)] = 25.0
        if _storm_pos or toxic_polluted_timers:
            for _al_st in deployed_allies:
                if _al_st.is_trap or _al_st.skill_invuln_left > 0.0 or _al_st.devoured_by_eid >= 0:
                    continue
                if _is_in_beacon_zone(float(_al_st.hint.row), float(_al_st.hint.col)):
                    continue
                _sdps_al = max(
                    (_sd for _sr, _sc, _srad, _sd in _storm_pos if math.hypot(_al_st.hint.row - _sr, _al_st.hint.col - _sc) <= _srad),
                    default=0.0,
                )
                if _sdps_al <= 0.0 and toxic_polluted_timers.get((_al_st.hint.row, _al_st.hint.col), 0.0) > 0.0:
                    _sdps_al = 50.0
                if _sdps_al > 0.0:
                    _al_st.hp -= _sdps_al * dt
        for _ev_g in live_enemies:
            if not _ev_g.alive or not _ev_g.spec.is_soul_vortex:
                continue
            _abs_e = None
            _abs_core = False
            for _eo_g in live_enemies:
                if _eo_g.eid != _ev_g.eid and _eo_g.alive and _eo_g.spec.soul_absorb_max > 0 and _eo_g.souls_absorbed < _eo_g.spec.soul_absorb_max:
                    if math.hypot(_eo_g.row - _ev_g.row, _eo_g.col - _ev_g.col) <= 1.35:
                        _abs_e = _eo_g
                        break
            if _abs_e is None:
                for _dc_g in battle_devices:
                    if _dc_g.active and _dc_g.device_id == "trap_159_lrcore" and math.hypot(_dc_g.row - _ev_g.row, _dc_g.col - _ev_g.col) <= 1.35:
                        _abs_core = True
                        break
            if _abs_e is not None or _abs_core:
                _ev_g.alive = False
                _ev_g.hp = 0.0
                if not _ev_g.spec.not_count_in_total:
                    killed += 1
                if _abs_e is not None:
                    _abs_e.souls_absorbed += 1
                    if _abs_e.spec.soul_absorb_heal_ratio > 0.0:
                        _abs_e.hp = min(_abs_e.max_hp, _abs_e.hp + _abs_e.max_hp * _abs_e.spec.soul_absorb_heal_ratio)
        # Volcano pink steam creation burst is triggered inside `_paint_steam` (no infinite DoT).
        # Ch.12 Norport civilian verification
        if max_dp_ceil > max_dp:
            for _ec_v in live_enemies:
                if _ec_v.alive and (not _ec_v.civilian_verified) and _ec_v.spec.is_norport_civilian:
                    if any((not _al_c.is_trap) and math.hypot(_al_c.hint.row - _ec_v.row, _al_c.hint.col - _ec_v.col) <= 1.5 for _al_c in deployed_allies):
                        _ec_v.civilian_verified = True
                        max_dp = min(max_dp_ceil, max_dp + max(2.0, float(_ec_v.spec.civilian_max_cost_gain)))
        # Lone Trail adjacent ally push on planetary debris
        if gravity_dir >= 0 and debris_positions:
            _push_req: tuple[int, int] | None = None
            for _idx_dp in range(len(debris_positions)):
                if _idx_dp < len(debris_push_cds) and debris_push_cds[_idx_dp] > 0.0:
                    continue
                _dr0_p, _dc0_p = debris_positions[_idx_dp]
                for _al_dp in deployed_allies:
                    if _al_dp.is_trap or _al_dp.stun_left > 0.0 or _al_dp.frozen_left > 0.0:
                        continue
                    _vdr_p, _vdc_p = _DIR_VECS_G6[_al_dp.hint.direction % 4]
                    if _al_dp.hint.row + _vdr_p == _dr0_p and _al_dp.hint.col + _vdc_p == _dc0_p:
                        _nr_p, _nc_p = _dr0_p + _vdr_p, _dc0_p + _vdc_p
                        if 0 <= _nr_p < rows and 0 <= _nc_p < cols and grid[_nr_p][_nc_p].tile_key in ("tile_ristar_road", "tile_ristar_road_forbidden") and (_nr_p, _nc_p) not in debris_positions:
                            _push_req = (_idx_dp, _al_dp.hint.direction % 4)
                            break
                if _push_req is not None:
                    break
            if _push_req is not None:
                _p_idx, _p_dir = _push_req
                _vdr_p, _vdc_p = _DIR_VECS_G6[_p_dir]
                _rd_p, _cd_p = debris_positions[_p_idx]
                _trav_p: list[tuple[int, int]] = []
                while True:
                    _nr_p, _nc_p = _rd_p + _vdr_p, _cd_p + _vdc_p
                    if 0 <= _nr_p < rows and 0 <= _nc_p < cols and grid[_nr_p][_nc_p].tile_key in ("tile_ristar_road", "tile_ristar_road_forbidden") and (_nr_p, _nc_p) not in debris_positions:
                        _rd_p, _cd_p = _nr_p, _nc_p
                        _trav_p.append((_rd_p, _cd_p))
                    else:
                        break
                debris_positions[_p_idx] = (_rd_p, _cd_p)
                if _p_idx < len(debris_push_cds):
                    debris_push_cds[_p_idx] = 10.0
                if _trav_p:
                    _hit_p: set[int] = set()
                    for _tr_p, _tc_p in _trav_p:
                        for _ep in live_enemies:
                            if _ep.alive and (not _ep.spec.is_untargetable) and (not _ep.invisible) and _ep.revive_invuln <= 0.0 and _ep.eid not in _hit_p:
                                if math.hypot(_ep.row - _tr_p, _ep.col - _tc_p) <= 0.85:
                                    _hit_p.add(_ep.eid)
                                    _damage_enemy(_ep, 750.0 if _ep.spec.enemy_id.startswith("enemy_1543_cstlrs") else 1500.0, "TRUE")
                                    if not _ep.spec.stun_immune:
                                        _ep.stun_left = max(_ep.stun_left, 3.0)
                    # Wave g8: orthogonal ally push chains into gravity slide (e.g. act25side_ex01)
                    if (_p_dir % 2) != (gravity_dir % 2):
                        _slide_debris(gravity_dir)
                    _reroute_for_crates()
            # Wave g8: `enemy_1331_cbsisy` ('교차로') pushes adjacent planetary debris away
            _cb_pushed = False
            for _ecb in live_enemies:
                if (
                    not _ecb.alive
                    or not _ecb.spec.enemy_id.startswith("enemy_1331_cbsisy")
                    or _ecb.stun_left > 0.0
                    or _ecb.frozen_left > 0.0
                    or _ecb.sleep_left > 0.0
                    or _ecb.silenced_left > 0.0
                ):
                    continue
                _er_cb, _ec_cb = int(round(_ecb.row)), int(round(_ecb.col))
                for _idx_cb in range(len(debris_positions)):
                    if _idx_cb < len(debris_push_cds) and debris_push_cds[_idx_cb] > 0.0:
                        continue
                    _dr_cb, _dc_cb = debris_positions[_idx_cb]
                    if abs(_dr_cb - _er_cb) + abs(_dc_cb - _ec_cb) == 1:
                        _vdr_cb, _vdc_cb = _dr_cb - _er_cb, _dc_cb - _ec_cb
                        _rd_cb, _cd_cb = _dr_cb, _dc_cb
                        _trav_cb: list[tuple[int, int]] = []
                        while True:
                            _nr_cb, _nc_cb = _rd_cb + _vdr_cb, _cd_cb + _vdc_cb
                            if (
                                0 <= _nr_cb < rows
                                and 0 <= _nc_cb < cols
                                and grid[_nr_cb][_nc_cb].tile_key in ("tile_ristar_road", "tile_ristar_road_forbidden")
                                and (_nr_cb, _nc_cb) not in debris_positions
                            ):
                                _rd_cb, _cd_cb = _nr_cb, _nc_cb
                                _trav_cb.append((_rd_cb, _cd_cb))
                            else:
                                break
                        if _trav_cb:
                            debris_positions[_idx_cb] = (_rd_cb, _cd_cb)
                            if _idx_cb < len(debris_push_cds):
                                debris_push_cds[_idx_cb] = 2.0
                            _hit_cb: set[int] = set()
                            for _tr_cb, _tc_cb in _trav_cb:
                                for _ep_cb in live_enemies:
                                    if _ep_cb.alive and (not _ep_cb.spec.is_untargetable) and (not _ep_cb.invisible) and _ep_cb.revive_invuln <= 0.0 and _ep_cb.eid not in _hit_cb:
                                        if math.hypot(_ep_cb.row - _tr_cb, _ep_cb.col - _tc_cb) <= 0.85:
                                            _hit_cb.add(_ep_cb.eid)
                                            _damage_enemy(_ep_cb, 750.0 if _ep_cb.spec.enemy_id.startswith("enemy_1543_cstlrs") else 1500.0, "TRUE")
                                            if not _ep_cb.spec.stun_immune:
                                                _ep_cb.stun_left = max(_ep_cb.stun_left, 3.0)
                            _cb_pushed = True
            if _cb_pushed:
                _reroute_for_crates()
        # Ch.16 Miner Guerrillas
        for _eg_m in live_enemies:
            _eg_m.miner_blockers_cnt = 0
        for _mn in miners_live:
            if not _mn["alive"]:
                continue
            _mn["atk_cd"] = max(0.0, _mn["atk_cd"] - dt)
            _te = _mn["engaged_eid"]
            if _te is not None and ((not _te.alive) or _te.spec.is_untargetable or math.hypot(_te.row - _mn["row"], _te.col - _mn["col"]) > 1.15):
                _te = None
            if _te is None:
                _bd = 0.95
                for _eg_m in live_enemies:
                    if _eg_m.alive and (not _eg_m.spec.is_untargetable) and _eg_m.spec.motion != "FLY":
                        _dd = math.hypot(_eg_m.row - _mn["row"], _eg_m.col - _mn["col"])
                        if _dd <= _bd:
                            _bd = _dd
                            _te = _eg_m
            _mn["engaged_eid"] = _te
            if _te is not None:
                _te.miner_blockers_cnt += 1
                if _mn["atk_cd"] <= 0.0:
                    _eatk_m, _edef_m, _eres_m, _, _ = _enemy_eff_stats(_te)
                    _damage_enemy(_te, _calc_damage(_mn["atk"], "PHYSICAL", _edef_m, _eres_m), "PHYSICAL")
                    _mn["hp"] -= _calc_damage(_eatk_m * 0.5, "PHYSICAL", _mn["def"], 0.0)
                    _mn["atk_cd"] = 1.5
            elif _mn["route"] is not None and _mn["step_idx"] + 1 < len(_mn["route"].steps):
                _nx_m = _mn["route"].steps[_mn["step_idx"] + 1]
                _dxm, _dym = _nx_m.col - _mn["col"], _nx_m.row - _mn["row"]
                _dm = math.hypot(_dxm, _dym)
                _sdm = 0.35 * dt
                if _dm <= _sdm + 1e-6:
                    _mn["col"], _mn["row"] = _nx_m.col, _nx_m.row
                    _mn["step_idx"] += 1
                else:
                    _mn["col"] += (_dxm / _dm) * _sdm
                    _mn["row"] += (_dym / _dm) * _sdm
        miners_live[:] = [_mn for _mn in miners_live if _mn["alive"] and _mn["hp"] > 0.0]
        # Kjerag xdelk charge
        for _ek_c in live_enemies:
            if _ek_c.spec.elk_charge_cd <= 0.0 or not _ek_c.alive:
                continue
            if _ek_c.stun_left > 0.0 or _ek_c.frozen_left > 0.0 or _ek_c.sleep_left > 0.0 or _ek_c.unbalance_left > 0.0:
                _ek_c.elk_charge_progress = 0.0
                _ek_c.elk_charge_cd_left = float(_ek_c.spec.elk_charge_cd)
            elif _ek_c.elk_charge_cd_left > 0.0:
                _ek_c.elk_charge_cd_left = max(0.0, _ek_c.elk_charge_cd_left - dt)
            elif _ek_c.blocked_by_uid >= 0:
                _ek_c.elk_charge_progress += dt
                if _ek_c.elk_charge_progress >= max(1.0, float(_ek_c.spec.elk_charge_dur)):
                    _ek_c.elk_charge_progress = 0.0
                    _ek_c.elk_charge_cd_left = float(_ek_c.spec.elk_charge_cd)
                    _ea_k, _, _, _, _ = _enemy_eff_stats(_ek_c)
                    _bu_k = allies[_ek_c.blocked_by_uid]
                    _apply_damage_to_ally(_bu_k, _ea_k * 1.8, "PHYSICAL", attacker=_ek_c, cur_t=t)
                    if _bu_k.hp > 0.0 and _ek_c.spec.elk_charge_stun > 0.0:
                        _bu_k.stun_left = max(_bu_k.stun_left, float(_ek_c.spec.elk_charge_stun))

        # 5) Enemy movement, CC/debuff ticks, regen, aura DPS, blocking & trap triggers
        def _finish_enemy_route_end(en_end: _EnemyUnit) -> None:
            nonlocal leaked, life_points, max_dp
            en_end.alive = False
            if en_end.devoured_ally_uid >= 0:
                dev_uid = en_end.devoured_ally_uid
                en_end.devoured_ally_uid = -1
                if dev_uid < len(allies) and allies[dev_uid].devoured_by_eid == en_end.eid:
                    allies[dev_uid].devoured_by_eid = -1
                    _dismiss_unit(
                        allies[dev_uid],
                        enemy_by_eid,
                        voluntary=False,
                        reason="포식자 이탈 — 강제 퇴각(재배치 쿨다운 시작)",
                        cur_t=t,
                    )
            if en_end.route.ends_at_defense_goal:
                if en_end.spec.is_norport_civilian and (not en_end.civilian_verified) and max_dp_ceil > max_dp:
                    en_end.civilian_verified = True
                    max_dp = min(max_dp_ceil, max_dp + max(2.0, float(en_end.spec.civilian_max_cost_gain)))
                en_end.leaked = True
                if not en_end.spec.not_count_in_total:
                    leaked += 1
                lp_loss = max(0, int(en_end.spec.life_point_reduce))
                if lp_loss > 0:
                    life_points = max(0, life_points - lp_loss)
                    events.append(
                        SimEvent(
                            round(t, 1),
                            "LEAK",
                            en_end.spec.name,
                            (int(round(en_end.col)), int(round(en_end.row))),
                            f"방어선 돌파 (남은 HP {life_points}/{max_lp})",
                        )
                    )

        def _record_boom_ally_hit(tr: dict[str, Any], tick_u: float, hx: float, hy: float) -> None:
            tr["ally_hit"] = (tick_u, hx, hy)
            if tick_u > 1e-9:
                tr["ex"] = tr["sx"] + (hx - tr["sx"]) / tick_u
                tr["ey"] = tr["sy"] + (hy - tr["sy"]) / tick_u
            else:
                tr["ex"] = tr["sx"]
                tr["ey"] = tr["sy"]

        boom_tracks: list[dict[str, Any]] = []
        for e in live_enemies:
            aura = e.spec.boom_aura
            boom_tr: dict[str, Any] | None = None
            if aura is not None and not e.invisible and e.revive_invuln <= 0.0:
                boom_tr = {
                    "enemy": e,
                    "sx": e.col,
                    "sy": e.row,
                    "ex": e.col,
                    "ey": e.row,
                    "can_pair": bool(aura.pair_radius > 0.0 and aura.yin_yang is not None and e.spec.motion == "FLY"),
                    "ally_hit": None,
                    "deferred_end": False,
                }
                boom_tracks.append(boom_tr)
            if e.silenced_left > 0.0:
                e.silenced_left = max(0.0, e.silenced_left - dt)
            if e.slow_left > 0.0:
                e.slow_left = max(0.0, e.slow_left - dt)
                if e.slow_left <= 0.0:
                    e.slow_pct = 0.0
            if e.stun_left > 0.0:
                e.stun_left = max(0.0, e.stun_left - dt)
            if e.bind_left > 0.0:
                e.bind_left = max(0.0, e.bind_left - dt)
            if e.sluggish_left > 0.0:
                e.sluggish_left = max(0.0, e.sluggish_left - dt)
            if e.cold_left > 0.0:
                e.cold_left = max(0.0, e.cold_left - dt)
            if e.frozen_left > 0.0:
                e.frozen_left = max(0.0, e.frozen_left - dt)
            if e.levitate_left > 0.0:
                e.levitate_left = max(0.0, e.levitate_left - dt)
            if e.sleep_left > 0.0:
                e.sleep_left = max(0.0, e.sleep_left - dt)
            if e.dormant_left > 0.0:
                if e.spec.wake_on_vision:
                    _er_v, _ec_v = _enemy_tile_rc(e)
                    _lit = False
                    for _dv in battle_devices:
                        if not _dv.active:
                            continue
                        if _dv.device_id in ("trap_048_neonlamp", "trap_328_newlamp"):
                            if abs(_er_v - _dv.row) + abs(_ec_v - _dv.col) <= 1:
                                _lit = True
                                break
                            _ldr_v, _ldc_v = _DIR_VECS_G6[_dv.direction % 4]
                            if any(_dv.row + _ldr_v * _k == _er_v and _dv.col + _ldc_v * _k == _ec_v for _k in (1, 2)):
                                _lit = True
                                break
                        elif _dv.device_id == "trap_049_candle":
                            if max(abs(_er_v - _dv.row), abs(_ec_v - _dv.col)) <= 1:
                                _lit = True
                                break
                    if not _lit:
                        for _al_v in deployed_allies:
                            if _al_v.is_trap:
                                continue
                            _ar_v, _ac_v = _al_v.hint.row, _al_v.hint.col
                            if abs(_er_v - _ar_v) + abs(_ec_v - _ac_v) <= 1:
                                _lit = True
                                break
                            _fdr_v, _fdc_v = _DIR_VECS_G6[_al_v.hint.direction % 4]
                            if any(_ar_v + _fdr_v * _k == _er_v and _ac_v + _fdc_v * _k == _ec_v for _k in (1, 2)):
                                _lit = True
                                break
                    if _lit:
                        e.dormant_left = 0.0
                        e.dormant_awake = True
                if e.spec.wake_on_ally_range:
                    _er_w, _ec_w = _enemy_tile_rc(e)
                    for _al_w in deployed_allies:
                        if _al_w.is_trap:
                            continue
                        _cells_w = _al_w.skill_cells if (_al_w.skill_left > 0.0 and not _al_w.skill_attacks_use_base_cells) else _al_w.base_cells
                        if (_er_w, _ec_w) in _cells_w:
                            e.dormant_left = 0.0
                            e.dormant_awake = True
                            break
                if e.dormant_left > 0.0:
                    e.dormant_left = max(0.0, e.dormant_left - dt)
                    if e.dormant_left <= 1e-6:
                        e.dormant_awake = True
            if e.evade_left > 0.0:
                e.evade_left = max(0.0, e.evade_left - dt)
            # Wave g7: Laterano enemy ammo reload (paused when silenced)
            if e.spec.enemy_max_ammo > 0 and e.spec.enemy_stop_to_reload and e.ammo_left <= 0 and e.silenced_left <= 0.0:
                e.reload_cd = max(0.0, e.reload_cd - dt)
                if e.reload_cd <= 0.0:
                    e.ammo_left = int(e.spec.enemy_max_ammo)
            if e.mark_explode_left > 0.0:
                e.mark_explode_left = max(0.0, e.mark_explode_left - dt)
                if e.mark_explode_left <= 0.0:
                    e.mark_explode_scale = 0.0
                    e.mark_explode_uid = -1
            # Dossoles Holiday High Tide `sea_drown[enemy]` & Water Erosion (`Drown.damage`)
            _ht_en_on, _ht_en_dps = _active_tide_info()
            if e.revive_invuln <= 0.0 and e.spec.motion != "FLY":
                _dr_r, _dr_c = _enemy_tile_rc(e)
                _on_dw = 0 <= _dr_r < rows and 0 <= _dr_c < cols and grid[_dr_r][_dr_c].tile_key in ("tile_deepwater", "tile_deepsea")
                if _on_dw or _ht_en_on:
                    _dw_dps = (float(e.spec.drown_dps) if (_on_dw or _ht_en_on) else 0.0) + (_ht_en_dps if _ht_en_on else 0.0)
                    if _dw_dps > 0.0:
                        _apply_enemy_hp_loss(e, _dw_dps * dt, hits=dt, is_dot=True)
            if e.fear_left > 0.0:
                e.fear_left = max(0.0, e.fear_left - dt)
            if e.shred_left > 0.0:
                e.shred_left = max(0.0, e.shred_left - dt)
                if e.shred_left <= 0.0:
                    e.def_shred_flat = 0.0
                    e.def_shred_pct = 0.0
                    e.res_shred_flat = 0.0
                    e.res_shred_pct = 0.0
            if e.fragile_left > 0.0:
                e.fragile_left = max(0.0, e.fragile_left - dt)
                if e.fragile_left <= 0.0:
                    e.fragile_pct = 0.0
                    e.arts_fragile_pct = 0.0
            if e.burn_res_debuff_left > 0.0:
                e.burn_res_debuff_left = max(0.0, e.burn_res_debuff_left - dt)
            if e.dot_sources and e.revive_invuln <= 0.0:
                _ea_dt, _ed_dt, e_res_dt, _eb_dt, _es_dt = _enemy_eff_stats(e)
                expired_srcs: list[int] = []
                for src_uid, d_pair in e.dot_sources.items():
                    d_pair[1] = max(0.0, d_pair[1] - dt)
                    if d_pair[0] > 0.0:
                        _apply_enemy_hp_loss(e, _calc_damage(d_pair[0] * dt, "ARTS", 0.0, e_res_dt), hits=dt, is_dot=True)
                    if d_pair[1] <= 0.0:
                        expired_srcs.append(src_uid)
                for src_uid in expired_srcs:
                    e.dot_sources.pop(src_uid, None)
                if e.dot_sources:
                    e.dot_dps = sum(v[0] for v in e.dot_sources.values())
                    e.dot_left = max(v[1] for v in e.dot_sources.values())
                else:
                    e.dot_dps = 0.0
                    e.dot_left = 0.0
            elif e.dot_left > 0.0 and e.revive_invuln <= 0.0:
                e.dot_left = max(0.0, e.dot_left - dt)
                if e.dot_dps > 0.0:
                    _ea_dt, _ed_dt, e_res_dt, _eb_dt, _es_dt = _enemy_eff_stats(e)
                    _apply_enemy_hp_loss(e, _calc_damage(e.dot_dps * dt, "ARTS", 0.0, e_res_dt), hits=dt, is_dot=True)
                if e.dot_left <= 0.0:
                    e.dot_dps = 0.0
            if e.necrosis_left > 0.0 and e.revive_invuln <= 0.0:
                e.necrosis_left = max(0.0, e.necrosis_left - dt)
                # Authentic Arknights Necrosis burst on enemies: 800 Elemental DPS (bypasses DEF & RES!)
                _apply_enemy_hp_loss(e, 800.0 * dt, hits=dt, is_dot=True)
            if e.blink_cd > 0.0:
                e.blink_cd = max(0.0, e.blink_cd - dt)
            if e.stun_cd > 0.0:
                e.stun_cd = max(0.0, e.stun_cd - dt)
            if e.spec.enemy_shield_cooldown > 0.0 and e.shield_stacks < e.spec.enemy_shield_stacks:
                e.shield_refresh_cd = max(0.0, e.shield_refresh_cd - dt)
                if e.shield_refresh_cd <= 0.0:
                    e.shield_stacks = int(e.spec.enemy_shield_stacks)
                    e.shield_refresh_cd = float(e.spec.enemy_shield_cooldown)
            if e.spec.barrier_refresh_cd > 0.0 and e.spec.barrier_hp > 0.0 and e.barrier_hp <= 0.0 and e.silenced_left <= 0.0:
                e.barrier_refresh_timer = max(0.0, e.barrier_refresh_timer - dt)
                if e.barrier_refresh_timer <= 0.0:
                    e.barrier_hp = float(e.spec.barrier_hp)
                    e.barrier_refresh_timer = float(e.spec.barrier_refresh_cd)
            if e.move_true_dmg_left > 0.0:
                e.move_true_dmg_left = max(0.0, e.move_true_dmg_left - dt)
                if e.move_true_dmg_left <= 0.0:
                    e.move_true_dmg_per_tile = 0.0
            if e.ember_hp_left > 0:
                e.ember_timer = max(0.0, e.ember_timer - dt)
                if e.ember_timer <= 1e-6:
                    e.ember_hp_left = 0
                    e.revived_once = True
                    e.hp = e.max_hp
                continue
            if e.revive_invuln > 0.0:
                e.revive_invuln = max(0.0, e.revive_invuln - dt)
                # Patriot Reviving Phase burning aura (`immo_trigger[reborning]`): ticks True DPS even while invulnerable!
                if e.spec.aura_active_during_revive and e.spec.aura_dps > 0.0 and e.spec.aura_radius > 0.0:
                    a_rad_rev = e.spec.aura_radius + 0.25
                    a_dmg_rev = "TRUE" if e.spec.deals_true_damage else "ARTS"
                    for al in deployed_allies:
                        if (not al.is_trap) and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= a_rad_rev:
                            _apply_damage_to_ally(al, e.spec.aura_dps * dt, a_dmg_rev, attacker=e, cur_t=t, is_dot_tick=True)
                # Smoothly refill Boss HP 0% -> 100% during immobile invulnerable Phase 2 transition
                if e.revive_invuln_total > 0.0:
                    prog = 1.0 - (e.revive_invuln / e.revive_invuln_total)
                    e.hp = max(1.0, min(e.max_hp, e.max_hp * prog))
                if e.revive_invuln <= 0.0:
                    e.hp = e.max_hp
                continue

            # Enemy passive HP regen or self-drain (Possessed soldiers/throwers, Bloodwitches)
            if e.spec.hp_recovery_per_sec > 0.0 and e.hp < e.max_hp:
                e.hp = min(e.max_hp, e.hp + e.spec.hp_recovery_per_sec * dt)
            elif e.spec.hp_recovery_per_sec < 0.0 and not e.invisible:
                e.hp += e.spec.hp_recovery_per_sec * dt

            # Enemy periodic aura DPS (e.g., Patriot Phase 2 burning aura, Emperor's Blade)
            aura_active = (
                e.spec.aura_dps > 0.0
                and e.spec.aura_radius > 0.0
                and not e.invisible
                and e.silenced_left <= 0.0
                and (not e.spec.has_phase_revive or e.revived_once or e.spec.phase1_def_bonus <= 0.0)
            )
            if aura_active:
                a_rad = e.spec.aura_radius + 0.25
                a_dmg_t = "TRUE" if e.spec.deals_true_damage else "ARTS"
                for al in deployed_allies:
                    if (not al.is_trap) and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= a_rad:
                        _apply_damage_to_ally(al, e.spec.aura_dps * dt, a_dmg_t, attacker=e, cur_t=t, is_dot_tick=True)

            # Release dead/undeployed blocker
            if e.blocked_by_uid >= 0:
                blk_u = allies[e.blocked_by_uid]
                if not blk_u.deployed:
                    e.blocked_by_uid = -1

            # Check trap trigger on current tile
            cur_rc = _enemy_tile_rc(e)
            if e.spec.motion != "FLY" and not e.invisible:
                for a in deployed_allies:
                    if a.is_trap and a.deployed and (a.hint.row, a.hint.col) == cur_rc:
                        if a.is_auto_spawned:
                            # Auto-planted skill traps/mines (W S2, Swire2 S2, Ebenholz S2): AoE blast + CC, then vanish!
                            for en_tr in live_enemies:
                                if (
                                    en_tr.alive
                                    and (not en_tr.invisible)
                                    and en_tr.revive_invuln <= 0.0
                                    and math.hypot(en_tr.col - a.hint.col, en_tr.row - a.hint.row) <= 1.35
                                ):
                                    _ea_tr, ed_tr, er_tr, _eb_tr, _es_tr = _enemy_eff_stats(en_tr)
                                    dmg_tr = _calc_damage(a.base_atk, a.damage_type, ed_tr, er_tr)
                                    _damage_enemy(en_tr, dmg_tr, a.damage_type)
                                    if a.auto_trap_stun_sec > 0.0 and not en_tr.spec.stun_immune:
                                        en_tr.stun_left = max(en_tr.stun_left, a.auto_trap_stun_sec)
                                    if a.auto_trap_sluggish_sec > 0.0:
                                        en_tr.sluggish_left = max(en_tr.sluggish_left, a.auto_trap_sluggish_sec)
                            _emit_blast(
                                t,
                                0.6,
                                float(a.hint.col),
                                float(a.hint.row),
                                1.3,
                                (a.damage_type == "ARTS"),
                                a.label,
                            )
                            a.deployed = False
                            a.permanently_retired = True
                        else:
                            _ea, e_def_t, e_res_t, _eb, _es = _enemy_eff_stats(e)
                            dmg = _calc_damage(a.base_atk, a.damage_type, e_def_t, e_res_t)
                            _damage_enemy(e, dmg, a.damage_type)
                            e.slow_left = max(e.slow_left, 3.0)
                            a.deployed = False
                            a.cooldown_left = max(1.0, a.respawn_time)
                        break

            # Authentic Arknights Unbalance / Shift 2D Sliding Physics (friction, wall collision, pit instant-kill!)
            if e.unbalance_left > 0.0:
                spd_sh = math.hypot(e.shift_vx, e.shift_vy)
                n_sub = max(1, int(math.ceil(max(0.01, spd_sh * dt) / 0.12)))
                sub_dt = dt / float(n_sub)
                fell_in_pit = False
                for _sub in range(n_sub):
                    cur_spd = math.hypot(e.shift_vx, e.shift_vy)
                    if cur_spd <= 1e-4:
                        e.unbalance_left = 0.0
                        break
                    if e.shift_is_pull:
                        step_len = cur_spd * sub_dt
                        if e.shift_rem_dist <= 1e-4:
                            e.shift_vx = 0.0
                            e.shift_vy = 0.0
                            e.unbalance_left = 0.0
                            break
                        step_len = min(step_len, e.shift_rem_dist)
                        e.shift_rem_dist = max(0.0, e.shift_rem_dist - step_len)
                        new_spd = cur_spd
                    else:
                        # Exact midpoint-velocity integration under constant friction a = 4.905 tiles/s^2
                        new_spd = max(0.0, cur_spd - SHIFT_FRICTION_ACCEL * sub_dt)
                        step_len = 0.5 * (cur_spd + new_spd) * sub_dt
                    ux_s = e.shift_vx / cur_spd
                    uy_s = e.shift_vy / cur_spd
                    nx_s = e.col + ux_s * step_len
                    ny_s = e.row + uy_s * step_len

                    # Check map bounds
                    if nx_s < -0.45 or nx_s > cols - 0.55 or ny_s < -0.45 or ny_s > rows - 0.55:
                        e.shift_vx = 0.0
                        e.shift_vy = 0.0
                        e.unbalance_left = 0.0
                        break

                    nr_s, nc_s = int(round(ny_s)), int(round(nx_s))
                    # 1) Pit / Hole instant-kill check (`tile_hole`! Bypasses Phase 2 revive & death effects!)
                    if hole_set and (nr_s, nc_s) in hole_set:
                        e.col, e.row = nx_s, ny_s
                        e.hp = 0.0
                        e.pit_killed = True
                        e.unbalance_left = 0.0
                        e.shift_vx = 0.0
                        e.shift_vy = 0.0
                        fell_in_pit = True
                        mode_kr = "끌어당기기" if e.shift_is_pull else "밀치기"
                        if len(events) < 80:
                            events.append(
                                SimEvent(
                                    round(t, 1),
                                    "PIT_KILL",
                                    e.shift_source_label or e.spec.name,
                                    (nc_s, nr_s),
                                    f"{e.spec.name} 강제이동 구멍 낙사 ({mode_kr})",
                                )
                            )
                        break

                    # 2) Wall / Highland collision check: ground units stop at wall edge (+ wall stun e.g. Enforcer!)
                    if _is_shift_wall_cell(nr_s, nc_s):
                        e.shift_vx = 0.0
                        e.shift_vy = 0.0
                        e.unbalance_left = 0.0
                        if e.shift_wall_stun_sec > 0.0 and not e.spec.stun_immune:
                            e.stun_left = max(e.stun_left, e.shift_wall_stun_sec)
                            e.shift_wall_stun_sec = 0.0
                        _apply_highland_hit(e)
                        break

                    # 3) Check BoomAura ally contact along slide substep, then commit displacement + Weedy S3 True Damage!
                    if boom_tr is not None:
                        sh_hit = _find_boom_contact(e, e.col, e.row, nx_s, ny_s)
                        if sh_hit is not None:
                            seg_u, hx_s, hy_s = sh_hit
                            tick_u_s = min(1.0, max(0.0, (_sub + seg_u) / float(n_sub)))
                            _record_boom_ally_hit(boom_tr, tick_u_s, hx_s, hy_s)
                            e.shift_vx = 0.0
                            e.shift_vy = 0.0
                            e.unbalance_left = 0.0
                            break
                    e.col = nx_s
                    e.row = ny_s
                    if e.move_true_dmg_left > 0.0 and e.move_true_dmg_per_tile > 0.0 and e.revive_invuln <= 0.0:
                        _apply_enemy_hp_loss(e, step_len * e.move_true_dmg_per_tile, hits=step_len, is_dot=True)
                        if e.hp <= 0.0:
                            e.unbalance_left = 0.0
                            break

                    # Commit decelerated Push velocity
                    if not e.shift_is_pull:
                        if new_spd <= 0.10:
                            e.shift_vx = 0.0
                            e.shift_vy = 0.0
                            e.unbalance_left = 0.0
                            break
                        scale_v = new_spd / cur_spd
                        e.shift_vx *= scale_v
                        e.shift_vy *= scale_v

                if boom_tr is not None and boom_tr["ally_hit"] is None:
                    boom_tr["ex"] = e.col
                    boom_tr["ey"] = e.row
                if not fell_in_pit:
                    e.unbalance_left = max(0.0, e.unbalance_left - dt)
                    if e.unbalance_left <= 1e-6:
                        e.shift_vx = 0.0
                        e.shift_vy = 0.0
                        e.shift_wall_stun_sec = 0.0
                        _reanchor_enemy_route_step(e)
                continue

            # If blocked, stay halted at the blocker's hitbox offset position
            if e.blocked_by_uid >= 0:
                continue

            def _try_block_along_segment(
                en_obj: _EnemyUnit,
                x0: float,
                y0: float,
                x1: float,
                y1: float,
                tick_u_base: float = 0.0,
                tick_u_span: float = 0.0,
            ) -> bool:
                """Intercept ground enemy at the first melee blocker hitbox touched along `(x0,y0)->(x1,y1)`."""
                nonlocal killed
                if en_obj.spec.boom_aura is not None:
                    b_hit = _find_boom_contact(en_obj, x0, y0, x1, y1)
                    if b_hit is not None:
                        seg_u, hx_b, hy_b = b_hit
                        if boom_tr is not None:
                            tick_u_b = min(1.0, max(0.0, tick_u_base + seg_u * tick_u_span))
                            _record_boom_ally_hit(boom_tr, tick_u_b, hx_b, hy_b)
                        else:
                            en_obj.col = hx_b
                            en_obj.row = hy_b
                            _arm_boom(en_obj, strong=False)
                        return True
                if en_obj.spec.motion == "FLY" or en_obj.invisible or en_obj.spec.block_cost <= 0 or en_obj.ember_hp_left > 0:
                    return False
                if en_obj.spec.unblockable_on_creep:
                    _cr_r, _cr_c = _enemy_tile_rc(en_obj)
                    if _is_active_creep(_cr_r, _cr_c):
                        return False
                if en_obj.spec.stealth_unblockable_in_dark and runes.mujica_light_env and not _is_mujica_lit(en_obj.row, en_obj.col):
                    return False
                _en_yy_blk = en_obj.yin_yang
                _en_same_yy = en_obj.spec.block_same_yinyang_only and _en_yy_blk >= 0
                best_hit: tuple[float, float, float, _AllyUnit] | None = None
                for a_blk_u in deployed_allies:
                    if (
                        a_blk_u.is_ranged
                        or a_blk_u.is_trap
                        or a_blk_u.stun_left > 0.0
                        or a_blk_u.frozen_left > 0.0
                        or a_blk_u.doll_left > 0.0
                        or a_blk_u.devoured_by_eid >= 0
                        or a_blk_u.skill_invuln_left > 0.0
                    ):
                        continue
                    if _en_same_yy:
                        _ayy_b = _ally_yinyang(a_blk_u)
                        if _ayy_b >= 0 and _ayy_b != _en_yy_blk:
                            continue
                    # Quick bounding-box reject before segment-circle math
                    ac = float(a_blk_u.hint.col)
                    ar = float(a_blk_u.hint.row)
                    if (
                        max(x0, x1) < ac - BLOCK_ENGAGE_RADIUS - 0.05
                        or min(x0, x1) > ac + BLOCK_ENGAGE_RADIUS + 0.05
                        or max(y0, y1) < ar - BLOCK_ENGAGE_RADIUS - 0.05
                        or min(y0, y1) > ar + BLOCK_ENGAGE_RADIUS + 0.05
                    ):
                        continue
                    a_blk_cap = (
                        a_blk_u.active_block
                        if (a_blk_u.skill_left > 0.0 or a_blk_u.infinite_on or a_blk_u.ammo_left > 0)
                        else a_blk_u.base_block
                    )
                    a_blk_u.blocked_enemy_ids = [
                        eid for eid in a_blk_u.blocked_enemy_ids if eid in enemy_by_eid and enemy_by_eid[eid].alive
                    ]
                    used_blk = sum(
                        0 if enemy_by_eid[eid].spec.grants_blocker_block else max(1, enemy_by_eid[eid].spec.block_cost)
                        for eid in a_blk_u.blocked_enemy_ids
                    )
                    en_net_blk = 0 if en_obj.spec.grants_blocker_block else en_obj.spec.block_cost
                    if a_blk_cap <= 0 or used_blk + en_net_blk > a_blk_cap:
                        continue
                    hit = _segment_circle_entry(x0, y0, x1, y1, ac, ar)
                    if hit is not None:
                        u_h, hx, hy = hit
                        if best_hit is None or u_h < best_hit[0]:
                            best_hit = (u_h, hx, hy, a_blk_u)

                if best_hit is None:
                    return False

                _, hx, hy, a_blk_u = best_hit
                en_obj.col = hx
                en_obj.row = hy
                if en_obj.spec.explode_on_block_scale > 0.0 and en_obj.silenced_left <= 0.0:
                    _eb_d = float(en_obj.spec.atk) * float(en_obj.spec.explode_on_block_scale)
                    _eb_ep = float(en_obj.spec.atk) * float(en_obj.spec.explode_on_block_ep_ratio)
                    for _al_eb in deployed_allies:
                        if (not _al_eb.is_trap) and math.hypot(_al_eb.hint.row - hy, _al_eb.hint.col - hx) <= 1.35:
                            _apply_damage_to_ally(_al_eb, _eb_d, "ARTS", attacker=en_obj, cur_t=t, ep_buildup=_eb_ep, ep_type="BURN")
                    en_obj.hp = 0.0
                    en_obj.alive = False
                    if not en_obj.spec.not_count_in_total:
                        killed += 1
                    return True
                # Blink / dash past blocker (e.g., Crownslayer)
                if en_obj.spec.blink_dist > 0.0 and en_obj.blink_cd <= 0.0 and en_obj.silenced_left <= 0.0:
                    en_obj.blink_cd = max(5.0, float(en_obj.spec.blink_cooldown or 15.0))
                    blink_rem = float(en_obj.spec.blink_dist)
                    while blink_rem > 1e-6 and en_obj.step_idx < len(en_obj.route.steps) - 1:
                        b_nxt = en_obj.route.steps[en_obj.step_idx + 1]
                        if b_nxt.teleport_jump:
                            break
                        bdx = b_nxt.col - en_obj.col
                        bdy = b_nxt.row - en_obj.row
                        bseg = math.hypot(bdx, bdy)
                        if bseg <= blink_rem + 1e-6:
                            en_obj.col, en_obj.row = b_nxt.col, b_nxt.row
                            en_obj.step_idx += 1
                            blink_rem -= bseg
                        else:
                            en_obj.col += (bdx / bseg) * blink_rem
                            en_obj.row += (bdy / bseg) * blink_rem
                            blink_rem = 0.0
                    if len(events) < 80:
                        events.append(
                            SimEvent(
                                round(t, 1),
                                "BLINK",
                                en_obj.spec.name,
                                (a_blk_u.hint.col, a_blk_u.hint.row),
                                f"{a_blk_u.label} 저지 돌파 (점멸)",
                            )
                        )
                    return True

                # Devour first blocker (e.g., Sarkaz Rot Eater `enemy_1271_nhkodo`)
                if en_obj.spec.can_devour_blocker and not en_obj.devoured_once and en_obj.silenced_left <= 0.0:
                    en_obj.devoured_once = True
                    en_obj.devoured_ally_uid = a_blk_u.uid
                    a_blk_u.devoured_by_eid = en_obj.eid
                    for beid_rel in a_blk_u.blocked_enemy_ids:
                        en_rel = enemy_by_eid.get(beid_rel)
                        if en_rel is not None and en_rel.blocked_by_uid == a_blk_u.uid:
                            en_rel.blocked_by_uid = -1
                    a_blk_u.blocked_enemy_ids.clear()
                    en_obj.charge_time = 0.0
                    return True

                # Charge collision impact (e.g., Sarkaz Lancer)
                if en_obj.charge_time >= 1.5 and en_obj.spec.charge_atk_scale > 1.0:
                    c_atk, _cd, _cr, _cb, _cs = _enemy_eff_stats(en_obj)
                    c_dmg_t = "TRUE" if en_obj.spec.deals_true_damage else ("ARTS" if en_obj.spec.deals_arts else "PHYSICAL")
                    _apply_damage_to_ally(
                        a_blk_u,
                        c_atk * float(en_obj.spec.charge_atk_scale),
                        c_dmg_t,
                        attacker=en_obj,
                        cur_t=t,
                    )
                en_obj.charge_time = 0.0
                a_blk_u.blocked_enemy_ids.append(en_obj.eid)
                en_obj.blocked_by_uid = a_blk_u.uid
                return True

            # Immediate drop-in / stationary hitbox interception before wait/halt checks
            if _try_block_along_segment(e, e.col, e.row, e.col, e.row):
                continue

            # Immobilized by Ally CC (Stun / Bind / Frozen / Levitate / Sleep / Fear) or Dormant or Camera Zone or P1 Boss -> cannot advance along route
            if (
                e.stun_left > 0.0
                or e.bind_left > 0.0
                or e.frozen_left > 0.0
                or e.levitate_left > 0.0
                or e.sleep_left > 0.0
                or e.fear_left > 0.0
                or e.dormant_left > 0.0
                or e.ember_hp_left > 0
                or (
                    e.spec.p1_immobile
                    and not e.revived_once
                    and not (has_carnival_env and t >= carnival_start_t)
                    and t < 45.0
                    and (e.step_idx >= 1 or len(e.route.steps) <= 2)
                )
                or (e.spec.camera_zone_freezes and bool(camera_zone_tiles) and _enemy_tile_rc(e) in camera_zone_tiles)
            ):
                e.charge_time = 0.0
                continue

            # Brief ranged firing halt (stops while launching ranged/grenade volleys)
            if e.firing_halt_left > 0.0:
                e.firing_halt_left = max(0.0, e.firing_halt_left - dt)
                continue

            # Authentic WAIT_FOR_PLAY_TIME & WAIT_FOR_SECONDS route checkpoints
            if e.wait_until_play_time > 0.0:
                if t < e.wait_until_play_time - 1e-6:
                    continue
                e.wait_until_play_time = 0.0
                if e.wait_left <= 0.0 and not e.spec.is_untargetable:
                    e.invisible = False
            if e.wait_left > 0.0:
                e.wait_left = max(0.0, e.wait_left - dt)
                if e.wait_left <= 0.0 and not e.spec.is_untargetable:
                    e.invisible = False
                continue
            if e.hole_timer > 0.0 and not e.hole_awake:
                _hr_h, _hc_h = _enemy_tile_rc(e)
                e.hole_timer = max(0.0, e.hole_timer - dt)
                if e.hole_timer <= 0.0 or (_hr_h, _hc_h) in stealth_reveal_cells:
                    e.hole_awake = True
                    e.hole_timer = 0.0
                else:
                    continue
            if e.land_cd > 0.0:
                e.land_cd = max(0.0, e.land_cd - dt)
            if e.is_landed:
                e.land_wait_left = max(0.0, e.land_wait_left - dt)
                if e.land_wait_left <= 0.0:
                    e.is_landed = False
                    e.land_cd = 60.0
                    e.land_cnt += 1
                else:
                    continue
            elif e.spec.fly_land_wait_sec > 0.0 and e.land_cd <= 0.0 and e.land_cnt < max(1, e.spec.fly_land_max_cnt):
                _fr_l, _fc_l = _enemy_tile_rc(e)
                _near_hl = 0 <= _fr_l < rows and 0 <= _fc_l < cols and grid[_fr_l][_fc_l].height_type == "HIGHLAND" and grid[_fr_l][_fc_l].buildable_type != "NONE"
                _tot_d_l = e.route.cum_dist_from_end[0] if e.route.cum_dist_from_end else 99.0
                _rem_d_l = e.remaining_steps
                if (_tot_d_l - _rem_d_l) >= 0.5 and (_near_hl or (_tot_d_l <= 6.5 and _rem_d_l <= _tot_d_l * 0.55)):
                    e.is_landed = True
                    e.land_wait_left = float(e.spec.fly_land_wait_sec)
                    for _di_av, _dav in enumerate(battle_devices):
                        if _dav.active and _dav.device_id == "trap_265_xdice1" and avalanche_cds[_di_av] <= 0.0:
                            _drav, _dcav = _DIR_VECS_G6[int(_dav.direction) % 4]
                            _fwd_l = (e.row - _dav.row) * _drav + (e.col - _dav.col) * _dcav
                            _perp_l = abs((e.row - _dav.row) * (-_dcav) + (e.col - _dav.col) * _drav)
                            if _fwd_l >= -0.5 and _perp_l <= 1.5:
                                avalanche_gauges[_di_av] += 25.0
                    continue
            if e.spec.mcreep_block_cnt > 0 and e.miner_blockers_cnt >= e.spec.mcreep_block_cnt:
                continue
            if e.spec.enemy_max_ammo > 0 and e.spec.enemy_stop_to_reload and e.ammo_left <= 0:
                continue

            # Fear Core (`enemy_10128_fearpj`): proximity self-destruct on deployed ally or live MinerUnit
            if e.spec.self_destruct_on_attack and e.spec.mcreep_block_cnt > 0 and e.silenced_left <= 0.0 and e.revive_invuln <= 0.0 and not e.invisible:
                _near_al_sd = any(
                    (not _a_sd.is_trap) and _a_sd.skill_invuln_left <= 0.0 and _a_sd.devoured_by_eid < 0
                    and math.hypot(_a_sd.hint.row - e.row, _a_sd.hint.col - e.col) <= 0.95
                    for _a_sd in deployed_allies
                )
                _near_mn_sd = any(
                    _m_sd["alive"] and math.hypot(_m_sd["row"] - e.row, _m_sd["col"] - e.col) <= 0.95
                    for _m_sd in miners_live
                )
                if _near_al_sd or _near_mn_sd:
                    _e_atk_sd, _, _, _, _ = _enemy_eff_stats(e)
                    for _a_sd in deployed_allies:
                        if (not _a_sd.is_trap) and _a_sd.skill_invuln_left <= 0.0 and _a_sd.devoured_by_eid < 0:
                            if math.hypot(_a_sd.hint.row - e.row, _a_sd.hint.col - e.col) <= 1.25:
                                _apply_damage_to_ally(_a_sd, _e_atk_sd, "ARTS", attacker=e, cur_t=t)
                    for _m_sd in miners_live:
                        if _m_sd["alive"] and math.hypot(_m_sd["row"] - e.row, _m_sd["col"] - e.col) <= 1.25:
                            _m_sd["hp"] -= _e_atk_sd
                            if _m_sd["hp"] <= 0.0:
                                _m_sd["alive"] = False
                    e.hp = 0.0
                    continue

            # Tianzhu Beta (`enemy_1399_dhtb`): latches onto a nearby deployed ally instead of flying straight past
            if e.spec.latch_onto_ally:
                _latch_rad = max(1.6, float(e.spec.range_radius))
                if any(
                    (not _a_lt.is_trap) and _a_lt.skill_invuln_left <= 0.0 and _a_lt.devoured_by_eid < 0
                    and math.hypot(_a_lt.hint.row - e.row, _a_lt.hint.col - e.col) <= _latch_rad
                    for _a_lt in deployed_allies
                ):
                    continue

            # Authentic Arknights engine physics: 1.0 moveSpeed = 0.5 tiles/sec (2.0s per tile)
            _e_atk_m, _e_def_m, _e_res_m, _e_bat_m, eff_move_spd = _enemy_eff_stats(e)
            if eff_move_spd <= 1e-6:
                continue
            if e.spec.charge_speed_bonus > 0.0 and e.silenced_left <= 0.0:
                e.charge_time = min(6.0, e.charge_time + dt)
            charge_spd = (
                e.spec.charge_speed_bonus * 0.5 * min(1.0, e.charge_time / 4.0)
                if e.spec.charge_speed_bonus > 0.0
                else 0.0
            )
            # Authentic Sluggish (-80% speed -> 0.20x) vs Slow (exact `slow_pct` e.g. Mudrock S3 -60%, default -45% -> 0.55x) & Ice tile (+50%)
            spd_mult = (
                0.20
                if e.sluggish_left > 0.0
                else (
                    max(0.10, 1.0 - (e.slow_pct if e.slow_pct > 0.0 else 0.45))
                    if e.slow_left > 0.0
                    else 1.0
                )
            )
            erc_spd = _enemy_tile_rc(e)
            if 0 <= erc_spd[0] < rows and 0 <= erc_spd[1] < cols:
                _tk_spd = grid[erc_spd[0]][erc_spd[1]].tile_key
                _tbb_spd = grid[erc_spd[0]][erc_spd[1]].blackboard or {}
                if _tk_spd in ("tile_icestr", "tile_ice", "tile_icetur_lb", "tile_icetur_lt", "tile_icetur_rb", "tile_icetur_rt"):
                    spd_mult *= 1.50
                    if e.route.motion_mode == "WALK" and not e.spec.frozen_immune:
                        e.cold_left = max(e.cold_left, 2.0)
                elif _tk_spd == "tile_quicksand" and e.route.motion_mode == "WALK":
                    _qs_sl = max(0.0, min(0.80, float(_tbb_spd.get("move_speed", 0.7))))
                    spd_mult *= max(0.20, 1.0 - _qs_sl)
                    if e.spec.level_type != "BOSS":
                        _qs_sink = max(5.0, float(_tbb_spd.get("falldown_stack_count", 75.0)) * max(0.05, float(_tbb_spd.get("interval", 0.2))))
                        e.quicksand_sec += dt
                        if e.quicksand_sec >= _qs_sink:
                            e.hp = 0.0
                            e.pit_killed = True
                            continue
                elif _tk_spd == "tile_mire" and e.route.motion_mode == "WALK":
                    spd_mult *= 0.50
                elif _tk_spd == "tile_yinyang_switch" and e.route.motion_mode == "WALK" and e.yin_yang >= 0 and e.last_yy_switch_rc != erc_spd:
                    e.yin_yang = 1 - e.yin_yang
                    e.last_yy_switch_rc = erc_spd
                elif e.quicksand_sec > 0.0:
                    e.quicksand_sec = max(0.0, e.quicksand_sec - dt * 2.0)
            if gravity_dir >= 0 and e.route.motion_mode == "WALK" and e.step_idx < len(e.route.steps) - 1:
                _nxt_g = e.route.steps[e.step_idx + 1]
                if not _nxt_g.teleport_jump:
                    _gdx = _nxt_g.col - e.col
                    _gdy = _nxt_g.row - e.row
                    _gd = math.hypot(_gdx, _gdy)
                    if _gd > 1e-6:
                        _gdr, _gdc = _GRAV_VECS[gravity_dir % 4]
                        _dot = (_gdy * _gdr + _gdx * _gdc) / _gd
                        if _dot > 0.3:
                            spd_mult *= 1.50
                        elif _dot < -0.3:
                            spd_mult *= 0.50
            _ht_mv_on, _ = _active_tide_info()
            if _ht_mv_on and e.spec.motion != "FLY":
                spd_mult *= 0.60
            if has_fountain_dev and erc_spd in fragrance_tiles:
                spd_mult *= 0.80
            if e.spec.motion != "FLY":
                for _sd_m in battle_devices:
                    if _sd_m.device_id == "trap_036_storm" and _sd_m.active and not _sd_m.triggered:
                        if not _is_sandstorm_sheltered(erc_spd[0], erc_spd[1], int(_sd_m.direction) % 4):
                            spd_mult *= 0.60
                        break
            if e.step_idx < len(e.route.steps) - 1:
                _nxt_bw = e.route.steps[e.step_idx + 1]
                _bw_norm = math.hypot(_nxt_bw.row - e.row, _nxt_bw.col - e.col)
                if _bw_norm > 1e-6:
                    for _bw_d in battle_devices:
                        if _bw_d.device_id == "trap_013_blower" and _bw_d.active and not _bw_d.triggered:
                            _bfdr_e, _bfdc_e = _DIR_VECS_G6[int(_bw_d.direction) % 4]
                            _e_fwd = (e.row - _bw_d.row) * _bfdr_e + (e.col - _bw_d.col) * _bfdc_e
                            _e_lat = abs((e.row - _bw_d.row) * _bfdc_e - (e.col - _bw_d.col) * _bfdr_e)
                            if 0.0 <= _e_fwd <= 3.5 and _e_lat <= 0.65:
                                _e_dot = ((_nxt_bw.row - e.row) * _bfdr_e + (_nxt_bw.col - e.col) * _bfdc_e) / _bw_norm
                                if _e_dot > 0.25:
                                    spd_mult *= 1.50
                                elif _e_dot < -0.25:
                                    spd_mult *= 0.50
                                break
            speed = (max(0.08, eff_move_spd * 0.5) + charge_spd) * spd_mult
            move_total = speed * dt
            move_rem = move_total
            while move_rem > 1e-6 and e.step_idx < len(e.route.steps) - 1:
                nxt = e.route.steps[e.step_idx + 1]
                if nxt.teleport_jump:
                    e.col = nxt.col
                    e.row = nxt.row
                    e.step_idx += 1
                    e.wait_left = nxt.wait_sec
                    e.wait_until_play_time = nxt.wait_until_play_time
                    e.invisible = e.spec.is_untargetable or (nxt.wait_sec > 0.0) or (nxt.wait_until_play_time > t)
                    if boom_tr is not None:
                        boom_tr["sx"] = e.col
                        boom_tr["sy"] = e.row
                        boom_tr["ex"] = e.col
                        boom_tr["ey"] = e.row
                    break
                prev_c, prev_r = e.col, e.row
                dx = nxt.col - prev_c
                dy = nxt.row - prev_r
                seg_d = math.hypot(dx, dy)
                if seg_d <= move_rem + 1e-6:
                    cand_c, cand_r = nxt.col, nxt.row
                    reached_nxt = True
                    consumed = seg_d
                else:
                    cand_c = prev_c + (dx / seg_d) * move_rem
                    cand_r = prev_r + (dy / seg_d) * move_rem
                    reached_nxt = False
                    consumed = move_rem

                u_base = ((move_total - move_rem) / move_total) if move_total > 1e-9 else 0.0
                u_span = (consumed / move_total) if move_total > 1e-9 else 0.0
                # Check continuous hitbox blocking BEFORE committing movement past blocker!
                if _try_block_along_segment(e, prev_c, prev_r, cand_c, cand_r, u_base, u_span):
                    move_rem = 0.0
                    break

                e.col = cand_c
                e.row = cand_r
                if e.move_true_dmg_left > 0.0 and e.move_true_dmg_per_tile > 0.0 and e.revive_invuln <= 0.0:
                    _apply_enemy_hp_loss(e, consumed * e.move_true_dmg_per_tile, hits=consumed, is_dot=True)
                move_rem = max(0.0, move_rem - consumed)
                if reached_nxt:
                    e.step_idx += 1
                    if nxt.wait_sec > 0.0 or nxt.wait_until_play_time > t:
                        e.wait_left = nxt.wait_sec
                        e.wait_until_play_time = nxt.wait_until_play_time
                        break

            if boom_tr is not None and boom_tr["ally_hit"] is None:
                boom_tr["ex"] = e.col
                boom_tr["ey"] = e.row

            # Reached route end? Only deduct LP / LEAK if route actually terminates at a defense goal (`tile_end`)!
            if e.step_idx >= len(e.route.steps) - 1 and e.wait_left <= 0.0 and e.wait_until_play_time <= t and e.blocked_by_uid < 0:
                if boom_tr is not None:
                    boom_tr["deferred_end"] = True
                else:
                    _finish_enemy_route_end(e)

        if boom_tracks:
            _resolve_boom_tracks(boom_tracks, _finish_enemy_route_end)

        # 6) Ally attacks & healing (full 71-branch sub-profession traits, CC, shared debuffs & elemental damage!)
        def _apply_ally_cold_to_enemy(en_c: _EnemyUnit, dur: float) -> None:
            if dur <= 0.0 or en_c.spec.frozen_immune:
                return
            if en_c.frozen_left > 0.0:
                return
            eff_d = min(5.0, dur)
            if en_c.cold_left > 0.0:
                en_c.frozen_left = max(en_c.frozen_left, eff_d)
                en_c.cold_left = 0.0
            else:
                en_c.cold_left = max(en_c.cold_left, eff_d)

        for a in deployed_allies:
            if a.is_trap or a.is_bard or a.doll_left > 0.0 or a.devoured_by_eid >= 0:
                continue
            a.atk_cd = max(0.0, a.atk_cd - dt)
            if a.atk_cd > 1e-6:
                continue

            sk_on = (a.skill_left > 0.0) or a.infinite_on or (a.ammo_left > 0)
            # Liberator & Phalanx Caster NEVER attack while skill is inactive!
            if (a.is_liberator or a.is_phalanx) and not sk_on:
                continue
            # Stunned, Frozen, Bound, invulnerability startup (Mudrock S3 sleep), or Flagbearer stops_attacking
            if (
                a.stun_left > 0.0
                or a.frozen_left > 0.0
                or a.bind_left > 0.0
                or a.skill_invuln_left > 0.0
                or (sk_on and a.skill_stops_attacking)
            ):
                continue

            ps_trigger = (
                a.is_power_strike
                and not (a.is_hybrid_heal and a.active_damage_type == "HEAL")
                and a.sp_cost > 0.0
                and a.sp >= a.sp_cost
            )
            evolved_ps = a.skill_evolve_cast_cnt > 0 and a.skill_cast_count >= a.skill_evolve_cast_cnt
            use_active = sk_on or ps_trigger
            cur_cells = (
                a.skill_cells
                if (evolved_ps or (use_active and not a.skill_attacks_use_base_cells))
                else a.base_cells
            )
            eff_active_atk_u = a.second_cast_atk if (a.infinite_on and a.second_cast_atk > 0.0) else a.active_atk
            flat_atk_add = a.kill_stat_stacks * a.on_kill_atk_flat + a.abyssal_bonus_atk_flat
            if flat_atk_add > 0.0:
                atk_scale_live = (eff_active_atk_u / max(1.0, a.base_atk)) if use_active else 1.0
                base_live_atk = (a.base_atk + flat_atk_add) * atk_scale_live
            else:
                base_live_atk = eff_active_atk_u if use_active else a.base_atk
            cur_atk = base_live_atk * a.talent_crit_mult * a.tile_atk_mult
            if has_carnival_env and t >= carnival_start_t:
                _fw_b = sum(
                    0.50 for _fd in battle_devices
                    if _fd.active and (not _fd.triggered) and _fd.device_id == "trap_186_cnvfwks"
                    and math.hypot(a.hint.row - _fd.row, a.hint.col - _fd.col) <= 1.6
                )
                if _fw_b > 0.0:
                    cur_atk *= 1.0 + _fw_b
            # Liberator ramped trait bonus (+200% ATK over 40s, doubled on Mlynar S3 trait_up=2.0!)
            # Note: `a.active_atk` from `combat.py` already represents full-charge (40s) Liberator ATK,
            # so scale proportionally by `cur_mult / full_mult` to avoid double-counting!
            if a.is_liberator and use_active:
                full_lib = 1.0 + 2.0 * a.liberator_skill_trait_mult
                cur_lib = 1.0 + 2.0 * a.liberator_charge * a.liberator_skill_trait_mult
                cur_atk *= cur_lib / full_lib
            # Time-stacking ATK (e.g., Saria T1) + Squad Profession ATK buff (Horn T1 +23% to Defenders!)
            if a.time_stacks > 0 and a.time_stack_atk_pct > 0.0:
                cur_atk *= 1.0 + a.time_stacks * a.time_stack_atk_pct
            if a.profession and prof_atk_bonus.get(a.profession, 0.0) > 0.0:
                cur_atk *= 1.0 + prof_atk_bonus[a.profession]
            if ally_atk_pct_buff.get(a.uid, 0.0) > 0.0:
                cur_atk *= 1.0 + ally_atk_pct_buff[a.uid]
            # AirflowBlower (+/-30% ATK) & Bard Inspiration flat ATK (e.g., Skadi Alter S2!)
            cur_atk *= ally_blower_atk_mult.get(a.uid, 1.0)
            cur_atk += ally_insp_atk_buff.get(a.uid, 0.0)
            # Mlynar T1 (`협객`): 1.13x ATK scale (1.18x when >= cnt enemies in range/nearby)
            if a.talent_atk_scale_base > 1.0:
                _near_cnt_m = sum(
                    1
                    for _em in live_enemies
                    if _em.alive and (not _em.invisible) and _em.revive_invuln <= 0.0
                    and (_enemy_in_ally_cells(_em, a, cur_cells) or math.hypot(_em.row - a.hint.row, _em.col - a.hint.col) <= 2.2)
                )
                cur_atk *= a.talent_atk_scale_crowd if _near_cnt_m >= a.talent_atk_scale_crowd_cnt else a.talent_atk_scale_base
            # Mizuki T2 (`뒤바뀐 마음`): +ATK when any targetable enemy in range has < 50% HP
            if a.talent_low_hp_enemy_atk_pct > 0.0:
                if any(
                    _em2.alive and (not _em2.invisible) and _em2.revive_invuln <= 0.0
                    and _em2.hp < _em2.max_hp * 0.50
                    and _enemy_in_ally_cells(_em2, a, cur_cells)
                    for _em2 in live_enemies
                ):
                    cur_atk *= 1.0 + a.talent_low_hp_enemy_atk_pct
            if a.necrosis_left > 0.0:
                cur_atk *= 0.50  # Necrosis elemental burst: -50% ATK
            for _sd_a in battle_devices:
                if _sd_a.device_id == "trap_036_storm" and _sd_a.active and not _sd_a.triggered:
                    if not _is_sandstorm_sheltered(a.hint.row, a.hint.col, int(_sd_a.direction) % 4):
                        cur_atk *= 0.50
                    break
            if a.audio_buff_mode == 2 and a.audio_buff_left > 0.0:
                cur_atk *= 1.60
            eff_active_bat_u = a.second_cast_bat if (a.infinite_on and a.second_cast_bat > 0.0) else a.active_bat
            cur_bat = eff_active_bat_u if use_active else a.base_bat
            # Dynamic ASPD modifiers: tile + Musha berserk + Reaper on-kill + Horn T2 revive + Cold (-30) + enemy ASPD debuff
            dyn_aspd = a.tile_aspd_bonus
            if a.audio_buff_left > 0.0:
                if a.audio_buff_mode == 1:
                    dyn_aspd += 50.0
                elif a.audio_buff_mode == 2:
                    dyn_aspd -= 10.0
            if runes.mujica_light_env and runes.mujica_ally_aspd_buff != 0.0 and _is_mujica_lit(float(a.hint.row), float(a.hint.col), t):
                dyn_aspd += float(runes.mujica_ally_aspd_buff)
            if a.berserk_max_aspd > 0.0:
                hp_r = max(a.berserk_min_hp_ratio, min(1.0, a.hp / max(1.0, a.max_hp)))
                span = max(0.05, 1.0 - a.berserk_min_hp_ratio)
                dyn_aspd += a.berserk_max_aspd * ((1.0 - hp_r) / span)
            if a.kill_aspd_stacks > 0 and a.on_kill_aspd_step > 0.0:
                dyn_aspd += a.kill_aspd_stacks * a.on_kill_aspd_step
            if a.revived_second_life and a.talent_revive_aspd > 0.0:
                dyn_aspd += a.talent_revive_aspd
            if a.cold_left > 0.0:
                dyn_aspd -= 30.0
            if a.aspd_debuff_left > 0.0 and a.aspd_debuff < 0.0:
                dyn_aspd += a.aspd_debuff
            if black_fog_zones:
                for _zfr, _zfc, _zfrad, _zfaspd in black_fog_zones:
                    if math.hypot(a.hint.row - _zfr, a.hint.col - _zfc) <= _zfrad:
                        dyn_aspd += _zfaspd
                        break
            if abs(dyn_aspd) > 1e-6:
                cur_bat = max(0.20, cur_bat / max(0.20, 1.0 + dyn_aspd / 100.0))

            cur_targets = a.active_targets if use_active else a.base_targets
            cur_dmg_t = a.active_damage_type if use_active else a.damage_type

            # Summon / Mon3tr synergy when owner's skill is active
            if a.is_token and a.owner_uid >= 0:
                owner = allies[a.owner_uid]
                if owner.deployed and (owner.skill_left > 0.0 or owner.infinite_on or owner.ammo_left > 0):
                    if a.is_mon3tr:
                        if owner.hint.loadout.skill_slot == 3:
                            cur_atk *= 2.40
                            cur_dmg_t = "TRUE"
                        elif owner.hint.loadout.skill_slot == 2:
                            cur_atk *= 1.75
                            cur_targets = max(cur_targets, 3)
                        else:
                            cur_atk *= 1.25
                    else:
                        cur_atk *= 1.35

            if a.is_pure_heal or (a.is_hybrid_heal and cur_dmg_t == "HEAL"):
                # Heal most injured healable allies (Wandering Medics also heal elemental buildup; Chain Medics jump 3!)
                inj = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.doll_left <= 0.0
                    and al.devoured_by_eid < 0
                    and (al.hp < al.max_hp or (a.is_wandering_medic and al.elem_gauge > 0.0))
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj:
                    if a.is_kaltsit:
                        inj.sort(key=lambda al: (0 if (al is a or al.is_mon3tr) else 1, al.hp / al.max_hp))
                    elif a.is_wandering_medic:
                        inj.sort(key=lambda al: (min(al.hp / al.max_hp, 1.0 - al.elem_gauge / 1000.0)))
                    else:
                        inj.sort(key=lambda al: al.hp / al.max_hp)
                    h_max_t = max(3, cur_targets) if a.is_chain_medic else cur_targets
                    # Warfarin S1: only fire max-HP% power-strike heal when target HP < 55%!
                    is_hp_ratio_ps = a.is_pure_heal and a.is_power_strike and a.skill_cast_heal_ratio > 0.0
                    heal_ps_fire = ps_trigger and ((not is_hp_ratio_ps) or (inj[0].hp / max(1.0, inj[0].max_hp) < 0.55))
                    for j_idx, tgt in enumerate(inj[:h_max_t]):
                        jump_m = (0.75 ** j_idx) if a.is_chain_medic else 1.0
                        was_hurt = tgt.hp < tgt.max_hp
                        heal_amt = cur_atk * jump_m
                        if heal_ps_fire and is_hp_ratio_ps and (tgt.hp / max(1.0, tgt.max_hp) < 0.55):
                            heal_amt += tgt.max_hp * a.skill_cast_heal_ratio
                        # Lumen S3: cleanse status ailment + 2x heal and consume 1 ammo ONLY when target has status!
                        if a.ammo_only_on_status_heal and a.ammo_left > 0 and (tgt.stun_left > 0.0 or tgt.cold_left > 0.0 or tgt.frozen_left > 0.0):
                            tgt.stun_left = 0.0
                            tgt.cold_left = 0.0
                            tgt.frozen_left = 0.0
                            heal_amt *= 2.0
                            a.ammo_left = max(0, a.ammo_left - 1)
                        tgt.hp = min(tgt.max_hp, tgt.hp + heal_amt)
                        # Eyjafjalla the Hvit Aska T1: stacking 6s HoT + elemental recovery on every heal
                        if a.heal_hot_atk_ratio > 0.0 and a.heal_hot_dur > 0.0:
                            tgt.hot_stacks = min(max(1, a.heal_hot_max_stacks), tgt.hot_stacks + 1)
                            hot_v = cur_atk * a.heal_hot_atk_ratio * tgt.hot_stacks
                            tgt.hot_hps = max(tgt.hot_hps, hot_v)
                            if a.is_wandering_medic:
                                tgt.hot_elem_hps = max(tgt.hot_elem_hps, hot_v)
                            tgt.hot_left = max(tgt.hot_left, a.heal_hot_dur)
                        # Nightingale S2 power-strike barrier on healed targets
                        if (sk_on or heal_ps_fire) and a.heal_barrier_atk_scale > 0.0:
                            bar_add = cur_atk * a.heal_barrier_atk_scale
                            tgt.barrier_hp = max(tgt.barrier_hp, bar_add)
                        # Haruka S2 heal-triggered Arts counter to nearby enemies!
                        if (sk_on or heal_ps_fire) and a.heal_counter_atk_scale > 0.0:
                            hc_cands = [
                                en_h
                                for en_h in live_enemies
                                if en_h.alive
                                and (not en_h.invisible)
                                and en_h.revive_invuln <= 0.0
                                and math.hypot(en_h.col - tgt.hint.col, en_h.row - tgt.hint.row) <= a.heal_counter_radius + 0.10
                            ]
                            hc_cands.sort(key=lambda en_h: en_h.remaining_steps)
                            for en_h in hc_cands[: max(1, a.heal_counter_targets)]:
                                _ha, h_def, h_res, _hb, _hs = _enemy_eff_stats(en_h)
                                h_dmg = _calc_damage(heal_amt * a.heal_counter_atk_scale, "ARTS", h_def, h_res)
                                h_dmg *= 1.0 + en_h.fragile_pct + en_h.arts_fragile_pct
                                _damage_enemy(en_h, h_dmg, "ARTS", attacker_ally=a)
                        if a.is_wandering_medic and tgt.elem_gauge > 0.0:
                            tgt.elem_gauge = max(0.0, tgt.elem_gauge - cur_atk * 0.50)
                        if a.is_therapist:
                            tgt.status_res_left = max(tgt.status_res_left, 4.0)
                        if a.heal_sp_bonus > 0.0 and was_hurt and tgt.sp_cost > 0.0 and tgt.skill_left <= 0.0 and not tgt.infinite_on:
                            tgt.sp = min(tgt.sp_cost, tgt.sp + a.heal_sp_bonus)
                    a.atk_cd = cur_bat
                    if heal_ps_fire:
                        a.sp = max(0.0, a.sp - a.sp_cost) if a.max_charges > 1 else 0.0
                    elif a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                        a.sp = min(a.sp_cost * max(1, a.max_charges), a.sp + 1.0)
                else:
                    _healed_extra = False
                    if miners_live:
                        _mn_cands = [
                            _mn for _mn in miners_live
                            if _mn["alive"] and _mn["hp"] < _mn["max_hp"]
                            and (int(round(_mn["row"])), int(round(_mn["col"]))) in cur_cells
                        ]
                        if _mn_cands:
                            _mn_cands.sort(key=lambda _m: _m["hp"] / max(1.0, _m["max_hp"]))
                            _mn_cands[0]["hp"] = min(_mn_cands[0]["max_hp"], _mn_cands[0]["hp"] + cur_atk)
                            a.atk_cd = cur_bat
                            if a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                                a.sp = min(a.sp_cost * max(1, a.max_charges), a.sp + 1.0)
                            _healed_extra = True
                    if (not _healed_extra) and has_fountain_dev:
                        _fn_cands = [
                            _fd_h for _fd_h in battle_devices
                            if _fd_h.active and not _fd_h.triggered and _fd_h.device_id == "trap_279_pirene"
                            and _fd_h.hp < _fd_h.max_hp and (_fd_h.row, _fd_h.col) in cur_cells
                        ]
                        if _fn_cands:
                            _fn_cands.sort(key=lambda _f: _f.hp / max(1.0, _f.max_hp))
                            _fn_cands[0].hp = min(_fn_cands[0].max_hp, _fn_cands[0].hp + cur_atk)
                            a.atk_cd = cur_bat
                            if a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                                a.sp = min(a.sp_cost * max(1, a.max_charges), a.sp + 1.0)
                continue

            # Find valid enemies inside exact range grid (blocker always hits its own blocked enemies;
            # Fortress Defender switches to melee single-target when blocking!)
            fortress_melee = a.is_fortress and bool(a.blocked_enemy_ids)
            in_range: list[_EnemyUnit] = []
            for e in live_enemies:
                if not e.alive or e.invisible or e.revive_invuln > 0.0 or (e.hp <= 0 and e.spec.boom_aura):
                    continue
                if fortress_melee and e.blocked_by_uid != a.uid:
                    continue
                if a.ground_only and e.spec.motion == "FLY":
                    continue
                if not _enemy_in_ally_cells(e, a, cur_cells):
                    continue
                erc = _enemy_tile_rc(e)
                _eff_stealth = (
                    (e.spec.hole_disguise_sec > 0.0 and not e.hole_awake)
                    or (e.spec.is_stealth and not (has_carnival_env and t >= carnival_start_t and e.spec.carnival_disables_stealth))
                    or (e.spec.stealth_on_creep and _is_active_creep(erc[0], erc[1]))
                    or (
                        e.spec.stealth_on_polluted
                        and 0 <= erc[0] < rows
                        and 0 <= erc[1] < cols
                        and (
                            (erc[0], erc[1]) in polluted_farm_tiles
                            if (runes.farm_pollute_env and polluted_farm_tiles)
                            else grid[erc[0]][erc[1]].tile_key in ("tile_ftplant_road", "tile_ftplant_roadf", "tile_ftplant_wall")
                        )
                    )
                    or (e.spec.stealth_unblockable_in_dark and runes.mujica_light_env and not _is_mujica_lit(e.row, e.col))
                )
                if _eff_stealth and e.blocked_by_uid < 0 and erc not in stealth_reveal_cells:
                    continue
                in_range.append(e)

            if not in_range:
                # Attack destructible stage devices (`trap_043_dupilr` Pillar adjacent in range, `trap_111_wdfarm` Supply in range)
                dev_tgt: _BattleDevice | None = None
                for dev in battle_devices:
                    if not dev.active or dev.triggered or dev.hp <= 0.0:
                        continue
                    if dev.device_id == "trap_043_dupilr":
                        if abs(dev.row - a.hint.row) + abs(dev.col - a.hint.col) == 1 and (dev.row, dev.col) in cur_cells:
                            dev_tgt = dev
                            break
                    elif dev.device_id == "trap_111_wdfarm":
                        if (dev.row, dev.col) in cur_cells:
                            dev_tgt = dev
                            break
                if dev_tgt is not None:
                    hits_dev = a.hit_count if use_active else 1
                    dmg_dev = _calc_damage(cur_atk, cur_dmg_t, dev_tgt.defense, 0.0) * max(1, hits_dev)
                    dev_tgt.hp -= dmg_dev
                    a.atk_cd = cur_bat
                    if a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                        a.sp = min(a.sp_cost * max(1, a.max_charges), a.sp + 1.0)
                    if dev_tgt.hp <= 0.0:
                        dev_tgt.triggered = True
                        dev_tgt.active = False
                        if dev_tgt.device_id == "trap_043_dupilr":
                            cdr = dev_tgt.row - a.hint.row
                            cdc = dev_tgt.col - a.hint.col
                            if abs(cdr) + abs(cdc) != 1:
                                cdr, cdc = ((0, 1), (1, 0), (0, -1), (-1, 0))[dev_tgt.direction % 4]
                            t1_r, t1_c = dev_tgt.row + cdr, dev_tgt.col + cdc
                            t2_r, t2_c = dev_tgt.row + 2 * cdr, dev_tgt.col + 2 * cdc
                            for en_p in live_enemies:
                                if not en_p.alive or en_p.revive_invuln > 0.0:
                                    continue
                                if (
                                    math.hypot(en_p.row - t1_r, en_p.col - t1_c) <= 0.85
                                    or math.hypot(en_p.row - t2_r, en_p.col - t2_c) <= 0.85
                                ):
                                    _damage_enemy(en_p, 4000.0, "TRUE", attacker_ally=a)
                                    if not en_p.spec.stun_immune:
                                        en_p.stun_left = max(en_p.stun_left, 10.0)
                            _reroute_needed_p = False
                            for _tr_p, _tc_p in ((t1_r, t1_c), (t2_r, t2_c)):
                                if 0 <= _tr_p < rows and 0 <= _tc_p < cols:
                                    cell_r = grid[_tr_p][_tc_p]
                                    occ_al = any(
                                        al_c.deployed and (not al_c.is_trap) and al_c.hint.row == _tr_p and al_c.hint.col == _tc_p
                                        for al_c in allies
                                    )
                                    if (
                                        not occ_al
                                        and not cell_r.is_hole
                                        and cell_r.buildable_type != "NONE"
                                        and cell_r.tile_key not in ("tile_start", "tile_end", "tile_wall", "tile_forbidden")
                                        and cell_r.passable_mask != "FLY_ONLY"
                                    ):
                                        battle_devices.append(
                                            _BattleDevice(
                                                device_id="trap_001_crate",
                                                alias=f"rubble@{_tr_p},{_tc_p}",
                                                row=_tr_p,
                                                col=_tc_p,
                                                direction=0,
                                                active=True,
                                            )
                                        )
                                        _reroute_needed_p = True
                            if _reroute_needed_p:
                                _reroute_for_crates()
                        elif dev_tgt.device_id == "trap_111_wdfarm":
                            max_dp = min(max_dp_ceil, max_dp + 5.0)
                            dp = min(max_dp, dp + 5.0)
                    continue
                a.was_engaging = False
                # Mystic Caster stores up to 3 attack charges when idle!
                if a.is_mystic_caster and a.mystic_charges < 3:
                    a.mystic_charges += 1
                    a.atk_cd = cur_bat
                # Hunter Sniper reloads 1 ammo per BAT when idle!
                elif a.is_hunter and a.hunter_ammo < a.hunter_ammo_max:
                    a.hunter_ammo += 1
                    a.atk_cd = cur_bat
                continue

            # Brief first-hit attack frontswing when transitioning from idle -> engaging
            if (not a.was_engaging) and a.frontswing_sec > 0.0:
                a.was_engaging = True
                a.atk_cd = a.frontswing_sec
                continue
            a.was_engaging = True

            # Authentic sub-profession target priority (Deadeye=lowest DEF, Besieger=heaviest mass, standard=closest to goal)
            if a.is_deadeye:
                in_range.sort(
                    key=lambda e: (
                        0 if e.blocked_by_uid == a.uid else 1,
                        -(0 if e.revived_once else int(e.spec.taunt_level)),
                        float(e.spec.defense),
                        e.remaining_steps,
                    )
                )
            elif a.is_besieger:
                in_range.sort(
                    key=lambda e: (
                        0 if e.blocked_by_uid == a.uid else 1,
                        -(0 if e.revived_once else int(e.spec.taunt_level)),
                        -int(e.spec.mass_level),
                        e.remaining_steps,
                    )
                )
            else:
                in_range.sort(
                    key=lambda e: (
                        0 if e.blocked_by_uid == a.uid else 1,
                        0 if (a.air_priority and e.spec.motion == "FLY") else 1,
                        -(0 if e.revived_once else int(e.spec.taunt_level)),
                        e.remaining_steps,
                    )
                )

            hits_n = (a.hit_count + (1 if evolved_ps else 0)) if use_active else (2 if evolved_ps else 1)
            # Mystic Caster unleashes all stored charges on next shot!
            mystic_mult = 1.0
            if a.is_mystic_caster and a.mystic_charges > 0:
                mystic_mult = 1.0 + a.mystic_charges * a.mystic_charge_scale
                a.mystic_charges = 0

            # True spatial splash AoE (Artilleryman / Splash Caster / Flinger / unblocked Fortress / AoE Power-Strike)
            eff_splash_rad = max(a.ally_splash_radius, a.skill_splash_radius if use_active else 0.0)
            if eff_splash_rad > 0.0 and not fortress_melee:
                prim = in_range[0]
                sp_r_a = eff_splash_rad + 0.10
                hit_targets = [
                    e
                    for e in live_enemies
                    if e.alive
                    and (not e.invisible)
                    and e.revive_invuln <= 0.0
                    and (not a.ground_only or e.spec.motion != "FLY")
                    and math.hypot(e.col - prim.col, e.row - prim.row) <= sp_r_a
                ]
                if prim not in hit_targets:
                    hit_targets.insert(0, prim)
            elif a.is_chain_caster:
                hit_targets = in_range[: max(4, cur_targets)]
            else:
                hit_targets = in_range[:cur_targets]

            # Mech-Accord Caster drone lock-on ramp (up to +110% bonus on same target!)
            funnel_mult = 1.0
            if a.is_funnel_caster and hit_targets:
                p_eid = hit_targets[0].eid
                if p_eid == a.funnel_target_eid:
                    a.funnel_ramp_hits = min(7, a.funnel_ramp_hits + 1)
                else:
                    a.funnel_target_eid = p_eid
                    a.funnel_ramp_hits = 1
                funnel_mult = 1.0 + 0.15 * a.funnel_ramp_hits

            # Hunter Sniper consumes 1 loaded bolt for +20% ATK (unloaded deals normal ATK)
            hunter_mult = 1.0
            if a.is_hunter and a.hunter_ammo > 0:
                a.hunter_ammo -= 1
                hunter_mult = 1.20

            # Loopshooter Sniper: boomerang return travel scales BAT shorter against closer targets!
            if a.is_loopshooter and hit_targets:
                d_loop = math.hypot(hit_targets[0].col - a.hint.col, hit_targets[0].row - a.hint.row)
                cur_bat = max(0.35, cur_bat * min(1.15, max(0.72, 0.65 + 0.14 * d_loop)))

            incant_total_dmg = 0.0
            ps_killed_any = False
            for t_idx, tgt in enumerate(hit_targets):
                eff_atk = cur_atk * mystic_mult * funnel_mult * hunter_mult * (a.tile_air_atk_mult if tgt.spec.motion == "FLY" else 1.0)
                if eff_splash_rad > 0.0 and not fortress_melee and t_idx > 0 and use_active and a.skill_splash_scale < 1.0:
                    eff_atk *= a.skill_splash_scale
                if a.is_chain_caster and t_idx > 0:
                    eff_atk *= 0.85 ** t_idx
                # Spreadshooter trait: 150% ATK to enemies directly in front (<= 1.5 tiles), or whole range on Chen Alter S3!
                if a.is_spreadshooter and (
                    (use_active and a.spreadshooter_full_range_skill)
                    or math.hypot(tgt.col - a.hint.col, tgt.row - a.hint.row) <= 1.55
                ):
                    eff_atk *= 1.50
                # Lord ranged basic attack penalty (80% ATK when not blocking target & skill inactive)
                if a.lord_ranged_penalty and not use_active and tgt.blocked_by_uid != a.uid:
                    eff_atk *= 0.80

                # Apply shared enemy DEF/RES shred debuffs on skill hit so ALL allies benefit!
                if use_active and (a.skill_def_shred_flat > 0.0 or a.skill_def_shred_pct > 0.0 or a.skill_res_shred_flat > 0.0 or a.skill_res_shred_pct > 0.0):
                    tgt.def_shred_flat = max(tgt.def_shred_flat, a.skill_def_shred_flat)
                    tgt.def_shred_pct = max(tgt.def_shred_pct, a.skill_def_shred_pct)
                    tgt.res_shred_flat = max(tgt.res_shred_flat, a.skill_res_shred_flat)
                    tgt.res_shred_pct = max(tgt.res_shred_pct, a.skill_res_shred_pct)
                    tgt.shred_left = max(tgt.shred_left, 4.0)

                # Apply Ally-to-Enemy CC BEFORE Fragile check (e.g., Suzuran/Gnosis fragile scales on Sluggish/Cold/Frozen!)
                slug_d = max(a.basic_sluggish_sec, a.skill_sluggish_sec if use_active else 0.0)
                if slug_d > 0.0:
                    tgt.sluggish_left = max(tgt.sluggish_left, slug_d)
                cold_d = max(a.basic_cold_sec, a.skill_cold_sec if use_active else 0.0)
                if cold_d > 0.0:
                    _apply_ally_cold_to_enemy(tgt, cold_d)
                if a.basic_bind_sec > 0.0:
                    tgt.bind_left = max(tgt.bind_left, a.basic_bind_sec)
                if a.first_hit_bind_sec > 0.0 and tgt.eid not in a.first_hit_eids:
                    a.first_hit_eids.add(tgt.eid)
                    tgt.bind_left = max(tgt.bind_left, a.first_hit_bind_sec)
                if use_active and (a.first_hit_atk_mult > 1.0 or a.first_hit_sluggish_sec > 0.0) and tgt.eid not in a.first_hit_eids:
                    a.first_hit_eids.add(tgt.eid)
                    if a.first_hit_atk_mult > 1.0:
                        eff_atk *= a.first_hit_atk_mult
                    if a.first_hit_sluggish_sec > 0.0:
                        tgt.sluggish_left = max(tgt.sluggish_left, a.first_hit_sluggish_sec)
                if use_active:
                    if a.skill_stun_sec > 0.0 and not tgt.spec.stun_immune:
                        # Deterministic expected stun when prob < 1.0 (e.g., 40% * 1.0s -> 0.4s)
                        tgt.stun_left = max(tgt.stun_left, a.skill_stun_sec * a.skill_stun_prob)
                    if a.skill_bind_sec > 0.0:
                        tgt.bind_left = max(tgt.bind_left, a.skill_bind_sec)
                    if a.skill_levitate_sec > 0.0 and not tgt.spec.levitate_immune:
                        tgt.levitate_left = max(tgt.levitate_left, a.skill_levitate_sec)
                    if a.skill_sleep_sec > 0.0 and not tgt.spec.sleep_immune:
                        tgt.sleep_left = max(tgt.sleep_left, a.skill_sleep_sec)
                    if a.skill_fear_sec > 0.0 and not tgt.spec.feared_immune:
                        tgt.fear_left = max(tgt.fear_left, a.skill_fear_sec)
                    if a.skill_enemy_dot_dps > 0.0 and a.skill_enemy_dot_dur > 0.0:
                        sk_key = (a.uid * 2) + 1
                        prev_sd = tgt.dot_sources.get(sk_key)
                        if prev_sd is None:
                            tgt.dot_sources[sk_key] = [a.skill_enemy_dot_dps, a.skill_enemy_dot_dur]
                        else:
                            prev_sd[0] = max(prev_sd[0], a.skill_enemy_dot_dps)
                            prev_sd[1] = max(prev_sd[1], a.skill_enemy_dot_dur)
                        tgt.dot_dps = sum(v[0] for v in tgt.dot_sources.values())
                        tgt.dot_left = max(v[1] for v in tgt.dot_sources.values())
                    if a.skill_fragile_pct > 0.0:
                        tgt.fragile_pct = max(tgt.fragile_pct, a.skill_fragile_pct)
                        tgt.fragile_left = max(tgt.fragile_left, 4.0)
                    if a.skill_death_explode_scale > 0.0:
                        tgt.mark_explode_uid = a.uid
                        tgt.mark_explode_left = 4.0
                        tgt.mark_explode_atk = cur_atk
                        tgt.mark_explode_scale = a.skill_death_explode_scale
                        tgt.mark_explode_radius = a.skill_death_explode_radius
                if a.talent_enemy_dot_dps > 0.0 and a.talent_enemy_dot_dur > 0.0:
                    tal_key = a.uid * 2
                    prev_td = tgt.dot_sources.get(tal_key)
                    if prev_td is None:
                        tgt.dot_sources[tal_key] = [a.talent_enemy_dot_dps, a.talent_enemy_dot_dur]
                    else:
                        prev_td[0] = max(prev_td[0], a.talent_enemy_dot_dps)
                        prev_td[1] = max(prev_td[1], a.talent_enemy_dot_dur)
                    tgt.dot_dps = sum(v[0] for v in tgt.dot_sources.values())
                    tgt.dot_left = max(v[1] for v in tgt.dot_sources.values())
                if a.talent_on_hit_slow_pct > 0.0 and a.talent_on_hit_slow_dur > 0.0:
                    tgt.slow_pct = max(tgt.slow_pct, a.talent_on_hit_slow_pct)
                    tgt.slow_left = max(tgt.slow_left, a.talent_on_hit_slow_dur)

                # Shared Fragile debuff (Suzuran T2 on Sluggish, Gnosis T1 on Cold/Frozen!)
                if a.talent_fragile_pct > 0.0:
                    f_val = a.talent_fragile_pct * (a.skill_fragile_mult if use_active else 1.0)
                    if tgt.frozen_left > 0.0 and a.basic_cold_sec > 0.0:
                        f_val *= 2.0  # Gnosis T1: 2x fragile on Frozen!
                    if tgt.sluggish_left > 0.0 or tgt.cold_left > 0.0 or tgt.frozen_left > 0.0 or a.basic_sluggish_sec <= 0.0:
                        tgt.fragile_pct = max(tgt.fragile_pct, min(1.2, f_val))
                        tgt.fragile_left = max(tgt.fragile_left, max(1.5, slug_d, cold_d))

                # Compute live enemy DEF/RES (already includes shared shred, Frozen -15 RES, Burn -20 RES!) + personal ignore
                _te_atk, base_e_def, base_e_res, _te_bat, _te_spd = _enemy_eff_stats(tgt)
                eff_e_def = max(0.0, (base_e_def - a.talent_def_ignore_flat) * max(0.0, 1.0 - a.talent_def_ignore_pct))
                eff_e_res = min(95.0, max(0.0, (base_e_res - a.talent_res_ignore_flat) * max(0.0, 1.0 - a.talent_res_ignore_pct)))

                per_hit_dmg = _calc_damage(eff_atk, cur_dmg_t, eff_e_def, eff_e_res)
                # Shared Fragile / Arts Fragile amplification (benefits EVERY ally hitting this enemy!)
                frag_m = 1.0 + tgt.fragile_pct + (tgt.arts_fragile_pct if cur_dmg_t == "ARTS" else 0.0)
                per_hit_dmg *= frag_m

                was_alive = tgt.hp > 0.0
                hp_before_hits = tgt.hp
                eff_hits_n = hits_n * cur_targets if (use_active and a.focus_multi_target_on_single and cur_targets >= 2 and len(hit_targets) == 1) else hits_n
                for _hi in range(eff_hits_n):
                    if tgt.hp <= 0.0:
                        break
                    _damage_enemy(tgt, per_hit_dmg, cur_dmg_t, attacker_ally=a, ignore_dodge=(use_active and a.skill_ignore_dodge))
                if use_active and a.skill_bonus_true_atk_scale > 0.0 and tgt.hp > 0.0:
                    _damage_enemy(tgt, eff_atk * a.skill_bonus_true_atk_scale * (1.0 + tgt.fragile_pct), "TRUE", attacker_ally=a, ignore_dodge=a.skill_ignore_dodge)
                if a.is_incantation_medic and cur_dmg_t == "ARTS":
                    incant_total_dmg += max(0.0, hp_before_hits - max(0.0, tgt.hp))

                # Ally Elemental Buildup on hit (Ritualist / Primal Caster / Primal Defender & Guard), honoring enemy ep_resistance!
                if a.ally_ep_per_hit_ratio > 0.0 and a.ally_elem_type and tgt.hp > 0.0:
                    ep_m = a.ally_ep_scale * (a.skill_ep_scale_mult if use_active else 1.0)
                    ep_res_m = max(0.05, 1.0 - float(tgt.spec.ep_resistance) / 100.0)
                    tgt.elem_type_active = a.ally_elem_type
                    tgt.elem_gauge += eff_atk * a.ally_ep_per_hit_ratio * ep_m * ep_res_m
                    ep_thresh = 2000.0 if tgt.spec.level_type == "BOSS" else 1000.0
                    if tgt.elem_gauge >= ep_thresh:
                        tgt.elem_gauge = 0.0
                        if a.ally_elem_type == "NECROSIS":
                            tgt.necrosis_left = max(tgt.necrosis_left, 15.0)
                        elif a.ally_elem_type == "BURN":
                            _apply_enemy_hp_loss(tgt, 7000.0)
                            tgt.burn_res_debuff_left = max(tgt.burn_res_debuff_left, 10.0)

                if a.dp_on_hit > 0.0:
                    dp = min(max_dp, dp + a.dp_on_hit)
                if was_alive and tgt.hp <= 0.0:
                    if a.dp_on_kill > 0.0:
                        dp = min(max_dp, dp + a.dp_on_kill)
                    if a.barrier_on_kill_ratio > 0.0:
                        cap_b = a.max_hp * max(a.barrier_max_ratio, 1.0)
                        a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.barrier_on_kill_ratio)
                    if a.on_kill_aspd_step > 0.0 and a.kill_aspd_stacks < a.on_kill_aspd_max_stacks:
                        a.kill_aspd_stacks += 1
                    if a.on_kill_sp > 0.0 and not sk_on and a.sp_cost > 0.0:
                        a.sp = min(a.sp_cost * max(1, a.max_charges), a.sp + a.on_kill_sp)
                    if a.on_skill_kill_sp > 0.0 and ps_trigger:
                        ps_killed_any = True
                    _award_ally_kill_stacks(a)
                    if a.auto_spawn_spec is not None and a.auto_spawn_spec.trigger == "ON_KILL_IN_RANGE":
                        _spawn_auto_token_for_owner(a, target_rc=_enemy_tile_rc(tgt), cur_t=t)
                if sk_on and a.auto_spawn_spec is not None and a.auto_spawn_spec.trigger == "ON_SKILL_ATTACK":
                    _spawn_auto_token_for_owner(a, target_rc=_enemy_tile_rc(tgt), cur_t=t)
                if a.can_silence and tgt.spec.has_silenceable_ability and not tgt.spec.silence_immune:
                    tgt.silenced_left = max(tgt.silenced_left, 5.0)
                # Authentic Arknights Shift (Push / Pull) on active / Power-Strike skill hits!
                if use_active and a.shift_mode and (not a.shift_on_cast_instant) and (not a.shift_on_deploy) and tgt.hp > 0.0:
                    w_red_hit = 1 if any(
                        al_w.deployed and al_w.shift_global_weightless and (al_w.skill_left > 0.0 or al_w.infinite_on)
                        for al_w in deployed_allies
                    ) else 0
                    _apply_shift_impulse(a, tgt, weight_reduction=w_red_hit, cur_t=t)

            # Wave g9: Mizuki T1/S1 (`talent_low_hp_arts_scale`): bonus Arts hit on lowest-HP targetable enemy in range
            if a.talent_low_hp_arts_scale > 0.0 and hit_targets:
                _mz_cands = [
                    _emz
                    for _emz in live_enemies
                    if _emz.alive
                    and (not _emz.invisible)
                    and _emz.revive_invuln <= 0.0
                    and (not _emz.spec.is_untargetable)
                    and _enemy_in_ally_cells(_emz, a, cur_cells)
                ]
                if _mz_cands:
                    _mz_tgt = min(_mz_cands, key=lambda _x: _x.hp)
                    _ma_a, _ma_d, _ma_res, _ma_b, _ma_s = _enemy_eff_stats(_mz_tgt)
                    _mz_res_eff = min(95.0, max(0.0, (_ma_res - a.talent_res_ignore_flat) * max(0.0, 1.0 - a.talent_res_ignore_pct)))
                    _mz_mult = a.talent_low_hp_arts_scale * (a.skill_low_hp_arts_mult if use_active else 1.0)
                    _mz_dmg = _calc_damage(cur_atk * _mz_mult, "ARTS", 0.0, _mz_res_eff) * (1.0 + _mz_tgt.fragile_pct + _mz_tgt.arts_fragile_pct)
                    _damage_enemy(_mz_tgt, _mz_dmg, "ARTS", attacker_ally=a)

            # Wave g8: Lee S3 (`shift_push_other_in_range`): push all OTHER enemies in skill range away
            if use_active and a.shift_push_other_in_range and a.shift_mode == "PUSH_RADIAL":
                _hit_eids_p = {ht.eid for ht in hit_targets}
                _w_red_o = 1 if any(
                    al_w.deployed and al_w.shift_global_weightless and (al_w.skill_left > 0.0 or al_w.infinite_on)
                    for al_w in deployed_allies
                ) else 0
                for _en_o in live_enemies:
                    if (
                        _en_o.alive
                        and _en_o.eid not in _hit_eids_p
                        and (not _en_o.spec.is_untargetable)
                        and (not _en_o.invisible)
                        and _en_o.revive_invuln <= 0.0
                        and _enemy_in_ally_cells(_en_o, a, a.skill_cells)
                    ):
                        _apply_shift_impulse(a, _en_o, weight_reduction=_w_red_o, cur_t=t)

            # Trait flat lifesteal on attack (Musha +70 HP/attack, Reaper +50 HP per enemy hit up to block_cnt)
            if cur_targets > len(hit_targets) or (a.is_aoe if hasattr(a, "is_aoe") else False):
                for _sd in battle_devices:
                    if _sd.active and (not _sd.triggered) and _sd.device_id == "trap_111_wdfarm" and _sd.hp > 0.0 and (_sd.row, _sd.col) in cur_cells:
                        _hits_sd = a.hit_count if use_active else 1
                        _sd.hp -= _calc_damage(cur_atk, cur_dmg_t, _sd.defense, 0.0) * max(1, _hits_sd)
                        if _sd.hp <= 0.0:
                            _sd.triggered = True
                            _sd.active = False
                            max_dp = min(max_dp_ceil, max_dp + 5.0)
                            dp = min(max_dp, dp + 5.0)
                        break
            if use_active and a.skill_dp_on_hit > 0.0 and hit_targets:
                dp = min(max_dp, dp + a.skill_dp_on_hit)
            if a.lifesteal_flat_per_hit > 0.0 and hit_targets:
                heal_hits = min(len(hit_targets), a.lifesteal_max_targets)
                a.hp = min(a.max_hp, a.hp + a.lifesteal_flat_per_hit * heal_hits)
            if use_active and a.skill_lifesteal_ratio > 0.0 and incant_total_dmg > 0.0:
                a.hp = min(a.max_hp, a.hp + incant_total_dmg * a.skill_lifesteal_ratio)

            if a.is_incantation_medic and incant_total_dmg > 0.0:
                # Incantation Medic (e.g. Reed Alter): heals lowest-HP healable ally in range for 50% of Arts dmg dealt!
                inj_im = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.doll_left <= 0.0
                    and al.hp < al.max_hp
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj_im:
                    inj_im.sort(key=lambda al: al.hp / al.max_hp)
                    inj_im[0].hp = min(inj_im[0].max_hp, inj_im[0].hp + incant_total_dmg * 0.50)
            elif a.is_hybrid_heal:
                # Hybrid damage+heal (e.g., Incantation Medic / Guardian) heals lowest-HP healable ally in range
                inj = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not al.cannot_be_healed_by_allies)
                    and al.doll_left <= 0.0
                    and al.hp < al.max_hp
                    and (al.hint.row, al.hint.col) in cur_cells
                ]
                if inj:
                    inj.sort(key=lambda al: al.hp / al.max_hp)
                    inj[0].hp = min(inj[0].max_hp, inj[0].hp + cur_atk * 0.5)
                    if a.heal_sp_bonus > 0.0 and inj[0].sp_cost > 0.0 and inj[0].skill_left <= 0.0 and not inj[0].infinite_on:
                        inj[0].sp = min(inj[0].sp_cost, inj[0].sp + a.heal_sp_bonus)

            a.atk_cd = cur_bat
            if a.ammo_left > 0:
                a.ammo_left = max(0, a.ammo_left - max(1, a.ammo_per_attack))
                if a.ammo_left <= 0 and a.skill_hp_applied > 0.0:
                    a.max_hp = max(300.0, a.max_hp - a.skill_hp_applied)
                    a.hp = min(a.hp, a.max_hp)
                    a.skill_hp_applied = 0.0
            elif ps_trigger:
                a.sp = max(0.0, a.sp - a.sp_cost) if a.max_charges > 1 else 0.0
                if ps_killed_any and a.on_skill_kill_sp > 0.0 and a.sp_cost > 0.0:
                    a.sp = min(a.sp_cost * max(1, a.max_charges), a.sp + a.on_skill_kill_sp)
                a.has_cast_skill = True
                a.skill_cast_count += 1
                if a.auto_spawn_spec is not None and a.auto_spawn_spec.trigger == "ON_SKILL_CAST":
                    _spawn_auto_token_for_owner(a, target_rc=_enemy_tile_rc(hit_targets[0]) if hit_targets else None, cur_t=t)
                # Power Strike instant self-heal / barrier (e.g., Mudrock S2 heals 30% max HP on every spin!)
                if a.skill_cast_heal_ratio > 0.0:
                    a.hp = min(a.max_hp, a.hp + a.max_hp * a.skill_cast_heal_ratio)
                if a.skill_cast_barrier_ratio > 0.0:
                    cap_b = a.max_hp * max(a.barrier_max_ratio, a.skill_cast_barrier_ratio, 3.0)
                    a.barrier_hp = min(cap_b, a.barrier_hp + a.max_hp * a.skill_cast_barrier_ratio)
            elif a.sp_type == "INCREASE_WHEN_ATTACK" and not sk_on and a.sp_cost > 0.0:
                a.sp = min(a.sp_cost * max(1, a.max_charges), a.sp + 1.0 + a.on_attack_sp)
            elif a.on_attack_sp > 0.0 and not sk_on and a.sp_cost > 0.0:
                a.sp = min(a.sp_cost * max(1, a.max_charges), a.sp + a.on_attack_sp)

        # 7) Process enemy deaths, Phase 2 revives, death explosions (incl. Ice freeze!) & real child splits
        for e in live_enemies:
            if not e.alive or e.hp > 0.0:
                continue
            if e.spec.ember_hits > 0 and not e.revived_once and not e.pit_killed and e.ember_hp_left == 0:
                if e.blocked_by_uid >= 0:
                    blk_u = allies[e.blocked_by_uid]
                    if e.eid in blk_u.blocked_enemy_ids:
                        blk_u.blocked_enemy_ids.remove(e.eid)
                    e.blocked_by_uid = -1
                e.ember_hp_left = int(e.spec.ember_hits)
                e.ember_timer = float(e.spec.ember_duration_sec or 10.0)
                e.hp = 1.0
                continue
            if e.spec.has_phase_revive and not e.revived_once and not e.pit_killed:
                e.revived_once = True
                # Release blocker during invulnerable Phase 2 transition (authentic Arknights)
                if e.blocked_by_uid >= 0:
                    blk_u = allies[e.blocked_by_uid]
                    if e.eid in blk_u.blocked_enemy_ids:
                        blk_u.blocked_enemy_ids.remove(e.eid)
                    e.blocked_by_uid = -1
                rev_dur = max(3.0, float(e.spec.phase_revive_duration or 5.0))
                e.max_hp = max(100.0, float(e.spec.max_hp) * max(0.25, float(e.spec.phase2_hp_ratio or 1.0)))
                e.revive_invuln = rev_dur
                e.revive_invuln_total = rev_dur
                e.hp = max(1.0, e.max_hp * 0.01)
                e.shield_stacks = int(e.spec.enemy_shield_stacks)
                events.append(
                    SimEvent(
                        round(t, 1),
                        "REVIVE",
                        e.spec.name,
                        (int(round(e.col)), int(round(e.row))),
                        f"2페이즈 전환 (무적·부동 {rev_dur:.0f}s)",
                    )
                )
                # Trigger any dynamic branch waves linked to boss Phase 2 transition
                for b_k, b_evs in schedule.branch_spawns.items():
                    if b_k not in triggered_branches:
                        triggered_branches.add(b_k)
                        for b_ev in b_evs:
                            pending_branch_spawns.append((t + b_ev.rel_spawn_time, b_ev))
                continue
            e.alive = False
            if not e.spec.not_count_in_total:
                killed += 1
            if runes.global_kill_dp_gain > 0.0:
                dp = min(max_dp, dp + runes.global_kill_dp_gain)
            # Warfarin T1: enemy death inside attack range grants +SP to self and 1 ally in range
            for al_k in deployed_allies:
                if al_k.kill_in_range_sp > 0.0 and not al_k.is_trap:
                    k_sk_on = (al_k.skill_left > 0.0) or al_k.infinite_on or (al_k.ammo_left > 0)
                    k_cells = al_k.skill_cells if k_sk_on else al_k.base_cells
                    if _enemy_in_ally_cells(e, al_k, k_cells):
                        if al_k.sp_cost > 0.0 and not k_sk_on:
                            al_k.sp = min(al_k.sp_cost * max(1, al_k.max_charges), al_k.sp + al_k.kill_in_range_sp)
                        sp_cands = [
                            ot
                            for ot in deployed_allies
                            if ot.uid != al_k.uid
                            and (not ot.is_trap)
                            and ot.sp_cost > 0.0
                            and ot.skill_left <= 0.0
                            and (not ot.infinite_on)
                            and ot.ammo_left <= 0
                            and ot.sp < ot.sp_cost * max(1, ot.max_charges)
                            and (ot.hint.row, ot.hint.col) in k_cells
                        ]
                        if sp_cands:
                            sp_cands.sort(key=lambda ot: -(ot.sp_cost - ot.sp))
                            tgt_sp = sp_cands[0]
                            tgt_sp.sp = min(tgt_sp.sp_cost * max(1, tgt_sp.max_charges), tgt_sp.sp + al_k.kill_in_range_sp)
            if e.blocked_by_uid >= 0:
                blk_u = allies[e.blocked_by_uid]
                if e.eid in blk_u.blocked_enemy_ids:
                    blk_u.blocked_enemy_ids.remove(e.eid)
                e.blocked_by_uid = -1
            if e.devoured_ally_uid >= 0:
                dev_uid = e.devoured_ally_uid
                e.devoured_ally_uid = -1
                if dev_uid < len(allies) and allies[dev_uid].devoured_by_eid == e.eid:
                    allies[dev_uid].devoured_by_eid = -1
                    _dismiss_unit(
                        allies[dev_uid],
                        enemy_by_eid,
                        voluntary=False,
                        reason="포식자 처치 — 강제 퇴각(재배치 쿨다운 시작)",
                        cur_t=t,
                    )
            if e.spec.level_type == "BOSS":
                events.append(
                    SimEvent(round(t, 1), "BOSS_KILL", e.spec.name, (int(round(e.col)), int(round(e.row))), "보스 처치")
                )
            # Wave g10: Reed Alter S3 marked enemy death Arts AoE explosion (chain-capped at 6 waves)
            if e.mark_explode_scale > 0.0 and e.mark_explode_left > 0.0 and not e.pit_killed:
                _ex_q: list[tuple[float, float, float, float]] = [(e.row, e.col, e.mark_explode_atk * e.mark_explode_scale, e.mark_explode_radius)]
                _ex_done: set[int] = {e.eid}
                for _ex_wave in range(6):
                    if not _ex_q:
                        break
                    _ex_next: list[tuple[float, float, float, float]] = []
                    for _erx, _ecx, _eraw, _erad in _ex_q:
                        for _ex_t in live_enemies:
                            if _ex_t.eid in _ex_done or not _ex_t.alive or _ex_t.hp <= 0.0 or _ex_t.revive_invuln > 0.0 or _ex_t.spec.is_untargetable:
                                continue
                            if math.hypot(_ex_t.row - _erx, _ex_t.col - _ecx) <= _erad:
                                _, _ed_x, _er_x, _, _ = _enemy_eff_stats(_ex_t)
                                _frag_x = 1.0 + _ex_t.fragile_pct + _ex_t.arts_fragile_pct
                                _apply_enemy_hp_loss(_ex_t, _calc_damage(_eraw, "ARTS", _ed_x, _er_x) * _frag_x)
                                _ex_t.mark_explode_left = max(_ex_t.mark_explode_left, 4.0)
                                _ex_t.mark_explode_atk = max(_ex_t.mark_explode_atk, e.mark_explode_atk)
                                _ex_t.mark_explode_scale = max(_ex_t.mark_explode_scale, e.mark_explode_scale)
                                _ex_t.mark_explode_radius = max(_ex_t.mark_explode_radius, e.mark_explode_radius)
                                if _ex_t.hp <= 0.0:
                                    _ex_done.add(_ex_t.eid)
                                    _ex_next.append((_ex_t.row, _ex_t.col, _ex_t.mark_explode_atk * _ex_t.mark_explode_scale, _ex_t.mark_explode_radius))
                    _ex_q = _ex_next
            # Exact death explosion (boom.atk_scale / Originium spider / Ice Originium Slug freeze!) unless silenced
            if e.spec.death_pink_steam and runes.steam_env:
                _pr_ds, _pc_ds = _enemy_tile_rc(e)
                for _dr_ds, _dc_ds in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                    _paint_steam(_pr_ds + _dr_ds, _pc_ds + _dc_ds, 2)
            if e.spec.spreads_creep_on_death and not e.pit_killed:
                _cr_d, _cc_d = _enemy_tile_rc(e)
                if (_cr_d, _cc_d) in _all_creep_tiles:
                    active_creep_tiles.add((_cr_d, _cc_d))
                    cleaned_creep_tiles.discard((_cr_d, _cc_d))
            boom_scale = e.spec.unconditional_boom_scale
            if (boom_scale > 0.0 or e.spec.freeze_on_death_sec > 0.0) and e.silenced_left <= 0.0 and not e.pit_killed:
                b_rad = max(1.0, float(e.spec.death_boom_radius or 1.45)) + 0.1
                for al in deployed_allies:
                    if (not al.is_trap) and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= b_rad:
                        if boom_scale > 0.0:
                            _apply_damage_to_ally(al, e.spec.atk * boom_scale, "ARTS", attacker=e, cur_t=t)
                        if e.spec.freeze_on_death_sec > 0.0:
                            _apply_cold_to_ally(al, float(e.spec.freeze_on_death_sec))

            # Death-split / summon on death: use EXACT `enemy_database.json` child from `spawn_pool` when available!
            _ds_spawn_n = e.death_spawn_cnt_left if e.spec.death_spawn_consume_on_attack else e.spec.death_spawn_count
            if _ds_spawn_n > 0 and not e.is_spawned_child and e.silenced_left <= 0.0 and not e.pit_killed:
                real_child = spawn_pool_runed.get(e.spec.death_spawn_enemy_id) if e.spec.death_spawn_enemy_id else None
                if real_child is not None:
                    child_spec = real_child.model_copy(
                        update={"death_spawn_count": 0, "has_phase_revive": False}
                    )
                else:
                    child_spec = e.spec.model_copy(
                        update={
                            "name": f"{e.spec.name}(분열)",
                            "max_hp": max(200.0, e.spec.max_hp * 0.35),
                            "atk": max(50.0, e.spec.atk * 0.65),
                            "move_speed": min(2.2, e.spec.move_speed * 1.1),
                            "death_spawn_count": 0,
                            "has_phase_revive": False,
                            "block_cost": 1,
                        }
                    )
                for _ci in range(_ds_spawn_n):
                    _spawn_enemy_unit(
                        child_spec,
                        e.route,
                        col=e.col,
                        row=e.row,
                        step_idx=e.step_idx,
                        wave_idx=e.wave_idx,
                        is_child=True,
                        was_detoured=e.was_detoured,
                    )
                    if not child_spec.not_count_in_total:
                        total_enemies += 1

        # 8) Enemy actions: periodic summons, healers, bind/burn/AoE/power skills, and standard attacks
        active_blasts = [(st_t, exp_t, b) for st_t, exp_t, b in active_blasts if exp_t > t]

        # Select victims at impact, even when the last enemy has already died.
        if pending_booms:
            waiting = []
            for due, source, scales, eff_atk in pending_booms:
                if due > t + 1e-6:
                    waiting.append((due, source, scales, eff_atk))
                    continue
                radius = source.spec.death_boom_radius
                color = source.spec.boom_aura.yin_yang
                for ally in deployed_allies:
                    row, col = ally.hint.row, ally.hint.col
                    if ally.hp <= 0 or math.hypot(col - source.col, row - source.row) > radius:
                        continue
                    target = grid[row][col].yin_yang
                    index = 0 if color is None or target is None else (1 if color == target else 2)
                    _apply_damage_to_ally(ally, eff_atk * scales[index], "ARTS", attacker=None, cur_t=t)
                _emit_blast(t, 0.9, source.col, source.row, radius, True, source.spec.name)
            pending_booms = waiting

        for e in live_enemies:
            if (
                not e.alive
                or e.invisible
                or e.revive_invuln > 0.0
                or e.unbalance_left > 0.0
                or e.stun_left > 0.0
                or e.frozen_left > 0.0
                or e.levitate_left > 0.0
                or e.sleep_left > 0.0
                or e.fear_left > 0.0
                or e.dormant_left > 0.0
                or e.ember_hp_left > 0
            ):
                continue

            eff_e_atk, _ed, _er, eff_e_bat, _es = _enemy_eff_stats(e)
            if e.altar_enhanced and e.spec.altar_immune_and_arts:
                e_dmg_t = "ARTS"
            elif "PHYSIC" in e.spec.damage_types and e.spec.aura_dps > 0.0 and not e.spec.deals_arts:
                # Bosses with Physical attacks + True-damage burning aura (e.g., Patriot) attack with PHYSICAL!
                e_dmg_t = "PHYSICAL"
            else:
                e_dmg_t = "TRUE" if e.spec.deals_true_damage else ("ARTS" if e.spec.deals_arts else "PHYSICAL")
            e_ep_type = e.spec.elemental_type if (e.spec.ep_damage_ratio > 0.0 and e.silenced_left <= 0.0) else ""
            e_ep_per_hit = eff_e_atk * float(e.spec.ep_damage_ratio) if e_ep_type else 0.0

            # (8.0) Periodic Summon skill (e.g., SummonSailor, Snack Cart, Drones; capped at 4 casts/enemy)
            if (
                e.spec.summon_enemy_id
                and e.spec.summon_cooldown > 0.0
                and e.summon_casts < 4
                and e.silenced_left <= 0.0
            ):
                e.summon_cd = max(0.0, e.summon_cd - dt)
                if e.summon_cd <= 0.0:
                    child_sp = spawn_pool_runed.get(e.spec.summon_enemy_id)
                    if child_sp is not None:
                        c_clean = child_sp.model_copy(update={"summon_enemy_id": "", "death_spawn_count": 0})
                        for _si in range(max(1, int(e.spec.summon_count))):
                            _spawn_enemy_unit(
                                c_clean,
                                e.route,
                                col=e.col,
                                row=e.row,
                                step_idx=e.step_idx,
                                wave_idx=e.wave_idx,
                                is_child=True,
                                was_detoured=e.was_detoured,
                            )
                            if not c_clean.not_count_in_total:
                                total_enemies += 1
                    e.summon_casts += 1
                    e.summon_cd = float(e.spec.summon_cooldown)

            # (8.1) Enemy Healer (e.g., Medic Drone, Sarkaz Medic, Cathedral Caretaker)
            if e.spec.is_enemy_healer and e.silenced_left <= 0.0:
                e.heal_skill_cd = max(0.0, e.heal_skill_cd - dt)
                if e.heal_skill_cd <= 0.0:
                    h_rad = max(1.8, float(e.spec.heal_radius or e.spec.range_radius or 2.5)) + 0.25
                    hurt_e = [
                        oe
                        for oe in live_enemies
                        if oe.alive
                        and oe.hp < oe.max_hp
                        and math.hypot(oe.col - e.col, oe.row - e.row) <= h_rad
                    ]
                    if hurt_e:
                        hurt_e.sort(key=lambda oe: oe.hp / max(1.0, oe.max_hp))
                        heal_amt = max(50.0, eff_e_atk * max(0.5, float(e.spec.heal_scale)))
                        for h_tgt in hurt_e[: max(1, int(e.spec.heal_targets))]:
                            h_tgt.hp = min(h_tgt.max_hp, h_tgt.hp + heal_amt)
                        e.heal_skill_cd = max(1.0, float(e.spec.heal_cooldown or eff_e_bat))
                        if "HEAL" in e.spec.damage_types and len(e.spec.damage_types) == 1:
                            continue

            if (
                e.spec.apply_way == "NONE"
                and e.spec.aoe_skill_radius <= 0.0
                and e.spec.power_skill_atk_scale <= 0.0
                and e.spec.dot_skill_dps <= 0.0
                and e.spec.bind_duration <= 0.0
            ):
                continue

            # (8.2) Bind / Lasso channeling skill (e.g., Sarkaz Caster / Lasso)
            if e.spec.bind_duration > 0.0 and e.spec.bind_cooldown > 0.0 and e.silenced_left <= 0.0:
                e.bind_cd = max(0.0, e.bind_cd - dt)
                if e.bind_cd <= 0.0:
                    b_rad = max(1.8, float(e.spec.bind_range or e.spec.range_radius or 2.8)) + 0.25
                    b_cands = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and (not _is_ally_untargetable_ranged(al))
                        and al.bind_left <= 0.0
                        and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= b_rad
                    ]
                    if b_cands:
                        b_cands.sort(key=lambda al: (al.taunt + (al.skill_taunt_delta if (al.skill_left > 0.0 or al.infinite_on) else 0), al.deploy_order), reverse=True)
                        bt = b_cands[0]
                        bt.bound_by_eid = e.eid
                        bt.bind_left = float(e.spec.bind_duration)
                        bt.bind_dps = eff_e_atk * max(0.2, float(e.spec.bind_dps_scale or 0.45))
                        e.bind_cd = float(e.spec.bind_cooldown)

            # (8.3) Burning DoT Skill (e.g., Talulah DragonFire)
            if e.spec.dot_skill_dps > 0.0 and e.spec.dot_skill_cooldown > 0.0 and e.silenced_left <= 0.0:
                e.dot_skill_cd = max(0.0, e.dot_skill_cd - dt)
                if e.dot_skill_cd <= 0.0:
                    d_rad = max(2.8, float(e.spec.range_radius or 3.0)) + 0.35
                    d_cands = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and (not _is_ally_untargetable_ranged(al))
                        and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= d_rad
                    ]
                    if d_cands:
                        d_cands.sort(key=lambda al: (al.taunt + (al.skill_taunt_delta if (al.skill_left > 0.0 or al.infinite_on) else 0), al.deploy_order), reverse=True)
                        dt_tgt = d_cands[0]
                        dt_tgt.dot_burn_dps = max(dt_tgt.dot_burn_dps, float(e.spec.dot_skill_dps))
                        dt_tgt.dot_burn_left = max(dt_tgt.dot_burn_left, float(e.spec.dot_skill_duration))
                        dt_tgt.dot_burn_burst = max(dt_tgt.dot_burn_burst, float(e.spec.dot_skill_burst_dmg))
                        # Half-HP accelerates Talulah's cooldown cleanly; full HP uses conservative 1.8x base spacing
                        cd_mult = 1.0 if (e.hp / max(1.0, e.max_hp)) <= 0.5 else 1.8
                        e.dot_skill_cd = float(e.spec.dot_skill_cooldown) * cd_mult

            # (8a) Periodic Boss / Elite AoE Skills (e.g. FrostNova ArcticBlast + ASPD debuff, Talulah DanceFire, W C4)
            if e.spec.aoe_skill_radius > 0.0 and e.spec.aoe_skill_cooldown > 0.0:
                e.aoe_skill_cd = max(0.0, e.aoe_skill_cd - dt)
                if e.aoe_skill_cd <= 0.0:
                    s_rad = e.spec.aoe_skill_radius + 0.25
                    hit_allies = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= s_rad
                    ]
                    if hit_allies:
                        sk_atk = eff_e_atk * e.spec.aoe_skill_atk_scale
                        for al in hit_allies:
                            _apply_damage_to_ally(
                                al,
                                sk_atk,
                                e_dmg_t,
                                attacker=e,
                                cur_t=t,
                                def_ignore_pct=float(e.spec.def_ignore_pct),
                                res_ignore_flat=float(e.spec.res_ignore_flat),
                                ep_buildup=e_ep_per_hit,
                                ep_type=e_ep_type,
                            )
                            if e.spec.skill_aspd_debuff < 0.0 and e.spec.skill_aspd_debuff_dur > 0.0:
                                al.aspd_debuff = min(al.aspd_debuff, float(e.spec.skill_aspd_debuff))
                                al.aspd_debuff_left = max(al.aspd_debuff_left, float(e.spec.skill_aspd_debuff_dur))
                            if e.spec.cold_duration > 0.0 and e.silenced_left <= 0.0:
                                _apply_cold_to_ally(al, float(e.spec.cold_duration))
                        _emit_blast(
                            t,
                            1.0,
                            round(e.col, 2),
                            round(e.row, 2),
                            e.spec.aoe_skill_radius,
                            (e_dmg_t == "ARTS"),
                            e.spec.name,
                        )
                        e.aoe_skill_cd = e.spec.aoe_skill_cooldown
                        e.atk_cd = max(e.atk_cd, 1.0)
                        continue

            # (8a-2) Periodic Power / Spear Attack (e.g. Patriot Phase 2 throwspear, PowerAttack, CrossAttack)
            if e.spec.power_skill_atk_scale > 0.0 and e.spec.power_skill_cooldown > 0.0:
                # Patriot spear only fires in Phase 2 when phase1_def_bonus > 0
                pwr_ready_phase = (not e.spec.has_phase_revive) or e.revived_once or (e.spec.phase1_def_bonus <= 0.0)
                if pwr_ready_phase:
                    e.power_skill_cd = max(0.0, e.power_skill_cd - dt)
                    if e.power_skill_cd <= 0.0:
                        p_tgt: _AllyUnit | None = None
                        if e.spec.power_skill_target_mode == "farthest_ranged":
                            # Patriot Spear Throw: global range, targets FARTHEST high-ground (ranged) unit ONLY (never ground units).
                            highland_cands = [
                                al
                                for al in deployed_allies
                                if (not al.is_trap)
                                and (not _is_ally_untargetable_ranged(al))
                                and 0 <= al.hint.row < rows
                                and 0 <= al.hint.col < cols
                                and (
                                    grid[al.hint.row][al.hint.col].height_type == "HIGHLAND"
                                    or grid[al.hint.row][al.hint.col].buildable_type == "RANGED"
                                )
                            ]
                            if highland_cands:
                                highland_cands.sort(
                                    key=lambda al: (
                                        math.hypot(al.hint.col - e.col, al.hint.row - e.row),
                                        al.deploy_order,
                                    ),
                                    reverse=True,
                                )
                                p_tgt = highland_cands[0]
                        elif e.spec.power_skill_range > 1.0:
                            p_rad = float(e.spec.power_skill_range) + 0.35
                            pcands = [
                                al
                                for al in deployed_allies
                                if (not al.is_trap)
                                and (not _is_ally_untargetable_ranged(al))
                                and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= p_rad
                            ]
                            if pcands:
                                pcands.sort(key=lambda al: (al.taunt + (al.skill_taunt_delta if (al.skill_left > 0.0 or al.infinite_on) else 0), al.deploy_order), reverse=True)
                                p_tgt = pcands[0]
                        elif e.blocked_by_uid >= 0 and allies[e.blocked_by_uid].deployed:
                            p_tgt = allies[e.blocked_by_uid]
                        if p_tgt is not None:
                            if e.spec.power_skill_is_physical:
                                p_dmg_t = "PHYSICAL"
                            elif e.spec.power_skill_is_arts:
                                p_dmg_t = "ARTS"
                            elif e.spec.deals_true_damage:
                                p_dmg_t = "TRUE"
                            else:
                                p_dmg_t = e_dmg_t
                            spear_raw_dmg = eff_e_atk * float(e.spec.power_skill_atk_scale)
                            _apply_damage_to_ally(
                                p_tgt,
                                spear_raw_dmg,
                                p_dmg_t,
                                attacker=e,
                                cur_t=t,
                                def_ignore_pct=float(e.spec.def_ignore_pct),
                                res_ignore_flat=float(e.spec.res_ignore_flat),
                                ep_buildup=e_ep_per_hit,
                                ep_type=e_ep_type,
                            )
                            if e.spec.power_skill_target_mode == "farthest_ranged":
                                events.append(
                                    SimEvent(
                                        round(t, 1),
                                        "SKILL",
                                        e.spec.name,
                                        (p_tgt.hint.col, p_tgt.hint.row),
                                        f"창던지기 → {p_tgt.label} (물리 {int(round(spear_raw_dmg))})",
                                    )
                                )
                                _emit_blast(
                                    t,
                                    0.65,
                                    float(p_tgt.hint.col),
                                    float(p_tgt.hint.row),
                                    0.85,
                                    False,
                                    f"{e.spec.name} 창",
                                )
                            e.power_skill_cd = float(e.spec.power_skill_cooldown)
                            e.atk_cd = max(e.atk_cd, 0.8)
                            continue

            # (8b) Standard attack cycle (blocked -> melee single/multi-hit; unblocked RANGED/ALL or Phase 2 ranged -> ranged + splash AoE)
            if e.spec.enemy_max_ammo > 0 and e.spec.enemy_stop_to_reload and e.ammo_left <= 0:
                continue
            e.atk_cd = max(0.0, e.atk_cd - dt)
            if e.atk_cd > 1e-6:
                continue

            target_allies: list[_AllyUnit] = []
            is_ranged_shot = False
            eff_ranged_rad = (
                float(e.spec.phase2_range_radius)
                if (e.revived_once and e.spec.phase2_range_radius > 0.5)
                else (float(e.spec.range_radius) if e.spec.apply_way in ("RANGED", "ALL") else 0.0)
            )
            eff_multi_cnt = max(
                1,
                int(e.spec.multi_target_count)
                + (int(e.spec.altar_buff_extra_targets) if e.altar_enhanced else 0),
            )
            if e.blocked_by_uid >= 0 and allies[e.blocked_by_uid].deployed:
                # Blocked enemies (including ALL like Skullshatterer) switch to melee single-target!
                target_allies = [allies[e.blocked_by_uid]]
                is_ranged_shot = False
            elif eff_ranged_rad > 0.5:
                r_rad = eff_ranged_rad + 0.15
                cands = [
                    al
                    for al in deployed_allies
                    if (not al.is_trap)
                    and (not _is_ally_untargetable_ranged(al))
                    and math.hypot(al.hint.col - e.col, al.hint.row - e.row) <= r_rad
                ]
                if cands:
                    # Arknights aggro: highest taunt -> most recently deployed! (supports multi-target enemies!)
                    cands.sort(key=lambda al: (al.taunt + (al.skill_taunt_delta if (al.skill_left > 0.0 or al.infinite_on) else 0), al.deploy_order), reverse=True)
                    target_allies = cands[:eff_multi_cnt]
                    is_ranged_shot = True

            if target_allies:
                primary_ally = target_allies[0]
                e_hits = (
                    int(e.spec.phase1_hit_count)
                    if (e.spec.has_phase_revive and (not e.revived_once) and e.spec.phase1_hit_count > 1)
                    else max(1, int(e.spec.hit_count))
                )
                if is_ranged_shot and e.spec.splash_radius > 0.0:
                    # Splash AoE hits primary target AND all allies within splash_radius (camouflage does NOT dodge splash!)
                    sp_r = float(e.spec.splash_radius) + 0.08
                    splash_victims = [
                        al
                        for al in deployed_allies
                        if (not al.is_trap)
                        and math.hypot(al.hint.col - primary_ally.hint.col, al.hint.row - primary_ally.hint.row) <= sp_r
                    ]
                    if primary_ally not in splash_victims:
                        splash_victims.append(primary_ally)
                    for al in splash_victims:
                        for _eh in range(e_hits):
                            _apply_damage_to_ally(
                                al,
                                eff_e_atk,
                                e_dmg_t,
                                attacker=e,
                                cur_t=t,
                                def_ignore_pct=float(e.spec.def_ignore_pct),
                                res_ignore_flat=float(e.spec.res_ignore_flat),
                                ep_buildup=e_ep_per_hit,
                                ep_type=e_ep_type,
                            )
                        if e.spec.splash_def_down_pct > 0.0:
                            al.def_debuff_pct = max(al.def_debuff_pct, e.spec.splash_def_down_pct)
                            al.def_debuff_left = max(al.def_debuff_left, 5.0)
                        if e.spec.def_down_flat > 0.0:
                            al.def_debuff_flat = min(400.0, al.def_debuff_flat + float(e.spec.def_down_flat))
                            al.def_debuff_flat_left = max(al.def_debuff_flat_left, 10.0)
                        if e.spec.cold_duration > 0.0 and e.silenced_left <= 0.0:
                            _apply_cold_to_ally(al, float(e.spec.cold_duration))
                    _emit_blast(
                        t,
                        0.95,
                        float(primary_ally.hint.col),
                        float(primary_ally.hint.row),
                        float(e.spec.splash_radius),
                        (e_dmg_t == "ARTS"),
                        e.spec.name,
                    )
                else:
                    apply_stun = e.spec.stun_on_hit_sec > 0.0 and e.stun_cd <= 0.0 and e.silenced_left <= 0.0
                    for tgt_al in target_allies:
                        for _eh in range(e_hits):
                            _apply_damage_to_ally(
                                tgt_al,
                                eff_e_atk,
                                e_dmg_t,
                                attacker=e,
                                cur_t=t,
                                def_ignore_pct=float(e.spec.def_ignore_pct),
                                res_ignore_flat=float(e.spec.res_ignore_flat),
                                ep_buildup=e_ep_per_hit,
                                ep_type=e_ep_type,
                            )
                        if apply_stun:
                            _apply_stun_to_ally(tgt_al, float(e.spec.stun_on_hit_sec), attacker=e)
                        if e.spec.splash_def_down_pct > 0.0:
                            tgt_al.def_debuff_pct = max(tgt_al.def_debuff_pct, e.spec.splash_def_down_pct)
                            tgt_al.def_debuff_left = max(tgt_al.def_debuff_left, 5.0)
                        if e.spec.def_down_flat > 0.0:
                            tgt_al.def_debuff_flat = min(400.0, tgt_al.def_debuff_flat + float(e.spec.def_down_flat))
                            tgt_al.def_debuff_flat_left = max(tgt_al.def_debuff_flat_left, 10.0)
                        if e.spec.cold_duration > 0.0 and e.silenced_left <= 0.0:
                            _apply_cold_to_ally(tgt_al, float(e.spec.cold_duration), attacker=e)
                    if apply_stun:
                        e.stun_cd = max(4.0, float(e.spec.stun_skill_cooldown or 8.0))

                e.atk_cd = eff_e_bat
                if e.spec.enemy_max_ammo > 0 and e.spec.enemy_stop_to_reload:
                    e.ammo_left = max(0, e.ammo_left - 1)
                    if e.ammo_left <= 0:
                        e.reload_cd = max(1.0, float(e.spec.enemy_reload_interval or 8.0))
                if e.spec.soul_absorb_max == 3 and e.souls_absorbed > 0:
                    _st_sa = e.souls_absorbed
                    e.souls_absorbed = 0
                    _apply_damage_to_ally(primary_ally, eff_e_atk * 0.40 * _st_sa, "ARTS", attacker=e, cur_t=t)
                if e.spec.first_hit_boom_steam and not e.first_hit_boom_done:
                    e.first_hit_boom_done = True
                    _pr_fb, _pc_fb = _enemy_tile_rc(e)
                    for _al_fb in deployed_allies:
                        if _al_fb is not primary_ally and (not _al_fb.is_trap) and abs(_al_fb.hint.row - _pr_fb) <= 1 and abs(_al_fb.hint.col - _pc_fb) <= 1:
                            _apply_damage_to_ally(_al_fb, eff_e_atk, "ARTS", attacker=e, cur_t=t)
                    if runes.steam_env:
                        for _dr_fb, _dc_fb in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                            _paint_steam(_pr_fb + _dr_fb, _pc_fb + _dc_fb, 2)
                if e.spec.death_spawn_consume_on_attack and e.death_spawn_cnt_left > 1:
                    e.death_spawn_cnt_left -= 1
                if e.spec.self_destruct_on_attack and e.silenced_left <= 0.0:
                    sd_r = max(1.25, float(e.spec.death_boom_radius or 1.25)) + 0.08
                    already_hit = set(id(x) for x in target_allies)
                    for sd_al in deployed_allies:
                        if (
                            (not sd_al.is_trap)
                            and (id(sd_al) not in already_hit)
                            and math.hypot(sd_al.hint.col - primary_ally.hint.col, sd_al.hint.row - primary_ally.hint.row) <= sd_r
                        ):
                            _apply_damage_to_ally(
                                sd_al,
                                eff_e_atk,
                                e_dmg_t,
                                attacker=e,
                                cur_t=t,
                                def_ignore_pct=float(e.spec.def_ignore_pct),
                                res_ignore_flat=float(e.spec.res_ignore_flat),
                                ep_buildup=e_ep_per_hit,
                                ep_type=e_ep_type,
                            )
                    if e.blocked_by_uid >= 0:
                        blk_sd = allies[e.blocked_by_uid]
                        if e.eid in blk_sd.blocked_enemy_ids:
                            blk_sd.blocked_enemy_ids.remove(e.eid)
                        e.blocked_by_uid = -1
                    e.hp = 0.0
                    e.alive = False
                    _emit_blast(
                        t,
                        0.9,
                        round(e.col, 2),
                        round(e.row, 2),
                        max(1.25, float(e.spec.death_boom_radius or 1.25)),
                        (e_dmg_t == "ARTS"),
                        e.spec.name,
                    )
                elif is_ranged_shot and e.spec.range_radius <= 4.5:
                    # Authentic Arknights: ranged enemies halt during attack animation (~0.85-1.35s), then advance during remaining cooldown
                    e.firing_halt_left = min(1.35, e.atk_cd * 0.65)

        # 9) Process ally deaths / forced retreats
        for a in deployed_allies:
            if a.is_trap or a.hp > 0.0 or a.devoured_by_eid >= 0:
                continue
            _dismiss_unit(a, enemy_by_eid, voluntary=False, reason="전투 불능", cur_t=t)

        t += dt
        if t >= next_snap_t - 1e-6:
            _record_frame(t)
            next_snap_t += snapshot_interval

        # Stop immediately on mission failure (defense LP depleted)
        if life_points <= 0:
            break

        # Stop early once all scheduled & branch enemies have spawned and all combat enemies have been resolved
        if (
            next_spawn_idx >= scheduled_spawns_count
            and not pending_branch_spawns
            and not pending_booms
            and all((not e.alive) or (e.spec.is_untargetable and e.spec.not_count_in_total) for e in enemies)
        ):
            break

        # Periodic Stalemate Detection (replaces short hard timeout cutoff; catches true deadlocks cleanly)
        if t >= stalemate_next_check_t:
            stalemate_next_check_t += 5.0
            live_now = [
                e for e in enemies
                if e.alive and not (e.spec.is_untargetable and e.spec.not_count_in_total)
            ]
            cur_hp_sum = sum(max(0.0, e.hp) + max(0.0, e.barrier_hp) for e in live_now)
            cur_dist_sum = sum(e.remaining_steps for e in live_now)
            progressed = False
            if (
                killed != stalemate_last_killed
                or next_spawn_idx != stalemate_last_spawn_idx
                or life_points != stalemate_last_lp
                or bool(pending_branch_spawns)
            ):
                progressed = True
                stalemate_min_hp_sum = cur_hp_sum
            elif not live_now:
                progressed = True
                stalemate_min_hp_sum = float("inf")
            elif any(
                e.wait_left > 0.0 or e.wait_until_play_time > t or e.revive_invuln > 0.0
                for e in live_now
            ):
                progressed = True
            else:
                if abs(cur_dist_sum - stalemate_last_dist_sum) > 0.25:
                    progressed = True
                if cur_hp_sum < stalemate_min_hp_sum - max(50.0, stalemate_min_hp_sum * 0.005):
                    progressed = True
                    stalemate_min_hp_sum = cur_hp_sum
            if progressed:
                stalemate_sec = 0.0
                stalemate_last_killed = killed
                stalemate_last_spawn_idx = next_spawn_idx
                stalemate_last_lp = life_points
                stalemate_last_dist_sum = cur_dist_sum
                if stalemate_min_hp_sum == float("inf") and live_now:
                    stalemate_min_hp_sum = cur_hp_sum
            else:
                stalemate_sec += 5.0
                stalemate_last_dist_sum = cur_dist_sum
                if stalemate_sec >= 150.0:
                    stalemate_triggered = True
                    break

    _record_frame(t)
    all_resolved = (
        next_spawn_idx >= scheduled_spawns_count
        and not pending_branch_spawns
        and not pending_booms
        and all((not e.alive) or (e.spec.is_untargetable and e.spec.not_count_in_total) for e in enemies)
    )
    cleared = life_points > 0 and all_resolved
    if not cleared:
        stars = 0
    elif life_points >= max_lp:
        stars = 3
    else:
        stars = 2

    # Concise Korean diagnostic bottleneck summary
    first_leak = next((ev for ev in events if ev.kind == "LEAK"), None)
    first_down = next((ev for ev in events if ev.kind == "ALLY_DOWN"), None)
    ret_txt = f" · 전술퇴각 {retreats}회" if retreats > 0 else ""
    down_note = f" · 전투불능 {ally_deaths}회" if ally_deaths > 0 else ""
    if cleared and stars == 3:
        summary = f"3★ 클리어 추정 ({t:.0f}초 · 처치 {killed}/{total_enemies} · 누수 0{down_note}{ret_txt})"
    elif cleared:
        detail_bits = []
        if leaked > 0 and first_leak:
            detail_bits.append(
                f"LP {life_points}/{max_lp} · 누수 {leaked}체 (최초 {first_leak.time_sec:.0f}초 {first_leak.actor})"
            )
        else:
            detail_bits.append(f"LP {life_points}/{max_lp}")
        if ally_deaths > 0 and first_down:
            detail_bits.append(f"전투불능 {ally_deaths}회 (최초 {first_down.time_sec:.0f}초 {first_down.actor})")
        if retreats > 0:
            detail_bits.append(f"전술퇴각 {retreats}회")
        summary = f"{stars}★ 클리어 추정 ({t:.0f}초 · {' / '.join(detail_bits)})"
    else:
        if life_points <= 0:
            cause = (
                f"방어 목표 HP 0 도달 — {first_leak.time_sec:.0f}초 [{first_leak.actor}] 누수"
                if first_leak
                else "방어 목표 HP 0 도달"
            )
        else:
            cause = "교착 상태 감지 (진행 정지)" if stalemate_triggered else "시간 초과 (잔여 적 미처치)"
        down_txt = f" · {first_down.time_sec:.0f}초 [{first_down.actor}] 전투불능" if first_down else ""
        summary = f"실패 추정 — {cause}{down_txt} (LP {life_points}/{max_lp}, 처치 {killed}/{total_enemies}, 누수 {leaked}{ret_txt})"

    # Compute continuous partial-damage progress on unkilled / leaked enemies (including multi-phase bosses)
    # so evolutionary search & placement optimizer get a smooth gradient as remaining enemy HP drops!
    unkilled_dmg_prog = 0.0
    boss_dmg_prog = 0.0
    for e_end in enemies:
        if e_end.spec.not_count_in_total:
            continue
        is_killed_e = (not e_end.alive) and (not e_end.leaked)
        rem_hp_ratio = 0.0 if is_killed_e else max(0.0, min(1.0, float(e_end.hp) / max(1.0, float(e_end.max_hp))))
        if not is_killed_e:
            if e_end.spec.has_phase_revive:
                # 2-phase enemy: Phase 1 [0.0..0.5], Revive/Phase 2 [0.5..1.0)
                if not e_end.revived_once:
                    unkilled_dmg_prog += 0.5 * (1.0 - rem_hp_ratio)
                elif e_end.revive_invuln > 0.0:
                    unkilled_dmg_prog += 0.5
                else:
                    unkilled_dmg_prog += 0.5 + 0.5 * (1.0 - rem_hp_ratio)
            else:
                unkilled_dmg_prog += 1.0 - rem_hp_ratio
        if e_end.spec.level_type == "BOSS":
            if is_killed_e:
                boss_dmg_prog += 2.0 if e_end.spec.has_phase_revive else 1.0
            elif e_end.spec.has_phase_revive:
                if not e_end.revived_once:
                    boss_dmg_prog += 1.0 - rem_hp_ratio
                elif e_end.revive_invuln > 0.0:
                    boss_dmg_prog += 1.0
                else:
                    boss_dmg_prog += 1.0 + (1.0 - rem_hp_ratio)
            else:
                boss_dmg_prog += 1.0 - rem_hp_ratio

    return BattleSimResult(
        stage_id=stage.stage_id,
        stage_code=stage.code,
        cleared=cleared,
        stars=stars,
        life_points_left=life_points,
        max_life_points=max_lp,
        enemies_killed=killed,
        total_enemies=total_enemies,
        leaked_count=leaked,
        ally_deaths=ally_deaths,
        duration_sec=round(t, 1),
        peak_dp_wait_sec=round(peak_dp_wait, 1),
        events=events,
        bottleneck_summary_kr=summary,
        frames=frames,
        retreats=retreats,
        deploy_order_labels=deploy_order_labels,
        unkilled_damage_progress=round(unkilled_dmg_prog, 4),
        boss_damage_progress=round(boss_dmg_prog, 4),
    )



from src.sim.battle_sim_optimizer import optimize_placements_with_simulator  # noqa: E402, F401
