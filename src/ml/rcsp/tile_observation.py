"""Tile-aware observation and legality adapter for the RCSP tactical policy.

The v1 tokenizer in ``src/ml/rl_train.py`` deliberately creates one dummy tile per unit and
sets ``tile_action_mask = eye(K)``. That is suitable for timing-only PPO but it prevents the
policy from choosing a deployment location. This adapter instead:

* encodes the actual stage grid into the model's 26-d tile tokens;
* encodes real loadout features into the static 24-d unit prefix and maps the native 10-float
  ally observation into the model's *dynamic* 20-d suffix;
* enumerates legal ``(tile, direction)`` candidates with Stonefish's existing placement
  candidate function, exposes legal tile masks, and retains direction-conditioned features;
* pads to fixed model dimensions, so PPO minibatches can mix stages and runtime token counts.

The Rust kernel remains authoritative: ``deploy_at`` validates the selected cell again. The
Python mask is a conservative pre-mask, not a substitute for native legality.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch

from src.ml.active_learner import _classify_unit_role
from src.ml.placement_transformer import (
    ROLE_TO_IDX,
    enumerate_operator_candidates,
    extract_stage_map_context,
)
from src.sim.battle_sim import extract_battle_schedule
from src.sim.danger_zone import compute_stage_danger_map
from src.ml.rl_model import (
    DIR_FEAT_DIM,
    ENEMY_DIM,
    GRID_H,
    GRID_W,
    META_COL_ACTIVE_FRAC,
    META_DIM,
    NUM_DIRS,
    PAIR_TILE_FEAT_DIM,
    TILE_DIM,
    UNIT_DIM,
    UNIT_STATIC_DIM,
)
from src.ml.rl_train import ENEMY_FLAT_DIM, GLOBAL_FLAT_DIM, NUM_ENEMY_SPECS, ALLY_FLAT_DIM

MAX_TILE_TOKENS = GRID_H * GRID_W

_WAVE_FORECAST_CACHE: dict[
    tuple[str, int],
    tuple[dict[int, float], dict[int, float], list[float], list[tuple[float, float, tuple[int, ...]]]],
] = {}


def _build_wave_forecast(
    stage: Any,
    level_json: dict[str, Any],
) -> tuple[dict[int, float], dict[int, float], list[float], list[tuple[float, float, tuple[int, ...]]]]:
    """Compute cached arrival-time, 30s rush urgency, and sorted upcoming-spawn tables."""
    cache_key = (str(getattr(stage, "stage_id", "")), id(level_json))
    cached = _WAVE_FORECAST_CACHE.get(cache_key)
    if cached is not None:
        return cached

    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0
    sched = extract_battle_schedule(stage, level_json)
    first_arrival: dict[int, float] = {}
    rush_30s: dict[int, float] = {}
    upcoming: list[tuple[float, float, tuple[int, ...]]] = []

    for ev in sched.spawns:
        rt = sched.routes.get(ev.route_index)
        if rt is None or not rt.steps:
            continue
        speed = max(0.25, float(getattr(ev.enemy, "move_speed", 0.8) or 0.8))
        level_type = str(getattr(ev.enemy, "level_type", "NORMAL")).upper()
        weight = 2.0 if level_type in ("ELITE", "BOSS") else 1.0
        t_cur = float(ev.spawn_time)
        seen_spawn_cells: set[int] = set()
        seen_rush_cells: set[int] = set()
        opening: list[int] = []

        def _visit(rr_f: float, cc_f: float, t_val: float) -> None:
            ri = int(math.floor(rr_f + 0.5))
            ci = int(math.floor(cc_f + 0.5))
            if not (0 <= ri < rows and 0 <= ci < cols):
                return
            flat = ri * GRID_W + ci
            prev = first_arrival.get(flat)
            if prev is None or t_val < prev:
                first_arrival[flat] = t_val
            if t_val <= 30.0 and flat not in seen_rush_cells:
                seen_rush_cells.add(flat)
                rush_30s[flat] = rush_30s.get(flat, 0.0) + weight
            if flat not in seen_spawn_cells:
                seen_spawn_cells.add(flat)
                if len(opening) < 8:
                    opening.append(flat)

        prev_step = rt.steps[0]
        _visit(prev_step.row, prev_step.col, t_cur)
        t_cur += max(0.0, float(prev_step.wait_sec))
        for step in rt.steps[1:]:
            if getattr(step, "teleport_jump", False):
                prev_step = step
                _visit(step.row, step.col, t_cur)
                t_cur += max(0.0, float(step.wait_sec))
                continue
            dr = float(step.row) - float(prev_step.row)
            dc = float(step.col) - float(prev_step.col)
            dist = math.hypot(dr, dc)
            seg_dt = dist / speed
            n_sub = max(1, int(math.ceil(dist * 2.0)))
            for s_i in range(1, n_sub + 1):
                frac = s_i / n_sub
                _visit(float(prev_step.row) + dr * frac, float(prev_step.col) + dc * frac, t_cur + seg_dt * frac)
            t_cur += seg_dt + max(0.0, float(step.wait_sec))
            prev_step = step

        if opening:
            upcoming.append((float(ev.spawn_time), weight, tuple(opening)))

    upcoming.sort(key=lambda x: x[0])
    spawn_times = [x[0] for x in upcoming]
    result = (first_arrival, rush_30s, spawn_times, upcoming)
    _WAVE_FORECAST_CACHE[cache_key] = result
    return result


@dataclass
class TileAwareTokens:
    """One model-ready state. All tensors have fixed dimensions for PPO collation."""

    meta: torch.Tensor                    # (32,)
    tiles: torch.Tensor                   # (192, 26)
    tile_valid: torch.Tensor              # (192,)
    units: torch.Tensor                   # (max_units, 44)
    unit_valid: torch.Tensor              # (max_units,)
    enemies: torch.Tensor                 # (12, 22)
    enemy_valid: torch.Tensor             # (12,)
    action_mask: torch.Tensor             # (3*max_units+2,)
    tile_action_mask: torch.Tensor        # (max_units, 192)
    direction_action_mask: torch.Tensor   # (max_units, 192, 4)
    pair_feats: torch.Tensor              # (max_units, Nt, 12), episode-static cache
    dir_feats: torch.Tensor               # (max_units, Nt, 4, 9), episode-static cache
    native_units: int                     # current Rust slot count (operators + runtime tokens)
    controllable_units: int               # initial operator slots with known loadouts
    tile_coords: tuple[tuple[int, int], ...] | None = None

    def decode_tile(self, tile_idx: int) -> tuple[int, int]:
        if self.tile_coords is not None:
            return self.tile_coords[int(tile_idx)]
        return divmod(int(tile_idx), GRID_W)

    def obs_dict(self) -> dict[str, torch.Tensor]:
        return {
            "meta": self.meta,
            "tiles": self.tiles,
            "tile_valid": self.tile_valid,
            "units": self.units,
            "unit_valid": self.unit_valid,
            "enemies": self.enemies,
            "enemy_valid": self.enemy_valid,
            "action_mask": self.action_mask,
            "tile_action_mask": self.tile_action_mask,
            "direction_action_mask": self.direction_action_mask,
        }

    def pair_features_for(self, unit_idx: int) -> torch.Tensor:
        return self.pair_feats[unit_idx]

    def direction_features_for(self, unit_idx: int, tile_idx: int) -> torch.Tensor:
        return self.dir_feats[unit_idx, tile_idx]


VALID_TILE_PACKING: tuple[str, ...] = ("fixed192", "valid_grid", "active")


class TileAwareObservationBuilder:
    """Stage-static candidate cache + native-observation-to-token projection."""

    def __init__(
        self,
        stage: Any,
        hints: Sequence[Any],
        *,
        max_units: int = 24,
        level_json: dict[str, Any] | None = None,
        enrich_skill_features: bool = False,
        tile_packing: str = "fixed192",
    ) -> None:
        if max_units <= 0:
            raise ValueError("max_units must be positive")
        if tile_packing not in VALID_TILE_PACKING:
            raise ValueError(f"tile_packing must be one of {VALID_TILE_PACKING}, got {tile_packing!r}")
        self.stage = stage
        self.hints = list(hints)
        self.max_units = int(max_units)
        self.enrich_skill_features = bool(enrich_skill_features)
        self.tile_packing = str(tile_packing)
        self.rows = len(stage.tile_grid)
        self.cols = len(stage.tile_grid[0]) if self.rows else 0
        if self.rows > GRID_H or self.cols > GRID_W:
            raise ValueError(
                f"stage grid {self.rows}x{self.cols} exceeds RL encoder grid {GRID_H}x{GRID_W}"
            )
        if len(self.hints) > self.max_units:
            raise ValueError(f"{len(self.hints)} operator hints exceed max_units={self.max_units}")

        danger_map = compute_stage_danger_map(stage, level_json) if level_json is not None else None
        self.map_ctx = (
            extract_stage_map_context(stage, danger_map=danger_map)
            if danger_map is not None
            else extract_stage_map_context(stage)
        )
        wave_forecast = _build_wave_forecast(stage, level_json) if level_json is not None else None

        # Determine tile token layout:
        #   - "fixed192"   : legacy 12x16 flat indexing (row * GRID_W + col)
        #   - "valid_grid" : exact rows*cols packing (bit-equivalent to fixed192 on masked encoders)
        #   - "active"     : packed tactical + wave-forecast cells only (~40-60 tokens vs 192)
        self._flat_to_idx: list[int] = [-1] * MAX_TILE_TOKENS
        if self.tile_packing == "fixed192":
            self.tile_coords: tuple[tuple[int, int], ...] | None = None
            self.num_tile_tokens = MAX_TILE_TOKENS
            for r in range(self.rows):
                for c in range(self.cols):
                    flat = r * GRID_W + c
                    self._flat_to_idx[flat] = flat
            src_idx = torch.zeros((self.num_tile_tokens,), dtype=torch.long)
            in_bounds = torch.zeros((self.num_tile_tokens,), dtype=torch.bool)
            for r in range(self.rows):
                for c in range(self.cols):
                    flat = r * GRID_W + c
                    src_idx[flat] = r * self.cols + c
                    in_bounds[flat] = True
            self._packed_source_idx = src_idx
            self._packed_in_bounds = in_bounds
        else:
            if self.tile_packing == "valid_grid":
                coords = [(r, c) for r in range(self.rows) for c in range(self.cols)]
            else:
                active_set: set[tuple[int, int]] = set(self.map_ctx.tactical_tiles)
                if wave_forecast is not None:
                    first_arrival_wf, rush_30s_wf, _st_wf, upcoming_wf = wave_forecast
                    for flat in first_arrival_wf:
                        rr, cc = divmod(int(flat), GRID_W)
                        if 0 <= rr < self.rows and 0 <= cc < self.cols:
                            active_set.add((rr, cc))
                    for flat in rush_30s_wf:
                        rr, cc = divmod(int(flat), GRID_W)
                        if 0 <= rr < self.rows and 0 <= cc < self.cols:
                            active_set.add((rr, cc))
                    for _t_sp, _w_sp, cells_sp in upcoming_wf:
                        for flat in cells_sp:
                            rr, cc = divmod(int(flat), GRID_W)
                            if 0 <= rr < self.rows and 0 <= cc < self.cols:
                                active_set.add((rr, cc))
                if not active_set and self.rows > 0 and self.cols > 0:
                    active_set.add((0, 0))
                coords = sorted(active_set)
            self.tile_coords = tuple(coords)
            self.num_tile_tokens = len(self.tile_coords)
            src_idx = torch.zeros((self.num_tile_tokens,), dtype=torch.long)
            for i, (r, c) in enumerate(self.tile_coords):
                self._flat_to_idx[r * GRID_W + c] = i
                src_idx[i] = r * self.cols + c
            self._packed_source_idx = src_idx
            self._packed_in_bounds = torch.ones((self.num_tile_tokens,), dtype=torch.bool)

        nt = self.num_tile_tokens
        self.n_hints = len(self.hints)
        self.tiles_static = torch.zeros((nt, TILE_DIM), dtype=torch.float32)
        self.tile_valid = torch.zeros((nt,), dtype=torch.bool)
        self.base_tile_legal = torch.zeros((self.max_units, nt), dtype=torch.bool)
        self.base_pair_feats = torch.zeros(
            (self.max_units, nt, PAIR_TILE_FEAT_DIM), dtype=torch.float32
        )
        self.base_dir_feats = torch.zeros(
            (self.max_units, nt, NUM_DIRS, DIR_FEAT_DIM), dtype=torch.float32
        )
        self.base_dir_legal = torch.zeros(
            (self.max_units, nt, NUM_DIRS), dtype=torch.bool
        )
        self.unit_static = torch.zeros((self.max_units, UNIT_STATIC_DIM), dtype=torch.float32)
        self.unit_skill_extra = torch.zeros((self.max_units, 4), dtype=torch.float32)  # duration, burst_ratio, targets, cc/arts/sp_type
        self._init_unit_directions = [int(getattr(h, "direction", 0)) % NUM_DIRS for h in self.hints]
        self.unit_directions = list(self._init_unit_directions)
        self._best_base_cells: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
        self._range_cache: dict[tuple[int, int, int, int, bool], tuple[frozenset[tuple[int, int]], tuple[int, ...]]] = {}
        self._is_heal: list[bool] = [False for _ in range(self.n_hints)]
        self._is_ranged: list[bool] = [False for _ in range(self.n_hints)]
        self._spawn_times: list[float] = []
        self._upcoming_spawns: list[tuple[float, float, tuple[int, ...]]] = []
        self.deploy_counts = [0 for _ in range(self.max_units)]
        self.last_deploy_time = [0.0 for _ in range(self.max_units)]
        self.current_time = 0.0
        self._build_map_tokens()
        if wave_forecast is not None:
            first_arrival, rush_30s, spawn_times, upcoming = wave_forecast
            self._spawn_times = spawn_times
            mapped_upcoming: list[tuple[float, float, tuple[int, ...]]] = []
            for st_val, w_val, cells_flat in upcoming:
                packed_cells = tuple(
                    pidx for fl in cells_flat if 0 <= fl < MAX_TILE_TOKENS and (pidx := self._flat_to_idx[fl]) >= 0
                )
                mapped_upcoming.append((st_val, w_val, packed_cells))
            self._upcoming_spawns = mapped_upcoming
            for flat, t_arr in first_arrival.items():
                if 0 <= flat < MAX_TILE_TOKENS:
                    pidx = self._flat_to_idx[flat]
                    if pidx >= 0:
                        self.tiles_static[pidx, 24] = float(math.exp(-max(0.0, t_arr) / 45.0))
            for flat, rush_w in rush_30s.items():
                if 0 <= flat < MAX_TILE_TOKENS:
                    pidx = self._flat_to_idx[flat]
                    if pidx >= 0:
                        self.tiles_static[pidx, 25] = min(1.0, float(rush_w) / 4.0)
        self._build_operator_tokens_and_candidates()

    def reset(self) -> None:
        """Reset episode-dynamic tracking state so a builder can be cached across rollouts."""
        self.unit_directions = list(self._init_unit_directions)
        self.deploy_counts = [0 for _ in range(self.max_units)]
        self.last_deploy_time = [0.0 for _ in range(self.max_units)]
        self.current_time = 0.0

    def snapshot(self) -> tuple[list[int], list[int], list[float], float]:
        """Capture mutable episode-dynamic builder state for deterministic rewind."""
        return (
            list(self.unit_directions),
            list(self.deploy_counts),
            list(self.last_deploy_time),
            float(self.current_time),
        )

    def restore(self, snap: tuple[list[int], list[int], list[float], float]) -> None:
        """Restore mutable episode-dynamic builder state from `snapshot()`."""
        dirs, counts, times, cur_t = snap
        self.unit_directions = list(dirs)
        self.deploy_counts = list(counts)
        self.last_deploy_time = list(times)
        self.current_time = float(cur_t)

    @staticmethod
    def _tile_flat(row: int, col: int) -> int:
        return int(row) * GRID_W + int(col)

    def encode_tile(self, row: int, col: int) -> int | None:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            return None
        idx = self._flat_to_idx[int(row) * GRID_W + int(col)]
        return idx if idx >= 0 else None

    def decode_tile(self, tile_idx: int) -> tuple[int, int]:
        if self.tile_coords is not None:
            return self.tile_coords[int(tile_idx)]
        return divmod(int(tile_idx), GRID_W)

    def _build_map_tokens(self) -> None:
        """Use the repository's actual StageProfile/map features, not a synthetic 10x15 grid."""
        ctx = self.map_ctx
        rows, cols = self.rows, self.cols
        diag = max(1.0, float(np.hypot(rows, cols)))
        coord_iter = (
            ((self._tile_flat(r, c), r, c) for r in range(rows) for c in range(cols))
            if self.tile_coords is None
            else ((i, r, c) for i, (r, c) in enumerate(self.tile_coords))
        )
        for idx, r, c in coord_iter:
            cell = self.stage.tile_grid[r][c]
            buildable = str(getattr(cell, "buildable_type", "NONE"))
            feats = self.tiles_static[idx]
            feats[0] = r / max(1.0, rows - 1.0)
            feats[1] = c / max(1.0, cols - 1.0)
            feats[2] = float(buildable in ("MELEE", "ALL"))
            feats[3] = float(buildable in ("RANGED", "ALL"))
            ground = float(ctx.ground_hits[r, c])
            fly = float(ctx.fly_hits[r, c])
            feats[4] = min(1.0, (ground + fly) / 3.0)
            feats[5] = min(1.0, ground / 3.0)
            feats[6] = min(1.0, fly / 3.0)
            feats[7] = float(ctx.danger_map.threat_at(r, c))
            feats[8] = float(ctx.danger_map.exposure_at(r, c))
            r0, r1 = max(0, r - 1), min(rows, r + 2)
            c0, c1 = max(0, c - 1), min(cols, c + 2)
            local = ctx.danger_map.enemy_threat[r0:r1, c0:c1]
            feats[9] = float(local.mean()) if local.size else 0.0
            exact = ctx.tile_to_idx.get((r, c))
            if exact is not None:
                static = ctx.tile_features[exact]
                feats[10] = float(static[18])
                feats[11] = float(static[19])
                # Same two urgency channels as the existing RL model. The placement map
                # encoder does not expose first-arrival-by-tile, so leave them zero rather
                # than invent timing labels.
            else:
                goals = ctx.goal_cells
                spawns = ctx.spawn_cells
                feats[10] = min(
                    (float(np.hypot(r - gr, c - gc)) / diag for gr, gc in goals),
                    default=1.0,
                )
                feats[11] = min(
                    (float(np.hypot(r - sr, c - sc)) / diag for sr, sc in spawns),
                    default=1.0,
                )
            # Tile feature 12 is a choke indicator. We leave it neutral (0) until the
            # stage parser supplies a verified movement-connectivity mask.
            feats[12] = 0.0
            self.tile_valid[idx] = True

    def _encode_unit_static(self, unit_idx: int, hint: Any) -> None:
        """A documented semantic layout; keep the model's relied-on columns stable.

        The old tokenizer accidentally copied the native 10-float dynamic slice into columns
        0:10 (static features). Here static loadout features occupy 0:24 and native live values
        go into the proper `UNIT_STATIC_DIM + offset` columns in `build()`.
        """
        feat = hint.loadout.features
        role = str(hint.role_tag or _classify_unit_role(hint.loadout))
        role_idx = ROLE_TO_IDX.get(role)
        if role_idx is not None:
            self.unit_static[unit_idx, role_idx] = 1.0
        # Column 7 is reserved for the legacy melee/ground role bit. The policy explicitly
        # consumes column 8 as ranged and columns 15/20/23 below as DP-gen/infinite/refund.
        self.unit_static[unit_idx, 7] = float(feat.get("is_ranged", 0.0) < 0.5)
        self.unit_static[unit_idx, 8] = float(feat.get("is_ranged", 0.0))
        self.unit_static[unit_idx, 9] = float(feat.get("active_is_heal", 0.0))
        self.unit_static[unit_idx, 10] = float(feat.get("high_ground_melee", 0.0))
        self.unit_static[unit_idx, 11] = float(feat.get("cap_shift", 0.0))
        self.unit_static[unit_idx, 12] = float(feat.get("active_block", 0.0) >= 3.0)
        self.unit_static[unit_idx, 13] = float(feat.get("has_combat_summon", 0.0))
        self.unit_static[unit_idx, 14] = min(1.5, float(feat.get("cost", 0.0)) / 40.0)
        self.unit_static[unit_idx, 15] = float(feat.get("cap_dp_gen", 0.0))
        self.unit_static[unit_idx, 16] = min(1.5, float(feat.get("active_block", 0.0)) / 4.0)
        self.unit_static[unit_idx, 17] = min(1.5, float(feat.get("active_range_tiles", 0.0)) / 16.0)
        self.unit_static[unit_idx, 18] = min(1.5, max(0.0, float(feat.get("range_expansion", 0.0)) / 12.0))
        self.unit_static[unit_idx, 19] = min(2.0, float(feat.get("combined_cycle_dps", 0.0)) / 2500.0)
        self.unit_static[unit_idx, 20] = float(feat.get("is_infinite", 0.0))
        self.unit_static[unit_idx, 21] = float(feat.get("is_manual", 0.0))
        self.unit_static[unit_idx, 22] = min(1.5, float(feat.get("sp_cost", 0.0)) / 100.0)
        self.unit_static[unit_idx, 23] = min(1.5, float(feat.get("dp_refund_ratio", 0.0)))
        if self.enrich_skill_features:
            dur = min(2.0, float(feat.get("active_duration_sec", 0.0)) / 40.0)
            inact_dps = max(80.0, float(feat.get("inactive_single_dps", 200.0)))
            act_dps = float(feat.get("active_single_dps", inact_dps))
            burst = min(2.0, (act_dps / inact_dps) / 2.5)
            targets = min(1.5, float(feat.get("max_targets", 1.0)) / 4.0)
            cc_arts_sp = min(
                2.0,
                0.6 * float(feat.get("cap_crowd_control", 0.0))
                + 0.4 * float(feat.get("cap_slow", 0.0))
                + 0.5 * float(feat.get("active_is_arts", 0.0))
                + 0.5 * float(feat.get("is_attack_sp", 0.0) + feat.get("is_defensive_sp", 0.0)),
            )
            self.unit_skill_extra[unit_idx, 0] = dur
            self.unit_skill_extra[unit_idx, 1] = burst
            self.unit_skill_extra[unit_idx, 2] = targets
            self.unit_skill_extra[unit_idx, 3] = cc_arts_sp

    def _build_operator_tokens_and_candidates(self) -> None:
        empty: set[tuple[int, int]] = set()
        sustain_keys = {
            "tile_healing",
            "tile_defup",
            "tile_gazebo",
            "tile_grass",
            "tile_reed",
            "tile_reedw",
            "tile_smog",
        }
        for u, hint in enumerate(self.hints):
            self._encode_unit_static(u, hint)
            phase = int(getattr(hint.loadout.operator, "max_phase", 2))
            role = str(hint.role_tag or _classify_unit_role(hint.loadout))
            is_heal = role == "힐러" or float(hint.loadout.features.get("active_is_heal", 0.0)) >= 0.5
            is_ranged = float(hint.loadout.features.get("is_ranged", 0.0)) >= 0.5
            self._is_heal[u] = is_heal
            self._is_ranged[u] = is_ranged
            candidates, _base_range_id, _skill_label = enumerate_operator_candidates(
                self.map_ctx,
                hint.loadout,
                role,
                phase,
                used_tiles=empty,
                melee_placed=empty,
                ranged_placed=empty,
                melee_engage_tiles=empty,
                all_placed=empty,
            )
            best_score = np.full((self.num_tile_tokens,), -np.inf, dtype=np.float32)
            for candidate in candidates:
                tile_idx = self.encode_tile(candidate.row, candidate.col)
                if tile_idx is None or not (0 <= tile_idx < self.num_tile_tokens):
                    continue
                # An empty range projection means deploy_at would silently retain the template
                # range; do not expose that no-op facing as a policy action.
                if not candidate.base_cells:
                    continue
                self.base_tile_legal[u, tile_idx] = True
                self.base_dir_legal[u, tile_idx, int(candidate.direction) % NUM_DIRS] = True
                score = float(candidate.physics_score)
                if score >= best_score[tile_idx]:
                    best_score[tile_idx] = score
                    self._best_base_cells[(u, tile_idx)] = tuple(candidate.base_cells)
                    act = candidate.action_feats
                    tk = str(getattr(self.stage.tile_grid[candidate.row][candidate.col], "tile_key", ""))
                    # Align columns with TacticalTransformer.pair_gate.bias[:12]:
                    # (st_dng, new_st_dng, st_rt, heal_ally, exposure, ground_rt, live_cov,
                    #  up_cov, dmg_match, anti_air_match, elite_cov, sustain_tile)
                    pf = self.base_pair_feats[u, tile_idx]
                    pf[0] = float(act[4])                                       # st_dng
                    pf[1] = min(2.0, float(act[4]) + float(act[5]))             # new_st_dng
                    pf[2] = min(2.0, float(act[0]) + float(act[2]))             # st_rt
                    pf[3] = 0.0                                                 # heal_ally (dynamic)
                    pf[4] = float(act[6])                                       # exposure
                    pf[5] = float(act[0])                                       # ground_rt
                    pf[6] = 0.0                                                 # live_cov (dynamic)
                    pf[7] = min(2.0, float(act[1]) + float(act[3]))             # up_cov
                    pf[8] = float(np.tanh(score / 10.0))                        # dmg_match (physics prior)
                    pf[9] = float(act[2]) if is_ranged else 0.0                 # anti_air_match
                    pf[10] = 0.0                                                # elite_cov (dynamic)
                    pf[11] = 1.0 if tk in sustain_keys else 0.5                 # sustain_tile
                d = int(candidate.direction) % NUM_DIRS
                dfeat = self.base_dir_feats[u, tile_idx, d]
                dfeat.zero_()
                dfeat[d] = 1.0
                action = candidate.action_feats
                # Direction-specific tactical context, plus a bounded prior. All 4 facings are
                # enumerated for every legal tile by `enumerate_operator_candidates`.
                dfeat[4] = float(action[0])
                dfeat[5] = float(action[2])
                dfeat[6] = float(action[4])
                dfeat[7] = float(action[6])
                dfeat[8] = float(np.tanh(score / 10.0))

    @staticmethod
    def _flat(mask: Sequence[bool], idx: int) -> bool:
        return bool(mask[idx]) if 0 <= idx < len(mask) else False

    def record_deploy(self, unit_idx: int, row: int, col: int, direction: int, time_sec: float) -> None:
        """Remember dynamic fields omitted by the Rust flat observation (facing/deploy count/time)."""
        if not 0 <= unit_idx < self.n_hints:
            return
        self.unit_directions[unit_idx] = int(direction) % NUM_DIRS
        self.deploy_counts[unit_idx] += 1
        self.last_deploy_time[unit_idx] = float(time_sec)
        self.current_time = float(time_sec)

    def build(
        self,
        native_obs: Sequence[float],
        native_mask: Sequence[bool],
        *,
        deploy_ready_mask: Sequence[bool] | None = None,
        legal_deploy_tile_masks: Sequence[Sequence[bool]] | None = None,
        current_time: float | None = None,
    ) -> TileAwareTokens:
        """Project one Rust observation and action mask into the real tile/operator tokens.

        Runtime-created token slots may make native K grow after reset. The model sees the first
        `max_units` slots; any surplus is left to the simulator's automatic token behavior and is
        never exposed as an unconditioned policy action.
        """
        k_native = max(0, (len(native_obs) - GLOBAL_FLAT_DIM - NUM_ENEMY_SPECS * ENEMY_FLAT_DIM) // ALLY_FLAT_DIM)
        k = min(k_native, self.max_units)
        native_obs_t = torch.as_tensor(native_obs, dtype=torch.float32)
        if current_time is not None:
            self.current_time = float(current_time)
        meta = torch.zeros((META_DIM,), dtype=torch.float32)
        meta[:GLOBAL_FLAT_DIM] = native_obs_t[:GLOBAL_FLAT_DIM]
        # Reserve meta 8:12 for static map-size / deployable ratios; the remaining static
        # and dynamic channels are zero until the Rust observation grows beyond its v1 layout.
        meta[8] = self.rows / GRID_H
        meta[9] = self.cols / GRID_W
        meta[10] = min(1.0, len(self.map_ctx.tactical_tiles) / MAX_TILE_TOKENS)
        meta[11] = min(1.0, len(self.hints) / max(1, self.max_units))
        # The actor's retreat head explicitly consumes the live deployment fraction.
        meta[META_COL_ACTIVE_FRAC] = native_obs_t[5] if len(native_obs_t) > 5 else 0.0

        tiles = self.tiles_static.clone()
        if self._spawn_times:
            lo = bisect_right(self._spawn_times, self.current_time)
            hi = bisect_right(self._spawn_times, self.current_time + 15.0)
            for st, w, cells in self._upcoming_spawns[lo:hi]:
                decay = max(0.0, 1.0 - (st - self.current_time) / 15.0)
                inc = 0.25 * w * decay
                for flat in cells:
                    tiles[flat, 15] = min(1.0, float(tiles[flat, 15]) + inc)
        tile_action_mask = self.base_tile_legal.clone()
        direction_action_mask = self.base_dir_legal
        units = torch.zeros((self.max_units, UNIT_DIM), dtype=torch.float32)
        unit_valid = torch.zeros((self.max_units,), dtype=torch.bool)
        enemies = torch.zeros((NUM_ENEMY_SPECS, ENEMY_DIM), dtype=torch.float32)
        enemy_valid = torch.zeros((NUM_ENEMY_SPECS,), dtype=torch.bool)

        ally_start = GLOBAL_FLAT_DIM
        for u in range(k):
            start = ally_start + u * ALLY_FLAT_DIM
            chunk = native_obs_t[start : start + ALLY_FLAT_DIM]
            unit_valid[u] = True
            if u < self.n_hints:
                units[u, :UNIT_STATIC_DIM] = self.unit_static[u]
            # Native dynamic fields: deployed, hp, sp, skill-active, cooldown, cost,
            # blocked count, normalized row, normalized col, ready-to-deploy.
            if len(chunk) >= ALLY_FLAT_DIM:
                dyn = UNIT_STATIC_DIM
                is_dep = float(chunk[0]) > 0.5
                if deploy_ready_mask is not None and u < len(deploy_ready_mask):
                    ready_val = float(bool(deploy_ready_mask[u]))
                else:
                    ready_val = float(chunk[9])
                units[u, dyn + 0] = ready_val                   # tile-independent ready
                units[u, dyn + 1] = chunk[0]                    # deployed
                units[u, dyn + 2] = chunk[4]                    # redeploy cooldown fraction
                units[u, dyn + 3] = chunk[3]                    # skill active
                units[u, dyn + 6] = chunk[1]                    # HP ratio
                units[u, dyn + 9] = chunk[2]                    # SP fraction / readiness proxy
                units[u, dyn + 5] = chunk[5]                    # current deploy cost / 40
                if self.enrich_skill_features and u < self.n_hints:
                    units[u, dyn + 4] = self.unit_skill_extra[u, 0]
                    units[u, dyn + 8] = self.unit_skill_extra[u, 1]
                    units[u, dyn + 10] = self.unit_skill_extra[u, 2]
                    units[u, dyn + 11] = self.unit_skill_extra[u, 3]
                if is_dep:
                    row_i = int(round(float(chunk[7]) * self.rows))
                    col_i = int(round(float(chunk[8]) * self.cols))
                    row_i = max(0, min(self.rows - 1, row_i))
                    col_i = max(0, min(self.cols - 1, col_i))
                    units[u, dyn + 15] = row_i / max(1.0, self.rows - 1.0)
                    units[u, dyn + 16] = col_i / max(1.0, self.cols - 1.0)
                else:
                    units[u, dyn + 15] = 0.0
                    units[u, dyn + 16] = 0.0
                if u < self.n_hints:
                    units[u, dyn + 17] = self.unit_directions[u] / 3.0
                    units[u, dyn + 18] = min(1.0, self.deploy_counts[u] / 3.0)
                    units[u, dyn + 19] = (
                        min(1.0, max(0.0, self.current_time - self.last_deploy_time[u]) / 180.0)
                        if is_dep
                        else 0.0
                    )

        enemy_start = ally_start + ALLY_FLAT_DIM * k_native
        for e in range(NUM_ENEMY_SPECS):
            start = enemy_start + e * ENEMY_FLAT_DIM
            chunk = native_obs_t[start : start + ENEMY_FLAT_DIM]
            if len(chunk) < ENEMY_FLAT_DIM:
                break
            enemies[e, :ENEMY_FLAT_DIM] = chunk
            enemy_valid[e] = bool(chunk[0] > 0.5)

        # Live tile suffix (legacy model contract): 13=occupied, 14=live enemy, 15=upcoming
        # enemy (not present in the flat native obs), 16=ally occupancy, 17=damage coverage,
        # 18=healing coverage. Columns 19:24 and early-arrival 24:26 stay neutral until Rust
        # exports those channels. Also update per-operator in-range features. Native coordinates
        # divide by stage.rows/stage.cols (not extent - 1).
        from src.sim.native_rl_env import range_cells_for

        deployed: list[tuple[int, int, int, float]] = []
        for u in range(k):
            start = ally_start + u * ALLY_FLAT_DIM
            if native_obs_t[start] <= 0.5:
                continue
            row = int(round(float(native_obs_t[start + 7]) * self.rows))
            col = int(round(float(native_obs_t[start + 8]) * self.cols))
            hp_ratio = float(native_obs_t[start + 1])
            if 0 <= row < self.rows and 0 <= col < self.cols:
                deployed.append((u, row, col, hp_ratio))
                pidx = self._flat_to_idx[row * GRID_W + col]
                if pidx >= 0:
                    tiles[pidx, 13] = 1.0
                    tiles[pidx, 16] = min(1.0, float(tiles[pidx, 16]) + 0.5)
                    tile_action_mask[: self.n_hints, pidx] = False

        enemies_live: list[tuple[int, int, float]] = []
        for e in range(NUM_ENEMY_SPECS):
            if not enemy_valid[e]:
                continue
            er = int(round(float(enemies[e, 3]) * self.rows))
            ec = int(round(float(enemies[e, 4]) * self.cols))
            hp_ratio = float(enemies[e, 1])
            if 0 <= er < self.rows and 0 <= ec < self.cols:
                enemies_live.append((er, ec, hp_ratio))
                pidx = self._flat_to_idx[er * GRID_W + ec]
                if pidx >= 0:
                    tiles[pidx, 14] = min(1.0, float(tiles[pidx, 14]) + 0.25)

        for uid, row, col, _hp in deployed:
            if uid >= self.n_hints:
                continue
            hint = self.hints[uid]
            sk_active = bool(native_obs_t[ally_start + uid * ALLY_FLAT_DIM + 3] > 0.5)
            rc_key = (uid, row, col, self.unit_directions[uid], sk_active)
            cached_rng = self._range_cache.get(rc_key)
            if cached_rng is None:
                base_cells, skill_cells = range_cells_for(
                    self.stage, hint.loadout, row, col, self.unit_directions[uid]
                )
                active_set = frozenset(skill_cells if sk_active else base_cells) | frozenset(base_cells)
                packed_cov = tuple(
                    pidx
                    for rr, cc in active_set
                    if 0 <= rr < self.rows and 0 <= cc < self.cols and (pidx := self._flat_to_idx[rr * GRID_W + cc]) >= 0
                )
                cached_rng = (active_set, packed_cov)
                self._range_cache[rc_key] = cached_rng
            active_cells, packed_cov = cached_rng
            cov_col = 18 if self._is_heal[uid] else 17
            for pidx in packed_cov:
                tiles[pidx, cov_col] = min(1.0, float(tiles[pidx, cov_col]) + 0.25)

            # The Rust observation omits exact in-range counts, but map geometry + current enemy
            # and ally positions are enough for coarse policy features.
            if len(units[uid]) > UNIT_STATIC_DIM + 14:
                in_range = [(er, ec, hp) for er, ec, hp in enemies_live if (er, ec) in active_cells]
                injured = [
                    (other_row, other_col, other_hp)
                    for other_uid, other_row, other_col, other_hp in deployed
                    if other_uid != uid and other_hp < 0.95 and (other_row, other_col) in active_cells
                ]
                units[uid, UNIT_STATIC_DIM + 12] = min(1.0, len(in_range) / 4.0)
                units[uid, UNIT_STATIC_DIM + 13] = min(1.0, sum(hp for _, _, hp in in_range) / 4.0)
                units[uid, UNIT_STATIC_DIM + 14] = min(1.0, len(injured) / 4.0)

        action_mask = torch.zeros((3 * self.max_units + 2,), dtype=torch.bool)
        grid_cells = self.rows * self.cols
        for u in range(min(k, self.n_hints)):
            if legal_deploy_tile_masks is not None and u < len(legal_deploy_tile_masks):
                legal = legal_deploy_tile_masks[u]
                legal_t = torch.as_tensor(legal, dtype=torch.bool)
                if int(legal_t.numel()) >= grid_cells:
                    native_tiles = legal_t[self._packed_source_idx] & self._packed_in_bounds
                else:
                    native_tiles = torch.zeros((self.num_tile_tokens,), dtype=torch.bool)
                    for r in range(self.rows):
                        for c in range(self.cols):
                            source_idx = r * self.cols + c
                            if source_idx < len(legal) and bool(legal[source_idx]):
                                pidx = self._flat_to_idx[r * GRID_W + c]
                                if pidx >= 0:
                                    native_tiles[pidx] = True
                tile_action_mask[u] &= native_tiles
            else:
                native_deploy = (
                    bool(deploy_ready_mask[u])
                    if deploy_ready_mask is not None and u < len(deploy_ready_mask)
                    else self._flat(native_mask, 1 + u)
                )
                tile_action_mask[u] &= bool(native_deploy)
            native_skill = self._flat(native_mask, 1 + k_native + u)
            native_retreat = self._flat(native_mask, 1 + 2 * k_native + u)
            action_mask[u] = bool(tile_action_mask[u].any())
            action_mask[self.max_units + u] = native_skill
            action_mask[2 * self.max_units + u] = native_retreat
        action_mask[3 * self.max_units] = True       # WAIT always valid
        # HOLD is intentionally disabled in the first tile-aware slice. The existing head's
        # always-valid HOLD alias let an untrained policy terminate immediately; add it back only
        # after a progress-aware stopping mask is implemented.

        # Dynamic pair features (cols 3=heal_ally, 6=live_cov, 10=elite_cov) for deploy-ready units.
        pair_feats = self.base_pair_feats.clone()
        if deployed or enemies_live:
            ally_by_rc: dict[tuple[int, int], tuple[float, bool]] = {}
            melee_engage: set[tuple[int, int]] = set()
            for uid_d, dr, dc, dhp in deployed:
                is_melee_d = (not self._is_ranged[uid_d]) if uid_d < self.n_hints else False
                ally_by_rc[(dr, dc)] = (dhp, is_melee_d)
                if is_melee_d:
                    up_set = self.map_ctx.upstream_of_tile.get((dr, dc))
                    if up_set:
                        melee_engage.update(up_set)
                    else:
                        melee_engage.add((dr, dc))
            enemy_counts: dict[tuple[int, int], int] = {}
            elite_counts: dict[tuple[int, int], int] = {}
            for e_i in range(NUM_ENEMY_SPECS):
                if not enemy_valid[e_i]:
                    continue
                er = int(round(float(enemies[e_i, 3]) * self.rows))
                ec = int(round(float(enemies[e_i, 4]) * self.cols))
                if 0 <= er < self.rows and 0 <= ec < self.cols:
                    rc_e = (er, ec)
                    enemy_counts[rc_e] = enemy_counts.get(rc_e, 0) + 1
                    is_boss_e = float(enemies[e_i, 5]) > 0.5
                    hp_e = float(enemies[e_i, 1])
                    if is_boss_e or hp_e >= 0.7:
                        elite_counts[rc_e] = elite_counts.get(rc_e, 0) + (2 if is_boss_e else 1)

            for u in range(min(k, self.n_hints)):
                if not bool(action_mask[u]):
                    continue
                is_heal_u = self._is_heal[u]
                is_ranged_u = self._is_ranged[u]
                legal_idxs = tile_action_mask[u].nonzero(as_tuple=False).flatten().tolist()
                for t_idx in legal_idxs:
                    cells = self._best_base_cells.get((u, int(t_idx)))
                    if not cells:
                        continue
                    if is_heal_u and ally_by_rc:
                        h_score = 0.0
                        for rc_c in cells:
                            info = ally_by_rc.get(rc_c)
                            if info is not None:
                                dhp, is_m = info
                                h_score += max(0.0, 1.6 - dhp) * (1.5 if is_m else 1.0)
                        pair_feats[u, t_idx, 3] = min(2.0, h_score / 2.5)
                    if enemy_counts:
                        n_live = sum(enemy_counts.get(rc_c, 0) for rc_c in cells)
                        if n_live > 0:
                            pair_feats[u, t_idx, 6] = min(2.0, n_live / 3.0)
                    if is_ranged_u and melee_engage:
                        n_eng = sum(1 for rc_c in cells if rc_c in melee_engage)
                        if n_eng > 0:
                            pair_feats[u, t_idx, 10] = min(2.0, n_eng / 2.0)
                    elif (not is_ranged_u) and elite_counts:
                        n_el = sum(elite_counts.get(rc_c, 0) for rc_c in cells)
                        if n_el > 0:
                            pair_feats[u, t_idx, 10] = min(2.0, n_el / 2.0)

        # Discrete state does not expose dynamic enemy-in-range/healer coverage or exact first-arrival
        # forecasts yet; preserve static role/route/threat features and provide explicit zero feature
        # slots rather than misplacing the 10-float obs vector in the static prefix.
        return TileAwareTokens(
            meta=meta,
            tiles=tiles,
            tile_valid=self.tile_valid.clone(),
            units=units,
            unit_valid=unit_valid,
            enemies=enemies,
            enemy_valid=enemy_valid,
            action_mask=action_mask,
            tile_action_mask=tile_action_mask,
            direction_action_mask=direction_action_mask,
            pair_feats=pair_feats,
            dir_feats=self.base_dir_feats,
            native_units=k_native,
            controllable_units=min(k, self.n_hints),
            tile_coords=self.tile_coords,
        )


def dispatch_tile_aware_action(
    env: Any,
    action_id: int,
    tile_idx: int,
    direction: int,
    *,
    policy_units: int,
    native_units: int,
    event_mode: bool,
    max_ticks: int,
    event_mask: int,
    dt: float,
    tile_coords: Sequence[tuple[int, int]] | None = None,
) -> tuple[list[float], float, bool, list[bool], float, bool]:
    """Execute one sampled model action, returning (obs, reward, done, mask, Δt_sec, valid).

    `policy_units` is the padded model slot count; `native_units` is the live Rust slot count.
    Runtime-generated tokens are never exposed as controllable candidates until they have a
    known loadout/range description.
    """
    raw = getattr(env, "raw", env)
    before = float(raw.current_time())
    valid = True
    if action_id < policy_units:
        uid = int(action_id)
        loadouts = getattr(env, "loadouts", None)
        if loadouts is None or uid >= native_units or uid >= len(loadouts):
            raise ValueError(f"DEPLOY selected unmapped slot {uid} (native={native_units})")
        coords = tile_coords
        if coords is None:
            b_ref = getattr(env, "tile_observation_builder", None)
            coords = getattr(b_ref, "tile_coords", None)
        if coords is not None:
            if not (0 <= int(tile_idx) < len(coords)):
                raise ValueError(f"packed tile index {tile_idx} outside 0..{len(coords)}")
            row, col = coords[int(tile_idx)]
        else:
            row, col = divmod(int(tile_idx), GRID_W)
        if not (0 <= row < getattr(env, "stage").tiles.rows and 0 <= col < getattr(env, "stage").tiles.cols):
            raise ValueError(f"tile index {tile_idx} decodes outside the stage grid")
        if event_mode:
            call = env.step_deploy_until(
                uid,
                row,
                col,
                int(direction) % NUM_DIRS,
                max_ticks=max_ticks,
                event_mask=event_mask,
            )
        else:
            call = env.step_deploy(uid, row, col, int(direction) % NUM_DIRS)
        obs, reward, done, mask, valid = call.obs, call.reward, call.done, call.mask, bool(call.ok)
    elif action_id < 2 * policy_units:
        uid = action_id - policy_units
        if uid >= native_units:
            raise ValueError(f"SKILL selected unmapped slot {uid}")
        native_action = 1 + native_units + uid
        if event_mode:
            step_fn = getattr(env, "step_until_tile_aware", None) or getattr(raw, "step_until_tile_aware", None) or raw.step_until
            obs, reward, done, mask, _elapsed = step_fn(native_action, max_ticks, event_mask)
        else:
            obs, reward, done, mask = raw.step(native_action)
    elif action_id < 3 * policy_units:
        uid = action_id - 2 * policy_units
        if uid >= native_units:
            raise ValueError(f"RETREAT selected unmapped slot {uid}")
        native_action = 1 + 2 * native_units + uid
        if event_mode:
            step_fn = getattr(env, "step_until_tile_aware", None) or getattr(raw, "step_until_tile_aware", None) or raw.step_until
            obs, reward, done, mask, _elapsed = step_fn(native_action, max_ticks, event_mask)
        else:
            obs, reward, done, mask = raw.step(native_action)
    elif action_id == 3 * policy_units:
        if event_mode:
            step_fn = getattr(env, "step_until_tile_aware", None) or getattr(raw, "step_until_tile_aware", None) or raw.step_until
            obs, reward, done, mask, _elapsed = step_fn(0, max_ticks, event_mask)
        else:
            obs, reward, done, mask = raw.step(0)
    elif action_id == 3 * policy_units + 1:
        # HOLD is intentionally terminal: run the native episode to completion. `max_ticks`
        # is only the per-decision cap for event mode, not a total-battle cap.
        obs, reward, done, mask = raw.hold()
    else:
        raise ValueError(f"action id {action_id} outside policy space 0..{3 * policy_units + 1}")
    elapsed = max(0.0, float(raw.current_time()) - before)
    return list(obs), float(reward), bool(done), list(mask), elapsed, valid
