"""Spatial Danger Zone ('위험 영역') analyzer for Arknights tactical maps.

Computes two complementary 2D fields over every `(row, col)` tile of a stage:
  1. `enemy_threat[r, c]` in [0, 1]:
     Measures enemy clustering, dwell time, and stat/gimmick severity (Boss/Elite,
     high ATK/HP/DEF, AoE/splash, stun, blink, death-boom, unblockable) passing
     through or waiting at `(r, c)`. High values mark priority **kill-zones** where
     operators should focus preemptive firepower.
  2. `tile_exposure[r, c]` in [0, 1]:
     Measures incoming hazard to an ally **deployed on** `(r, c)`: overlapping
     enemy ranged fire, splash/AoE skill radii, boss aura/melee pressure, and
     environmental hazard tiles (`tile_volcano`, `tile_toxic`, `tile_corrosion`),
     discounted by camouflage (`tile_grass`/`tile_smog`) and defensive runes.
     High values mark **avoidance zones** for fragile operators.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.core.geometry import route_passes_cell
from src.sim.stage import (
    HAZARD_TILE_KEYS,
    StageEnemyEntry,
    StageProfile,
    infer_ground_routes_from_grid,
)

CAMOUFLAGE_TILES: frozenset[str] = frozenset({"tile_grass", "tile_reed", "tile_reedw", "tile_smog"})
MITIGATION_TILES: frozenset[str] = frozenset({"tile_defup", "tile_healing", "tile_gazebo"})


@dataclass(frozen=True)
class DangerHotspot:
    """One high-threat or high-exposure tactical hotspot on the stage grid."""

    row: int
    col: int
    enemy_threat: float  # [0, 1]
    tile_exposure: float  # [0, 1]
    combined: float  # [0, 1]
    level_kr: str  # "극심" | "높음" | "보통"
    dominant_enemies: tuple[str, ...]
    reason_kr: str


@dataclass(frozen=True)
class StageDangerMap:
    """Complete spatial Danger Zone analysis for a stage."""

    stage_id: str
    rows: int
    cols: int
    enemy_threat: np.ndarray  # shape (rows, cols), float32 in [0, 1]
    tile_exposure: np.ndarray  # shape (rows, cols), float32 in [0, 1]
    combined_danger: np.ndarray  # shape (rows, cols), float32 in [0, 1]
    hotspots: tuple[DangerHotspot, ...]
    peak_threat_raw: float
    peak_exposure_raw: float

    def threat_at(self, row: int, col: int) -> float:
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return float(self.enemy_threat[row, col])
        return 0.0

    def exposure_at(self, row: int, col: int) -> float:
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return float(self.tile_exposure[row, col])
        return 0.0

    def combined_at(self, row: int, col: int) -> float:
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return float(self.combined_danger[row, col])
        return 0.0


def score_enemy_threat_weight(e: StageEnemyEntry) -> float:
    """Compute a single enemy's tactical threat score from its stats & gimmicks."""
    tier = 4.5 if e.level_type == "BOSS" else (2.2 if e.level_type == "ELITE" else 1.0)
    dmg_mult = 1.45 if e.deals_true_damage else (1.25 if e.deals_arts else 1.0)
    atk_term = (float(e.atk) / 380.0) * dmg_mult
    hp_term = float(e.max_hp) / 5500.0
    bulk_term = (float(e.defense) / 900.0) + (float(e.magic_resistance) / 100.0) * 0.5

    gimmick_bonus = 0.0
    if e.splash_radius > 0.0 or e.aoe_skill_radius > 0.0:
        gimmick_bonus += 1.2
    if e.stun_on_hit_sec > 0.0:
        gimmick_bonus += 0.8
    if e.blink_dist > 0.0 or e.block_cost == 0 or e.block_cost >= 2:
        gimmick_bonus += 0.7
    if e.death_boom_atk_scale > 0.0 or e.aura_dps > 0.0:
        gimmick_bonus += 0.9
    if e.has_phase_revive:
        gimmick_bonus += 1.1
    if e.multi_target_count > 1:
        gimmick_bonus += 0.5 * (e.multi_target_count - 1)

    return max(0.35, tier * (0.65 + 0.55 * atk_term + 0.45 * hp_term + 0.25 * bulk_term) + gimmick_bonus)


def compute_stage_danger_map(
    stage: StageProfile,
    level_json: dict[str, Any] | None = None,
) -> StageDangerMap:
    """Compute spatial `enemy_threat` (kill-zones) and `tile_exposure` (ally hazard zones)."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        empty = np.zeros((0, 0), dtype=np.float32)
        return StageDangerMap(
            stage_id=stage.stage_id,
            rows=0,
            cols=0,
            enemy_threat=empty,
            tile_exposure=empty,
            combined_danger=empty,
            hotspots=(),
            peak_threat_raw=0.0,
            peak_exposure_raw=0.0,
        )

    raw_threat = np.zeros((rows, cols), dtype=np.float32)
    raw_exposure = np.zeros((rows, cols), dtype=np.float32)
    cell_enemy_weights: dict[tuple[int, int], dict[str, float]] = {}

    # Try exact timed schedule from level_json if provided; otherwise use routes_preview + stage.enemies
    used_schedule = False
    if level_json is not None:
        try:
            from src.sim.battle_sim import extract_battle_schedule

            sched = extract_battle_schedule(stage, level_json)
            if sched.spawns and sched.routes:
                used_schedule = True
                # Track per-cell wave density & per-enemy dwell time (rasterizing straight segments for FLY/WALK)
                for sp in sched.spawns:
                    rt = sched.routes.get(sp.route_index)
                    if rt is None or not rt.steps:
                        continue
                    en = sp.enemy
                    w_unit = score_enemy_threat_weight(en)
                    spd = max(0.12, float(en.move_speed) * 0.5)
                    dwell_base = min(3.0, 1.0 / spd)
                    visited_cells: set[tuple[int, int]] = set()
                    for idx_s, stp in enumerate(rt.steps):
                        # Rasterize segment from previous step to this step (crucial for FLY routes with 3 waypoints!)
                        seg_pts: list[tuple[int, int]] = []
                        if idx_s > 0 and not stp.teleport_jump:
                            prev_s = rt.steps[idx_s - 1]
                            dist_s = max(abs(stp.col - prev_s.col), abs(stp.row - prev_s.row))
                            n_sub = max(1, int(math.ceil(dist_s * 2.0)))
                            for k_sub in range(1, n_sub + 1):
                                frac = k_sub / float(n_sub)
                                rr = int(round(prev_s.row + (stp.row - prev_s.row) * frac))
                                cc = int(round(prev_s.col + (stp.col - prev_s.col) * frac))
                                if 0 <= rr < rows and 0 <= cc < cols:
                                    seg_pts.append((rr, cc))
                        else:
                            rr, cc = int(round(stp.row)), int(round(stp.col))
                            if 0 <= rr < rows and 0 <= cc < cols:
                                seg_pts.append((rr, cc))

                        for rr, cc in seg_pts:
                            if (rr, cc) not in visited_cells:
                                raw_threat[rr, cc] += w_unit * dwell_base
                                visited_cells.add((rr, cc))
                                d_map = cell_enemy_weights.setdefault((rr, cc), {})
                                d_map[en.name] = d_map.get(en.name, 0.0) + w_unit * dwell_base

                        # Explicit wait/hover stop point (e.g., CA-5 drones waiting 15-45s mid-map!)
                        if stp.wait_sec > 0.0:
                            wr, wc = int(round(stp.row)), int(round(stp.col))
                            if 0 <= wr < rows and 0 <= wc < cols:
                                wait_bonus = min(6.0, float(stp.wait_sec) * 0.22)
                                raw_threat[wr, wc] += w_unit * wait_bonus
                                d_map = cell_enemy_weights.setdefault((wr, wc), {})
                                d_map[en.name] = d_map.get(en.name, 0.0) + w_unit * wait_bonus

                    # Project incoming ally exposure from this enemy along its route cells
                    is_ranged_e = en.apply_way in ("RANGED", "ALL") and en.range_radius > 0.5
                    e_atk_factor = (float(en.atk) / 350.0) * (1.35 if (en.deals_arts or en.deals_true_damage) else 1.0)
                    e_atk_factor *= 1.0 + (0.65 if en.splash_radius > 0.0 else 0.0) + (0.5 if en.aoe_skill_radius > 0.0 else 0.0)
                    proj_rad = max(
                        float(en.range_radius) if is_ranged_e else 0.0,
                        float(en.aoe_skill_radius),
                        float(en.aura_radius),
                        float(en.death_boom_radius) if en.death_boom_atk_scale > 0.0 else 0.0,
                    )
                    for r, c in visited_cells:
                        # Direct melee/body pressure on the tile itself
                        if en.apply_way != "NONE":
                            raw_exposure[r, c] += e_atk_factor * (2.2 if en.level_type == "BOSS" else (1.4 if en.level_type == "ELITE" else 0.55))
                        if proj_rad >= 0.8:
                            r_int = int(math.ceil(proj_rad))
                            for nr in range(max(0, r - r_int), min(rows, r + r_int + 1)):
                                for nc in range(max(0, c - r_int), min(cols, c + r_int + 1)):
                                    dist = math.hypot(nr - r, nc - c)
                                    if dist <= proj_rad + 0.15:
                                        falloff = 1.0 - 0.35 * (dist / max(1.0, proj_rad + 0.15))
                                        raw_exposure[nr, nc] += e_atk_factor * 0.42 * falloff
        except Exception:
            used_schedule = False

    if not used_schedule:
        routes = stage.routes_preview or infer_ground_routes_from_grid(grid)
        ground_routes = [rt for rt in routes if rt.motion_mode != "FLY"]
        fly_routes = [rt for rt in routes if rt.motion_mode == "FLY"]

        for en in stage.enemies.entries:
            w_total = score_enemy_threat_weight(en) * min(18.0, float(max(1, en.count)) ** 0.78)
            rel_routes = fly_routes if en.motion == "FLY" else (ground_routes or routes)
            if not rel_routes:
                continue
            per_rt = w_total / float(len(rel_routes))
            is_ranged_e = en.apply_way in ("RANGED", "ALL") and en.range_radius > 0.5
            e_atk_factor = (float(en.atk) / 350.0) * (1.35 if (en.deals_arts or en.deals_true_damage) else 1.0)
            e_atk_factor *= 1.0 + (0.65 if en.splash_radius > 0.0 else 0.0) + (0.5 if en.aoe_skill_radius > 0.0 else 0.0)
            proj_rad = max(
                float(en.range_radius) if is_ranged_e else 0.0,
                float(en.aoe_skill_radius),
                float(en.aura_radius),
                float(en.death_boom_radius) if en.death_boom_atk_scale > 0.0 else 0.0,
            )

            hit_cells: list[tuple[int, int]] = []
            for r in range(rows):
                for c in range(cols):
                    hits = sum(1 for rt in rel_routes if route_passes_cell(rt, c, r))
                    if hits > 0:
                        val = per_rt * float(hits)
                        raw_threat[r, c] += val
                        hit_cells.append((r, c))
                        d_map = cell_enemy_weights.setdefault((r, c), {})
                        d_map[en.name] = d_map.get(en.name, 0.0) + val

            cnt_scale = min(8.0, float(max(1, en.count)) ** 0.6) / max(1.0, float(len(rel_routes)))
            for r, c in hit_cells:
                if en.apply_way != "NONE":
                    raw_exposure[r, c] += e_atk_factor * cnt_scale * (1.8 if en.level_type == "BOSS" else 0.65)
                if proj_rad >= 0.8:
                    r_int = int(math.ceil(proj_rad))
                    for nr in range(max(0, r - r_int), min(rows, r + r_int + 1)):
                        for nc in range(max(0, c - r_int), min(cols, c + r_int + 1)):
                            dist = math.hypot(nr - r, nc - c)
                            if dist <= proj_rad + 0.15:
                                falloff = 1.0 - 0.35 * (dist / max(1.0, proj_rad + 0.15))
                                raw_exposure[nr, nc] += e_atk_factor * cnt_scale * 0.32 * falloff

    # Apply environmental tile hazards & defensive/camouflage mitigations to `raw_exposure`
    peak_exp_pre = max(1.0, float(raw_exposure.max()))
    for r in range(rows):
        for c in range(cols):
            tk = grid[r][c].tile_key
            if tk in HAZARD_TILE_KEYS:
                raw_exposure[r, c] += peak_exp_pre * 0.45
            elif tk in CAMOUFLAGE_TILES:
                raw_exposure[r, c] *= 0.35
            elif tk in MITIGATION_TILES:
                raw_exposure[r, c] *= 0.75

    # Normalize using non-portal tiles so spawn/goal convergence doesn't drown out mid-map wait/choke zones!
    portal_keys = {"tile_start", "tile_ftstart", "tile_flystart", "tile_start_cooperate", "tile_end", "tile_end_cooperate", "tile_act6fun_end"}
    non_portal_mask = np.ones((rows, cols), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            if grid[r][c].tile_key in portal_keys:
                non_portal_mask[r, c] = False

    np_th_vals = raw_threat[non_portal_mask]
    np_ex_vals = raw_exposure[non_portal_mask]
    peak_threat = float(np_th_vals.max()) if (np_th_vals.size and float(np_th_vals.max()) > 1e-6) else (float(raw_threat.max()) if raw_threat.size else 0.0)
    peak_exposure = float(np_ex_vals.max()) if (np_ex_vals.size and float(np_ex_vals.max()) > 1e-6) else (float(raw_exposure.max()) if raw_exposure.size else 0.0)

    norm_threat = np.clip(raw_threat / peak_threat, 0.0, 1.0).astype(np.float32) if peak_threat > 1e-6 else np.zeros((rows, cols), dtype=np.float32)
    norm_exposure = np.clip(raw_exposure / peak_exposure, 0.0, 1.0).astype(np.float32) if peak_exposure > 1e-6 else np.zeros((rows, cols), dtype=np.float32)
    # De-emphasize portal tiles slightly in combined display so active battle/wait zones stand out clearly
    combined = np.clip(0.60 * norm_threat + 0.40 * norm_exposure, 0.0, 1.0).astype(np.float32)
    for r in range(rows):
        for c in range(cols):
            if not non_portal_mask[r, c]:
                combined[r, c] *= 0.55

    # Extract top tactical hotspots
    cand_spots: list[tuple[float, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            sc = float(combined[r, c])
            if sc >= 0.45:
                cand_spots.append((sc, r, c))
    cand_spots.sort(key=lambda x: x[0], reverse=True)

    hotspots: list[DangerHotspot] = []
    for sc, r, c in cand_spots:
        if len(hotspots) >= 8:
            break
        # Avoid crowding hotspots on directly adjacent squares unless extreme
        if any(abs(r - h.row) + abs(c - h.col) <= 1 for h in hotspots) and sc < 0.85:
            continue
        th = float(norm_threat[r, c])
        ex = float(norm_exposure[r, c])
        lvl = "극심" if sc >= 0.80 else ("높음" if sc >= 0.60 else "보통")
        e_dict = cell_enemy_weights.get((r, c), {})
        dom = tuple(k for k, _ in sorted(e_dict.items(), key=lambda kv: kv[1], reverse=True)[:3])
        if th >= 0.70 and ex >= 0.65:
            why = "고위협 적 밀집 + 피격 위험 극심 (사거리 선제 화력 집중·물몸 배치 회피)"
        elif th >= 0.65:
            why = "적 밀집/고위협 통과 요충지 (광역·누킹 화력 선제 집중 권장)"
        else:
            why = "원거리 포격·스플래시/위험 지형 중첩 (원거리·힐러 배치 회피 권장)"
        hotspots.append(
            DangerHotspot(
                row=r,
                col=c,
                enemy_threat=round(th, 3),
                tile_exposure=round(ex, 3),
                combined=round(sc, 3),
                level_kr=lvl,
                dominant_enemies=dom,
                reason_kr=why,
            )
        )

    return StageDangerMap(
        stage_id=stage.stage_id,
        rows=rows,
        cols=cols,
        enemy_threat=norm_threat,
        tile_exposure=norm_exposure,
        combined_danger=combined,
        hotspots=tuple(hotspots),
        peak_threat_raw=round(peak_threat, 2),
        peak_exposure_raw=round(peak_exposure, 2),
    )


@dataclass(frozen=True)
class DangerTileStance:
    """HOLD (틀어막기) vs AVOID (피하기) tactical stance classification for one high-danger tile."""

    row: int
    col: int
    exposure: float
    threat: float
    hold_score: float
    avoid_score: float
    stance: str  # "HOLD" | "AVOID" | "CONTESTED"
    reason_kr: str


@dataclass(frozen=True)
class StageDangerStanceAnalysis:
    """Stage-level HOLD vs AVOID policy recommendation over high-exposure deployable tiles."""

    stage_id: str
    recommended_stance: str  # "HOLD" | "AVOID" | "CONTESTED" | "NEUTRAL"
    high_danger_tiles: frozenset[tuple[int, int]]
    hold_tiles: frozenset[tuple[int, int]]
    avoid_tiles: frozenset[tuple[int, int]]
    contested_tiles: frozenset[tuple[int, int]]
    tile_stances: tuple[DangerTileStance, ...]
    summary_kr: str


def classify_stage_danger_stance(
    stage: StageProfile,
    danger_map: StageDangerMap | None = None,
    *,
    level_json: dict[str, Any] | None = None,
    exposure_threshold: float = 0.55,
) -> StageDangerStanceAnalysis:
    """Classify high-danger deployable tiles into `HOLD` (틀어막기), `AVOID` (피하기), or `CONTESTED`.

    Grounded in zootplus empirical occupancy (hazard tiles avoided 95.1%, non-hazard contested):
      - `AVOID` is favored on environmental hazard tiles, AoE/death-boom/unblockable threats,
        and when safe fallback melee tiles + safe ranged overlook exist.
      - `HOLD` is favored on scarce bottlenecks with high enemy threat, few safe melee fallbacks,
        or defensive/camouflage runes (`MITIGATION_TILES` / `CAMOUFLAGE_TILES`).
      - `CONTESTED` tiles are resolved empirically by Dual-Niche evolutionary search.
    """
    dmap = danger_map if danger_map is not None else compute_stage_danger_map(stage, level_json=level_json)
    grid = stage.tile_grid
    rows, cols = dmap.rows, dmap.cols
    if rows == 0 or cols == 0 or not grid:
        return StageDangerStanceAnalysis(
            stage_id=stage.stage_id,
            recommended_stance="NEUTRAL",
            high_danger_tiles=frozenset(),
            hold_tiles=frozenset(),
            avoid_tiles=frozenset(),
            contested_tiles=frozenset(),
            tile_stances=(),
            summary_kr="고위험 배치 타일 없음 (일반 전술 탐색)",
        )

    safe_melee: list[tuple[int, int]] = []
    safe_ranged: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            bt = grid[r][c].buildable_type
            ex = dmap.exposure_at(r, c)
            if ex < 0.45:
                if bt in ("MELEE", "ALL"):
                    safe_melee.append((r, c))
                if bt in ("RANGED", "ALL"):
                    safe_ranged.append((r, c))

    # Stage enemy AoE / death-boom / unblockable pressure
    aoe_boom_pressure = 0.0
    if stage.enemies.entries:
        tot_w = 0.0
        bad_w = 0.0
        for e in stage.enemies.entries:
            w = float(max(1, e.count)) * (2.5 if e.level_type == "BOSS" else (1.5 if e.level_type == "ELITE" else 1.0))
            tot_w += w
            if (
                e.splash_radius > 0.0
                or e.aoe_skill_radius > 0.0
                or e.death_boom_atk_scale > 0.0
                or e.block_cost == 0
                or e.blink_dist > 0.0
            ):
                bad_w += w
        aoe_boom_pressure = bad_w / max(1.0, tot_w)

    low_fallback_bonus = 0.30 if len(safe_melee) <= 3 else (0.12 if len(safe_melee) <= 6 else 0.0)
    high_fallback_avoid = 0.20 if len(safe_melee) >= 6 else 0.0

    tile_stances: list[DangerTileStance] = []
    hold_set: set[tuple[int, int]] = set()
    avoid_set: set[tuple[int, int]] = set()
    contested_set: set[tuple[int, int]] = set()
    all_high: set[tuple[int, int]] = set()

    for r in range(rows):
        for c in range(cols):
            cell = grid[r][c]
            if cell.buildable_type == "NONE":
                continue
            ex = dmap.exposure_at(r, c)
            if ex < exposure_threshold:
                continue
            th = dmap.threat_at(r, c)
            all_high.add((r, c))

            is_hazard = cell.tile_key in HAZARD_TILE_KEYS
            is_mitigated = cell.tile_key in MITIGATION_TILES or cell.tile_key in CAMOUFLAGE_TILES
            has_safe_overlook = any(abs(r - rr) + abs(c - rc) <= 3 for rr, rc in safe_ranged)

            hold_sc = (
                0.35 * th
                + low_fallback_bonus
                + (0.35 if is_mitigated else 0.0)
                + (0.10 if cell.buildable_type == "RANGED" and not is_hazard else 0.0)
            )
            avoid_sc = (
                0.28 * ex
                + (0.48 if is_hazard else 0.0)
                + 0.25 * aoe_boom_pressure
                + high_fallback_avoid
                + (0.14 if has_safe_overlook else 0.0)
            )

            diff = hold_sc - avoid_sc
            if diff >= 0.18:
                stance = "HOLD"
                hold_set.add((r, c))
                reason = "대체 저지선 부족·완화 룬/핵심 병목으로 정면 틀어막기 유리"
            elif diff <= -0.18:
                stance = "AVOID"
                avoid_set.add((r, c))
                reason = (
                    "환경 위험 장판(회피 권장)"
                    if is_hazard
                    else "광역/자폭 위험 + 안전 대체선·원거리 사격각 존재로 회피 유리"
                )
            else:
                stance = "CONTESTED"
                contested_set.add((r, c))
                reason = "틀어막기·피하기 모두 가능 (진화탐색 이중 분파로 실전 판별)"

            tile_stances.append(
                DangerTileStance(
                    row=r,
                    col=c,
                    exposure=round(ex, 3),
                    threat=round(th, 3),
                    hold_score=round(hold_sc, 3),
                    avoid_score=round(avoid_sc, 3),
                    stance=stance,
                    reason_kr=reason,
                )
            )

    if not all_high:
        rec_stance = "NEUTRAL"
        summary = "고위험 배치 타일 없음 (일반 전술 탐색)"
    elif len(avoid_set) > len(hold_set) + len(contested_set):
        rec_stance = "AVOID"
        summary = f"고위험 {len(all_high)}칸 중 회피 권장 {len(avoid_set)}칸 → 피하기(AVOID) 우선 + 이중 분파 검증"
    elif len(hold_set) > len(avoid_set) + len(contested_set):
        rec_stance = "HOLD"
        summary = f"고위험 {len(all_high)}칸 중 병목 유지 {len(hold_set)}칸 → 틀어막기(HOLD) 우선 + 이중 분파 검증"
    else:
        rec_stance = "CONTESTED"
        summary = (
            f"고위험 {len(all_high)}칸 (HOLD {len(hold_set)} / AVOID {len(avoid_set)} / 경합 {len(contested_set)}) "
            "→ 진화탐색 이중 분파(틀어막기 vs 피하기)로 최적 전략 판별"
        )

    return StageDangerStanceAnalysis(
        stage_id=stage.stage_id,
        recommended_stance=rec_stance,
        high_danger_tiles=frozenset(all_high),
        hold_tiles=frozenset(hold_set),
        avoid_tiles=frozenset(avoid_set),
        contested_tiles=frozenset(contested_set),
        tile_stances=tuple(tile_stances),
        summary_kr=summary,
    )

