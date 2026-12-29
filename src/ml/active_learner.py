"""Minimum-Spec Squad Finder, Tactical Tile Placement Recommender, and Active Learning Engine.

Connects the Monotonic Multi-Simplex Transformer (`src/squad_transformer.py`) with:
  1. `find_min_spec_squad`: finds the lowest spec-cost clearing squad for any stage
     under the active `UserRoster` (default: all operators at max level).
  2. `recommend_tile_placements`: assigns recommended `(row, col, direction)` placements
     directly on the stage's 3D tile grid using route choke-points, high-ground coverage,
     and special tile synergies (`tile_defup`, `tile_gazebo`, `tile_healing`, `tile_hole`).
  3. `generate_experiment_queries`: Human-in-the-Loop Active Learning query selector that
     identifies the most informative `(Stage, Squad)` real-play experiments sitting on the
     model's uncertain multi-simplex decision boundary.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Sequence, TypeVar

import numpy as np

from src.ml.clear_records import ClearRecord, ClearSquadMember
from src.sim.danger_zone import StageDangerMap, compute_stage_danger_map
from src.core.geometry import DIR_VECTORS, route_passes_cell
from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.ml.placement_transformer import PlacementModelManager, get_default_placement_manager
from src.sim.map_patterns import (
    MapPatternCodebook,
    MapPatternReconstruction,
    transfer_clear_affinity_from_patterns,
)
from src.core.ranges import (
    TokenDeploySpec,
    get_loadout_range_offsets,
    project_range_to_grid,
    resolve_token_deploy_spec,
)
from src.core.roster import EffectiveOperatorSpec, UserRoster, resolve_operator_spec
from src.ml.squad_transformer import (
    CAP_AXIS_KR,
    CAP_AXIS_NAMES,
    CAP_DIM,
    GATE_NAMES,
    NUM_GATES,
    SimplexModelManager,
    SquadSimplexEvaluation,
    StagePhysicsContext,
    build_stage_physics_context,
    compute_loadout_stage_capabilities,
)
from src.sim.stage import (
    BUFF_TILE_KEYS,
    HAZARD_TILE_KEYS,
    StageEnemyEntry,
    StageEnemySummary,
    StageMapLayout,
    StageProfile,
    StageRepository,
    StageTileCell,
    StageTileSummary,
    infer_ground_routes_from_grid,
)

# Diverse benchmark stages spanning all 6 simplex gates (early, drone, high-DEF, hole, boss, hazard, resource)
CURATED_BENCHMARK_CODES: tuple[str, ...] = (
    "1-7",
    "2-7",
    "2-9",
    "3-1",
    "3-8",
    "CE-5",
    "CA-5",
    "4-4",
    "5-3",
    "5-10",
    "6-5",
    "7-18",
    "JT8-2",
)


@dataclass(frozen=True)
class CandidateUnit:
    """One available `(OperatorLoadout, EffectiveOperatorSpec, stage_cap_vec)` unit."""

    loadout: OperatorLoadout
    spec: EffectiveOperatorSpec
    cap_vec: np.ndarray  # shape (CAP_DIM,)

    @property
    def char_id(self) -> str:
        return self.loadout.operator.char_id

    @property
    def loadout_id(self) -> str:
        return self.loadout.loadout_id

    def objective_cost(self, cost_mode: str = "pure_spec") -> float:
        """Cost minimized during min-spec search.

        - `pure_spec` (default, 100% rarity-free): simplex origin distance `||cap_vec||_2`
          + pure in-game stat footprint (`spec.spec_cost`).
        - `accessibility`: acquisition/raising cost (`spec.accessibility_cost`, optional).
        """
        if cost_mode == "accessibility" and self.spec.accessibility_cost > 0.0:
            return self.spec.accessibility_cost
        cap_norm = float(np.linalg.norm(self.cap_vec[:11]))
        return round(0.95 + 1.15 * cap_norm + 0.55 * self.spec.spec_cost, 3)


@dataclass(frozen=True)
class RecommendedSquadMember:
    """One operator inside a recommended minimum-spec or active-learning squad."""

    loadout: OperatorLoadout
    phase: int
    level: int
    spec_cost: float
    primary_gate_idx: int
    primary_gate_name: str
    synergy_scale: float
    role_tag: str

    def to_clear_member(self) -> ClearSquadMember:
        return ClearSquadMember(
            char_id=self.loadout.operator.char_id,
            skill_slot=self.loadout.skill_slot,
            phase=self.phase,
            level=self.level,
        )


@dataclass(frozen=True)
class TilePlacementHint:
    """Recommended tactical tile placement, facing direction & exact attack/skill range tiles.

    Represents either an operator (`is_token=False`) or an operator's deployed summon /
    tactical reinforcement / trap / support device (`is_token=True`).
    """

    row: int
    col: int
    direction: int  # 0=우(→), 1=하(↓), 2=좌(←), 3=상(↑)
    loadout: OperatorLoadout
    role_tag: str
    reason: str
    base_range_cells: tuple[tuple[int, int], ...] = ()
    skill_range_cells: tuple[tuple[int, int], ...] = ()
    base_range_id: str = ""
    skill_range_label: str = ""
    is_token: bool = False
    token_name: str = ""
    token_index: int = 0
    token_total: int = 0
    uses_deploy_limit: bool = True
    owner_rc: tuple[int, int] | None = None
    pre_deployed: bool = False
    bench_only: bool = False


@dataclass(frozen=True)
class MinSpecRecommendation:
    """Full minimum-spec squad & tile placement recommendation for a stage."""

    stage_id: str
    stage_code: str
    stage_name: str
    members: list[RecommendedSquadMember]
    placements: list[TilePlacementHint]
    evaluation: SquadSimplexEvaluation
    total_spec_cost: float
    avg_rarity: float
    is_predefined_stage: bool = False
    sim_verified_stars: int = -1
    retreat_policies: dict[tuple[int, int], str] = field(default_factory=dict)
    skill_timings: dict[tuple[int, int], str] = field(default_factory=dict)
    redeploy_targets: dict[tuple[int, int], TilePlacementHint] = field(default_factory=dict)


@dataclass(frozen=True)
class ActiveExperimentQuery:
    """One prioritized real-play experiment requested by the Active Learning engine."""

    query_id: str
    stage_id: str
    stage_code: str
    stage_name: str
    members: list[RecommendedSquadMember]
    placements: list[TilePlacementHint]
    evaluation: SquadSimplexEvaluation
    total_spec_cost: float
    info_gain: float
    boundary_proximity: float
    stage_novelty: float
    probe_kind: str  # "경계 하한 검증" | "최저 스펙 검증" | "저성 대체 검증"
    reason_kr: str


_T = TypeVar("_T")


def _sample_scored_candidate(
    scored_items: Sequence[tuple[float, _T]],
    temperature: float,
    rng: random.Random,
) -> _T:
    """LLM-style temperature + nucleus (top-p) sampling over descending `(score, item)` pairs.

    When `temperature <= 0`, returns the strict argmax deterministically.
    """
    if len(scored_items) == 1 or temperature <= 1e-6:
        return scored_items[0][1]

    temp = max(0.01, min(1.5, float(temperature)))
    scores = [float(s) for s, _ in scored_items]
    max_s = scores[0]
    min_s = scores[-1]
    spread = max(0.06, 0.35 * (max_s - min_s), 0.12 * abs(max_s))
    denom = max(1e-6, spread * temp)
    weights = [math.exp(max(-40.0, (s - max_s) / denom)) for s in scores]
    total_w = sum(weights)
    if total_w <= 1e-12:
        return scored_items[0][1]

    # Nucleus (top-p) cutoff keeps viable alternatives while filtering out weak tail picks
    top_p = min(0.98, 0.72 + 0.26 * min(1.0, temp))
    probs = [w / total_w for w in weights]
    kept: list[tuple[float, _T]] = []
    cum = 0.0
    for p, (_, item) in zip(probs, scored_items):
        kept.append((p, item))
        cum += p
        if cum >= top_p and len(kept) >= 2:
            break

    r = rng.random() * sum(p for p, _ in kept)
    acc = 0.0
    for p, item in kept:
        acc += p
        if r <= acc:
            return item
    return kept[-1][1]


def _classify_unit_role(lo: OperatorLoadout) -> str:
    f = lo.features
    op = lo.operator
    if f["active_is_heal"] >= 0.5 or op.profession == "MEDIC":
        return "힐러"
    if op.profession == "PIONEER" and f["cap_dp_gen"] >= 0.5:
        return "뱅가드"
    if f["cap_shift"] >= 0.5 and op.profession == "SPECIAL":
        return "강제이동"
    if (f["active_block"] + f["token_block"]) >= 3.0 and (op.profession == "TANK" or f["active_def"] >= 650.0):
        return "탱커"
    if f["air_priority"] >= 0.5 or (f["is_ranged"] >= 0.5 and op.profession == "SNIPER"):
        return "대공/원딜"
    if f["is_ranged"] >= 0.5:
        return "원거리/마딜"
    return "근거리/딜러"


def _roster_fingerprint(roster: UserRoster) -> str:
    raw = roster.model_dump_json()
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def build_stage_lookup(
    records: Sequence[ClearRecord],
    stage_repo: StageRepository,
    *,
    cached_only: bool = False,
) -> dict[str, StageProfile]:
    """Map stage_id and lower-cased stage code to the StageProfile of every loadable record stage."""
    lookup: dict[str, StageProfile] = {}
    seen_missing: set[str] = set()
    for rec in records:
        if rec.stage_id in lookup or rec.stage_id in seen_missing:
            continue
        if cached_only and not (
            stage_repo.is_stage_cached(rec.stage_id) or stage_repo.is_stage_cached(rec.stage_code)
        ):
            seen_missing.add(rec.stage_id)
            continue
        try:
            st = stage_repo.load_stage(rec.stage_id)
        except Exception:
            try:
                st = stage_repo.load_stage(rec.stage_code)
            except Exception:
                seen_missing.add(rec.stage_id)
                continue
        lookup[st.stage_id] = st
        lookup[st.code.lower()] = st
    return lookup


class ActiveLearningController:
    """Coordinates the Monotonic Multi-Simplex Transformer, Min-Spec Finder, Tile Placer, and Active Learner."""

    def __init__(
        self,
        loadout_engine: LoadoutSimilarityEngine,
        stage_repo: StageRepository,
        model_manager: SimplexModelManager | None = None,
        placement_model_manager: PlacementModelManager | None = None,
    ):
        self.loadout_engine = loadout_engine
        self.stage_repo = stage_repo
        self.model_manager = model_manager or SimplexModelManager()
        self.placement_model_manager = placement_model_manager or get_default_placement_manager()
        self._loadout_by_id: dict[str, OperatorLoadout] = {
            lo.loadout_id: lo for lo in loadout_engine.bundle.loadouts
        }
        self._stage_pool_cache: dict[tuple[str, str], tuple[StagePhysicsContext, list[CandidateUnit]]] = {}

    @property
    def loadout_by_id(self) -> dict[str, OperatorLoadout]:
        return self._loadout_by_id

    def clear_cache(self) -> None:
        self._stage_pool_cache.clear()

    def _get_stage_candidates(
        self,
        stage: StageProfile,
        roster: UserRoster,
    ) -> tuple[StagePhysicsContext, list[CandidateUnit]]:
        key = (stage.stage_id, _roster_fingerprint(roster))
        cached = self._stage_pool_cache.get(key)
        if cached is not None:
            return cached

        ctx = build_stage_physics_context(stage)
        # Pre-resolve operator specs once per unique char_id
        spec_by_char: dict[str, EffectiveOperatorSpec] = {}
        units: list[CandidateUnit] = []
        for lo in self.loadout_engine.bundle.loadouts:
            cid = lo.operator.char_id
            spec = spec_by_char.get(cid)
            if spec is None:
                spec = resolve_operator_spec(lo.operator, roster)
                spec_by_char[cid] = spec
            if not spec.available:
                continue
            cap = compute_loadout_stage_capabilities(lo, stage, spec)
            units.append(CandidateUnit(loadout=lo, spec=spec, cap_vec=cap))

        self._stage_pool_cache[key] = (ctx, units)
        return ctx, units

    def _select_shortlist(
        self,
        ctx: StagePhysicsContext,
        units: list[CandidateUnit],
        *,
        max_rarity: int | None = None,
        cost_mode: str = "pure_spec",
    ) -> list[CandidateUnit]:
        """Select a compact, diverse high-efficiency shortlist covering all 6 gates."""
        filtered = [u for u in units if (max_rarity is None or u.loadout.operator.rarity <= max_rarity)]
        if not filtered:
            filtered = units

        # Keep best skill per char_id per gate efficiency & overall efficiency
        w_phys = ctx.gate_w_phys  # (M, D)
        tau_phys = np.maximum(0.15, ctx.gate_tau_phys)
        caps = np.stack([u.cap_vec for u in filtered], axis=0)  # (N, D)
        costs = np.array([u.objective_cost(cost_mode) for u in filtered], dtype=np.float32)
        gate_contrib = (caps @ w_phys.T) / tau_phys[None, :]  # (N, M)

        picked_idx: set[int] = set()
        # Top efficient & top absolute units per active gate
        for m in range(NUM_GATES):
            if ctx.gate_demand[m] <= 0.05 and m != 0:
                continue
            eff_m = gate_contrib[:, m] / (costs ** 0.85)
            abs_m = gate_contrib[:, m]
            for idx in np.argsort(-eff_m)[:18]:
                picked_idx.add(int(idx))
            for idx in np.argsort(-abs_m)[:8]:
                picked_idx.add(int(idx))

        # Also add top overall multi-gate efficiency units
        active_w = np.where(ctx.gate_demand > 0.05, ctx.gate_demand, 0.0)
        total_abs = gate_contrib @ active_w
        total_eff = total_abs / (costs ** 0.85)
        for idx in np.argsort(-total_eff)[:24]:
            picked_idx.add(int(idx))
        for idx in np.argsort(-total_abs)[:18]:
            picked_idx.add(int(idx))

        # Ensure every core tactical role + Fast-Redeploy/Helidrop pool has strong candidates for 12-op squads
        role_buckets: dict[str, list[int]] = {}
        frd_idxs: list[int] = []
        for idx, u in enumerate(filtered):
            role_buckets.setdefault(_classify_unit_role(u.loadout), []).append(idx)
            if u.loadout.features.get("cap_frd", 0.0) >= 0.5:
                frd_idxs.append(idx)
        for _role, r_idxs in role_buckets.items():
            if not r_idxs:
                continue
            r_arr = np.array(r_idxs, dtype=np.int64)
            for local_i in np.argsort(-total_abs[r_arr])[:8]:
                picked_idx.add(int(r_arr[int(local_i)]))
            for local_i in np.argsort(-total_eff[r_arr])[:8]:
                picked_idx.add(int(r_arr[int(local_i)]))
        if frd_idxs:
            f_arr = np.array(frd_idxs, dtype=np.int64)
            for local_i in np.argsort(-total_abs[f_arr])[:6]:
                picked_idx.add(int(f_arr[int(local_i)]))
            for local_i in np.argsort(-total_eff[f_arr])[:6]:
                picked_idx.add(int(f_arr[int(local_i)]))

        return [filtered[i] for i in sorted(picked_idx)]

    def _build_member_summaries(
        self,
        ctx: StagePhysicsContext,
        chosen: list[CandidateUnit],
        ev: SquadSimplexEvaluation,
        *,
        cost_mode: str = "pure_spec",
    ) -> list[RecommendedSquadMember]:
        out: list[RecommendedSquadMember] = []
        w_phys = ctx.gate_w_phys
        tau_phys = np.maximum(0.15, ctx.gate_tau_phys)
        for idx, unit in enumerate(chosen):
            contribs = (unit.cap_vec @ w_phys.T) / tau_phys
            active_contribs = np.where(ctx.gate_demand > 0.05, contribs, -1.0)
            best_g = int(np.argmax(active_contribs))
            syn = ev.member_synergy_scales[idx] if idx < len(ev.member_synergy_scales) else 1.0
            out.append(
                RecommendedSquadMember(
                    loadout=unit.loadout,
                    phase=unit.spec.phase,
                    level=unit.spec.level,
                    spec_cost=unit.objective_cost(cost_mode),
                    primary_gate_idx=best_g,
                    primary_gate_name=GATE_NAMES[best_g],
                    synergy_scale=syn,
                    role_tag=_classify_unit_role(unit.loadout),
                )
            )
        return out

    def _recommend_predefined_stage(
        self,
        stage: StageProfile,
        *,
        cost_mode: str = "pure_spec",
        mc_samples: int = 4,
    ) -> MinSpecRecommendation:
        """Build exact fixed story squad & run simulator-guided placement search for predefined stages."""
        from src.sim.battle_sim import (
            build_predefined_roster,
            compute_default_deploy_order,
            optimize_placements_with_simulator,
        )

        pre_roster = build_predefined_roster(stage) or UserRoster()
        non_hidden = [pu for pu in stage.predefined_units if not pu.hidden]
        src_units = non_hidden if any(not pu.pre_deployed for pu in non_hidden) else list(stage.predefined_units)

        lo_by_cs = {(lo.operator.char_id, lo.skill_slot): lo for lo in self.loadout_engine.bundle.loadouts}
        lo_by_c: dict[str, OperatorLoadout] = {}
        for lo in self.loadout_engine.bundle.loadouts:
            lo_by_c.setdefault(lo.operator.char_id, lo)

        ctx = build_stage_physics_context(stage)
        chosen_units: list[CandidateUnit] = []
        pre_hints: list[TilePlacementHint] = []
        card_members_meta: list[tuple[OperatorLoadout, int, int]] = []
        seen_card_chars: set[str] = set()

        for pu in src_units:
            lo = lo_by_cs.get((pu.char_id, pu.skill_slot)) or lo_by_c.get(pu.char_id)
            if lo is None:
                from src.operators.loadout import resolve_story_operator_loadout

                lo = resolve_story_operator_loadout(pu.char_id, pu.skill_slot)
            if lo is None:
                continue
            spec = resolve_operator_spec(lo.operator, pre_roster)
            cap = compute_loadout_stage_capabilities(lo, stage, spec)
            if pu.pre_deployed and pu.row >= 0 and pu.col >= 0:
                h = create_manual_placement_hint(
                    stage,
                    lo,
                    pu.row,
                    pu.col,
                    pu.direction,
                    roster=pre_roster,
                    reason="스토리 사전 배치 (고정)",
                )
                pre_hints.append(
                    TilePlacementHint(
                        row=h.row,
                        col=h.col,
                        direction=h.direction,
                        loadout=h.loadout,
                        role_tag=h.role_tag,
                        reason=h.reason,
                        base_range_cells=h.base_range_cells,
                        skill_range_cells=h.skill_range_cells,
                        base_range_id=h.base_range_id,
                        skill_range_label=h.skill_range_label,
                        is_token=False,
                        uses_deploy_limit=True,
                        pre_deployed=True,
                    )
                )
                if pu.char_id not in seen_card_chars:
                    seen_card_chars.add(pu.char_id)
                    chosen_units.append(CandidateUnit(loadout=lo, spec=spec, cap_vec=cap))
            elif pu.char_id not in seen_card_chars:
                seen_card_chars.add(pu.char_id)
                chosen_units.append(CandidateUnit(loadout=lo, spec=spec, cap_vec=cap))
                card_members_meta.append((lo, pu.phase, pu.level))

        if not chosen_units:
            empty_cap = np.zeros((1, CAP_DIM), dtype=np.float32)
            ev = self.model_manager.evaluate_squad(ctx, empty_cap, mc_samples=1)
            return MinSpecRecommendation(
                stage_id=stage.stage_id,
                stage_code=stage.code,
                stage_name=stage.name,
                members=[],
                placements=[],
                evaluation=ev,
                total_spec_cost=0.0,
                avg_rarity=0.0,
                is_predefined_stage=True,
            )

        ev = self.model_manager.evaluate_squad(
            ctx,
            np.stack([u.cap_vec for u in chosen_units], axis=0),
            mc_samples=mc_samples,
        )
        members = self._build_member_summaries(ctx, chosen_units, ev, cost_mode=cost_mode)
        card_cids = {lo.operator.char_id for lo, _, _ in card_members_meta}
        card_members = [m for m in members if m.loadout.operator.char_id in card_cids]
        init_pl = pre_hints + recommend_tile_placements(
            stage,
            card_members,
            placement_model=self.placement_model_manager,
            beam_width=3 if self.placement_model_manager.is_stage_supported(stage.stage_id) else 1,
            pre_placed_hints=pre_hints,
        )
        lvl_json = self.stage_repo.load_level_json_for_stage(stage.stage_id)
        init_pl = compute_default_deploy_order(stage, init_pl, level_json=lvl_json, roster=pre_roster)
        opt = optimize_placements_with_simulator(
            stage,
            init_pl,
            level_json=lvl_json,
            roster=pre_roster,
            max_evals=48,
            placement_model=self.placement_model_manager,
        )
        total_cost = round(sum(m.spec_cost for m in members), 2)
        avg_rar = round(sum(m.loadout.operator.rarity for m in members) / max(1, len(members)), 2)
        return MinSpecRecommendation(
            stage_id=stage.stage_id,
            stage_code=stage.code,
            stage_name=stage.name,
            members=members,
            placements=opt.placements,
            evaluation=ev,
            total_spec_cost=total_cost,
            avg_rarity=avg_rar,
            is_predefined_stage=True,
            sim_verified_stars=opt.final_stars,
            retreat_policies=opt.retreat_policies,
            skill_timings=opt.skill_timings,
            redeploy_targets=opt.redeploy_targets,
        )

    def find_min_spec_squad(
        self,
        stage: StageProfile,
        *,
        roster: UserRoster | None = None,
        target_prob: float = 0.60,
        max_squad_size: int | None = None,
        max_rarity: int | None = None,
        cost_mode: str = "pure_spec",
        mc_samples: int = 6,
        fill_deploy_limit: bool = True,
        verify_with_sim: bool = True,
        required_loadouts: Sequence[OperatorLoadout] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> MinSpecRecommendation:
        """Recommend a stage-clearing squad & tile layout.

        When `fill_deploy_limit=True` (default), utilizes up to the stage's deploy limit
        with a role-balanced composition (Vanguards, Frontline Blockers, Healers, Ranged DPS)
        so clears are practical and reliable instead of artificially low-man challenges.
        When `fill_deploy_limit=False`, minimizes total spec cost & unit count for frontier tests.
        """
        if stage.is_predefined and stage.predefined_units:
            return self._recommend_predefined_stage(
                stage, cost_mode=cost_mode, mc_samples=min(4, mc_samples)
            )
        active_roster = roster or UserRoster()
        ctx, all_units = self._get_stage_candidates(stage, active_roster)
        shortlist = self._select_shortlist(
            ctx, all_units, max_rarity=max_rarity, cost_mode=cost_mode
        )

        # Compute squad capacity (default 12 operators in Arknights!) vs simultaneous deploy limit (`character_limit`)
        melee_only_cap = sum(1 for row in stage.tile_grid for c in row if c.buildable_type == "MELEE")
        ranged_only_cap = sum(1 for row in stage.tile_grid for c in row if c.buildable_type == "RANGED")
        all_tile_cap = sum(1 for row in stage.tile_grid for c in row if c.buildable_type == "ALL")
        total_tile_cap = max(1, melee_only_cap + ranged_only_cap + all_tile_cap)
        deploy_limit = min(12, max(1, stage.character_limit or 8))
        squad_limit = min(12, max(1, max_squad_size if max_squad_size is not None else 12))
        limit = squad_limit if fill_deploy_limit else min(squad_limit, deploy_limit)

        def _tile_kind(u: CandidateUnit) -> str:
            f = u.loadout.features
            if f.get("is_ranged", 0.0) >= 0.5:
                return "RANGED"
            if f.get("high_ground_melee", 0.0) >= 0.5:
                return "FLEX"
            return "MELEE"

        def _token_slot_need(u: CandidateUnit) -> int:
            ts = resolve_token_deploy_spec(u.loadout)
            if ts is not None and ts.uses_deploy_limit and ts.max_active_count >= 1:
                return 1
            return 0

        # Precompute normalized gate contributions for fast greedy scoring
        w_phys = ctx.gate_w_phys
        tau_phys = np.maximum(0.15, ctx.gate_tau_phys)
        active_gates = [m for m in range(NUM_GATES) if ctx.gate_demand[m] > 0.05]
        if not active_gates:
            active_gates = [0]

        is_comfort = cost_mode == "comfort_full"
        proxy_cost_exp = 0.08 if is_comfort else (0.68 if fill_deploy_limit else 0.88)
        eval_cost_exp = 0.08 if is_comfort else (0.62 if fill_deploy_limit else 0.82)
        eval_cost_mode = "pure_spec" if is_comfort else cost_mode
        eff_temp = max(0.0, min(1.5, float(temperature)))
        rng = random.Random(seed) if seed is not None else random.Random()

        chosen: list[CandidateUnit] = []
        used_chars: set[str] = set()
        used_melee = 0
        used_ranged = 0
        used_flex = 0
        reserved_tok_slots = 0
        deploy_summoner_cnt = 0

        def _can_fit(u: CandidateUnit) -> bool:
            if u.char_id in used_chars:
                return False
            t_need = _token_slot_need(u)
            if fill_deploy_limit and t_need > 0 and deploy_summoner_cnt >= 1:
                return False
            if len(chosen) >= limit:
                return False
            tk = _tile_kind(u)
            # Every unit must have at least one legal tile of its type on this map
            if tk == "MELEE" and (melee_only_cap + all_tile_cap) < 1:
                return False
            if tk == "RANGED" and (ranged_only_cap + all_tile_cap) < 1:
                return False
            # Core starting formation (first `deploy_limit` slots) respects physical simultaneous tile counts;
            # Reserve/bench slots (#deploy_limit+1..#12) rotate in via swap-out & dynamic redeployment!
            if len(chosen) < min(deploy_limit, total_tile_cap):
                nm = used_melee + (1 if tk == "MELEE" else 0)
                nr = used_ranged + (1 if tk == "RANGED" else 0)
                nf = used_flex + (1 if tk == "FLEX" else 0)
                if nm > melee_only_cap + all_tile_cap:
                    return False
                if nr > ranged_only_cap + all_tile_cap:
                    return False
                if nm + nr + nf > total_tile_cap:
                    return False
            return True

        def _commit_unit(u: CandidateUnit) -> None:
            nonlocal used_melee, used_ranged, used_flex, reserved_tok_slots, deploy_summoner_cnt
            chosen.append(u)
            used_chars.add(u.char_id)
            tk = _tile_kind(u)
            if tk == "MELEE":
                used_melee += 1
            elif tk == "RANGED":
                used_ranged += 1
            else:
                used_flex += 1
            t_need = _token_slot_need(u)
            if t_need > 0:
                reserved_tok_slots += t_need
                deploy_summoner_cnt += 1

        # Build tactical role blueprint for full 12-operator squad (opening core + tactical reserve/helidrops)
        role_plan: list[str] = []
        if fill_deploy_limit:
            has_m = (melee_only_cap + all_tile_cap) >= 1
            has_r = (ranged_only_cap + all_tile_cap) >= 1
            en_s = stage.enemies
            high_def_or_boss = (en_s.max_def >= 650.0) or (en_s.boss_count > 0)
            heavy_dmg = (en_s.max_atk >= 450.0) or (en_s.boss_count > 0) or (en_s.ranged_enemy_count >= 4)
            if has_m and limit >= 3:
                role_plan.append("뱅가드")
            if has_m and limit >= 2:
                role_plan.append("탱커")
            if has_r and limit >= 3:
                role_plan.append("힐러")
            if has_r and limit >= 3:
                role_plan.append("대공/원딜" if (en_s.aerial_count > 0 or not high_def_or_boss) else "원거리/마딜")
            if has_m and limit >= 5:
                role_plan.append("근거리/딜러")
            if has_r and limit >= 5:
                role_plan.append("원거리/마딜" if role_plan[-2] == "대공/원딜" else "대공/원딜")
            if has_m and limit >= 6:
                role_plan.append("탱커" if (en_s.total_enemies >= 35 or en_s.boss_count > 0) else "근거리/딜러")
            if has_r and limit >= 7:
                role_plan.append("힐러" if heavy_dmg else ("원거리/마딜" if high_def_or_boss else "대공/원딜"))
            if has_m and limit >= 8 and stage.initial_cost <= 14:
                role_plan.append("뱅가드")
            # Tactical bench / swap-in / helidrop slots (#9..#12)
            if has_m and limit >= 9:
                role_plan.append("쾌속/헬드롭")
            if has_r and limit >= 10:
                role_plan.append("원거리/마딜" if high_def_or_boss else "대공/원딜")
            if has_m and limit >= 11:
                role_plan.append("근거리/딜러")
            if limit >= 12:
                role_plan.append("탱커" if (has_m and (en_s.boss_count > 0 or not has_r)) else ("힐러" if has_r else "근거리/딜러"))
            # Mildly vary flexible DPS role slots under higher exploration temperature
            if eff_temp >= 0.45 and len(role_plan) >= 6:
                flex_dps = [r for r in ("근거리/딜러", "원거리/마딜", "대공/원딜") if (r != "근거리/딜러" or has_m) and (r == "근거리/딜러" or has_r)]
                if len(flex_dps) >= 2:
                    for rp_i in range(4, len(role_plan)):
                        if role_plan[rp_i] in flex_dps and rng.random() < min(0.45, eff_temp * 0.4):
                            role_plan[rp_i] = rng.choice(flex_dps)

        role_by_lid: dict[str, str] = {u.loadout_id: _classify_unit_role(u.loadout) for u in shortlist}

        # Pre-commit user-requested required operators (never pruned or substituted!)
        locked_char_ids: set[str] = set()
        cur_eval: SquadSimplexEvaluation | None = None
        if required_loadouts:
            by_lid_all: dict[str, CandidateUnit] = {u.loadout_id: u for u in all_units}
            for req_lo in required_loadouts:
                if len(chosen) >= limit:
                    break
                cid = req_lo.operator.char_id
                if cid in used_chars:
                    continue
                cand_u = by_lid_all.get(req_lo.loadout_id)
                if cand_u is None:
                    sp_req = resolve_operator_spec(req_lo.operator, active_roster)
                    if not sp_req.available:
                        sp_req = resolve_operator_spec(req_lo.operator, UserRoster())
                    cap_req = compute_loadout_stage_capabilities(req_lo, stage, sp_req)
                    cand_u = CandidateUnit(loadout=req_lo, spec=sp_req, cap_vec=cap_req)
                role_tag_req = _classify_unit_role(cand_u.loadout)
                role_by_lid[cand_u.loadout_id] = role_tag_req
                _commit_unit(cand_u)
                locked_char_ids.add(cid)
                # Satisfy one matching role slot from `role_plan` so remaining picks complement locked ops
                if role_tag_req in role_plan:
                    role_plan.remove(role_tag_req)
            if chosen:
                cur_eval = self.model_manager.evaluate_squad(
                    ctx, np.stack([u.cap_vec for u in chosen], axis=0), mc_samples=1
                )

        # --- Phase 1: Role-balanced & bottleneck-focused greedy construction ---
        plan_cursor = 0
        while len(chosen) < limit:
            if (
                not fill_deploy_limit
                and cur_eval is not None
                and cur_eval.clear_prob >= target_prob
                and cur_eval.bottleneck_margin >= -0.02
            ):
                break

            deficits = np.zeros(NUM_GATES, dtype=np.float32)
            for m in active_gates:
                cur_r = cur_eval.gates[m].ratio if cur_eval is not None else 0.0
                target_r = 1.85 if fill_deploy_limit else 1.08
                deficits[m] = max(0.0, target_r - cur_r) * (0.6 + 0.4 * float(ctx.gate_demand[m]))
            if float(deficits.sum()) <= 1e-6:
                for m in active_gates:
                    deficits[m] = max(0.10, float(ctx.gate_demand[m]))

            desired_role = role_plan[plan_cursor] if plan_cursor < len(role_plan) else ""
            plan_cursor += 1
            eligible = [u for u in shortlist if _can_fit(u)]
            if not eligible:
                break

            if desired_role == "쾌속/헬드롭":
                role_filtered = [u for u in eligible if u.loadout.features.get("cap_frd", 0.0) >= 0.5]
            elif desired_role:
                role_filtered = [u for u in eligible if role_by_lid.get(u.loadout_id) == desired_role]
            else:
                role_filtered = []
            # Fallback for 탱커 -> any sturdy melee (block >= 2)
            if desired_role == "탱커" and not role_filtered:
                role_filtered = [
                    u for u in eligible
                    if _tile_kind(u) != "RANGED" and u.loadout.features.get("active_block", 0.0) >= 2.0
                ]
            pool = role_filtered if role_filtered else eligible

            proxy_scores: list[tuple[float, CandidateUnit]] = []
            for unit in pool:
                u_cost = max(0.5, unit.objective_cost(eval_cost_mode))
                raw_g = (unit.cap_vec @ w_phys.T) / tau_phys
                g_gain = raw_g if is_comfort else np.minimum(deficits + 0.35, raw_g)
                role_bonus = 0.0
                uf = unit.loadout.features
                if desired_role == "뱅가드":
                    role_bonus = 0.45 * uf.get("cap_dp_gen", 0.0) + max(0.0, (16.0 - float(unit.loadout.operator.cost)) * 0.04)
                elif desired_role == "탱커":
                    role_bonus = 0.25 * min(4.0, uf.get("active_block", 0.0)) + 0.25 * uf.get("cap_survivability", 0.0)
                elif desired_role == "힐러":
                    is_true_med = 1.0 if unit.loadout.operator.profession == "MEDIC" else 0.0
                    role_bonus = 0.75 * is_true_med + 0.35 * uf.get("active_is_heal", 0.0)
                elif desired_role == "대공/원딜":
                    role_bonus = 0.35 * uf.get("air_priority", 0.0)
                elif desired_role == "원거리/마딜":
                    role_bonus = 0.35 * max(uf.get("cap_arts", 0.0), uf.get("cap_true", 0.0), uf.get("cap_elemental", 0.0))
                score = (float(np.dot(g_gain, deficits + 0.20)) + role_bonus) / (u_cost ** proxy_cost_exp)
                if eff_temp > 1e-6:
                    # Mild Gaussian jitter widens which strong alternatives enter the Simplex top-k pool
                    score *= max(0.25, 1.0 + rng.gauss(0.0, 0.14 * eff_temp))
                proxy_scores.append((score, unit))
            if not proxy_scores:
                break
            proxy_scores.sort(key=lambda pair: pair[0], reverse=True)
            cand_k = 6 if eff_temp <= 1e-6 else min(len(proxy_scores), 6 + int(round(10 * min(1.0, eff_temp))))
            top_cands = [u for _, u in proxy_scores[:cand_k]]

            evaluated_cands: list[tuple[float, CandidateUnit, SquadSimplexEvaluation]] = []
            cur_bot = cur_eval.bottleneck_margin if cur_eval is not None else -1.5
            cur_prob = cur_eval.clear_prob if cur_eval is not None else 0.0

            for cand in top_cands:
                c_cost = max(0.5, cand.objective_cost(eval_cost_mode))
                trial = [*chosen, cand]
                caps_mat = np.stack([u.cap_vec for u in trial], axis=0)
                ev = self.model_manager.evaluate_squad(ctx, caps_mat, mc_samples=1)
                margin_gain = ev.bottleneck_margin - cur_bot
                prob_gain = ev.clear_prob - cur_prob
                rem_def = sum(max(0.0, 1.0 - ev.gates[m].ratio) for m in active_gates)
                prev_def = sum(max(0.0, 1.0 - cur_eval.gates[m].ratio) for m in active_gates) if cur_eval else float(len(active_gates))
                def_gain = max(0.0, prev_def - rem_def)
                total_gate_sum = sum(float(ev.gates[m].ratio) * float(ctx.gate_demand[m]) for m in active_gates)
                if fill_deploy_limit:
                    val = (0.45 * margin_gain + 0.30 * def_gain + 0.45 * prob_gain + 0.12 * total_gate_sum) / (
                        c_cost ** eval_cost_exp
                    )
                else:
                    val = (0.55 * margin_gain + 0.45 * def_gain) / (c_cost ** eval_cost_exp)
                    if ev.clear_prob >= target_prob and ev.bottleneck_margin >= 0.0:
                        val += 0.35 / max(1.0, c_cost)
                evaluated_cands.append((val, cand, ev))

            if not evaluated_cands:
                break
            evaluated_cands.sort(key=lambda item: item[0], reverse=True)
            best_unit, best_eval = _sample_scored_candidate(
                [(v, (c, e)) for v, c, e in evaluated_cands],
                eff_temp,
                rng,
            )
            _commit_unit(best_unit)
            cur_eval = best_eval

        if not chosen and shortlist:
            _commit_unit(min(shortlist, key=lambda u: u.objective_cost(eval_cost_mode)))

        # --- Phase 2: Pruning redundant operators (ONLY in explicit minimal-count mode!) ---
        if (not fill_deploy_limit) and len(chosen) > 1:
            changed = True
            while changed and len(chosen) > 1:
                changed = False
                order = sorted(range(len(chosen)), key=lambda i: chosen[i].objective_cost(eval_cost_mode), reverse=True)
                for idx in order:
                    if chosen[idx].char_id in locked_char_ids:
                        continue
                    trial = [u for j, u in enumerate(chosen) if j != idx]
                    ev = self.model_manager.evaluate_squad(
                        ctx, np.stack([u.cap_vec for u in trial], axis=0), mc_samples=1
                    )
                    if ev.clear_prob >= target_prob and ev.bottleneck_margin >= -0.02:
                        chosen = trial
                        cur_eval = ev
                        changed = True
                        break

        # --- Phase 3: Lower-spec substitution (ONLY for low-spec / accessibility modes, preserving squad size!) ---
        if not is_comfort:
            cheaper_pool = sorted(shortlist, key=lambda u: u.objective_cost(eval_cost_mode))
            for i in range(len(chosen)):
                cur_u = chosen[i]
                if cur_u.char_id in locked_char_ids:
                    continue
                # Under exploration temperature, keep sampled diversity instead of collapsing every slot to the single cheapest unit
                if eff_temp > 1e-6 and rng.random() < min(0.85, eff_temp * 1.15):
                    continue
                cur_c = cur_u.objective_cost(eval_cost_mode)
                cur_role = role_by_lid.get(cur_u.loadout_id, "")
                cur_tk = _tile_kind(cur_u)
                other_chars = {u.char_id for j, u in enumerate(chosen) if j != i}
                cands = [
                    u
                    for u in cheaper_pool
                    if u.objective_cost(eval_cost_mode) < cur_c - 0.15
                    and u.char_id not in other_chars
                    and (not fill_deploy_limit or (_tile_kind(u) == cur_tk and role_by_lid.get(u.loadout_id, "") == cur_role and _token_slot_need(u) <= _token_slot_need(cur_u)))
                ]
                cur_norm = float(np.linalg.norm(cur_u.cap_vec)) + 1e-6
                cands.sort(
                    key=lambda u: (
                        u.objective_cost(eval_cost_mode)
                        - 1.8 * float(np.dot(u.cap_vec, cur_u.cap_vec) / (cur_norm * (float(np.linalg.norm(u.cap_vec)) + 1e-6)))
                    )
                )
                for cand in cands[:12]:
                    trial = list(chosen)
                    trial[i] = cand
                    ev = self.model_manager.evaluate_squad(
                        ctx, np.stack([u.cap_vec for u in trial], axis=0), mc_samples=1
                    )
                    if ev.clear_prob >= target_prob and ev.bottleneck_margin >= -0.02:
                        chosen[i] = cand
                        cur_eval = ev
                        break

        # Top up remaining squad slots up to `limit` (12 by default) after Phase 3 substitutions
        if fill_deploy_limit:
            used_chars = {u.char_id for u in chosen}
            used_melee = sum(1 for u in chosen if _tile_kind(u) == "MELEE")
            used_ranged = sum(1 for u in chosen if _tile_kind(u) == "RANGED")
            used_flex = sum(1 for u in chosen if _tile_kind(u) == "FLEX")
            reserved_tok_slots = sum(_token_slot_need(u) for u in chosen)
            deploy_summoner_cnt = sum(1 for u in chosen if _token_slot_need(u) > 0)
            while len(chosen) < limit:
                eligible = [u for u in shortlist if _can_fit(u)]
                if not eligible:
                    break
                best_extra = max(
                    eligible,
                    key=lambda u: float(np.dot((u.cap_vec @ w_phys.T) / tau_phys, ctx.gate_demand + 0.15))
                    / (max(0.5, u.objective_cost(eval_cost_mode)) ** proxy_cost_exp),
                )
                _commit_unit(best_extra)

        final_eval = self.model_manager.evaluate_squad(
            ctx, np.stack([u.cap_vec for u in chosen], axis=0), mc_samples=mc_samples
        )
        members = self._build_member_summaries(ctx, chosen, final_eval, cost_mode=eval_cost_mode)
        placements = recommend_tile_placements(
            stage,
            members,
            placement_model=self.placement_model_manager,
            beam_width=3 if self.placement_model_manager.is_stage_supported(stage.stage_id) else 1,
        )
        sim_verified_stars = -1
        retreat_policies: dict[tuple[int, int], str] = {}
        skill_timings: dict[tuple[int, int], str] = {}
        redeploy_targets: dict[tuple[int, int], TilePlacementHint] = {}

        # Fast simulator verification & tactical refinement when local level JSON is available
        if verify_with_sim and fill_deploy_limit and placements:
            try:
                from src.sim.battle_sim import (
                    compute_default_deploy_order,
                    optimize_placements_with_simulator,
                    simulate_stage_battle,
                )

                lvl_json = self.stage_repo.load_level_json_for_stage(stage.stage_id)
                if lvl_json is not None:
                    ordered_pl = compute_default_deploy_order(
                        stage, placements, level_json=lvl_json, roster=active_roster
                    )
                    sim0 = simulate_stage_battle(
                        stage,
                        ordered_pl,
                        level_json=lvl_json,
                        roster=active_roster,
                        respect_input_order=True,
                    )
                    placements = ordered_pl
                    sim_verified_stars = int(sim0.stars)
                    if sim0.stars < 3:
                        opt = optimize_placements_with_simulator(
                            stage,
                            ordered_pl,
                            level_json=lvl_json,
                            roster=active_roster,
                            max_evals=24,
                            placement_model=self.placement_model_manager,
                        )
                        if opt.final_stars > sim0.stars or opt.total_score > 0.0:
                            placements = opt.placements
                            sim_verified_stars = int(opt.final_stars)
                            retreat_policies = dict(opt.retreat_policies)
                            skill_timings = dict(opt.skill_timings)
                            redeploy_targets = dict(opt.redeploy_targets)

                    # Fallback 1: if pure_spec/cost-penalized squad failed 3★ in sim, retry with comfort_full
                    if sim_verified_stars < 3 and cost_mode != "comfort_full":
                        alt_rec = self.find_min_spec_squad(
                            stage,
                            roster=active_roster,
                            target_prob=target_prob,
                            max_squad_size=max_squad_size,
                            max_rarity=max_rarity,
                            cost_mode="comfort_full",
                            mc_samples=mc_samples,
                            fill_deploy_limit=fill_deploy_limit,
                            verify_with_sim=True,
                            required_loadouts=required_loadouts,
                        )
                        if alt_rec.sim_verified_stars > sim_verified_stars:
                            return alt_rec

                    # Fallback 2: for tight low-man challenges (<=4 ops) still below 3★, search sim-verified partner swaps
                    if sim_verified_stars < 3 and 1 <= len(chosen) <= 4:
                        unlocked_slots = [
                            i for i, u in enumerate(chosen) if u.char_id not in locked_char_ids
                        ]
                        if unlocked_slots:
                            comfort_pool = self._select_shortlist(
                                ctx, all_units, max_rarity=max_rarity, cost_mode="comfort_full"
                            )
                            used_now = {u.char_id for u in chosen}
                            # Deduplicate pool by char_id, keeping highest-scoring loadout per operator
                            best_by_char: dict[str, tuple[float, CandidateUnit]] = {}
                            for cu in comfort_pool:
                                if cu.char_id in used_now:
                                    continue
                                raw_sc = float(
                                    np.dot((cu.cap_vec @ w_phys.T) / tau_phys, ctx.gate_demand + 0.15)
                                )
                                prev = best_by_char.get(cu.char_id)
                                if prev is None or raw_sc > prev[0]:
                                    best_by_char[cu.char_id] = (raw_sc, cu)

                            ranked_alts = [
                                cu
                                for _, cu in sorted(
                                    best_by_char.values(), key=lambda x: x[0], reverse=True
                                )
                            ]

                            # Prefer swapping the lowest-power unlocked slot first
                            unlocked_slots.sort(
                                key=lambda idx: float(
                                    np.dot(
                                        (chosen[idx].cap_vec @ w_phys.T) / tau_phys,
                                        ctx.gate_demand + 0.15,
                                    )
                                )
                            )
                            tried = 0
                            for slot_idx in unlocked_slots:
                                if sim_verified_stars >= 3 or tried >= 6:
                                    break
                                other_units = [u for j, u in enumerate(chosen) if j != slot_idx]
                                need_melee = (melee_only_cap + all_tile_cap) >= 1 and not any(
                                    _tile_kind(u) in ("MELEE", "FLEX") for u in other_units
                                )
                                slot_alts = sorted(
                                    ranked_alts,
                                    key=lambda cu: (
                                        1 if (need_melee and _tile_kind(cu) in ("MELEE", "FLEX")) else 0,
                                        float(cu.loadout.features.get("self_sustain", 0.0))
                                        + 0.4 * float(cu.loadout.features.get("block_score", 0.0)),
                                        float(
                                            np.dot(
                                                (cu.cap_vec @ w_phys.T) / tau_phys,
                                                ctx.gate_demand + 0.15,
                                            )
                                        ),
                                    ),
                                    reverse=True,
                                )
                                for alt_u in slot_alts[:6]:
                                    if tried >= 6:
                                        break
                                    tk_alt = _tile_kind(alt_u)
                                    if tk_alt == "MELEE" and (melee_only_cap + all_tile_cap) < 1:
                                        continue
                                    if tk_alt == "RANGED" and (ranged_only_cap + all_tile_cap) < 1:
                                        continue
                                    tried += 1
                                    cand_chosen = list(chosen)
                                    cand_chosen[slot_idx] = alt_u
                                    cand_eval = self.model_manager.evaluate_squad(
                                        ctx,
                                        np.stack([u.cap_vec for u in cand_chosen], axis=0),
                                        mc_samples=mc_samples,
                                    )
                                    cand_members = self._build_member_summaries(
                                        ctx, cand_chosen, cand_eval, cost_mode=eval_cost_mode
                                    )
                                    cand_pl = recommend_tile_placements(
                                        stage,
                                        cand_members,
                                        placement_model=self.placement_model_manager,
                                        beam_width=(
                                            3
                                            if self.placement_model_manager.is_stage_supported(
                                                stage.stage_id
                                            )
                                            else 1
                                        ),
                                    )
                                    cand_pl = compute_default_deploy_order(
                                        stage, cand_pl, level_json=lvl_json, roster=active_roster
                                    )
                                    cand_opt = optimize_placements_with_simulator(
                                        stage,
                                        cand_pl,
                                        level_json=lvl_json,
                                        roster=active_roster,
                                        max_evals=18,
                                        placement_model=self.placement_model_manager,
                                    )
                                    if int(cand_opt.final_stars) > sim_verified_stars:
                                        chosen = cand_chosen
                                        final_eval = cand_eval
                                        members = cand_members
                                        placements = cand_opt.placements
                                        sim_verified_stars = int(cand_opt.final_stars)
                                        retreat_policies = dict(cand_opt.retreat_policies)
                                        skill_timings = dict(cand_opt.skill_timings)
                                        redeploy_targets = dict(cand_opt.redeploy_targets)
                                        if sim_verified_stars >= 3:
                                            break
            except Exception:
                pass

        total_cost = round(sum(m.spec_cost for m in members), 2)
        avg_rar = round(sum(m.loadout.operator.rarity for m in members) / max(1, len(members)), 2)

        return MinSpecRecommendation(
            stage_id=stage.stage_id,
            stage_code=stage.code,
            stage_name=stage.name,
            members=members,
            placements=placements,
            evaluation=final_eval,
            total_spec_cost=total_cost,
            avg_rarity=avg_rar,
            sim_verified_stars=sim_verified_stars,
            retreat_policies=retreat_policies,
            skill_timings=skill_timings,
            redeploy_targets=redeploy_targets,
        )

    def evaluate_custom_squad(
        self,
        stage: StageProfile,
        squad_members: Sequence[ClearSquadMember],
        *,
        mc_samples: int = 6,
    ) -> tuple[SquadSimplexEvaluation, list[RecommendedSquadMember], list[TilePlacementHint]]:
        """Evaluate any arbitrary user squad on a stage using the trained Transformer."""
        ctx = build_stage_physics_context(stage)
        units: list[CandidateUnit] = []
        from src.core.roster import RosterEntry

        for sm in squad_members:
            lo = self._loadout_by_id.get(sm.loadout_id)
            if lo is None:
                continue
            r = UserRoster()
            r.entries[lo.operator.char_id] = RosterEntry(
                char_id=lo.operator.char_id, owned=True, phase=sm.phase, level=sm.level
            )
            spec = resolve_operator_spec(lo.operator, r)
            cap = compute_loadout_stage_capabilities(lo, stage, spec)
            units.append(CandidateUnit(loadout=lo, spec=spec, cap_vec=cap))

        if not units:
            empty_cap = np.zeros((1, CAP_DIM), dtype=np.float32)
            ev = self.model_manager.evaluate_squad(ctx, empty_cap, mc_samples=1)
            return ev, [], []

        ev = self.model_manager.evaluate_squad(
            ctx, np.stack([u.cap_vec for u in units], axis=0), mc_samples=mc_samples
        )
        members = self._build_member_summaries(ctx, units, ev)
        placements = recommend_tile_placements(
            stage,
            members,
            placement_model=self.placement_model_manager,
            beam_width=3 if self.placement_model_manager.is_stage_supported(stage.stage_id) else 1,
        )
        return ev, members, placements

    def _resolve_loadout_units(
        self,
        stage: StageProfile,
        loadouts: Sequence[OperatorLoadout],
        roster: UserRoster | None = None,
    ) -> tuple[StagePhysicsContext, list[CandidateUnit]]:
        """Resolve stage capability vectors for arbitrary user-selected loadouts."""
        ctx = build_stage_physics_context(stage)
        active_roster = roster or UserRoster()
        fallback_roster = UserRoster()
        units: list[CandidateUnit] = []
        seen_chars: set[str] = set()
        for lo in loadouts:
            cid = lo.operator.char_id
            if cid in seen_chars:
                continue
            seen_chars.add(cid)
            spec = resolve_operator_spec(lo.operator, active_roster)
            if not spec.available:
                # User explicitly selected this operator; fall back to default max spec
                spec = resolve_operator_spec(lo.operator, fallback_roster)
            cap = compute_loadout_stage_capabilities(lo, stage, spec)
            units.append(CandidateUnit(loadout=lo, spec=spec, cap_vec=cap))
        return ctx, units

    def evaluate_loadouts(
        self,
        stage: StageProfile,
        loadouts: Sequence[OperatorLoadout],
        *,
        roster: UserRoster | None = None,
        cost_mode: str = "pure_spec",
        mc_samples: int = 3,
    ) -> tuple[SquadSimplexEvaluation, list[RecommendedSquadMember], float, float]:
        """Evaluate a custom list of `OperatorLoadout`s without modifying placements."""
        ctx, units = self._resolve_loadout_units(stage, loadouts, roster)
        if not units:
            empty_cap = np.zeros((1, CAP_DIM), dtype=np.float32)
            ev = self.model_manager.evaluate_squad(ctx, empty_cap, mc_samples=1)
            return ev, [], 0.0, 0.0
        ev = self.model_manager.evaluate_squad(
            ctx, np.stack([u.cap_vec for u in units], axis=0), mc_samples=mc_samples
        )
        members = self._build_member_summaries(ctx, units, ev, cost_mode=cost_mode)
        total_cost = round(sum(m.spec_cost for m in members), 2)
        avg_rar = round(sum(m.loadout.operator.rarity for m in members) / max(1, len(members)), 2)
        return ev, members, total_cost, avg_rar

    def recommend_placements_for_loadouts(
        self,
        stage: StageProfile,
        loadouts: Sequence[OperatorLoadout],
        *,
        roster: UserRoster | None = None,
        cost_mode: str = "pure_spec",
        mc_samples: int = 6,
    ) -> MinSpecRecommendation:
        """Compute optimal tile placements & simplex evaluation for a user-prepared squad."""
        ev, members, total_cost, avg_rar = self.evaluate_loadouts(
            stage,
            loadouts,
            roster=roster,
            cost_mode=cost_mode,
            mc_samples=mc_samples,
        )
        placements = recommend_tile_placements(
            stage,
            members,
            placement_model=self.placement_model_manager,
            beam_width=3 if self.placement_model_manager.is_stage_supported(stage.stage_id) else 1,
        )
        return MinSpecRecommendation(
            stage_id=stage.stage_id,
            stage_code=stage.code,
            stage_name=stage.name,
            members=members,
            placements=placements,
            evaluation=ev,
            total_spec_cost=total_cost,
            avg_rarity=avg_rar,
        )

    def generate_experiment_queries(
        self,
        records: Sequence[ClearRecord],
        *,
        roster: UserRoster | None = None,
        current_stage: StageProfile | None = None,
        top_k: int = 5,
        max_stages: int = 7,
    ) -> list[ActiveExperimentQuery]:
        """Select the highest-information-gain `(Stage, Squad)` real-play experiments right now."""
        active_roster = roster or UserRoster()

        # Build diverse candidate stage list: current stage + curated benchmark stages (preferring cached)
        stages: list[StageProfile] = []
        seen_ids: set[str] = set()
        if current_stage is not None:
            stages.append(current_stage)
            seen_ids.add(current_stage.stage_id)

        # Resolve curated codes through StageRepository safely (skip any 404/network error gracefully)
        for code in CURATED_BENCHMARK_CODES:
            if len(stages) >= max_stages:
                break
            try:
                st = self.stage_repo.load_stage(code)
            except Exception:
                continue
            if st.stage_id in seen_ids:
                continue
            stages.append(st)
            seen_ids.add(st.stage_id)

        if not stages:
            return []

        # Precompute recorded stage vectors & tested squad signatures for novelty + deduplication
        tested_stage_vecs: list[np.ndarray] = []
        tested_sigs: set[tuple[str, tuple[str, ...]]] = set()
        stage_record_counts: dict[str, int] = {}
        for rec in records:
            stage_record_counts[rec.stage_id] = stage_record_counts.get(rec.stage_id, 0) + 1
            sig = (rec.stage_id, tuple(sorted(m.loadout_id for m in rec.squad)))
            tested_sigs.add(sig)
            try:
                ost = self.stage_repo.load_stage(rec.stage_id)
                tested_stage_vecs.append(ost.to_feature_vector())
            except Exception:
                pass

        queries: list[ActiveExperimentQuery] = []
        for st in stages:
            st_vec = st.to_feature_vector()
            # Novelty in [0.15, 1.0]: higher for stages whose archetype hasn't been tested yet
            if tested_stage_vecs:
                max_sim = max(float(np.clip(np.dot(st_vec, tv), 0.0, 1.0)) for tv in tested_stage_vecs)
                novelty = float(np.clip(1.0 - 0.75 * (max_sim ** 2), 0.18, 1.0))
                if stage_record_counts.get(st.stage_id, 0) == 0:
                    novelty = min(1.0, novelty + 0.15)
            else:
                # Cold start: reward rich multi-gate stages slightly more so early tests calibrate multiple axes!
                ctx_tmp = build_stage_physics_context(st)
                active_cnt = int(np.sum(ctx_tmp.gate_demand > 0.25))
                novelty = float(np.clip(0.55 + 0.09 * active_cnt, 0.55, 1.0))

            # Probe 1: Minimum-Spec Frontier Squad (right around P ≈ 0.55-0.62)
            rec_frontier = self.find_min_spec_squad(
                st, roster=active_roster, target_prob=0.56, mc_samples=8, fill_deploy_limit=False, verify_with_sim=False
            )
            probes: list[tuple[str, list[RecommendedSquadMember], SquadSimplexEvaluation, list[TilePlacementHint]]] = [
                ("최저 스펙 검증", rec_frontier.members, rec_frontier.evaluation, rec_frontier.placements)
            ]

            # Probe 2: 1-Step Lower-Spec Boundary Probe (drop 1 unit from frontier -> tests exact lower bound!)
            if len(rec_frontier.members) >= 2:
                ctx, all_units = self._get_stage_candidates(st, active_roster)
                unit_by_lid = {u.loadout_id: u for u in all_units}
                best_sub = None
                best_dist = 999.0
                for drop_i in range(len(rec_frontier.members)):
                    sub_m = [m for j, m in enumerate(rec_frontier.members) if j != drop_i]
                    sub_u = [unit_by_lid[m.loadout.loadout_id] for m in sub_m if m.loadout.loadout_id in unit_by_lid]
                    if not sub_u:
                        continue
                    sub_ev = self.model_manager.evaluate_squad(
                        ctx, np.stack([u.cap_vec for u in sub_u], axis=0), mc_samples=8
                    )
                    dist = abs(sub_ev.clear_prob - 0.45)
                    if dist < best_dist:
                        best_dist = dist
                        best_sub = (sub_u, sub_ev)
                if best_sub is not None:
                    sub_u, sub_ev = best_sub
                    sub_members = self._build_member_summaries(ctx, sub_u, sub_ev)
                    probes.append(
                        (
                            "경계 하한 검증",
                            sub_members,
                            sub_ev,
                            recommend_tile_placements(st, sub_members),
                        )
                    )

            # Probe 3: Low-Rarity Alternative Axis Probe (<= 4★ budget squad)
            rec_budget = self.find_min_spec_squad(
                st, roster=active_roster, target_prob=0.52, max_rarity=4, mc_samples=8, fill_deploy_limit=False, verify_with_sim=False
            )
            probes.append(
                ("저성(≤4★) 경계 검증", rec_budget.members, rec_budget.evaluation, rec_budget.placements)
            )

            seen_stage_sigs: set[tuple[str, ...]] = set()
            for probe_kind, members, ev, placements in probes:
                if not members:
                    continue
                sig_m = tuple(sorted(m.loadout.loadout_id for m in members))
                if (st.stage_id, sig_m) in tested_sigs or sig_m in seen_stage_sigs:
                    continue
                seen_stage_sigs.add(sig_m)

                # Information Gain = Boundary Proximity (P≈0.5) + MC Uncertainty + Stage Diversity
                b_prox = max(0.0, 1.0 - 2.0 * abs(ev.clear_prob - 0.50))
                unc_norm = min(1.0, ev.uncertainty / 0.16)
                info_gain = 0.48 * b_prox + 0.27 * unc_norm + 0.25 * novelty

                bot_gate = ev.gates[ev.bottleneck_gate_idx]
                vert_txt = (
                    f"{bot_gate.top_vertices[0][0]} 꼭짓점({bot_gate.top_vertices[0][1]:g})"
                    if bot_gate.top_vertices
                    else bot_gate.gate_name
                )
                reason = (
                    f"병목 관문 [{bot_gate.gate_name}] 비율 {bot_gate.ratio:.2f}/1.00 "
                    f"(예측 {ev.clear_prob*100:.0f}% ± {ev.uncertainty*100:.0f}%) · "
                    f"{vert_txt} 경계면 실측 필요"
                )
                qid = hashlib.md5(f"{st.stage_id}|{'|'.join(sig_m)}".encode("utf-8")).hexdigest()[:10]
                queries.append(
                    ActiveExperimentQuery(
                        query_id=qid,
                        stage_id=st.stage_id,
                        stage_code=st.code,
                        stage_name=st.name,
                        members=members,
                        placements=placements,
                        evaluation=ev,
                        total_spec_cost=round(sum(m.spec_cost for m in members), 2),
                        info_gain=round(info_gain, 4),
                        boundary_proximity=round(b_prox, 3),
                        stage_novelty=round(novelty, 3),
                        probe_kind=probe_kind,
                        reason_kr=reason,
                    )
                )

        # Sort by info_gain descending, preferring at most 2 probes per stage so the queue is diverse!
        queries.sort(key=lambda q: q.info_gain, reverse=True)
        selected: list[ActiveExperimentQuery] = []
        per_stage: dict[str, int] = {}
        for q in queries:
            if per_stage.get(q.stage_id, 0) >= 2:
                continue
            selected.append(q)
            per_stage[q.stage_id] = per_stage.get(q.stage_id, 0) + 1
            if len(selected) >= top_k:
                break
        return selected


def can_place_loadout_on_cell(
    loadout: OperatorLoadout,
    cell: StageTileCell,
) -> tuple[bool, str]:
    """Validate whether `loadout` can legally be deployed on `cell`."""
    bt = cell.buildable_type
    if bt == "NONE":
        return False, "배치할 수 없는 타일입니다."
    f = loadout.features
    is_ranged = f.get("is_ranged", 0.0) >= 0.5
    can_high_melee = f.get("high_ground_melee", 0.0) >= 0.5
    if is_ranged and bt not in ("RANGED", "ALL"):
        return False, f"{loadout.operator.name}은(는) 원거리 오퍼레이터라 근거리 타일에 배치할 수 없습니다."
    if not is_ranged and bt not in ("MELEE", "ALL") and not (can_high_melee and bt == "RANGED"):
        return False, f"{loadout.operator.name}은(는) 근거리 오퍼레이터라 고지대 타일에 배치할 수 없습니다."
    return True, ""


def create_manual_placement_hint(
    stage: StageProfile,
    loadout: OperatorLoadout,
    row: int,
    col: int,
    direction: int,
    *,
    roster: UserRoster | None = None,
    reason: str = "사용자 직접 배치",
) -> TilePlacementHint:
    """Build a `TilePlacementHint` with exact rotated attack/skill range cells for manual placement."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if not (0 <= row < rows and 0 <= col < cols):
        raise ValueError(f"타일 좌표 범위 초과: ({row}, {col})")

    eff_phase = loadout.operator.max_phase
    no_skill = False
    if roster is not None:
        spec = resolve_operator_spec(loadout.operator, roster)
        if spec.available:
            eff_phase = spec.phase
            no_skill = (spec.skill_slot_override == 0)

    d_idx = int(direction) % 4
    base_offs, skill_offs, base_rid, skill_lbl = get_loadout_range_offsets(loadout, phase=eff_phase)
    if no_skill:
        skill_offs = base_offs
        skill_lbl = "평타"
    has_distinct_skill = set(skill_offs) != set(base_offs)
    b_cells = project_range_to_grid(row, col, d_idx, base_offs, rows, cols)
    s_cells = (
        project_range_to_grid(row, col, d_idx, skill_offs, rows, cols)
        if has_distinct_skill
        else b_cells
    )
    return TilePlacementHint(
        row=row,
        col=col,
        direction=d_idx,
        loadout=loadout,
        role_tag=_classify_unit_role(loadout),
        reason=reason,
        base_range_cells=tuple(b_cells),
        skill_range_cells=tuple(s_cells),
        base_range_id=base_rid,
        skill_range_label=skill_lbl,
        is_token=False,
        uses_deploy_limit=True,
    )


def recommend_tile_placements(
    stage: StageProfile,
    members: Sequence[RecommendedSquadMember],
    *,
    danger_map: StageDangerMap | None = None,
    placement_model: PlacementModelManager | None = None,
    use_transformer: bool = True,
    beam_width: int = 1,
    pre_placed_hints: Sequence[TilePlacementHint] | None = None,
) -> list[TilePlacementHint]:
    """Assign optimal `(row, col, direction)` tiles using exact ranges, Danger Zone & Placement Transformer."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows == 0 or cols == 0 or not members:
        return []

    dmap = danger_map if danger_map is not None else compute_stage_danger_map(stage)
    routes = stage.routes_preview or infer_ground_routes_from_grid(grid)
    ground_routes = [rt for rt in routes if rt.motion_mode != "FLY"]
    fly_routes = [rt for rt in routes if rt.motion_mode == "FLY"]

    # Precompute tile metadata: route hits, goals, spawns, holes
    ground_hits = np.zeros((rows, cols), dtype=np.float32)
    fly_hits = np.zeros((rows, cols), dtype=np.float32)
    goal_cells: list[tuple[int, int]] = []
    spawn_cells: list[tuple[int, int]] = []
    hole_cells: list[tuple[int, int]] = []

    for r in range(rows):
        for c in range(cols):
            tk = grid[r][c].tile_key
            if tk in ("tile_end", "tile_end_cooperate", "tile_act6fun_end"):
                goal_cells.append((r, c))
            elif tk in ("tile_start", "tile_ftstart", "tile_flystart", "tile_start_cooperate"):
                spawn_cells.append((r, c))
            elif tk == "tile_hole":
                hole_cells.append((r, c))
            for rt in ground_routes:
                if route_passes_cell(rt, c, r):
                    ground_hits[r, c] += 1.0
            for rt in fly_routes:
                if route_passes_cell(rt, c, r):
                    fly_hits[r, c] += 1.0

    def _min_dist(r: int, c: int, targets: list[tuple[int, int]]) -> float:
        if not targets:
            return 4.0
        return float(min(abs(r - tr) + abs(c - tc) for tr, tc in targets))

    # Place Melee/Tank/Vanguard/Shift FIRST so Healers & Ranged can position using their exact ranges!
    def _placement_priority(m: RecommendedSquadMember) -> int:
        if m.role_tag in ("탱커", "강제이동"):
            return 0
        if m.role_tag in ("뱅가드", "근거리/딜러"):
            return 1
        if m.role_tag in ("대공/원딜", "원거리/마딜"):
            return 2
        return 3  # 힐러 last so their exact medic range grid covers placed frontline

    ordered = sorted(members, key=_placement_priority)
    used_tiles: set[tuple[int, int]] = set()
    melee_placed: set[tuple[int, int]] = set()
    ranged_placed: set[tuple[int, int]] = set()
    melee_engage_tiles: set[tuple[int, int]] = set()
    all_placed: set[tuple[int, int]] = set()
    hole_set: set[tuple[int, int]] = set(hole_cells)
    hints: list[TilePlacementHint] = []

    # Optional Physics-Anchored Placement Transformer (Autoregressive Cross-Attention + Beam Search)
    ran_transformer = False
    if use_transformer:
        pm = placement_model if placement_model is not None else get_default_placement_manager()
        if (placement_model is not None) or pm.is_trained or (beam_width > 1):
            beams = pm.generate_beam_operator_placements(
                stage,
                members,
                danger_map=dmap,
                beam_width=max(1, int(beam_width)),
                pre_placed_hints=pre_placed_hints,
            )
            if beams:
                hints = list(beams[0].hints)
                for h_t in hints:
                    rc_t = (h_t.row, h_t.col)
                    used_tiles.add(rc_t)
                    all_placed.add(rc_t)
                    if h_t.loadout.features.get("is_ranged", 0.0) >= 0.5:
                        ranged_placed.add(rc_t)
                    else:
                        melee_placed.add(rc_t)
                ran_transformer = True

    # Map each ground tile -> upstream incoming tile(s) where hitbox-blocked enemies actually stop!
    upstream_of_tile: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for rt in ground_routes:
        pts_rt = rt.points
        if len(pts_rt) < 2:
            continue
        for i_pt in range(len(pts_rt) - 1):
            c0, r0 = int(round(pts_rt[i_pt][0])), int(round(pts_rt[i_pt][1]))
            c1, r1 = int(round(pts_rt[i_pt + 1][0])), int(round(pts_rt[i_pt + 1][1]))
            steps = max(abs(c1 - c0), abs(r1 - r0))
            if steps <= 0:
                continue
            prev_rc = (r0, c0)
            for s_k in range(1, steps + 1):
                frac = s_k / float(steps)
                cur_rc_pt = (int(round(r0 + (r1 - r0) * frac)), int(round(c0 + (c1 - c0) * frac)))
                if cur_rc_pt != prev_rc:
                    upstream_of_tile.setdefault(cur_rc_pt, set()).add(prev_rc)
                    prev_rc = cur_rc_pt

    for mem in ([] if ran_transformer else ordered):
        lo = mem.loadout
        f = lo.features
        is_ranged = f["is_ranged"] >= 0.5
        can_high_melee = f["high_ground_melee"] >= 0.5
        is_heal = mem.role_tag == "힐러"
        is_air = mem.role_tag == "대공/원딜"
        is_shift = mem.role_tag == "강제이동"
        is_tanky = (
            mem.role_tag == "탱커"
            or lo.operator.sub_profession_id == "unyield"
            or (lo.operator.max_hp >= 3000 and lo.operator.defense >= 480)
        )

        base_offs, skill_offs, base_rid, skill_lbl = get_loadout_range_offsets(lo, phase=mem.phase)
        has_distinct_skill = set(skill_offs) != set(base_offs)
        tok_spec = resolve_token_deploy_spec(lo)
        needs_in_range_summon_tile = bool(tok_spec is not None and tok_spec.must_be_in_owner_range)

        best_choice: tuple[int, int, int, list[tuple[int, int]], list[tuple[int, int]], str] | None = None
        best_score = -1e9

        for r in range(rows):
            for c in range(cols):
                if (r, c) in used_tiles:
                    continue
                cell = grid[r][c]
                bt = cell.buildable_type
                if bt == "NONE":
                    continue
                if is_ranged and bt not in ("RANGED", "ALL"):
                    continue
                if not is_ranged and bt not in ("MELEE", "ALL") and not (can_high_melee and bt == "RANGED"):
                    continue

                tk = cell.tile_key
                tile_base_sc = 0.0
                if tk in HAZARD_TILE_KEYS:
                    tile_base_sc -= 3.5
                if tk == "tile_healing":
                    tile_base_sc += 1.2
                elif tk == "tile_defup" and not is_ranged:
                    tile_base_sc += 1.6
                elif tk == "tile_gazebo" and is_air:
                    tile_base_sc += 2.4
                elif tk in ("tile_grass", "tile_reed", "tile_reedw", "tile_smog"):
                    tile_base_sc += 0.9

                # Danger Zone Survivability Avoidance & Frontline Threat Mitigation
                exp_here = dmap.exposure_at(r, c)
                threat_here = dmap.threat_at(r, c)
                if is_heal:
                    tile_base_sc -= exp_here * 2.8
                elif is_ranged:
                    tile_base_sc -= exp_here * 2.0
                    if exp_here >= 0.45 and any(abs(r - rr) + abs(c - rc) <= 1 for rr, rc in ranged_placed):
                        tile_base_sc -= 1.25
                elif not is_tanky:
                    tile_base_sc -= exp_here * 1.0
                else:
                    tile_base_sc += threat_here * 1.25 - exp_here * 0.20

                # Jointly evaluate all 4 facing directions using the operator's EXACT range_table grids!
                for d_idx in range(4):
                    b_cells = project_range_to_grid(r, c, d_idx, base_offs, rows, cols)
                    s_cells = (
                        project_range_to_grid(r, c, d_idx, skill_offs, rows, cols)
                        if has_distinct_skill
                        else b_cells
                    )
                    b_set = set(b_cells)
                    s_extra = [pt for pt in s_cells if pt not in b_set]
                    vx, vy = DIR_VECTORS[d_idx]

                    sc = tile_base_sc
                    reason = ""

                    # Small tie-breaker facing toward enemy spawns
                    if spawn_cells:
                        sr = sum(p[0] for p in spawn_cells) / len(spawn_cells)
                        sc_x = sum(p[1] for p in spawn_cells) / len(spawn_cells)
                        sc += 0.04 * (vx * (sc_x - c) + vy * (sr - r))

                    if is_shift and hole_set:
                        # Score how directly this operator's actual range hits road tiles adjacent to a hole
                        # and whether facing points toward/across the hole!
                        dh = _min_dist(r, c, hole_cells)
                        hits_hole = sum(1 for pt in b_cells if pt in hole_set)
                        road_in_rng = sum(float(ground_hits[nr, nc]) for nr, nc in b_cells)
                        if dh <= 1.1:
                            sc += 4.2 + hits_hole * 2.2 + road_in_rng * 0.9
                            reason = f"구멍 인접 낙사 포인트 (사거리 {len(b_cells)}칸)"
                        else:
                            sc += hits_hole * 1.5 + road_in_rng * 0.7 - dh * 0.35
                            reason = "적 이동 경로 강제이동 교란"
                    elif not is_ranged:
                        # Melee / Tank / Vanguard: sit on choke-point + score ACTUAL forward attack & skill tiles
                        gh = float(ground_hits[r, c])
                        dg = _min_dist(r, c, goal_cells)
                        choke_bonus = max(0.0, 2.2 - abs(dg - 2.3) * 0.55)
                        adj_high = sum(
                            1
                            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                            if 0 <= r + dr < rows
                            and 0 <= c + dc < cols
                            and grid[r + dr][c + dc].buildable_type in ("RANGED", "ALL")
                        )
                        spread_pen = sum(1.2 for mr, mc in melee_placed if abs(r - mr) + abs(c - mc) <= 1)
                        # Actual base & skill range coverage along incoming routes (and Danger Zone threat!)
                        rng_ground = sum(float(ground_hits[nr, nc]) for nr, nc in b_cells if (nr, nc) != (r, c))
                        sk_ground = sum(float(ground_hits[nr, nc]) for nr, nc in s_extra)
                        dz_base = sum(dmap.threat_at(nr, nc) for nr, nc in b_cells)
                        dz_sk = sum(dmap.threat_at(nr, nc) for nr, nc in s_extra)
                        ally_sk = (
                            sum(1.6 for pt in s_cells if pt in all_placed)
                            if (f["hybrid_healer"] >= 0.5 or f["active_is_heal"] >= 0.5)
                            else 0.0
                        )
                        sc += (
                            gh * 2.4
                            + choke_bonus
                            + adj_high * 0.35
                            + rng_ground * 0.55
                            + sk_ground * 0.28
                            + dz_base * 0.65
                            + dz_sk * 0.30
                            + ally_sk
                            - spread_pen * 0.5
                        )
                        if tk == "tile_defup":
                            reason = f"방어 룬 위 핵심 저지 ({base_rid})"
                        elif is_tanky and threat_here >= 0.60:
                            reason = f"위험 영역 요충지 선제 저지 ({base_rid})"
                        elif gh >= 2.0:
                            reason = f"적 경로 {int(gh)}개 교차 요충지 저지 ({base_rid})"
                        elif gh >= 1.0:
                            reason = f"지상 적 이동 경로 차단 ({base_rid})"
                        else:
                            reason = f"전선 측면 사거리({base_rid}) 지원"
                    elif is_heal:
                        # Healer: score ACTUAL rotated medic base & skill grid coverage of placed allies!
                        cov_m_base = sum(3.2 for pt in b_cells if pt in melee_placed)
                        cov_a_base = sum(1.3 for pt in b_cells if pt in all_placed)
                        cov_m_skill = sum(1.4 for pt in s_extra if pt in melee_placed)
                        cov_a_skill = sum(0.6 for pt in s_extra if pt in all_placed)
                        sc += cov_m_base + cov_a_base + cov_m_skill + cov_a_skill + (0.6 if tk in BUFF_TILE_KEYS else 0.0)
                        covered_n = sum(1 for pt in set(b_cells) | set(s_cells) if pt in all_placed)
                        safe_tag = " · 위험 회피" if exp_here <= 0.35 else ""
                        reason = (
                            f"사거리({base_rid}) 내 아군 {covered_n}명 치유 커버{safe_tag}"
                            if covered_n > 0
                            else f"중앙 고지대 치유 전개 ({base_rid})"
                        )
                    else:
                        # Ranged DPS / Anti-Air / Caster: score ACTUAL rotated attack & skill tiles over routes
                        # and focus preemptive firepower onto high-threat Danger Zones!
                        g_base = sum(float(ground_hits[nr, nc]) for nr, nc in b_cells)
                        a_base = sum(float(fly_hits[nr, nc]) for nr, nc in b_cells)
                        g_sk = sum(float(ground_hits[nr, nc]) for nr, nc in s_extra)
                        a_sk = sum(float(fly_hits[nr, nc]) for nr, nc in s_extra)
                        dz_base = sum(dmap.threat_at(nr, nc) for nr, nc in b_cells)
                        dz_sk = sum(dmap.threat_at(nr, nc) for nr, nc in s_extra)
                        blk_base = (
                            sum(1.7 for pt in b_cells if pt in melee_engage_tiles)
                            + sum(0.45 for pt in b_cells if pt in melee_placed)
                        )
                        blk_sk = (
                            sum(0.75 for pt in s_extra if pt in melee_engage_tiles)
                            + sum(0.20 for pt in s_extra if pt in melee_placed)
                        )
                        # Normalize mildly by sqrt(range size) so wide ranges still favor peak-density angles
                        if is_air and fly_routes:
                            sc += a_base * 2.4 + a_sk * 0.9 + g_base * 0.75 + g_sk * 0.30 + blk_base * 0.6 + dz_base * 0.70 + dz_sk * 0.30
                            reason = (
                                f"대공 룬·사거리({base_rid}) 비행 화력 집중"
                                if tk == "tile_gazebo"
                                else f"사거리({base_rid}) 비행 경로 대공 커버"
                            )
                        else:
                            sc += g_base * 1.15 + g_sk * 0.45 + a_base * 0.85 + a_sk * 0.35 + blk_base + blk_sk + dz_base * 0.95 + dz_sk * 0.42
                            sk_tag = f"→{skill_lbl}" if has_distinct_skill else ""
                            if dz_base >= 1.2:
                                safe_prefix = "안전 지대→" if exp_here <= 0.35 else ""
                                reason = f"{safe_prefix}위험 영역 선제 화력 집중 ({base_rid}{sk_tag})"
                            else:
                                reason = (
                                    f"사거리({base_rid}{sk_tag}) 저지선 집중 화력"
                                    if blk_base > 0
                                    else f"사거리({base_rid}{sk_tag}) 경로 커버"
                                )

                    if needs_in_range_summon_tile and tok_spec is not None:
                        # Bonus if owner's attack range contains prime deployable tiles for their summon (Tactician / Kal'tsit / Wis'adel)
                        t_pos = tok_spec.token.position
                        valid_bt = ("MELEE", "ALL") if t_pos == "MELEE" else (("RANGED", "ALL") if t_pos == "RANGED" else ("MELEE", "RANGED", "ALL"))
                        summon_spot_best = max(
                            (
                                float(ground_hits[nr, nc]) * 1.4 + 0.5
                                for nr, nc in b_cells
                                if (nr, nc) != (r, c)
                                and (nr, nc) not in used_tiles
                                and grid[nr][nc].buildable_type in valid_bt
                            ),
                            default=0.0,
                        )
                        sc += summon_spot_best * 0.9

                    if sc > best_score:
                        best_score = sc
                        best_choice = (r, c, d_idx, b_cells, s_cells, reason)

        if best_choice is None:
            # Reserve/bench fallback when all physical tiles of this type are already assigned:
            # pick the best legal tile as a swap-in target (dynamic redeploy picks open tiles live in sim!)
            fb_score = -1e9
            for r in range(rows):
                for c in range(cols):
                    bt = grid[r][c].buildable_type
                    if bt == "NONE":
                        continue
                    if is_ranged and bt not in ("RANGED", "ALL"):
                        continue
                    if not is_ranged and bt not in ("MELEE", "ALL") and not (can_high_melee and bt == "RANGED"):
                        continue
                    for d_idx in range(4):
                        b_cells = project_range_to_grid(r, c, d_idx, base_offs, rows, cols)
                        s_cells = project_range_to_grid(r, c, d_idx, skill_offs, rows, cols) if has_distinct_skill else b_cells
                        sc_fb = sum(float(ground_hits[nr, nc]) + float(fly_hits[nr, nc]) for nr, nc in b_cells)
                        if sc_fb > fb_score:
                            fb_score = sc_fb
                            best_choice = (r, c, d_idx, b_cells, s_cells, "교대 대기 (배치상한/타일 교대)")
        if best_choice is None:
            continue
        br, bc, facing, best_b_cells, best_s_cells, best_reason = best_choice
        used_tiles.add((br, bc))
        all_placed.add((br, bc))
        if not is_ranged:
            melee_placed.add((br, bc))
            up_set = upstream_of_tile.get((br, bc))
            if up_set:
                melee_engage_tiles.update(up_set)
            else:
                melee_engage_tiles.add((br, bc))
        else:
            ranged_placed.add((br, bc))

        hints.append(
            TilePlacementHint(
                row=br,
                col=bc,
                direction=facing,
                loadout=lo,
                role_tag=mem.role_tag,
                reason=best_reason,
                base_range_cells=tuple(best_b_cells),
                skill_range_cells=tuple(best_s_cells),
                base_range_id=base_rid,
                skill_range_label=skill_lbl,
                is_token=False,
                uses_deploy_limit=True,
            )
        )

    # --- Pass 2: Place Summons, Tactical Reinforcements, Traps & Support Devices ---
    # Respects exact `stage.character_limit`, token `position`, owner range constraints, and token `range_id`!
    remaining_slots = max(0, int(stage.character_limit) - len(hints))
    token_hints: list[TilePlacementHint] = []
    # Track placed summons/traps per owner to spread them across distinct lanes/chokepoints
    summon_placed: list[tuple[int, int]] = []

    for op_hint in list(hints):
        lo = op_hint.loadout
        tok_spec = resolve_token_deploy_spec(lo)
        if tok_spec is None:
            continue

        tok = tok_spec.token
        if tok_spec.uses_deploy_limit:
            n_deploy = min(tok_spec.max_active_count, remaining_slots)
        else:
            n_deploy = tok_spec.max_active_count
        if n_deploy <= 0:
            continue

        t_pos = tok.position
        valid_bt = (
            ("MELEE", "ALL")
            if t_pos == "MELEE"
            else (("RANGED", "ALL") if t_pos == "RANGED" else ("MELEE", "RANGED", "ALL"))
        )
        owner_range_set = set(op_hint.base_range_cells) | set(op_hint.skill_range_cells)
        owner_base_set = set(op_hint.base_range_cells)
        owner_placed_tokens: list[tuple[int, int]] = []

        for k_idx in range(1, n_deploy + 1):
            # Build candidate tiles: restrict to owner range first if required (fallback to full map if none exist)
            cand_tiles: list[tuple[int, int]] = []
            for r in range(rows):
                for c in range(cols):
                    if (r, c) in used_tiles:
                        continue
                    if grid[r][c].buildable_type not in valid_bt:
                        continue
                    if tok_spec.must_be_in_owner_range and (r, c) not in owner_range_set:
                        continue
                    cand_tiles.append((r, c))

            if not cand_tiles and tok_spec.must_be_in_owner_range:
                for r in range(rows):
                    for c in range(cols):
                        if (r, c) not in used_tiles and grid[r][c].buildable_type in valid_bt:
                            cand_tiles.append((r, c))

            if not cand_tiles:
                break

            best_t: tuple[int, int, int, list[tuple[int, int]], str] | None = None
            best_t_score = -1e9

            for r, c in cand_tiles:
                tk = grid[r][c].tile_key
                base_sc = 0.0
                if tk in HAZARD_TILE_KEYS:
                    base_sc -= 2.5 if tok.kind != "TRAP" else 0.3
                if tk == "tile_defup" and tok.block_cnt >= 1:
                    base_sc += 1.4
                if tk == "tile_healing" and tok.kind == "COMBAT_SUMMON":
                    base_sc += 0.9
                if tok_spec.must_be_in_owner_range and (r, c) in owner_base_set:
                    base_sc += 1.8  # strongly prefer base attack range (e.g. Kal'tsit DEF / Tactician)
                if tok_spec.prefer_adjacent_to_owner:
                    dist_own = abs(r - op_hint.row) + abs(c - op_hint.col)
                    if dist_own <= 1:
                        base_sc += 3.2  # Wis'adel Camouflage aura!
                    elif dist_own == 2:
                        base_sc += 1.0

                # Spread multiple summons/traps across distinct lanes rather than clumping on adjacent squares
                spread_pen = sum(1.6 for tr, tc in owner_placed_tokens if abs(r - tr) + abs(c - tc) <= 1)
                spread_pen += sum(0.8 for tr, tc in melee_placed if abs(r - tr) + abs(c - tc) <= 1 and tok.kind != "TRAP")

                for d_idx in range(4):
                    t_cells = project_range_to_grid(r, c, d_idx, tok_spec.range_offsets, rows, cols)
                    sc = base_sc - spread_pen
                    gh = float(ground_hits[r, c])
                    dg = _min_dist(r, c, goal_cells)

                    if tok.kind == "TRAP":
                        # Traps MUST sit directly on high-traffic enemy ground route chokepoints!
                        choke = max(0.0, 2.0 - abs(dg - 2.8) * 0.45)
                        # Wang stones benefit from lining up along the same row/col
                        line_bonus = (
                            sum(0.9 for tr, tc in owner_placed_tokens if tr == r or tc == c)
                            if lo.operator.char_id == "char_4194_wang"
                            else 0.0
                        )
                        sc += gh * 3.0 + choke + line_bonus
                        reason = f"[{lo.operator.name} 함정 {k_idx}/{n_deploy}] 적 경로({int(gh)}) 요충지 설치 (배치수 0)"
                    elif tok.kind == "SUPPORT_DEVICE":
                        # Decoy / slow device: near high-traffic ground routes & frontline to soak ranged fire or slow waves
                        rng_g = sum(float(ground_hits[nr, nc]) for nr, nc in t_cells)
                        sc += gh * 1.4 + rng_g * 0.9 + max(0.0, 1.8 - abs(dg - 3.0) * 0.4)
                        reason = f"[{lo.operator.name} 장치] 전선 어그로·보조 ({tok_spec.range_id}, 배치수 0)"
                    elif tok.position == "RANGED" or (tok.position == "ALL" and tok.block_cnt == 0):
                        # Ranged combat summon (Ling S2, Magallan S3, Wis'adel Revenant): cover enemy routes via exact range!
                        rng_g = sum(float(ground_hits[nr, nc]) for nr, nc in t_cells)
                        rng_a = sum(float(fly_hits[nr, nc]) for nr, nc in t_cells)
                        sc += rng_g * 1.25 + rng_a * 1.35 + gh * 0.4
                        slot_txt = "배치수 -1" if tok_spec.uses_deploy_limit else "배치수 0"
                        reason = f"[{lo.operator.name} {tok_spec.role_tag} {k_idx}/{n_deploy}] 사거리({tok_spec.range_id}) 화력 지원 ({slot_txt})"
                    else:
                        # Melee combat summon (Scene Lens, Ling S1/S3, Mon3tr, Beanstalk Crab, Mayer Otter)
                        choke = max(0.0, 2.2 - abs(dg - 2.4) * 0.50)
                        rng_g = sum(float(ground_hits[nr, nc]) for nr, nc in t_cells if (nr, nc) != (r, c))
                        sc += gh * 2.5 + choke + rng_g * 0.65
                        slot_txt = "배치수 -1" if tok_spec.uses_deploy_limit else "배치수 0"
                        if tok_spec.must_be_in_owner_range:
                            reason = f"[{lo.operator.name} {tok_spec.role_tag}] 사거리 내 요충지 저지 ({tok_spec.range_id}, {slot_txt})"
                        else:
                            reason = f"[{lo.operator.name} {tok_spec.role_tag} {k_idx}/{n_deploy}] 적 경로 저지·정찰 ({tok_spec.range_id}, {slot_txt})"

                    if sc > best_t_score:
                        best_t_score = sc
                        best_t = (r, c, d_idx, t_cells, reason)

            if best_t is None:
                break
            tr, tc, t_dir, t_cells, t_reason = best_t
            used_tiles.add((tr, tc))
            owner_placed_tokens.append((tr, tc))
            summon_placed.append((tr, tc))
            if tok.block_cnt >= 1:
                melee_placed.add((tr, tc))
            if tok_spec.uses_deploy_limit:
                remaining_slots = max(0, remaining_slots - 1)

            token_hints.append(
                TilePlacementHint(
                    row=tr,
                    col=tc,
                    direction=t_dir,
                    loadout=lo,
                    role_tag=tok_spec.role_tag,
                    reason=t_reason,
                    base_range_cells=tuple(t_cells),
                    skill_range_cells=tuple(t_cells),
                    base_range_id=tok_spec.range_id,
                    skill_range_label=tok_spec.range_id,
                    is_token=True,
                    token_name=tok.name,
                    token_index=k_idx,
                    token_total=n_deploy,
                    uses_deploy_limit=tok_spec.uses_deploy_limit,
                    owner_rc=(op_hint.row, op_hint.col),
                )
            )

    return [*hints, *token_hints]


@dataclass(frozen=True)
class PatternInferredRecommendation:
    """Zero-data squad & tile-placement inference derived purely from 3x3 + 4x3 VQ tile patterns."""

    reconstruction: MapPatternReconstruction
    members: list[RecommendedSquadMember]
    placements: list[TilePlacementHint]
    total_spec_cost: float
    transferred_count: int
    top_inferred_axes: list[tuple[str, float]]
    summary_kr: str


def _build_geometry_only_stage_profile(
    stage_or_layout: StageProfile | StageMapLayout,
    recon: MapPatternReconstruction,
) -> StageProfile:
    """Construct a virtual geometry-only StageProfile (zero peeking at target enemy waves!)."""
    if isinstance(stage_or_layout, StageProfile):
        sid, code, name = stage_or_layout.stage_id, stage_or_layout.code, stage_or_layout.name
        grid = stage_or_layout.tile_grid
        routes = stage_or_layout.routes_preview
        tiles = stage_or_layout.tiles
        char_lim = stage_or_layout.character_limit
        fly_routes = stage_or_layout.fly_route_count
    else:
        sid, code, name = stage_or_layout.stage_id, stage_or_layout.code, stage_or_layout.name
        grid = stage_or_layout.tile_grid
        routes = stage_or_layout.routes_preview
        rows = len(grid)
        cols = len(grid[0]) if rows else 0
        melee = sum(1 for row in grid for c in row if c.buildable_type == "MELEE")
        ranged = sum(1 for row in grid for c in row if c.buildable_type == "RANGED")
        all_b = sum(1 for row in grid for c in row if c.buildable_type == "ALL")
        holes = sum(1 for row in grid for c in row if c.tile_key == "tile_hole")
        haz = sum(1 for row in grid for c in row if c.tile_key in HAZARD_TILE_KEYS)
        buf = sum(1 for row in grid for c in row if c.tile_key in BUFF_TILE_KEYS)
        spawns = sum(1 for row in grid for c in row if "start" in c.tile_key)
        goals = sum(1 for row in grid for c in row if "end" in c.tile_key)
        tiles = StageTileSummary(
            rows=max(1, rows),
            cols=max(1, cols),
            total_tiles=max(1, rows * cols),
            melee_tiles=melee,
            ranged_tiles=ranged,
            all_buildable_tiles=all_b,
            hole_tiles=holes,
            hazard_tiles=haz,
            buff_tiles=buf,
            spawn_tiles=spawns,
            goal_tiles=goals,
        )
        char_lim = 8
        fly_routes = sum(1 for rt in routes if rt.motion_mode == "FLY")

    # Generic enemy baseline inferred ONLY from geometry motifs (never reads real enemy stats!)
    ax = recon.inferred_axis_prior
    inferred_air = 6 if (fly_routes > 0 or float(ax[4]) >= 0.36) else 0
    inferred_light = 10 if tiles.hole_tiles >= 1 else 0
    dummy_entries = [
        StageEnemyEntry(
            enemy_id="pattern_generic_mob",
            name="미확인 일반 적(패턴 추정)",
            level_type="NORMAL",
            motion="WALK",
            apply_way="MELEE",
            count=25,
            max_hp=4500.0,
            atk=550.0,
            defense=350.0,
            magic_resistance=15.0,
            mass_level=1,
        ),
        StageEnemyEntry(
            enemy_id="pattern_generic_elite",
            name="미확인 정예 적(패턴 추정)",
            level_type="ELITE",
            motion="WALK",
            apply_way="MELEE",
            count=6,
            max_hp=12000.0,
            atk=900.0,
            defense=700.0,
            magic_resistance=25.0,
            mass_level=3,
        ),
    ]
    if inferred_air > 0:
        dummy_entries.append(
            StageEnemyEntry(
                enemy_id="pattern_generic_air",
                name="미확인 비행 적(패턴 추정)",
                level_type="NORMAL",
                motion="FLY",
                apply_way="RANGED",
                count=inferred_air,
                max_hp=3800.0,
                atk=450.0,
                defense=200.0,
                magic_resistance=20.0,
                mass_level=1,
            )
        )

    enemies = StageEnemySummary(
        total_enemies=31 + inferred_air,
        elite_count=6,
        boss_count=0,
        aerial_count=inferred_air,
        ranged_enemy_count=inferred_air + (6 if tiles.ranged_ratio >= 0.35 else 2),
        light_enemy_count=inferred_light,
        max_hp=12000.0,
        max_atk=900.0,
        avg_def=410.0,
        p90_def=700.0,
        max_def=700.0,
        avg_res=17.0,
        p90_res=25.0,
        max_res=25.0,
        peak_spawn_rate=0.65,
        early_rush_count=4,
        entries=dummy_entries,
    )
    return StageProfile(
        stage_id=sid,
        code=code,
        name=name,
        level_id=sid,
        character_limit=char_lim,
        max_life_point=3,
        initial_cost=10,
        max_cost=99,
        cost_increase_time=1.0,
        route_count=len(routes),
        fly_route_count=fly_routes,
        tiles=tiles,
        enemies=enemies,
        tile_grid=list(grid),
        routes_preview=list(routes),
    )


def infer_squad_from_patterns(
    stage_or_layout: StageProfile | StageMapLayout,
    codebook: MapPatternCodebook,
    loadout_engine: LoadoutSimilarityEngine,
    *,
    records: Sequence[ClearRecord] = (),
    roster: UserRoster | None = None,
    squad_size: int = 5,
    max_rarity: int | None = None,
    required_loadouts: Sequence[OperatorLoadout] | None = None,
    temperature: float = 0.0,
    seed: int | None = None,
) -> PatternInferredRecommendation:
    """Infer a suitable squad & placements for an unseen map purely from 3x3 + 4x3 VQ tile patterns."""
    eff_temp = max(0.0, min(1.5, float(temperature)))
    rng = random.Random(seed) if seed is not None else random.Random()
    active_roster = roster or UserRoster()
    recon = codebook.reconstruct_map(stage_or_layout)
    virt_stage = _build_geometry_only_stage_profile(stage_or_layout, recon)
    transfer_aff = transfer_clear_affinity_from_patterns(recon, records, codebook)

    ax_prior = recon.inferred_axis_prior.copy()
    # Normalize axis prior to focus selection on the map's strongest geometric demands
    ax_weights = ax_prior / max(1e-6, float(np.sum(ax_prior)))

    # Score every available loadout in the roster against the pattern-reconstructed axis prior + transfer
    spec_by_char: dict[str, EffectiveOperatorSpec] = {}
    scored_units: list[tuple[float, CandidateUnit]] = []
    for lo in loadout_engine.bundle.loadouts:
        op = lo.operator
        if max_rarity is not None and op.rarity > max_rarity:
            continue
        spec = spec_by_char.get(op.char_id)
        if spec is None:
            spec = resolve_operator_spec(op, active_roster)
            spec_by_char[op.char_id] = spec
        if not spec.available:
            continue
        cap = compute_loadout_stage_capabilities(lo, virt_stage, spec)
        # Dot-product alignment with the map's compressed 3x3 pattern axis prior / spec_cost^0.65
        pat_fit = float(np.dot(cap, ax_weights)) / (spec.spec_cost ** 0.65)
        tr_bonus = 0.25 * transfer_aff.get(lo.loadout_id, 0.0)
        scored_units.append((pat_fit + tr_bonus, CandidateUnit(loadout=lo, spec=spec, cap_vec=cap)))

    scored_units.sort(key=lambda pair: pair[0], reverse=True)

    # Greedily compose a balanced squad covering the map's top spatial needs (no duplicate operators)
    target_k = max(1, min(12, int(squad_size)))
    chosen: list[CandidateUnit] = []
    used_chars: set[str] = set()
    used_roles: dict[str, int] = {}

    # Role quotas adapted purely from tile geometry motifs!
    t = virt_stage.tiles
    desired_roles: list[str] = []
    if t.hole_tiles >= 1:
        desired_roles.append("강제이동")
    if t.melee_tiles + t.all_buildable_tiles > 0:
        desired_roles.append("탱커")
        desired_roles.append("뱅가드")
    if t.ranged_tiles + t.all_buildable_tiles > 0:
        desired_roles.append("대공/원딜")
        desired_roles.append("힐러")
    desired_roles.append("원거리/마딜" if t.ranged_ratio >= 0.45 else "근거리/딜러")

    # Pre-commit user-requested required operators first
    if required_loadouts:
        for req_lo in required_loadouts:
            if len(chosen) >= target_k:
                break
            cid = req_lo.operator.char_id
            if cid in used_chars:
                continue
            sp_req = resolve_operator_spec(req_lo.operator, active_roster)
            if not sp_req.available:
                sp_req = resolve_operator_spec(req_lo.operator, UserRoster())
            cap_req = compute_loadout_stage_capabilities(req_lo, virt_stage, sp_req)
            chosen.append(CandidateUnit(loadout=req_lo, spec=sp_req, cap_vec=cap_req))
            used_chars.add(cid)
            r_req = _classify_unit_role(req_lo)
            used_roles[r_req] = used_roles.get(r_req, 0) + 1
            if r_req in desired_roles:
                desired_roles.remove(r_req)

    # Pass 1: fill geometry-dictated essential roles with top pattern-aligned units
    role_pool_k = 1 if eff_temp <= 1e-6 else min(12, 3 + int(round(8 * min(1.0, eff_temp))))
    for role in desired_roles:
        if len(chosen) >= target_k:
            break
        role_cands = [
            (sc, unit)
            for sc, unit in scored_units[:240]
            if unit.char_id not in used_chars and _classify_unit_role(unit.loadout) == role
        ][:role_pool_k]
        if not role_cands:
            continue
        picked = _sample_scored_candidate(role_cands, eff_temp, rng)
        chosen.append(picked)
        used_chars.add(picked.char_id)
        used_roles[role] = used_roles.get(role, 0) + 1

    # Pass 2: fill any remaining slots by marginal coverage of under-covered pattern axes
    pass2_k = 1 if eff_temp <= 1e-6 else min(12, 3 + int(round(8 * min(1.0, eff_temp))))
    while len(chosen) < target_k and scored_units:
        cur_sum = (
            np.sum([u.cap_vec for u in chosen], axis=0)
            if chosen
            else np.zeros(CAP_DIM, dtype=np.float32)
        )
        rem_w = ax_weights / (1.0 + cur_sum)
        cand_vals: list[tuple[float, CandidateUnit]] = []
        for _sc, unit in scored_units[:140]:
            if unit.char_id in used_chars:
                continue
            role = _classify_unit_role(unit.loadout)
            dup_pen = 0.72 if used_roles.get(role, 0) >= 2 else 1.0
            v = (float(np.dot(unit.cap_vec, rem_w)) / (unit.spec.spec_cost ** 0.65)) * dup_pen
            v += 0.20 * transfer_aff.get(unit.loadout_id, 0.0)
            cand_vals.append((v, unit))
        if not cand_vals:
            break
        cand_vals.sort(key=lambda pair: pair[0], reverse=True)
        best_u = _sample_scored_candidate(cand_vals[:pass2_k], eff_temp, rng)
        chosen.append(best_u)
        used_chars.add(best_u.char_id)
        r_tag = _classify_unit_role(best_u.loadout)
        used_roles[r_tag] = used_roles.get(r_tag, 0) + 1

    members: list[RecommendedSquadMember] = []
    for unit in chosen:
        best_ax = int(np.argmax(unit.cap_vec * ax_weights))
        gate_idx = min(NUM_GATES - 1, best_ax // 2)
        members.append(
            RecommendedSquadMember(
                loadout=unit.loadout,
                phase=unit.spec.phase,
                level=unit.spec.level,
                spec_cost=unit.spec.spec_cost,
                primary_gate_idx=gate_idx,
                primary_gate_name=CAP_AXIS_KR[CAP_AXIS_NAMES[best_ax]],
                synergy_scale=1.0,
                role_tag=_classify_unit_role(unit.loadout),
            )
        )

    placements = recommend_tile_placements(virt_stage, members)
    top_axes = [
        (CAP_AXIS_KR[CAP_AXIS_NAMES[int(i)]], round(float(ax_prior[int(i)]), 3))
        for i in np.argsort(-ax_prior)[:4]
    ]
    dom_str = ", ".join(f"{d.motif.name_kr}({d.share_ratio*100:.0f}%)" for d in recon.dominant_motifs[:3])
    sim_str = ", ".join(f"{s.stage_code}({s.pattern_similarity*100:.0f}%)" for s in recon.similar_stages[:3])
    tr_txt = f" · 유사 패턴 클리어 전이 {len(transfer_aff)}건 반영" if transfer_aff else ""
    summary = (
        f"적 정보 없이 타일 3×3·4×3 멀티스케일 패턴 압축만으로 재해석 "
        f"(재현율 {recon.reconstruction_fidelity*100:.1f}% · 3×3 {recon.total_patches_3x3}개 / 4×3 {recon.total_patches_4x3}개)\n"
        f"주요 구성 패턴: {dom_str}\n"
        f"구조적 유사 맵: {sim_str}{tr_txt}"
    )

    return PatternInferredRecommendation(
        reconstruction=recon,
        members=members,
        placements=placements,
        total_spec_cost=round(sum(m.spec_cost for m in members), 2),
        transferred_count=len(transfer_aff),
        top_inferred_axes=top_axes,
        summary_kr=summary,
    )
