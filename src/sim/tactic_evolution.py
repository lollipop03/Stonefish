"""Evolutionary (mu + lambda) placement, direction, deploy-order & timing search.

Default architecture requested by the user:
  - Generation 0: Generate `population_size` (100) individuals with random legal placements.
  - Selection: Evaluate every individual in the battle simulator and select the
    `elite_count` (10) individuals closest to clearing.
  - Reproduction: Keep the 10 elites and spawn `offspring_per_elite` (9) mutated
    offspring from each elite (`10 + 90 = 100` individuals per generation).
  - Iterate until a clean 3★ clear is found (with optional polish generation) or
    `max_generations` is reached, then re-verify the winner at full 0.20s tick fidelity.

Headless-safe: zero PyQt5 dependencies.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from src.core.roster import UserRoster
from src.ml.active_learner import (
    TilePlacementHint,
    _classify_unit_role,
    can_place_loadout_on_cell,
    create_manual_placement_hint,
)
from src.core.ranges import (
    get_loadout_range_offsets,
    project_range_to_grid,
    resolve_token_deploy_spec,
)
from src.operators.loadout import OperatorLoadout
from src.sim.battle_sim_models import (
    BattleSimResult,
    compute_clear_speed_bonus,
    compute_sim_total_score,
)
from src.sim.danger_zone import classify_stage_danger_stance, score_enemy_threat_weight
from src.sim.stage import HAZARD_TILE_KEYS, StageProfile, StageRepository


SKILL_TIMING_OPTIONS: tuple[str, ...] = ("AUTO", "IMMEDIATE", "HOLD_FOR_BOSS", "WAIT_BOSS_P2", "HOLD_FOR_WAVE")
RETREAT_POLICY_OPTIONS: tuple[str, ...] = ("KEEP", "RETREAT_AFTER_SKILL")
MINE_DELAY_OPTIONS: tuple[float, ...] = (0.0, 15.0, 35.0, 60.0, 90.0, 125.0, 160.0)
REDEPLOY_TIME_OPTIONS: tuple[float, ...] = (45.0, 75.0, 110.0, 145.0)

_SKILL_TIMING_TO_ENGINE: dict[str, str] = {
    "AUTO": "auto",
    "IMMEDIATE": "immediate",
    "HOLD_FOR_BOSS": "save_high_threat",
    "WAIT_BOSS_P2": "wait_boss_p2",
    "HOLD_FOR_WAVE": "save_emergency",
}
_RETREAT_POLICY_TO_ENGINE: dict[str, str] = {
    "KEEP": "keep",
    "RETREAT_AFTER_SKILL": "after_skill",
}


EVOLUTION_MODE_OPTIONS: tuple[str, ...] = ("placement", "squad", "spec")
SPEC_LEVEL_PRESETS: tuple[int, ...] = (1, 20, 30, 40, 50, 60, 70, 80, 90)
SPEC_FAVOR_PRESETS: tuple[int, ...] = (0, 25, 50, 75, 100)


@dataclass(frozen=True)
class UnitGene:
    """Mutable tactical gene for one operator, token/summon, or timed stage mine."""

    slot_idx: int  # Index into the operator/token template list
    row: int
    col: int
    direction: int  # 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
    skill_timing: str = "AUTO"
    retreat_policy: str = "KEEP"
    mine_delay_sec: float = 0.0
    redeploy_row: int = -1
    redeploy_col: int = -1
    redeploy_dir: int = 0
    redeploy_at_sec: float = 0.0
    # Extended genes for "squad" (operator swap) and "spec" (level/trust tuning) modes
    loadout_idx: int = -1
    phase: int = -1
    level: int = -1
    favor_percent: int = -1


@dataclass(frozen=True)
class PlacementGenome:
    """Complete chromosome representing a full squad layout, deploy order, relocations & timings."""

    genes: tuple[UnitGene, ...]  # Parallel to template list
    deploy_order: tuple[int, ...]  # Permutation of non-token template indices

    def signature(self) -> tuple[Any, ...]:
        return (
            self.deploy_order,
            tuple(
                (
                    g.slot_idx,
                    g.row,
                    g.col,
                    g.direction,
                    g.skill_timing,
                    g.retreat_policy,
                    g.mine_delay_sec,
                    g.redeploy_row,
                    g.redeploy_col,
                    g.redeploy_dir,
                    g.redeploy_at_sec,
                    g.loadout_idx,
                    g.phase,
                    g.level,
                    g.favor_percent,
                )
                for g in self.genes
            ),
        )


@dataclass(frozen=True)
class EvolutionGenerationStats:
    """Summary telemetry recorded after each evolutionary generation."""

    generation: int
    population_size: int
    evals_run: int
    cache_hits: int
    elapsed_sec: float
    best_cleared: bool
    best_stars: int
    best_kills: int
    total_enemies: int
    best_leaks: int
    best_deaths: int
    best_duration_sec: float
    best_score: float
    top_elites_avg_kills: float
    cleared_count: int
    three_star_count: int
    unique_cleared_count: int = 0
    unique_3star_count: int = 0


@dataclass(frozen=True)
class TacticDifficultyAssessment:
    """Stage-plus-squad difficulty classification derived from evolutionary saturation dynamics.

    Measures the solution-space volume & mutational robustness of the squad on the stage:
      - How many generations were needed to reach the simultaneous-clear threshold (`threshold_gen`)
      - Peak number of simultaneously clearing / 3★ individuals in one generation (`max_concurrent_3star`)
      - Peak distinct 3★ layouts coexisting (`peak_unique_3star`)
      - Zero-shot Gen-0 random clear rate (`gen0_3star_count`)
    """

    difficulty_score: float  # 0.0 (trivial/over-spec) .. 100.0 (impossible/wall)
    grade: str  # "TRIVIAL" | "EASY" | "NORMAL" | "HARD" | "EXTREME" | "IMPOSSIBLE"
    label_kr: str  # e.g. "매우 쉬움 (압도)" .. "한계 초과 (클리어 불가)"
    threshold_count: int
    threshold_ratio: float
    threshold_reached: bool
    threshold_gen: int | None
    first_clear_gen: int | None
    first_3star_gen: int | None
    gen0_cleared_count: int
    gen0_3star_count: int
    max_concurrent_cleared: int
    max_concurrent_3star: int
    peak_unique_cleared: int
    peak_unique_3star: int
    peak_3star_ratio: float
    peak_cleared_ratio: float
    stop_reason: str
    explanation_kr: str


@dataclass(frozen=True)
class DiscoveredClearVariant:
    """One distinct clearing tactic discovered during evolution, verified with playback frames."""

    rank: int
    discovered_gen: int
    sim_dt: float
    placements: list[TilePlacementHint]
    sim_result: BattleSimResult
    retreat_policies: dict[tuple[int, int], str] = field(default_factory=dict)
    skill_timings: dict[tuple[int, int], str] = field(default_factory=dict)
    redeploy_specs: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    mine_timings: dict[tuple[int, int], tuple[float, int]] = field(default_factory=dict)
    unit_specs: dict[str, dict[str, int]] = field(default_factory=dict)
    spec_footprint: float = 0.0


@dataclass(frozen=True)
class EvolutionaryPlacementResult:
    """Final outcome of the (mu + lambda) evolutionary placement search."""

    placements: list[TilePlacementHint]
    sim_result: BattleSimResult
    retreat_policies: dict[tuple[int, int], str] = field(default_factory=dict)
    skill_timings: dict[tuple[int, int], str] = field(default_factory=dict)
    redeploy_specs: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    mine_timings: dict[tuple[int, int], tuple[float, int]] = field(default_factory=dict)
    unit_specs: dict[str, dict[str, int]] = field(default_factory=dict)
    spec_footprint: float = 0.0
    evolution_mode: str = "placement"
    sim_dt: float = 0.20
    robust_dts: tuple[float, ...] = ()
    discovered_clears: list[DiscoveredClearVariant] = field(default_factory=list)
    generations_run: int = 0
    total_evals: int = 0
    cache_hits: int = 0
    elapsed_sec: float = 0.0
    population_size: int = 100
    elite_count: int = 10
    offspring_per_elite: int = 9
    stop_reason: str = ""
    difficulty: TacticDifficultyAssessment | None = None
    history: list[EvolutionGenerationStats] = field(default_factory=list)
    summary_kr: str = ""
    danger_stance_prior: str = "NEUTRAL"
    winning_danger_stance: str = "NONE"
    hold_vs_avoid_summary_kr: str = ""


@dataclass(frozen=True)
class _UnitTemplate:
    """Immutable template describing one operator or summon slot to evolve."""

    slot_idx: int
    loadout: OperatorLoadout
    is_token: bool
    owner_slot_idx: int | None
    role_tag: str
    token_name: str
    token_index: int
    token_total: int
    uses_deploy_limit: bool
    legal_tiles: tuple[tuple[int, int], ...]
    safe_tiles: tuple[tuple[int, int], ...]  # Non-hazard subset of legal_tiles
    allow_retreat_mutation: bool
    token_range_offsets: tuple[tuple[int, int], ...] = ((0, 0),)
    owner_range_offsets: tuple[tuple[int, int], ...] = ((0, 0),)
    must_be_in_owner_range: bool = False
    prefer_adjacent_to_owner: bool = False
    locked_rc: tuple[int, int] | None = None
    locked_dir: int | None = None
    pre_deployed: bool = False
    is_stage_card: bool = False
    stage_card_id: str = ""


def _evolution_fitness(
    res: BattleSimResult,
    last_spawn_t: float,
) -> tuple[int, int, float, float, int, int, int, float]:
    """Lexicographic 'closest-to-clear' fitness tuple (higher is strictly better).

    Provides a smooth gradient even when all Generation-0 random placements fail or leak:
      1. Cleared (1 vs 0)
      2. Star rating (3 > 2 > 1 > 0)
      3. Continuous Boss damage progress (0.0..1.0 P1 HP chipped, 1.0..2.0 P2 HP chipped, 2.0 BOSS_KILL)
      4. Continuous effective kills (`enemies_killed + unkilled_damage_progress`, so lower remaining HP
         of leaked/surviving enemies strictly scores higher!)
      5. Negative leaked count (fewer leaks better)
      6. Remaining LP
      7. Negative ally deaths (fewer deaths better)
      8. Speed bonus / -duration when cleared; survival duration when failed
    """
    boss_milestone = 0.0
    for ev in res.events:
        if ev.kind == "BOSS_KILL":
            boss_milestone = max(boss_milestone, 2.0)
        elif ev.kind == "REVIVE":
            boss_milestone = max(boss_milestone, 1.0)
    boss_prog = round(max(boss_milestone, max(0.0, float(res.boss_damage_progress))), 4)
    eff_kills = round(float(res.enemies_killed) + max(0.0, float(res.unkilled_damage_progress)), 4)

    if res.cleared:
        spd = compute_clear_speed_bonus(res, last_spawn_t)
        return (
            1,
            int(res.stars),
            2.0 if res.stars >= 3 else boss_prog,
            eff_kills,
            -int(res.leaked_count),
            int(res.life_points_left),
            -int(res.ally_deaths),
            float(spd) - 0.01 * float(res.duration_sec),
        )
    return (
        0,
        0,
        boss_prog,
        eff_kills,
        -int(res.leaked_count),
        int(res.life_points_left),
        -int(res.ally_deaths),
        0.05 * float(res.duration_sec),
    )


def _is_clean_3star(res: BattleSimResult) -> bool:
    return bool(res.cleared and int(res.stars) >= 3 and int(res.leaked_count) == 0)


class _AdaptiveThreatScorer:
    """Dynamic per-enemy Threat weighting that escalates leaked enemies across generations.

    Eliminates the 2★ boss-leak local optimum naturally:
      - Every 3★ clear (all countable enemies killed, 0 leaks) collects 100.0% of total Threat.
      - Any run that leaks an enemy scores strictly < 100.0; as an enemy leaks repeatedly across
        generations, its Threat weight rises (1x..8x base), allowing mutations that damage/kill
        that bottleneck enemy to outscore stagnant 2★ clears and bridge into 3★.
    """

    def __init__(self, stage: StageProfile) -> None:
        self.base_w: dict[str, float] = {}
        self.cur_w: dict[str, float] = {}
        self.spawn_counts: dict[str, int] = {}
        self.boss_names: set[str] = set()
        self.boss_max_prog: float = 0.0
        for ent in stage.enemies.entries:
            if ent.not_count_in_total:
                continue
            name = ent.name
            bw = max(1.0, float(score_enemy_threat_weight(ent)))
            self.base_w[name] = max(self.base_w.get(name, 0.0), bw)
            self.cur_w[name] = self.base_w[name]
            cnt = max(1, int(ent.count))
            self.spawn_counts[name] = self.spawn_counts.get(name, 0) + cnt
            if ent.level_type == "BOSS":
                self.boss_names.add(name)
                self.boss_max_prog += cnt * (2.0 if ent.has_phase_revive else 1.0)
        self.avg_mob_w = (
            sum(self.base_w[n] * c for n, c in self.spawn_counts.items() if n not in self.boss_names)
            / max(1, sum(c for n, c in self.spawn_counts.items() if n not in self.boss_names))
        ) if self.spawn_counts else 1.0

    def score_tuple(
        self, res: BattleSimResult, last_spawn_t: float
    ) -> tuple[float, int, float]:
        if _is_clean_3star(res):
            spd = compute_clear_speed_bonus(res, last_spawn_t)
            return (100.0, -int(res.ally_deaths), float(spd) - 0.01 * float(res.duration_sec))

        total_w = sum(self.cur_w.get(n, 1.0) * c for n, c in self.spawn_counts.items())
        if total_w <= 0.0:
            total_w = max(1.0, float(res.total_enemies))
        boss_w = sum(self.cur_w.get(n, 1.0) * self.spawn_counts.get(n, 1) for n in self.boss_names)
        mob_w = max(0.0, total_w - boss_w)

        leaked_boss_w = 0.0
        leaked_mob_w = 0.0
        for ev in res.events:
            if ev.kind == "LEAK":
                w = self.cur_w.get(ev.actor, self.avg_mob_w)
                if ev.actor in self.boss_names:
                    leaked_boss_w += w
                else:
                    leaked_mob_w += w

        boss_earned = 0.0
        boss_killed_cnt = 0.0
        if boss_w > 0.0 and self.boss_max_prog > 0.0:
            b_prog = min(self.boss_max_prog, max(0.0, float(res.boss_damage_progress)))
            boss_killed = leaked_boss_w <= 0.0 and b_prog >= self.boss_max_prog - 0.01
            if boss_killed:
                boss_killed_cnt = float(sum(self.spawn_counts.get(n, 1) for n in self.boss_names))
            boss_earned = boss_w * (0.75 * (b_prog / self.boss_max_prog) + (0.25 if boss_killed else 0.0))

        n_boss_tot = sum(self.spawn_counts.get(n, 1) for n in self.boss_names)
        n_mob = max(1, int(res.total_enemies) - n_boss_tot)
        mob_killed = max(0.0, float(res.enemies_killed) - boss_killed_cnt)
        mob_dmg = max(0.0, float(res.unkilled_damage_progress))
        mob_ratio = min(1.0, (mob_killed + 0.75 * mob_dmg) / n_mob)
        mob_earned = max(0.0, mob_w * mob_ratio - 0.25 * leaked_mob_w)

        pct = min(99.99, max(0.0, 100.0 * (boss_earned + mob_earned) / total_w))
        return (round(pct, 4), -int(res.ally_deaths), 0.05 * float(res.duration_sec))

    def update_from_elites(self, elite_results: Sequence[BattleSimResult]) -> None:
        if not elite_results:
            return
        n = float(len(elite_results))
        leaked_sets = [
            {ev.actor for ev in r.events if ev.kind == "LEAK"}
            for r in elite_results
        ]
        for name, bw in self.base_w.items():
            r_leak = sum(1.0 for s in leaked_sets if name in s) / n
            nxt = self.cur_w[name] * (1.0 + 0.35 * r_leak - 0.08 * (1.0 - r_leak))
            self.cur_w[name] = max(bw, min(8.0 * bw, nxt))


def _build_templates(
    stage: StageProfile,
    loadouts: Sequence[OperatorLoadout],
    *,
    forbid_locations: frozenset[tuple[int, int]],
    seed_placements: Sequence[TilePlacementHint] | None = None,
    locked_rcs: set[tuple[int, int]] | None = None,
    enemy_route_tiles: set[tuple[int, int]] | None = None,
    include_static_tokens: bool = True,
) -> list[_UnitTemplate]:
    """Construct immutable operator + summon templates with legal tile pools."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    locked = set(locked_rcs or ())

    # Map existing seed hints by char_id for pre_deployed / locked detection
    seed_main_by_cid: dict[str, TilePlacementHint] = {}
    if seed_placements:
        for h in seed_placements:
            if not h.is_token and h.loadout.operator.char_id not in seed_main_by_cid:
                seed_main_by_cid[h.loadout.operator.char_id] = h

    all_melee: list[tuple[int, int]] = []
    all_ranged: list[tuple[int, int]] = []
    all_flex: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if (r, c) in forbid_locations:
                continue
            bt = grid[r][c].buildable_type
            if bt in ("MELEE", "ALL"):
                all_melee.append((r, c))
            if bt in ("RANGED", "ALL"):
                all_ranged.append((r, c))
            if bt in ("MELEE", "RANGED", "ALL"):
                all_flex.append((r, c))

    def _safe_subset(tiles: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
        safe = [rc for rc in tiles if grid[rc[0]][rc[1]].tile_key not in HAZARD_TILE_KEYS]
        return tuple(safe) if safe else tuple(tiles)

    templates: list[_UnitTemplate] = []
    seen_cids: set[str] = set()
    for lo in loadouts:
        cid = lo.operator.char_id
        if cid in seen_cids:
            continue
        seen_cids.add(cid)

        legal = [
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if (r, c) not in forbid_locations and can_place_loadout_on_cell(lo, grid[r][c])[0]
        ]
        if not legal:
            legal = list(all_flex)
        safe = _safe_subset(legal)

        base_offs, skill_offs, _, _ = get_loadout_range_offsets(lo)
        owner_union_offs = tuple(dict.fromkeys([*base_offs, *skill_offs])) or ((0, 0),)

        seed_h = seed_main_by_cid.get(cid)
        is_locked = bool(
            seed_h is not None and (seed_h.pre_deployed or (seed_h.row, seed_h.col) in locked)
        )
        f = lo.features
        allow_retreat = bool(
            f.get("fast_redeploy", 0.0) >= 0.5
            or lo.operator.sub_profession_id in ("executor", "merchant", "dollkeeper", "agent")
        )
        owner_idx = len(templates)
        templates.append(
            _UnitTemplate(
                slot_idx=owner_idx,
                loadout=lo,
                is_token=False,
                owner_slot_idx=None,
                role_tag=(seed_h.role_tag if seed_h and seed_h.role_tag else _classify_unit_role(lo)),
                token_name="",
                token_index=0,
                token_total=0,
                uses_deploy_limit=True,
                legal_tiles=tuple(legal),
                safe_tiles=safe,
                allow_retreat_mutation=allow_retreat,
                owner_range_offsets=owner_union_offs,
                locked_rc=(seed_h.row, seed_h.col) if is_locked and seed_h else None,
                locked_dir=seed_h.direction if is_locked and seed_h else None,
                pre_deployed=bool(seed_h.pre_deployed) if seed_h else False,
            )
        )

        # Attach summon/token slots if this loadout spawns active combat summons/devices
        # (In 'squad' mode, tokens are bound dynamically to each slot's active candidate loadout!)
        ts = resolve_token_deploy_spec(lo) if include_static_tokens else None
        if ts is not None and ts.max_active_count >= 1:
            tok_pos = str(getattr(ts.token, "position", "MELEE") or "MELEE").upper()
            if tok_pos == "RANGED":
                tok_legal = list(all_ranged) or list(all_flex)
            elif tok_pos == "ALL":
                tok_legal = list(all_flex)
            else:
                tok_legal = list(all_melee) or list(all_flex)
            tok_safe = _safe_subset(tok_legal)
            tok_role = str(ts.role_tag or "소환수")
            tok_label = str(getattr(ts.token, "name", "") or "")
            tok_offsets = tuple(ts.range_offsets) if ts.range_offsets else ((0, 0),)
            # Cap per-operator evolved tokens to at most 3 to keep deploy budget sensible
            n_tok = min(3, int(ts.max_active_count))
            for ti in range(n_tok):
                templates.append(
                    _UnitTemplate(
                        slot_idx=len(templates),
                        loadout=lo,
                        is_token=True,
                        owner_slot_idx=owner_idx,
                        role_tag=tok_role,
                        token_name=tok_label,
                        token_index=ti + 1,
                        token_total=n_tok,
                        uses_deploy_limit=bool(ts.uses_deploy_limit),
                        legal_tiles=tuple(tok_legal),
                        safe_tiles=tok_safe,
                        allow_retreat_mutation=False,
                        token_range_offsets=tok_offsets,
                        owner_range_offsets=owner_union_offs,
                        must_be_in_owner_range=bool(ts.must_be_in_owner_range),
                        prefer_adjacent_to_owner=bool(ts.prefer_adjacent_to_owner),
                    )
                )

    # Attach deployable stage gimmick cards (e.g., 7-18 `trap_012_mine` Anti-Personnel Mines, `trap_018_bomb`)
    # so evolution automatically discovers optimal mine counts & enemy-route placements!
    static_device_rcs = {
        (pdev.row, pdev.col)
        for pdev in stage.predefined_devices
        if (not pdev.is_card) and pdev.row >= 0 and pdev.col >= 0
    }
    card_counts: dict[str, int] = {}
    for pdev in stage.predefined_devices:
        if (
            pdev.is_card
            and (not pdev.hidden)
            and pdev.initial_cnt > 0
            and pdev.device_id in ("trap_012_mine", "trap_018_bomb")
        ):
            card_counts[pdev.device_id] = card_counts.get(pdev.device_id, 0) + int(pdev.initial_cnt)
    if card_counts and all_melee:
        from src.sim.battle_sim import make_stage_card_hint

        mine_legal = [rc for rc in all_melee if rc not in static_device_rcs]
        if not mine_legal:
            mine_legal = list(all_melee)
        route_melee = [rc for rc in mine_legal if enemy_route_tiles and rc in enemy_route_tiles]
        mine_safe = tuple(route_melee) if route_melee else _safe_subset(mine_legal)
        for card_id, total_cnt in card_counts.items():
            # Allow up to all 15 mines for low-op clears (<=4 ops, e.g. 7-18 2-op!) or 10 for full squads
            max_mine_cap = 15 if len(loadouts) <= 4 else 10
            n_slots = min(max_mine_cap, max(1, total_cnt))
            card_label = "방해지뢰" if card_id == "trap_012_mine" else "폭탄"
            card_lo = make_stage_card_hint(card_id, 0, 0, token_name=card_label).loadout
            for ci in range(n_slots):
                templates.append(
                    _UnitTemplate(
                        slot_idx=len(templates),
                        loadout=card_lo,
                        is_token=True,
                        owner_slot_idx=None,
                        role_tag=card_label,
                        token_name=card_label,
                        token_index=ci + 1,
                        token_total=n_slots,
                        uses_deploy_limit=False,
                        legal_tiles=tuple(mine_legal),
                        safe_tiles=mine_safe,
                        allow_retreat_mutation=False,
                        is_stage_card=True,
                        stage_card_id=card_id,
                    )
                )

    return templates


def _token_allowed_tiles(
    tpl: _UnitTemplate,
    owner_gene: UnitGene | None,
    rows: int,
    cols: int,
) -> tuple[tuple[int, int], ...]:
    """Return legal tiles for a token, enforcing `must_be_in_owner_range` when required."""
    if (not tpl.is_token) or (not tpl.must_be_in_owner_range) or owner_gene is None:
        return tpl.legal_tiles
    in_range = set(
        project_range_to_grid(
            owner_gene.row, owner_gene.col, owner_gene.direction, tpl.owner_range_offsets, rows, cols
        )
    )
    constrained = tuple(rc for rc in tpl.legal_tiles if rc in in_range)
    return constrained if constrained else tpl.legal_tiles


def _random_spec_for_loadout(
    lo: OperatorLoadout,
    rng: random.Random,
    *,
    anchor_high: bool = False,
) -> tuple[int, int, int]:
    """Sample a legal `(phase, level, favor_percent)` for `lo` in `'spec'` evolution mode."""
    valid_phs = _valid_phases_for_loadout(lo)
    if anchor_high:
        ph = valid_phs[-1]
        max_lv = _phase_max_level(lo, ph)
        lv = max_lv if rng.random() < 0.5 else max(1, int(round(max_lv * rng.uniform(0.65, 1.0))))
        fav = 100 if rng.random() < 0.5 else rng.choice((50, 75, 100))
        return ph, lv, fav
    ph = rng.choice(valid_phs)
    max_lv = _phase_max_level(lo, ph)
    cands_lv = [lv for lv in SPEC_LEVEL_PRESETS if lv <= max_lv]
    if max_lv not in cands_lv:
        cands_lv.append(max_lv)
    lv = rng.choice(cands_lv) if rng.random() < 0.7 else rng.randint(1, max_lv)
    fav = rng.choice(SPEC_FAVOR_PRESETS) if rng.random() < 0.75 else rng.randint(0, 100)
    return ph, lv, fav


def _mutate_spec_for_loadout(
    lo: OperatorLoadout,
    cur_phase: int,
    cur_level: int,
    cur_favor: int,
    rng: random.Random,
    *,
    local_only: bool,
    bias_minimize: bool = True,
) -> tuple[int, int, int]:
    valid_phs = _valid_phases_for_loadout(lo)
    ph = cur_phase if cur_phase in valid_phs else valid_phs[-1]
    max_lv = _phase_max_level(lo, ph)
    lv = max(1, min(max_lv, cur_level if cur_level >= 1 else max_lv))
    fav = max(0, min(100, cur_favor if cur_favor >= 0 else 100))

    r = rng.random()
    if len(valid_phs) > 1 and r < (0.18 if local_only else 0.30):
        idx = valid_phs.index(ph)
        if bias_minimize and idx > 0 and rng.random() < 0.65:
            ph = valid_phs[idx - 1]
        else:
            ph = rng.choice([p for p in valid_phs if p != ph])
        max_lv = _phase_max_level(lo, ph)
        lv = max(1, min(max_lv, lv))
    elif r < (0.70 if local_only else 0.78):
        if local_only:
            step = rng.choice((-20, -10, -5, -5, 5, 10) if bias_minimize else (-10, -5, 5, 10))
            lv = max(1, min(max_lv, lv + step))
        else:
            if bias_minimize and rng.random() < 0.55:
                lv = max(1, min(max_lv, int(round(lv * rng.uniform(0.35, 0.90)))))
            else:
                cands_lv = [x for x in SPEC_LEVEL_PRESETS if x <= max_lv]
                if max_lv not in cands_lv:
                    cands_lv.append(max_lv)
                lv = rng.choice(cands_lv)
    else:
        if local_only:
            fstep = rng.choice((-25, -15, -10, 10, 20) if bias_minimize else (-20, -10, 10, 20))
            fav = max(0, min(100, fav + fstep))
        else:
            fav = rng.choice((0, 0, 25, 50, 75, 100) if bias_minimize else SPEC_FAVOR_PRESETS)
    return ph, lv, fav


def _random_genome(
    templates: Sequence[_UnitTemplate],
    rng: random.Random,
    *,
    rows: int,
    cols: int,
    prefer_safe_prob: float = 0.85,
    evolution_mode: str = "placement",
    candidate_pool: Sequence[tuple[OperatorLoadout, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] | None = None,
    required_char_ids: frozenset[str] = frozenset(),
    anchor_high_spec: bool = False,
    danger_niche: str = "FREE",
    high_danger_tiles: frozenset[tuple[int, int]] = frozenset(),
) -> PlacementGenome:
    """Create one completely random legal placement genome."""
    occupied: set[tuple[int, int]] = set()
    used_cids: set[str] = set()
    genes: list[UnitGene | None] = [None] * len(templates)

    slot_lo_idx: dict[int, int] = {}
    if evolution_mode == "squad" and candidate_pool:
        cid_to_indices: dict[str, list[int]] = {}
        for idx_c, (c_lo, _, _) in enumerate(candidate_pool):
            cid_to_indices.setdefault(c_lo.operator.char_id, []).append(idx_c)
        for tpl in templates:
            if tpl.is_token or tpl.is_stage_card:
                continue
            cid = tpl.loadout.operator.char_id
            if tpl.locked_rc is not None or cid in required_char_ids:
                orig_idx = next(
                    (i for i, (clo, _, _) in enumerate(candidate_pool) if clo.loadout_id == tpl.loadout.loadout_id),
                    cid_to_indices.get(cid, [0])[0],
                )
                slot_lo_idx[tpl.slot_idx] = orig_idx
                used_cids.add(candidate_pool[orig_idx][0].operator.char_id)
        for tpl in templates:
            if tpl.is_token or tpl.is_stage_card or tpl.slot_idx in slot_lo_idx:
                continue
            avail = [i for i, (clo, l_t, _) in enumerate(candidate_pool) if l_t and clo.operator.char_id not in used_cids]
            if avail:
                pick_i = rng.choice(avail)
                slot_lo_idx[tpl.slot_idx] = pick_i
                used_cids.add(candidate_pool[pick_i][0].operator.char_id)
            else:
                orig_idx = next(
                    (i for i, (clo, _, _) in enumerate(candidate_pool) if clo.loadout_id == tpl.loadout.loadout_id),
                    0,
                )
                slot_lo_idx[tpl.slot_idx] = orig_idx
                used_cids.add(candidate_pool[orig_idx][0].operator.char_id)

    for tpl in templates:
        if tpl.locked_rc is not None:
            occupied.add(tpl.locked_rc)
            l_idx = slot_lo_idx.get(tpl.slot_idx, -1)
            eff_lo = candidate_pool[l_idx][0] if (candidate_pool and l_idx >= 0) else tpl.loadout
            ph, lv, fav = (
                _random_spec_for_loadout(eff_lo, rng, anchor_high=anchor_high_spec)
                if (evolution_mode == "spec" and not tpl.is_token and not tpl.is_stage_card)
                else (-1, -1, -1)
            )
            genes[tpl.slot_idx] = UnitGene(
                slot_idx=tpl.slot_idx,
                row=tpl.locked_rc[0],
                col=tpl.locked_rc[1],
                direction=tpl.locked_dir if tpl.locked_dir is not None else 0,
                loadout_idx=l_idx,
                phase=ph,
                level=lv,
                favor_percent=fav,
            )

    for pass_token in (False, True):
        for tpl in templates:
            if tpl.is_token != pass_token or genes[tpl.slot_idx] is not None:
                continue
            if tpl.is_stage_card:
                if rng.random() < 0.30:
                    genes[tpl.slot_idx] = UnitGene(slot_idx=tpl.slot_idx, row=-1, col=-1, direction=0)
                    continue
                pool = tpl.safe_tiles if (tpl.safe_tiles and rng.random() < 0.88) else tpl.legal_tiles
                free = [rc for rc in pool if rc not in occupied]
                if not free:
                    free = [rc for rc in tpl.legal_tiles if rc not in occupied]
                if not free:
                    genes[tpl.slot_idx] = UnitGene(slot_idx=tpl.slot_idx, row=-1, col=-1, direction=0)
                    continue
                rc = rng.choice(free)
                occupied.add(rc)
                m_delay = rng.choice(MINE_DELAY_OPTIONS) if rng.random() < 0.45 else 0.0
                genes[tpl.slot_idx] = UnitGene(
                    slot_idx=tpl.slot_idx,
                    row=rc[0],
                    col=rc[1],
                    direction=0,
                    mine_delay_sec=m_delay,
                )
                continue

            l_idx = slot_lo_idx.get(tpl.slot_idx, -1)
            if not tpl.is_token and candidate_pool and l_idx >= 0:
                eff_lo, cur_legal, cur_safe = candidate_pool[l_idx]
            else:
                eff_lo, cur_legal, cur_safe = tpl.loadout, tpl.legal_tiles, tpl.safe_tiles

            owner_g = genes[tpl.owner_slot_idx] if (tpl.is_token and tpl.owner_slot_idx is not None) else None
            allowed = _token_allowed_tiles(tpl, owner_g, rows, cols) if tpl.is_token else cur_legal
            safe_allowed = tuple(rc for rc in allowed if rc in cur_safe)
            pool = safe_allowed if (safe_allowed and rng.random() < prefer_safe_prob) else allowed
            if high_danger_tiles and not tpl.is_token:
                if danger_niche == "AVOID":
                    avoid_pool = tuple(rc for rc in pool if rc not in high_danger_tiles)
                    if avoid_pool:
                        pool = avoid_pool
                elif danger_niche == "HOLD" and eff_lo.features.get("is_ranged", 0.0) < 0.5:
                    hold_pool = tuple(rc for rc in allowed if rc in high_danger_tiles)
                    if hold_pool and rng.random() < 0.75:
                        pool = hold_pool
            free = [rc for rc in pool if rc not in occupied]
            if not free:
                free = [rc for rc in allowed if rc not in occupied]
            if not free:
                free = [rc for rc in cur_legal if rc not in occupied]
            if not free:
                free = list(cur_legal)
            rc = rng.choice(free)
            occupied.add(rc)
            direction = rng.randrange(4)
            sk_timing = "AUTO"
            if not tpl.is_token and rng.random() < 0.20:
                sk_timing = rng.choice(SKILL_TIMING_OPTIONS)
            ret_pol = "KEEP"
            if tpl.allow_retreat_mutation and rng.random() < 0.25:
                ret_pol = rng.choice(RETREAT_POLICY_OPTIONS)
            ph, lv, fav = (
                _random_spec_for_loadout(eff_lo, rng, anchor_high=anchor_high_spec)
                if (evolution_mode == "spec" and not tpl.is_token)
                else (-1, -1, -1)
            )
            genes[tpl.slot_idx] = UnitGene(
                slot_idx=tpl.slot_idx,
                row=rc[0],
                col=rc[1],
                direction=direction,
                skill_timing=sk_timing,
                retreat_policy=ret_pol,
                loadout_idx=l_idx,
                phase=ph,
                level=lv,
                favor_percent=fav,
            )

    main_indices = [tpl.slot_idx for tpl in templates if not tpl.is_token]
    rng.shuffle(main_indices)
    return PlacementGenome(
        genes=tuple(g for g in genes if g is not None),
        deploy_order=tuple(main_indices),
    )


def _mutate_genome(
    parent: PlacementGenome,
    templates: Sequence[_UnitTemplate],
    rng: random.Random,
    *,
    rows: int,
    cols: int,
    mode: str,
    mate: PlacementGenome | None = None,
    evolution_mode: str = "placement",
    candidate_pool: Sequence[tuple[OperatorLoadout, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] | None = None,
    required_char_ids: frozenset[str] = frozenset(),
    bias_minimize_spec: bool = False,
) -> PlacementGenome:
    """Spawn one mutated offspring from an elite parent (with optional crossover)."""
    genes = list(parent.genes)
    order = list(parent.deploy_order)
    mutable_slots = [
        tpl.slot_idx
        for tpl in templates
        if tpl.locked_rc is None or (evolution_mode == "spec" and not tpl.is_token and not tpl.is_stage_card)
    ]
    main_mutable = [
        tpl.slot_idx
        for tpl in templates
        if (not tpl.is_token) and (tpl.locked_rc is None or evolution_mode == "spec")
    ]

    if mode == "crossover" and mate is not None and len(templates) >= 2:
        take_mate_main: set[int] = set()
        for tpl in templates:
            if not tpl.is_token and rng.random() < 0.5:
                take_mate_main.add(tpl.slot_idx)
        for tpl in templates:
            if tpl.locked_rc is not None and evolution_mode != "spec":
                continue
            if tpl.is_stage_card:
                if rng.random() < 0.5:
                    genes[tpl.slot_idx] = mate.genes[tpl.slot_idx]
                continue
            src_idx = tpl.owner_slot_idx if tpl.is_token else tpl.slot_idx
            if src_idx in take_mate_main:
                genes[tpl.slot_idx] = mate.genes[tpl.slot_idx]
        if rng.random() < 0.5:
            order = list(mate.deploy_order)

    def _slot_lo_and_tiles(slot_idx: int) -> tuple[OperatorLoadout, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
        tpl = templates[slot_idx]
        g = genes[slot_idx]
        if not tpl.is_token and candidate_pool and 0 <= g.loadout_idx < len(candidate_pool):
            return candidate_pool[g.loadout_idx]
        return tpl.loadout, tpl.legal_tiles, tpl.safe_tiles

    def _occupied_except(skip_idx: int) -> set[tuple[int, int]]:
        return {(g.row, g.col) for i, g in enumerate(genes) if i != skip_idx and g.row >= 0 and g.col >= 0}

    def _pick_neighbor_tile(
        legal: Sequence[tuple[int, int]],
        safe: Sequence[tuple[int, int]],
        cur_rc: tuple[int, int],
        max_dist: int,
        occ: set[tuple[int, int]],
    ) -> tuple[int, int]:
        cands = [
            rc
            for rc in legal
            if rc != cur_rc and rc not in occ and (abs(rc[0] - cur_rc[0]) + abs(rc[1] - cur_rc[1])) <= max_dist
        ]
        if not cands:
            cands = [rc for rc in safe if rc not in occ and rc != cur_rc]
        if not cands:
            cands = [rc for rc in legal if rc not in occ]
        return rng.choice(cands) if cands else cur_rc

    def _pick_any_tile(
        legal: Sequence[tuple[int, int]],
        safe: Sequence[tuple[int, int]],
        cur_rc: tuple[int, int],
        occ: set[tuple[int, int]],
    ) -> tuple[int, int]:
        pool = safe if (safe and rng.random() < 0.85) else legal
        cands = [rc for rc in pool if rc not in occ and rc != cur_rc]
        if not cands:
            cands = [rc for rc in legal if rc not in occ]
        return rng.choice(cands) if cands else cur_rc

    def _mutate_one(slot_idx: int, *, local_only: bool) -> None:
        tpl = templates[slot_idx]
        g = genes[slot_idx]
        if tpl.locked_rc is not None:
            if evolution_mode == "spec" and not tpl.is_token and not tpl.is_stage_card:
                eff_lo, _, _ = _slot_lo_and_tiles(slot_idx)
                n_ph, n_lv, n_fav = _mutate_spec_for_loadout(
                    eff_lo, g.phase, g.level, g.favor_percent, rng,
                    local_only=local_only, bias_minimize=bias_minimize_spec,
                )
                genes[slot_idx] = UnitGene(
                    slot_idx=slot_idx, row=g.row, col=g.col, direction=g.direction,
                    skill_timing=g.skill_timing, retreat_policy=g.retreat_policy,
                    redeploy_row=g.redeploy_row, redeploy_col=g.redeploy_col,
                    redeploy_dir=g.redeploy_dir, redeploy_at_sec=g.redeploy_at_sec,
                    loadout_idx=g.loadout_idx, phase=n_ph, level=n_lv, favor_percent=n_fav,
                )
            return

        occ = _occupied_except(slot_idx)
        roll = rng.random()
        new_rc = (g.row, g.col)
        new_dir = g.direction
        new_timing = g.skill_timing
        new_retreat = g.retreat_policy
        new_l_idx = g.loadout_idx
        new_ph, new_lv, new_fav = g.phase, g.level, g.favor_percent

        if tpl.is_stage_card:
            new_delay = g.mine_delay_sec
            if g.row < 0 or g.col < 0:
                new_rc = _pick_any_tile(tpl.legal_tiles, tpl.safe_tiles, (-1, -1), occ)
                new_delay = rng.choice(MINE_DELAY_OPTIONS) if rng.random() < 0.5 else 0.0
            elif roll < 0.18:
                new_rc = (-1, -1)
                new_delay = 0.0
            elif roll < 0.45:
                new_delay = rng.choice(MINE_DELAY_OPTIONS)
            elif local_only and roll < 0.75:
                new_rc = _pick_neighbor_tile(tpl.legal_tiles, tpl.safe_tiles, (g.row, g.col), 2, occ)
                if rng.random() < 0.35:
                    new_delay = rng.choice(MINE_DELAY_OPTIONS)
            else:
                new_rc = _pick_any_tile(tpl.legal_tiles, tpl.safe_tiles, (g.row, g.col), occ)
                if rng.random() < 0.45:
                    new_delay = rng.choice(MINE_DELAY_OPTIONS)
            genes[slot_idx] = UnitGene(
                slot_idx=slot_idx,
                row=new_rc[0],
                col=new_rc[1],
                direction=0,
                mine_delay_sec=new_delay,
            )
            return

        eff_lo, cur_legal, cur_safe = _slot_lo_and_tiles(slot_idx)

        if (
            evolution_mode == "squad"
            and not tpl.is_token
            and candidate_pool
            and eff_lo.operator.char_id not in required_char_ids
            and rng.random() < (0.28 if local_only else 0.45)
        ):
            other_cids = {
                candidate_pool[genes[t.slot_idx].loadout_idx][0].operator.char_id
                for t in templates
                if not t.is_token and t.slot_idx != slot_idx and 0 <= genes[t.slot_idx].loadout_idx < len(candidate_pool)
            }
            avail = [
                i
                for i, (clo, l_t, _) in enumerate(candidate_pool)
                if l_t and i != g.loadout_idx and clo.operator.char_id not in other_cids
            ]
            if avail:
                new_l_idx = rng.choice(avail)
                eff_lo, cur_legal, cur_safe = candidate_pool[new_l_idx]
                if new_rc not in cur_legal:
                    new_rc = _pick_any_tile(cur_legal, cur_safe, new_rc, occ)
                new_dir = rng.randrange(4)
                genes[slot_idx] = UnitGene(
                    slot_idx=slot_idx,
                    row=new_rc[0],
                    col=new_rc[1],
                    direction=new_dir,
                    skill_timing=new_timing,
                    retreat_policy=new_retreat,
                    redeploy_row=-1,
                    redeploy_col=-1,
                    redeploy_dir=0,
                    redeploy_at_sec=0.0,
                    loadout_idx=new_l_idx,
                    phase=new_ph,
                    level=new_lv,
                    favor_percent=new_fav,
                )
                return

        if evolution_mode == "spec" and not tpl.is_token and rng.random() < (0.48 if bias_minimize_spec else 0.36):
            new_ph, new_lv, new_fav = _mutate_spec_for_loadout(
                eff_lo, new_ph, new_lv, new_fav, rng,
                local_only=local_only, bias_minimize=bias_minimize_spec,
            )
            genes[slot_idx] = UnitGene(
                slot_idx=slot_idx,
                row=new_rc[0],
                col=new_rc[1],
                direction=new_dir,
                skill_timing=new_timing,
                retreat_policy=new_retreat,
                redeploy_row=g.redeploy_row,
                redeploy_col=g.redeploy_col,
                redeploy_dir=g.redeploy_dir,
                redeploy_at_sec=g.redeploy_at_sec,
                loadout_idx=new_l_idx,
                phase=new_ph,
                level=new_lv,
                favor_percent=new_fav,
            )
            return

        new_r_row = g.redeploy_row
        new_r_col = g.redeploy_col
        new_r_dir = g.redeploy_dir
        new_r_sec = g.redeploy_at_sec

        if local_only:
            if roll < 0.42:
                new_rc = _pick_neighbor_tile(cur_legal, cur_safe, (g.row, g.col), 2, occ)
                if rng.random() < 0.35:
                    new_dir = rng.randrange(4)
            elif roll < 0.72:
                new_dir = (g.direction + rng.choice((1, 2, 3))) % 4
            elif not tpl.is_token and roll < 0.86:
                if new_r_row >= 0 and rng.random() < 0.35:
                    new_r_row, new_r_col, new_r_dir, new_r_sec = -1, -1, 0, 0.0
                else:
                    r_rc = _pick_any_tile(cur_legal, cur_safe, new_rc, set())
                    new_r_row, new_r_col = r_rc
                    new_r_dir = rng.randrange(4)
                    new_r_sec = rng.choice(REDEPLOY_TIME_OPTIONS)
            else:
                if not tpl.is_token:
                    new_timing = rng.choice(SKILL_TIMING_OPTIONS)
                    if tpl.allow_retreat_mutation and rng.random() < 0.4:
                        new_retreat = rng.choice(RETREAT_POLICY_OPTIONS)
                else:
                    new_rc = _pick_neighbor_tile(cur_legal, cur_safe, (g.row, g.col), 3, occ)
        else:
            if roll < 0.70:
                new_rc = _pick_any_tile(cur_legal, cur_safe, (g.row, g.col), occ)
                new_dir = rng.randrange(4)
            else:
                new_rc = _pick_neighbor_tile(cur_legal, cur_safe, (g.row, g.col), 3, occ)
                new_dir = (g.direction + rng.choice((1, 2, 3))) % 4
            if not tpl.is_token and rng.random() < 0.30:
                new_timing = rng.choice(SKILL_TIMING_OPTIONS)
            if not tpl.is_token and rng.random() < 0.18:
                if new_r_row >= 0 and rng.random() < 0.45:
                    new_r_row, new_r_col, new_r_dir, new_r_sec = -1, -1, 0, 0.0
                else:
                    r_rc = _pick_any_tile(cur_legal, cur_safe, new_rc, set())
                    new_r_row, new_r_col = r_rc
                    new_r_dir = rng.randrange(4)
                    new_r_sec = rng.choice(REDEPLOY_TIME_OPTIONS)
            if tpl.allow_retreat_mutation and rng.random() < 0.25:
                new_retreat = rng.choice(RETREAT_POLICY_OPTIONS)

        genes[slot_idx] = UnitGene(
            slot_idx=slot_idx,
            row=new_rc[0],
            col=new_rc[1],
            direction=new_dir,
            skill_timing=new_timing,
            retreat_policy=new_retreat,
            redeploy_row=new_r_row,
            redeploy_col=new_r_col,
            redeploy_dir=new_r_dir,
            redeploy_at_sec=new_r_sec,
            loadout_idx=new_l_idx,
            phase=new_ph,
            level=new_lv,
            favor_percent=new_fav,
        )

    if mutable_slots:
        if mode == "local":
            if len(order) >= 2 and rng.random() < 0.22:
                i, j = rng.sample(range(len(order)), 2)
                order[i], order[j] = order[j], order[i]
            else:
                pick = rng.choice(main_mutable if (main_mutable and rng.random() < 0.75) else mutable_slots)
                _mutate_one(pick, local_only=True)
        elif mode == "medium":
            pick = rng.choice(main_mutable if (main_mutable and rng.random() < 0.70) else mutable_slots)
            _mutate_one(pick, local_only=False)
            if len(order) >= 2 and rng.random() < 0.25:
                i, j = rng.sample(range(len(order)), 2)
                order[i], order[j] = order[j], order[i]
        elif mode == "multi":
            k = min(len(mutable_slots), max(2, 1 + rng.randrange(2)))
            for s_idx in rng.sample(mutable_slots, k):
                _mutate_one(s_idx, local_only=False)
            if len(order) >= 2 and rng.random() < 0.45:
                rng.shuffle(order)
        else:
            pick = rng.choice(mutable_slots)
            _mutate_one(pick, local_only=True)

    if evolution_mode == "squad" and candidate_pool:
        seen_cids: set[str] = set()
        for tpl in templates:
            if tpl.is_token or tpl.is_stage_card:
                continue
            g = genes[tpl.slot_idx]
            if not (0 <= g.loadout_idx < len(candidate_pool)):
                continue
            cid = candidate_pool[g.loadout_idx][0].operator.char_id
            if cid in seen_cids:
                avail = [
                    i
                    for i, (clo, l_t, _) in enumerate(candidate_pool)
                    if l_t and clo.operator.char_id not in seen_cids
                ]
                if avail:
                    new_li = rng.choice(avail)
                    _, new_legal, new_safe = candidate_pool[new_li]
                    rc = (g.row, g.col)
                    if rc not in new_legal:
                        rc = rng.choice(new_safe or new_legal)
                    genes[tpl.slot_idx] = UnitGene(
                        slot_idx=g.slot_idx,
                        row=rc[0],
                        col=rc[1],
                        direction=g.direction,
                        skill_timing=g.skill_timing,
                        retreat_policy=g.retreat_policy,
                        loadout_idx=new_li,
                        phase=g.phase,
                        level=g.level,
                        favor_percent=g.favor_percent,
                    )
                    cid = candidate_pool[new_li][0].operator.char_id
            seen_cids.add(cid)

    used_rcs: set[tuple[int, int]] = set()
    for pass_token in (False, True):
        for tpl in templates:
            if tpl.is_token != pass_token:
                continue
            g = genes[tpl.slot_idx]
            rc = (g.row, g.col)
            if tpl.is_stage_card and (rc[0] < 0 or rc[1] < 0):
                continue
            _, cur_legal, _ = _slot_lo_and_tiles(tpl.slot_idx)
            owner_g = genes[tpl.owner_slot_idx] if (tpl.is_token and tpl.owner_slot_idx is not None) else None
            allowed = _token_allowed_tiles(tpl, owner_g, rows, cols) if tpl.is_token else cur_legal
            if rc in used_rcs or rc not in allowed:
                free = [t_rc for t_rc in allowed if t_rc not in used_rcs]
                if not free:
                    free = [t_rc for t_rc in cur_legal if t_rc not in used_rcs]
                if free:
                    rc = rng.choice(free)
                    genes[tpl.slot_idx] = UnitGene(
                        slot_idx=g.slot_idx,
                        row=rc[0],
                        col=rc[1],
                        direction=g.direction,
                        skill_timing=g.skill_timing,
                        retreat_policy=g.retreat_policy,
                        mine_delay_sec=g.mine_delay_sec,
                        redeploy_row=g.redeploy_row,
                        redeploy_col=g.redeploy_col,
                        redeploy_dir=g.redeploy_dir,
                        redeploy_at_sec=g.redeploy_at_sec,
                        loadout_idx=g.loadout_idx,
                        phase=g.phase,
                        level=g.level,
                        favor_percent=g.favor_percent,
                    )
            used_rcs.add(rc)

    return PlacementGenome(genes=tuple(genes), deploy_order=tuple(order))


def _min_phase_for_loadout(lo: OperatorLoadout) -> int:
    """Minimum promotion phase needed to unlock `lo.skill_slot`."""
    op = lo.operator
    if lo.skill_slot >= 3:
        return min(2, op.max_phase)
    if lo.skill_slot == 2:
        return min(1, op.max_phase)
    return 0


def _phase_max_level(lo: OperatorLoadout, phase: int) -> int:
    op = lo.operator
    if op.phases:
        try:
            return max(1, int(op.get_phase_spec(phase).max_level))
        except ValueError:
            pass
    return max(1, int(op.max_level))


def _valid_phases_for_loadout(lo: OperatorLoadout) -> tuple[int, ...]:
    op = lo.operator
    lo_ph = _min_phase_for_loadout(lo)
    hi_ph = max(lo_ph, int(op.max_phase))
    return tuple(range(lo_ph, hi_ph + 1))


def _genome_spec_footprint(
    genome: PlacementGenome,
    templates: Sequence[_UnitTemplate],
    candidate_pool: Sequence[tuple[OperatorLoadout, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] | None = None,
) -> float:
    """Return normalized 0..1 average raising footprint (phase + level + trust) for spec-mode genes."""
    vals: list[float] = []
    for tpl in templates:
        if tpl.is_token or tpl.is_stage_card:
            continue
        g = genome.genes[tpl.slot_idx]
        lo = (
            candidate_pool[g.loadout_idx][0]
            if (candidate_pool is not None and 0 <= g.loadout_idx < len(candidate_pool))
            else tpl.loadout
        )
        op = lo.operator
        ph = g.phase if g.phase >= 0 else op.max_phase
        max_lv = _phase_max_level(lo, ph)
        lv = max(1, min(max_lv, g.level)) if g.level >= 1 else max_lv
        fav = max(0, min(100, g.favor_percent)) if g.favor_percent >= 0 else 100
        ph_norm = float(ph) / max(1.0, float(max(1, op.max_phase)))
        lv_norm = float(lv - 1) / max(1.0, float(max_lv - 1)) if max_lv > 1 else 1.0
        fav_norm = float(fav) / 100.0
        # Weighted footprint: promotion phase dominates, then level, then trust
        vals.append(0.55 * ph_norm + 0.35 * lv_norm + 0.10 * fav_norm)
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def _extract_unit_specs(
    genome: PlacementGenome,
    templates: Sequence[_UnitTemplate],
    candidate_pool: Sequence[tuple[OperatorLoadout, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] | None = None,
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for tpl in templates:
        if tpl.is_token or tpl.is_stage_card:
            continue
        g = genome.genes[tpl.slot_idx]
        if g.phase < 0 and g.level < 1 and g.favor_percent < 0:
            continue
        lo = (
            candidate_pool[g.loadout_idx][0]
            if (candidate_pool is not None and 0 <= g.loadout_idx < len(candidate_pool))
            else tpl.loadout
        )
        op = lo.operator
        ph = g.phase if g.phase >= 0 else op.max_phase
        max_lv = _phase_max_level(lo, ph)
        lv = max(1, min(max_lv, g.level)) if g.level >= 1 else max_lv
        fav = max(0, min(100, g.favor_percent)) if g.favor_percent >= 0 else 100
        out[op.char_id] = {"phase": int(ph), "level": int(lv), "favor_percent": int(fav)}
    return out


def _overlay_genome_roster(
    base_roster: UserRoster | None,
    unit_specs: dict[str, dict[str, int]],
) -> UserRoster | None:
    if not unit_specs:
        return base_roster
    from src.core.roster import RosterEntry

    r = base_roster.model_copy(deep=True) if base_roster is not None else UserRoster()
    for cid, sp in unit_specs.items():
        prev = r.entries.get(cid)
        ph = int(sp["phase"])
        r.entries[cid] = RosterEntry(
            char_id=cid,
            owned=True,
            phase=ph,
            level=max(1, int(sp["level"])),
            favor_percent=max(0, min(100, int(sp["favor_percent"]))),
            skill_level=prev.skill_level if prev is not None else None,
            potential_rank=prev.potential_rank if prev is not None else 0,
            equip_id=(prev.equip_id if (prev is not None and ph >= 2) else ""),
            equip_level=(prev.equip_level if (prev is not None and ph >= 2) else 0),
            skill_slot_override=prev.skill_slot_override if prev is not None else None,
        )
    return r


def _decode_genome(
    stage: StageProfile,
    genome: PlacementGenome,
    templates: Sequence[_UnitTemplate],
    roster: UserRoster | None,
    *,
    candidate_pool: Sequence[tuple[OperatorLoadout, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] | None = None,
    cand_token_specs: dict[int, list[_UnitTemplate]] | None = None,
) -> tuple[
    list[TilePlacementHint],
    dict[tuple[int, int], str],
    dict[tuple[int, int], str],
    dict[tuple[int, int], dict[str, Any]],
    dict[tuple[int, int], tuple[float, int]],
]:
    """Convert a `PlacementGenome` into ordered `TilePlacementHint`s + timing/retreat/redeploy/mine maps."""
    hints: list[TilePlacementHint] = []
    skill_timings: dict[tuple[int, int], str] = {}
    retreat_policies: dict[tuple[int, int], str] = {}
    redeploy_specs: dict[tuple[int, int], dict[str, Any]] = {}
    mine_timings: dict[tuple[int, int], tuple[float, int]] = {}
    rows_n = len(stage.tile_grid)
    cols_n = len(stage.tile_grid[0]) if rows_n else 0
    unit_specs = _extract_unit_specs(genome, templates, candidate_pool)
    eff_r = _overlay_genome_roster(roster, unit_specs)

    tokens_by_owner: dict[int, list[_UnitTemplate]] = {}
    for tpl in templates:
        if tpl.is_token and tpl.owner_slot_idx is not None:
            tokens_by_owner.setdefault(tpl.owner_slot_idx, []).append(tpl)

    occupied_dynamic: set[tuple[int, int]] = {
        (genome.genes[m].row, genome.genes[m].col) for m in genome.deploy_order
    }

    for main_idx in genome.deploy_order:
        tpl = templates[main_idx]
        g = genome.genes[main_idx]
        lo = (
            candidate_pool[g.loadout_idx][0]
            if (candidate_pool is not None and 0 <= g.loadout_idx < len(candidate_pool))
            else tpl.loadout
        )
        h = create_manual_placement_hint(
            stage,
            lo,
            g.row,
            g.col,
            g.direction,
            roster=eff_r,
            reason=f"진화 탐색 배치 ({g.row},{g.col})",
        )
        if tpl.role_tag or tpl.pre_deployed:
            h = TilePlacementHint(
                row=h.row,
                col=h.col,
                direction=h.direction,
                loadout=h.loadout,
                role_tag=tpl.role_tag or h.role_tag,
                reason=h.reason,
                base_range_cells=h.base_range_cells,
                skill_range_cells=h.skill_range_cells,
                base_range_id=h.base_range_id,
                skill_range_label=h.skill_range_label,
                is_token=False,
                pre_deployed=tpl.pre_deployed,
            )
        hints.append(h)
        if g.skill_timing != "AUTO":
            skill_timings[(g.row, g.col)] = _SKILL_TIMING_TO_ENGINE.get(g.skill_timing, g.skill_timing.lower())
        if g.retreat_policy != "KEEP":
            retreat_policies[(g.row, g.col)] = _RETREAT_POLICY_TO_ENGINE.get(g.retreat_policy, g.retreat_policy.lower())
        if g.redeploy_row >= 0 and g.redeploy_col >= 0 and g.redeploy_at_sec > 0.0:
            ph_rd = g.phase if g.phase >= 0 else None
            b_off, s_off, _, _ = get_loadout_range_offsets(lo, phase=ph_rd)
            nb_cells = project_range_to_grid(g.redeploy_row, g.redeploy_col, g.redeploy_dir, b_off, rows_n, cols_n) or [
                (g.redeploy_row, g.redeploy_col)
            ]
            ns_cells = project_range_to_grid(g.redeploy_row, g.redeploy_col, g.redeploy_dir, s_off, rows_n, cols_n) or nb_cells
            redeploy_specs[(g.row, g.col)] = {
                "trigger_time_sec": float(g.redeploy_at_sec),
                "trigger_kills": 0,
                "new_row": int(g.redeploy_row),
                "new_col": int(g.redeploy_col),
                "new_direction": int(g.redeploy_dir),
                "new_base_cells": [[int(r), int(c)] for (r, c) in nb_cells],
                "new_skill_cells": [[int(r), int(c)] for (r, c) in ns_cells],
            }

        # Place owner's tokens strictly after owner — ONLY if the active loadout `lo` truly owns them!
        if cand_token_specs is not None and 0 <= g.loadout_idx:
            dyn_specs = cand_token_specs.get(g.loadout_idx) or ()
            for dyn_tpl, (tr, tc), tdir in _place_dynamic_tokens_for_owner(
                (g.row, g.col), g.direction, dyn_specs, occupied_dynamic, rows_n, cols_n
            ):
                tok_cells = tuple(
                    project_range_to_grid(
                        tr, tc, tdir, dyn_tpl.token_range_offsets, rows_n, cols_n
                    )
                ) or ((tr, tc),)
                hints.append(
                    TilePlacementHint(
                        row=tr,
                        col=tc,
                        direction=tdir,
                        loadout=lo,
                        role_tag=dyn_tpl.role_tag,
                        reason=f"[{lo.operator.name} 소환물 {dyn_tpl.token_index}/{dyn_tpl.token_total}] 편성 진화 배치",
                        base_range_cells=tok_cells,
                        skill_range_cells=tok_cells,
                        is_token=True,
                        token_name=dyn_tpl.token_name,
                        token_index=dyn_tpl.token_index,
                        token_total=dyn_tpl.token_total,
                        uses_deploy_limit=dyn_tpl.uses_deploy_limit,
                        owner_rc=(g.row, g.col),
                    )
                )
        else:
            for tok_tpl in tokens_by_owner.get(main_idx, ()):
                if tok_tpl.loadout.loadout_id != lo.loadout_id:
                    continue
                tg = genome.genes[tok_tpl.slot_idx]
                tok_cells = tuple(
                    project_range_to_grid(
                        tg.row, tg.col, tg.direction, tok_tpl.token_range_offsets, rows_n, cols_n
                    )
                ) or ((tg.row, tg.col),)
                hints.append(
                    TilePlacementHint(
                        row=tg.row,
                        col=tg.col,
                        direction=tg.direction,
                        loadout=tok_tpl.loadout,
                        role_tag=tok_tpl.role_tag,
                        reason=f"[{tok_tpl.loadout.operator.name} 소환물 {tok_tpl.token_index}/{tok_tpl.token_total}] 진화 배치",
                        base_range_cells=tok_cells,
                        skill_range_cells=tok_cells,
                        is_token=True,
                        token_name=tok_tpl.token_name,
                        token_index=tok_tpl.token_index,
                        token_total=tok_tpl.token_total,
                        uses_deploy_limit=tok_tpl.uses_deploy_limit,
                        owner_rc=(g.row, g.col),
                    )
                )

    # Append active evolved stage gimmick cards (e.g., 7-18 Anti-Personnel Mines)
    stage_card_tpls = [tpl for tpl in templates if tpl.is_stage_card]
    if stage_card_tpls:
        from src.sim.battle_sim import make_stage_card_hint

        occupied_main = {(h.row, h.col) for h in hints}
        seen_mine_rcs: set[tuple[int, int]] = set()
        for c_tpl in stage_card_tpls:
            cg = genome.genes[c_tpl.slot_idx]
            if cg.row < 0 or cg.col < 0:
                continue
            crc = (cg.row, cg.col)
            if crc in occupied_main or crc in seen_mine_rcs:
                continue
            seen_mine_rcs.add(crc)
            hints.append(
                make_stage_card_hint(
                    c_tpl.stage_card_id,
                    cg.row,
                    cg.col,
                    token_name=c_tpl.token_name,
                )
            )
            if cg.mine_delay_sec > 0.0:
                mine_timings[crc] = (float(cg.mine_delay_sec), 0)

    return hints, skill_timings, retreat_policies, redeploy_specs, mine_timings


def assess_evolution_difficulty(
    history: Sequence[EvolutionGenerationStats],
    *,
    population_size: int,
    max_generations: int,
    target_clear_ratio: float,
    stop_reason: str,
) -> TacticDifficultyAssessment:
    """Compute quantitative difficulty (0..100) from evolutionary saturation dynamics."""
    pop = max(1, int(population_size))
    max_g = max(1, int(max_generations))
    thr_ratio = max(0.10, min(1.0, float(target_clear_ratio)))
    thr_cnt = max(1, int(round(pop * thr_ratio)))

    if not history:
        return TacticDifficultyAssessment(
            difficulty_score=100.0,
            grade="IMPOSSIBLE",
            label_kr="판정 불가",
            threshold_count=thr_cnt,
            threshold_ratio=thr_ratio,
            threshold_reached=False,
            threshold_gen=None,
            first_clear_gen=None,
            first_3star_gen=None,
            gen0_cleared_count=0,
            gen0_3star_count=0,
            max_concurrent_cleared=0,
            max_concurrent_3star=0,
            peak_unique_cleared=0,
            peak_unique_3star=0,
            peak_3star_ratio=0.0,
            peak_cleared_ratio=0.0,
            stop_reason=stop_reason,
            explanation_kr="진화 기록이 없습니다.",
        )

    gen0 = history[0]
    first_clear_gen = next((g.generation for g in history if g.cleared_count > 0), None)
    first_3star_gen = next((g.generation for g in history if g.three_star_count > 0), None)
    threshold_gen = next((g.generation for g in history if g.three_star_count >= thr_cnt), None)
    max_conc_cleared = max(g.cleared_count for g in history)
    max_conc_3star = max(g.three_star_count for g in history)
    peak_u_cleared = max(g.unique_cleared_count for g in history)
    peak_u_3star = max(g.unique_3star_count for g in history)
    best_kills = max(g.best_kills for g in history)
    total_en = max(1, history[-1].total_enemies)

    peak_3star_ratio = min(1.0, max_conc_3star / float(pop))
    peak_cleared_ratio = min(1.0, max_conc_cleared / float(pop))
    gen0_3star_ratio = min(1.0, gen0.three_star_count / float(pop))
    thr_reached = threshold_gen is not None

    if max_conc_3star > 0:
        # 1) Peak 3★ population volume / mutational robustness (0..45 pts)
        #    Normalized against threshold so reaching >= target_clear_ratio scores near 0
        vol_fill = min(1.0, peak_3star_ratio / max(0.25, thr_ratio))
        c_volume = (1.0 - vol_fill) * 45.0

        # 2) Generations required to reach threshold (0..25 pts)
        if threshold_gen is not None:
            c_thresh = min(1.0, threshold_gen / float(max(1, max_g - 1))) * 25.0
        else:
            # Never reached threshold: penalize based on how far below threshold it plateaued
            c_thresh = 20.0 + 5.0 * (1.0 - vol_fill)

        # 3) Zero-shot Gen-0 random 3★ survivability (0..15 pts)
        #    >= 20% random Gen-0 3★ implies effortless / over-spec matchup
        c_gen0 = (1.0 - min(1.0, gen0_3star_ratio / 0.20)) * 15.0

        # 4) Discovery delay to first 3★ + solution diversity penalty (0..15 pts)
        disc_frac = min(1.0, float(first_3star_gen or 0) / float(max(1, max_g - 1)))
        div_bonus = min(1.0, peak_u_3star / max(1.0, float(thr_cnt) * 0.5))
        c_disc = disc_frac * 10.0 + (1.0 - div_bonus) * 5.0

        score = round(max(0.0, min(86.0, c_volume + c_thresh + c_gen0 + c_disc)), 1)
    elif max_conc_cleared > 0:
        # Only 1★/2★ clears achievable (never 3★) -> Extreme (82..90)
        score = round(90.0 - 8.0 * peak_cleared_ratio, 1)
    else:
        # Zero clears across all generations -> Impossible/Wall (91..100)
        kill_ratio = min(1.0, best_kills / float(total_en))
        score = round(100.0 - 9.0 * kill_ratio, 1)

    if score < 15.0:
        grade, label_kr = "TRIVIAL", "매우 쉬움 (압도)"
    elif score < 32.0:
        grade, label_kr = "EASY", "쉬움 (여유)"
    elif score < 52.0:
        grade, label_kr = "NORMAL", "보통 (적정)"
    elif score < 74.0:
        grade, label_kr = "HARD", "어려움 (정밀)"
    elif score < 90.0:
        grade, label_kr = "EXTREME", "매우 어려움 (극한)"
    else:
        grade, label_kr = "IMPOSSIBLE", "한계 초과 (클리어 불가)"

    if thr_reached:
        reason_tail = f"Gen {threshold_gen}에 임계치({thr_cnt}개) 도달"
    elif max_conc_3star > 0:
        reason_tail = f"임계치({thr_cnt}개) 미달 — 최대 동시 3★ {max_conc_3star}/{pop}개에서 포화"
    elif max_conc_cleared > 0:
        reason_tail = f"3★ 미발견 — 2★ 이하 최대 동시 {max_conc_cleared}/{pop}개 한계"
    else:
        reason_tail = f"클리어 개체 미발견 (최고 처치 {best_kills}/{total_en})"

    explanation = (
        f"[{label_kr} · 난이도 {score:.1f}/100] {reason_tail} · "
        f"초기 무작위 3★ {gen0.three_star_count}/{pop}개 · "
        f"최대 동시 3★ {max_conc_3star}/{pop}개 (고유 해법 {peak_u_3star}종)"
    )

    return TacticDifficultyAssessment(
        difficulty_score=score,
        grade=grade,
        label_kr=label_kr,
        threshold_count=thr_cnt,
        threshold_ratio=thr_ratio,
        threshold_reached=thr_reached,
        threshold_gen=threshold_gen,
        first_clear_gen=first_clear_gen,
        first_3star_gen=first_3star_gen,
        gen0_cleared_count=int(gen0.cleared_count),
        gen0_3star_count=int(gen0.three_star_count),
        max_concurrent_cleared=int(max_conc_cleared),
        max_concurrent_3star=int(max_conc_3star),
        peak_unique_cleared=int(peak_u_cleared),
        peak_unique_3star=int(peak_u_3star),
        peak_3star_ratio=round(peak_3star_ratio, 4),
        peak_cleared_ratio=round(peak_cleared_ratio, 4),
        stop_reason=stop_reason,
        explanation_kr=explanation,
    )


def _build_candidate_pool_with_tiles(
    stage: StageProfile,
    base_loadouts: Sequence[OperatorLoadout],
    candidate_loadouts: Sequence[OperatorLoadout] | None,
    *,
    forbid_locations: frozenset[tuple[int, int]],
) -> list[tuple[OperatorLoadout, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]]:
    """Build `(loadout, legal_tiles, safe_tiles)` entries for `'squad'` evolution mode."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0

    def _safe_subset(tiles: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
        safe = [rc for rc in tiles if grid[rc[0]][rc[1]].tile_key not in HAZARD_TILE_KEYS]
        return tuple(safe) if safe else tuple(tiles)

    out: list[tuple[OperatorLoadout, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = []
    seen_lids: set[str] = set()
    for lo in list(base_loadouts) + list(candidate_loadouts or ()):
        if lo.loadout_id in seen_lids:
            continue
        seen_lids.add(lo.loadout_id)
        legal = [
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if (r, c) not in forbid_locations and can_place_loadout_on_cell(lo, grid[r][c])[0]
        ]
        if legal:
            out.append((lo, tuple(legal), _safe_subset(legal)))
    return out


def _build_candidate_token_specs(
    stage: StageProfile,
    candidate_pool: Sequence[tuple[OperatorLoadout, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]],
    *,
    forbid_locations: frozenset[tuple[int, int]],
) -> dict[int, list[_UnitTemplate]]:
    """Build per-candidate summon templates for `'squad'` mode so summons strictly follow their real owner."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    all_melee: list[tuple[int, int]] = []
    all_ranged: list[tuple[int, int]] = []
    all_flex: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if (r, c) in forbid_locations:
                continue
            bt = grid[r][c].buildable_type
            if bt in ("MELEE", "ALL"):
                all_melee.append((r, c))
            if bt in ("RANGED", "ALL"):
                all_ranged.append((r, c))
            if bt in ("MELEE", "RANGED", "ALL"):
                all_flex.append((r, c))

    def _safe_subset(tiles: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
        safe = [rc for rc in tiles if grid[rc[0]][rc[1]].tile_key not in HAZARD_TILE_KEYS]
        return tuple(safe) if safe else tuple(tiles)

    specs_by_cand: dict[int, list[_UnitTemplate]] = {}
    for c_idx, (c_lo, _, _) in enumerate(candidate_pool):
        ts = resolve_token_deploy_spec(c_lo)
        if ts is None or ts.max_active_count < 1:
            continue
        tok_pos = str(getattr(ts.token, "position", "MELEE") or "MELEE").upper()
        if tok_pos == "RANGED":
            tok_legal = list(all_ranged) or list(all_flex)
        elif tok_pos == "ALL":
            tok_legal = list(all_flex)
        else:
            tok_legal = list(all_melee) or list(all_flex)
        if not tok_legal:
            continue
        tok_safe = _safe_subset(tok_legal)
        tok_role = str(ts.role_tag or "소환수")
        tok_label = str(getattr(ts.token, "name", "") or "")
        tok_offsets = tuple(ts.range_offsets) if ts.range_offsets else ((0, 0),)
        base_offs, skill_offs, _, _ = get_loadout_range_offsets(c_lo)
        owner_union_offs = tuple(dict.fromkeys([*base_offs, *skill_offs])) or ((0, 0),)
        n_tok = min(3, int(ts.max_active_count))
        specs_by_cand[c_idx] = [
            _UnitTemplate(
                slot_idx=ti,
                loadout=c_lo,
                is_token=True,
                owner_slot_idx=None,
                role_tag=tok_role,
                token_name=tok_label,
                token_index=ti + 1,
                token_total=n_tok,
                uses_deploy_limit=bool(ts.uses_deploy_limit),
                legal_tiles=tuple(tok_legal),
                safe_tiles=tok_safe,
                allow_retreat_mutation=False,
                token_range_offsets=tok_offsets,
                owner_range_offsets=owner_union_offs,
                must_be_in_owner_range=bool(ts.must_be_in_owner_range),
                prefer_adjacent_to_owner=bool(ts.prefer_adjacent_to_owner),
            )
            for ti in range(n_tok)
        ]
    return specs_by_cand


def _place_dynamic_tokens_for_owner(
    owner_rc: tuple[int, int],
    owner_dir: int,
    tok_specs: Sequence[_UnitTemplate],
    occupied: set[tuple[int, int]],
    rows: int,
    cols: int,
) -> list[tuple[_UnitTemplate, tuple[int, int], int]]:
    """Deterministically place a swapped-in summoner's tokens on legal unoccupied tiles (shared by Rust & decode)."""
    if not tok_specs:
        return []
    placed: list[tuple[_UnitTemplate, tuple[int, int], int]] = []
    owner_stub = UnitGene(slot_idx=-1, row=owner_rc[0], col=owner_rc[1], direction=owner_dir)
    for tok_tpl in tok_specs:
        allowed = _token_allowed_tiles(tok_tpl, owner_stub, rows, cols)
        safe_set = set(tok_tpl.safe_tiles)
        candidates = [rc for rc in allowed if rc not in occupied]
        if not candidates and not tok_tpl.must_be_in_owner_range:
            candidates = [rc for rc in tok_tpl.legal_tiles if rc not in occupied]
        if not candidates:
            continue
        # Deterministic priority: safe tile first, then closer to owner (especially for adjacent-preferring summons)
        candidates.sort(
            key=lambda rc: (
                0 if rc in safe_set else 1,
                abs(rc[0] - owner_rc[0]) + abs(rc[1] - owner_rc[1]),
                rc[0],
                rc[1],
            )
        )
        pick_rc = candidates[0]
        occupied.add(pick_rc)
        placed.append((tok_tpl, pick_rc, owner_dir))
    return placed


def evolve_placements_with_simulator(
    stage: StageProfile,
    loadouts: Sequence[OperatorLoadout],
    *,
    level_json: dict[str, Any] | None = None,
    stage_repo: StageRepository | None = None,
    roster: UserRoster | None = None,
    population_size: int = 100,
    elite_count: int = 10,
    offspring_per_elite: int = 9,
    max_generations: int = 8,
    maximize_clears: bool = True,
    target_clear_ratio: float = 0.70,
    plateau_patience: int = 2,
    stop_on_clean_3star: bool = False,
    polish_generations_after_3star: int = 0,
    seed: int = 42,
    challenge_mode: bool = False,
    seed_placements: Sequence[TilePlacementHint] | None = None,
    locked_rcs: set[tuple[int, int]] | None = None,
    eval_dt: float = 0.25,
    robust_dts: Sequence[float] | None = None,
    on_generation: Callable[[EvolutionGenerationStats], None] | None = None,
    use_native: bool = True,
    evolution_mode: str = "placement",
    candidate_loadouts: Sequence[OperatorLoadout] | None = None,
    required_char_ids: Sequence[str] | None = None,
    spec_optimize_direction: str = "minimize",
) -> EvolutionaryPlacementResult:
    """Discover winning placements, squads, or minimal raising specs via Zero-JSON `(mu + lambda)` evolution."""
    from src.sim.battle_sim import (
        apply_predefined_roster_overlay,
        extract_battle_schedule,
        simulate_stage_battle,
    )
    from src.sim.native_bridge import (
        RETREAT_POLICY_TO_ID,
        SKILL_TIMING_TO_ID,
        NativePoolEntrySpec,
        compile_loadout_pool_native,
        compile_stage_native,
        is_native_sim_available,
        simulate_batch_genes_native,
    )

    evo_mode = str(evolution_mode or "placement").strip().lower()
    if evo_mode not in EVOLUTION_MODE_OPTIONS:
        evo_mode = "placement"
    req_cids = frozenset(str(c).strip() for c in (required_char_ids or ()) if str(c).strip())
    minimize_spec = evo_mode == "spec" and str(spec_optimize_direction or "minimize").lower() != "free"
    native_enabled = bool(use_native) and is_native_sim_available()

    check_dts: tuple[float, ...] = ()
    if robust_dts:
        seen_dts: list[float] = []
        for d_raw in robust_dts:
            dv = max(1.0 / 60.0, min(0.50, float(d_raw)))
            if not any(abs(dv - prev) <= 1e-6 for prev in seen_dts):
                seen_dts.append(dv)
        check_dts = tuple(seen_dts)
    primary_dt = check_dts[0] if check_dts else float(eval_dt)
    extra_robust_dts: tuple[float, ...] = check_dts[1:] if len(check_dts) >= 2 else ()

    t_start = time.perf_counter()
    pop_size = max(4, int(population_size))
    n_elites = max(1, min(pop_size, int(elite_count)))
    n_children = max(1, int(offspring_per_elite))
    n_gens = max(1, int(max_generations))

    if level_json is None and stage_repo is not None:
        level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
    schedule = extract_battle_schedule(stage, level_json, challenge_mode=challenge_mode)
    eff_roster = apply_predefined_roster_overlay(stage, roster)
    last_spawn_t = schedule.spawns[-1].spawn_time if schedule.spawns else 30.0
    enemy_route_tiles: set[tuple[int, int]] = set()
    for rt_obj in schedule.routes.values():
        if getattr(rt_obj, "motion", "WALK") == "FLY":
            continue
        for step_pt in rt_obj.steps:
            enemy_route_tiles.add((int(round(step_pt.row)), int(round(step_pt.col))))

    templates = _build_templates(
        stage,
        loadouts,
        forbid_locations=schedule.runes.forbid_locations,
        seed_placements=seed_placements,
        locked_rcs=locked_rcs,
        enemy_route_tiles=enemy_route_tiles,
        include_static_tokens=(evo_mode != "squad"),
    )
    if not templates:
        empty_sim = simulate_stage_battle(
            stage,
            [],
            level_json=level_json,
            stage_repo=stage_repo,
            roster=eff_roster,
            challenge_mode=challenge_mode,
            _schedule=schedule,
        )
        return EvolutionaryPlacementResult(
            placements=[],
            sim_result=empty_sim,
            evolution_mode=evo_mode,
            population_size=pop_size,
            elite_count=n_elites,
            offspring_per_elite=n_children,
            summary_kr="진화 탐색 대상 오퍼레이터가 없습니다.",
        )

    candidate_pool = (
        _build_candidate_pool_with_tiles(
            stage,
            loadouts,
            candidate_loadouts,
            forbid_locations=schedule.runes.forbid_locations,
        )
        if evo_mode == "squad"
        else None
    )
    cand_token_specs = (
        _build_candidate_token_specs(
            stage,
            candidate_pool,
            forbid_locations=schedule.runes.forbid_locations,
        )
        if (evo_mode == "squad" and candidate_pool)
        else None
    )
    if evo_mode == "squad" and (not candidate_pool or len(candidate_pool) <= len(loadouts)):
        # No extra candidates available -> cleanly stay in squad mode with existing loadouts
        pass

    # Precompile stage + Zero-JSON LoadoutPool ONCE for the entire evolutionary run!
    compiled_stage = None
    compiled_pool = None
    pool_k2i: dict[str, int] = {}
    pool_labels: list[str] = []
    tokens_by_owner: dict[int, list[_UnitTemplate]] = {}
    for tpl in templates:
        if tpl.is_token and tpl.owner_slot_idx is not None:
            tokens_by_owner.setdefault(tpl.owner_slot_idx, []).append(tpl)
    stage_card_tpls = [tpl for tpl in templates if tpl.is_stage_card]

    if native_enabled:
        compiled_stage, sched_n, runes_n = compile_stage_native(
            stage,
            level_json=level_json,
            stage_repo=stage_repo,
            challenge_mode=challenge_mode,
            schedule=schedule,
        )
        pool_specs: list[NativePoolEntrySpec] = []
        if evo_mode == "squad" and candidate_pool:
            for c_idx, (c_lo, _, _) in enumerate(candidate_pool):
                pool_specs.append(
                    NativePoolEntrySpec(
                        key=f"cand:{c_idx}",
                        loadout=c_lo,
                        build_stat_curve=False,
                    )
                )
                for ti, tok_tpl in enumerate((cand_token_specs or {}).get(c_idx, ())):
                    pool_specs.append(
                        NativePoolEntrySpec(
                            key=f"cand:{c_idx}:tok:{ti}",
                            loadout=c_lo,
                            is_token=True,
                            token_name=tok_tpl.token_name,
                            token_index=tok_tpl.token_index,
                            token_total=tok_tpl.token_total,
                            uses_deploy_limit=tok_tpl.uses_deploy_limit,
                            role_tag=tok_tpl.role_tag,
                        )
                    )
        for tpl in templates:
            if tpl.is_stage_card:
                pool_specs.append(
                    NativePoolEntrySpec(
                        key=f"slot:{tpl.slot_idx}",
                        card_device_id=tpl.stage_card_id,
                    )
                )
            elif tpl.is_token:
                pool_specs.append(
                    NativePoolEntrySpec(
                        key=f"slot:{tpl.slot_idx}",
                        loadout=tpl.loadout,
                        is_token=True,
                        token_name=tpl.token_name,
                        token_index=tpl.token_index,
                        token_total=tpl.token_total,
                        uses_deploy_limit=tpl.uses_deploy_limit,
                        role_tag=tpl.role_tag,
                    )
                )
            elif evo_mode == "spec":
                for ph in _valid_phases_for_loadout(tpl.loadout):
                    pool_specs.append(
                        NativePoolEntrySpec(
                            key=f"slot:{tpl.slot_idx}:p{ph}",
                            loadout=tpl.loadout,
                            phase=ph,
                            role_tag=tpl.role_tag,
                            build_stat_curve=True,
                        )
                    )
            else:
                pool_specs.append(
                    NativePoolEntrySpec(
                        key=f"slot:{tpl.slot_idx}",
                        loadout=tpl.loadout,
                        role_tag=tpl.role_tag,
                    )
                )
        compiled_pool, pool_k2i, pool_labels = compile_loadout_pool_native(
            stage,
            pool_specs,
            schedule=sched_n,
            runes=runes_n,
            roster=eff_roster,
        )

    def _encode_genome_episode(
        genome: PlacementGenome,
        *,
        dt_override: float | None = None,
    ) -> tuple[float, bool, list[tuple[Any, ...]]]:
        units: list[tuple[Any, ...]] = []
        occupied_main: set[tuple[int, int]] = {
            (genome.genes[m].row, genome.genes[m].col) for m in genome.deploy_order
        }
        for main_idx in genome.deploy_order:
            tpl = templates[main_idx]
            g = genome.genes[main_idx]
            if evo_mode == "squad" and candidate_pool and 0 <= g.loadout_idx < len(candidate_pool):
                pidx = pool_k2i[f"cand:{g.loadout_idx}"]
            elif evo_mode == "spec":
                eff_ph = g.phase if g.phase >= 0 else _valid_phases_for_loadout(tpl.loadout)[-1]
                pidx = pool_k2i.get(f"slot:{main_idx}:p{eff_ph}", pool_k2i.get(f"slot:{main_idx}", 0))
            else:
                pidx = pool_k2i[f"slot:{main_idx}"]

            sk_id = (
                SKILL_TIMING_TO_ID.get(_SKILL_TIMING_TO_ENGINE.get(g.skill_timing, "auto"), 0)
                if g.skill_timing != "AUTO"
                else 0
            )
            ret_id = (
                RETREAT_POLICY_TO_ID.get(_RETREAT_POLICY_TO_ENGINE.get(g.retreat_policy, "auto"), 0)
                if g.retreat_policy != "KEEP"
                else 0
            )
            redep = (
                (float(g.redeploy_at_sec), 0, int(g.redeploy_row), int(g.redeploy_col), int(g.redeploy_dir))
                if (g.redeploy_at_sec > 0.0 and g.redeploy_row >= 0 and g.redeploy_col >= 0)
                else None
            )
            lv_arg = int(g.level) if (evo_mode == "spec" and g.level >= 1) else -1
            fav_arg = int(g.favor_percent) if (evo_mode == "spec" and g.favor_percent >= 0) else -1
            owner_pos = len(units)
            units.append(
                (pidx, g.row, g.col, g.direction, lv_arg, fav_arg, sk_id, ret_id, -1, tpl.pre_deployed, redep, None)
            )
            occupied_main.add((g.row, g.col))
            if evo_mode == "squad" and cand_token_specs is not None and g.loadout_idx >= 0:
                dyn_specs = cand_token_specs.get(g.loadout_idx) or ()
                for dyn_tpl, (tr, tc), tdir in _place_dynamic_tokens_for_owner(
                    (g.row, g.col), g.direction, dyn_specs, occupied_main, rows_n, cols_n
                ):
                    tok_key = f"cand:{g.loadout_idx}:tok:{dyn_tpl.slot_idx}"
                    if tok_key in pool_k2i:
                        units.append(
                            (
                                pool_k2i[tok_key],
                                tr,
                                tc,
                                tdir,
                                -1,
                                -1,
                                0,
                                0,
                                owner_pos,
                                False,
                                None,
                                None,
                            )
                        )
            elif evo_mode != "squad":
                for tok_tpl in tokens_by_owner.get(main_idx, ()):
                    tg = genome.genes[tok_tpl.slot_idx]
                    units.append(
                        (
                            pool_k2i[f"slot:{tok_tpl.slot_idx}"],
                            tg.row,
                            tg.col,
                            tg.direction,
                            -1,
                            -1,
                            0,
                            0,
                            owner_pos,
                            False,
                            None,
                            None,
                        )
                    )
                    occupied_main.add((tg.row, tg.col))
        seen_mines: set[tuple[int, int]] = set()
        for c_tpl in stage_card_tpls:
            cg = genome.genes[c_tpl.slot_idx]
            if cg.row < 0 or cg.col < 0:
                continue
            crc = (cg.row, cg.col)
            if crc in occupied_main or crc in seen_mines:
                continue
            seen_mines.add(crc)
            mine_opt = (float(cg.mine_delay_sec), 0) if cg.mine_delay_sec > 0.0 else None
            units.append(
                (pool_k2i[f"slot:{c_tpl.slot_idx}"], cg.row, cg.col, 0, -1, -1, 0, 0, -1, False, None, mine_opt)
            )
        return (float(primary_dt if dt_override is None else dt_override), True, units)

    def _compute_fitness(genome: PlacementGenome, res: BattleSimResult) -> tuple[Any, ...]:
        base_f = _evolution_fitness(res, last_spawn_t)
        if not minimize_spec:
            return base_f
        # In "spec" minimize mode: achieve clean 3★ first, then drive raising footprint DOWN!
        fp = _genome_spec_footprint(genome, templates, candidate_pool)
        spec_bonus = round(1.0 - fp, 4) if res.cleared else 0.0
        # Before the last element (speed/duration tiebreak); appended after it, spec almost never decided a comparison
        return base_f[:-1] + (spec_bonus,) + base_f[-1:]

    rows_n = len(stage.tile_grid)
    cols_n = len(stage.tile_grid[0]) if rows_n else 0
    rng = random.Random(int(seed))
    eval_cache: dict[tuple[Any, ...], tuple[tuple[Any, ...], BattleSimResult]] = {}
    total_evals = 0
    total_cache_hits = 0

    def _eval_genome(genome: PlacementGenome) -> tuple[tuple[Any, ...], BattleSimResult, bool]:
        nonlocal total_evals, total_cache_hits
        sig = genome.signature()
        cached = eval_cache.get(sig)
        if cached is not None:
            total_cache_hits += 1
            return cached[0], cached[1], True
        hints, sk_map, ret_map, redep_map, mine_t_map = _decode_genome(
            stage,
            genome,
            templates,
            eff_roster,
            candidate_pool=candidate_pool,
            cand_token_specs=cand_token_specs,
        )
        g_specs = _extract_unit_specs(genome, templates, candidate_pool)
        g_roster = _overlay_genome_roster(eff_roster, g_specs)
        res = simulate_stage_battle(
            stage,
            hints,
            level_json=level_json,
            roster=g_roster,
            challenge_mode=challenge_mode,
            respect_input_order=True,
            retreat_policies=ret_map or None,
            skill_timings=sk_map or None,
            redeploy_specs=redep_map or None,
            mine_timings=mine_t_map or None,
            dt=primary_dt,
            snapshot_interval=9999.0,
            _schedule=schedule,
        )
        total_evals += 1
        if res.cleared and extra_robust_dts:
            worst_res = res
            worst_key = _evolution_fitness(res, last_spawn_t)
            for x_dt in extra_robust_dts:
                x_res = simulate_stage_battle(
                    stage,
                    hints,
                    level_json=level_json,
                    roster=g_roster,
                    challenge_mode=challenge_mode,
                    respect_input_order=True,
                    retreat_policies=ret_map or None,
                    skill_timings=sk_map or None,
                    redeploy_specs=redep_map or None,
                    mine_timings=mine_t_map or None,
                    dt=x_dt,
                    snapshot_interval=9999.0,
                    _schedule=schedule,
                )
                total_evals += 1
                x_key = _evolution_fitness(x_res, last_spawn_t)
                if x_key < worst_key:
                    worst_res = x_res
                    worst_key = x_key
                if not x_res.cleared:
                    break
            res = worst_res
        fit = _compute_fitness(genome, res)
        eval_cache[sig] = (fit, res)
        return fit, res, False

    # Classify high-danger tiles for Dual-Niche HOLD (틀어막기) vs AVOID (피하기) exploration
    danger_stance = classify_stage_danger_stance(stage, level_json=level_json)
    hd_tiles = danger_stance.high_danger_tiles

    # Generation 0: random legal individuals with Dual-Niche HOLD/AVOID split when high-danger tiles exist
    population: list[PlacementGenome] = []
    seen_gen0: set[tuple[Any, ...]] = set()
    attempts = 0
    n_hold_target = int(pop_size * 0.40) if hd_tiles else 0
    n_avoid_target = int(pop_size * 0.40) if hd_tiles else 0
    while len(population) < pop_size and attempts < pop_size * 5:
        attempts += 1
        cur_n = len(population)
        anchor_hi = evo_mode == "spec" and cur_n < max(4, int(pop_size * 0.35))
        if hd_tiles:
            if cur_n < n_hold_target:
                niche = "HOLD"
            elif cur_n < n_hold_target + n_avoid_target:
                niche = "AVOID"
            else:
                niche = "FREE"
        else:
            niche = "FREE"
        g = _random_genome(
            templates,
            rng,
            rows=rows_n,
            cols=cols_n,
            evolution_mode=evo_mode,
            candidate_pool=candidate_pool,
            required_char_ids=req_cids,
            anchor_high_spec=anchor_hi,
            danger_niche=niche,
            high_danger_tiles=hd_tiles,
        )
        sig = g.signature()
        if sig not in seen_gen0 or attempts >= pop_size * 3:
            seen_gen0.add(sig)
            population.append(g)

    history: list[EvolutionGenerationStats] = []
    best_genome = population[0]
    best_fit: tuple[Any, ...] | None = None
    best_res: BattleSimResult | None = None
    first_3star_gen: int | None = None
    clear_hall_of_fame: dict[
        tuple[Any, ...], tuple[tuple[Any, ...], int, PlacementGenome, BattleSimResult]
    ] = {}

    thr_ratio = max(0.10, min(1.0, float(target_clear_ratio)))
    threshold_count = max(1, int(round(pop_size * thr_ratio)))
    patience = max(1, int(plateau_patience))
    peak_3star_seen = -1
    peak_cleared_seen = -1
    peak_progress_seen = -1.0
    stagnant_gens = 0
    stop_reason = "max_generations"
    threat_scorer = _AdaptiveThreatScorer(stage)
    base_modes = ("local", "local", "local", "medium", "medium", "medium", "multi", "multi", "crossover")

    for gen in range(n_gens):
        g_t0 = time.perf_counter()
        gen_evals = 0
        gen_hits = 0
        scored: list[tuple[tuple[Any, ...], PlacementGenome, BattleSimResult]] = []

        # Evaluate all uncached genomes in Rust `rayon` with ZERO per-episode JSON!
        seen_batch: set[tuple[Any, ...]] = set()
        if native_enabled and compiled_stage is not None and compiled_pool is not None:
            uncached_sigs: list[tuple[Any, ...]] = []
            uncached_genomes: list[PlacementGenome] = []
            uncached_eps: list[tuple[float, bool, list[tuple[Any, ...]]]] = []
            for genome in population:
                sig = genome.signature()
                if sig not in eval_cache and sig not in seen_batch:
                    seen_batch.add(sig)
                    uncached_sigs.append(sig)
                    uncached_genomes.append(genome)
                    uncached_eps.append(_encode_genome_episode(genome))
            if uncached_eps:
                batch_results = simulate_batch_genes_native(
                    stage,
                    compiled_stage,
                    compiled_pool,
                    uncached_eps,
                    labels_by_idx=pool_labels,
                    record_events=True,
                )
                total_evals += len(batch_results)
                gen_evals += len(batch_results)
                if extra_robust_dts:
                    cleared_idxs = [i for i, r in enumerate(batch_results) if r.cleared]
                    if cleared_idxs:
                        extra_pairs: list[tuple[int, tuple[float, bool, list[tuple[Any, ...]]]]] = []
                        for x_dt in extra_robust_dts:
                            for idx_c in cleared_idxs:
                                ep_base = uncached_eps[idx_c]
                                extra_pairs.append((idx_c, (float(x_dt), ep_base[1], ep_base[2])))
                        extra_results = simulate_batch_genes_native(
                            stage,
                            compiled_stage,
                            compiled_pool,
                            [ep for _, ep in extra_pairs],
                            labels_by_idx=pool_labels,
                            record_events=True,
                        )
                        total_evals += len(extra_results)
                        gen_evals += len(extra_results)
                        worst_keys = {
                            idx_c: _evolution_fitness(batch_results[idx_c], last_spawn_t)
                            for idx_c in cleared_idxs
                        }
                        for (idx_c, _), x_res in zip(extra_pairs, extra_results):
                            x_key = _evolution_fitness(x_res, last_spawn_t)
                            if x_key < worst_keys[idx_c]:
                                batch_results[idx_c] = x_res
                                worst_keys[idx_c] = x_key
                for sig, g_u, res in zip(uncached_sigs, uncached_genomes, batch_results):
                    eval_cache[sig] = (_compute_fitness(g_u, res), res)

        seen_in_gen: set[tuple[Any, ...]] = set()
        for genome in population:
            sig = genome.signature()
            if native_enabled and sig in eval_cache:
                fit, res = eval_cache[sig]
                if sig in seen_in_gen or sig not in seen_batch:
                    total_cache_hits += 1
                    gen_hits += 1
                seen_in_gen.add(sig)
            else:
                fit, res, was_hit = _eval_genome(genome)
                if was_hit:
                    gen_hits += 1
                else:
                    gen_evals += 1
            scored.append((fit, genome, res))
            if res.cleared:
                g_sig = genome.signature()
                if g_sig not in clear_hall_of_fame:
                    clear_hall_of_fame[g_sig] = (fit, gen, genome, res)

        scored.sort(key=lambda item: item[0], reverse=True)

        # Dual-Archive Elitism: ~70% selected by Dynamic Adaptive Threat score (bridges out of
        # 2★ boss-leak local optima) + ~30% by true unweighted objective (preserves mob lanes).
        scored_by_threat = sorted(
            scored,
            key=lambda item: threat_scorer.score_tuple(item[2], last_spawn_t),
            reverse=True,
        )
        elites: list[tuple[tuple[Any, ...], PlacementGenome, BattleSimResult]] = []
        seen_elite_sigs: set[tuple[Any, ...]] = set()
        n_threat_elites = max(1, (n_elites * 7) // 10)
        for item in scored_by_threat:
            sig = item[1].signature()
            if sig not in seen_elite_sigs:
                seen_elite_sigs.add(sig)
                elites.append(item)
                if len(elites) >= n_threat_elites:
                    break
        for item in scored:
            if len(elites) >= n_elites:
                break
            sig = item[1].signature()
            if sig not in seen_elite_sigs:
                seen_elite_sigs.add(sig)
                elites.append(item)
        if len(elites) < n_elites:
            for item in scored:
                if len(elites) >= n_elites:
                    break
                elites.append(item)

        # Escalate Threat weights of enemies still leaking among current elites
        threat_scorer.update_from_elites([r for _, _, r in elites])

        top_fit, top_genome, top_res = scored[0]
        if best_fit is None or top_fit > best_fit:
            best_fit = top_fit
            best_genome = top_genome
            best_res = top_res

        cleared_cnt = sum(1 for _, _, r in scored if r.cleared)
        star3_cnt = sum(1 for _, _, r in scored if _is_clean_3star(r))
        unique_cleared_sigs = {g.signature() for _, g, r in scored if r.cleared}
        unique_3star_sigs = {g.signature() for _, g, r in scored if _is_clean_3star(r)}
        avg_elite_kills = sum(r.enemies_killed for _, _, r in elites) / max(1, len(elites))

        g_stats = EvolutionGenerationStats(
            generation=gen,
            population_size=len(population),
            evals_run=gen_evals,
            cache_hits=gen_hits,
            elapsed_sec=round(time.perf_counter() - g_t0, 2),
            best_cleared=bool(top_res.cleared),
            best_stars=int(top_res.stars),
            best_kills=int(top_res.enemies_killed),
            total_enemies=int(top_res.total_enemies),
            best_leaks=int(top_res.leaked_count),
            best_deaths=int(top_res.ally_deaths),
            best_duration_sec=round(float(top_res.duration_sec), 1),
            best_score=compute_sim_total_score(top_res, last_spawn_t),
            top_elites_avg_kills=round(avg_elite_kills, 1),
            cleared_count=cleared_cnt,
            three_star_count=star3_cnt,
            unique_cleared_count=len(unique_cleared_sigs),
            unique_3star_count=len(unique_3star_sigs),
        )
        history.append(g_stats)
        if on_generation is not None:
            on_generation(g_stats)

        if _is_clean_3star(top_res) and first_3star_gen is None:
            first_3star_gen = gen

        # Track saturation / improvement across generations (keep evolving past 2★ leaks while boss/damage progress rises!)
        top_progress = max(
            float(r.enemies_killed) + float(r.unkilled_damage_progress) + 3.0 * float(r.boss_damage_progress)
            for _, _, r in elites
        )
        improved_peak = (
            star3_cnt > peak_3star_seen
            or (peak_3star_seen <= 0 and cleared_cnt > peak_cleared_seen)
            or (peak_3star_seen <= 0 and top_progress > peak_progress_seen + 0.05)
        )
        if star3_cnt > peak_3star_seen:
            peak_3star_seen = star3_cnt
        if cleared_cnt > peak_cleared_seen:
            peak_cleared_seen = cleared_cnt
        if top_progress > peak_progress_seen:
            peak_progress_seen = top_progress

        if improved_peak:
            stagnant_gens = 0
        else:
            stagnant_gens += 1

        if maximize_clears:
            if star3_cnt >= threshold_count:
                stop_reason = "threshold_reached"
                break
            # Allow at least Gen 0 -> Gen 1 -> Gen 2 before declaring plateau saturation
            if gen >= 2 and stagnant_gens >= patience:
                stop_reason = "plateau_saturated"
                break
        elif stop_on_clean_3star and first_3star_gen is not None:
            if (gen - first_3star_gen) >= max(0, int(polish_generations_after_3star)):
                stop_reason = "early_3star"
                break

        if gen + 1 >= n_gens:
            stop_reason = "max_generations"
            break

        # Reproduce next generation: keep top `n_elites` + spawn `n_children` distinct mutants per elite
        next_pop: list[PlacementGenome] = [g for _, g, _ in elites]
        elite_genomes = [g for _, g, _ in elites]
        has_clear_already = bool(clear_hall_of_fame)
        for e_idx, elite_g in enumerate(elite_genomes):
            parent_sig = elite_g.signature()
            for c_idx in range(n_children):
                mode = base_modes[c_idx % len(base_modes)]
                mate = None
                if mode == "crossover" and len(elite_genomes) >= 2:
                    mate_choices = [eg for j, eg in enumerate(elite_genomes) if j != e_idx]
                    mate = rng.choice(mate_choices)
                child = _mutate_genome(
                    elite_g,
                    templates,
                    rng,
                    rows=rows_n,
                    cols=cols_n,
                    mode=mode,
                    mate=mate,
                    evolution_mode=evo_mode,
                    candidate_pool=candidate_pool,
                    required_char_ids=req_cids,
                    bias_minimize_spec=minimize_spec and has_clear_already,
                )
                for _ in range(2):
                    if child.signature() != parent_sig:
                        break
                    child = _mutate_genome(
                        elite_g,
                        templates,
                        rng,
                        rows=rows_n,
                        cols=cols_n,
                        mode="medium",
                        mate=mate,
                        evolution_mode=evo_mode,
                        candidate_pool=candidate_pool,
                        required_char_ids=req_cids,
                        bias_minimize_spec=minimize_spec and has_clear_already,
                    )
                next_pop.append(child)
        population = next_pop

    def _replay_genome_for_playback(
        genome: PlacementGenome,
        eval_res: BattleSimResult | None,
    ) -> tuple[
        list[TilePlacementHint],
        dict[tuple[int, int], str],
        dict[tuple[int, int], str],
        dict[tuple[int, int], dict[str, Any]],
        dict[tuple[int, int], tuple[float, int]],
        BattleSimResult,
        float,
        dict[str, dict[str, int]],
        float,
    ]:
        c_specs = _extract_unit_specs(genome, templates, candidate_pool)
        c_roster = _overlay_genome_roster(eff_roster, c_specs)
        c_fp = _genome_spec_footprint(genome, templates, candidate_pool) if evo_mode == "spec" else 0.0
        c_hints, c_sk, c_ret, c_redep, c_mine_t = _decode_genome(
            stage,
            genome,
            templates,
            c_roster,
            candidate_pool=candidate_pool,
            cand_token_specs=cand_token_specs,
        )
        if extra_robust_dts:
            sim_primary = simulate_stage_battle(
                stage,
                c_hints,
                level_json=level_json,
                roster=c_roster,
                challenge_mode=challenge_mode,
                respect_input_order=True,
                retreat_policies=c_ret or None,
                skill_timings=c_sk or None,
                redeploy_specs=c_redep or None,
                mine_timings=c_mine_t or None,
                dt=primary_dt,
                snapshot_interval=0.25,
                _schedule=schedule,
            )
            if sim_primary.cleared:
                worst_sim = sim_primary
                worst_dt = primary_dt
                worst_key = _evolution_fitness(sim_primary, last_spawn_t)
                for x_dt in extra_robust_dts:
                    x_sim = simulate_stage_battle(
                        stage,
                        c_hints,
                        level_json=level_json,
                        roster=c_roster,
                        challenge_mode=challenge_mode,
                        respect_input_order=True,
                        retreat_policies=c_ret or None,
                        skill_timings=c_sk or None,
                        redeploy_specs=c_redep or None,
                        mine_timings=c_mine_t or None,
                        dt=x_dt,
                        snapshot_interval=9999.0,
                        _schedule=schedule,
                    )
                    x_key = _evolution_fitness(x_sim, last_spawn_t)
                    if (not x_sim.cleared) or x_key < worst_key:
                        worst_sim = x_sim
                        worst_dt = x_dt
                        worst_key = x_key
                    if not x_sim.cleared:
                        return c_hints, c_sk, c_ret, c_redep, c_mine_t, x_sim, x_dt, c_specs, c_fp
                # All robust_dts cleared -> keep primary playback frames with worst-case star/score parity
                if worst_sim is not sim_primary and worst_sim.stars < sim_primary.stars:
                    return c_hints, c_sk, c_ret, c_redep, c_mine_t, worst_sim, worst_dt, c_specs, c_fp
            return c_hints, c_sk, c_ret, c_redep, c_mine_t, sim_primary, primary_dt, c_specs, c_fp

        sim_20 = simulate_stage_battle(
            stage,
            c_hints,
            level_json=level_json,
            roster=c_roster,
            challenge_mode=challenge_mode,
            respect_input_order=True,
            retreat_policies=c_ret or None,
            skill_timings=c_sk or None,
            redeploy_specs=c_redep or None,
            mine_timings=c_mine_t or None,
            dt=0.20,
            snapshot_interval=0.25,
            _schedule=schedule,
        )
        needs_exact_dt = False
        if abs(float(eval_dt) - 0.20) > 1e-6 and eval_res is not None:
            if _is_clean_3star(eval_res) and not _is_clean_3star(sim_20):
                needs_exact_dt = True
            elif eval_res.cleared and not sim_20.cleared:
                needs_exact_dt = True
        if needs_exact_dt:
            sim_exact = simulate_stage_battle(
                stage,
                c_hints,
                level_json=level_json,
                roster=c_roster,
                challenge_mode=challenge_mode,
                respect_input_order=True,
                retreat_policies=c_ret or None,
                skill_timings=c_sk or None,
                redeploy_specs=c_redep or None,
                mine_timings=c_mine_t or None,
                dt=float(eval_dt),
                snapshot_interval=0.25,
                _schedule=schedule,
            )
            if _evolution_fitness(sim_exact, last_spawn_t) > _evolution_fitness(sim_20, last_spawn_t):
                return c_hints, c_sk, c_ret, c_redep, c_mine_t, sim_exact, float(eval_dt), c_specs, c_fp
        return c_hints, c_sk, c_ret, c_redep, c_mine_t, sim_20, 0.20, c_specs, c_fp

    max_clear_variants = 5
    discovered_clears: list[DiscoveredClearVariant] = []
    if clear_hall_of_fame:
        hof_sorted = sorted(
            clear_hall_of_fame.values(),
            key=lambda item: (1 if _is_clean_3star(item[3]) else 0, item[0], -item[1]),
            reverse=True,
        )
        selected_hof: list[tuple[tuple[Any, ...], int, PlacementGenome, BattleSimResult]] = []
        seen_pos_keys: set[tuple[Any, ...]] = set()
        for item in hof_sorted:
            pos_key = tuple(
                (g.loadout_idx, g.phase, g.level, g.row, g.col, g.direction)
                if evo_mode != "placement"
                else (g.row, g.col, g.direction)
                for g in item[2].genes
            )
            if pos_key not in seen_pos_keys:
                seen_pos_keys.add(pos_key)
                selected_hof.append(item)
                if len(selected_hof) >= max_clear_variants:
                    break
        if len(selected_hof) < max_clear_variants:
            selected_sigs = {item[2].signature() for item in selected_hof}
            for item in hof_sorted:
                if item[2].signature() in selected_sigs:
                    continue
                selected_hof.append(item)
                selected_sigs.add(item[2].signature())
                if len(selected_hof) >= max_clear_variants:
                    break

        verified_rows: list[
            tuple[
                int,
                float,
                list[TilePlacementHint],
                BattleSimResult,
                dict[tuple[int, int], str],
                dict[tuple[int, int], str],
                dict[tuple[int, int], dict[str, Any]],
                dict[tuple[int, int], tuple[float, int]],
                dict[str, dict[str, int]],
                float,
            ]
        ] = []
        for _fit_h, disc_gen, g_h, eval_r in selected_hof:
            c_hints, c_sk, c_ret, c_redep, c_mine_t, c_sim, c_dt, c_specs, c_fp = _replay_genome_for_playback(
                g_h, eval_r
            )
            if c_sim.cleared:
                verified_rows.append(
                    (disc_gen, c_dt, c_hints, c_sim, c_ret, c_sk, c_redep, c_mine_t, c_specs, c_fp)
                )

        verified_rows.sort(
            key=lambda row: (
                1 if _is_clean_3star(row[3]) else 0,
                1 if row[3].cleared else 0,
                int(row[3].stars),
                -int(row[3].ally_deaths),
                round(1.0 - row[9], 4) if minimize_spec else 0.0,
                1 if abs(row[1] - 0.20) <= 1e-6 else 0,
                compute_sim_total_score(row[3], last_spawn_t),
            ),
            reverse=True,
        )
        discovered_clears = [
            DiscoveredClearVariant(
                rank=idx + 1,
                discovered_gen=row[0],
                sim_dt=round(float(row[1]), 3),
                placements=row[2],
                sim_result=row[3],
                retreat_policies=row[4],
                skill_timings=row[5],
                redeploy_specs=row[6],
                mine_timings=row[7],
                unit_specs=row[8],
                spec_footprint=row[9],
            )
            for idx, row in enumerate(verified_rows)
        ]

    if discovered_clears:
        winner = discovered_clears[0]
        final_hints = winner.placements
        final_sim = winner.sim_result
        final_ret = winner.retreat_policies
        final_sk = winner.skill_timings
        final_redep = winner.redeploy_specs
        final_mine_t = winner.mine_timings
        final_dt = winner.sim_dt
        final_specs = winner.unit_specs
        final_fp = winner.spec_footprint
    else:
        (
            final_hints,
            final_sk,
            final_ret,
            final_redep,
            final_mine_t,
            final_sim,
            final_dt,
            final_specs,
            final_fp,
        ) = _replay_genome_for_playback(best_genome, best_res)

    elapsed_total = round(time.perf_counter() - t_start, 2)
    difficulty = assess_evolution_difficulty(
        history,
        population_size=pop_size,
        max_generations=n_gens,
        target_clear_ratio=thr_ratio,
        stop_reason=stop_reason,
    )
    mode_lbl = {"placement": "배치 진화", "squad": "편성+배치 진화", "spec": "최소 육성 스펙 진화"}.get(
        evo_mode, "진화 탐색"
    )
    spec_note = f" · 평균육성 {round(final_fp * 100)}%" if evo_mode == "spec" and final_specs else ""
    gen0_kills = history[0].best_kills if history else 0
    if _is_clean_3star(final_sim):
        summary = (
            f"{mode_lbl} {len(history)}세대 완료 · 난이도 [{difficulty.label_kr} {difficulty.difficulty_score:.1f}/100]{spec_note} "
            f"(최대 동시 3★ {difficulty.max_concurrent_3star}/{pop_size}개 · "
            f"재생 가능 클리어 {len(discovered_clears)}종 · "
            f"{f'Gen {difficulty.threshold_gen} 임계치 도달' if difficulty.threshold_reached else '포화 수렴'} · "
            f"최종 3★ {final_sim.duration_sec:.1f}s · 시뮬 {total_evals}회, {elapsed_total:.1f}s)"
        )
    elif final_sim.cleared:
        summary = (
            f"{mode_lbl} {len(history)}세대 완료 · 난이도 [{difficulty.label_kr} {difficulty.difficulty_score:.1f}/100]{spec_note} "
            f"(최대 동시 클리어 {difficulty.max_concurrent_cleared}/{pop_size}개 · "
            f"재생 가능 클리어 {len(discovered_clears)}종 · "
            f"최고 {final_sim.stars}★ {final_sim.enemies_killed}/{final_sim.total_enemies} · 시뮬 {total_evals}회, {elapsed_total:.1f}s)"
        )
    else:
        summary = (
            f"{mode_lbl} {len(history)}세대 완료 · 난이도 [{difficulty.label_kr} {difficulty.difficulty_score:.1f}/100] "
            f"(Gen0 {gen0_kills}/{final_sim.total_enemies} → 최고 {final_sim.enemies_killed}/{final_sim.total_enemies} · "
            f"시뮬 {total_evals}회, {elapsed_total:.1f}s)"
        )

    if hd_tiles:
        held_cnt = sum(1 for h in final_hints if (not h.is_token) and (h.row, h.col) in hd_tiles)
        win_stance = "HOLD" if held_cnt > 0 else "AVOID"
        win_lbl = f"틀어막기(HOLD, 고위험 {held_cnt}칸 점유)" if held_cnt > 0 else "피하기(AVOID, 고위험 타일 회피)"
        hva_summary = f"사전={danger_stance.recommended_stance} → 실전 승자={win_lbl}"
    else:
        win_stance = "NONE"
        hva_summary = "고위험 타일 없음"

    return EvolutionaryPlacementResult(
        placements=final_hints,
        sim_result=final_sim,
        retreat_policies=final_ret,
        skill_timings=final_sk,
        redeploy_specs=final_redep,
        mine_timings=final_mine_t,
        unit_specs=final_specs,
        spec_footprint=final_fp,
        evolution_mode=evo_mode,
        sim_dt=round(float(final_dt), 3),
        robust_dts=check_dts,
        discovered_clears=discovered_clears,
        generations_run=len(history),
        total_evals=total_evals,
        cache_hits=total_cache_hits,
        elapsed_sec=elapsed_total,
        population_size=pop_size,
        elite_count=n_elites,
        offspring_per_elite=n_children,
        stop_reason=stop_reason,
        difficulty=difficulty,
        history=history,
        summary_kr=summary,
        danger_stance_prior=danger_stance.recommended_stance,
        winning_danger_stance=win_stance,
        hold_vs_avoid_summary_kr=hva_summary,
    )
