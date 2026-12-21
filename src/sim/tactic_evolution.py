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
from src.sim.stage import HAZARD_TILE_KEYS, StageProfile, StageRepository


SKILL_TIMING_OPTIONS: tuple[str, ...] = ("AUTO", "HOLD_FOR_BOSS", "HOLD_FOR_WAVE")
RETREAT_POLICY_OPTIONS: tuple[str, ...] = ("KEEP", "RETREAT_AFTER_SKILL")


@dataclass(frozen=True)
class UnitGene:
    """Mutable tactical gene for one operator (or one of its tokens/summons)."""

    slot_idx: int  # Index into the operator/token template list
    row: int
    col: int
    direction: int  # 0=RIGHT, 1=DOWN, 2=LEFT, 3=UP
    skill_timing: str = "AUTO"
    retreat_policy: str = "KEEP"


@dataclass(frozen=True)
class PlacementGenome:
    """Complete chromosome representing a full squad layout, deploy order & timings."""

    genes: tuple[UnitGene, ...]  # Parallel to template list
    deploy_order: tuple[int, ...]  # Permutation of non-token template indices

    def signature(self) -> tuple[Any, ...]:
        return (
            self.deploy_order,
            tuple(
                (g.slot_idx, g.row, g.col, g.direction, g.skill_timing, g.retreat_policy)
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


@dataclass(frozen=True)
class EvolutionaryPlacementResult:
    """Final outcome of the (mu + lambda) evolutionary placement search."""

    placements: list[TilePlacementHint]
    sim_result: BattleSimResult
    retreat_policies: dict[tuple[int, int], str] = field(default_factory=dict)
    skill_timings: dict[tuple[int, int], str] = field(default_factory=dict)
    sim_dt: float = 0.20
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


def _build_templates(
    stage: StageProfile,
    loadouts: Sequence[OperatorLoadout],
    *,
    forbid_locations: frozenset[tuple[int, int]],
    seed_placements: Sequence[TilePlacementHint] | None = None,
    locked_rcs: set[tuple[int, int]] | None = None,
    enemy_route_tiles: set[tuple[int, int]] | None = None,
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
                role_tag=(seed_h.role_tag if seed_h and seed_h.role_tag else ""),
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
        ts = resolve_token_deploy_spec(lo)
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
            # Cap evolved mine slots to 6 (each gene can also toggle off to (-1,-1)) to keep DP & search efficient
            n_slots = min(6, max(1, total_cnt))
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


def _random_genome(
    templates: Sequence[_UnitTemplate],
    rng: random.Random,
    *,
    rows: int,
    cols: int,
    prefer_safe_prob: float = 0.85,
) -> PlacementGenome:
    """Create one completely random legal placement genome."""
    occupied: set[tuple[int, int]] = set()
    genes: list[UnitGene | None] = [None] * len(templates)

    # First reserve locked placements
    for tpl in templates:
        if tpl.locked_rc is not None:
            occupied.add(tpl.locked_rc)
            genes[tpl.slot_idx] = UnitGene(
                slot_idx=tpl.slot_idx,
                row=tpl.locked_rc[0],
                col=tpl.locked_rc[1],
                direction=tpl.locked_dir if tpl.locked_dir is not None else 0,
            )

    # Place unlocked main operators first, then tokens (so owner range is known)
    for pass_token in (False, True):
        for tpl in templates:
            if tpl.is_token != pass_token or genes[tpl.slot_idx] is not None:
                continue
            if tpl.is_stage_card:
                # Optional gimmick slot: ~30% start unused (-1, -1) so evolution tunes optimal mine count (0..6)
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
                genes[tpl.slot_idx] = UnitGene(slot_idx=tpl.slot_idx, row=rc[0], col=rc[1], direction=0)
                continue
            owner_g = genes[tpl.owner_slot_idx] if (tpl.is_token and tpl.owner_slot_idx is not None) else None
            allowed = _token_allowed_tiles(tpl, owner_g, rows, cols)
            safe_allowed = tuple(rc for rc in allowed if rc in tpl.safe_tiles)
            pool = safe_allowed if (safe_allowed and rng.random() < prefer_safe_prob) else allowed
            free = [rc for rc in pool if rc not in occupied]
            if not free:
                free = [rc for rc in allowed if rc not in occupied]
            if not free:
                free = [rc for rc in tpl.legal_tiles if rc not in occupied]
            if not free:
                free = list(tpl.legal_tiles)
            rc = rng.choice(free)
            occupied.add(rc)
            direction = rng.randrange(4)
            sk_timing = "AUTO"
            if not tpl.is_token and rng.random() < 0.20:
                sk_timing = rng.choice(SKILL_TIMING_OPTIONS)
            ret_pol = "KEEP"
            if tpl.allow_retreat_mutation and rng.random() < 0.25:
                ret_pol = rng.choice(RETREAT_POLICY_OPTIONS)
            genes[tpl.slot_idx] = UnitGene(
                slot_idx=tpl.slot_idx,
                row=rc[0],
                col=rc[1],
                direction=direction,
                skill_timing=sk_timing,
                retreat_policy=ret_pol,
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
) -> PlacementGenome:
    """Spawn one mutated offspring from an elite parent (with optional crossover).

    Modes distribute the 9 offspring per elite across exploitation & exploration:
      - 'local': small neighbor tile shift (dist <= 2) or direction flip or deploy-order swap
      - 'medium': full tile relocation of 1 operator/token + direction/timing tweak
      - 'multi': coordinated simultaneous mutation of 2+ units to escape local optima
      - 'crossover': combine genes from two elites + light mutation
    """
    genes = list(parent.genes)
    order = list(parent.deploy_order)
    mutable_slots = [tpl.slot_idx for tpl in templates if tpl.locked_rc is None]
    main_mutable = [tpl.slot_idx for tpl in templates if (not tpl.is_token) and tpl.locked_rc is None]

    if mode == "crossover" and mate is not None and len(templates) >= 2:
        # Uniform crossover per operator (keeping owner + its tokens coupled)
        take_mate_main: set[int] = set()
        for tpl in templates:
            if not tpl.is_token and rng.random() < 0.5:
                take_mate_main.add(tpl.slot_idx)
        for tpl in templates:
            if tpl.locked_rc is not None:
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

    def _occupied_except(skip_idx: int) -> set[tuple[int, int]]:
        return {(g.row, g.col) for i, g in enumerate(genes) if i != skip_idx and g.row >= 0 and g.col >= 0}

    def _pick_neighbor_tile(tpl: _UnitTemplate, cur_rc: tuple[int, int], max_dist: int, occ: set[tuple[int, int]]) -> tuple[int, int]:
        cands = [
            rc
            for rc in tpl.legal_tiles
            if rc != cur_rc and rc not in occ and (abs(rc[0] - cur_rc[0]) + abs(rc[1] - cur_rc[1])) <= max_dist
        ]
        if not cands:
            cands = [rc for rc in tpl.safe_tiles if rc not in occ and rc != cur_rc]
        if not cands:
            cands = [rc for rc in tpl.legal_tiles if rc not in occ]
        return rng.choice(cands) if cands else cur_rc

    def _pick_any_tile(tpl: _UnitTemplate, cur_rc: tuple[int, int], occ: set[tuple[int, int]]) -> tuple[int, int]:
        pool = tpl.safe_tiles if (tpl.safe_tiles and rng.random() < 0.85) else tpl.legal_tiles
        cands = [rc for rc in pool if rc not in occ and rc != cur_rc]
        if not cands:
            cands = [rc for rc in tpl.legal_tiles if rc not in occ]
        return rng.choice(cands) if cands else cur_rc

    def _mutate_one(slot_idx: int, *, local_only: bool) -> None:
        tpl = templates[slot_idx]
        if tpl.locked_rc is not None:
            return
        g = genes[slot_idx]
        occ = _occupied_except(slot_idx)
        roll = rng.random()
        new_rc = (g.row, g.col)
        new_dir = g.direction
        new_timing = g.skill_timing
        new_retreat = g.retreat_policy

        if tpl.is_stage_card:
            # Stage gimmick mine/bomb mutation: toggle on/off or relocate along enemy ground route tiles
            if g.row < 0 or g.col < 0:
                new_rc = _pick_any_tile(tpl, (-1, -1), occ)
            elif roll < 0.20:
                new_rc = (-1, -1)
            elif local_only and roll < 0.65:
                new_rc = _pick_neighbor_tile(tpl, (g.row, g.col), 2, occ)
            else:
                new_rc = _pick_any_tile(tpl, (g.row, g.col), occ)
            genes[slot_idx] = UnitGene(slot_idx=slot_idx, row=new_rc[0], col=new_rc[1], direction=0)
            return

        if local_only:
            if roll < 0.45:
                new_rc = _pick_neighbor_tile(tpl, (g.row, g.col), 2, occ)
                if rng.random() < 0.35:
                    new_dir = rng.randrange(4)
            elif roll < 0.78:
                new_dir = (g.direction + rng.choice((1, 2, 3))) % 4
            else:
                if not tpl.is_token:
                    new_timing = rng.choice(SKILL_TIMING_OPTIONS)
                    if tpl.allow_retreat_mutation and rng.random() < 0.4:
                        new_retreat = rng.choice(RETREAT_POLICY_OPTIONS)
                else:
                    new_rc = _pick_neighbor_tile(tpl, (g.row, g.col), 3, occ)
        else:
            if roll < 0.75:
                new_rc = _pick_any_tile(tpl, (g.row, g.col), occ)
                new_dir = rng.randrange(4)
            else:
                new_rc = _pick_neighbor_tile(tpl, (g.row, g.col), 3, occ)
                new_dir = (g.direction + rng.choice((1, 2, 3))) % 4
            if not tpl.is_token and rng.random() < 0.25:
                new_timing = rng.choice(SKILL_TIMING_OPTIONS)
            if tpl.allow_retreat_mutation and rng.random() < 0.25:
                new_retreat = rng.choice(RETREAT_POLICY_OPTIONS)

        genes[slot_idx] = UnitGene(
            slot_idx=slot_idx,
            row=new_rc[0],
            col=new_rc[1],
            direction=new_dir,
            skill_timing=new_timing,
            retreat_policy=new_retreat,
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
        else:  # crossover + light polish
            pick = rng.choice(mutable_slots)
            _mutate_one(pick, local_only=True)

    # Repair any duplicate tiles OR out-of-owner-range tokens after mutation/crossover
    used_rcs: set[tuple[int, int]] = set()
    for pass_token in (False, True):
        for tpl in templates:
            if tpl.is_token != pass_token:
                continue
            g = genes[tpl.slot_idx]
            rc = (g.row, g.col)
            if tpl.is_stage_card and (rc[0] < 0 or rc[1] < 0):
                continue
            owner_g = genes[tpl.owner_slot_idx] if (tpl.is_token and tpl.owner_slot_idx is not None) else None
            allowed = _token_allowed_tiles(tpl, owner_g, rows, cols)
            if rc in used_rcs or (tpl.is_token and tpl.must_be_in_owner_range and rc not in allowed):
                free = [t_rc for t_rc in allowed if t_rc not in used_rcs]
                if not free:
                    free = [t_rc for t_rc in tpl.legal_tiles if t_rc not in used_rcs]
                if free:
                    rc = rng.choice(free)
                    genes[tpl.slot_idx] = UnitGene(
                        slot_idx=g.slot_idx,
                        row=rc[0],
                        col=rc[1],
                        direction=g.direction,
                        skill_timing=g.skill_timing,
                        retreat_policy=g.retreat_policy,
                    )
            used_rcs.add(rc)

    return PlacementGenome(genes=tuple(genes), deploy_order=tuple(order))


def _decode_genome(
    stage: StageProfile,
    genome: PlacementGenome,
    templates: Sequence[_UnitTemplate],
    roster: UserRoster | None,
) -> tuple[list[TilePlacementHint], dict[tuple[int, int], str], dict[tuple[int, int], str]]:
    """Convert a `PlacementGenome` into ordered `TilePlacementHint`s + timing/retreat maps."""
    hints: list[TilePlacementHint] = []
    skill_timings: dict[tuple[int, int], str] = {}
    retreat_policies: dict[tuple[int, int], str] = {}

    tokens_by_owner: dict[int, list[_UnitTemplate]] = {}
    for tpl in templates:
        if tpl.is_token and tpl.owner_slot_idx is not None:
            tokens_by_owner.setdefault(tpl.owner_slot_idx, []).append(tpl)

    for main_idx in genome.deploy_order:
        tpl = templates[main_idx]
        g = genome.genes[main_idx]
        h = create_manual_placement_hint(
            stage,
            tpl.loadout,
            g.row,
            g.col,
            g.direction,
            roster=roster,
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
            skill_timings[(g.row, g.col)] = g.skill_timing
        if g.retreat_policy != "KEEP":
            retreat_policies[(g.row, g.col)] = g.retreat_policy

        # Place owner's tokens strictly after owner
        rows_n = len(stage.tile_grid)
        cols_n = len(stage.tile_grid[0]) if rows_n else 0
        for tok_tpl in tokens_by_owner.get(main_idx, ()):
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

    return hints, skill_timings, retreat_policies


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
    on_generation: Callable[[EvolutionGenerationStats], None] | None = None,
    use_native: bool = True,
) -> EvolutionaryPlacementResult:
    """Discover winning placements and assess stage+squad difficulty via `(mu + lambda)` evolution.

    With default parameters (`population_size=100`, `elite_count=10`, `offspring_per_elite=9`):
      - Gen 0 creates 100 random legal placement individuals.
      - Selects the top 10 unique elites closest to clearing.
      - Each subsequent generation keeps the 10 elites and produces 9 mutated offspring per elite
        (`10 + 90 = 100` total individuals per generation).
      - When `maximize_clears=True` (default), continues evolving until simultaneous 3★ clears reach
        `target_clear_ratio` (default 70/100) or plateau for `plateau_patience` consecutive generations,
        and computes a quantitative `TacticDifficultyAssessment` (0..100).
    """
    from src.sim.battle_sim import (
        apply_predefined_roster_overlay,
        extract_battle_schedule,
        simulate_stage_battle,
    )
    from src.sim.fast_sim import simulate_batch_cpp

    sim_unpatched = (
        getattr(simulate_stage_battle, "__module__", "") == "src.sim.battle_sim"
        and getattr(simulate_stage_battle, "__qualname__", "") == "simulate_stage_battle"
    )
    batch_cpp_ok = bool(use_native) and sim_unpatched
    sim_backend = "auto" if use_native else "python"

    t_start = time.perf_counter()
    pop_size = max(4, int(population_size))
    n_elites = max(1, min(pop_size, int(elite_count)))
    n_children = max(1, int(offspring_per_elite))
    n_gens = max(1, int(max_generations))

    if level_json is None and stage_repo is not None:
        level_json = stage_repo.load_level_json_for_stage(stage.stage_id)
    schedule = extract_battle_schedule(stage, level_json)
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
            backend=sim_backend,
        )
        return EvolutionaryPlacementResult(
            placements=[],
            sim_result=empty_sim,
            population_size=pop_size,
            elite_count=n_elites,
            offspring_per_elite=n_children,
            summary_kr="진화 탐색 대상 오퍼레이터가 없습니다.",
        )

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
        hints, sk_map, ret_map = _decode_genome(stage, genome, templates, eff_roster)
        res = simulate_stage_battle(
            stage,
            hints,
            level_json=level_json,
            roster=eff_roster,
            challenge_mode=challenge_mode,
            respect_input_order=True,
            retreat_policies=ret_map or None,
            skill_timings=sk_map or None,
            dt=eval_dt,
            snapshot_interval=9999.0,
            _schedule=schedule,
            backend=sim_backend,
        )
        fit = _evolution_fitness(res, last_spawn_t)
        eval_cache[sig] = (fit, res)
        total_evals += 1
        return fit, res, False

    # Generation 0: 100 random legal placement individuals
    population: list[PlacementGenome] = []
    seen_gen0: set[tuple[Any, ...]] = set()
    attempts = 0
    while len(population) < pop_size and attempts < pop_size * 5:
        attempts += 1
        g = _random_genome(templates, rng, rows=rows_n, cols=cols_n)
        sig = g.signature()
        if sig not in seen_gen0 or attempts >= pop_size * 3:
            seen_gen0.add(sig)
            population.append(g)

    history: list[EvolutionGenerationStats] = []
    best_genome = population[0]
    best_fit: tuple[Any, ...] | None = None
    best_res: BattleSimResult | None = None
    first_3star_gen: int | None = None
    # Hall-of-fame of every distinct clearing genome discovered across all generations:
    # sig -> (fitness, first_discovered_gen, genome, eval_sim_result)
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

    # Distributed mutation schedule for each elite's `n_children` (9 by default) offspring
    base_modes = ("local", "local", "local", "medium", "medium", "medium", "multi", "multi", "crossover")

    for gen in range(n_gens):
        g_t0 = time.perf_counter()
        gen_evals = 0
        gen_hits = 0
        scored: list[tuple[tuple[Any, ...], PlacementGenome, BattleSimResult]] = []

        seen_batch: set[tuple[Any, ...]] = set()
        batch_used = False
        if batch_cpp_ok:
            uncached_sigs: list[tuple[Any, ...]] = []
            uncached_batches: list[
                tuple[list[TilePlacementHint], dict[tuple[int, int], str] | None, dict[tuple[int, int], str] | None]
            ] = []
            for genome in population:
                sig = genome.signature()
                if sig not in eval_cache and sig not in seen_batch:
                    seen_batch.add(sig)
                    hints, sk_map, ret_map = _decode_genome(stage, genome, templates, eff_roster)
                    uncached_sigs.append(sig)
                    uncached_batches.append((hints, sk_map or None, ret_map or None))
            if uncached_batches:
                batch_results = simulate_batch_cpp(
                    stage,
                    uncached_batches,
                    level_json=level_json,
                    roster=eff_roster,
                    challenge_mode=challenge_mode,
                    respect_input_order=True,
                    dt=eval_dt,
                    record_events=False,
                    _schedule=schedule,
                )
                if batch_results is not None:
                    batch_used = True
                    for sig, res in zip(uncached_sigs, batch_results):
                        eval_cache[sig] = (_evolution_fitness(res, last_spawn_t), res)
                        total_evals += 1
                        gen_evals += 1
                else:
                    batch_cpp_ok = False
            else:
                batch_used = True

        seen_in_gen: set[tuple[Any, ...]] = set()
        for genome in population:
            sig = genome.signature()
            if batch_used and sig in eval_cache:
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

        # Select top `n_elites` prioritizing distinct placement signatures so elites stay diverse
        elites: list[tuple[tuple[Any, ...], PlacementGenome, BattleSimResult]] = []
        seen_elite_sigs: set[tuple[Any, ...]] = set()
        for item in scored:
            sig = item[1].signature()
            if sig not in seen_elite_sigs:
                seen_elite_sigs.add(sig)
                elites.append(item)
                if len(elites) >= n_elites:
                    break
        if len(elites) < n_elites:
            for item in scored:
                if len(elites) >= n_elites:
                    break
                elites.append(item)

        top_fit, top_genome, top_res = elites[0]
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

        # Track saturation / improvement across generations (including continuous boss/enemy HP damage progress)
        top_progress = (
            float(top_res.enemies_killed)
            + float(top_res.unkilled_damage_progress)
            + 3.0 * float(top_res.boss_damage_progress)
        )
        improved_peak = (
            star3_cnt > peak_3star_seen
            or (peak_3star_seen <= 0 and cleared_cnt > peak_cleared_seen)
            or (peak_cleared_seen <= 0 and top_progress > peak_progress_seen + 0.05)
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
        for e_idx, elite_g in enumerate(elite_genomes):
            parent_sig = elite_g.signature()
            for c_idx in range(n_children):
                mode = base_modes[c_idx % len(base_modes)]
                mate = None
                if mode == "crossover" and len(elite_genomes) >= 2:
                    mate_choices = [eg for j, eg in enumerate(elite_genomes) if j != e_idx]
                    mate = rng.choice(mate_choices)
                child = _mutate_genome(elite_g, templates, rng, rows=rows_n, cols=cols_n, mode=mode, mate=mate)
                # Avoid trivial no-op clone of the parent (up to 2 retries)
                for _ in range(2):
                    if child.signature() != parent_sig:
                        break
                    child = _mutate_genome(elite_g, templates, rng, rows=rows_n, cols=cols_n, mode="medium", mate=mate)
                next_pop.append(child)
        population = next_pop

    # Verify top discovered clear variants with full playback snapshots so the user
    # can immediately watch an authentic discovered clear without dt-mismatch regressions.
    def _replay_genome_for_playback(
        genome: PlacementGenome,
        eval_res: BattleSimResult | None,
    ) -> tuple[
        list[TilePlacementHint],
        dict[tuple[int, int], str],
        dict[tuple[int, int], str],
        BattleSimResult,
        float,
    ]:
        c_hints, c_sk, c_ret = _decode_genome(stage, genome, templates, eff_roster)
        sim_20 = simulate_stage_battle(
            stage,
            c_hints,
            level_json=level_json,
            roster=eff_roster,
            challenge_mode=challenge_mode,
            respect_input_order=True,
            retreat_policies=c_ret or None,
            skill_timings=c_sk or None,
            dt=0.20,
            snapshot_interval=0.6,
            _schedule=schedule,
            backend=sim_backend,
        )
        # If evaluation ran at a different dt (e.g. 0.25) and dt=0.20 lost the clear/3★,
        # re-simulate at exact `eval_dt` so the discovered clear plays back faithfully.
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
                roster=eff_roster,
                challenge_mode=challenge_mode,
                respect_input_order=True,
                retreat_policies=c_ret or None,
                skill_timings=c_sk or None,
                dt=float(eval_dt),
                snapshot_interval=0.6,
                _schedule=schedule,
                backend=sim_backend,
            )
            if _evolution_fitness(sim_exact, last_spawn_t) > _evolution_fitness(sim_20, last_spawn_t):
                return c_hints, c_sk, c_ret, sim_exact, float(eval_dt)
        return c_hints, c_sk, c_ret, sim_20, 0.20

    max_clear_variants = 5
    discovered_clears: list[DiscoveredClearVariant] = []
    if clear_hall_of_fame:
        # Sort all unique discovered clears: clean 3★ first, then highest fitness, then earliest gen
        hof_sorted = sorted(
            clear_hall_of_fame.values(),
            key=lambda item: (1 if _is_clean_3star(item[3]) else 0, item[0], -item[1]),
            reverse=True,
        )
        # Pick up to `max_clear_variants` candidates, preferring spatially distinct layouts first
        selected_hof: list[tuple[tuple[Any, ...], int, PlacementGenome, BattleSimResult]] = []
        seen_pos_keys: set[tuple[tuple[int, int, int], ...]] = set()
        for item in hof_sorted:
            pos_key = tuple((g.row, g.col, g.direction) for g in item[2].genes)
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
            ]
        ] = []
        for _fit_h, disc_gen, g_h, eval_r in selected_hof:
            c_hints, c_sk, c_ret, c_sim, c_dt = _replay_genome_for_playback(g_h, eval_r)
            if c_sim.cleared:
                verified_rows.append((disc_gen, c_dt, c_hints, c_sim, c_ret, c_sk))

        # Prefer clean 3★ clears, standard 0.20s dt when tied on stars/deaths, then highest score
        verified_rows.sort(
            key=lambda row: (
                1 if _is_clean_3star(row[3]) else 0,
                1 if row[3].cleared else 0,
                int(row[3].stars),
                -int(row[3].ally_deaths),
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
            )
            for idx, row in enumerate(verified_rows)
        ]

    if discovered_clears:
        winner = discovered_clears[0]
        final_hints = winner.placements
        final_sim = winner.sim_result
        final_ret = winner.retreat_policies
        final_sk = winner.skill_timings
        final_dt = winner.sim_dt
    else:
        final_hints, final_sk, final_ret, final_sim, final_dt = _replay_genome_for_playback(
            best_genome, best_res
        )

    elapsed_total = round(time.perf_counter() - t_start, 2)
    difficulty = assess_evolution_difficulty(
        history,
        population_size=pop_size,
        max_generations=n_gens,
        target_clear_ratio=thr_ratio,
        stop_reason=stop_reason,
    )
    gen0_kills = history[0].best_kills if history else 0
    if _is_clean_3star(final_sim):
        summary = (
            f"진화 탐색 {len(history)}세대 완료 · 난이도 [{difficulty.label_kr} {difficulty.difficulty_score:.1f}/100] "
            f"(최대 동시 3★ {difficulty.max_concurrent_3star}/{pop_size}개 · "
            f"재생 가능 클리어 {len(discovered_clears)}종 · "
            f"{f'Gen {difficulty.threshold_gen} 임계치 도달' if difficulty.threshold_reached else '포화 수렴'} · "
            f"최종 3★ {final_sim.duration_sec:.1f}s · 시뮬 {total_evals}회, {elapsed_total:.1f}s)"
        )
    elif final_sim.cleared:
        summary = (
            f"진화 탐색 {len(history)}세대 완료 · 난이도 [{difficulty.label_kr} {difficulty.difficulty_score:.1f}/100] "
            f"(최대 동시 클리어 {difficulty.max_concurrent_cleared}/{pop_size}개 · "
            f"재생 가능 클리어 {len(discovered_clears)}종 · "
            f"최고 {final_sim.stars}★ {final_sim.enemies_killed}/{final_sim.total_enemies} · 시뮬 {total_evals}회, {elapsed_total:.1f}s)"
        )
    else:
        summary = (
            f"진화 탐색 {len(history)}세대 완료 · 난이도 [{difficulty.label_kr} {difficulty.difficulty_score:.1f}/100] "
            f"(Gen0 {gen0_kills}/{final_sim.total_enemies} → 최고 {final_sim.enemies_killed}/{final_sim.total_enemies} · "
            f"시뮬 {total_evals}회, {elapsed_total:.1f}s)"
        )

    return EvolutionaryPlacementResult(
        placements=final_hints,
        sim_result=final_sim,
        retreat_policies=final_ret,
        skill_timings=final_sk,
        sim_dt=round(float(final_dt), 3),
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
    )
