"""Tests for the (mu + lambda) evolutionary placement search & difficulty assessment."""

from __future__ import annotations

from src.core.roster import UserRoster
from src.ml.active_learner import can_place_loadout_on_cell
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository
from src.sim.tactic_evolution import (
    EvolutionGenerationStats,
    assess_evolution_difficulty,
    evolve_placements_with_simulator,
)


def test_evolution_structure_legality_and_difficulty() -> None:
    stage_repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage = stage_repo.load_stage("main_01-07")
    lvl = stage_repo.load_level_json_for_stage(stage.stage_id)

    lo_melee = eng.resolve_loadout("마운틴#S2")[1]
    lo_ranged = eng.resolve_loadout("위셔델#S3")[1]

    res = evolve_placements_with_simulator(
        stage,
        [lo_melee, lo_ranged],
        level_json=lvl,
        roster=UserRoster(),
        population_size=20,
        elite_count=4,
        offspring_per_elite=4,
        max_generations=3,
        maximize_clears=True,
        target_clear_ratio=0.70,
        plateau_patience=2,
        seed=7,
    )

    assert res.generations_run >= 1
    assert len(res.history) == res.generations_run
    assert res.history[0].population_size == 20
    if res.generations_run >= 2:
        assert res.history[1].population_size == 20
        assert res.cache_hits >= 4
    assert res.total_evals > 0
    assert res.sim_result.frames
    assert res.difficulty is not None
    assert 0.0 <= res.difficulty.difficulty_score <= 100.0
    assert res.difficulty.max_concurrent_3star >= 1
    assert res.difficulty.grade in ("TRIVIAL", "EASY", "NORMAL")
    assert len(res.discovered_clears) >= 1
    top_clear = res.discovered_clears[0]
    assert top_clear.rank == 1
    assert top_clear.sim_result.cleared is True
    assert top_clear.sim_result.frames
    assert res.sim_result.cleared is True
    assert res.sim_result.stars == top_clear.sim_result.stars
    assert res.sim_dt == top_clear.sim_dt

    main_hints = [h for h in res.placements if not h.is_token]
    assert len(main_hints) == 2
    for h in main_hints:
        cell = stage.tile_grid[h.row][h.col]
        ok, reason = can_place_loadout_on_cell(h.loadout, cell)
        assert ok, f"Illegal evolved placement for {h.loadout.operator.name}: ({h.row},{h.col}) {reason}"


def test_api_evolve_returns_replayable_discovered_clears() -> None:
    from src.api.api_server import StonefishApiService

    svc = StonefishApiService()
    evo_resp = svc.evolve_battle_placements(
        {
            "stage_id": "main_01-07",
            "squad": [
                {"char_id": "char_264_f12yin", "skill_slot": 2},
                {"char_id": "char_1035_wisdel", "skill_slot": 3},
            ],
            "population_size": 16,
            "elite_count": 4,
            "offspring_per_elite": 3,
            "max_generations": 2,
            "seed": 7,
        }
    )

    assert evo_resp["sim"]["cleared"] is True
    assert evo_resp["sim"]["frames"]
    clears = evo_resp["discovered_clears"]
    assert len(clears) >= 1
    first = clears[0]
    assert first["rank"] == 1
    assert first["sim"]["cleared"] is True
    assert first["sim"]["frames"]

    # Re-running /api/sim/run with the discovered clear's placements + policies + dt reproduces the clear identically
    replay = svc.run_battle_simulation(
        {
            "stage_id": "main_01-07",
            "placements": first["placements"],
            "respect_input_order": True,
            "skill_timings": first["skill_timings"],
            "retreat_policies": first["retreat_policies"],
            "dt": first["sim_dt"],
        }
    )
    assert replay["cleared"] == first["sim"]["cleared"] is True
    assert replay["stars"] == first["sim"]["stars"]
    assert replay["enemies_killed"] == first["sim"]["enemies_killed"]


def test_evolution_places_stage_mine_gimmicks_on_7_18() -> None:
    stage_repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    stage = stage_repo.load_stage("7-18")
    lvl = stage_repo.load_level_json_for_stage(stage.stage_id)

    lo_melee = eng.resolve_loadout("울피아누스#S3")[1]
    lo_ranged = eng.resolve_loadout("위셔델#S3")[1]

    res = evolve_placements_with_simulator(
        stage,
        [lo_melee, lo_ranged],
        level_json=lvl,
        roster=UserRoster(),
        population_size=12,
        elite_count=3,
        offspring_per_elite=3,
        max_generations=1,
        seed=19,
    )

    mine_hints = [h for h in res.placements if h.loadout.operator.char_id == "trap_012_mine"]
    assert len(mine_hints) >= 1, "Evolution on 7-18 should include deployable trap_012_mine placements"
    main_rcs = {(h.row, h.col) for h in res.placements if not h.is_token}
    for mh in mine_hints:
        assert stage.tile_grid[mh.row][mh.col].buildable_type in ("MELEE", "ALL")
        assert (mh.row, mh.col) not in main_rcs
        # Must not overlap the Originium Altar at (row=4, col=6)
        assert (mh.row, mh.col) != (4, 6)
    # Deployed mines must appear in simulation events or frames
    assert any(
        ev.kind in ("DEPLOY", "MINE") and "방해지뢰" in ev.actor
        for ev in res.sim_result.events
    )


def test_partial_remaining_enemy_hp_increases_fitness_and_optimizer_score() -> None:
    from src.sim.battle_sim import make_stage_card_hint, simulate_stage_battle
    from src.sim.battle_sim_models import BattleSimResult, _sim_objective, compute_sim_total_score
    from src.sim.tactic_evolution import _evolution_fitness

    def _mk_res(*, killed: int, unkilled_prog: float, boss_prog: float) -> BattleSimResult:
        return BattleSimResult(
            stage_id="main_07-16",
            stage_code="7-18",
            cleared=False,
            stars=0,
            life_points_left=0,
            max_life_points=3,
            enemies_killed=killed,
            total_enemies=50,
            leaked_count=1,
            ally_deaths=0,
            duration_sec=120.0,
            peak_dp_wait_sec=0.0,
            events=[],
            bottleneck_summary_kr="",
            frames=[],
            unkilled_damage_progress=unkilled_prog,
            boss_damage_progress=boss_prog,
        )

    # Same kill count & leak count, but chipping Patriot / unkilled enemy HP lower strictly scores higher!
    r_untouched = _mk_res(killed=40, unkilled_prog=0.05, boss_prog=0.05)
    r_chipped_p1 = _mk_res(killed=40, unkilled_prog=0.45, boss_prog=0.85)
    r_chipped_p2 = _mk_res(killed=40, unkilled_prog=0.80, boss_prog=1.60)

    assert _evolution_fitness(r_chipped_p2, 100.0) > _evolution_fitness(r_chipped_p1, 100.0) > _evolution_fitness(r_untouched, 100.0)
    assert _sim_objective(r_chipped_p2, 100.0) > _sim_objective(r_chipped_p1, 100.0) > _sim_objective(r_untouched, 100.0)
    assert compute_sim_total_score(r_chipped_p2, 100.0) > compute_sim_total_score(r_chipped_p1, 100.0) > compute_sim_total_score(r_untouched, 100.0)

    # Live sim check on 7-18:
    # 1) Mines chipping regular/leaked enemies raise `unkilled_damage_progress` & fitness
    # 2) Chipping Patriot's HP without killing him raises `boss_damage_progress` & fitness
    from src.ml.active_learner import create_manual_placement_hint

    repo = StageRepository()
    eng = LoadoutSimilarityEngine.from_artifacts()
    st = repo.load_stage("7-18")
    lvl = repo.load_level_json_for_stage("7-18")
    res_empty = simulate_stage_battle(st, [], level_json=lvl, snapshot_interval=9999.0)
    res_mined = simulate_stage_battle(
        st,
        [make_stage_card_hint("trap_012_mine", 6, 7), make_stage_card_hint("trap_012_mine", 6, 5)],
        level_json=lvl,
        snapshot_interval=9999.0,
    )
    assert res_mined.unkilled_damage_progress > res_empty.unkilled_damage_progress
    assert _evolution_fitness(res_mined, 100.0) > _evolution_fitness(res_empty, 100.0)

    # Placing a mine at (1, 10) where Patriot waits for 37s deals 2000/45000 (~0.0444) boss_damage_progress!
    res_boss_chip = simulate_stage_battle(
        st,
        [make_stage_card_hint("trap_012_mine", 1, 10)],
        level_json=lvl,
        snapshot_interval=9999.0,
    )
    assert res_boss_chip.boss_damage_progress > 0.04
    assert _evolution_fitness(res_boss_chip, 100.0) > _evolution_fitness(res_empty, 100.0)




def test_difficulty_assessment_monotonicity() -> None:
    def _stat(gen: int, cleared: int, star3: int, best_stars: int = 3, best_kills: int = 45) -> EvolutionGenerationStats:
        return EvolutionGenerationStats(
            generation=gen,
            population_size=100,
            evals_run=90,
            cache_hits=10,
            elapsed_sec=1.0,
            best_cleared=(cleared > 0),
            best_stars=best_stars,
            best_kills=best_kills,
            total_enemies=45,
            best_leaks=0 if best_stars == 3 else 1,
            best_deaths=0,
            best_duration_sec=200.0,
            best_score=100.0,
            top_elites_avg_kills=float(best_kills),
            cleared_count=cleared,
            three_star_count=star3,
            unique_cleared_count=cleared,
            unique_3star_count=star3,
        )

    trivial = assess_evolution_difficulty(
        [_stat(0, 80, 40), _stat(1, 92, 75)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="threshold_reached",
    )
    normal = assess_evolution_difficulty(
        [_stat(0, 3, 1), _stat(1, 20, 12), _stat(2, 55, 45), _stat(3, 62, 54)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="plateau_saturated",
    )
    hard = assess_evolution_difficulty(
        [_stat(0, 0, 0, 0, 22), _stat(1, 2, 1), _stat(2, 12, 8), _stat(3, 25, 18)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="plateau_saturated",
    )
    extreme_2star = assess_evolution_difficulty(
        [_stat(0, 1, 0, 2, 44), _stat(1, 15, 0, 2, 44), _stat(2, 40, 0, 2, 44)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="plateau_saturated",
    )
    impossible = assess_evolution_difficulty(
        [_stat(0, 0, 0, 0, 10), _stat(1, 0, 0, 0, 15), _stat(2, 0, 0, 0, 15)],
        population_size=100,
        max_generations=8,
        target_clear_ratio=0.70,
        stop_reason="plateau_saturated",
    )

    assert trivial.difficulty_score < normal.difficulty_score < hard.difficulty_score < extreme_2star.difficulty_score < impossible.difficulty_score
    assert trivial.grade == "TRIVIAL"
    assert extreme_2star.grade == "EXTREME"
    assert impossible.grade == "IMPOSSIBLE"


def test_squad_and_spec_evolution_modes_zero_json() -> None:
    from src.api.api_server import StonefishApiService

    svc = StonefishApiService()
    eng = svc.loadout_engine
    repo = svc._stage_repo
    stage = repo.load_stage("1-7")

    base_los = [eng.resolve_loadout(q)[1] for q in ("실버애쉬#S3", "사리아#S1")]
    cand_los = [
        eng.resolve_loadout(q)[1]
        for q in (
            "실버애쉬#S3",
            "사리아#S1",
            "엑시아#S3",
            "에이야퍄들라#S3",
            "마운틴#S2",
            "머드락#S2",
            "쏜즈#S3",
            "블레이즈#S2",
        )
    ]

    # 1) "squad" mode: evolves operators from candidate_loadouts while pinning required_char_ids
    res_sq = evolve_placements_with_simulator(
        stage,
        base_los,
        stage_repo=repo,
        evolution_mode="squad",
        candidate_loadouts=cand_los,
        required_char_ids=["char_172_svrash"],
        population_size=36,
        elite_count=6,
        offspring_per_elite=5,
        max_generations=4,
        seed=7,
    )
    assert res_sq.evolution_mode == "squad"
    assert res_sq.sim_result.cleared
    assert any(p.loadout.operator.char_id == "char_172_svrash" for p in res_sq.placements)
    assert res_sq.total_evals > 0

    # 2) "spec" mode: evolves (phase, level, favor_percent) downward while keeping 3★ clear
    res_sp = evolve_placements_with_simulator(
        stage,
        base_los,
        stage_repo=repo,
        evolution_mode="spec",
        spec_optimize_direction="minimize",
        population_size=40,
        elite_count=8,
        offspring_per_elite=4,
        max_generations=5,
        target_clear_ratio=0.95,
        seed=11,
    )
    assert res_sp.evolution_mode == "spec"
    assert res_sp.sim_result.cleared
    assert res_sp.sim_result.stars == 3
    assert len(res_sp.unit_specs) >= 2
    assert 0.0 <= res_sp.spec_footprint < 0.95
    for cid, sp in res_sp.unit_specs.items():
        assert 0 <= sp["phase"] <= 2
        assert sp["level"] >= 1
        assert 0 <= sp["favor_percent"] <= 100


def test_squad_evolution_and_sim_never_spawn_orphan_summons() -> None:
    """Summons (e.g. Skadi Alter's Seaborn / Kal'tsit's Mon3tr) MUST strictly bind to their real owner."""
    from src.api.api_server import StonefishApiService
    from src.ml.active_learner import TilePlacementHint, create_manual_placement_hint
    from src.sim.battle_sim import simulate_stage_battle

    svc = StonefishApiService()
    eng = svc.loadout_engine
    repo = svc._stage_repo
    stage = repo.load_stage("1-7")
    lvl = repo.load_level_json_for_stage("1-7")

    lo_skadi = eng.resolve_loadout("스카디 더 커럽팅 하트#S2")[1]
    lo_kal = eng.resolve_loadout("켈시#S3")[1]
    lo_sa = eng.resolve_loadout("실버애쉬#S3")[1]
    lo_mtn = eng.resolve_loadout("마운틴#S2")[1]
    lo_exu = eng.resolve_loadout("엑시아#S3")[1]
    lo_eyja = eng.resolve_loadout("에이야퍄들라#S3")[1]

    # 1) Hard engine invariant: even if a Seaborn token hint points owner_rc to SilverAsh (no Skadi in squad!),
    #    neither Rust nor Python simulator may bind or deploy Seaborn!
    melee_rc = next((c.row, c.col) for row in stage.tile_grid for c in row if c.buildable_type == "MELEE")
    ranged_rc = next((c.row, c.col) for row in stage.tile_grid for c in row if c.buildable_type == "RANGED")
    h_sa = create_manual_placement_hint(stage, lo_sa, melee_rc[0], melee_rc[1], 0)
    h_orphan_seaborn = TilePlacementHint(
        row=ranged_rc[0],
        col=ranged_rc[1],
        direction=0,
        loadout=lo_skadi,
        role_tag="소환수",
        reason="corrupted orphan seaborn",
        base_range_cells=(ranged_rc,),
        skill_range_cells=(ranged_rc,),
        is_token=True,
        token_name="시본",
        token_index=1,
        token_total=1,
        uses_deploy_limit=False,
        owner_rc=melee_rc,  # Deliberately points at SilverAsh!
    )
    for use_native in (False, True):
        sim_res = simulate_stage_battle(
            stage,
            [h_sa, h_orphan_seaborn],
            level_json=lvl,
            respect_input_order=True,
            snapshot_interval=1.0,
            use_native=use_native,
        )
        deployed_tokens = [
            a.label for fr in sim_res.frames for a in fr.allies if a.is_token
        ]
        assert not deployed_tokens, f"Orphan summon deployed with use_native={use_native}: {deployed_tokens}"

    # 2) Squad evolution starting with summoners (Skadi Alter + Kal'tsit) swapping against non-summoners:
    #    every token in final placements & every discovered clear MUST have its true owner in the squad!
    evo = evolve_placements_with_simulator(
        stage,
        [lo_skadi, lo_kal],
        level_json=lvl,
        stage_repo=repo,
        evolution_mode="squad",
        candidate_loadouts=[lo_skadi, lo_kal, lo_sa, lo_mtn, lo_exu, lo_eyja],
        population_size=36,
        elite_count=6,
        offspring_per_elite=5,
        max_generations=4,
        seed=19,
    )

    def _assert_no_orphan_tokens(hints: list[TilePlacementHint], sim_r) -> None:
        stage_cards = {"trap_012_mine", "trap_018_bomb"}
        owner_rc_by_cid = {
            h.loadout.operator.char_id: (h.row, h.col)
            for h in hints
            if not h.is_token
        }
        for h in hints:
            if not h.is_token or h.loadout.operator.char_id in stage_cards:
                continue
            cid = h.loadout.operator.char_id
            assert cid in owner_rc_by_cid, f"Orphan token {h.token_name} ({cid}) without owner in {list(owner_rc_by_cid)}"
            assert h.owner_rc == owner_rc_by_cid[cid]
        # Verify in rendered frames too: if Skadi Alter isn't in the squad, Seaborn never appears
        if lo_skadi.operator.char_id not in owner_rc_by_cid:
            assert all(
                "시본" not in a.label for fr in sim_r.frames for a in fr.allies
            )

    _assert_no_orphan_tokens(evo.placements, evo.sim_result)
    for variant in evo.discovered_clears:
        _assert_no_orphan_tokens(variant.placements, variant.sim_result)


