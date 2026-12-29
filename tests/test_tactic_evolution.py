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
        [make_stage_card_hint("trap_012_mine", 6, 7)],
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


def test_gene_eval_and_json_playback_parity_tokens_and_vanguards() -> None:
    """Issue #11: Zero-JSON gene eval and JSON playback path must produce identical results
    for squads containing both summon tokens (owner-interleaved deploy order) and vanguards
    (role_tag-driven retreat heuristics)."""
    import random

    import pytest

    from src.api.api_server import StonefishApiService
    from src.sim.battle_sim import extract_battle_schedule, simulate_stage_battle
    from src.sim.native_bridge import (
        RETREAT_POLICY_TO_ID,
        SKILL_TIMING_TO_ID,
        NativePoolEntrySpec,
        compile_loadout_pool_native,
        compile_stage_native,
        is_native_sim_available,
        simulate_batch_genes_native,
    )
    from src.sim.tactic_evolution import (
        _RETREAT_POLICY_TO_ENGINE,
        _SKILL_TIMING_TO_ENGINE,
        _build_templates,
        _decode_genome,
        _random_genome,
    )

    if not is_native_sim_available():
        pytest.skip("Requires compiled Rust stonefish_sim")

    svc = StonefishApiService()
    repo = svc._stage_repo

    scenarios = [
        (
            "main_01-07",
            [
                "char_151_myrtle#S1",
                "char_102_texas#S2",
                "char_003_kalts#S3",
                "char_172_svrash#S3",
                "char_1035_wisdel#S3",
            ],
        ),
        (
            "tough_10-11",
            [
                "char_151_myrtle#S1",
                "char_102_texas#S2",
                "char_172_svrash#S3",
                "char_202_demkni#S1",
                "char_017_huang#S2",
                "char_147_shining#S3",
                "char_180_amgoat#S2",
                "char_293_thorns#S3",
            ],
        ),
    ]

    for stage_id, squad_specs in scenarios:
        stage = repo.load_stage(stage_id)
        lvl = repo.load_level_json_for_stage(stage.stage_id)
        sched = extract_battle_schedule(stage, lvl)
        loadouts = [svc._resolve_loadout_spec(s) for s in squad_specs]
        tpls = _build_templates(stage, loadouts, forbid_locations=sched.runes.forbid_locations)
        rows_n, cols_n = len(stage.tile_grid), len(stage.tile_grid[0])

        c_stage, sched_n, runes_n = compile_stage_native(stage, level_json=lvl, schedule=sched)
        pool_specs = []
        for tpl in tpls:
            if tpl.is_stage_card:
                pool_specs.append(NativePoolEntrySpec(key=f"slot:{tpl.slot_idx}", card_device_id=tpl.stage_card_id))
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
            else:
                pool_specs.append(
                    NativePoolEntrySpec(
                        key=f"slot:{tpl.slot_idx}",
                        loadout=tpl.loadout,
                        role_tag=tpl.role_tag,
                    )
                )
        c_pool, k2i, labels = compile_loadout_pool_native(stage, pool_specs, schedule=sched_n, runes=runes_n)

        tokens_by_owner: dict[int, list] = {}
        for tpl in tpls:
            if tpl.is_token and tpl.owner_slot_idx is not None:
                tokens_by_owner.setdefault(tpl.owner_slot_idx, []).append(tpl)

        for seed in range(6):
            genome = _random_genome(tpls, random.Random(seed), rows=rows_n, cols=cols_n)
            units = []
            for main_idx in genome.deploy_order:
                tpl = tpls[main_idx]
                ug = genome.genes[main_idx]
                sk_id = (
                    SKILL_TIMING_TO_ID.get(_SKILL_TIMING_TO_ENGINE.get(ug.skill_timing, "auto"), 0)
                    if ug.skill_timing != "AUTO"
                    else 0
                )
                ret_id = (
                    RETREAT_POLICY_TO_ID.get(_RETREAT_POLICY_TO_ENGINE.get(ug.retreat_policy, "auto"), 0)
                    if ug.retreat_policy != "KEEP"
                    else 0
                )
                owner_pos = len(units)
                units.append(
                    (k2i[f"slot:{main_idx}"], ug.row, ug.col, ug.direction, -1, -1, sk_id, ret_id, -1, tpl.pre_deployed, None, None)
                )
                for tok_tpl in tokens_by_owner.get(main_idx, ()):
                    tg = genome.genes[tok_tpl.slot_idx]
                    units.append(
                        (k2i[f"slot:{tok_tpl.slot_idx}"], tg.row, tg.col, tg.direction, -1, -1, 0, 0, owner_pos, False, None, None)
                    )

            res_gene = simulate_batch_genes_native(
                stage, c_stage, c_pool, [(0.20, True, units)], labels_by_idx=labels, record_events=True
            )[0]
            hints, sk_map, ret_map, redep_map, mine_map = _decode_genome(stage, genome, tpls, None)
            res_json = simulate_stage_battle(
                stage,
                hints,
                level_json=lvl,
                respect_input_order=True,
                retreat_policies=ret_map or None,
                skill_timings=sk_map or None,
                redeploy_specs=redep_map or None,
                mine_timings=mine_map or None,
                dt=0.20,
                snapshot_interval=0.25,
                _schedule=sched,
                use_native=True,
            )

            assert (
                res_gene.cleared,
                res_gene.stars,
                res_gene.enemies_killed,
                res_gene.leaked_count,
                res_gene.retreats,
            ) == (
                res_json.cleared,
                res_json.stars,
                res_json.enemies_killed,
                res_json.leaked_count,
                res_json.retreats,
            ), f"Gene vs JSON mismatch on {stage_id} seed={seed}"


def test_spec_evolution_opt_in_robust_dts_verifies_all_dts() -> None:
    """Issue #13: opt-in `robust_dts` requires clears to hold across every requested dt,
    while defaulting to off (empty tuple) for backward compatibility."""
    from src.api.api_server import StonefishApiService
    from src.sim.battle_sim import simulate_stage_battle
    from src.sim.tactic_evolution import _overlay_genome_roster

    svc = StonefishApiService()
    eng = svc.loadout_engine
    repo = svc._stage_repo
    stage = repo.load_stage("1-7")
    lvl = repo.load_level_json_for_stage(stage.stage_id)
    base_los = [eng.resolve_loadout(q)[1] for q in ("실버애쉬#S3", "사리아#S1")]

    # Default off: robust_dts stays empty
    res_default = evolve_placements_with_simulator(
        stage,
        base_los,
        level_json=lvl,
        stage_repo=repo,
        evolution_mode="spec",
        population_size=20,
        elite_count=4,
        offspring_per_elite=4,
        max_generations=3,
        seed=5,
    )
    assert res_default.robust_dts == ()

    # Opt-in multi-dt: every discovered clear must actually clear at BOTH 0.20 and 1/30
    dts = (0.20, 1.0 / 30.0)
    res_robust = evolve_placements_with_simulator(
        stage,
        base_los,
        level_json=lvl,
        stage_repo=repo,
        evolution_mode="spec",
        robust_dts=dts,
        population_size=24,
        elite_count=5,
        offspring_per_elite=4,
        max_generations=4,
        seed=5,
    )
    assert len(res_robust.robust_dts) == 2
    assert res_robust.sim_result.cleared is True
    assert len(res_robust.discovered_clears) >= 1

    winner = res_robust.discovered_clears[0]
    w_roster = _overlay_genome_roster(None, winner.unit_specs)
    for dt_chk in dts:
        chk_sim = simulate_stage_battle(
            stage,
            winner.placements,
            level_json=lvl,
            roster=w_roster,
            respect_input_order=True,
            retreat_policies=winner.retreat_policies or None,
            skill_timings=winner.skill_timings or None,
            redeploy_specs=winner.redeploy_specs or None,
            mine_timings=winner.mine_timings or None,
            dt=dt_chk,
            snapshot_interval=9999.0,
        )
        assert chk_sim.cleared is True, f"Robust clear failed at dt={dt_chk}"




