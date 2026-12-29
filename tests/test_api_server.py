"""Integration tests for the headless Stonefish Safe local REST API (`src/api_server.py`)."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from src.api.api_server import StonefishApiService, create_api_server
from src.ml.clear_records import ClearRecordStore
from src.core.roster import UserRosterStore


_HEAVY_REQUEST_TIMEOUT = 90.0


def _get_json(url: str, *, timeout: float = 20.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: dict, *, timeout: float = 30.0) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _delete_json(url: str, *, timeout: float = 15.0) -> dict:
    req = urllib.request.Request(url, method="DELETE")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_api_server_full_gui_parity_end_to_end(tmp_path: Path):
    rec_store = ClearRecordStore(tmp_path / "records")
    svc = StonefishApiService(record_store=rec_store)
    svc._roster_store = UserRosterStore(tmp_path / "user_roster.json")

    server = create_api_server("127.0.0.1", 0, service=svc)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Health & Safe Core telemetry
        health = _get_json(f"{base}/api/health")
        assert health["ok"] is True
        assert health["mode"] == "safe_core"
        assert health["operator_count"] >= 300
        assert health["codebook_k_3x3"] >= 8
        assert health["codebook_k_4x3"] >= 8
        assert "simplex_trained_samples" in health
        assert "synergy_trained_samples" in health

        # 2. Operators search (Korean chosung) & full operator detail
        ops = _get_json(
            f"{base}/api/operators?q=%E3%85%85%E3%85%82%E3%85%87%E3%85%85&limit=10"
        )  # ㅅㅂㅇㅅ
        assert ops["total"] >= 1
        assert any("실버애쉬" in o["name"] for o in ops["items"])

        op_detail = _get_json(f"{base}/api/operators/char_172_svrash")
        assert op_detail["char_id"] == "char_172_svrash"
        assert "trait_description" in op_detail
        assert len(op_detail["skills"]) >= 3
        assert len(op_detail["phases"]) >= 3

        # 3. Loadout similar (GET + POST custom 5-axis weights), 1:1 compare, Combat DPS compare
        sim_get = _get_json(f"{base}/api/loadout/similar?query=char_172_svrash&skill=3&top_k=5")
        assert sim_get["source"]["char_id"] == "char_172_svrash"
        assert len(sim_get["matches"]) == 5

        sim_post = _post_json(
            f"{base}/api/loadout/similar",
            {
                "query": "char_172_svrash",
                "skill_slot": 3,
                "top_k": 5,
                "mode": "custom",
                "custom_weights": {
                    "offense": 2.0,
                    "survivability": 0.5,
                    "utility": 1.0,
                    "skill": 1.5,
                    "role": 1.0,
                },
                "exclude_same_operator": True,
            },
        )
        assert len(sim_post["matches"]) == 5

        cmp_pair = _post_json(
            f"{base}/api/loadout/compare",
            {"query_a": "실버애쉬", "skill_a": 3, "query_b": "무에나", "skill_b": 3},
        )
        assert 0.0 <= cmp_pair["similarity_full"] <= 1.0
        assert "offense" in cmp_pair["feature_diffs"]

        combat = _post_json(
            f"{base}/api/combat/compare",
            {
                "query_a": "실버애쉬",
                "skill_a": 3,
                "query_b": "엑시아",
                "skill_b": 3,
                "enemy_def": 500,
                "enemy_res": 20,
                "fragile_pct": 10,
                "elemental_fragile_pct": 0,
            },
        )
        assert combat["a"]["active_single_dps"] > 0
        assert combat["b"]["cycle_single_dps"] > 0

        # 4. Surface compare & point match
        surf = _post_json(
            f"{base}/api/surface/compare",
            {"query": "실버애쉬", "top_k": 5, "source_phase": 2, "target_phase": 2},
        )
        assert len(surf["matches"]) == 5

        surf_pt = _post_json(
            f"{base}/api/surface/match",
            {"query": "실버애쉬", "phase": 2, "level": 60, "trust": 100, "top_k": 5},
        )
        assert surf_pt["source_point"]["phase"] == 2
        assert len(surf_pt["matches"]) == 5

        # 5. Stage list & stage detail with 3x3 + 4x3 patterns & danger map
        st_list = _get_json(f"{base}/api/stages?q=1-7&limit=10")
        assert st_list["total"] >= 1
        detail = _get_json(f"{base}/api/stages/1-7")
        assert detail["code"] == "1-7"
        assert detail["patterns"]["total_patches_3x3"] > 0
        assert detail["patterns"]["total_patches_4x3"] > 0
        assert len(detail["patterns"]["dominant_motifs"]) >= 4
        assert "danger" in detail["tile_grid"][0][0]
        assert "threat" in detail["tile_grid"][0][0]
        assert "exposure" in detail["tile_grid"][0][0]
        assert isinstance(detail["devices"], list)
        assert isinstance(detail["tile_info"], dict)
        assert "immunities" in detail["enemies"][0]
        assert "abilities" in detail["enemies"][0]

        gallery = _get_json(f"{base}/api/stages-gallery?type=MAIN&page=1&page_size=6")
        assert gallery["total"] >= 6
        assert len(gallery["items"]) == 6
        assert len(gallery["items"][0]["mini_grid"]) >= 1

        # 6. Min-spec, Pattern-only, Custom placement, Battle Sim & Sim Optimize
        ms = _post_json(
            f"{base}/api/recommend/min-spec",
            {"stage_id": "1-7", "target_prob": 0.65, "verify_with_sim": False},
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert ms["stage_code"] == "1-7"
        assert len(ms["members"]) >= 1
        assert len(ms["placements"]) >= 1
        assert len(ms["gates"]) >= 1

        ev_sq = _post_json(
            f"{base}/api/recommend/evaluate",
            {"stage_id": "1-7", "squad": ["실버애쉬#S3", "사리아#S1"]},
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert 0.0 <= ev_sq["clear_prob"] <= 1.0
        assert len(ev_sq["gates"]) >= 1

        man_rng = _post_json(
            f"{base}/api/placements/manual-range",
            {
                "stage_id": "1-7",
                "char_id": "char_172_svrash",
                "skill_slot": 3,
                "row": ms["placements"][0]["row"],
                "col": ms["placements"][0]["col"],
                "direction": 0,
            },
        )
        assert len(man_rng["base_range_cells"]) >= 1

        pat = _post_json(
            f"{base}/api/recommend/pattern-only",
            {"stage_id": "1-7", "squad_size": 4},
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert pat["stage_code"] == "1-7"
        assert len(pat["members"]) >= 1

        custom_pl = _post_json(
            f"{base}/api/placements/recommend",
            {"stage_id": "1-7", "squad": ["실버애쉬#S3", "사리아#S1"]},
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert len(custom_pl["placements"]) >= 2

        sim_run = _post_json(
            f"{base}/api/sim/run",
            {
                "stage_id": "1-7",
                "placements": [
                    {
                        "char_id": p["char_id"],
                        "skill_slot": p["skill_slot"],
                        "row": p["row"],
                        "col": p["col"],
                        "direction": p["direction"],
                    }
                    for p in custom_pl["placements"]
                    if not p["is_token"]
                ],
            },
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert sim_run["stage_code"] == "1-7"
        assert len(sim_run["frames"]) >= 1

        sim_opt = _post_json(
            f"{base}/api/sim/optimize",
            {
                "stage_id": "1-7",
                "max_evals": 6,
                "placements": [
                    {
                        "char_id": p["char_id"],
                        "skill_slot": p["skill_slot"],
                        "row": p["row"],
                        "col": p["col"],
                        "direction": p["direction"],
                    }
                    for p in custom_pl["placements"]
                    if not p["is_token"]
                ],
            },
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert "summary_kr" in sim_opt and len(sim_opt["placements"]) >= 1

        # 7. Active learning queries & Next-op synergy
        al = _get_json(
            f"{base}/api/active-learning/queries?stage_id=1-7&top_k=2",
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert "items" in al

        next_op = _post_json(
            f"{base}/api/synergy/next-op",
            {"stage_id": "7-18", "seeds": ["글래디아#S1"], "top_k": 5},
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert next_op["stage_code"] == "7-18"
        assert len(next_op["suggestions"]) == 5
        assert any(s["group_id"] == "abyssal" for s in next_op["suggestions"])

        # 8. Records add, list, contributor trust, copilot export/import, delete
        added = _post_json(
            f"{base}/api/records/add",
            {
                "stage_id": "1-7",
                "squad": ["실버애쉬#S3"],
                "placements": [
                    {
                        "char_id": custom_pl["placements"][0]["char_id"],
                        "row": custom_pl["placements"][0]["row"],
                        "col": custom_pl["placements"][0]["col"],
                        "direction": custom_pl["placements"][0]["direction"],
                    }
                ],
                "cleared": True,
                "stars": 3,
                "notes": "api test",
            },
        )
        assert added["ok"] is True
        rid = added["record_id"]

        recs = _get_json(f"{base}/api/records?limit=10")
        assert recs["total"] >= 1
        assert any(r["record_id"] == rid for r in recs["items"])
        assert "audit" in recs["items"][0]
        cid = recs["contributors"][0]["contributor_id"]

        b_exp = _post_json(f"{base}/api/records/bundle/export", {"include_all_trusted": True})
        assert b_exp["ok"] is True and b_exp["record_count"] >= 1
        b_imp = _post_json(f"{base}/api/records/bundle/import", {"bundle": b_exp["bundle"]})
        assert b_imp["ok"] is True

        tr_q = _post_json(
            f"{base}/api/records/trust",
            {"contributor_id": cid, "action": "quarantine", "reason": "test"},
        )
        assert tr_q["status"] == "quarantined"
        tr_r = _post_json(
            f"{base}/api/records/trust",
            {"contributor_id": cid, "action": "restore"},
        )
        assert tr_r["status"] == "trusted"

        cop_exp = _post_json(
            f"{base}/api/copilot/export",
            {
                "stage_id": "1-7",
                "squad": [{"char_id": "char_172_svrash", "skill_slot": 3, "phase": 2, "level": 90}],
                "placements": [
                    {
                        "char_id": "char_172_svrash",
                        "row": custom_pl["placements"][0]["row"],
                        "col": custom_pl["placements"][0]["col"],
                        "direction": 0,
                    }
                ],
            },
        )
        assert "opers" in cop_exp and "stage_name" in cop_exp

        cop_imp = _post_json(f"{base}/api/copilot/import", {"copilot": cop_exp})
        assert cop_imp["ok"] is True

        deleted = _delete_json(f"{base}/api/records/{rid}")
        assert deleted["ok"] is True

        # 9. Roster get & save
        ros0 = _get_json(f"{base}/api/roster")
        assert ros0["owned_count"] == 0
        ros1 = _post_json(
            f"{base}/api/roster",
            {
                "restrict_to_owned": False,
                "default_max_level": True,
                "entries": {
                    "char_172_svrash": {
                        "char_id": "char_172_svrash",
                        "owned": True,
                        "phase": 2,
                        "level": 90,
                    }
                },
            },
        )
        assert ros1["owned_count"] == 1

        # 10. Roguelike (IS2~6) topics, detail, relics aggregate, draft copilot
        rl_topics = _get_json(f"{base}/api/roguelike/topics")
        if rl_topics["topics"]:
            tid = rl_topics["topics"][0]["topic_id"]
            rl_det = _get_json(f"{base}/api/roguelike/topic/{tid}")
            assert rl_det["topic"]["topic_id"] == tid
            assert len(rl_det["stages"]) >= 1
            if rl_det["relics"]:
                agg = _post_json(
                    f"{base}/api/roguelike/relics/aggregate",
                    {"topic_id": tid, "relic_ids": [rl_det["relics"][0]["relic_id"]], "ingots": 20},
                )
                assert "summary_lines" in agg
            draft = _post_json(
                f"{base}/api/roguelike/draft",
                {
                    "topic_id": tid,
                    "stage_ids": [rl_det["stages"][0]["stage_id"]],
                    "tickets": ["WARRIOR"],
                    "squad": [],
                    "hope": 6,
                    "grade": 0,
                    "relic_ids": [],
                    "ingots": 0,
                    "top_k": 5,
                },
                timeout=_HEAVY_REQUEST_TIMEOUT,
            )
            assert "picks" in draft and len(draft["picks"]) >= 1

        # 11. Live monitor visible windows & unscanned (read-only)
        wins = _get_json(f"{base}/api/monitor/windows")
        assert "windows" in wins and isinstance(wins["windows"], list)
        unsc = _get_json(f"{base}/api/monitor/unscanned?exclude_owned=1")
        assert "total" in unsc and isinstance(unsc["items"], list)
    finally:
        server.shutdown()
        server.server_close()


def test_api_server_origin_cors_and_body_limit(tmp_path: Path):
    import urllib.error

    rec_store = ClearRecordStore(tmp_path / "records")
    svc = StonefishApiService(record_store=rec_store)
    svc._roster_store = UserRosterStore(tmp_path / "user_roster.json")

    server = create_api_server("127.0.0.1", 0, service=svc)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # Allowed loopback origin echoes Origin (not wildcard *)
        req_ok = urllib.request.Request(
            f"{base}/api/health",
            headers={"Origin": "http://localhost:5173"},
        )
        with urllib.request.urlopen(req_ok, timeout=10) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"

        # Electron file:// origin ("null") is allowed
        req_null = urllib.request.Request(
            f"{base}/api/health",
            headers={"Origin": "null"},
        )
        with urllib.request.urlopen(req_null, timeout=10) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "null"

        # Disallowed external origin is rejected with 403 Forbidden (blocks cross-origin CSRF)
        req_evil = urllib.request.Request(
            f"{base}/api/health",
            headers={"Origin": "https://evil.example.com"},
        )
        try:
            urllib.request.urlopen(req_evil, timeout=10)
            raise AssertionError("Expected 403 Forbidden for external Origin")
        except urllib.error.HTTPError as err:
            assert err.code == 403

        # Oversized Content-Length is rejected with 413
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.putrequest("POST", "/api/roster")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(64 * 1024 * 1024))
            conn.endheaders()
            resp_big = conn.getresponse()
            assert resp_big.status == 413
            resp_big.read()
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_api_recommend_required_operators_and_max_squad_size(tmp_path: Path):
    rec_store = ClearRecordStore(tmp_path / "records")
    svc = StonefishApiService(record_store=rec_store)
    svc._roster_store = UserRosterStore(tmp_path / "user_roster.json")

    server = create_api_server("127.0.0.1", 0, service=svc)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Min-spec recommendation constrained to max 4 members with 2 required operators
        res = _post_json(
            f"{base}/api/recommend/min-spec",
            {
                "stage_id": "1-7",
                "target_prob": 0.65,
                "max_squad_size": 4,
                "required_operators": [
                    {"char_id": "char_172_svrash", "skill_slot": 3},
                    {"char_id": "char_134_ifrit", "skill_slot": 2},
                ],
                "verify_with_sim": False,
            },
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert res["max_squad_size"] == 4
        assert len(res["members"]) == 4
        member_lids = {m["loadout_id"] for m in res["members"]}
        assert "char_172_svrash#S3" in member_lids
        assert "char_134_ifrit#S2" in member_lids
        req_flags = {m["char_id"]: m["is_required"] for m in res["members"]}
        assert req_flags["char_172_svrash"] is True
        assert req_flags["char_134_ifrit"] is True

        # 2. Pattern-only recommendation constrained to 4 members with 1 required operator
        pat = _post_json(
            f"{base}/api/recommend/pattern-only",
            {
                "stage_id": "1-7",
                "squad_size": 4,
                "required_operators": ["char_172_svrash#S3"],
            },
            timeout=_HEAVY_REQUEST_TIMEOUT,
        )
        assert pat["max_squad_size"] == 4
        assert len(pat["members"]) == 4
        assert any(m["loadout_id"] == "char_172_svrash#S3" and m["is_required"] for m in pat["members"])
    finally:
        server.shutdown()
        server.server_close()


def test_api_recommend_temperature_diversity_and_determinism(tmp_path: Path) -> None:
    svc = StonefishApiService(record_store=ClearRecordStore(tmp_path / "records"))
    svc._roster_store = UserRosterStore(tmp_path / "user_roster.json")

    # 1) temperature=0.0 must stay strictly deterministic
    det_a = svc.recommend_min_spec(
        {"stage_id": "1-7", "max_squad_size": 6, "verify_with_sim": False, "temperature": 0.0}
    )
    det_b = svc.recommend_min_spec(
        {"stage_id": "1-7", "max_squad_size": 6, "verify_with_sim": False, "temperature": 0.0}
    )
    assert [m["loadout_id"] for m in det_a["members"]] == [m["loadout_id"] for m in det_b["members"]]
    assert det_a["temperature"] == 0.0

    # 2) temperature=0.55 across repeated draws produces distinct squads while preserving required ops
    seen_min_spec: set[tuple[str, ...]] = set()
    for s in (11, 22, 33, 44, 55):
        r = svc.recommend_min_spec(
            {
                "stage_id": "1-7",
                "max_squad_size": 6,
                "verify_with_sim": False,
                "required_operators": ["char_172_svrash#S3"],
                "temperature": 0.55,
                "seed": s,
            }
        )
        lids = tuple(sorted(m["loadout_id"] for m in r["members"]))
        assert "char_172_svrash#S3" in lids
        assert len(lids) == 6
        seen_min_spec.add(lids)
    assert len(seen_min_spec) >= 3, f"Expected diverse squads at temp=0.55, got only {len(seen_min_spec)}"

    # 3) pattern-only recommendation also varies smoothly under temperature > 0
    seen_pat: set[tuple[str, ...]] = set()
    for s in (101, 202, 303, 404):
        p = svc.recommend_pattern_only(
            {"stage_id": "1-7", "squad_size": 5, "temperature": 0.55, "seed": s}
        )
        seen_pat.add(tuple(sorted(m["loadout_id"] for m in p["members"])))
    assert len(seen_pat) >= 2


def test_stage1_roster_spec_preservation_and_sim_api_fields(tmp_path: Path) -> None:
    from src.core.roster import ScannedRosterItem, apply_scanned_roster

    svc = StonefishApiService(record_store=ClearRecordStore(tmp_path / "records"))
    svc._roster_store = UserRosterStore(tmp_path / "user_roster.json")

    # 1) Full RosterEntry save & partial update preservation (no silent wipe of mastery/module/pot/favor)
    saved = svc.save_roster(
        {
            "restrict_to_owned": True,
            "entries": {
                "char_172_svrash": {
                    "owned": True,
                    "phase": 2,
                    "level": 90,
                    "favor_percent": 85,
                    "skill_level": 10,
                    "potential_rank": 4,
                    "equip_id": "uniequip_002_svrash",
                    "equip_level": 3,
                    "skill_slot_override": 3,
                }
            },
        }
    )
    ent = saved["entries"]["char_172_svrash"]
    assert ent["favor_percent"] == 85
    assert ent["skill_level"] == 10
    assert ent["potential_rank"] == 4
    assert ent["equip_id"] == "uniequip_002_svrash"
    assert ent["equip_level"] == 3
    assert ent["skill_slot_override"] == 3

    # Partial update touching only level must preserve all other training specs
    partial = svc.save_roster(
        {
            "entries": {
                "char_172_svrash": {"owned": True, "phase": 2, "level": 60},
            }
        }
    )
    ent2 = partial["entries"]["char_172_svrash"]
    assert ent2["level"] == 60
    assert ent2["favor_percent"] == 85
    assert ent2["skill_level"] == 10
    assert ent2["potential_rank"] == 4
    assert ent2["equip_id"] == "uniequip_002_svrash"
    assert ent2["equip_level"] == 3
    assert ent2["skill_slot_override"] == 3

    # apply_scanned_roster must also preserve potential/module/skill_slot_override
    loaded = svc._roster_store.load()
    scanned = apply_scanned_roster(
        loaded,
        [
            ScannedRosterItem(
                char_id="char_172_svrash",
                name="실버애쉬",
                rarity=6,
                profession="WARRIOR",
                phase=2,
                level=70,
                confidence=0.98,
            )
        ],
    )
    sc_ent = scanned.entries["char_172_svrash"]
    assert sc_ent.level == 70
    assert sc_ent.potential_rank == 4
    assert sc_ent.equip_id == "uniequip_002_svrash"
    assert sc_ent.equip_level == 3
    assert sc_ent.skill_slot_override == 3

    # 2) Operator listing includes module summary
    op_list = svc.list_operators(q="char_172_svrash", limit=5)
    assert op_list["items"]
    assert "modules" in op_list["items"][0]
    assert "equip_ids" in op_list["items"][0]["modules"]

    # 3) Battle sim serialization restores all frame/result fields & allows 30Hz dt
    rec = svc.recommend_custom_placements(
        {"stage_id": "1-7", "squad": ["실버애쉬#S3", "사리아#S1"]}
    )
    sim = svc.run_battle_simulation(
        {
            "stage_id": "1-7",
            "placements": rec["placements"],
            "dt": 1.0 / 30.0,
            "snapshot_interval": 0.5,
        }
    )
    for k in ("peak_dp_wait_sec", "deploy_order_labels", "unkilled_damage_progress", "boss_damage_progress"):
        assert k in sim
    assert sim["frames"]
    fr0 = sim["frames"][0]
    for k in ("next_deploy_label", "next_deploy_cost", "retreat_count", "cooldowns", "danger_cells"):
        assert k in fr0
    any_ally = next((a for fr in sim["frames"] for a in fr["allies"]), None)
    assert any_ally is not None
    for k in ("role_tag", "deploy_order", "owner_rc", "shield_stacks", "barrier_ratio"):
        assert k in any_ally
    any_enemy = next((e for fr in sim["frames"] for e in fr["enemies"]), None)
    assert any_enemy is not None
    assert "is_reviving" in any_enemy

    # 4) Optimizer returns full tactical policy fields
    opt = svc.optimize_battle_placements(
        {"stage_id": "1-7", "placements": rec["placements"], "max_evals": 6}
    )
    for k in (
        "initial_leaks",
        "final_leaks",
        "initial_duration_sec",
        "final_duration_sec",
        "speed_bonus",
        "total_score",
        "clear_variants_found",
        "retreat_policies",
        "skill_timings",
        "redeploy_targets",
    ):
        assert k in opt

    # 5) Mine timing tuple serialization preserves (delay_sec, trigger_kills)
    mt = StonefishApiService._serialize_mine_timings({(2, 3): (15.0, 12), (4, 5): 30.0})
    assert mt["2,3"] == [15.0, 12]
    assert mt["4,5"] == [30.0, 0]

    # 6) Stage detail includes challenge_mode runes, danger hotspots, predefined_units, gimmick_audit
    st_cm = svc.get_stage_detail("1-7", challenge_mode=True)
    assert st_cm["challenge_mode"] is True
    assert "is_predefined" in st_cm
    assert isinstance(st_cm["predefined_units"], list)
    assert isinstance(st_cm["danger_hotspots"], list)
    assert "runes" in st_cm
    for rk in ("forbid_locations", "excluded_professions", "cost_recovery_mul", "global_periodic_true_dps"):
        assert rk in st_cm["runes"]
    assert "gimmick_audit" in st_cm
    assert "is_clean" in st_cm["gimmick_audit"]



