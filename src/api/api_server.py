"""Headless local HTTP JSON API server bridging ALL Stonefish Core engines to the Web / Electron UI.

Provides full feature parity with the PyQt5 desktop apps (`gui.py`, `gui_surface_tabs.py`,
`map_viewer_app.py`, `map_viewer_ai_panel.py`, `gui_roguelike_hub.py`, `gui_roguelike_copilot.py`,
`live_monitor_app.py`) using Python's stdlib `ThreadingHTTPServer` (zero extra pip deps,
zero PyQt5 imports, 100% read-only Safe Core).
"""

from __future__ import annotations

import base64
from dataclasses import replace as _dc_replace
import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from src.api.api_http import (
    MAX_POST_BODY_BYTES as _MAX_POST_BODY_BYTES,
    create_api_server,
    is_allowed_origin as _is_allowed_origin,
    status_for_exception as _status_for_exception,
)
from src.api.api_serializers import (
    serialize_placement_hint as _serialize_placement_hint,
    serialize_sim_result as _serialize_sim_result,
)
from src.core.text_search import (
    CHOSUNG_LIST as _CHOSUNG,
    CHOSUNG_SET as _CHOSUNG_SET,
    extract_chosung as _extract_chosung,
    is_chosung_query as _is_chosung_query,
)

from src.ml.active_learner import (
    ActiveLearningController,
    RecommendedSquadMember,
    TilePlacementHint,
    build_stage_lookup,
    create_manual_placement_hint,
    infer_squad_from_patterns,
    recommend_tile_placements,
)
from src.sim.battle_sim import (
    _parse_stage_runes,
    make_stage_card_hint,
    optimize_placements_with_simulator,
    simulate_stage_battle,
)
from src.sim.battle_sim_models import StageRuneModifiers
from src.sim.gimmick_audit import audit_stage_gimmicks
from src.sim.tactic_evolution import evolve_placements_with_simulator
from src.ml.clear_records import ClearPlacement, ClearRecord, ClearRecordStore, ClearSquadMember
from src.operators.combat import evaluate_loadout_cycle, evaluate_operator_with_skill
from src.core.config import (
    ARTIFACTS_DIR,
    AVATAR_CACHE_DIR,
    LOCK_FILE,
    SCHEMA_VERSION,
    SUPPORTED_SERVERS,
)
from src.ml.copilot import export_copilot, parse_copilot
from src.sim.danger_zone import compute_stage_danger_map
from src.operators.loadout import LoadoutSimilarityEngine, OperatorLoadout
from src.sim.map_patterns import MapPatternCodebook, get_or_build_pattern_codebook
from src.sim.placement_slack import analyze_placement_slack
from src.core.operator_names import NAMES_ARTIFACT, OperatorNameIndex, build_operator_names
from src.roguelike.roguelike import (
    aggregate_relic_buffs,
    apply_relic_debuffs_to_profile,
    apply_roguelike_scaling_to_profile,
)
from src.roguelike.roguelike_copilot import DraftSquadMember, RoguelikeDraftCopilot
from src.core.roster import RosterEntry, UserRoster, UserRosterStore, resolve_operator_spec
from src.sim.custom_stage import (
    CUSTOM_TILE_CATALOG,
    CustomStageStore,
    build_enemy_catalog_index,
    get_custom_stage_presets,
    normalize_custom_level_json,
    search_enemy_catalog,
)
from src.sim.stage import StageProfile, StageRepository
from src.operators.surface import SurfaceEngine
from src.ml.synergy_transformer import SynergyModelManager
from src.ml.virtual_op_recommender import VirtualOpRecommender
from src.core.sync import (
    get_configured_servers,
    list_cached_servers,
    load_lock,
    switch_server,
    sync_gamedata,
)
from src.core.unit_icons import sync_unit_icons
from src.operators.vectorizer import build_artifacts


class StonefishApiService:
    """Thread-safe lazy container around ALL Stonefish headless analytical & monitor engines."""

    def __init__(
        self,
        *,
        artifacts_dir: Path = ARTIFACTS_DIR,
        avatar_dir: Path = AVATAR_CACHE_DIR,
        record_store: ClearRecordStore | None = None,
        stage_repo: StageRepository | None = None,
        loadout_engine: LoadoutSimilarityEngine | None = None,
        custom_stage_store: CustomStageStore | None = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.avatar_dir = Path(avatar_dir)
        self._lock = threading.RLock()
        self._loadout_engine = loadout_engine
        self._surface_engine: SurfaceEngine | None = None
        self._stage_repo = stage_repo or StageRepository()
        self._record_store = record_store or ClearRecordStore()
        self._roster_store = UserRosterStore()
        self._custom_stage_store = custom_stage_store or CustomStageStore()
        self._enemy_catalog_index: list[dict[str, Any]] | None = None
        self._codebook: MapPatternCodebook | None = None
        self._advisor: ActiveLearningController | None = None
        self._synergy_mgr: SynergyModelManager | None = None
        self._virtual_op_mgr: VirtualOpRecommender | None = None
        self._roguelike_copilot: RoguelikeDraftCopilot | None = None
        self._name_index: OperatorNameIndex | None = None
        self._stage_list_cache: list[Any] | None = None
        self._monitor_session: Any | None = None
        self._monitor_drafts: list[Any] = []
        self._monitor_scanned_ids: set[str] = set()

    @property
    def loadout_engine(self) -> LoadoutSimilarityEngine:
        with self._lock:
            if self._loadout_engine is None:
                self._loadout_engine = LoadoutSimilarityEngine.from_artifacts(self.artifacts_dir)
            return self._loadout_engine

    @property
    def surface_engine(self) -> SurfaceEngine:
        with self._lock:
            if self._surface_engine is None:
                self._surface_engine = SurfaceEngine.from_artifacts(self.artifacts_dir)
            return self._surface_engine

    @property
    def codebook(self) -> MapPatternCodebook:
        with self._lock:
            if self._codebook is None:
                self._codebook = get_or_build_pattern_codebook(self._stage_repo, force_rebuild=False)
            return self._codebook

    @property
    def advisor(self) -> ActiveLearningController:
        with self._lock:
            if self._advisor is None:
                self._advisor = ActiveLearningController(self.loadout_engine, self._stage_repo)
            return self._advisor

    @property
    def synergy_mgr(self) -> SynergyModelManager:
        with self._lock:
            if self._synergy_mgr is None:
                self._synergy_mgr = SynergyModelManager(self.loadout_engine)
            return self._synergy_mgr

    @property
    def virtual_op_mgr(self) -> VirtualOpRecommender:
        with self._lock:
            if self._virtual_op_mgr is None:
                self._virtual_op_mgr = VirtualOpRecommender(self.loadout_engine)
            return self._virtual_op_mgr

    @property
    def roguelike_copilot(self) -> RoguelikeDraftCopilot:
        with self._lock:
            if self._roguelike_copilot is None:
                self._roguelike_copilot = RoguelikeDraftCopilot(
                    loadout_engine=self.loadout_engine,
                    stage_repo=self._stage_repo,
                    model_manager=self.advisor.model_manager,
                )
            return self._roguelike_copilot

    @property
    def name_index(self) -> OperatorNameIndex:
        with self._lock:
            if self._name_index is None:
                self._name_index = OperatorNameIndex.load()
            return self._name_index

    def _has_avatar(self, char_id: str) -> bool:
        return (self.avatar_dir / f"{char_id}.png").is_file()

    def _all_operators_list(self) -> list[Any]:
        seen: dict[str, Any] = {}
        for lo in self.loadout_engine.bundle.loadouts:
            seen.setdefault(lo.operator.char_id, lo.operator)
        return sorted(seen.values(), key=lambda o: (-o.rarity, o.profession, o.name))

    def _resolve_loadout_spec(self, raw: str) -> OperatorLoadout:
        tok = str(raw).strip()
        slot: int | None = None
        if "#" in tok:
            n_part, sk_part = tok.split("#", 1)
            sk_s = sk_part.strip().upper().lstrip("S")
            if sk_s.isdigit():
                slot = int(sk_s)
            tok = n_part.strip()
        _, lo = self.loadout_engine.resolve_loadout(tok, skill_slot=slot)
        return lo

    def _serialize_operator(self, op: Any, *, full: bool = False) -> dict[str, Any]:
        base: dict[str, Any] = {
            "char_id": op.char_id,
            "name": op.name,
            "appellation": op.appellation,
            "rarity": op.rarity,
            "profession": op.profession,
            "sub_profession_id": op.sub_profession_id,
            "sub_profession_name": op.sub_profession_name,
            "position": op.position,
            "nation_id": op.nation_id,
            "group_id": op.group_id,
            "team_id": op.team_id,
            "max_phase": op.max_phase,
            "max_level": op.max_level,
            "cost": op.cost,
            "block_cnt": op.block_cnt,
            "max_hp": op.max_hp,
            "atk": op.atk,
            "defense": op.defense,
            "magic_resistance": op.magic_resistance,
            "base_attack_time": op.base_attack_time,
            "respawn_time": op.respawn_time,
            "basic_damage_type": op.basic_damage_type,
            "skills": [
                {
                    "slot": s.slot,
                    "name": s.name,
                    "sp_cost": s.sp_cost,
                    "init_sp": s.init_sp,
                    "duration": s.duration,
                    "skill_type": s.skill_type,
                    "sp_type": s.sp_type,
                    "description": s.description,
                }
                for s in op.skills
            ],
            "talents": [{"name": t.name, "description": t.description} for t in op.talents],
            "modules": {
                "count": int(op.modules.count),
                "module_count": int(op.modules.count),
                "equip_ids": list(op.modules.equip_ids),
                "names": list(op.modules.names),
                "module_names": list(op.modules.names),
                "type_names": list(op.modules.type_names),
            },
            "avatar_url": f"/api/avatar/{op.char_id}" if self._has_avatar(op.char_id) else None,
        }
        if full:
            # Attach live simulator interpretation summary & audit notes per skill
            try:
                from src.sim.battle_sim import _build_ally_unit
                from src.sim.skill_audit import audit_loadout_skill, summarize_ally_unit_skill

                probe_stage = getattr(self, "_audit_probe_stage", None)
                if probe_stage is None:
                    probe_stage = self._stage_repo.load_stage("main_01-07")
                    self._audit_probe_stage = probe_stage
                melee_rc = next(
                    ((c.row, c.col) for row in probe_stage.tile_grid for c in row if c.buildable_type == "MELEE"),
                    (0, 0),
                )
                ranged_rc = next(
                    ((c.row, c.col) for row in probe_stage.tile_grid for c in row if c.buildable_type == "RANGED"),
                    melee_rc,
                )
                rc_p = ranged_rc if op.position == "RANGED" else melee_rc
                lo_by_slot = {
                    lo_i.skill_slot: lo_i
                    for lo_i in self.loadout_engine.bundle.loadouts
                    if lo_i.operator.char_id == op.char_id
                }
                for sk_dict in base["skills"]:
                    lo_s = lo_by_slot.get(int(sk_dict["slot"]))
                    if lo_s is not None:
                        h_p = create_manual_placement_hint(probe_stage, lo_s, rc_p[0], rc_p[1], 0)
                        u_p = _build_ally_unit(0, h_p, probe_stage, None)
                        sk_dict["sim_summary"] = summarize_ally_unit_skill(u_p)
                        iss = audit_loadout_skill(lo_s, u_p)
                        if iss:
                            sk_dict["sim_audit_issues"] = [
                                {"severity": x.severity, "code": x.code, "message": x.message}
                                for x in iss
                            ]
            except Exception:
                pass
            base["trait_description"] = op.trait_description
            base["tags"] = list(op.tags)
            base["phases"] = [
                {
                    "phase": p.phase,
                    "max_level": p.max_level,
                    "min_hp": p.min_hp,
                    "max_hp": p.max_hp,
                    "min_atk": p.min_atk,
                    "max_atk": p.max_atk,
                    "min_def": p.min_def,
                    "max_def": p.max_def,
                    "cost": p.cost,
                    "block_cnt": p.block_cnt,
                }
                for p in op.phases
            ]
            base["modules"] = {
                **base["modules"],
                "bonus_hp": op.modules.best_hp_bonus,
                "bonus_atk": op.modules.best_atk_bonus,
                "bonus_def": op.modules.best_def_bonus,
                "bonus_res": op.modules.best_res_bonus,
                "bonus_aspd": op.modules.best_aspd_bonus,
            }
            base["tokens"] = [
                {
                    "token_id": tk.token_id,
                    "name": tk.name,
                    "kind": tk.kind,
                    "max_hp": tk.max_hp,
                    "atk": tk.atk,
                    "defense": tk.defense,
                    "cost": tk.cost,
                    "block_cnt": tk.block_cnt,
                }
                for tk in op.tokens
            ]
        return base

    def _lo_summary(self, lo: OperatorLoadout) -> dict[str, Any]:
        op = lo.operator
        f = lo.features
        return {
            "loadout_id": lo.loadout_id,
            "char_id": op.char_id,
            "name": op.name,
            "rarity": op.rarity,
            "profession": op.profession,
            "sub_profession_name": op.sub_profession_name,
            "nation_id": op.nation_id,
            "group_id": op.group_id,
            "skill_slot": lo.skill_slot,
            "skill_name": lo.skill.name if lo.skill is not None else "기본",
            "cost": op.cost,
            "cycle_single_dps": round(float(f.get("cycle_single_dps", 0.0)), 1),
            "active_multi_dps": round(float(f.get("active_multi_dps", 0.0)), 1),
            "capabilities": list(lo.capabilities[:8]),
            "avatar_url": f"/api/avatar/{op.char_id}" if self._has_avatar(op.char_id) else None,
        }

    # ------------------------------------------------------------------ 1. System & Health
    def get_health(self) -> dict[str, Any]:
        eng = self.loadout_engine
        cb = self.codebook
        recs = self._record_store.load_all()
        unique_ops = {lo.operator.char_id for lo in eng.bundle.loadouts}
        try:
            lock_data = load_lock(LOCK_FILE)
        except Exception:
            lock_data = {}
        mm = self.advisor.model_manager
        pm = self.advisor.placement_model_manager
        try:
            from src.vision.portrait_matcher import get_default_portrait_matcher

            portrait_matcher = get_default_portrait_matcher()
            portrait_index_count = int(portrait_matcher.count) if portrait_matcher is not None else 0
        except Exception:
            portrait_index_count = 0
        return {
            "ok": True,
            "mode": "safe_core",
            "schema_version": SCHEMA_VERSION,
            "server": str(lock_data.get("server") or "kr"),
            "configured_servers": get_configured_servers(lock_data) if lock_data else ["kr"],
            "cached_servers": list_cached_servers(),
            "supported_servers": list(SUPPORTED_SERVERS),
            "commit_sha": str(lock_data.get("commit_sha") or "")[:12],
            "operator_count": len(unique_ops),
            "loadout_count": len(eng.bundle.loadouts),
            "codebook_stages": len(cb.corpus_stage_ids),
            "codebook_k_3x3": cb.k_3x3,
            "codebook_k_4x3": cb.k_4x3,
            "clear_record_count": len(recs),
            "simplex_trained_samples": int(getattr(mm, "trained_record_count", 0)),
            "simplex_last_loss": round(float(getattr(mm, "last_loss", 0.0)), 4),
            "simplex_last_accuracy": round(float(getattr(mm, "last_accuracy", 0.0)), 4),
            "synergy_trained_samples": self.synergy_mgr.trained_samples,
            "placement_trained_samples": int(getattr(pm, "trained_examples", 0)) if pm is not None else 0,
            "portrait_index_count": portrait_index_count,
        }

    def _reset_data_caches(self) -> None:
        with self._lock:
            self._loadout_engine = None
            self._surface_engine = None
            self._advisor = None
            self._synergy_mgr = None
            self._virtual_op_mgr = None
            self._name_index = None
            self._stage_list_cache = None
            self._stage_repo = StageRepository()

    def run_system_build(self, payload: dict[str, Any]) -> dict[str, Any]:
        do_sync = bool(payload.get("sync", False))
        update_lock = bool(payload.get("update_lock", False))
        add_server = str(payload.get("add_server") or "").strip().lower() or None
        sync_info = None
        if do_sync or add_server:
            res = sync_gamedata(
                update_lock=update_lock,
                add_servers=[add_server] if add_server else None,
            )
            sync_info = {"updated": res.updated, "sha": res.current_sha[:12]}
        _, meta = build_artifacts(artifacts_dir=self.artifacts_dir)
        self._reset_data_caches()
        return {
            "ok": True,
            "sync": sync_info,
            "server": meta.server,
            "operator_count": meta.operator_count,
            "schema_version": meta.schema_version,
        }

    def switch_server_api(self, payload: dict[str, Any]) -> dict[str, Any]:
        target = str(payload.get("server") or "").strip().lower()
        if target not in SUPPORTED_SERVERS:
            raise ValueError(f"지원하지 않는 서버입니다: '{target}'")
        sync_if_missing = bool(payload.get("sync_if_missing", True))
        res = switch_server(target, sync_if_missing=sync_if_missing)
        _, meta = build_artifacts(artifacts_dir=self.artifacts_dir, server=target)
        self._reset_data_caches()
        return {
            "ok": True,
            "server": meta.server,
            "operator_count": meta.operator_count,
            "loadout_count": meta.loadout_count,
            "downloaded_files": len(res.downloaded_files),
            "cached_servers": list_cached_servers(),
        }

    def rebuild_operator_names_api(self) -> dict[str, Any]:
        count = build_operator_names(NAMES_ARTIFACT)
        with self._lock:
            self._name_index = None
        return {"ok": True, "operator_name_count": count}

    def rebuild_pattern_codebook(self) -> dict[str, Any]:
        with self._lock:
            self._codebook = get_or_build_pattern_codebook(self._stage_repo, force_rebuild=True)
            cb = self._codebook
        return {
            "ok": True,
            "stages": len(cb.corpus_stage_ids),
            "k": cb.k,
            "k_3x3": cb.k_3x3,
            "k_4x3": cb.k_4x3,
        }

    # ------------------------------------------------------------------ 2. Operators, Loadouts, Combat, Surface
    def list_operators(
        self,
        *,
        q: str = "",
        profession: str = "",
        rarity: int | None = None,
        limit: int = 80,
    ) -> dict[str, Any]:
        ops = self._all_operators_list()
        query = q.strip()
        q_low = query.lower()
        q_cho = _is_chosung_query(query)
        q_cho_clean = query.replace(" ", "")
        prof_u = profession.strip().upper()

        filtered = []
        for op in ops:
            if prof_u and prof_u != "ALL" and op.profession != prof_u:
                continue
            if rarity is not None and op.rarity != rarity:
                continue
            if query:
                if q_cho:
                    if q_cho_clean not in _extract_chosung(op.name):
                        continue
                else:
                    hay = f"{op.name} {op.appellation} {op.char_id} {op.group_id} {op.nation_id}".lower()
                    if q_low not in hay:
                        continue
            filtered.append(op)

        total = len(filtered)
        items = [self._serialize_operator(o, full=False) for o in filtered[: max(1, min(limit, 500))]]
        return {"total": total, "items": items}

    def get_operator_detail(self, query: str) -> dict[str, Any]:
        _, lo = self.loadout_engine.resolve_loadout(query)
        return self._serialize_operator(lo.operator, full=True)

    def find_similar_loadouts(
        self,
        *,
        query: str,
        skill_slot: int | None = None,
        top_k: int = 12,
        mode: str = "full",
        custom_weights: dict[str, float] | None = None,
        profession: str | None = None,
        rarity: int | None = None,
        exclude_same_operator: bool = True,
    ) -> dict[str, Any]:
        eng = self.loadout_engine
        prof_arg = profession if (profession and profession.upper() != "ALL") else None
        src_lo, matches = eng.find_similar(
            query,
            skill_slot=skill_slot,
            top_k=max(1, min(top_k, 40)),
            mode=mode,  # type: ignore[arg-type]
            custom_weights=custom_weights,
            profession=prof_arg,
            rarity=rarity,
            exclude_same_operator=exclude_same_operator,
        )
        return {
            "source": self._lo_summary(src_lo),
            "matches": [
                {
                    **self._lo_summary(m.loadout),
                    "similarity": round(float(m.cosine_similarity), 4),
                    "group_similarities": {
                        k: round(float(v), 4) for k, v in m.group_similarities.items()
                    },
                }
                for m in matches
            ],
        }

    def compare_loadouts_pair(self, payload: dict[str, Any]) -> dict[str, Any]:
        qa = str(payload.get("query_a") or "").strip()
        qb = str(payload.get("query_b") or "").strip()
        if not qa or not qb:
            raise ValueError("query_a와 query_b가 모두 필요합니다.")
        sa = payload.get("skill_a")
        sb = payload.get("skill_b")
        cmp_res = self.loadout_engine.compare(
            qa,
            qb,
            skill_slot_a=int(sa) if sa is not None else None,
            skill_slot_b=int(sb) if sb is not None else None,
        )
        return {
            "source": self._lo_summary(cmp_res.source),
            "target": self._lo_summary(cmp_res.target),
            "similarity_full": round(float(cmp_res.cosine_similarity_full), 4),
            "similarity_stats": round(float(cmp_res.cosine_similarity_stats), 4),
            "group_similarities": {
                k: round(float(v), 4) for k, v in cmp_res.group_similarities.items()
            },
            "feature_diffs": {
                grp: [
                    {"feature": fk, "a": round(float(va), 2), "b": round(float(vb), 2), "diff": round(float(vd), 2)}
                    for fk, (va, vb, vd) in fdict.items()
                ]
                for grp, fdict in cmp_res.feature_diffs_by_group.items()
            },
        }

    def compare_combat_dps(self, payload: dict[str, Any]) -> dict[str, Any]:
        qa = str(payload.get("query_a") or "").strip()
        qb = str(payload.get("query_b") or "").strip()
        if not qa or not qb:
            raise ValueError("비교할 두 오퍼레이터(query_a, query_b)가 필요합니다.")
        sa = int(payload.get("skill_a") or 0)
        sb = int(payload.get("skill_b") or 0)
        enemy_def = float(payload.get("enemy_def") or 0.0)
        enemy_res = float(payload.get("enemy_res") or 0.0)
        fragile = float(payload.get("fragile_pct") or 0.0) / 100.0
        elem_frag = float(payload.get("elemental_fragile_pct") or 0.0) / 100.0

        _, lo_a = self.loadout_engine.resolve_loadout(qa, skill_slot=sa if sa > 0 else None)
        _, lo_b = self.loadout_engine.resolve_loadout(qb, skill_slot=sb if sb > 0 else None)

        def _eval_one(lo: OperatorLoadout) -> dict[str, Any]:
            ev = evaluate_operator_with_skill(
                lo.operator,
                skill_slot=lo.skill_slot,
                enemy_def=enemy_def,
                enemy_res=enemy_res,
                fragile_pct=fragile,
                elemental_fragile_pct=elem_frag,
            )
            cyc = evaluate_loadout_cycle(
                lo.operator,
                skill_slot=lo.skill_slot,
                enemy_def=enemy_def,
                enemy_res=enemy_res,
                fragile_pct=fragile,
                elemental_fragile_pct=elem_frag,
            )
            return {
                "loadout": self._lo_summary(lo),
                "damage_type": ev.damage_type,
                "active_atk": round(float(ev.active_atk), 1),
                "attack_interval": round(float(ev.active_interval), 3),
                "hit_damage": round(float(ev.hit_damage), 1),
                "active_single_dps": round(float(ev.single_target_dps), 1),
                "active_multi_dps": round(float(ev.multi_target_dps), 1),
                "inactive_single_dps": round(float(cyc.inactive.inactive_single_dps), 1),
                "cycle_single_dps": round(float(cyc.cycle_single_dps), 1),
                "cycle_multi_dps": round(float(cyc.cycle_multi_dps), 1),
                "combined_cycle_dps": round(float(cyc.combined_cycle_dps), 1),
                "uptime": round(float(cyc.uptime), 3),
                "first_cast_sec": round(float(cyc.first_cast_sec), 1),
                "cycle_sec": round(float(cyc.cycle_sec), 1),
                "archetype": cyc.archetype,
            }

        return {
            "enemy": {
                "enemy_def": enemy_def,
                "enemy_res": enemy_res,
                "fragile_pct": fragile,
                "elemental_fragile_pct": elem_frag,
            },
            "a": _eval_one(lo_a),
            "b": _eval_one(lo_b),
        }

    def compare_surfaces(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = str(payload.get("query") or "").strip()
        if not query:
            raise ValueError("오퍼레이터 query가 필요합니다.")
        top_k = max(1, min(30, int(payload.get("top_k") or 12)))
        sp = payload.get("source_phase")
        tp = payload.get("target_phase")
        prof = payload.get("profession")
        src_op, matches = self.surface_engine.find_closest_surfaces(
            query,
            top_k=top_k,
            source_phase=int(sp) if sp is not None and str(sp) != "" else None,
            target_phase=int(tp) if tp is not None and str(tp) != "" else None,
            profession=str(prof) if prof and str(prof).upper() != "ALL" else None,
        )
        return {
            "source": self._serialize_operator(src_op),
            "matches": [self._serialize_surface_match(m) for m in matches],
        }

    def match_surface_point(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = str(payload.get("query") or "").strip()
        if not query:
            raise ValueError("오퍼레이터 query가 필요합니다.")
        phase = int(payload.get("phase") if payload.get("phase") is not None else 1)
        level = int(payload.get("level") or 50)
        trust = int(payload.get("trust") if payload.get("trust") is not None else 50)
        top_k = max(1, min(30, int(payload.get("top_k") or 12)))
        tp = payload.get("target_phase")
        prof = payload.get("profession")
        src_pt, matches = self.surface_engine.match_point_to_surfaces(
            query,
            phase=phase,
            level=level,
            trust=trust,
            top_k=top_k,
            target_phase=int(tp) if tp is not None and str(tp) != "" else None,
            profession=str(prof) if prof and str(prof).upper() != "ALL" else None,
        )
        return {
            "source_point": {
                "char_id": src_pt.operator.char_id,
                "name": src_pt.operator.name,
                "rarity": src_pt.operator.rarity,
                "phase": src_pt.phase,
                "level": src_pt.level,
                "trust": src_pt.trust,
                "label": src_pt.label,
                "stats": {k: round(float(v), 1) for k, v in src_pt.stats.items()},
            },
            "matches": [self._serialize_surface_match(m) for m in matches],
        }

    def _serialize_surface_match(self, m: Any) -> dict[str, Any]:
        return {
            "source_label": m.source.label,
            "target_char_id": m.target.operator.char_id,
            "target_name": m.target.operator.name,
            "target_rarity": m.target.operator.rarity,
            "target_profession": m.target.operator.profession,
            "target_sub_profession": m.target.operator.sub_profession_name,
            "target_phase": m.target.phase,
            "target_level": m.target.level,
            "target_trust": m.target.trust,
            "target_label": m.target.label,
            "distance": round(float(m.distance), 4),
            "closeness": round(float(m.closeness), 4),
            "stat_diffs": {
                k: {
                    "src": round(float(va), 1),
                    "dst": round(float(vb), 1),
                    "diff": round(float(vd), 1),
                }
                for k, (va, vb, vd) in m.stat_diffs.items()
            },
        }

    # ------------------------------------------------------------------ 3. Stages, Danger Zone, Placements, BattleSim
    def list_stages(
        self,
        *,
        q: str = "",
        stage_type: str = "ALL",
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            if self._stage_list_cache is None:
                self._stage_list_cache = self._stage_repo.list_playable_stages()
            all_stages = self._stage_list_cache
        zone_names = self._stage_repo.get_zone_names()

        q_low = q.strip().lower()
        st_u = stage_type.strip().upper()
        filtered = []
        for s in all_stages:
            if st_u and st_u != "ALL" and getattr(s, "stage_type", "").upper() != st_u:
                continue
            zname = zone_names.get(s.zone_id, "")
            if q_low:
                hay = f"{s.code} {s.name} {s.stage_id} {s.zone_id} {zname}".lower()
                if q_low not in hay:
                    continue
            filtered.append((s, zname))

        total = len(filtered)
        eff_offset = max(0, int(offset))
        eff_limit = max(1, min(int(limit), 5000))
        items = [
            {
                "stage_id": s.stage_id,
                "code": s.code,
                "name": s.name,
                "zone_id": s.zone_id,
                "zone_name": zname,
                "stage_type": getattr(s, "stage_type", ""),
                "danger_level": getattr(s, "danger_level", ""),
            }
            for s, zname in filtered[eff_offset : eff_offset + eff_limit]
        ]
        return {"total": total, "offset": eff_offset, "limit": eff_limit, "items": items}

    def _serialize_enemy_entry(self, e: Any) -> dict[str, Any]:
        immunities = [
            lbl
            for cond, lbl in (
                (e.stun_immune, "기절면역"),
                (e.frozen_immune, "빙결면역"),
                (e.sleep_immune, "수면면역"),
                (e.silence_immune, "침묵면역"),
                (e.levitate_immune, "부양면역"),
            )
            if cond
        ]
        sim_notes: list[str] = []
        if e.phase1_def_bonus > 0.0 or e.phase1_res_bonus > 0.0:
            sim_notes.append(f"1P 강화(DEF+{int(e.phase1_def_bonus*100)}%/RES+{int(e.phase1_res_bonus*100)}%)")
        if e.halfhp_def_bonus > 0.0 or e.halfhp_res_bonus > 0.0:
            sim_notes.append(f"HP50%이하(DEF+{int(e.halfhp_def_bonus*100)}%/RES+{int(e.halfhp_res_bonus*100)}%)")
        if e.ep_damage_ratio > 0.0 and e.elemental_type:
            sim_notes.append(f"{e.elemental_type} {int(e.ep_damage_ratio*100)}%")
        if e.cold_duration > 0.0:
            sim_notes.append(f"냉기 {e.cold_duration:g}s")
        if e.freeze_on_death_sec > 0.0:
            sim_notes.append(f"사망냉기 {e.freeze_on_death_sec:g}s")
        if e.skill_aspd_debuff < 0.0:
            sim_notes.append(f"공속{e.skill_aspd_debuff:g}")
        if e.enemy_shield_stacks > 0:
            sim_notes.append(f"피격실드 ×{e.enemy_shield_stacks}")
        if e.reflect_damage_scale > 0.0:
            sim_notes.append(f"반사 {int(e.reflect_damage_scale*100)}%")
        if e.is_enemy_healer:
            sim_notes.append(f"적치유 ×{e.heal_scale:g}")
        if e.power_skill_atk_scale > 0.0:
            sim_notes.append(f"강공격 ×{e.power_skill_atk_scale:g}/{e.power_skill_cooldown:g}s")
        if e.dot_skill_dps > 0.0:
            sim_notes.append(f"화상DoT {e.dot_skill_dps:g}/s")
        if e.bind_duration > 0.0:
            sim_notes.append(f"속박 {e.bind_duration:g}s")
        if e.def_down_flat > 0.0:
            sim_notes.append(f"영구방깎 -{e.def_down_flat:g}")
        if e.summon_enemy_id:
            sim_notes.append(f"소환 ×{e.summon_count}/{e.summon_cooldown:g}s")
        if getattr(e, "hit_count", 1) >= 2:
            sim_notes.append(f"평타 {e.hit_count}연타")
        if getattr(e, "multi_target_count", 1) >= 2:
            sim_notes.append(f"동시 {e.multi_target_count}타겟")
        if getattr(e, "block_cost", 1) == 0:
            sim_notes.append("저지불가")
        elif getattr(e, "block_cost", 1) >= 2:
            sim_notes.append(f"저지{e.block_cost}필요")
        if getattr(e, "aura_dps", 0.0) > 0.0:
            sim_notes.append(f"오라 {e.aura_dps:g}/s")
        if getattr(e, "damage_reduction", 0.0) > 0.0:
            dr_s = f"피해감소 {int(round(e.damage_reduction * 100))}%"
            if getattr(e, "dmg_red_only_unblocked", False):
                dr_s += "(비저지)"
            sim_notes.append(dr_s)
        if getattr(e, "has_phase_revive", False):
            sim_notes.append(f"2P부활({e.phase_revive_duration:g}s)")

        return {
            "enemy_id": e.enemy_id,
            "name": e.name,
            "description": e.description,
            "level_type": e.level_type,
            "count": e.count,
            "max_hp": round(float(e.max_hp), 1),
            "atk": round(float(e.atk), 1),
            "defense": round(float(e.defense), 1),
            "magic_resistance": round(float(e.magic_resistance), 1),
            "motion": e.motion,
            "apply_way": e.apply_way,
            "races": list(e.races),
            "damage_types": list(e.damage_types),
            "move_speed": round(float(e.move_speed), 2),
            "base_attack_time": round(float(e.base_attack_time), 2),
            "mass_level": int(e.mass_level),
            "range_radius": round(float(e.range_radius), 2),
            "life_point_reduce": int(e.life_point_reduce),
            "deals_arts": bool(e.deals_arts),
            "deals_true_damage": bool(e.deals_true_damage),
            "deals_elemental": bool(e.deals_elemental),
            "gimmick_tags": list(e.gimmick_tags[:8]),
            "immunities": immunities,
            "sim_notes": sim_notes,
            "abilities": [{"text": ab.text, "text_format": ab.text_format} for ab in e.abilities],
        }

    def _load_stage_with_is_context(
        self,
        stage_query: str,
        *,
        grade: int = 0,
        relic_ids: list[str] | tuple[str, ...] = (),
        ingots: int = 0,
    ) -> tuple[StageProfile, dict[str, Any] | None]:
        stage: StageProfile = self._stage_repo.load_stage(stage_query)
        tbl = self._stage_repo.get_roguelike_table()
        is_ctx: dict[str, Any] | None = None
        if tbl is not None:
            st_info = tbl.get_stage(stage.stage_id)
            if st_info is not None:
                eff_grade = max(0, int(grade))
                mod = tbl.compute_difficulty_mod(
                    st_info.topic_id,
                    eff_grade,
                    floor=st_info.floor or 3,
                    is_emergency=st_info.is_elite,
                )
                stage = apply_roguelike_scaling_to_profile(stage, mod, stage_info=st_info)
                relic_summary: list[str] = []
                if relic_ids:
                    agg = aggregate_relic_buffs(
                        tbl, st_info.topic_id, list(relic_ids), ingots=max(0, int(ingots)), grade=eff_grade
                    )
                    stage = apply_relic_debuffs_to_profile(stage, agg)
                    relic_summary = list(agg.summary_lines)
                is_ctx = {
                    "topic_id": st_info.topic_id,
                    "theme_short": st_info.theme_short,
                    "grade": eff_grade,
                    "floor": st_info.floor,
                    "is_emergency": st_info.is_elite,
                    "is_boss": st_info.is_boss,
                    "all_hp_mult": round(float(mod.all_hp_mult), 3),
                    "all_atk_mult": round(float(mod.all_atk_mult), 3),
                    "all_def_mult": round(float(mod.all_def_mult), 3),
                    "rule_summaries": list(mod.rule_summaries),
                    "relic_summary": relic_summary,
                }
        return stage, is_ctx

    def list_stages_gallery(
        self,
        *,
        q: str = "",
        stage_type: str = "ALL",
        page: int = 1,
        page_size: int = 18,
    ) -> dict[str, Any]:
        with self._lock:
            if self._stage_list_cache is None:
                self._stage_list_cache = self._stage_repo.list_playable_stages()
            all_stages = self._stage_list_cache

        q_low = q.strip().lower()
        st_u = stage_type.strip().upper()
        filtered = []
        for s in all_stages:
            if st_u and st_u != "ALL" and getattr(s, "stage_type", "").upper() != st_u:
                continue
            if q_low:
                hay = f"{s.code} {s.name} {s.stage_id} {s.zone_id}".lower()
                if q_low not in hay:
                    continue
            filtered.append(s)

        ps = max(6, min(36, int(page_size)))
        total = len(filtered)
        total_pages = max(1, (total + ps - 1) // ps)
        pg = max(1, min(total_pages, int(page)))
        chunk = filtered[(pg - 1) * ps : pg * ps]

        cards: list[dict[str, Any]] = []
        for s in chunk:
            mini_grid: list[list[str]] = []
            rows_n, cols_n = 0, 0
            try:
                layout = self._stage_repo.load_stage_layout(s.stage_id)
                rows_n, cols_n = layout.rows, layout.cols
                for row_cells in layout.tile_grid:
                    r_codes: list[str] = []
                    for c in row_cells:
                        tk = c.tile_key
                        if "start" in tk:
                            r_codes.append("S")
                        elif "end" in tk:
                            r_codes.append("E")
                        elif tk == "tile_hole":
                            r_codes.append("H")
                        elif "water" in tk or "deepsea" in tk:
                            r_codes.append("W")
                        elif c.buildable_type == "RANGED":
                            r_codes.append("R")
                        elif c.buildable_type == "MELEE":
                            r_codes.append("M")
                        elif c.buildable_type == "ALL":
                            r_codes.append("A")
                        elif tk == "tile_floor":
                            r_codes.append("F")
                        else:
                            r_codes.append("X")
                    mini_grid.append(r_codes)
            except Exception:
                pass
            cards.append(
                {
                    "stage_id": s.stage_id,
                    "code": s.code,
                    "name": s.name,
                    "zone_id": s.zone_id,
                    "stage_type": getattr(s, "stage_type", ""),
                    "danger_level": getattr(s, "danger_level", ""),
                    "rows": rows_n,
                    "cols": cols_n,
                    "mini_grid": mini_grid,
                }
            )
        return {
            "total": total,
            "page": pg,
            "page_size": ps,
            "total_pages": total_pages,
            "items": cards,
        }

    def get_stage_detail(
        self,
        stage_query: str,
        *,
        grade: int = 0,
        relic_ids: list[str] | tuple[str, ...] = (),
        ingots: int = 0,
        challenge_mode: bool = False,
    ) -> dict[str, Any]:
        stage, is_ctx = self._load_stage_with_is_context(
            stage_query, grade=grade, relic_ids=relic_ids, ingots=ingots
        )
        level_json = self._stage_repo.load_level_json_for_stage(stage.stage_id)
        return self._serialize_stage_detail(
            stage,
            level_json,
            is_ctx=is_ctx,
            challenge_mode=challenge_mode,
            include_patterns=True,
        )

    def _serialize_stage_detail(
        self,
        stage: StageProfile,
        level_json: dict[str, Any] | None,
        *,
        is_ctx: dict[str, Any] | None = None,
        challenge_mode: bool = False,
        include_patterns: bool = True,
    ) -> dict[str, Any]:
        recon = (
            self.codebook.reconstruct_map(stage, top_motifs=10, top_similar_stages=5)
            if include_patterns
            else None
        )
        dmap = compute_stage_danger_map(stage, level_json)

        rows = len(stage.tile_grid)
        cols = len(stage.tile_grid[0]) if rows else 0
        runes = (
            _parse_stage_runes(level_json, challenge_mode=bool(challenge_mode), map_rows=rows)
            if level_json is not None
            else StageRuneModifiers()
        )
        gimmick_audit = audit_stage_gimmicks(
            stage,
            level_json,
            challenge_mode=bool(challenge_mode),
            runes=runes,
        )
        grid_payload = [
            [
                {
                    "row": cell.row,
                    "col": cell.col,
                    "tile_key": cell.tile_key,
                    "buildable_type": cell.buildable_type,
                    "height_type": cell.height_type,
                    "passable_mask": cell.passable_mask,
                    "yin_yang": cell.yin_yang,
                    "danger": round(float(dmap.combined_at(cell.row, cell.col)), 3),
                    "threat": round(float(dmap.threat_at(cell.row, cell.col)), 3),
                    "exposure": round(float(dmap.exposure_at(cell.row, cell.col)), 3),
                }
                for cell in row_cells
            ]
            for row_cells in stage.tile_grid
        ]
        routes_payload = [
            {"motion_mode": rt.motion_mode, "points": [[int(x), int(y)] for x, y in rt.points]}
            for rt in stage.routes_preview
        ]
        devices_payload = [
            {
                "device_id": d.device_id,
                "alias": d.alias,
                "row": int(d.row),
                "col": int(d.col),
                "direction": int(d.direction),
                "hidden": bool(d.hidden),
                "is_card": bool(d.is_card),
            }
            for d in stage.predefined_devices
            if not d.hidden and not d.is_card and 0 <= d.row < rows and 0 <= d.col < cols
        ]
        token_cards_payload: list[dict[str, Any]] = []
        for d in stage.predefined_devices:
            if d.is_card and (not d.hidden) and int(d.initial_cnt) > 0 and d.device_id in ("trap_012_mine", "trap_018_bomb"):
                is_mine = d.device_id == "trap_012_mine"
                token_cards_payload.append(
                    {
                        "device_id": d.device_id,
                        "alias": d.alias,
                        "name": "방해지뢰" if is_mine else "폭탄",
                        "cost": 5,
                        "initial_cnt": int(d.initial_cnt),
                        "arm_sec": 25 if is_mine else 0,
                        "description": (
                            "지상 타일에 배치 (DP 5 · 배치 수 미소모). 25초 기동 후 적 접촉 시 2000 트루딜 + 15초간 받는 대미지 +50%"
                            if is_mine
                            else "지상 타일에 배치 (DP 5 · 배치 수 미소모). 적 접촉 시 2000 트루딜"
                        ),
                    }
                )
        raw_tile_info = self._stage_repo.get_tile_info()
        present_keys = {cell.tile_key for row_cells in stage.tile_grid for cell in row_cells if cell.tile_key}
        tile_info_payload = {
            tk: {
                "name": str(raw_tile_info[tk].get("name") or tk),
                "description": str(raw_tile_info[tk].get("description") or ""),
            }
            for tk in present_keys
            if tk in raw_tile_info and isinstance(raw_tile_info[tk], dict)
        }
        enemies_payload = [
            self._serialize_enemy_entry(e)
            for e in sorted(
                stage.enemies.entries,
                key=lambda x: (
                    2 if x.level_type == "BOSS" else (1 if x.level_type == "ELITE" else 0),
                    x.max_hp * x.count,
                ),
                reverse=True,
            )[:32]
        ]

        op_names_by_id = {o.char_id: o.name for o in self._all_operators_list()}
        predefined_units_payload = [
            {
                "char_id": u.char_id,
                "name": op_names_by_id.get(u.char_id, u.char_id),
                "phase": int(u.phase),
                "level": int(u.level),
                "skill_slot": int(u.skill_slot),
                "main_skill_lvl": int(u.main_skill_lvl),
                "potential_rank": int(u.potential_rank),
                "favor_percent": int(u.favor_percent),
                "equip_id": str(u.equip_id or ""),
                "equip_level": int(u.equip_level),
                "pre_deployed": bool(u.pre_deployed),
                "row": int(u.row),
                "col": int(u.col),
                "direction": int(u.direction),
                "hidden": bool(u.hidden),
            }
            for u in stage.predefined_units
        ]
        predefined_squad_payload: list[dict[str, Any]] = []
        predefined_placements_payload: list[dict[str, Any]] = []
        if stage.predefined_units:
            from src.ml.active_learner import TilePlacementHint
            from src.operators.loadout import resolve_story_operator_loadout
            from src.sim.battle_sim import apply_predefined_roster_overlay

            non_hidden_pu = [pu for pu in stage.predefined_units if not pu.hidden]
            if stage.is_predefined:
                src_pu = (
                    non_hidden_pu
                    if any(not pu.pre_deployed for pu in non_hidden_pu)
                    else list(stage.predefined_units)
                )
            else:
                src_pu = [
                    pu
                    for pu in stage.predefined_units
                    if pu.pre_deployed and pu.row >= 0 and pu.col >= 0
                ]
            if src_pu:
                cur_ros = self._roster_store.load()
                pre_ros = apply_predefined_roster_overlay(stage, cur_ros) or cur_ros
                lo_by_cs = {
                    (lo.operator.char_id, lo.skill_slot): lo
                    for lo in self.loadout_engine.bundle.loadouts
                }
                lo_by_c: dict[str, OperatorLoadout] = {}
                for lo in self.loadout_engine.bundle.loadouts:
                    lo_by_c.setdefault(lo.operator.char_id, lo)
                seen_pu_chars: set[str] = set()
                for pu in src_pu:
                    lo = lo_by_cs.get((pu.char_id, pu.skill_slot)) or lo_by_c.get(pu.char_id)
                    if lo is None:
                        lo = resolve_story_operator_loadout(pu.char_id, pu.skill_slot)
                    if lo is None:
                        continue
                    if pu.char_id not in seen_pu_chars:
                        seen_pu_chars.add(pu.char_id)
                        predefined_squad_payload.append(
                            {
                                "char_id": lo.operator.char_id,
                                "name": lo.operator.name,
                                "skill_slot": int(lo.skill_slot),
                                "rarity": int(lo.operator.rarity),
                                "phase": int(pu.phase),
                                "level": int(pu.level),
                            }
                        )
                    if pu.pre_deployed and 0 <= pu.row < rows and 0 <= pu.col < cols:
                        h = create_manual_placement_hint(
                            stage,
                            lo,
                            pu.row,
                            pu.col,
                            pu.direction,
                            roster=pre_ros,
                            reason="스토리 사전 배치 (고정)",
                        )
                        pre_hint = TilePlacementHint(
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
                        predefined_placements_payload.append(_serialize_placement_hint(pre_hint))
        hotspots_payload = [
            {
                "row": int(h.row),
                "col": int(h.col),
                "threat": round(float(h.enemy_threat), 3),
                "exposure": round(float(h.tile_exposure), 3),
                "combined": round(float(h.combined), 3),
                "level_kr": str(h.level_kr),
                "dominant_enemies": list(h.dominant_enemies),
                "reason_kr": str(h.reason_kr),
            }
            for h in dmap.hotspots
        ]
        runes_payload = {
            "forbid_locations": sorted([[int(r), int(c)] for r, c in runes.forbid_locations]),
            "excluded_char_ids": sorted(runes.excluded_char_ids),
            "excluded_professions": sorted(runes.excluded_professions),
            "global_lifepoint": runes.global_lifepoint,
            "cost_recovery_mul": round(float(runes.cost_recovery_mul), 3),
            "global_initial_cost_add": round(float(runes.global_initial_cost_add), 1),
            "global_max_cost": runes.global_max_cost,
            "global_placable_delta": int(runes.global_placable_delta),
            "char_hp_mul": round(float(runes.char_hp_mul), 3),
            "char_atk_mul": round(float(runes.char_atk_mul), 3),
            "char_def_mul": round(float(runes.char_def_mul), 3),
            "char_respawn_mul": round(float(runes.char_respawn_mul), 3),
            "global_periodic_true_dps": round(float(runes.global_periodic_true_dps), 1),
            "global_kill_dp_gain": round(float(runes.global_kill_dp_gain), 1),
            "disable_natural_dp": bool(runes.disable_natural_dp),
            "enemy_mul": {
                str(eid): {str(ak): round(float(av), 3) for ak, av in attrs.items()}
                for eid, attrs in (runes.enemy_mul or {}).items()
            },
        }
        gimmick_audit_payload = gimmick_audit.to_api_dict()

        return {
            "stage_id": stage.stage_id,
            "code": stage.code,
            "name": stage.name,
            "danger_level": stage.danger_level,
            "challenge_mode": bool(challenge_mode),
            "is_predefined": bool(stage.is_predefined),
            "character_limit": stage.character_limit,
            "max_life_point": stage.max_life_point,
            "initial_cost": stage.initial_cost,
            "rows": rows,
            "cols": cols,
            "roguelike_context": is_ctx,
            "predefined_units": predefined_units_payload,
            "predefined_squad": predefined_squad_payload,
            "predefined_placements": predefined_placements_payload,
            "danger_hotspots": hotspots_payload,
            "runes": runes_payload,
            "gimmick_audit": gimmick_audit_payload,
            "tile_grid": grid_payload,
            "routes_preview": routes_payload,
            "devices": devices_payload,
            "token_cards": token_cards_payload,
            "tile_info": tile_info_payload,
            "enemies": enemies_payload,
            "enemy_summary": {
                "total_enemies": stage.enemies.total_enemies,
                "boss_count": stage.enemies.boss_count,
                "elite_count": stage.enemies.elite_count,
                "aerial_count": stage.enemies.aerial_count,
                "max_def": round(float(stage.enemies.max_def), 1),
                "max_res": round(float(stage.enemies.max_res), 1),
            },
            "patterns": (
                {
                    "total_patches": recon.total_patches,
                    "total_patches_3x3": recon.total_patches_3x3,
                    "total_patches_4x3": recon.total_patches_4x3,
                    "fidelity": recon.reconstruction_fidelity,
                    "fidelity_3x3": recon.fidelity_3x3,
                    "fidelity_4x3": recon.fidelity_4x3,
                    "dominant_motifs": [
                        {
                            "motif_id": d.motif.motif_id,
                            "scale_label": d.motif.scale_label,
                            "name_kr": d.motif.name_kr,
                            "description_kr": d.motif.description_kr,
                            "tactical_role_hint": d.motif.tactical_role_hint,
                            "patch_count": d.patch_count,
                            "share_ratio": d.share_ratio,
                            "preview_grid": d.motif.preview_grid,
                            "matched_cells": [[int(r), int(c)] for r, c in d.matched_cells()],
                        }
                        for d in recon.dominant_motifs
                    ],
                    "similar_stages": [
                        {
                            "stage_id": s.stage_id,
                            "stage_code": s.stage_code,
                            "stage_name": s.stage_name,
                            "pattern_similarity": s.pattern_similarity,
                            "shared_motifs": list(s.shared_motifs),
                        }
                        for s in recon.similar_stages
                    ],
                }
                if recon is not None
                else {
                    "total_patches": 0,
                    "total_patches_3x3": 0,
                    "total_patches_4x3": 0,
                    "fidelity": 0.0,
                    "fidelity_3x3": 0.0,
                    "fidelity_4x3": 0.0,
                    "dominant_motifs": [],
                    "similar_stages": [],
                }
            ),
        }

    # ------------------------------------------------------------------
    # Isolated Custom Benchmark Stages & Enemy Catalog API
    # ------------------------------------------------------------------

    def _ensure_enemy_tables(self) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            self._stage_repo._ensure_tables()
            assert self._stage_repo._enemy_db is not None
            return self._stage_repo._enemy_db, (self._stage_repo._enemy_handbook or {})

    def get_custom_stage_catalog(self) -> dict[str, Any]:
        return {
            "tiles": CUSTOM_TILE_CATALOG,
            "presets": get_custom_stage_presets(),
            "storage_dir": str(self._custom_stage_store.root_dir),
        }

    def list_enemy_catalog(
        self,
        *,
        q: str = "",
        motion: str = "ALL",
        level_type: str = "ALL",
        gimmick: str = "ALL",
        limit: int = 60,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            if self._enemy_catalog_index is None:
                edb, ehb = self._ensure_enemy_tables()
                self._enemy_catalog_index = build_enemy_catalog_index(edb, ehb)
            idx = self._enemy_catalog_index
        return search_enemy_catalog(
            idx,
            q=q,
            motion=motion,
            level_type=level_type,
            gimmick=gimmick,
            limit=limit,
            offset=offset,
        )

    def list_custom_stages(self) -> dict[str, Any]:
        items = self._custom_stage_store.list_stages()
        return {
            "total": len(items),
            "items": items,
            "storage_dir": str(self._custom_stage_store.root_dir),
        }

    def _resolve_custom_stage_from_payload(
        self, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], StageProfile]:
        edb, ehb = self._ensure_enemy_tables()
        raw_level = payload.get("level_json")
        if isinstance(raw_level, dict):
            level_json = normalize_custom_level_json(raw_level)
            raw_meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
            meta = {
                "stage_id": str(raw_meta.get("stage_id") or payload.get("stage_id") or "custom_draft"),
                "code": str(raw_meta.get("code") or payload.get("code") or "CUSTOM"),
                "name": str(raw_meta.get("name") or payload.get("name") or "커스텀 스테이지"),
                "description": str(raw_meta.get("description") or payload.get("description") or ""),
            }
        else:
            sid = str(payload.get("stage_id") or "").strip()
            if not sid:
                raise ValueError("level_json 또는 stage_id가 필요합니다.")
            meta, level_json = self._custom_stage_store.load_stage(sid)
        stage = self._custom_stage_store.parse_stage_profile(meta, level_json, edb, ehb)
        return meta, level_json, stage

    def get_custom_stage(self, stage_id: str) -> dict[str, Any]:
        edb, ehb = self._ensure_enemy_tables()
        meta, level_json = self._custom_stage_store.load_stage(stage_id)
        stage = self._custom_stage_store.parse_stage_profile(meta, level_json, edb, ehb)
        detail = self._serialize_stage_detail(stage, level_json, include_patterns=False)
        return {
            "meta": meta,
            "level_json": level_json,
            "detail": detail,
        }

    def save_custom_stage(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_level = payload.get("level_json")
        if not isinstance(raw_level, dict):
            raise ValueError("저장할 level_json 데이터가 필요합니다.")
        raw_meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        stage_id = str(payload.get("stage_id") or raw_meta.get("stage_id") or "").strip() or None
        code = str(payload.get("code") or raw_meta.get("code") or "BENCH-01")
        name = str(payload.get("name") or raw_meta.get("name") or "커스텀 벤치마크")
        desc = str(payload.get("description") or raw_meta.get("description") or "")

        meta, level_json = self._custom_stage_store.save_stage(
            stage_id=stage_id,
            code=code,
            name=name,
            description=desc,
            level_json=raw_level,
        )
        edb, ehb = self._ensure_enemy_tables()
        stage = self._custom_stage_store.parse_stage_profile(meta, level_json, edb, ehb)
        detail = self._serialize_stage_detail(stage, level_json, include_patterns=False)
        return {
            "meta": meta,
            "level_json": level_json,
            "detail": detail,
        }

    def delete_custom_stage(self, stage_id: str) -> dict[str, Any]:
        self._custom_stage_store.delete_stage(stage_id)
        return {"ok": True, "stage_id": stage_id}

    def preview_custom_stage(self, payload: dict[str, Any]) -> dict[str, Any]:
        meta, level_json, stage = self._resolve_custom_stage_from_payload(payload)
        detail = self._serialize_stage_detail(stage, level_json, include_patterns=False)
        return {
            "meta": meta,
            "level_json": level_json,
            "detail": detail,
        }

    def custom_stage_manual_range(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = str(payload.get("char_id") or "").strip()
        if not cid:
            raise ValueError("char_id가 필요합니다.")
        _, _, stage = self._resolve_custom_stage_from_payload(payload)
        sk = payload.get("skill_slot")
        lo = self._resolve_loadout_spec(f"{cid}#S{int(sk)}" if sk is not None else cid)
        r = int(payload["row"])
        c = int(payload["col"])
        d = int(payload.get("direction", 0)) % 4
        hint = create_manual_placement_hint(stage, lo, r, c, d)
        return _serialize_placement_hint(hint)

    def run_custom_stage_simulation(self, payload: dict[str, Any]) -> dict[str, Any]:
        _, level_json, stage = self._resolve_custom_stage_from_payload(payload)
        raw_pl = payload.get("placements") or []
        hints = self._build_hints_from_payload(stage, raw_pl)
        roster = self._roster_store.load()
        raw_unit_specs = payload.get("unit_specs")
        if isinstance(raw_unit_specs, dict) and raw_unit_specs:
            roster = roster.model_copy(deep=True)
            for cid, sp in raw_unit_specs.items():
                if not isinstance(sp, dict) or not str(cid).strip():
                    continue
                prev = roster.entries.get(cid)
                ph = max(0, min(2, int(sp.get("phase", prev.phase if prev else 2))))
                lv = max(1, min(90, int(sp.get("level", prev.level if prev else 60))))
                fav = max(0, min(100, int(sp.get("favor_percent", prev.favor_percent if prev else 100))))
                roster.entries[cid] = RosterEntry(
                    char_id=str(cid),
                    owned=True,
                    phase=ph,
                    level=lv,
                    favor_percent=fav,
                    skill_level=prev.skill_level if prev is not None else None,
                    potential_rank=prev.potential_rank if prev is not None else 0,
                    equip_id=(prev.equip_id if (prev is not None and ph >= 2) else ""),
                    equip_level=(prev.equip_level if (prev is not None and ph >= 2) else 0),
                    skill_slot_override=prev.skill_slot_override if prev is not None else None,
                )

        respect_order = bool(payload.get("respect_input_order", True))
        skill_timings = self._parse_rc_str_map(payload.get("skill_timings"))
        retreat_policies = self._parse_rc_str_map(payload.get("retreat_policies"))
        raw_dt = payload.get("dt")
        sim_dt = 0.20
        if raw_dt is not None:
            try:
                sim_dt = max(1.0 / 30.0, min(0.50, float(raw_dt)))
            except (TypeError, ValueError):
                sim_dt = 0.20
        raw_snap = payload.get("snapshot_interval")
        snap_interval = 0.25
        if raw_snap is not None:
            try:
                snap_interval = max(0.05, min(2.0, float(raw_snap)))
            except (TypeError, ValueError):
                snap_interval = 0.25

        compare_engines = bool(payload.get("compare_engines", False))
        raw_native = payload.get("use_native")
        use_native = None if raw_native is None else bool(raw_native)

        res = simulate_stage_battle(
            stage,
            hints,
            level_json=level_json,
            roster=roster,
            respect_input_order=respect_order,
            skill_timings=skill_timings or None,
            retreat_policies=retreat_policies or None,
            dt=sim_dt,
            snapshot_interval=snap_interval,
            use_native=True if compare_engines else use_native,
        )
        out = _serialize_sim_result(res)

        if compare_engines:
            res_py = simulate_stage_battle(
                stage,
                hints,
                level_json=level_json,
                roster=roster,
                respect_input_order=respect_order,
                skill_timings=skill_timings or None,
                retreat_policies=retreat_policies or None,
                dt=sim_dt,
                snapshot_interval=snap_interval,
                use_native=False,
            )
            py_ser = _serialize_sim_result(res_py)
            diffs: list[str] = []
            if out["stars"] != py_ser["stars"]:
                diffs.append(f"별점 불일치: Rust {out['stars']} vs Python {py_ser['stars']}")
            if out["life_points_left"] != py_ser["life_points_left"]:
                diffs.append(
                    f"잔여 LP 불일치: Rust {out['life_points_left']} vs Python {py_ser['life_points_left']}"
                )
            if out["enemies_killed"] != py_ser["enemies_killed"]:
                diffs.append(
                    f"격파 수 불일치: Rust {out['enemies_killed']} vs Python {py_ser['enemies_killed']}"
                )
            if out["leaked_count"] != py_ser["leaked_count"]:
                diffs.append(
                    f"유출 수 불일치: Rust {out['leaked_count']} vs Python {py_ser['leaked_count']}"
                )
            if abs(float(out["duration_sec"]) - float(py_ser["duration_sec"])) > max(0.6, sim_dt * 3.0):
                diffs.append(
                    f"전투 시간 차이: Rust {out['duration_sec']}s vs Python {py_ser['duration_sec']}s"
                )
            out["engine_comparison"] = {
                "parity_ok": len(diffs) == 0,
                "diffs": diffs,
                "rust": {
                    "cleared": out["cleared"],
                    "stars": out["stars"],
                    "life_points_remaining": out["life_points_left"],
                    "enemies_killed": out["enemies_killed"],
                    "enemies_leaked": out["leaked_count"],
                    "duration_sec": out["duration_sec"],
                },
                "python": {
                    "cleared": py_ser["cleared"],
                    "stars": py_ser["stars"],
                    "life_points_remaining": py_ser["life_points_left"],
                    "enemies_killed": py_ser["enemies_killed"],
                    "enemies_leaked": py_ser["leaked_count"],
                    "duration_sec": py_ser["duration_sec"],
                },
            }
        return out

    def _serialize_eval_gates(self, ev: Any) -> list[dict[str, Any]]:
        return [
            {
                "gate_idx": int(g.gate_idx),
                "gate_name": str(g.gate_name),
                "demand": round(float(g.demand), 3),
                "active": bool(g.active),
                "ratio": round(float(g.ratio), 3),
                "margin": round(float(g.margin), 3),
                "threshold_tau": round(float(g.threshold_tau), 3),
            }
            for g in (ev.gates or ())
        ]

    def _resolve_required_loadouts(self, raw_items: Any) -> list[OperatorLoadout]:
        out: list[OperatorLoadout] = []
        seen_cids: set[str] = set()
        if not isinstance(raw_items, (list, tuple)):
            return out
        for item in raw_items:
            lo: OperatorLoadout | None = None
            if isinstance(item, str) and item.strip():
                lo = self._resolve_loadout_spec(item.strip())
            elif isinstance(item, dict):
                cid = str(item.get("char_id") or item.get("query") or "").strip()
                if cid:
                    sk = item.get("skill_slot")
                    spec = f"{cid}#S{int(sk)}" if sk is not None and str(sk) != "" else cid
                    lo = self._resolve_loadout_spec(spec)
            if lo is not None and lo.operator.char_id not in seen_cids:
                seen_cids.add(lo.operator.char_id)
                out.append(lo)
        return out

    def recommend_min_spec(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage, _ = self._load_stage_with_is_context(
            stage_query,
            grade=int(payload.get("roguelike_grade") or 0),
            relic_ids=payload.get("roguelike_relic_ids") or (),
            ingots=int(payload.get("roguelike_ingots") or 0),
        )
        target_prob = float(payload.get("target_prob") or 0.65)
        verify_sim = bool(payload.get("verify_with_sim", False))
        raw_max_sq = payload.get("max_squad_size")
        max_squad_size = max(1, min(12, int(raw_max_sq))) if raw_max_sq is not None and str(raw_max_sq) != "" else None
        fill_deploy_limit = bool(payload.get("fill_deploy_limit", True))
        raw_req = payload.get("required_operators")
        if raw_req is None:
            raw_req = payload.get("include_operators")
        req_loadouts = self._resolve_required_loadouts(raw_req)
        req_cids = {lo.operator.char_id for lo in req_loadouts}
        roster = self._roster_store.load()
        raw_temp = payload.get("temperature")
        temperature = 0.35 if raw_temp is None else max(0.0, min(1.5, float(raw_temp)))
        raw_seed = payload.get("seed")
        seed = int(raw_seed) if raw_seed is not None and str(raw_seed) != "" else None

        rec = self.advisor.find_min_spec_squad(
            stage,
            roster=roster,
            target_prob=max(0.35, min(0.95, target_prob)),
            max_squad_size=max_squad_size,
            fill_deploy_limit=fill_deploy_limit,
            mc_samples=6,
            verify_with_sim=verify_sim,
            required_loadouts=req_loadouts or None,
            temperature=temperature,
            seed=seed,
        )
        return {
            "stage_id": rec.stage_id,
            "stage_code": rec.stage_code,
            "stage_name": rec.stage_name,
            "temperature": round(temperature, 2),
            "clear_prob": round(float(rec.evaluation.clear_prob), 4),
            "bottleneck_gate_name": str(rec.evaluation.bottleneck_gate_name),
            "bottleneck_margin": round(float(rec.evaluation.bottleneck_margin), 3),
            "gates": self._serialize_eval_gates(rec.evaluation),
            "total_spec_cost": round(float(rec.total_spec_cost), 2),
            "sim_verified_stars": rec.sim_verified_stars,
            "max_squad_size": max_squad_size if max_squad_size is not None else 12,
            "required_char_ids": sorted(req_cids),
            "members": [
                {
                    "loadout_id": m.loadout.loadout_id,
                    "char_id": m.loadout.operator.char_id,
                    "name": m.loadout.operator.name,
                    "rarity": m.loadout.operator.rarity,
                    "profession": m.loadout.operator.profession,
                    "skill_slot": m.loadout.skill_slot,
                    "phase": m.phase,
                    "level": m.level,
                    "role_tag": m.role_tag,
                    "primary_gate_name": m.primary_gate_name,
                    "is_required": m.loadout.operator.char_id in req_cids,
                }
                for m in rec.members
            ],
            "placements": [_serialize_placement_hint(p) for p in rec.placements],
        }

    def evaluate_custom_squad_api(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        raw_sq = payload.get("squad") or []
        if not stage_query or not raw_sq:
            raise ValueError("stage_id와 최소 1명의 편성(squad)이 필요합니다.")
        stage, _ = self._load_stage_with_is_context(
            stage_query,
            grade=int(payload.get("roguelike_grade") or 0),
            relic_ids=payload.get("roguelike_relic_ids") or (),
            ingots=int(payload.get("roguelike_ingots") or 0),
        )
        roster = self._roster_store.load()
        members: list[ClearSquadMember] = []
        for item in raw_sq:
            if isinstance(item, str):
                lo = self._resolve_loadout_spec(item)
                sp = resolve_operator_spec(lo.operator, roster)
                members.append(
                    ClearSquadMember(
                        char_id=lo.operator.char_id,
                        skill_slot=lo.skill_slot,
                        phase=sp.phase,
                        level=sp.level,
                    )
                )
            elif isinstance(item, dict):
                members.append(
                    ClearSquadMember(
                        char_id=str(item["char_id"]),
                        skill_slot=int(item.get("skill_slot", 1)),
                        phase=int(item.get("phase", 2)),
                        level=int(item.get("level", 60)),
                    )
                )
        ev, rec_members, hints = self.advisor.evaluate_custom_squad(stage, members, mc_samples=6)
        return {
            "stage_id": stage.stage_id,
            "stage_code": stage.code,
            "clear_prob": round(float(ev.clear_prob), 4),
            "uncertainty": round(float(ev.uncertainty), 4),
            "bottleneck_gate_name": str(ev.bottleneck_gate_name),
            "bottleneck_margin": round(float(ev.bottleneck_margin), 3),
            "gates": self._serialize_eval_gates(ev),
            "placements": [_serialize_placement_hint(p) for p in hints],
            "member_count": len(rec_members),
        }

    def manual_placement_range(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        cid = str(payload.get("char_id") or "").strip()
        if not stage_query or not cid:
            raise ValueError("stage_id와 char_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        sk = payload.get("skill_slot")
        lo = self._resolve_loadout_spec(f"{cid}#S{int(sk)}" if sk is not None else cid)
        r = int(payload["row"])
        c = int(payload["col"])
        d = int(payload.get("direction", 0)) % 4
        hint = create_manual_placement_hint(stage, lo, r, c, d)
        return _serialize_placement_hint(hint)

    def recommend_pattern_only(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        raw_sz = payload.get("squad_size") if payload.get("squad_size") is not None else payload.get("max_squad_size")
        squad_size = max(1, min(12, int(raw_sz or 5)))
        raw_req = payload.get("required_operators")
        if raw_req is None:
            raw_req = payload.get("include_operators")
        req_loadouts = self._resolve_required_loadouts(raw_req)
        req_cids = {lo.operator.char_id for lo in req_loadouts}
        records, _ = self._record_store.load_for_training()
        roster = self._roster_store.load()
        raw_temp = payload.get("temperature")
        temperature = 0.35 if raw_temp is None else max(0.0, min(1.5, float(raw_temp)))
        raw_seed = payload.get("seed")
        seed = int(raw_seed) if raw_seed is not None and str(raw_seed) != "" else None
        res = infer_squad_from_patterns(
            stage,
            self.codebook,
            self.loadout_engine,
            records=records,
            roster=roster,
            squad_size=squad_size,
            required_loadouts=req_loadouts or None,
            temperature=temperature,
            seed=seed,
        )
        return {
            "stage_id": stage.stage_id,
            "stage_code": stage.code,
            "stage_name": stage.name,
            "temperature": round(temperature, 2),
            "summary_kr": res.summary_kr,
            "transferred_count": res.transferred_count,
            "top_inferred_axes": [[ax, val] for ax, val in res.top_inferred_axes],
            "max_squad_size": squad_size,
            "required_char_ids": sorted(req_cids),
            "members": [
                {
                    "loadout_id": m.loadout.loadout_id,
                    "char_id": m.loadout.operator.char_id,
                    "name": m.loadout.operator.name,
                    "rarity": m.loadout.operator.rarity,
                    "profession": m.loadout.operator.profession,
                    "skill_slot": m.loadout.skill_slot,
                    "phase": m.phase,
                    "level": m.level,
                    "role_tag": m.role_tag,
                    "primary_gate_name": m.primary_gate_name,
                    "is_required": m.loadout.operator.char_id in req_cids,
                }
                for m in res.members
            ],
            "placements": [_serialize_placement_hint(p) for p in res.placements],
        }

    def recommend_custom_placements(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        squad_specs = payload.get("squad") or []
        if not stage_query or not squad_specs:
            raise ValueError("stage_id와 squad 목록이 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        roster = self._roster_store.load()
        members: list[RecommendedSquadMember] = []
        for raw in squad_specs:
            lo = self._resolve_loadout_spec(str(raw))
            sp = resolve_operator_spec(lo.operator, roster)
            members.append(
                RecommendedSquadMember(
                    loadout=lo,
                    phase=sp.phase,
                    level=sp.level,
                    spec_cost=sp.spec_cost,
                    primary_gate_idx=0,
                    primary_gate_name="사용자 편성",
                    synergy_scale=1.0,
                    role_tag="근거리/딜러",
                )
            )
        hints = recommend_tile_placements(
            stage, members, placement_model=self.advisor.placement_model_manager
        )
        return {
            "stage_id": stage.stage_id,
            "placements": [_serialize_placement_hint(p) for p in hints],
        }

    def _build_hints_from_payload(
        self, stage: StageProfile, raw_placements: list[dict[str, Any]]
    ) -> list[TilePlacementHint]:
        hints: list[TilePlacementHint] = []
        for item in raw_placements:
            cid = str(item.get("char_id") or item.get("name") or "").strip()
            if not cid:
                continue
            r = int(item["row"])
            c = int(item["col"])
            d = int(item.get("direction", 0)) % 4
            if cid in ("trap_012_mine", "trap_018_bomb"):
                hints.append(
                    make_stage_card_hint(
                        cid,
                        r,
                        c,
                        token_name=str(item.get("token_name") or ""),
                    )
                )
                continue
            sk = item.get("skill_slot")
            lo = self._resolve_loadout_spec(f"{cid}#S{int(sk)}" if sk is not None else cid)
            if bool(item.get("is_token", False)):
                raw_base = item.get("base_range_cells") or ()
                raw_skill = item.get("skill_range_cells") or ()
                base_cells = tuple((int(pt[0]), int(pt[1])) for pt in raw_base if len(pt) >= 2) or ((r, c),)
                skill_cells = tuple((int(pt[0]), int(pt[1])) for pt in raw_skill if len(pt) >= 2) or base_cells
                raw_orc = item.get("owner_rc")
                owner_rc = (
                    (int(raw_orc[0]), int(raw_orc[1]))
                    if isinstance(raw_orc, (list, tuple)) and len(raw_orc) >= 2
                    else None
                )
                hints.append(
                    TilePlacementHint(
                        row=r,
                        col=c,
                        direction=d,
                        loadout=lo,
                        role_tag=str(item.get("role_tag") or "소환수"),
                        reason=str(item.get("reason") or "소환물/장치 배치"),
                        base_range_cells=base_cells,
                        skill_range_cells=skill_cells,
                        is_token=True,
                        token_name=str(item.get("token_name") or ""),
                        token_index=int(item.get("token_index") or 1),
                        token_total=int(item.get("token_total") or 1),
                        uses_deploy_limit=bool(item.get("uses_deploy_limit", False)),
                        owner_rc=owner_rc,
                        pre_deployed=bool(item.get("pre_deployed", False)),
                    )
                )
            else:
                hint = create_manual_placement_hint(stage, lo, r, c, d)
                if bool(item.get("pre_deployed", False)):
                    hint = _dc_replace(hint, pre_deployed=True)
                hints.append(hint)
        return hints

    @staticmethod
    def _parse_rc_str_map(raw: Any) -> dict[tuple[int, int], str]:
        out: dict[tuple[int, int], str] = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                parts = str(k).split(",")
                if len(parts) == 2 and str(v).strip():
                    try:
                        out[(int(parts[0]), int(parts[1]))] = str(v).strip()
                    except ValueError:
                        pass
        return out

    @staticmethod
    def _parse_rc_set(raw: Any) -> set[tuple[int, int]]:
        out: set[tuple[int, int]] = set()
        if isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, str):
                    parts = item.split(",")
                    if len(parts) == 2:
                        try:
                            out.add((int(parts[0]), int(parts[1])))
                        except ValueError:
                            pass
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    try:
                        out.add((int(item[0]), int(item[1])))
                    except (TypeError, ValueError):
                        pass
        return out

    @staticmethod
    def _serialize_mine_timings(raw: dict[tuple[int, int], Any]) -> dict[str, list[float | int]]:
        out: dict[str, list[float | int]] = {}
        for (r, c), v in raw.items():
            if isinstance(v, (tuple, list)) and len(v) >= 2:
                out[f"{r},{c}"] = [round(float(v[0]), 1), max(0, int(v[1]))]
            else:
                out[f"{r},{c}"] = [round(float(v), 1), 0]
        return out

    def run_battle_simulation(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        raw_pl = payload.get("placements") or []
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage, _ = self._load_stage_with_is_context(
            stage_query,
            grade=int(payload.get("roguelike_grade") or 0),
            relic_ids=payload.get("roguelike_relic_ids") or (),
            ingots=int(payload.get("roguelike_ingots") or 0),
        )
        hints = self._build_hints_from_payload(stage, raw_pl)
        roster = self._roster_store.load()
        raw_unit_specs = payload.get("unit_specs")
        if isinstance(raw_unit_specs, dict) and raw_unit_specs:
            roster = roster.model_copy(deep=True)
            for cid, sp in raw_unit_specs.items():
                if not isinstance(sp, dict) or not str(cid).strip():
                    continue
                prev = roster.entries.get(cid)
                ph = max(0, min(2, int(sp.get("phase", prev.phase if prev else 2))))
                lv = max(1, min(90, int(sp.get("level", prev.level if prev else 60))))
                fav = max(0, min(100, int(sp.get("favor_percent", prev.favor_percent if prev else 100))))
                roster.entries[cid] = RosterEntry(
                    char_id=str(cid),
                    owned=True,
                    phase=ph,
                    level=lv,
                    favor_percent=fav,
                    skill_level=prev.skill_level if prev is not None else None,
                    potential_rank=prev.potential_rank if prev is not None else 0,
                    equip_id=(prev.equip_id if (prev is not None and ph >= 2) else ""),
                    equip_level=(prev.equip_level if (prev is not None and ph >= 2) else 0),
                    skill_slot_override=prev.skill_slot_override if prev is not None else None,
                )
        challenge = bool(payload.get("challenge_mode", False))
        respect_order = bool(payload.get("respect_input_order", False))
        skill_timings = self._parse_rc_str_map(payload.get("skill_timings"))
        retreat_policies = self._parse_rc_str_map(payload.get("retreat_policies"))
        raw_redep = payload.get("redeploy_specs") or {}
        raw_mine_t = payload.get("mine_timings") or {}
        redeploy_specs: dict[tuple[int, int], dict[str, Any]] = {}
        if isinstance(raw_redep, dict):
            for k, v in raw_redep.items():
                parts = str(k).split(",")
                if len(parts) == 2 and isinstance(v, dict):
                    try:
                        redeploy_specs[(int(parts[0]), int(parts[1]))] = dict(v)
                    except ValueError:
                        pass
        mine_timings: dict[tuple[int, int], tuple[float, int]] = {}
        if isinstance(raw_mine_t, dict):
            for k, v in raw_mine_t.items():
                parts = str(k).split(",")
                if len(parts) == 2:
                    try:
                        if isinstance(v, (list, tuple)) and len(v) >= 2:
                            mine_timings[(int(parts[0]), int(parts[1]))] = (
                                max(0.0, float(v[0])),
                                max(0, int(v[1])),
                            )
                        else:
                            mine_timings[(int(parts[0]), int(parts[1]))] = (max(0.0, float(v)), 0)
                    except (TypeError, ValueError):
                        pass
        raw_dt = payload.get("dt")
        sim_dt = 0.20
        if raw_dt is not None:
            try:
                sim_dt = max(1.0 / 30.0, min(0.50, float(raw_dt)))
            except (TypeError, ValueError):
                sim_dt = 0.20
        raw_snap = payload.get("snapshot_interval")
        snap_interval = 0.25
        if raw_snap is not None:
            try:
                snap_interval = max(0.05, min(2.0, float(raw_snap)))
            except (TypeError, ValueError):
                snap_interval = 0.25
        raw_native = payload.get("use_native")
        use_native = None if raw_native is None else bool(raw_native)
        res = simulate_stage_battle(
            stage,
            hints,
            stage_repo=self._stage_repo,
            roster=roster,
            challenge_mode=challenge,
            respect_input_order=respect_order,
            skill_timings=skill_timings or None,
            retreat_policies=retreat_policies or None,
            redeploy_specs=redeploy_specs or None,
            mine_timings=mine_timings or None,
            dt=sim_dt,
            snapshot_interval=snap_interval,
            use_native=use_native,
        )
        return _serialize_sim_result(res)

    def optimize_battle_placements(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        raw_pl = payload.get("placements") or []
        if not stage_query or not raw_pl:
            raise ValueError("stage_id와 placements가 필요합니다.")
        stage, _ = self._load_stage_with_is_context(
            stage_query,
            grade=int(payload.get("roguelike_grade") or 0),
            relic_ids=payload.get("roguelike_relic_ids") or (),
            ingots=int(payload.get("roguelike_ingots") or 0),
        )
        hints = self._build_hints_from_payload(stage, raw_pl)
        roster = self._roster_store.load()
        max_evals = max(6, min(48, int(payload.get("max_evals") or 24)))
        retreat_policies = self._parse_rc_str_map(payload.get("retreat_policies"))
        skill_timings = self._parse_rc_str_map(payload.get("skill_timings"))
        locked_rcs = self._parse_rc_set(payload.get("locked_rcs"))
        use_pt = bool(payload.get("use_placement_transformer", True))
        opt = optimize_placements_with_simulator(
            stage,
            hints,
            stage_repo=self._stage_repo,
            roster=roster,
            retreat_policies=retreat_policies or None,
            skill_timings=skill_timings or None,
            max_evals=max_evals,
            locked_rcs=locked_rcs or None,
            placement_model=self.advisor.placement_model_manager,
            use_placement_transformer=use_pt,
        )
        return {
            "improved": opt.improved,
            "initial_stars": opt.initial_stars,
            "final_stars": opt.final_stars,
            "initial_leaks": opt.initial_leaks,
            "final_leaks": opt.final_leaks,
            "initial_duration_sec": round(float(opt.initial_duration_sec), 2),
            "final_duration_sec": round(float(opt.final_duration_sec), 2),
            "speed_bonus": round(float(opt.speed_bonus), 2),
            "total_score": round(float(opt.total_score), 2),
            "clear_variants_found": int(opt.clear_variants_found),
            "evals_used": opt.evals_used,
            "summary_kr": opt.summary_kr,
            "retreat_policies": {f"{r},{c}": v for (r, c), v in (opt.retreat_policies or {}).items()},
            "skill_timings": {f"{r},{c}": v for (r, c), v in (opt.skill_timings or {}).items()},
            "redeploy_targets": {
                f"{r},{c}": _serialize_placement_hint(h)
                for (r, c), h in (opt.redeploy_targets or {}).items()
            },
            "placements": [_serialize_placement_hint(p) for p in opt.placements],
            "sim": _serialize_sim_result(opt.sim_result),
        }

    def evolve_battle_placements(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        raw_sq = payload.get("squad") or []
        raw_pl = payload.get("placements") or []
        if not raw_sq and not raw_pl:
            raise ValueError("진화 탐색할 편성(squad) 또는 배치(placements)가 필요합니다.")

        stage, _ = self._load_stage_with_is_context(
            stage_query,
            grade=int(payload.get("roguelike_grade") or 0),
            relic_ids=payload.get("roguelike_relic_ids") or (),
            ingots=int(payload.get("roguelike_ingots") or 0),
        )
        loadouts: list[OperatorLoadout] = []
        seen_cids: set[str] = set()
        for item in raw_sq:
            if isinstance(item, str):
                lo = self._resolve_loadout_spec(item)
            else:
                cid = str(item.get("char_id") or item.get("name") or "").strip()
                if not cid:
                    continue
                sk = item.get("skill_slot")
                lo = self._resolve_loadout_spec(f"{cid}#S{int(sk)}" if sk is not None else cid)
            if lo.operator.char_id not in seen_cids:
                seen_cids.add(lo.operator.char_id)
                loadouts.append(lo)

        seed_hints = self._build_hints_from_payload(stage, raw_pl) if raw_pl else None
        if not loadouts and seed_hints:
            for h in seed_hints:
                if not h.is_token and h.loadout.operator.char_id not in seen_cids:
                    seen_cids.add(h.loadout.operator.char_id)
                    loadouts.append(h.loadout)
        if not loadouts:
            raise ValueError("유효한 오퍼레이터 편성이 없습니다.")

        roster = self._roster_store.load()
        evo_mode = str(payload.get("evolution_mode") or "placement").strip().lower()
        if evo_mode not in ("placement", "squad", "spec"):
            evo_mode = "placement"
        pop_size = max(10, min(1000, int(payload.get("population_size") or 100)))
        elite_cnt = max(2, min(pop_size, int(payload.get("elite_count") or max(10, pop_size // 10))))
        offspring = max(1, min(20, int(payload.get("offspring_per_elite") or 9)))
        max_gens = max(1, min(80, int(payload.get("max_generations") or 20)))
        maximize_clears = bool(payload.get("maximize_clears", True))
        target_clear_ratio = max(0.10, min(1.0, float(payload.get("target_clear_ratio") or 0.70)))
        plateau_patience = max(1, min(12, int(payload.get("plateau_patience") or 4)))
        polish_gens = max(0, min(3, int(payload.get("polish_generations_after_3star", 0))))
        seed = int(payload.get("seed") or 42)
        challenge = bool(payload.get("challenge_mode", False))
        locked_rcs = self._parse_rc_set(payload.get("locked_rcs"))
        req_cids = [str(x).strip() for x in (payload.get("required_char_ids") or ()) if str(x).strip()]
        spec_dir = str(payload.get("spec_optimize_direction") or "minimize").strip().lower()
        raw_eval_dt = payload.get("eval_dt")
        eval_dt = 0.25
        if raw_eval_dt is not None:
            try:
                eval_dt = max(1.0 / 30.0, min(0.50, float(raw_eval_dt)))
            except (TypeError, ValueError):
                eval_dt = 0.25
        use_native = bool(payload.get("use_native", True))

        cand_loadouts: list[OperatorLoadout] | None = None
        if evo_mode == "squad":
            pool_cap = max(12, min(120, int(payload.get("candidate_pool_size") or 48)))
            eng = self.loadout_engine
            # Pick best loadout per operator across all 8 professions (honoring user's owned roster if restricted)
            best_by_cid: dict[str, OperatorLoadout] = {}
            for lo_c in eng.bundle.loadouts:
                op_c = lo_c.operator
                if roster.restrict_to_owned and not roster.is_available(op_c.char_id):
                    continue
                prev_lo = best_by_cid.get(op_c.char_id)
                if prev_lo is None or lo_c.skill_slot > prev_lo.skill_slot:
                    best_by_cid[op_c.char_id] = lo_c
            by_prof: dict[str, list[OperatorLoadout]] = {}
            for lo_c in best_by_cid.values():
                by_prof.setdefault(lo_c.operator.profession, []).append(lo_c)
            for p_list in by_prof.values():
                p_list.sort(
                    key=lambda x: (
                        x.operator.rarity,
                        float(x.operator.kit.peak_skill_dps) + float(x.operator.effective_atk),
                    ),
                    reverse=True,
                )
            picked: list[OperatorLoadout] = list(loadouts)
            picked_lids = {x.loadout_id for x in picked}
            # Round-robin across professions so every tactical role is well represented
            prof_order = ("WARRIOR", "SNIPER", "CASTER", "TANK", "MEDIC", "PIONEER", "SUPPORT", "SPECIAL")
            idx_by_p = {p: 0 for p in prof_order}
            while len(picked) < pool_cap:
                added_any = False
                for p in prof_order:
                    pl = by_prof.get(p) or []
                    while idx_by_p[p] < len(pl):
                        cand = pl[idx_by_p[p]]
                        idx_by_p[p] += 1
                        if cand.loadout_id not in picked_lids:
                            picked.append(cand)
                            picked_lids.add(cand.loadout_id)
                            added_any = True
                            break
                    if len(picked) >= pool_cap:
                        break
                if not added_any:
                    break
            cand_loadouts = picked

        raw_robust_dts = payload.get("robust_dts")
        robust_dts_opt: tuple[float, ...] | None = None
        if isinstance(raw_robust_dts, list) and raw_robust_dts:
            parsed_dts = [
                max(1.0 / 60.0, min(0.50, float(x)))
                for x in raw_robust_dts[:4]
                if isinstance(x, (int, float)) and float(x) > 0.0
            ]
            if parsed_dts:
                robust_dts_opt = tuple(parsed_dts)

        evo = evolve_placements_with_simulator(
            stage,
            loadouts,
            stage_repo=self._stage_repo,
            roster=roster,
            population_size=pop_size,
            elite_count=elite_cnt,
            offspring_per_elite=offspring,
            max_generations=max_gens,
            maximize_clears=maximize_clears,
            target_clear_ratio=target_clear_ratio,
            plateau_patience=plateau_patience,
            stop_on_clean_3star=(not maximize_clears),
            polish_generations_after_3star=polish_gens,
            seed=seed,
            challenge_mode=challenge,
            seed_placements=seed_hints,
            locked_rcs=locked_rcs or None,
            eval_dt=eval_dt,
            robust_dts=robust_dts_opt,
            use_native=use_native,
            evolution_mode=evo_mode,
            candidate_loadouts=cand_loadouts,
            required_char_ids=req_cids or None,
            spec_optimize_direction=spec_dir,
        )
        diff = evo.difficulty
        return {
            "evolution_mode": evo.evolution_mode,
            "robust_dts": [round(float(d), 4) for d in evo.robust_dts],
            "generations_run": evo.generations_run,
            "total_evals": evo.total_evals,
            "cache_hits": evo.cache_hits,
            "elapsed_sec": evo.elapsed_sec,
            "population_size": evo.population_size,
            "elite_count": evo.elite_count,
            "offspring_per_elite": evo.offspring_per_elite,
            "stop_reason": evo.stop_reason,
            "summary_kr": evo.summary_kr,
            "difficulty": (
                {
                    "difficulty_score": diff.difficulty_score,
                    "grade": diff.grade,
                    "label_kr": diff.label_kr,
                    "threshold_count": diff.threshold_count,
                    "threshold_ratio": diff.threshold_ratio,
                    "threshold_reached": diff.threshold_reached,
                    "threshold_gen": diff.threshold_gen,
                    "first_clear_gen": diff.first_clear_gen,
                    "first_3star_gen": diff.first_3star_gen,
                    "gen0_cleared_count": diff.gen0_cleared_count,
                    "gen0_3star_count": diff.gen0_3star_count,
                    "max_concurrent_cleared": diff.max_concurrent_cleared,
                    "max_concurrent_3star": diff.max_concurrent_3star,
                    "peak_unique_cleared": diff.peak_unique_cleared,
                    "peak_unique_3star": diff.peak_unique_3star,
                    "peak_3star_ratio": diff.peak_3star_ratio,
                    "peak_cleared_ratio": diff.peak_cleared_ratio,
                    "stop_reason": diff.stop_reason,
                    "explanation_kr": diff.explanation_kr,
                }
                if diff is not None
                else None
            ),
            "skill_timings": {f"{r},{c}": v for (r, c), v in evo.skill_timings.items()},
            "retreat_policies": {f"{r},{c}": v for (r, c), v in evo.retreat_policies.items()},
            "redeploy_specs": {f"{r},{c}": v for (r, c), v in evo.redeploy_specs.items()},
            "mine_timings": self._serialize_mine_timings(evo.mine_timings),
            "unit_specs": evo.unit_specs,
            "spec_footprint": round(float(evo.spec_footprint), 4),
            "sim_dt": evo.sim_dt,
            "discovered_clears": [
                {
                    "rank": dc.rank,
                    "discovered_gen": dc.discovered_gen,
                    "sim_dt": dc.sim_dt,
                    "skill_timings": {f"{r},{c}": v for (r, c), v in dc.skill_timings.items()},
                    "retreat_policies": {f"{r},{c}": v for (r, c), v in dc.retreat_policies.items()},
                    "redeploy_specs": {f"{r},{c}": v for (r, c), v in dc.redeploy_specs.items()},
                    "mine_timings": self._serialize_mine_timings(dc.mine_timings),
                    "unit_specs": dc.unit_specs,
                    "spec_footprint": round(float(dc.spec_footprint), 4),
                    "placements": [_serialize_placement_hint(p) for p in dc.placements],
                    "sim": _serialize_sim_result(dc.sim_result),
                }
                for dc in evo.discovered_clears
            ],
            "history": [
                {
                    "generation": g.generation,
                    "population_size": g.population_size,
                    "evals_run": g.evals_run,
                    "cache_hits": g.cache_hits,
                    "elapsed_sec": g.elapsed_sec,
                    "best_cleared": g.best_cleared,
                    "best_stars": g.best_stars,
                    "best_kills": g.best_kills,
                    "total_enemies": g.total_enemies,
                    "best_leaks": g.best_leaks,
                    "best_deaths": g.best_deaths,
                    "best_duration_sec": g.best_duration_sec,
                    "best_score": g.best_score,
                    "top_elites_avg_kills": g.top_elites_avg_kills,
                    "cleared_count": g.cleared_count,
                    "three_star_count": g.three_star_count,
                    "unique_cleared_count": g.unique_cleared_count,
                    "unique_3star_count": g.unique_3star_count,
                }
                for g in evo.history
            ],
            "placements": [_serialize_placement_hint(p) for p in evo.placements],
            "sim": _serialize_sim_result(evo.sim_result),
        }

    # ------------------------------------------------------------------ 4. Synergy, Active Learning, Records, Models, Copilot
    def suggest_next_operators(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        seeds_raw = payload.get("seeds") or []
        top_k = max(1, min(30, int(payload.get("top_k") or 10)))

        seed_loadouts = [self._resolve_loadout_spec(str(r)) for r in seeds_raw if str(r).strip()]
        roster = self._roster_store.load()
        suggestions = self.synergy_mgr.suggest_next_operators(
            stage,
            seed_loadouts,
            codebook=self.codebook,
            roster=roster,
            top_k=top_k,
        )
        return {
            "stage_id": stage.stage_id,
            "stage_code": stage.code,
            "stage_name": stage.name,
            "seeds": [
                {
                    "loadout_id": lo.loadout_id,
                    "char_id": lo.operator.char_id,
                    "name": lo.operator.name,
                    "skill_slot": lo.skill_slot,
                    "rarity": lo.operator.rarity,
                    "profession": lo.operator.profession,
                }
                for lo in seed_loadouts
            ],
            "suggestions": [
                {
                    "loadout_id": s.loadout.loadout_id,
                    "char_id": s.loadout.operator.char_id,
                    "name": s.loadout.operator.name,
                    "rarity": s.loadout.operator.rarity,
                    "profession": s.loadout.operator.profession,
                    "sub_profession_name": s.loadout.operator.sub_profession_name,
                    "nation_id": s.loadout.operator.nation_id,
                    "group_id": s.loadout.operator.group_id,
                    "skill_slot": s.loadout.skill_slot,
                    "skill_name": s.loadout.skill.name if s.loadout.skill is not None else "기본",
                    "phase": s.phase,
                    "level": s.level,
                    "total_score": s.total_score,
                    "probability": s.probability,
                    "stage_gap_score": s.stage_gap_score,
                    "talent_synergy_score": s.talent_synergy_score,
                    "spatial_synergy_score": s.spatial_synergy_score,
                    "pattern_placement_score": s.pattern_placement_score,
                    "recommended_motif_name": s.recommended_motif_name,
                    "neural_residual": s.neural_residual,
                    "synergy_reasons": list(s.synergy_reasons),
                    "best_partner_name": s.best_partner_name,
                    "avatar_url": (
                        f"/api/avatar/{s.loadout.operator.char_id}"
                        if self._has_avatar(s.loadout.operator.char_id)
                        else None
                    ),
                }
                for s in suggestions
            ],
        }

    def train_synergy_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        epochs = max(1, min(120, int(payload.get("epochs") or 20)))
        records, _ = self._record_store.load_for_training()
        lookup = build_stage_lookup(records, self._stage_repo)
        summary = self.synergy_mgr.train_from_records(
            records, lookup, codebook=self.codebook, epochs=epochs, save=True
        )
        return {
            "ok": True,
            "epochs": summary.epochs,
            "records_used": summary.records_used,
            "masked_samples": summary.masked_samples,
            "final_loss": summary.final_loss,
            "top5_recall": summary.top5_recall,
            "mrr": summary.mrr,
        }

    def _serialize_virtual_match(self, match: Any) -> dict[str, Any]:
        return {
            "is_combo": bool(match.is_combo),
            "coverage": float(match.coverage),
            "score": float(match.score),
            "total_dp_cost": int(match.total_dp_cost),
            "reproduced_axes_kr": list(match.reproduced_axes_kr),
            "gap_axes_kr": list(match.gap_axes_kr),
            "operators": [
                {
                    "loadout_id": lo.loadout_id,
                    "char_id": lo.operator.char_id,
                    "name": lo.operator.name,
                    "rarity": lo.operator.rarity,
                    "profession": lo.operator.profession,
                    "skill_slot": lo.skill_slot,
                    "skill_name": lo.skill.name if lo.skill is not None else "기본",
                    "dp_cost": int(lo.operator.cost),
                    "avatar_url": (
                        f"/api/avatar/{lo.operator.char_id}"
                        if self._has_avatar(lo.operator.char_id)
                        else None
                    ),
                }
                for lo in match.loadouts
            ],
        }

    def recommend_virtual_operators(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        top_single = max(1, min(10, int(payload.get("top_single") or 3)))
        top_pair = max(0, min(6, int(payload.get("top_pair") if payload.get("top_pair") is not None else 2)))
        squad_size = max(2, min(12, int(payload.get("squad_size") or 6)))
        pool_size = max(squad_size, min(48, int(payload.get("pool_size") or 24)))
        slot_penalty = float(payload.get("slot_penalty") if payload.get("slot_penalty") is not None else 0.08)

        roster = self._roster_store.load()
        rec = self.virtual_op_mgr.recommend_for_stage(
            stage,
            codebook=self.codebook,
            roster=roster,
            top_single=top_single,
            top_pair=top_pair,
            slot_penalty=slot_penalty,
        )
        seed_sq, cand_pool = self.virtual_op_mgr.build_evolution_seed_and_pool(
            rec, squad_size=squad_size, pool_size=pool_size
        )
        return {
            "stage_id": stage.stage_id,
            "stage_code": stage.code,
            "stage_name": stage.name,
            "trained_records": self.virtual_op_mgr.trained_records,
            "slots": [
                {
                    "slot_idx": sl.slot_idx,
                    "active_prob": sl.active_prob,
                    "role_summary_kr": sl.role_summary_kr,
                    "top_requirements_kr": list(sl.top_requirements_kr),
                    "best_singles": [self._serialize_virtual_match(m) for m in sl.best_singles],
                    "best_pairs": [self._serialize_virtual_match(m) for m in sl.best_pairs],
                }
                for sl in rec.slots
            ],
            "seed_squad": [
                {
                    "loadout_id": lo.loadout_id,
                    "char_id": lo.operator.char_id,
                    "name": lo.operator.name,
                    "skill_slot": lo.skill_slot,
                }
                for lo in seed_sq
            ],
            "candidate_pool": [
                {
                    "loadout_id": lo.loadout_id,
                    "char_id": lo.operator.char_id,
                    "name": lo.operator.name,
                    "skill_slot": lo.skill_slot,
                }
                for lo in cand_pool
            ],
        }

    def analyze_battle_placement_slack(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        lvl = self._stage_repo.load_level_json_for_stage(stage.stage_id)
        roster = self._roster_store.load()

        raw_pl = payload.get("placements") or []
        if not raw_pl:
            raise ValueError("placements 목록이 필요합니다.")
        from src.ml.active_learner import create_manual_placement_hint

        hints = []
        for item in raw_pl:
            cid = str(item.get("char_id") or "").strip()
            slot = int(item.get("skill_slot") or 1)
            lo = self._resolve_loadout_spec(f"{cid}#S{slot}")
            hints.append(
                create_manual_placement_hint(
                    stage,
                    lo,
                    row=int(item["row"]),
                    col=int(item["col"]),
                    direction=int(item.get("direction", 0)),
                    roster=roster,
                )
            )

        rep = analyze_placement_slack(
            stage,
            hints,
            level_json=lvl,
            stage_repo=self._stage_repo,
            roster=roster,
            dt=float(payload.get("dt") or 0.20),
            max_local_tiles=max(1, min(16, int(payload.get("max_local_tiles") or 8))),
            max_global_tiles=max(1, min(16, int(payload.get("max_global_tiles") or 8))),
            check_essential=bool(payload.get("check_essential", True)),
        )
        return {
            "stage_id": rep.stage_id,
            "stage_code": rep.stage_code,
            "baseline_cleared": rep.baseline_cleared,
            "baseline_stars": rep.baseline_stars,
            "squad_mean_slack": rep.squad_mean_slack,
            "squad_min_slack": rep.squad_min_slack,
            "pinpoint_count": rep.pinpoint_count,
            "free_count": rep.free_count,
            "total_evals": rep.total_evals,
            "elapsed_sec": rep.elapsed_sec,
            "summary_kr": rep.summary_kr,
            "operators": [
                {
                    "char_id": o.char_id,
                    "loadout_id": o.loadout_id,
                    "name": o.name,
                    "skill_slot": o.skill_slot,
                    "row": o.row,
                    "col": o.col,
                    "direction": o.direction,
                    "dir_slack": o.dir_slack,
                    "local_pos_slack": o.local_pos_slack,
                    "global_pos_slack": o.global_pos_slack,
                    "overall_slack": o.overall_slack,
                    "star3_slack": o.star3_slack,
                    "essential": o.essential,
                    "grade": o.grade,
                    "grade_kr": o.grade_kr,
                    "tested_perturbations": o.tested_perturbations,
                    "alt_clear_tiles": [[r, c, d] for r, c, d in o.alt_clear_tiles],
                }
                for o in rep.operators
            ],
        }

    def evolve_virtual_op_squad(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_query = str(payload.get("stage_id") or payload.get("stage") or "").strip()
        if not stage_query:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_query)
        lvl = self._stage_repo.load_level_json_for_stage(stage.stage_id)
        roster = self._roster_store.load()

        squad_size = max(2, min(12, int(payload.get("squad_size") or 6)))
        pool_size = max(squad_size, min(48, int(payload.get("pool_size") or 24)))
        pop_size = max(12, min(120, int(payload.get("population_size") or 48)))
        elite_cnt = max(2, min(pop_size // 2, int(payload.get("elite_count") or 8)))
        offspring = max(1, min(12, int(payload.get("offspring_per_elite") or 5)))
        max_gens = max(1, min(20, int(payload.get("max_generations") or 6)))
        seed = int(payload.get("seed") or 42)

        rec, evo = self.virtual_op_mgr.evolve_squad_for_stage(
            stage,
            codebook=self.codebook,
            level_json=lvl,
            stage_repo=self._stage_repo,
            roster=roster,
            squad_size=squad_size,
            pool_size=pool_size,
            population_size=pop_size,
            elite_count=elite_cnt,
            offspring_per_elite=offspring,
            max_generations=max_gens,
            maximize_clears=bool(payload.get("maximize_clears", False)),
            seed=seed,
        )
        sim = evo.sim_result
        return {
            "stage_id": stage.stage_id,
            "stage_code": stage.code,
            "stage_name": stage.name,
            "evolution_mode": evo.evolution_mode,
            "generations_run": evo.generations_run,
            "total_evals": evo.total_evals,
            "elapsed_sec": round(float(evo.elapsed_sec), 3),
            "cleared": bool(sim.cleared),
            "stars": int(sim.stars if sim.cleared else 0),
            "enemies_killed": int(sim.enemies_killed),
            "total_enemies": int(sim.total_enemies),
            "best_score": round(float(evo.history[-1].best_score if evo.history else 0.0), 2),
            "winning_squad": [
                {
                    "loadout_id": h.loadout.loadout_id,
                    "char_id": h.loadout.operator.char_id,
                    "name": h.loadout.operator.name,
                    "skill_slot": h.loadout.skill_slot,
                    "row": int(h.row),
                    "col": int(h.col),
                    "direction": int(h.direction),
                }
                for h in evo.placements
                if not h.is_token
            ],
            "slots": [
                {
                    "slot_idx": sl.slot_idx,
                    "active_prob": sl.active_prob,
                    "role_summary_kr": sl.role_summary_kr,
                    "top_requirements_kr": list(sl.top_requirements_kr),
                }
                for sl in rec.slots
            ],
        }

    def train_virtual_op_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        epochs = max(1, min(120, int(payload.get("epochs") or 18)))
        records, _ = self._record_store.load_for_training()
        lookup = build_stage_lookup(records, self._stage_repo)
        summary = self.virtual_op_mgr.train_from_records(
            records, lookup, codebook=self.codebook, epochs=epochs, save=True
        )
        return {
            "ok": True,
            "epochs": summary.epochs,
            "records_used": summary.records_used,
            "final_loss": summary.final_loss,
            "mean_matched_cosine": summary.mean_matched_cosine,
            "model_path": summary.model_path,
        }

    def train_simplex_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        epochs = max(5, min(200, int(payload.get("epochs") or 30)))
        batch_size = max(16, min(1024, int(payload.get("batch_size") or 256)))
        cached_only = bool(payload.get("cached_only", True))
        records, weights = self._record_store.load_for_training()
        lookup = build_stage_lookup(records, self._stage_repo, cached_only=cached_only)
        summary = self.advisor.model_manager.train_from_records(
            records,
            lookup,
            self.advisor.loadout_by_id,
            epochs=epochs,
            batch_size=batch_size,
            contributor_weights=weights,
        )
        if summary.real_record_count > 0:
            self.advisor.model_manager.save()
        return {
            "ok": True,
            "epochs": summary.epochs,
            "real_record_count": summary.real_record_count,
            "clear_count": summary.clear_count,
            "fail_count": summary.fail_count,
            "final_loss": round(float(summary.final_loss), 4),
            "real_accuracy": round(float(summary.real_accuracy), 4),
        }

    def reset_simplex_model(self) -> dict[str, Any]:
        self.advisor.model_manager.reset_to_physics_prior()
        return {"ok": True}

    def get_scoreboard(self) -> dict[str, Any]:
        sb_path = self.artifacts_dir / "scoreboard.json"
        if not sb_path.exists():
            return {"exists": False, "report": None}
        return {"exists": True, "report": json.loads(sb_path.read_text(encoding="utf-8"))}

    def run_scoreboard_eval(self, payload: dict[str, Any]) -> dict[str, Any]:
        from src.ml.evaluation import (
            BaseRateModel,
            PopularityRanker,
            SimplexOutcomeModel,
            StageRecommenderRanker,
            report_to_jsonable,
            run_scoreboard,
        )

        k = max(1, min(30, int(payload.get("k") or 10)))
        epochs = max(5, min(80, int(payload.get("epochs") or 10)))
        max_stages = max(0, min(200, int(payload.get("max_stages") or 40)))
        cached_only = bool(payload.get("cached_only", True))

        records, weights = self._record_store.load_for_training()
        if cached_only:
            records = [
                r
                for r in records
                if self._stage_repo.is_stage_cached(r.stage_id)
                or self._stage_repo.is_stage_cached(r.stage_code)
            ]
        if max_stages > 0:
            by_st: dict[str, list[ClearRecord]] = {}
            for r in records:
                by_st.setdefault(r.stage_id, []).append(r)
            ranked = sorted(
                by_st.keys(),
                key=lambda sid: (0 if any(not r.cleared for r in by_st[sid]) else 1, -len(by_st[sid]), sid),
            )
            kept = set(ranked[:max_stages])
            records = [r for r in records if r.stage_id in kept]

        report = run_scoreboard(
            records,
            [
                BaseRateModel(),
                SimplexOutcomeModel(
                    self.loadout_engine,
                    self._stage_repo,
                    epochs=epochs,
                    batch_size=256,
                    cached_only=cached_only,
                    contributor_weights=weights,
                ),
            ],
            [PopularityRanker(), StageRecommenderRanker(self.loadout_engine, self._stage_repo)],
            k=k,
        )
        data = report_to_jsonable(report)
        sb_path = self.artifacts_dir / "scoreboard.json"
        sb_path.parent.mkdir(parents=True, exist_ok=True)
        sb_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "exists": True, "report": data}

    def get_active_learning_queries(self, *, stage_id: str = "", top_k: int = 5) -> dict[str, Any]:
        records, _ = self._record_store.load_for_training()
        roster = self._roster_store.load()
        cur_stage = self._stage_repo.load_stage(stage_id) if stage_id else None
        queries = self.advisor.generate_experiment_queries(
            records,
            roster=roster,
            current_stage=cur_stage,
            top_k=max(1, min(10, top_k)),
        )
        return {
            "items": [
                {
                    "query_id": q.query_id,
                    "stage_id": q.stage_id,
                    "stage_code": q.stage_code,
                    "stage_name": q.stage_name,
                    "probe_kind": q.probe_kind,
                    "reason_kr": q.reason_kr,
                    "info_gain": round(float(q.info_gain), 4),
                    "clear_prob": round(float(q.evaluation.clear_prob), 4),
                    "members": [
                        {
                            "loadout_id": m.loadout.loadout_id,
                            "char_id": m.loadout.operator.char_id,
                            "name": m.loadout.operator.name,
                            "skill_slot": m.loadout.skill_slot,
                            "rarity": m.loadout.operator.rarity,
                            "role_tag": m.role_tag,
                        }
                        for m in q.members
                    ],
                    "placements": [_serialize_placement_hint(p) for p in q.placements],
                }
                for q in queries
            ]
        }

    def list_records(
        self,
        *,
        limit: int = 60,
        offset: int = 0,
        stage: str = "",
        contributor: str = "",
    ) -> dict[str, Any]:
        recs = self._record_store.load_all()
        recs_sorted = sorted(recs, key=lambda r: r.created_at, reverse=True)
        stage_q = stage.strip().lower()
        contrib_q = contributor.strip().lower()
        filtered = recs_sorted
        if stage_q:
            filtered = [
                r
                for r in filtered
                if stage_q in r.stage_code.lower() or stage_q in r.stage_id.lower()
            ]
        if contrib_q:
            filtered = [r for r in filtered if r.contributor_id.lower() == contrib_q]

        eff_limit = max(1, min(limit, 200))
        eff_offset = max(0, offset)
        page_items = filtered[eff_offset : eff_offset + eff_limit]

        contributors = self._record_store.list_contributors()
        valid_ids = {lo.operator.char_id for lo in self.loadout_engine.bundle.loadouts}
        # Skip O(N^2) full-store audit when dataset is very large; audit full store for small datasets
        audits = (
            self._record_store.audit_records(valid_char_ids=valid_ids, include_excluded=True)
            if len(recs) <= 1000
            else {}
        )
        reg = self._record_store.load_trust_registry()
        return {
            "total": len(recs),
            "filtered_total": len(filtered),
            "offset": eff_offset,
            "limit": eff_limit,
            "import_batches": [
                {
                    "batch_id": b.batch_id,
                    "contributor_ids": list(b.contributor_ids),
                    "source_file": b.source_file,
                    "imported_count": b.imported_count,
                    "skipped_duplicates": b.skipped_duplicates,
                    "imported_at": b.imported_at,
                    "rolled_back": b.rolled_back,
                }
                for b in reversed(reg.import_batches[-20:])
            ],
            "contributors": [
                {
                    "contributor_id": c.contributor_id,
                    "display_name": c.display_name,
                    "status": c.status,
                    "trust_weight": c.trust_weight,
                    "record_count": c.total_records,
                    "clear_count": c.clear_count,
                    "fail_count": c.fail_count,
                    "suspect_label": c.suspect_label,
                }
                for c in contributors
            ],
            "items": [
                {
                    "record_id": r.record_id,
                    "stage_id": r.stage_id,
                    "stage_code": r.stage_code,
                    "cleared": r.cleared,
                    "stars": r.stars,
                    "challenge_mode": r.challenge_mode,
                    "fail_reason": r.fail_reason,
                    "source": r.source,
                    "contributor_id": r.contributor_id,
                    "created_at": r.created_at,
                    "notes": r.notes,
                    "squad": [
                        {
                            "char_id": m.char_id,
                            "skill_slot": m.skill_slot,
                            "phase": m.phase,
                            "level": m.level,
                        }
                        for m in r.squad
                    ],
                    "placement_count": len(r.placements),
                    "audit": (
                        {
                            "severity": audits[r.record_id].severity,
                            "badge": audits[r.record_id].badge,
                            "reasons": list(audits[r.record_id].reasons),
                        }
                        if r.record_id in audits
                        else {"severity": "ok", "badge": "정상", "reasons": []}
                    ),
                }
                for r in page_items
            ],
        }

    def export_records_bundle(self, payload: dict[str, Any]) -> dict[str, Any]:
        include_all = bool(payload.get("include_all_trusted", True))
        cid = str(payload.get("contributor_id") or "").strip() or None
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "bundle.json"
            bundle = self._record_store.export_bundle(
                out_p, contributor_id=cid, include_all_trusted=include_all
            )
            return {
                "ok": True,
                "record_count": len(bundle.records),
                "bundle": json.loads(out_p.read_text(encoding="utf-8")),
            }

    def import_records_bundle(self, payload: dict[str, Any]) -> dict[str, Any]:
        bundle_data = payload.get("bundle") if "bundle" in payload else payload
        if not isinstance(bundle_data, dict):
            raise ValueError("유효한 JSON 번들 객체가 필요합니다.")
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "bundle.json"
            in_p.write_text(json.dumps(bundle_data, ensure_ascii=False), encoding="utf-8")
            rep = self._record_store.import_bundle(in_p)
            return {
                "ok": True,
                "imported_count": rep.imported_count,
                "skipped_duplicates": rep.skipped_duplicates,
                "rejected_blocked": rep.rejected_blocked,
                "integrity_verified": rep.integrity_verified,
                "summary_kr": rep.summary_kr,
            }

    def add_clear_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_q = str(payload.get("stage_id") or payload.get("stage_code") or "").strip()
        if not stage_q:
            raise ValueError("stage_id가 필요합니다.")
        stage = self._stage_repo.load_stage(stage_q)
        raw_sq = payload.get("squad") or []
        if not raw_sq:
            raise ValueError("최소 1명 이상의 편성(squad)이 필요합니다.")
        roster = self._roster_store.load()
        members: list[ClearSquadMember] = []
        for item in raw_sq:
            if isinstance(item, str):
                lo = self._resolve_loadout_spec(item)
                sp = resolve_operator_spec(lo.operator, roster)
                members.append(
                    ClearSquadMember(
                        char_id=lo.operator.char_id,
                        skill_slot=lo.skill_slot,
                        phase=sp.phase,
                        level=sp.level,
                    )
                )
            else:
                members.append(
                    ClearSquadMember(
                        char_id=str(item["char_id"]),
                        skill_slot=int(item.get("skill_slot", 1)),
                        phase=int(item.get("phase", 2)),
                        level=int(item.get("level", 60)),
                    )
                )
        placements = [
            ClearPlacement(
                char_id=str(p["char_id"]),
                row=int(p["row"]),
                col=int(p["col"]),
                direction=int(p.get("direction", 0)) % 4,
                order=idx,
            )
            for idx, p in enumerate(payload.get("placements") or [])
        ]
        cleared = bool(payload.get("cleared", True))
        rec = ClearRecord(
            stage_id=stage.stage_id,
            stage_code=stage.code,
            squad=members,
            cleared=cleared,
            stars=int(payload.get("stars", 3 if cleared else 0)),
            challenge_mode=bool(payload.get("challenge_mode", False)),
            fail_reason=str(payload.get("fail_reason") or ""),
            notes=str(payload.get("notes") or ""),
            source=str(payload.get("source") or "web_ui"),
            placements=placements,
        )
        saved = self._record_store.add(rec)
        return {"ok": True, "record_id": saved.record_id}

    def delete_clear_record(self, record_id: str) -> dict[str, Any]:
        deleted = self._record_store.delete(record_id)
        return {"ok": deleted, "record_id": record_id}

    def update_clear_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        record_id = str(payload.get("record_id") or "").strip()
        if not record_id:
            raise ValueError("record_id가 필요합니다.")
        existing = self._record_store.get(record_id)
        if existing is None:
            raise LookupError(f"기록을 찾을 수 없습니다: {record_id}")
        cleared = bool(payload.get("cleared", existing.cleared))
        stars = int(payload.get("stars", existing.stars))
        stars = max(0, min(3, stars)) if cleared else 0
        updated = existing.model_copy(
            update={
                "cleared": cleared,
                "stars": stars,
                "challenge_mode": bool(payload.get("challenge_mode", existing.challenge_mode)),
                "fail_reason": str(payload.get("fail_reason", existing.fail_reason) or "") if not cleared else "",
                "notes": str(payload.get("notes", existing.notes) or ""),
            }
        )
        saved = self._record_store.update(record_id, updated)
        return {"ok": saved is not None, "record_id": record_id}

    def rollback_import_batch_api(self, payload: dict[str, Any]) -> dict[str, Any]:
        batch_id = str(payload.get("batch_id") or "").strip()
        if not batch_id:
            raise ValueError("batch_id가 필요합니다.")
        removed = self._record_store.rollback_import_batch(batch_id)
        return {"ok": True, "batch_id": batch_id, "removed_count": removed}

    def update_contributor_trust(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = str(payload.get("contributor_id") or "").strip()
        action = str(payload.get("action") or "").strip().lower()
        if not cid:
            raise ValueError("contributor_id가 필요합니다.")
        if action == "quarantine":
            ent = self._record_store.quarantine_contributor(cid, str(payload.get("reason") or "웹 UI 격리"))
            return {"ok": True, "contributor_id": ent.contributor_id, "status": ent.status}
        elif action == "restore":
            ent = self._record_store.restore_contributor(cid)
            return {"ok": True, "contributor_id": ent.contributor_id, "status": ent.status}
        elif action == "block":
            removed = self._record_store.block_and_purge_contributor(
                cid, purge_shard=True, reason=str(payload.get("reason") or "웹 UI 차단 및 삭제")
            )
            return {"ok": True, "contributor_id": cid, "status": "blocked", "removed_count": removed}
        else:
            raise ValueError("action은 quarantine, restore, block 중 하나여야 합니다.")

    def export_copilot_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        stage_q = str(payload.get("stage_id") or "").strip()
        stage = self._stage_repo.load_stage(stage_q)
        raw_sq = payload.get("squad") or []
        members = [
            ClearSquadMember(
                char_id=str(m["char_id"]),
                skill_slot=int(m.get("skill_slot", 1)),
                phase=int(m.get("phase", 2)),
                level=int(m.get("level", 90)),
            )
            for m in raw_sq
        ]
        placements = [
            ClearPlacement(
                char_id=str(p["char_id"]),
                row=int(p["row"]),
                col=int(p["col"]),
                direction=int(p.get("direction", 0)) % 4,
                order=idx,
            )
            for idx, p in enumerate(payload.get("placements") or [])
        ]
        return export_copilot(stage, members, placements, names=self.name_index)

    def import_copilot_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = payload.get("copilot") if "copilot" in payload else payload
        rec = parse_copilot(data, names=self.name_index, stage_repo=self._stage_repo)
        saved = self._record_store.add(rec)
        return {
            "ok": True,
            "record_id": saved.record_id,
            "stage_code": saved.stage_code,
            "squad_count": len(saved.squad),
            "placement_count": len(saved.placements),
        }

    # ------------------------------------------------------------------ 5. User Roster
    def get_roster(self) -> dict[str, Any]:
        r = self._roster_store.load()
        return {
            "restrict_to_owned": r.restrict_to_owned,
            "default_max_level": r.default_max_level,
            "owned_count": sum(1 for e in r.entries.values() if e.owned),
            "entries": {
                cid: {
                    "char_id": e.char_id,
                    "owned": e.owned,
                    "phase": e.phase,
                    "level": e.level,
                    "favor_percent": int(e.favor_percent),
                    "skill_level": e.skill_level,
                    "potential_rank": int(e.potential_rank),
                    "equip_id": str(e.equip_id or ""),
                    "equip_level": int(e.equip_level),
                    "skill_slot_override": e.skill_slot_override,
                }
                for cid, e in r.entries.items()
            },
        }

    def save_roster(self, payload: dict[str, Any]) -> dict[str, Any]:
        r = self._roster_store.load()
        if "restrict_to_owned" in payload:
            r.restrict_to_owned = bool(payload["restrict_to_owned"])
        if "default_max_level" in payload:
            r.default_max_level = bool(payload["default_max_level"])
        updates = payload.get("entries") or {}
        if isinstance(updates, dict):
            for cid, ent in updates.items():
                if not isinstance(ent, dict):
                    continue
                prev = r.entries.get(cid)
                raw_favor = ent.get("favor_percent", prev.favor_percent if prev is not None else 100)
                favor_pct = max(0, min(100, int(100 if raw_favor is None else raw_favor)))

                if "skill_level" in ent:
                    raw_sk = ent["skill_level"]
                    sk_lvl = (
                        None
                        if raw_sk is None or str(raw_sk).strip() == "" or int(raw_sk) <= 0
                        else max(1, min(10, int(raw_sk)))
                    )
                else:
                    sk_lvl = prev.skill_level if prev is not None else None

                raw_pot = ent.get("potential_rank", prev.potential_rank if prev is not None else 0)
                pot_rank = max(0, min(5, int(0 if raw_pot is None else raw_pot)))

                eq_id = str(
                    ent.get("equip_id", prev.equip_id if prev is not None else "") or ""
                ).strip()
                raw_eq_lv = ent.get("equip_level", prev.equip_level if prev is not None else 0)
                eq_lv = max(0, min(3, int(0 if raw_eq_lv is None else raw_eq_lv))) if eq_id else 0

                if "skill_slot_override" in ent:
                    raw_sso = ent["skill_slot_override"]
                    sso = (
                        None
                        if raw_sso is None or str(raw_sso).strip() == ""
                        else max(0, min(3, int(raw_sso)))
                    )
                else:
                    sso = prev.skill_slot_override if prev is not None else None

                r.entries[cid] = RosterEntry(
                    char_id=cid,
                    owned=bool(ent.get("owned", prev.owned if prev is not None else True)),
                    phase=max(0, min(2, int(ent.get("phase", prev.phase if prev is not None else 2)))),
                    level=max(1, min(90, int(ent.get("level", prev.level if prev is not None else 60)))),
                    favor_percent=favor_pct,
                    skill_level=sk_lvl,
                    potential_rank=pot_rank,
                    equip_id=eq_id,
                    equip_level=eq_lv,
                    skill_slot_override=sso,
                )
        self._roster_store.save(r)
        return self.get_roster()

    def _format_roster_scan_result(self, res: Any) -> dict[str, Any]:
        cur_roster = self._roster_store.load()
        return {
            "ok": True,
            "engine_used": res.engine_used,
            "image_count": res.image_count,
            "cards_detected": res.cards_detected,
            "warnings": list(res.warnings),
            "unmatched_texts": list(res.unmatched_texts[:40]),
            "items": [
                {
                    "char_id": it.char_id,
                    "name": it.name,
                    "rarity": it.rarity,
                    "profession": it.profession,
                    "phase": it.phase,
                    "level": it.level,
                    "confidence": round(float(it.confidence), 3),
                    "raw_name": it.raw_name,
                    "raw_level": it.raw_level,
                    "phase_uncertain": bool(it.phase_uncertain),
                    "warnings": list(it.warnings),
                    "already_owned": bool(
                        cur_roster.entries.get(it.char_id)
                        and cur_roster.entries[it.char_id].owned
                    ),
                }
                for it in res.items
            ],
        }

    def scan_roster_base64_images(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_imgs = payload.get("images") or []
        if not raw_imgs:
            raise ValueError("스캔할 이미지(images)가 필요합니다.")
        ops = self._all_operators_list()
        from src.vision.roster_scanner import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, scan_roster_media

        allowed_exts = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
        with tempfile.TemporaryDirectory() as td:
            paths: list[Path] = []
            for idx, item in enumerate(raw_imgs[:12]):
                data_url = str(item.get("data_url") or item.get("base64") or "")
                if not data_url:
                    continue
                b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
                raw_bytes = base64.b64decode(b64)
                orig_name = str(item.get("name") or "")
                orig_ext = Path(orig_name).suffix.lower()
                if orig_ext in allowed_exts:
                    ext = orig_ext
                elif "jpeg" in data_url[:40].lower() or "jpg" in data_url[:40].lower():
                    ext = ".jpg"
                elif "mp4" in data_url[:40].lower():
                    ext = ".mp4"
                elif "webm" in data_url[:40].lower():
                    ext = ".webm"
                else:
                    ext = ".png"
                fp = Path(td) / f"scan_{idx}{ext}"
                fp.write_bytes(raw_bytes)
                paths.append(fp)
            if not paths:
                raise ValueError("디코딩 가능한 미디어 파일이 없습니다.")
            res = scan_roster_media(paths, ops)
        return self._format_roster_scan_result(res)

    def scan_roster_raw_media(self, raw_bytes: bytes, *, filename: str = "upload.mp4") -> dict[str, Any]:
        """Scan a single raw uploaded image or scrolling roster video (MP4/MKV/AVI/MOV/WEBM)."""
        if not raw_bytes:
            raise ValueError("업로드된 미디어 파일이 비어 있습니다.")
        from src.vision.roster_scanner import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, scan_roster_media

        allowed_exts = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
        safe_name = Path(filename or "upload.mp4").name
        ext = Path(safe_name).suffix.lower()
        if ext not in allowed_exts:
            raise ValueError(
                f"지원하지 않는 파일 형식입니다: '{ext or safe_name}'. "
                f"지원 형식: {', '.join(sorted(allowed_exts))}"
            )
        ops = self._all_operators_list()
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / f"media_0{ext}"
            fp.write_bytes(raw_bytes)
            res = scan_roster_media([fp], ops)
        return self._format_roster_scan_result(res)

    def apply_scanned_roster_items(self, payload: dict[str, Any]) -> dict[str, Any]:
        from src.core.roster import ScannedRosterItem, apply_scanned_roster

        raw_items = payload.get("items") or []
        replace_owned = bool(payload.get("replace_owned", False))
        enable_restrict = bool(payload.get("enable_restrict", False))
        ops = self._all_operators_list()
        op_by_id = {o.char_id: o for o in ops}
        scanned: list[ScannedRosterItem] = []
        for it in raw_items:
            cid = str(it.get("char_id") or "").strip()
            op = op_by_id.get(cid)
            if op is None:
                continue
            scanned.append(
                ScannedRosterItem(
                    char_id=cid,
                    name=op.name,
                    rarity=op.rarity,
                    profession=op.profession,
                    phase=max(0, min(op.max_phase, int(it.get("phase", 2)))),
                    level=max(1, min(op.max_level, int(it.get("level", 60)))),
                    confidence=float(it.get("confidence", 1.0)),
                )
            )
        cur = self._roster_store.load()
        updated = apply_scanned_roster(
            cur,
            scanned,
            operators=ops,
            replace_owned=replace_owned,
            enable_restrict=enable_restrict,
        )
        self._roster_store.save(updated)
        return {"ok": True, "applied_count": len(scanned), "roster": self.get_roster()}

    def sync_operator_avatars(self) -> dict[str, Any]:
        summary = sync_unit_icons(
            include_allies=True,
            include_enemies=False,
            include_skills=False,
            avatar_dir=self.avatar_dir,
            workers=12,
            timeout_sec=6.0,
        )
        return {
            "ok": True,
            "total": int(summary.total),
            "downloaded": int(summary.downloaded),
            "skipped": int(summary.skipped),
            "failed": int(summary.failed),
        }

    def sync_portrait_index_api(self) -> dict[str, Any]:
        from src.vision.portrait_matcher import sync_portrait_index

        summary = sync_portrait_index(self._all_operators_list())
        return {
            "ok": True,
            "total_available": int(summary.total_available),
            "indexed_count": int(summary.indexed_count),
            "newly_downloaded": int(summary.newly_downloaded),
            "reused_count": int(summary.reused_count),
            "failed_count": int(summary.failed_count),
        }

    # ------------------------------------------------------------------ 6. Roguelike (IS2~6) Hub & Draft Copilot
    def list_roguelike_topics(self) -> dict[str, Any]:
        tbl = self._stage_repo.get_roguelike_table()
        if tbl is None:
            return {"topics": []}
        return {
            "topics": [
                {
                    "topic_id": t.topic_id,
                    "short_code": t.short_code,
                    "name": t.name,
                    "max_grade": t.max_grade,
                    "stage_count": len(tbl.stages(t.topic_id)),
                    "relic_count": len(tbl.list_relics(t.topic_id)),
                }
                for t in tbl.topics()
            ]
        }

    def get_roguelike_topic_detail(self, topic_id: str) -> dict[str, Any]:
        tbl = self._stage_repo.get_roguelike_table()
        if tbl is None:
            raise ValueError("통합전략 데이터를 불러올 수 없습니다.")
        topic = tbl.get_topic(topic_id)
        if topic is None:
            raise ValueError(f"알 수 없는 통합전략 테마: {topic_id}")
        stages = tbl.stages(topic_id)
        relics = tbl.list_relics(topic_id)
        return {
            "topic": {
                "topic_id": topic.topic_id,
                "short_code": topic.short_code,
                "name": topic.name,
                "max_grade": topic.max_grade,
            },
            "stages": [
                {
                    "stage_id": s.stage_id,
                    "code": s.code,
                    "name": s.name,
                    "floor": s.floor,
                    "is_boss": s.is_boss,
                    "is_emergency": s.is_elite,
                }
                for s in stages
            ],
            "relics": [
                {
                    "relic_id": r.relic_id,
                    "name": r.name,
                    "usage": r.usage,
                    "is_band": "_band_" in r.relic_id,
                    "buff_count": len(r.buffs),
                }
                for r in relics[:400]
            ],
        }

    def aggregate_roguelike_relics(self, payload: dict[str, Any]) -> dict[str, Any]:
        tbl = self._stage_repo.get_roguelike_table()
        if tbl is None:
            raise ValueError("통합전략 데이터 없음")
        topic_id = str(payload.get("topic_id") or "").strip()
        relic_ids = [str(x) for x in (payload.get("relic_ids") or [])]
        ingots = max(0, int(payload.get("ingots") or 0))
        agg = aggregate_relic_buffs(tbl, topic_id, relic_ids, ingots=ingots)
        return {
            "relic_names": list(agg.relic_names),
            "summary_lines": list(agg.summary_lines),
            "deploy_limit_bonus": agg.deploy_limit_add,
            "initial_dp_bonus": int(round(agg.init_sp_add)),
            "global_aspd_add": round(float(agg.aspd_add), 1),
        }

    def recommend_roguelike_draft(self, payload: dict[str, Any]) -> dict[str, Any]:
        topic_id = str(payload.get("topic_id") or "").strip()
        stage_ids = [str(x) for x in (payload.get("stage_ids") or []) if str(x).strip()]
        if not topic_id or not stage_ids:
            raise ValueError("topic_id와 target stage_ids가 필요합니다.")
        tickets = [str(x) for x in (payload.get("tickets") or ["ALL"])]
        hope = max(0, int(payload.get("hope") if payload.get("hope") is not None else 6))
        grade = max(0, int(payload.get("grade") or 0))
        ingots = max(0, int(payload.get("ingots") or 0))
        relic_ids = [str(x) for x in (payload.get("relic_ids") or [])]
        top_k = max(1, min(25, int(payload.get("top_k") or 10)))

        squad_members: list[DraftSquadMember] = []
        for item in payload.get("squad") or []:
            if isinstance(item, str):
                lo = self._resolve_loadout_spec(item)
                squad_members.append(
                    DraftSquadMember(
                        char_id=lo.operator.char_id,
                        phase=min(2, lo.operator.max_phase),
                        skill_slot=lo.skill_slot,
                    )
                )
            elif isinstance(item, dict):
                squad_members.append(
                    DraftSquadMember(
                        char_id=str(item["char_id"]),
                        phase=int(item.get("phase", 1)),
                        skill_slot=int(item.get("skill_slot", 1)),
                    )
                )

        res = self.roguelike_copilot.recommend_draft_picks(
            topic_id=topic_id,
            target_stage_ids=stage_ids,
            ticket_professions=tickets,
            current_squad=squad_members,
            hope=hope,
            grade=grade,
            relic_ids=relic_ids,
            ingots=ingots,
            roster=self._roster_store.load(),
            top_k=top_k,
        )
        return {
            "topic_name": res.topic_name,
            "grade": res.grade,
            "available_hope": res.available_hope,
            "target_stage_codes": list(res.target_stage_codes),
            "baseline_clear_prob": round(float(res.baseline_clear_prob), 4),
            "baseline_bottleneck_gate": res.baseline_bottleneck_gate,
            "relic_summary": list(res.relics.summary_lines),
            "picks": [
                {
                    "char_id": p.char_id,
                    "name": p.name,
                    "rarity": p.rarity,
                    "profession": p.profession,
                    "action": p.action,
                    "target_phase": p.target_phase,
                    "skill_label": p.skill_label,
                    "hope_cost": p.hope_cost,
                    "new_clear_prob": round(float(p.new_clear_prob), 4),
                    "delta_clear_prob": round(float(p.delta_clear_prob), 4),
                    "reason": p.reason,
                }
                for p in res.picks
            ],
        }

    # ------------------------------------------------------------------ 7. Live Monitor (Read-Only Window Capture)
    def _ensure_monitor_session(self) -> Any:
        with self._lock:
            if self._monitor_session is None:
                from src.vision.live_monitor import LiveMonitorSession

                ops = self._all_operators_list()
                roster = self._roster_store.load()
                stage_map = {
                    s.code.upper(): (s.stage_id, s.code)
                    for s in self._stage_repo.list_playable_stages()
                }
                self._monitor_session = LiveMonitorSession(
                    ops, roster, known_stage_map=stage_map
                )
            return self._monitor_session

    def list_monitor_windows(self) -> dict[str, Any]:
        try:
            from src.vision.live_monitor import list_visible_windows
        except ImportError as exc:
            return {
                "windows": [],
                "available": False,
                "reason": f"라이브 모니터 선택 의존성(opencv-python / pillow)이 설치되지 않았습니다: {exc}",
            }
        wins = list_visible_windows()
        return {
            "windows": [
                {
                    "hwnd": w.hwnd,
                    "title": w.title,
                    "process_name": w.process_name,
                    "pid": w.pid,
                    "width": w.width,
                    "height": w.height,
                    "is_game_candidate": w.is_game_candidate,
                    "label": w.display_label,
                }
                for w in wins
            ]
        }

    def _serialize_monitor_draft(self, d: Any) -> dict[str, Any]:
        return {
            "draft_id": d.draft_id,
            "stage_code": d.stage_code,
            "stage_id": d.stage_id,
            "cleared": bool(d.cleared),
            "stars": int(d.stars),
            "challenge_mode": bool(d.challenge_mode),
            "squad_count": len(d.squad),
            "operator_names": list(d.operator_names),
            "placement_count": len(d.placements),
            "captured_at": d.captured_at,
            "notes": d.notes,
        }

    def capture_monitor_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        import cv2
        from src.vision.live_monitor import SCREEN_KIND_KR, capture_process_window

        hwnd = int(payload.get("hwnd") or 0)
        if hwnd <= 0:
            raise ValueError("캡처할 창(hwnd)을 선택하세요.")
        prefer_gpu = bool(payload.get("prefer_gpu_compat", False))
        force_analyze = bool(payload.get("force_analyze", False))
        auto_save_roster = bool(payload.get("auto_save_roster", True))

        res = capture_process_window(hwnd=hwnd, prefer_gpu_compat=prefer_gpu)
        if res.frame is None or res.status != "ok":
            return {
                "ok": False,
                "status": res.status,
                "message": res.message or "창 캡처 실패",
            }
        sess = self._ensure_monitor_session()
        if "enable_roster_watch" in payload:
            sess.enable_roster_watch = bool(payload["enable_roster_watch"])
        if "enable_battle_watch" in payload:
            sess.enable_battle_watch = bool(payload["enable_battle_watch"])

        events = sess.process_frame(res.frame, now_ts=time.time(), force_analyze=force_analyze)

        # Resize preview to max 640px wide JPEG for crisp, fast UI display
        h, w = res.frame.shape[:2]
        scale = min(1.0, 640.0 / max(1, w))
        prev = cv2.resize(res.frame, (int(w * scale), int(h * scale))) if scale < 1.0 else res.frame
        ok_enc, buf = cv2.imencode(".jpg", prev, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        preview_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""

        roster_added = 0
        messages: list[str] = []
        screen_kind_val = "unknown"
        screen_kind_kr = "화면 감지 대기"
        for ev in events:
            if ev.screen_kind is not None:
                screen_kind_val = ev.screen_kind.value
                screen_kind_kr = SCREEN_KIND_KR.get(ev.screen_kind, ev.screen_kind.value)
            if ev.message:
                messages.append(ev.message)
            if ev.roster_items:
                roster_added += len(ev.roster_items)
                for ri in ev.roster_items:
                    self._monitor_scanned_ids.add(ri.char_id)
            if ev.record_draft is not None:
                if not any(x.draft_id == ev.record_draft.draft_id for x in self._monitor_drafts):
                    self._monitor_drafts.insert(0, ev.record_draft)

        if roster_added > 0 and auto_save_roster:
            self._roster_store.save(sess.roster)

        return {
            "ok": True,
            "status": "ok",
            "method": res.method,
            "screen_kind": screen_kind_val,
            "screen_kind_kr": screen_kind_kr,
            "message": " / ".join(messages) if messages else "변화 없음 (대기 중)",
            "roster_added": roster_added,
            "roster_updated": 0,
            "can_undo_roster": sess.can_undo_roster(),
            "preview_data_url": f"data:image/jpeg;base64,{preview_b64}" if preview_b64 else "",
            "draft": self._serialize_monitor_draft(self._monitor_drafts[0]) if self._monitor_drafts else None,
            "drafts": [self._serialize_monitor_draft(d) for d in self._monitor_drafts[:20]],
        }

    def undo_monitor_roster(self) -> dict[str, Any]:
        sess = self._ensure_monitor_session()
        prev = sess.undo_last_roster_update()
        if prev is not None:
            self._roster_store.save(prev)
            return {"ok": True}
        return {"ok": False, "message": "되돌릴 로스터 변경 내역이 없습니다."}

    def save_monitor_draft(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        p = payload or {}
        did = str(p.get("draft_id") or "").strip()
        target = None
        for d in self._monitor_drafts:
            if not did or d.draft_id == did:
                target = d
                break
        if target is None:
            raise ValueError("저장할 전투 결과 초안이 없습니다.")
        if p.get("stage_code"):
            sc = str(p["stage_code"]).strip()
            target.stage_code = sc
            try:
                st = self._stage_repo.load_stage(sc)
                target.stage_id = st.stage_id
            except Exception:
                pass
        if "cleared" in p:
            target.cleared = bool(p["cleared"])
        if "stars" in p:
            target.stars = max(0, min(3, int(p["stars"])))
        if "challenge_mode" in p:
            target.challenge_mode = bool(p["challenge_mode"])
        if "notes" in p:
            target.notes = str(p["notes"])
        rec = ClearRecord(
            stage_id=target.stage_id or target.stage_code,
            stage_code=target.stage_code,
            squad=list(target.squad),
            cleared=bool(target.cleared),
            stars=int(target.stars),
            challenge_mode=bool(target.challenge_mode),
            notes=str(target.notes or ""),
            source="live_monitor",
            placements=list(target.placements),
        )
        saved = self._record_store.add(rec)
        self._monitor_drafts = [d for d in self._monitor_drafts if d.draft_id != target.draft_id]
        return {"ok": True, "record_id": saved.record_id, "stage_code": saved.stage_code}

    def discard_monitor_draft(self, payload: dict[str, Any]) -> dict[str, Any]:
        did = str(payload.get("draft_id") or "").strip()
        before = len(self._monitor_drafts)
        if did:
            self._monitor_drafts = [d for d in self._monitor_drafts if d.draft_id != did]
        elif self._monitor_drafts:
            self._monitor_drafts.pop(0)
        return {"ok": True, "removed": before - len(self._monitor_drafts)}

    def list_monitor_unscanned(self, *, exclude_owned: bool = True) -> dict[str, Any]:
        from src.core.roster import list_unscanned_operators

        ops = self._all_operators_list()
        roster = self._roster_store.load()
        unscanned = list_unscanned_operators(
            ops,
            self._monitor_scanned_ids,
            roster=roster,
            exclude_already_in_roster=exclude_owned,
        )
        return {
            "total": len(unscanned),
            "items": [self._serialize_operator(o, full=False) for o in unscanned[:120]],
        }


__all__ = [
    "StonefishApiService",
    "create_api_server",
    "_is_allowed_origin",
    "_status_for_exception",
    "_serialize_sim_result",
    "_serialize_placement_hint",
    "_MAX_POST_BODY_BYTES",
]
