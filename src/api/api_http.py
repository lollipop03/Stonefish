"""HTTP transport, CORS/Origin guard, and route dispatch for Stonefish local REST API."""

from __future__ import annotations

import json
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.api.api_server import StonefishApiService

MAX_POST_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB cap for base64 roster scans
MAX_MEDIA_UPLOAD_BYTES = 256 * 1024 * 1024  # 256 MiB cap for raw video/image roster scans


class _StonefishHTTPServer(ThreadingHTTPServer):
    """Avoid silent dual-bind port shadowing on Windows (`SO_REUSEADDR`)."""

    allow_reuse_address = sys.platform != "win32"


def is_allowed_origin(origin: str) -> bool:
    """Allow only loopback web origins and Electron local file:// origins."""
    val = origin.strip()
    if not val:
        return True
    if val == "null" or val.startswith("file://"):
        return True
    try:
        parsed = urllib.parse.urlparse(val)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    return (parsed.hostname or "").lower() in ("localhost", "127.0.0.1", "::1")


def status_for_exception(exc: Exception) -> HTTPStatus:
    """Map service-layer exceptions to appropriate HTTP status codes."""
    if isinstance(exc, FileNotFoundError):
        return HTTPStatus.NOT_FOUND
    if isinstance(exc, ImportError):
        return HTTPStatus.NOT_IMPLEMENTED
    if isinstance(exc, (ValueError, KeyError, LookupError, TypeError)):
        return HTTPStatus.BAD_REQUEST
    return HTTPStatus.INTERNAL_SERVER_ERROR


def create_api_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    service: StonefishApiService | None = None,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` bound to `(host, port)`."""
    if service is None:
        from src.api.api_server import StonefishApiService

        svc = StonefishApiService()
    else:
        svc = service

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _origin(self) -> str:
            return str(self.headers.get("Origin") or "").strip()

        def _reject_disallowed_origin(self) -> bool:
            origin = self._origin()
            if origin and not is_allowed_origin(origin):
                self._send_json(
                    {"error": f"Disallowed Origin: {origin}"},
                    HTTPStatus.FORBIDDEN,
                )
                return True
            return False

        def _send_cors(self) -> None:
            origin = self._origin()
            if origin and is_allowed_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Filename")

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            if self._reject_disallowed_origin():
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.end_headers()

        def do_DELETE(self) -> None:  # noqa: N802
            if self._reject_disallowed_origin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            try:
                if path.startswith("/api/records/"):
                    rid = urllib.parse.unquote(path[len("/api/records/") :]).strip()
                    self._send_json(svc.delete_clear_record(rid))
                elif path.startswith("/api/custom-stages/"):
                    sid = urllib.parse.unquote(path[len("/api/custom-stages/") :]).strip()
                    self._send_json(svc.delete_custom_stage(sid))
                else:
                    self._send_json({"error": f"Unknown DELETE endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status_for_exception(exc))

        def do_GET(self) -> None:  # noqa: N802
            if self._reject_disallowed_origin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)

            def _q(key: str, default: str = "") -> str:
                vals = qs.get(key)
                return vals[0] if vals else default

            try:
                if path == "/api/health":
                    self._send_json(svc.get_health())
                elif path == "/api/operators":
                    rar_s = _q("rarity")
                    rar = int(rar_s) if rar_s.isdigit() else None
                    self._send_json(
                        svc.list_operators(
                            q=_q("q"),
                            profession=_q("profession"),
                            rarity=rar,
                            limit=int(_q("limit", "80") or "80"),
                        )
                    )
                elif path.startswith("/api/operators/"):
                    op_q = urllib.parse.unquote(path[len("/api/operators/") :])
                    self._send_json(svc.get_operator_detail(op_q))
                elif path == "/api/loadout/similar":
                    q_op = _q("query")
                    if not q_op:
                        self._send_json({"error": "query 파라미터가 필요합니다."}, HTTPStatus.BAD_REQUEST)
                        return
                    sk_s = _q("skill")
                    sk = int(sk_s) if sk_s.isdigit() else None
                    self._send_json(
                        svc.find_similar_loadouts(
                            query=q_op,
                            skill_slot=sk,
                            top_k=int(_q("top_k", "12") or "12"),
                            mode=_q("mode", "full") or "full",
                            profession=_q("profession") or None,
                        )
                    )
                elif path == "/api/stages":
                    self._send_json(
                        svc.list_stages(
                            q=_q("q"),
                            stage_type=_q("type", "ALL"),
                            limit=int(_q("limit", "200") or "200"),
                            offset=int(_q("offset", "0") or "0"),
                        )
                    )
                elif path == "/api/stages-gallery":
                    self._send_json(
                        svc.list_stages_gallery(
                            q=_q("q"),
                            stage_type=_q("type", "ALL"),
                            page=int(_q("page", "1") or "1"),
                            page_size=int(_q("page_size", "18") or "18"),
                        )
                    )
                elif path.startswith("/api/stages/"):
                    stage_q = urllib.parse.unquote(path[len("/api/stages/") :])
                    gr_s = _q("grade", "0")
                    ing_s = _q("ingots", "0")
                    rel_raw = _q("relics", "")
                    rel_list = [x.strip() for x in rel_raw.split(",") if x.strip()]
                    cm_raw = _q("challenge_mode", "0").strip().lower()
                    cm_flag = cm_raw in ("1", "true", "yes")
                    self._send_json(
                        svc.get_stage_detail(
                            stage_q,
                            grade=int(gr_s) if gr_s.isdigit() else 0,
                            relic_ids=rel_list,
                            ingots=int(ing_s) if ing_s.isdigit() else 0,
                            challenge_mode=cm_flag,
                        )
                    )
                elif path == "/api/custom-stages/catalog":
                    self._send_json(svc.get_custom_stage_catalog())
                elif path == "/api/custom-stages":
                    self._send_json(svc.list_custom_stages())
                elif path.startswith("/api/custom-stages/"):
                    sid = urllib.parse.unquote(path[len("/api/custom-stages/") :]).strip()
                    self._send_json(svc.get_custom_stage(sid))
                elif path == "/api/enemies/catalog":
                    self._send_json(
                        svc.list_enemy_catalog(
                            q=_q("q"),
                            motion=_q("motion", "ALL"),
                            level_type=_q("level_type", "ALL"),
                            gimmick=_q("gimmick", "ALL"),
                            limit=int(_q("limit", "60") or "60"),
                            offset=int(_q("offset", "0") or "0"),
                        )
                    )
                elif path == "/api/records":
                    self._send_json(
                        svc.list_records(
                            limit=int(_q("limit", "60") or "60"),
                            offset=int(_q("offset", "0") or "0"),
                            stage=_q("stage"),
                            contributor=_q("contributor"),
                        )
                    )
                elif path == "/api/models/scoreboard":
                    self._send_json(svc.get_scoreboard())
                elif path == "/api/roster":
                    self._send_json(svc.get_roster())
                elif path == "/api/active-learning/queries":
                    self._send_json(
                        svc.get_active_learning_queries(
                            stage_id=_q("stage_id"),
                            top_k=int(_q("top_k", "5") or "5"),
                        )
                    )
                elif path == "/api/roguelike/topics":
                    self._send_json(svc.list_roguelike_topics())
                elif path.startswith("/api/roguelike/topic/"):
                    tid = urllib.parse.unquote(path[len("/api/roguelike/topic/") :])
                    self._send_json(svc.get_roguelike_topic_detail(tid))
                elif path == "/api/monitor/windows":
                    self._send_json(svc.list_monitor_windows())
                elif path == "/api/monitor/unscanned":
                    excl = _q("exclude_owned", "1") not in ("0", "false", "False")
                    self._send_json(svc.list_monitor_unscanned(exclude_owned=excl))
                elif path.startswith("/api/avatar/"):
                    cid = urllib.parse.unquote(path[len("/api/avatar/") :]).strip()
                    if "/" in cid or "\\" in cid or ".." in cid:
                        self._send_json({"error": "invalid char_id"}, HTTPStatus.BAD_REQUEST)
                        return
                    fp = svc.avatar_dir / f"{cid}.png"
                    if not fp.is_file():
                        self._send_json({"error": "avatar not cached"}, HTTPStatus.NOT_FOUND)
                        return
                    raw = fp.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self._send_cors()
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif path.startswith("/api/enemy-icon/"):
                    from src.core.config import ENEMY_ICON_CACHE_DIR

                    eid = urllib.parse.unquote(path[len("/api/enemy-icon/") :]).strip()
                    if "/" in eid or "\\" in eid or ".." in eid or not eid:
                        self._send_json({"error": "invalid enemy_id"}, HTTPStatus.BAD_REQUEST)
                        return
                    candidates = [
                        ENEMY_ICON_CACHE_DIR / f"{eid}.png",
                        ENEMY_ICON_CACHE_DIR / f"{eid.rsplit('_', 1)[0]}.png",
                        svc.avatar_dir / f"{eid}.png",
                    ]
                    fp = next((p for p in candidates if p.is_file()), None)
                    if fp is None:
                        self._send_json({"error": "enemy icon not cached"}, HTTPStatus.NOT_FOUND)
                        return
                    raw = fp.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self._send_cors()
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status_for_exception(exc))

        def do_POST(self) -> None:  # noqa: N802
            if self._reject_disallowed_origin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            raw_len = self.headers.get("Content-Length", "0") or "0"
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json({"error": "Invalid Content-Length header"}, HTTPStatus.BAD_REQUEST)
                return
            if length < 0:
                self._send_json({"error": "Negative Content-Length header"}, HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/roster/scan-media":
                if length == 0:
                    self._send_json({"error": "업로드할 미디어 파일 본문이 비어 있습니다."}, HTTPStatus.BAD_REQUEST)
                    return
                if length > MAX_MEDIA_UPLOAD_BYTES:
                    self._send_json(
                        {"error": f"Media upload exceeds {MAX_MEDIA_UPLOAD_BYTES} bytes limit"},
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    )
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                fname = (
                    (qs.get("filename") or [""])[0]
                    or str(self.headers.get("X-Filename") or "")
                    or "upload.mp4"
                )
                raw_media = self.rfile.read(length)
                try:
                    self._send_json(svc.scan_roster_raw_media(raw_media, filename=fname))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status_for_exception(exc))
                return
            if length > MAX_POST_BODY_BYTES:
                self._send_json(
                    {"error": f"Request body exceeds {MAX_POST_BODY_BYTES} bytes limit"},
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
                return
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception:
                self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/api/system/build":
                    self._send_json(svc.run_system_build(payload))
                elif path == "/api/system/switch-server":
                    self._send_json(svc.switch_server_api(payload))
                elif path == "/api/system/build-names":
                    self._send_json(svc.rebuild_operator_names_api())
                elif path == "/api/patterns/rebuild":
                    self._send_json(svc.rebuild_pattern_codebook())
                elif path == "/api/loadout/similar":
                    cw = payload.get("custom_weights")
                    rar = payload.get("rarity")
                    self._send_json(
                        svc.find_similar_loadouts(
                            query=str(payload.get("query") or ""),
                            skill_slot=int(payload["skill_slot"]) if payload.get("skill_slot") is not None else None,
                            top_k=int(payload.get("top_k") or 12),
                            mode=str(payload.get("mode") or "full"),
                            custom_weights={k: float(v) for k, v in cw.items()} if isinstance(cw, dict) else None,
                            profession=payload.get("profession"),
                            rarity=int(rar) if rar is not None and str(rar) != "" else None,
                            exclude_same_operator=bool(payload.get("exclude_same_operator", True)),
                        )
                    )
                elif path == "/api/loadout/compare":
                    self._send_json(svc.compare_loadouts_pair(payload))
                elif path == "/api/combat/compare":
                    self._send_json(svc.compare_combat_dps(payload))
                elif path == "/api/surface/compare":
                    self._send_json(svc.compare_surfaces(payload))
                elif path == "/api/surface/match":
                    self._send_json(svc.match_surface_point(payload))
                elif path == "/api/synergy/next-op":
                    self._send_json(svc.suggest_next_operators(payload))
                elif path == "/api/synergy/train":
                    self._send_json(svc.train_synergy_model(payload))
                elif path == "/api/virtual-op/recommend":
                    self._send_json(svc.recommend_virtual_operators(payload))
                elif path == "/api/virtual-op/evolve":
                    self._send_json(svc.evolve_virtual_op_squad(payload))
                elif path == "/api/virtual-op/train":
                    self._send_json(svc.train_virtual_op_model(payload))
                elif path == "/api/recommend/min-spec":
                    self._send_json(svc.recommend_min_spec(payload))
                elif path == "/api/recommend/evaluate":
                    self._send_json(svc.evaluate_custom_squad_api(payload))
                elif path == "/api/recommend/pattern-only":
                    self._send_json(svc.recommend_pattern_only(payload))
                elif path == "/api/placements/recommend":
                    self._send_json(svc.recommend_custom_placements(payload))
                elif path == "/api/placements/manual-range":
                    self._send_json(svc.manual_placement_range(payload))
                elif path == "/api/sim/run":
                    self._send_json(svc.run_battle_simulation(payload))
                elif path == "/api/sim/optimize":
                    self._send_json(svc.optimize_battle_placements(payload))
                elif path == "/api/sim/evolve":
                    self._send_json(svc.evolve_battle_placements(payload))
                elif path == "/api/sim/placement-slack":
                    self._send_json(svc.analyze_battle_placement_slack(payload))
                elif path == "/api/custom-stages":
                    self._send_json(svc.save_custom_stage(payload))
                elif path == "/api/custom-stages/preview":
                    self._send_json(svc.preview_custom_stage(payload))
                elif path == "/api/custom-stages/manual-range":
                    self._send_json(svc.custom_stage_manual_range(payload))
                elif path == "/api/custom-stages/sim":
                    self._send_json(svc.run_custom_stage_simulation(payload))
                elif path == "/api/records/add":
                    self._send_json(svc.add_clear_record(payload))
                elif path == "/api/records/update":
                    self._send_json(svc.update_clear_record(payload))
                elif path == "/api/records/rollback-batch":
                    self._send_json(svc.rollback_import_batch_api(payload))
                elif path == "/api/records/trust":
                    self._send_json(svc.update_contributor_trust(payload))
                elif path == "/api/records/bundle/export":
                    self._send_json(svc.export_records_bundle(payload))
                elif path == "/api/records/bundle/import":
                    self._send_json(svc.import_records_bundle(payload))
                elif path == "/api/copilot/export":
                    self._send_json(svc.export_copilot_json(payload))
                elif path == "/api/copilot/import":
                    self._send_json(svc.import_copilot_json(payload))
                elif path == "/api/models/simplex/train":
                    self._send_json(svc.train_simplex_model(payload))
                elif path == "/api/models/simplex/reset":
                    self._send_json(svc.reset_simplex_model())
                elif path == "/api/models/scoreboard/run":
                    self._send_json(svc.run_scoreboard_eval(payload))
                elif path == "/api/roster":
                    self._send_json(svc.save_roster(payload))
                elif path == "/api/roster/scan-images":
                    self._send_json(svc.scan_roster_base64_images(payload))
                elif path == "/api/roster/apply-scan":
                    self._send_json(svc.apply_scanned_roster_items(payload))
                elif path == "/api/avatars/sync":
                    self._send_json(svc.sync_operator_avatars())
                elif path == "/api/portraits/sync":
                    self._send_json(svc.sync_portrait_index_api())
                elif path == "/api/roguelike/relics/aggregate":
                    self._send_json(svc.aggregate_roguelike_relics(payload))
                elif path == "/api/roguelike/draft":
                    self._send_json(svc.recommend_roguelike_draft(payload))
                elif path == "/api/monitor/capture":
                    self._send_json(svc.capture_monitor_once(payload))
                elif path == "/api/monitor/undo-roster":
                    self._send_json(svc.undo_monitor_roster())
                elif path == "/api/monitor/save-draft":
                    self._send_json(svc.save_monitor_draft(payload))
                elif path == "/api/monitor/discard-draft":
                    self._send_json(svc.discard_monitor_draft(payload))
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status_for_exception(exc))

    return _StonefishHTTPServer((host, int(port)), _Handler)
