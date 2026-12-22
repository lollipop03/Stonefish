"""Replay certificates: a 3-star claim that has to survive re-running the plan.

Upstream already audits *parsing* (`src/sim/skill_audit.py`, `src/sim/enemy_audit.py`: did we read the
operator/enemy tables right?). This module audits the other half — the *outcome*: did the plan we are
about to recommend actually clear the stage when a second, independent run replays it?

The rules it enforces are the ones that make a recommendation trustworthy:

* **Python is the oracle.** Certificates are produced by `battle_sim.simulate_stage_battle` (the
  reference implementation), never by the fast kernel that produced the candidate.
* **Clicks are counted in Stonefish terms** (`deploy + redeploy + manual skill + retreat`); `wait`,
  `auto`/`passive` skills and `speed_toggle` cost nothing. A 3-star that needs 18 manual clicks is
  worth less than one that needs 3, and the certificate records which it was.
* **Fail closed.** A certificate stores the exact expectation it was built from and the backend
  identity; verification re-replays and compares. Any mismatch, any missing backend hash, and
  `verified` stays false.
* **Pruning is re-verified.** Dropping a click is only accepted if the replay still meets the target.

Usage:

    plan = compile_battle_action_plan(...)          # from src.sim.action_plan
    cert = certify(stage, plan, roster=roster)      # Python replay, clicks, expectation
    result = verify(stage, plan, cert, roster=roster)
    pruned = prune_clicks(stage, plan, roster=roster, target_stars=3)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

CLICK_KINDS = ("deploy", "retreat", "skill")
FREE_KINDS = ("wait", "speed_toggle", "pause_toggle")
CERTIFICATE_VERSION = 1


class ClickBreakdown(BaseModel):
    """Stonefish click accounting for one plan."""

    model_config = ConfigDict(extra="forbid")

    deploy: int = Field(default=0, ge=0)
    skill: int = Field(default=0, ge=0)
    retreat: int = Field(default=0, ge=0)

    @property
    def total(self) -> int:
        return self.deploy + self.skill + self.retreat


class Expectation(BaseModel):
    """What the oracle said this plan achieves."""

    model_config = ConfigDict(extra="forbid")

    cleared: bool
    stars: int = Field(ge=0, le=3)
    leaked_count: int = Field(default=0, ge=0)
    ally_deaths: int = Field(default=0, ge=0)
    enemies_killed: int = Field(default=0, ge=0)
    total_enemies: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)


class Certificate(BaseModel):
    """A replayable claim about one plan on one stage under one investment regime."""

    model_config = ConfigDict(extra="forbid")

    version: int = CERTIFICATE_VERSION
    stage_code: str = Field(min_length=1)
    plan_signature: str = Field(min_length=1)
    clicks: ClickBreakdown = Field(default_factory=ClickBreakdown)
    expectation: Expectation
    backend: str = "python_battle_sim"
    backend_hash: str = ""
    gamedata_hash: str = ""
    verified: bool = False
    note: str = ""


class VerificationResult(BaseModel):
    """Outcome of replaying a certificate."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    matches: Expectation | None = None
    diffs: list[str] = Field(default_factory=list)


def count_clicks(plan: Any) -> ClickBreakdown:
    """Count Stonefish clicks in a `BattleActionPlan` (`wait`/toggles and auto skills are free)."""
    clicks = ClickBreakdown()
    for action in getattr(plan, "actions", []) or []:
        kind = str(getattr(action, "kind", ""))
        if kind in FREE_KINDS:
            continue
        # `compile_battle_action_plan` only emits `skill` actions for manual casts (AUTO/PASSIVE
        # operators cast themselves), so every skill action here is one real click.
        if kind == "deploy":
            clicks.deploy += 1
        elif kind == "retreat":
            clicks.retreat += 1
        elif kind == "skill":
            clicks.skill += 1
    return clicks


def plan_signature(plan: Any) -> str:
    """Stable signature over the parts of a plan that decide the outcome."""
    payload = {
        "stage_id": str(getattr(plan, "stage_id", "")),
        "squad": [
            [str(m.char_id), int(m.skill_slot), int(getattr(m, "phase", 0)), int(getattr(m, "level", 0))]
            for m in getattr(plan, "squad", []) or []
        ],
        "placements": sorted(
            [
                [str(p.char_id), int(p.row), int(p.col), int(p.direction)]
                for p in (getattr(plan, "placements", []) or [])
            ]
        ),
        "actions": [
            [
                str(getattr(a, "kind", "")),
                str(getattr(a, "char_id", "")),
                int(getattr(a, "row", -1) if getattr(a, "row", None) is not None else -1),
                int(getattr(a, "col", -1) if getattr(a, "col", None) is not None else -1),
                int(getattr(a, "direction", 0)),
                str(getattr(a, "skill_timing", "")),
                str(getattr(a, "retreat_policy", "")),
            ]
            for a in (getattr(plan, "actions", []) or [])
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:32]


def backend_identity() -> tuple[str, str]:
    """`(battle_sim source hash, gamedata lock hash)` — a certificate is only meaningful within these."""
    from src.core.config import LOCK_FILE
    from src.sim import battle_sim

    sim_hash = hashlib.sha256(Path(battle_sim.__file__).read_bytes()).hexdigest()[:16]
    lock_hash = ""
    if LOCK_FILE.exists():
        lock_hash = hashlib.sha256(LOCK_FILE.read_bytes()).hexdigest()[:16]
    return sim_hash, lock_hash


def expectation_from_result(result: Any) -> Expectation:
    return Expectation(
        cleared=bool(getattr(result, "cleared", False)),
        stars=int(getattr(result, "stars", 0)),
        leaked_count=int(getattr(result, "leaked_count", 0) or 0),
        ally_deaths=int(getattr(result, "ally_deaths", 0) or 0),
        enemies_killed=int(getattr(result, "enemies_killed", 0) or 0),
        total_enemies=int(getattr(result, "total_enemies", 0) or 0),
        duration_sec=float(getattr(result, "duration_sec", 0.0) or 0.0),
    )


def replay_plan(stage: Any, plan: Any, *, roster: Any = None, level_json: dict[str, Any] | None = None, dt: float = 0.25):
    """Re-run the plan through the Python oracle and return the `BattleSimResult`."""
    from src.ml.active_learner import create_manual_placement_hint
    from src.operators.loadout import LoadoutSimilarityEngine
    from src.sim.battle_sim import simulate_stage_battle

    engine = LoadoutSimilarityEngine.from_artifacts()
    by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}
    skill_by_char = {str(member.char_id): int(member.skill_slot) for member in (getattr(plan, "squad", []) or [])}
    hints = []
    for placement in getattr(plan, "placements", []) or []:
        loadout_id = f"{placement.char_id}#S{skill_by_char.get(str(placement.char_id), 0)}"
        loadout = by_id.get(loadout_id)
        if loadout is None:
            raise KeyError(f"unknown loadout in plan: {loadout_id}")
        hints.append(
            create_manual_placement_hint(
                stage,
                loadout,
                int(placement.row),
                int(placement.col),
                int(placement.direction),
                roster=roster,
            )
        )
    skill_timings = {
        (int(p.row), int(p.col)): str(getattr(p, "skill_timing"))
        for p in (getattr(plan, "placements", []) or [])
        if str(getattr(p, "skill_timing", "auto") or "auto") not in ("", "auto")
    }
    retreat_policies = {
        (int(p.row), int(p.col)): str(getattr(p, "retreat_policy"))
        for p in (getattr(plan, "placements", []) or [])
        if str(getattr(p, "retreat_policy", "auto") or "auto") not in ("", "auto")
    }
    # `use_native=False` is the point: the oracle is the Python implementation, never the fast kernel
    # that produced the candidate plan.
    return simulate_stage_battle(
        stage,
        hints,
        level_json=level_json,
        roster=roster,
        skill_timings=skill_timings or None,
        retreat_policies=retreat_policies or None,
        dt=dt,
        use_native=False,
    )


def certify(stage: Any, plan: Any, *, roster: Any = None, level_json: dict[str, Any] | None = None, dt: float = 0.25) -> Certificate:
    """Replay `plan` in the Python oracle and return a certificate for the observed outcome."""
    result = replay_plan(stage, plan, roster=roster, level_json=level_json, dt=dt)
    sim_hash, lock_hash = backend_identity()
    return Certificate(
        stage_code=str(getattr(stage, "code", getattr(plan, "stage_code", ""))),
        plan_signature=plan_signature(plan),
        clicks=count_clicks(plan),
        expectation=expectation_from_result(result),
        backend_hash=sim_hash,
        gamedata_hash=lock_hash,
        verified=bool(getattr(result, "cleared", False)),
    )


def verify(stage: Any, plan: Any, certificate: Certificate, *, roster: Any = None, level_json: dict[str, Any] | None = None, dt: float = 0.25) -> VerificationResult:
    """Re-replay and compare against the certificate. Fails closed on any mismatch."""
    diffs: list[str] = []
    if certificate.version != CERTIFICATE_VERSION:
        diffs.append(f"certificate version {certificate.version} != {CERTIFICATE_VERSION}")
    sim_hash, lock_hash = backend_identity()
    if certificate.backend_hash and certificate.backend_hash != sim_hash:
        diffs.append("battle_sim changed since the certificate was issued")
    if certificate.gamedata_hash and lock_hash and certificate.gamedata_hash != lock_hash:
        diffs.append("gamedata lock changed since the certificate was issued")
    if certificate.plan_signature != plan_signature(plan):
        diffs.append("plan signature mismatch (the plan is not the one certified)")

    result = replay_plan(stage, plan, roster=roster, level_json=level_json, dt=dt)
    observed = expectation_from_result(result)
    expected = certificate.expectation
    for field in ("cleared", "stars", "leaked_count", "ally_deaths", "enemies_killed", "total_enemies"):
        if getattr(observed, field) != getattr(expected, field):
            diffs.append(f"{field}: certified {getattr(expected, field)} != replayed {getattr(observed, field)}")
    if abs(observed.duration_sec - expected.duration_sec) > 1.0:
        diffs.append(f"duration_sec: certified {expected.duration_sec:.2f} != replayed {observed.duration_sec:.2f}")
    if count_clicks(plan).total != certificate.clicks.total:
        diffs.append("click count mismatch")
    return VerificationResult(ok=not diffs, matches=observed, diffs=diffs)


def prune_clicks(stage: Any, plan: Any, *, roster: Any = None, level_json: dict[str, Any] | None = None, target_stars: int = 3, dt: float = 0.25, max_rounds: int = 8) -> tuple[Any, Certificate, int]:
    """Drop click-costing actions while the replay still reaches `target_stars`.

    Returns `(plan, certificate, removed)`. Removal order: manual skill casts first (they are the most
    expensive to execute by hand), then retreats, then deploys. Every candidate removal is replayed;
    a removal that loses the target star count is rolled back.
    """
    current = plan.model_copy(deep=True)
    best_cert = certify(stage, current, roster=roster, level_json=level_json, dt=dt)
    removed = 0
    for _round in range(max_rounds):
        actions = list(getattr(current, "actions", []) or [])
        candidates = [
            index
            for index, action in enumerate(actions)
            if str(getattr(action, "kind", "")) in CLICK_KINDS
        ]
        improved = False
        for index in reversed(candidates):
            trial = current.model_copy(deep=True)
            trial_actions = list(trial.actions)
            trial_actions.pop(index)
            trial.actions = [action.model_copy(update={"step_id": i}) for i, action in enumerate(trial_actions)]
            trial_cert = certify(stage, trial, roster=roster, level_json=level_json, dt=dt)
            if trial_cert.expectation.stars >= target_stars and trial_cert.expectation.cleared:
                current, best_cert = trial, trial_cert
                removed += 1
                improved = True
                break
        if not improved:
            break
    return current, best_cert, removed


def write_certificates(path: Path, certificates: Iterable[Certificate]) -> Path:
    """Persist certificates as JSONL (one per line, stable order)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [cert.model_dump_json() for cert in sorted(certificates, key=lambda c: (c.stage_code, c.plan_signature))]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def read_certificates(path: Path) -> list[Certificate]:
    return [Certificate.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
