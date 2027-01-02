"""Python client for the native (Rust) interactive battle environment.

`stonefish_sim.NativeBattleEnv` exposes a step-based MDP, but its `1 + 3K` action space can only
deploy an operator to the tile that was compiled into the episode. A policy that chooses the tile (and
facing) needs `deploy_at`, added by the port: the engine takes the tile as an argument and the range
geometry stays in Python, exactly like `compile_episode_json` does for scripted deploys.

This module is the thin seam that keeps that contract in one place:

    env = NativeTacticalEnv(stage, roster=..., candidates=[(loadout, row, col, dir), ...])
    obs, mask = env.reset()
    ok, obs, reward, done, mask = env.step_deploy(uid=0, row=4, col=6, direction=1)
    obs, reward, done, mask = env.wait()      # advance without acting
    obs, reward, done, mask = env.hold()      # hands-free finish
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

from src.core.ranges import get_loadout_range_offsets, project_range_to_grid
from src.ml.d4_augment import d4_stage_is_mirrored, mirror_range_offsets

if TYPE_CHECKING:  # pragma: no cover
    from src.core.roster import UserRoster
    from src.ml.active_learner import TilePlacementHint
    from src.operators.loadout import OperatorLoadout
    from src.sim.stage import StageProfile, StageRepository


_DEFAULT_STAGE_REPO: Any = None


def _default_stage_repo() -> Any:
    """Return a lazy singleton StageRepository so real level_*.json files are loaded by default."""
    global _DEFAULT_STAGE_REPO
    if _DEFAULT_STAGE_REPO is None:
        from src.sim.stage import StageRepository

        _DEFAULT_STAGE_REPO = StageRepository()
    return _DEFAULT_STAGE_REPO


def native_module() -> Any:
    """Return the compiled `stonefish_sim` module, raising an actionable error when missing."""
    try:
        import stonefish_sim  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on the host build
        raise RuntimeError(
            "native stonefish_sim kernel is not installed; build it with "
            "`cd rust/stonefish_sim && cargo build --release` (or `maturin develop --release`)"
        ) from exc
    return stonefish_sim


def range_cells_for(
    stage: "StageProfile",
    loadout: "OperatorLoadout",
    row: int,
    col: int,
    direction: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Range cells `(base, skill)` for `loadout` standing on `(row, col)` facing `direction`.

    Mirrors `compile_episode_json`: absolute tiles, empty when nothing projects (the engine then keeps
    whatever range the episode was compiled with), and the skill falls back to the base range.
    """
    rows = len(stage.tile_grid)
    cols = len(stage.tile_grid[0]) if rows else 0
    base_off, skill_off, _base_label, _skill_label = get_loadout_range_offsets(loadout)
    if d4_stage_is_mirrored(stage.stage_id):
        base_off = mirror_range_offsets(base_off)
        skill_off = mirror_range_offsets(skill_off)
    base = project_range_to_grid(row, col, direction, base_off, rows, cols)
    skill = project_range_to_grid(row, col, direction, skill_off, rows, cols) or base
    return base, skill


@dataclass(frozen=True)
class DeployCall:
    """Result of `NativeTacticalEnv.step_deploy[_until]`."""

    ok: bool
    obs: list[float]
    reward: float
    done: bool
    mask: list[bool]
    elapsed_ticks: int = 0


def build_env(
    stage: "StageProfile",
    placements: Sequence["TilePlacementHint"],
    *,
    roster: "UserRoster | None" = None,
    dt: float = 0.25,
    ticks_per_step: int = 1,
    level_json: dict[str, Any] | None = None,
    stage_repo: "StageRepository | None" = None,
    challenge_mode: bool = False,
) -> Any:
    """Compile `placements` into an episode and return a raw `NativeBattleEnv`."""
    from src.sim.native_bridge import make_native_rl_env

    if level_json is None and stage_repo is None:
        stage_repo = _default_stage_repo()

    return make_native_rl_env(
        stage,
        placements,
        level_json=level_json,
        stage_repo=stage_repo,
        roster=roster,
        challenge_mode=challenge_mode,
        dt=dt,
        ticks_per_step=ticks_per_step,
    )


class NativeTacticalEnv:
    """`NativeBattleEnv` plus Python-side range projection, so the policy can pick the tile."""

    def __init__(
        self,
        stage: "StageProfile",
        placements: Sequence["TilePlacementHint"],
        *,
        roster: "UserRoster | None" = None,
        loadouts: Sequence["OperatorLoadout"] | None = None,
        dt: float = 0.25,
        ticks_per_step: int = 1,
        level_json: dict[str, Any] | None = None,
        stage_repo: "StageRepository | None" = None,
        challenge_mode: bool = False,
    ) -> None:
        self.stage = stage
        self.roster = roster
        self.placements = list(placements)
        self.loadouts = list(loadouts) if loadouts is not None else [hint.loadout for hint in self.placements]
        self._env = build_env(
            stage,
            placements,
            roster=roster,
            dt=dt,
            ticks_per_step=ticks_per_step,
            level_json=level_json,
            stage_repo=stage_repo,
            challenge_mode=challenge_mode,
        )

    # -- passthrough surface -------------------------------------------------------------------
    @property
    def raw(self) -> Any:
        return self._env

    def reset(self) -> tuple[list[float], list[bool]]:
        return self._env.reset()

    def step(self, action: int) -> tuple[list[float], float, bool, list[bool]]:
        return self._env.step(action)

    def step_until(
        self, action: int, max_ticks: int = 300, event_mask: int = 63
    ) -> tuple[list[float], float, bool, list[bool], int]:
        """Advance to the next native tactical event (upstream issue #14 implementation)."""
        return self._env.step_until(action, max_ticks=max_ticks, event_mask=event_mask)

    def step_until_tile_aware(
        self, action: int, max_ticks: int = 300, event_mask: int = 63
    ) -> tuple[list[float], float, bool, list[bool], int]:
        """Event-driven step watching tile-independent deploy readiness."""
        fn = getattr(self._env, "step_until_tile_aware", None)
        if fn is not None:
            return fn(action, max_ticks=max_ticks, event_mask=event_mask)
        return self._env.step_until(action, max_ticks=max_ticks, event_mask=event_mask)

    def wait(self, ticks: int | None = None) -> tuple[list[float], float, bool, list[bool]]:
        return self._env.wait(ticks)

    def hold(self, max_ticks: int | None = None) -> tuple[list[float], float, bool, list[bool]]:
        return self._env.hold(max_ticks)

    def action_space_size(self) -> int:
        return self._env.action_space_size()

    def obs_size(self) -> int:
        return self._env.obs_size()

    def current_time(self) -> float:
        return self._env.current_time()

    def result(self) -> Any:
        return self._env.result()

    def deploy_ready_mask(self) -> list[bool]:
        """Native tile-independent deploy readiness; combine with the Python per-tile mask."""
        return list(self._env.deploy_ready_mask())

    def legal_deploy_tile_mask(self, uid: int) -> list[bool]:
        """Exact native legality over all row-major stage cells for one unit slot."""
        return list(self._env.legal_deploy_tile_mask(int(uid)))

    def is_done(self) -> bool:
        return self._env.is_done()

    def snapshot(self) -> Any:
        """Capture an exact deterministic snapshot of the native battle state."""
        return self._env.snapshot()

    def restore(self, snap: Any) -> tuple[list[float], list[bool]]:
        """Restore the native battle state from a snapshot, returning `(obs, mask)`."""
        obs, mask = self._env.restore(snap)
        return list(obs), list(mask)

    # -- tile-aware deploy ---------------------------------------------------------------------
    def step_deploy(self, uid: int, row: int, col: int, direction: int) -> DeployCall:
        """Deploy slot `uid` on `(row, col)` facing `direction`, then advance one step."""
        loadout = self.loadouts[uid]
        base, skill = range_cells_for(self.stage, loadout, row, col, direction)
        ok, obs, reward, done, mask = self._env.deploy_at(
            uid, row, col, direction, base_cells=base, skill_cells=skill
        )
        return DeployCall(ok=ok, obs=obs, reward=reward, done=done, mask=mask)

    def step_deploy_until(
        self,
        uid: int,
        row: int,
        col: int,
        direction: int,
        *,
        max_ticks: int = 300,
        event_mask: int = 63,
    ) -> DeployCall:
        """Deploy at a policy-selected tile, then advance to the next event window."""
        loadout = self.loadouts[uid]
        base, skill = range_cells_for(self.stage, loadout, row, col, direction)
        ok, obs, reward, done, mask, elapsed = self._env.deploy_at_until(
            uid,
            row,
            col,
            direction,
            max_ticks=max_ticks,
            event_mask=event_mask,
            base_cells=base,
            skill_cells=skill,
        )
        return DeployCall(ok=ok, obs=obs, reward=reward, done=done, mask=mask, elapsed_ticks=int(elapsed))
