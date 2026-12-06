"""Pure-Python tactical tile placement & route geometry helpers (no GUI dependencies)."""

from __future__ import annotations

from dataclasses import dataclass

from src.loadout import OperatorLoadout
from src.ranges import get_loadout_range_offsets, project_range_to_grid
from src.roster import UserRoster, resolve_operator_spec
from src.stage import StageProfile, StageRoutePreview, StageTileCell

# Facing direction unit vectors: 0=Right(→), 1=Down(↓), 2=Left(←), 3=Up(↑)
DIR_VECTORS: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),
    (0.0, 1.0),
    (-1.0, 0.0),
    (0.0, -1.0),
)
DIR_ARROWS: tuple[str, ...] = ("→", "↓", "←", "↑")
DIR_NAMES: tuple[str, ...] = ("R", "D", "L", "U")


def route_passes_cell(route: StageRoutePreview, col: int, row: int) -> bool:
    """Return True if a route polyline vertex or orthogonal/diagonal lattice segment passes through `(col, row)`."""
    pts = route.points
    if not pts:
        return False
    for px, py in pts:
        if px == col and py == row:
            return True
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        if x1 == x2 == col and min(y1, y2) <= row <= max(y1, y2):
            return True
        if y1 == y2 == row and min(x1, x2) <= col <= max(x1, x2):
            return True
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) == abs(dy) and dx != 0:
            if min(x1, x2) <= col <= max(x1, x2) and min(y1, y2) <= row <= max(y1, y2):
                if (col - x1) * dy == (row - y1) * dx:
                    return True
    return False


def classify_unit_role(lo: OperatorLoadout) -> str:
    """Return a concise tactical role tag for a loadout."""
    f = lo.features
    op = lo.operator
    if f.get("active_is_heal", 0.0) >= 0.5 or op.profession == "MEDIC":
        return "healer"
    if op.profession == "PIONEER" and f.get("cap_dp_gen", 0.0) >= 0.5:
        return "vanguard"
    if f.get("cap_shift", 0.0) >= 0.5 and op.profession == "SPECIAL":
        return "shifter"
    if (f.get("active_block", 0.0) + f.get("token_block", 0.0)) >= 3.0 and (
        op.profession == "TANK" or f.get("active_def", 0.0) >= 650.0
    ):
        return "defender"
    if f.get("air_priority", 0.0) >= 0.5 or (f.get("is_ranged", 0.0) >= 0.5 and op.profession == "SNIPER"):
        return "sniper"
    if f.get("is_ranged", 0.0) >= 0.5:
        return "caster"
    return "guard"


@dataclass(frozen=True)
class TilePlacementHint:
    """Tactical tile placement, facing direction & exact rotated attack/skill range tiles."""

    row: int
    col: int
    direction: int  # 0=Right(→), 1=Down(↓), 2=Left(←), 3=Up(↑)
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


def can_place_loadout_on_cell(
    loadout: OperatorLoadout,
    cell: StageTileCell,
) -> tuple[bool, str]:
    """Validate whether `loadout` can legally be deployed on `cell`."""
    bt = cell.buildable_type
    if bt == "NONE":
        return False, "Tile is not buildable."
    f = loadout.features
    is_ranged = f.get("is_ranged", 0.0) >= 0.5
    can_high_melee = f.get("high_ground_melee", 0.0) >= 0.5
    if is_ranged and bt not in ("RANGED", "ALL"):
        return False, f"{loadout.operator.name} is ranged and cannot be placed on a MELEE tile."
    if not is_ranged and bt not in ("MELEE", "ALL") and not (can_high_melee and bt == "RANGED"):
        return False, f"{loadout.operator.name} is melee and cannot be placed on a RANGED tile."
    return True, ""


def create_manual_placement_hint(
    stage: StageProfile,
    loadout: OperatorLoadout,
    row: int,
    col: int,
    direction: int,
    *,
    roster: UserRoster | None = None,
    reason: str = "policy",
) -> TilePlacementHint:
    """Build a `TilePlacementHint` with exact rotated attack/skill range cells."""
    grid = stage.tile_grid
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if not (0 <= row < rows and 0 <= col < cols):
        raise ValueError(f"Tile coordinate out of bounds: ({row}, {col})")

    eff_phase = loadout.operator.max_phase
    if roster is not None:
        spec = resolve_operator_spec(loadout.operator, roster)
        if spec.available:
            eff_phase = spec.phase

    d_idx = int(direction) % 4
    base_offs, skill_offs, base_rid, skill_lbl = get_loadout_range_offsets(loadout, phase=eff_phase)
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
        role_tag=classify_unit_role(loadout),
        reason=reason,
        base_range_cells=tuple(b_cells),
        skill_range_cells=tuple(s_cells),
        base_range_id=base_rid,
        skill_range_label=skill_lbl,
        is_token=False,
        uses_deploy_limit=True,
    )
