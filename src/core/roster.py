"""User-configurable operator roster & spec-cost utilities.

By default (testing phase), every operator is available at their maximum promotion
and maximum level (`default_max_level=True`, `restrict_to_owned=False`). Users can
customize ownership, promotion phase, and level for any operator, and toggle roster
filtering on/off at any time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.core.config import USER_ROSTER_FILE
from src.core.models import OperatorStats


class RosterEntry(BaseModel):
    """Per-operator ownership & training state configured by the user."""

    model_config = ConfigDict(extra="forbid")

    char_id: str = Field(min_length=1)
    owned: bool = Field(default=True)
    phase: int = Field(default=2, ge=0, le=2)
    level: int = Field(default=90, ge=1, le=90)
    favor_percent: int = Field(default=100, ge=0, le=100)
    skill_level: int | None = Field(default=None, ge=1, le=10)
    potential_rank: int = Field(default=0, ge=0, le=5)
    equip_id: str = Field(default="")
    equip_level: int = Field(default=0, ge=0, le=3)
    skill_slot_override: int | None = Field(default=None, ge=0, le=3)


class UserRoster(BaseModel):
    """Persistent user roster configuration."""

    model_config = ConfigDict(extra="forbid")

    restrict_to_owned: bool = Field(default=False)
    default_max_level: bool = Field(default=True)
    entries: dict[str, RosterEntry] = Field(default_factory=dict)

    def is_available(self, char_id: str) -> bool:
        entry = self.entries.get(char_id)
        if entry is not None:
            return bool(entry.owned)
        return not self.restrict_to_owned

    def effective_phase_level(self, op: OperatorStats) -> tuple[int, int]:
        """Return clamped `(phase, level)` for `op` under this roster configuration."""
        entry = self.entries.get(op.char_id)
        if entry is not None:
            p = max(0, min(op.max_phase, int(entry.phase)))
            try:
                max_lv = op.get_phase_spec(p).max_level
            except ValueError:
                p = op.max_phase
                max_lv = op.max_level
            lv = max(1, min(max_lv, int(entry.level)))
            return (p, lv)
        if self.default_max_level:
            return (op.max_phase, op.max_level)
        # Fallback baseline if default_max_level is explicitly disabled: E1 Lv40 (or max if lower)
        p = min(1, op.max_phase)
        try:
            max_lv = op.get_phase_spec(p).max_level
        except ValueError:
            p = op.max_phase
            max_lv = op.max_level
        return (p, min(40, max_lv))


@dataclass(frozen=True)
class EffectiveOperatorSpec:
    """Resolved availability, promotion/level, stat scaling, pure stat spec & optional raising cost."""

    available: bool
    phase: int
    level: int
    atk_scale: float
    hp_scale: float
    def_scale: float
    spec_cost: float  # Pure rarity-free in-game stat & power footprint (lower = weaker/lower-spec)
    accessibility_cost: float = 0.0  # Optional acquisition/raising difficulty metric (uses rarity)
    favor_percent: int = 100
    skill_level: int | None = None
    potential_rank: int = 0
    equip_id: str = ""
    equip_level: int = 0
    skill_slot_override: int | None = None


def roster_from_clear_squad(squad: Sequence[object]) -> UserRoster:
    """Build a `UserRoster` preserving the exact cleared specs (`phase`, `level`, `potential`, `equip`, etc.)."""
    roster = UserRoster()
    for mem in squad:
        cid = str(getattr(mem, "char_id", "") or "").strip()
        if not cid:
            continue
        roster.entries[cid] = RosterEntry(
            char_id=cid,
            owned=True,
            phase=int(getattr(mem, "phase", 2)),
            level=int(getattr(mem, "level", 90)),
            favor_percent=int(getattr(mem, "favor_percent", 100)),
            skill_level=getattr(mem, "skill_level", None),
            potential_rank=int(getattr(mem, "potential_rank", 0)),
            equip_id=str(getattr(mem, "equip_id", "") or ""),
            equip_level=int(getattr(mem, "equip_level", 0)),
        )
    return roster


def compute_operator_spec_cost(op: OperatorStats, phase: int, level: int) -> float:
    """Pure rarity-free in-game combat stat & kit footprint at `(phase, level)` (lower = lower-spec).

    Intentionally excludes `op.rarity`: actual HP, ATK, DEF, RES, raw DPS, DP cost, and active
    skill scale already reflect every real combat difference between promotion tiers and operators.
    An E1 low-level 6★ with weaker stats than an E2 max 4★ naturally scores a LOWER spec_cost.
    """
    atk_scale = 1.0
    if op.phases:
        try:
            cur = op.stats_at(phase, level, 100)
            top = op.stats_at(op.max_phase, op.max_level, 100)
            hp = float(cur["hp"])
            atk = float(cur["atk"])
            defense = float(cur["defense"])
            res = float(cur["magic_resistance"])
            dps_raw = float(cur["dps_raw"])
            dp_cost = float(cur["cost"])
            atk_scale = max(0.25, min(1.0, atk / max(1.0, float(top["atk"]))))
        except ValueError:
            hp = float(op.effective_hp)
            atk = float(op.effective_atk)
            defense = float(op.effective_def)
            res = float(op.effective_magic_resistance)
            dps_raw = float(op.dps_raw)
            dp_cost = float(op.cost)
    else:
        hp = float(op.effective_hp)
        atk = float(op.effective_atk)
        defense = float(op.effective_def)
        res = float(op.effective_magic_resistance)
        dps_raw = float(op.dps_raw)
        dp_cost = float(op.cost)

    stat_mag = (
        0.30 * (dps_raw / 550.0)
        + 0.24 * (atk / 650.0)
        + 0.22 * (hp / 2600.0)
        + 0.14 * (defense / 550.0)
        + 0.10 * (res / 45.0)
    )
    # Active skill output scale (reflects E2 S3 / strong active multipliers purely via combat numbers)
    peak_sk = min(3.5, (float(op.kit.peak_skill_dps) * atk_scale) / 1400.0)
    # Deployment economy weight: cheaper DP slightly lowers tactical cost footprint
    dp_term = 0.22 * min(2.0, dp_cost / 18.0)
    # Base squad-slot footprint (+1.45) prevents spamming multiple tiny units over 1 clean low-spec unit
    return round(1.45 + 1.85 * stat_mag + 0.85 * peak_sk + dp_term, 3)


def compute_accessibility_cost(op: OperatorStats, phase: int, level: int) -> float:
    """Optional acquisition & LMD/EXP raising-cost metric (used ONLY in low-rarity budget preset)."""
    rarity_base = {1: 0.9, 2: 1.3, 3: 2.0, 4: 3.1, 5: 4.5, 6: 6.4}.get(op.rarity, 3.5)
    phase_mult = {0: 0.62, 1: 0.82, 2: 1.00}.get(phase, 1.0)
    try:
        max_lv = max(1, op.get_phase_spec(phase).max_level)
    except ValueError:
        max_lv = max(1, op.max_level)
    lvl_ratio = max(0.0, min(1.0, (level - 1) / max(1, max_lv - 1)))
    tier_factor = phase_mult * (0.76 + 0.24 * lvl_ratio)
    return round(1.60 + rarity_base * tier_factor * (1.0 + 0.14 * max(0, op.rarity - 3)), 3)


def resolve_operator_spec(op: OperatorStats, roster: UserRoster | None = None) -> EffectiveOperatorSpec:
    """Resolve an operator's effective stat scaling, pure stat spec & optional raising cost."""
    r = roster or UserRoster()
    avail = r.is_available(op.char_id)
    phase, level = r.effective_phase_level(op)
    entry = r.entries.get(op.char_id)
    favor_pct = int(entry.favor_percent) if entry is not None else 100
    sk_lvl = entry.skill_level if entry is not None else None
    pot_rank = int(entry.potential_rank) if entry is not None else 0
    eq_id = str(entry.equip_id) if entry is not None else ""
    eq_lv = int(entry.equip_level) if entry is not None else 0
    sk_override = entry.skill_slot_override if entry is not None else None

    atk_s = hp_s = def_s = 1.0
    if op.phases and (phase != op.max_phase or level != op.max_level or favor_pct != 100):
        try:
            cur = op.stats_at(phase, level, favor_pct)
            top = op.stats_at(op.max_phase, op.max_level, 100)
            atk_s = max(0.20, min(1.0, cur["atk"] / max(1.0, top["atk"])))
            hp_s = max(0.20, min(1.0, cur["hp"] / max(1.0, top["hp"])))
            def_s = max(0.20, min(1.0, cur["defense"] / max(1.0, top["defense"])))
        except ValueError:
            pass

    cost = compute_operator_spec_cost(op, phase, level)
    acc_cost = compute_accessibility_cost(op, phase, level)
    return EffectiveOperatorSpec(
        available=avail,
        phase=phase,
        level=level,
        atk_scale=atk_s,
        hp_scale=hp_s,
        def_scale=def_s,
        spec_cost=cost,
        accessibility_cost=acc_cost,
        favor_percent=favor_pct,
        skill_level=sk_lvl,
        potential_rank=pot_rank,
        equip_id=eq_id,
        equip_level=eq_lv,
        skill_slot_override=sk_override,
    )


class UserRosterStore:
    """JSON persistence store for `records/user_roster.json`."""

    def __init__(self, path: Path = USER_ROSTER_FILE):
        self.path = path

    def load(self) -> UserRoster:
        if not self.path.exists():
            return UserRoster()
        return UserRoster.model_validate_json(self.path.read_text(encoding="utf-8"))

    def save(self, roster: UserRoster) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(roster.model_dump_json(indent=2), encoding="utf-8")


@dataclass
class ScannedRosterItem:
    """One operator recognized from one or more screenshots."""

    char_id: str
    name: str
    rarity: int
    profession: str
    phase: int
    level: int
    confidence: float
    raw_name: str = ""
    raw_level: str = ""
    source_file: str = ""
    phase_uncertain: bool = False
    warnings: list[str] = field(default_factory=list)


def clamp_phase_level(op: OperatorStats, phase: int, level: int | None) -> tuple[int, int]:
    """Clamp `(phase, level)` strictly to valid in-game caps for `op`."""
    p = max(0, min(op.max_phase, int(phase)))
    try:
        cap = op.get_phase_spec(p).max_level
    except ValueError:
        p = op.max_phase
        cap = op.max_level
    if level is None:
        return (p, cap)
    lv = max(1, min(cap, int(level)))
    return (p, lv)


def list_unscanned_operators(
    operators: Sequence[OperatorStats],
    scanned_char_ids: Iterable[str],
    *,
    roster: UserRoster | None = None,
    exclude_already_in_roster: bool = False,
) -> list[OperatorStats]:
    """Return operators not present in `scanned_char_ids` (sorted by rarity desc, name asc)."""
    seen = set(scanned_char_ids)
    out: list[OperatorStats] = []
    for op in operators:
        if op.char_id in seen:
            continue
        if exclude_already_in_roster and roster is not None and op.char_id in roster.entries:
            continue
        out.append(op)
    out.sort(key=lambda o: (-o.rarity, o.profession, o.name))
    return out


def apply_scanned_roster(
    roster: UserRoster,
    items: Iterable[ScannedRosterItem],
    *,
    operators: Sequence[OperatorStats] | None = None,
    replace_owned: bool = False,
    enable_restrict: bool = True,
) -> UserRoster:
    """Apply reviewed `ScannedRosterItem`s to a copy of `roster` and return it."""
    updated = roster.model_copy(deep=True)
    op_by_id = {op.char_id: op for op in (operators or [])}
    scanned_list = list(items)
    scanned_ids = {it.char_id for it in scanned_list}

    if replace_owned:
        # Mark previously configured entries not in the scan as unowned
        for cid, entry in list(updated.entries.items()):
            if cid not in scanned_ids:
                updated.entries[cid] = entry.model_copy(update={"owned": False})
        updated.restrict_to_owned = True
    elif enable_restrict and scanned_list:
        updated.restrict_to_owned = True

    for it in scanned_list:
        op = op_by_id.get(it.char_id)
        if op is not None:
            phase, level = clamp_phase_level(op, it.phase, it.level)
        else:
            phase = max(0, min(2, int(it.phase)))
            level = max(1, min(90, int(it.level)))
        prev = updated.entries.get(it.char_id)
        updated.entries[it.char_id] = RosterEntry(
            char_id=it.char_id,
            owned=True,
            phase=phase,
            level=level,
            favor_percent=prev.favor_percent if prev is not None else 100,
            skill_level=prev.skill_level if prev is not None else None,
            potential_rank=prev.potential_rank if prev is not None else 0,
            equip_id=prev.equip_id if prev is not None else "",
            equip_level=prev.equip_level if prev is not None else 0,
            skill_slot_override=prev.skill_slot_override if prev is not None else None,
        )
    return updated
