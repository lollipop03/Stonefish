"""P2 role-template random 12-operator squad sampler and validator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

if TYPE_CHECKING:
    from src.rl_env import UnitCatalog

ROLE_QUOTAS: dict[str, int] = {
    "PIONEER": 2,
    "WARRIOR": 2,
    "PURE_TANK": 1,
    "HEAL_TANK": 1,
    "SNIPER": 2,
    "CASTER": 2,
    "MEDIC": 2,
}

PRESET_SLOTS: tuple[str, ...] = (
    "PIONEER",
    "PIONEER",
    "WARRIOR",
    "WARRIOR",
    "PURE_TANK",
    "HEAL_TANK",
    "SNIPER",
    "SNIPER",
    "CASTER",
    "CASTER",
    "MEDIC",
    "MEDIC",
)


def classify_p2_slot_role(catalog: UnitCatalog, idx: int) -> str:
    """Classify catalog index into one of the P2 role-template buckets."""
    lo = catalog.loadouts[idx]
    op = lo.operator
    prof = str(op.profession or "").upper()
    sub = str(op.sub_profession_id or "").lower()
    if prof == "TANK":
        if sub == "guardian":
            return "HEAL_TANK"
        return "PURE_TANK"
    if prof in ("PIONEER", "WARRIOR", "SNIPER", "CASTER", "MEDIC"):
        return prof
    if prof in ("SUPPORT", "SPECIAL"):
        return "SUPPORT_SPECIAL"
    return "OTHER"


def _pick_distinct_char_loadout(
    catalog: UnitCatalog,
    cand_indices: Sequence[int],
    used_cids: set[str],
    rng: np.random.Generator,
    *,
    prefer_heal_skill: bool = False,
) -> int | None:
    """Pick one catalog index from an unused `char_id` in `cand_indices`."""
    by_cid: dict[str, list[int]] = {}
    for ci in cand_indices:
        cid = catalog.char_ids[ci]
        if cid in used_cids:
            continue
        by_cid.setdefault(cid, []).append(int(ci))
    if not by_cid:
        return None
    avail_cids = sorted(by_cid.keys())
    chosen_cid = avail_cids[int(rng.integers(0, len(avail_cids)))]
    used_cids.add(chosen_cid)
    opts = by_cid[chosen_cid]
    if prefer_heal_skill:
        heal_opts = [ci for ci in opts if int(catalog.templates[ci].skill_is_heal) == 1]
        if heal_opts:
            opts = heal_opts
    return int(opts[int(rng.integers(0, len(opts)))])


def sample_p2_template_pool(
    catalog: UnitCatalog,
    rng: np.random.Generator,
    pool_size: int = 12,
) -> list[int]:
    """Sample a P2 random 12-operator role-template squad.

    Spec:
      2 Vanguard (PIONEER) + 2 Guard (WARRIOR)
      + 2 Defender (1 pure tank + 1 healing tank [guardian])
      + 2 Sniper + 2 Caster + 2 Medic = 12,
      plus k in {0, 1, 2, 3, 4} random Support/Specialist operators displacing
      k preset slots 1:1. All 12 selected operators have distinct `char_id`s.
    """
    buckets: dict[str, list[int]] = {
        "PIONEER": [],
        "WARRIOR": [],
        "PURE_TANK": [],
        "HEAL_TANK": [],
        "SNIPER": [],
        "CASTER": [],
        "MEDIC": [],
        "SUPPORT_SPECIAL": [],
        "ALL": list(range(catalog.size)),
    }
    for i in range(catalog.size):
        role = classify_p2_slot_role(catalog, i)
        if role in buckets:
            buckets[role].append(i)
    if not buckets["HEAL_TANK"]:
        # Only fall back to hybrid-healer tanks if the catalog lacks guardian subclasses.
        buckets["HEAL_TANK"] = [
            i for i in buckets["PURE_TANK"] if bool(catalog.is_hybrid_healer[i])
        ]

    used_cids: set[str] = set()
    chosen: list[int | None] = []
    for slot_role in PRESET_SLOTS:
        pick = _pick_distinct_char_loadout(
            catalog,
            buckets[slot_role],
            used_cids,
            rng,
            prefer_heal_skill=(slot_role == "HEAL_TANK"),
        )
        chosen.append(pick)

    sup_avail_cids = {
        catalog.char_ids[i]
        for i in buckets["SUPPORT_SPECIAL"]
        if catalog.char_ids[i] not in used_cids
    }
    max_k = min(4, len(sup_avail_cids), len(chosen))
    k = int(rng.integers(0, 5))
    k = min(k, max_k)
    if k > 0:
        displace_positions = rng.choice(len(chosen), size=k, replace=False)
        for pos in displace_positions:
            sup_pick = _pick_distinct_char_loadout(
                catalog, buckets["SUPPORT_SPECIAL"], used_cids, rng
            )
            if sup_pick is not None:
                # Free the displaced base character? No harm keeping it excluded or not;
                # freeing isn't needed because catalog has plenty of chars, and keeping
                # base picks prior to fallback preserves distinctness cleanly.
                chosen[int(pos)] = sup_pick

    out: list[int] = []
    for item in chosen:
        if item is not None:
            out.append(int(item))
        else:
            fb = _pick_distinct_char_loadout(catalog, buckets["ALL"], used_cids, rng)
            if fb is not None:
                out.append(fb)

    while len(out) < int(pool_size):
        fb = _pick_distinct_char_loadout(catalog, buckets["ALL"], used_cids, rng)
        if fb is None:
            break
        out.append(fb)
    return out[: int(pool_size)]


def validate_p2_template_pool(catalog: UnitCatalog, pool_indices: Sequence[int]) -> dict[str, Any]:
    """Validate whether `pool_indices` satisfies the P2 12-op role-template spec."""
    counts: dict[str, int] = {r: 0 for r in ROLE_QUOTAS}
    counts["SUPPORT_SPECIAL"] = 0
    counts["OTHER"] = 0
    cids: list[str] = []
    for ci in pool_indices:
        cids.append(catalog.char_ids[int(ci)])
        role = classify_p2_slot_role(catalog, int(ci))
        counts[role] = counts.get(role, 0) + 1

    unique_chars = len(set(cids))
    sup_spec = int(counts["SUPPORT_SPECIAL"])
    quota_ok = all(counts[r] <= q for r, q in ROLE_QUOTAS.items())
    deficit_sum = sum(q - counts[r] for r, q in ROLE_QUOTAS.items())
    valid = (
        len(pool_indices) == 12
        and unique_chars == 12
        and counts["OTHER"] == 0
        and 0 <= sup_spec <= 4
        and quota_ok
        and deficit_sum == sup_spec
    )
    return {
        "valid": bool(valid),
        "size": len(pool_indices),
        "unique_chars": unique_chars,
        "counts": counts,
        "displaced_count": sup_spec,
        "deficit_sum": deficit_sum,
    }
