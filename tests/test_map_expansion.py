"""Regression tests for the placement map-expansion corpus and audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.core.config import ARTIFACTS_DIR
from src.ml.placement_transformer import load_placement_examples
from src.operators.loadout import LoadoutSimilarityEngine
from src.sim.stage import StageRepository
from tools.expand_placement_maps import (
    DEFAULT_HOLDOUT_STAGE_IDS,
    audit_legality,
    filter_valid_rows,
    stage_grid_hash,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = ROOT / "artifacts" / "placement_map_expansion.json"
DATASET_PATH = ROOT / "records" / "placement_dataset.jsonl"


@pytest.fixture(scope="module")
def expansion_artifact() -> dict:
    return json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dataset_rows():
    return load_placement_examples(DATASET_PATH)


@pytest.fixture(scope="module")
def resources():
    return LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR), StageRepository()


@pytest.fixture(scope="module")
def grid_hashes(dataset_rows, resources):
    _, repo = resources
    ids = {e.stage_id for e in dataset_rows} | set(DEFAULT_HOLDOUT_STAGE_IDS)
    return {sid: stage_grid_hash(repo.load_stage(sid)) for sid in ids}


def test_dataset_matches_expansion_artifact(expansion_artifact: dict, dataset_rows) -> None:
    art_ds = expansion_artifact["dataset"]
    assert len(dataset_rows) == art_ds["rows"] == 1202
    assert len({e.stage_id for e in dataset_rows}) == art_ds["stage_ids"] == 109
    assert art_ds["unique_grids"] == 106
    assert hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest() == art_ds["sha256"]
    assert art_ds["added"]["rows"] == 289
    assert art_ds["added"]["stage_ids"] == 61
    assert art_ds["added"]["unique_grids"] == 61
    assert expansion_artifact["generation_cleanup"]["dt_stability_filter"]["unstable_rows"] == 35
    assert expansion_artifact["retrain"]["new_large_real_beam4"]["cleared"] == 43


def test_added_map_rows_are_legal_and_contract_clean(expansion_artifact: dict, dataset_rows, resources) -> None:
    eng, repo = resources
    added_ids = set(expansion_artifact["generation_cleanup"].get("added_stage_ids", []))
    if not added_ids:
        # Reconstruct from the selection list: rows added are the clean stages present in the dataset.
        selected = set(expansion_artifact["selection"]["selected_stage_ids"])
        old_rows_stage_ids = {e.stage_id for e in dataset_rows}
        # Added stages are the selected stages still present that are not the known removed ones.
        removed = {"main_00-08", "main_01-09", "main_11-03"}
        added_ids = (selected & old_rows_stage_ids) - removed
    assert len(added_ids) == 61
    added_rows = [e for e in dataset_rows if e.stage_id in added_ids]
    assert len(added_rows) == 289
    assert all(10 <= sum(1 for u in e.units if not u.pre_deployed) <= 12 for e in added_rows)
    audit = audit_legality(added_rows, repo, eng)
    assert audit["illegal_placements"] == 0
    assert audit["duplicate_placements"] == 0
    assert audit["duplicate_chars"] == 0
    assert audit["unresolved_units_or_stages"] == 0
    assert audit["unresolved_exact_slot_loadouts"] == 0
    valid, dropped, _ = filter_valid_rows(added_rows, repo, eng, min_units=10, max_units=12)
    assert len(valid) == len(added_rows)
    assert dropped == {}


def test_added_map_grids_unique_and_disjoint_from_existing_and_holdouts(expansion_artifact: dict, dataset_rows, grid_hashes) -> None:
    removed = {"main_00-08", "main_01-09", "main_11-03"}
    added_ids = set(expansion_artifact["selection"]["selected_stage_ids"]) - removed
    assert len(added_ids) == 61
    added_hashes = {grid_hashes[sid] for sid in added_ids}
    assert len(added_hashes) == 61
    existing_ids = {e.stage_id for e in dataset_rows} - added_ids
    existing_hashes = {grid_hashes[sid] for sid in existing_ids}
    holdout_hashes = {grid_hashes[sid] for sid in DEFAULT_HOLDOUT_STAGE_IDS}
    assert added_hashes.isdisjoint(existing_hashes)
    assert added_hashes.isdisjoint(holdout_hashes)
    # Pre-existing duplicate grids are unchanged: only tr_01/03/05 and main_07-16/#f#.
    groups: dict[str, list[str]] = {}
    for sid in added_ids | existing_ids:
        groups.setdefault(grid_hashes[sid], []).append(sid)
    assert all(len(v) == 1 or set(v) <= {"tr_01", "tr_03", "tr_05"} or set(v) == {"main_07-16", "main_07-16#f#"} for v in groups.values())
