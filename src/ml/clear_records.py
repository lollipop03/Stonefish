"""Per-contributor sharded clear-record store with verified bundle import/export & trust rollback.

Storage layout (default sharded directory mode under `records/`):
  - `records/local_profile.json`           : Stable local device contributor ID & display name
  - `records/contributor_trust.json`       : Per-contributor trust policy (`trusted` | `quarantined` | `blocked`),
                                             weights, audit reasons, and import batch history
  - `records/contributors/<cid>.jsonl`     : One isolated append-only JSONL shard per contributor!

Design benefits:
  1. Easy multi-user sharing: each contributor exports a self-contained SHA-256 verified
     `ClearRecordBundle` JSON (or shares their `<cid>.jsonl` shard directly with zero merge conflicts).
  2. Instant reversible rollback: quarantining a suspicious contributor immediately excludes
     100% of their records from `load_for_training()` and neural retraining (which re-initializes
     from the clean physics prior), without destroying the shard in case of false alarm.
  3. Permanent purge & re-import guard: blocking + purging removes the contributor's shard file
     and rejects future imports from that contributor ID.
  4. Backwards compatible: legacy single-file `.jsonl` paths (e.g. unit tests or `--records-file`)
     continue working transparently, and an existing `records/clear_records.jsonl` is auto-migrated
     into `records/contributors/` on first load.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.core.config import (
    CLEAR_RECORDS_DIR,
    CLEAR_RECORDS_FILE,
    CONTRIBUTOR_TRUST_FILE,
    LOCAL_PROFILE_FILE,
)

BUNDLE_SCHEMA_VERSION = "stonefish.clears.v1"
ContributorStatus = Literal["trusted", "quarantined", "blocked"]

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def sanitize_contributor_id(raw: str, *, fallback: str = "unknown") -> str:
    """Normalize an arbitrary contributor handle into a safe, path-traversal-proof shard slug."""
    s = (raw or "").strip().lower()
    s = _SLUG_RE.sub("_", s).strip("_-")
    if not s:
        s = fallback
    return s[:48]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ClearSquadMember(BaseModel):
    """One `(operator, equipped_skill)` member inside a clear squad."""

    model_config = ConfigDict(extra="forbid")

    char_id: str = Field(min_length=1)
    skill_slot: int = Field(ge=0, le=3)
    phase: int = Field(default=2, ge=0, le=2)
    level: int = Field(default=60, ge=1, le=90)
    favor_percent: int = Field(default=100, ge=0, le=100)
    skill_level: int | None = Field(default=None, ge=1, le=10)
    potential_rank: int = Field(default=0, ge=0, le=5)
    equip_id: str = Field(default="")
    equip_level: int = Field(default=0, ge=0, le=3)

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy_is_core(cls, data: object) -> object:
        if isinstance(data, dict) and "is_core" in data:
            cleaned = dict(data)
            cleaned.pop("is_core", None)
            return cleaned
        return data

    @property
    def loadout_id(self) -> str:
        return f"{self.char_id}#S{self.skill_slot}"


class ClearPlacement(BaseModel):
    """One recorded operator deployment: tile (row 0 = top of the display grid), facing and order."""

    model_config = ConfigDict(extra="forbid")

    char_id: str = Field(min_length=1)
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    direction: int = Field(ge=0, le=3)  # 0=Right 1=Down 2=Left 3=Up
    order: int = Field(ge=0)


FAIL_REASON_OPTIONS: tuple[str, ...] = (
    "",
    "초반 코스트/누수",
    "대공 누수",
    "고방어/고마저 돌파 부족",
    "탱커/보스 생존 실패",
    "기믹 대응 부족",
    "배치/화력 총량 부족",
)


class ClearRecord(BaseModel):
    """One verified stage clear (or boundary failure) entry with contributor provenance."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    stage_id: str = Field(min_length=1)
    stage_code: str = Field(min_length=1)
    squad: list[ClearSquadMember] = Field(min_length=1, max_length=13)
    cleared: bool = Field(default=True)
    stars: int = Field(default=3, ge=0, le=3)
    challenge_mode: bool = Field(default=False)
    auto_stable: bool = Field(default=True)
    fail_reason: str = Field(default="")
    query_id: str = Field(default="")
    source: str = Field(default="manual")
    notes: str = Field(default="")
    placements: list[ClearPlacement] = Field(default_factory=list)
    contributor_id: str = Field(default="local")
    contributor_name: str = Field(default="")
    import_batch_id: str = Field(default="")
    created_at: str = Field(default_factory=_utc_now_iso)

    def quality_weight(self) -> float:
        """Empirical reliability weight for this clear or boundary-fail record."""
        if not self.cleared:
            # Boundary failure records strongly anchor the minimum-spec lower bound!
            w = 1.05 if self.fail_reason else 0.90
            if self.challenge_mode:
                w *= 1.10
            return round(w, 4)
        w = 1.0 if self.stars == 3 else (0.65 if self.stars == 2 else 0.35)
        if self.challenge_mode:
            w *= 1.15
        if not self.auto_stable:
            w *= 0.85
        # Low-operator clears carry stronger per-operator signal than bloated 12-op clears
        size_bonus = 1.0 + 0.35 * max(0.0, (12 - len(self.squad)) / 11.0)
        return round(w * size_bonus, 4)

    def squad_signature(self) -> tuple[tuple[str, int, int, int], ...]:
        """Order-independent canonical signature of the stage squad & investment."""
        return tuple(
            sorted((m.char_id, m.skill_slot, m.phase, m.level) for m in self.squad)
        )

    def content_hash(self) -> str:
        """Deterministic SHA-256 fingerprint for cross-import deduplication."""
        payload = {
            "stage_id": self.stage_id,
            "squad": [list(x) for x in self.squad_signature()],
            "cleared": self.cleared,
            "stars": self.stars,
            "challenge_mode": self.challenge_mode,
            "fail_reason": self.fail_reason,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class LocalContributorProfile(BaseModel):
    """Persistent contributor identity assigned to this local device."""

    model_config = ConfigDict(extra="forbid")

    contributor_id: str = Field(default_factory=lambda: f"local_{uuid.uuid4().hex[:8]}")
    display_name: str = Field(default="내 기기")
    created_at: str = Field(default_factory=_utc_now_iso)


class ContributorTrustEntry(BaseModel):
    """Per-contributor trust policy controlling model training inclusion & weighting."""

    model_config = ConfigDict(extra="forbid")

    contributor_id: str = Field(min_length=1)
    display_name: str = Field(default="")
    status: ContributorStatus = Field(default="trusted")
    trust_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    reason: str = Field(default="")
    updated_at: str = Field(default_factory=_utc_now_iso)


class ImportBatchLog(BaseModel):
    """Audit trail entry for one imported bundle/file, enabling batch-level rollback."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str = Field(min_length=1)
    contributor_ids: list[str] = Field(default_factory=list)
    source_file: str = Field(default="")
    imported_count: int = Field(default=0, ge=0)
    skipped_duplicates: int = Field(default=0, ge=0)
    rejected_blocked: int = Field(default=0, ge=0)
    imported_at: str = Field(default_factory=_utc_now_iso)
    rolled_back: bool = Field(default=False)


class ContributorTrustRegistry(BaseModel):
    """Persistent trust policy table & import batch audit log (`contributor_trust.json`)."""

    model_config = ConfigDict(extra="forbid")

    entries: dict[str, ContributorTrustEntry] = Field(default_factory=dict)
    import_batches: list[ImportBatchLog] = Field(default_factory=list)


class ClearRecordBundle(BaseModel):
    """Portable, SHA-256 verified export/import package for sharing clear datasets."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=BUNDLE_SCHEMA_VERSION)
    bundle_id: str = Field(default_factory=lambda: f"bnd_{uuid.uuid4().hex[:10]}")
    exported_at: str = Field(default_factory=_utc_now_iso)
    contributor_id: str = Field(default="local")
    contributor_name: str = Field(default="")
    record_count: int = Field(default=0, ge=0)
    sha256: str = Field(default="")
    records: list[ClearRecord] = Field(default_factory=list)

    @staticmethod
    def compute_records_sha256(records: Iterable[ClearRecord]) -> str:
        canonical = json.dumps(
            [r.model_dump(mode="json") for r in records],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def verify_integrity(self) -> bool:
        if not self.sha256:
            return False
        return self.sha256 == self.compute_records_sha256(self.records) and self.record_count == len(self.records)


@dataclass(frozen=True)
class ImportReport:
    """Outcome summary returned after importing a bundle, JSON array, or contributor JSONL shard."""

    batch_id: str
    contributor_ids: list[str]
    imported_count: int
    skipped_duplicates: int
    rejected_blocked: int
    quarantined_contributors: list[str]
    integrity_verified: bool
    summary_kr: str


@dataclass(frozen=True)
class RecordAuditFinding:
    """Per-record data integrity, counterexample, and physics/model outlier audit result."""

    record_id: str
    severity: Literal["ok", "warn", "error"]
    badge: str
    reasons: tuple[str, ...] = ()
    counterexample_ids: tuple[str, ...] = ()
    predicted_prob: float | None = None


@dataclass(frozen=True)
class ContributorStatsSummary:
    """Aggregated record counts, trust status, and anomaly audit metrics for one contributor."""

    contributor_id: str
    display_name: str
    status: ContributorStatus
    trust_weight: float
    reason: str
    shard_path: str
    total_records: int
    clear_count: int
    fail_count: int
    unique_stages: int
    self_contradictions: int
    physics_outliers: int
    suspect_score: float
    suspect_label: str  # "정상" | "검토 권장" | "의심 높음"
    latest_record_at: str


class ClearRecordStore:
    """Contributor-sharded clear-record store with trust quarantine, bundle export/import & rollback.

    Modes:
      - Sharded directory mode (default, `path=None` or a directory path):
        Stores one `<contributor_id>.jsonl` file per contributor under `contributors/`,
        plus `contributor_trust.json` and `local_profile.json`.
      - Legacy single-file mode (when `path` ends with `.jsonl`, e.g. CLI `--records-file` or tests):
        Reads/writes that `.jsonl` file directly while keeping a sibling `<stem>_trust.json`
        for full trust/quarantine/rollback compatibility.
    """

    def __init__(self, path: Path | None = None):
        if path is None:
            self._sharded = True
            self.shards_dir: Path = CLEAR_RECORDS_DIR
            self.path: Path = CLEAR_RECORDS_DIR
            self.trust_path: Path = CONTRIBUTOR_TRUST_FILE
            self.profile_path: Path = LOCAL_PROFILE_FILE
            self._legacy_file: Path | None = CLEAR_RECORDS_FILE
        elif path.suffix.lower() == ".jsonl":
            self._sharded = False
            self.path = path
            self.shards_dir = path.parent
            self.trust_path = path.parent / f"{path.stem}_trust.json"
            self.profile_path = path.parent / f"{path.stem}_profile.json"
            self._legacy_file = None
        else:
            self._sharded = True
            self.shards_dir = path / "contributors" if path.name != "contributors" else path
            self.path = self.shards_dir
            base_dir = self.shards_dir.parent
            self.trust_path = base_dir / "contributor_trust.json"
            self.profile_path = base_dir / "local_profile.json"
            self._legacy_file = base_dir / "clear_records.jsonl"

        self._migrated_checked = False

    # ------------------------------------------------------------------ Local Profile & Migration
    def get_local_profile(self) -> LocalContributorProfile:
        if self.profile_path.exists():
            try:
                return LocalContributorProfile.model_validate_json(
                    self.profile_path.read_text(encoding="utf-8")
                )
            except Exception:
                pass
        prof = LocalContributorProfile()
        self._save_local_profile(prof)
        return prof

    def _save_local_profile(self, prof: LocalContributorProfile) -> None:
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        self.profile_path.write_text(prof.model_dump_json(indent=2), encoding="utf-8")

    def set_local_profile(
        self,
        *,
        display_name: str | None = None,
        contributor_id: str | None = None,
    ) -> LocalContributorProfile:
        prof = self.get_local_profile()
        new_cid = sanitize_contributor_id(contributor_id, fallback=prof.contributor_id) if contributor_id else prof.contributor_id
        new_name = display_name.strip() if display_name is not None and display_name.strip() else prof.display_name
        updated = LocalContributorProfile(
            contributor_id=new_cid,
            display_name=new_name,
            created_at=prof.created_at,
        )
        self._save_local_profile(updated)
        # Keep trust registry display name in sync
        reg = self.load_trust_registry()
        if new_cid in reg.entries:
            reg.entries[new_cid].display_name = new_name
            reg.entries[new_cid].updated_at = _utc_now_iso()
            self.save_trust_registry(reg)
        return updated

    def _ensure_legacy_migrated(self) -> None:
        if self._migrated_checked or not self._sharded or self._legacy_file is None:
            return
        self._migrated_checked = True
        if not self._legacy_file.exists():
            return
        raw_lines = [s.strip() for s in self._legacy_file.read_text(encoding="utf-8").splitlines() if s.strip()]
        if not raw_lines:
            return
        prof = self.get_local_profile()
        migrated: list[ClearRecord] = []
        for ln in raw_lines:
            try:
                rec = ClearRecord.model_validate_json(ln)
                if rec.contributor_id in ("", "local"):
                    rec = rec.model_copy(
                        update={
                            "contributor_id": prof.contributor_id,
                            "contributor_name": rec.contributor_name or prof.display_name,
                        }
                    )
                migrated.append(rec)
            except Exception:
                continue
        if migrated:
            for rec in migrated:
                self._append_to_shard(rec)
        # Preserve original file as backup so migration never runs twice or loses data
        bak = self._legacy_file.with_suffix(".jsonl.migrated.bak")
        if not bak.exists():
            self._legacy_file.rename(bak)

    # ------------------------------------------------------------------ Trust Registry
    def load_trust_registry(self) -> ContributorTrustRegistry:
        if not self.trust_path.exists():
            return ContributorTrustRegistry()
        try:
            return ContributorTrustRegistry.model_validate_json(
                self.trust_path.read_text(encoding="utf-8")
            )
        except Exception:
            return ContributorTrustRegistry()

    def save_trust_registry(self, registry: ContributorTrustRegistry) -> None:
        self.trust_path.parent.mkdir(parents=True, exist_ok=True)
        self.trust_path.write_text(registry.model_dump_json(indent=2), encoding="utf-8")

    def get_contributor_trust(
        self,
        contributor_id: str,
        *,
        registry: ContributorTrustRegistry | None = None,
    ) -> ContributorTrustEntry:
        cid = sanitize_contributor_id(contributor_id, fallback="local")
        reg = registry if registry is not None else self.load_trust_registry()
        ent = reg.entries.get(cid)
        if ent is not None:
            return ent
        return ContributorTrustEntry(contributor_id=cid, display_name=cid, status="trusted", trust_weight=1.0)

    def set_contributor_trust(
        self,
        contributor_id: str,
        *,
        status: ContributorStatus | None = None,
        trust_weight: float | None = None,
        reason: str | None = None,
        display_name: str | None = None,
    ) -> ContributorTrustEntry:
        cid = sanitize_contributor_id(contributor_id, fallback="local")
        reg = self.load_trust_registry()
        cur = reg.entries.get(cid) or ContributorTrustEntry(contributor_id=cid, display_name=cid)
        new_status = status if status is not None else cur.status
        new_weight = float(trust_weight) if trust_weight is not None else cur.trust_weight
        new_weight = max(0.0, min(1.0, round(new_weight, 3)))
        new_reason = reason if reason is not None else cur.reason
        new_name = display_name.strip() if display_name is not None and display_name.strip() else cur.display_name
        updated = ContributorTrustEntry(
            contributor_id=cid,
            display_name=new_name or cid,
            status=new_status,
            trust_weight=new_weight,
            reason=new_reason,
            updated_at=_utc_now_iso(),
        )
        reg.entries[cid] = updated
        self.save_trust_registry(reg)
        return updated

    def quarantine_contributor(self, contributor_id: str, reason: str = "신뢰성 검토 중 학습 제외") -> ContributorTrustEntry:
        """Reversibly exclude a contributor from model training & recommendations (instant rollback)."""
        return self.set_contributor_trust(contributor_id, status="quarantined", reason=reason)

    def restore_contributor(
        self,
        contributor_id: str,
        *,
        trust_weight: float = 1.0,
        reason: str = "신뢰 복원",
    ) -> ContributorTrustEntry:
        """Restore a quarantined or blocked contributor back into training."""
        return self.set_contributor_trust(
            contributor_id, status="trusted", trust_weight=trust_weight, reason=reason
        )

    def block_and_purge_contributor(
        self,
        contributor_id: str,
        *,
        purge_shard: bool = True,
        reason: str = "비신뢰 데이터 차단 및 삭제",
    ) -> int:
        """Block a contributor from future imports and optionally purge all their stored records."""
        cid = sanitize_contributor_id(contributor_id, fallback="local")
        self.set_contributor_trust(cid, status="blocked", trust_weight=0.0, reason=reason)
        if not purge_shard:
            return 0
        self._ensure_legacy_migrated()
        if self._sharded:
            shard = self.shard_path_for(cid)
            if not shard.exists():
                return 0
            cnt = len(self._read_jsonl_file(shard))
            shard.unlink(missing_ok=True)
            return cnt
        records = self.load_all(include_excluded=True)
        kept = [r for r in records if sanitize_contributor_id(r.contributor_id, fallback="local") != cid]
        removed = len(records) - len(kept)
        if removed > 0:
            self.save_all(kept)
        return removed

    def rollback_import_batch(self, batch_id: str) -> int:
        """Remove all records introduced by a specific `import_batch_id` across all shards."""
        bid = batch_id.strip()
        if not bid:
            return 0
        self._ensure_legacy_migrated()
        all_recs = self.load_all(include_excluded=True)
        kept = [r for r in all_recs if r.import_batch_id != bid]
        removed = len(all_recs) - len(kept)
        if removed > 0:
            self.save_all(kept)
        reg = self.load_trust_registry()
        changed_reg = False
        for b in reg.import_batches:
            if b.batch_id == bid and not b.rolled_back:
                b.rolled_back = True
                changed_reg = True
        if changed_reg:
            self.save_trust_registry(reg)
        return removed

    # ------------------------------------------------------------------ Shard I/O
    def shard_path_for(self, contributor_id: str) -> Path:
        cid = sanitize_contributor_id(contributor_id, fallback="local")
        if not self._sharded:
            return self.path
        return self.shards_dir / f"{cid}.jsonl"

    @staticmethod
    def _read_jsonl_file(fpath: Path) -> list[ClearRecord]:
        if not fpath.exists():
            return []
        out: list[ClearRecord] = []
        for line in fpath.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            out.append(ClearRecord.model_validate_json(s))
        return out

    @staticmethod
    def _write_jsonl_file(fpath: Path, records: Iterable[ClearRecord]) -> None:
        rec_list = list(records)
        if not rec_list:
            if fpath.exists():
                fpath.unlink()
            return
        fpath.parent.mkdir(parents=True, exist_ok=True)
        lines = [r.model_dump_json() for r in rec_list]
        fpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _append_to_shard(self, record: ClearRecord) -> None:
        target = self.shard_path_for(record.contributor_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")

    def load_all(
        self,
        *,
        include_excluded: bool = True,
        contributor_id: str | None = None,
    ) -> list[ClearRecord]:
        """Load clear records across all contributor shards (or one specific contributor)."""
        self._ensure_legacy_migrated()
        records: list[ClearRecord] = []
        if self._sharded:
            if contributor_id is not None:
                records = self._read_jsonl_file(self.shard_path_for(contributor_id))
            elif self.shards_dir.exists():
                for fpath in sorted(self.shards_dir.glob("*.jsonl")):
                    records.extend(self._read_jsonl_file(fpath))
        else:
            records = self._read_jsonl_file(self.path)
            if contributor_id is not None:
                cid_q = sanitize_contributor_id(contributor_id, fallback="local")
                records = [
                    r for r in records if sanitize_contributor_id(r.contributor_id, fallback="local") == cid_q
                ]

        if not include_excluded:
            reg = self.load_trust_registry()
            filtered: list[ClearRecord] = []
            for r in records:
                ent = self.get_contributor_trust(r.contributor_id, registry=reg)
                if ent.status == "trusted" and ent.trust_weight > 0.0:
                    filtered.append(r)
            records = filtered

        records.sort(key=lambda r: (r.created_at, r.record_id))
        return records

    def load_for_training(self) -> tuple[list[ClearRecord], dict[str, float]]:
        """Return ONLY trusted records + per-contributor trust weights for clean model training."""
        reg = self.load_trust_registry()
        records = self.load_all(include_excluded=False)
        weights: dict[str, float] = {}
        for r in records:
            cid = sanitize_contributor_id(r.contributor_id, fallback="local")
            if cid not in weights:
                ent = self.get_contributor_trust(cid, registry=reg)
                weights[cid] = ent.trust_weight
        return records, weights

    def save_all(self, records: Iterable[ClearRecord]) -> None:
        self._ensure_legacy_migrated()
        rec_list = list(records)
        if not self._sharded:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lines = [r.model_dump_json() for r in rec_list]
            self.path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            return

        by_cid: dict[str, list[ClearRecord]] = {}
        for r in rec_list:
            cid = sanitize_contributor_id(r.contributor_id, fallback="local")
            by_cid.setdefault(cid, []).append(r)

        self.shards_dir.mkdir(parents=True, exist_ok=True)
        existing_files = set(self.shards_dir.glob("*.jsonl"))
        written_files: set[Path] = set()
        for cid, chunk in by_cid.items():
            fp = self.shard_path_for(cid)
            self._write_jsonl_file(fp, chunk)
            written_files.add(fp)
        for stale in existing_files - written_files:
            stale.unlink(missing_ok=True)

    def add(self, record: ClearRecord) -> ClearRecord:
        self._ensure_legacy_migrated()
        rec = record
        if self._sharded and rec.contributor_id in ("", "local"):
            prof = self.get_local_profile()
            rec = rec.model_copy(
                update={
                    "contributor_id": prof.contributor_id,
                    "contributor_name": rec.contributor_name or prof.display_name,
                }
            )
        else:
            cid = sanitize_contributor_id(rec.contributor_id, fallback="local")
            if cid != rec.contributor_id:
                rec = rec.model_copy(update={"contributor_id": cid})

        self._append_to_shard(rec)

        # Ensure contributor is registered in trust registry (preserving any existing status)
        reg = self.load_trust_registry()
        cid_key = sanitize_contributor_id(rec.contributor_id, fallback="local")
        if cid_key not in reg.entries:
            reg.entries[cid_key] = ContributorTrustEntry(
                contributor_id=cid_key,
                display_name=rec.contributor_name or cid_key,
                status="trusted",
                trust_weight=1.0,
            )
            self.save_trust_registry(reg)
        return rec

    def get(self, record_id: str) -> ClearRecord | None:
        for r in self.load_all(include_excluded=True):
            if r.record_id == record_id:
                return r
        return None

    def update(self, record_id: str, updated: ClearRecord) -> ClearRecord | None:
        """Replace an existing record in-place while preserving its ID and contributor provenance."""
        records = self.load_all(include_excluded=True)
        replaced: ClearRecord | None = None
        out: list[ClearRecord] = []
        for r in records:
            if r.record_id == record_id and replaced is None:
                merged = updated.model_copy(
                    update={
                        "record_id": r.record_id,
                        "contributor_id": updated.contributor_id or r.contributor_id,
                        "contributor_name": updated.contributor_name or r.contributor_name,
                        "import_batch_id": r.import_batch_id,
                        "created_at": r.created_at,
                    }
                )
                out.append(merged)
                replaced = merged
            else:
                out.append(r)
        if replaced is None:
            return None
        self.save_all(out)
        return replaced

    def delete(self, record_id: str) -> bool:
        records = self.load_all(include_excluded=True)
        kept = [r for r in records if r.record_id != record_id]
        if len(kept) == len(records):
            return False
        self.save_all(kept)
        return True

    def filter_by_stage(
        self,
        stage_id_or_code: str,
        *,
        include_excluded: bool = False,
    ) -> list[ClearRecord]:
        q = stage_id_or_code.strip().lower()
        return [
            r
            for r in self.load_all(include_excluded=include_excluded)
            if r.stage_id.lower() == q or r.stage_code.lower() == q
        ]

    # ------------------------------------------------------------------ Bundle Export & Import
    def export_bundle(
        self,
        out_path: Path,
        *,
        contributor_id: str | None = None,
        include_all_trusted: bool = False,
    ) -> ClearRecordBundle:
        """Export a SHA-256 verified portable JSON bundle for sharing with other contributors."""
        self._ensure_legacy_migrated()
        if include_all_trusted:
            recs = self.load_all(include_excluded=False)
            cid_label = "trusted_community"
            cname_label = "신뢰 통합 데이터셋"
        elif contributor_id is not None:
            cid_label = sanitize_contributor_id(contributor_id, fallback="local")
            recs = self.load_all(include_excluded=True, contributor_id=cid_label)
            ent = self.get_contributor_trust(cid_label)
            cname_label = ent.display_name or cid_label
        else:
            if self._sharded:
                prof = self.get_local_profile()
                cid_label = prof.contributor_id
                cname_label = prof.display_name
                recs = self.load_all(include_excluded=True, contributor_id=cid_label)
            else:
                recs = self.load_all(include_excluded=True)
                cid_label = recs[0].contributor_id if recs else "local"
                cname_label = recs[0].contributor_name if recs else "내 기기"

        bundle = ClearRecordBundle(
            contributor_id=cid_label,
            contributor_name=cname_label,
            record_count=len(recs),
            sha256=ClearRecordBundle.compute_records_sha256(recs),
            records=recs,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
        return bundle

    def import_bundle(
        self,
        in_path: Path,
        *,
        contributor_override: str | None = None,
        contributor_name_override: str | None = None,
        default_status: ContributorStatus = "trusted",
        allow_blocked: bool = False,
    ) -> ImportReport:
        """Import a `ClearRecordBundle` JSON, legacy JSON array, or raw contributor `.jsonl` shard.

        - Verifies SHA-256 checksum for `ClearRecordBundle` packages.
        - Rejects records from `blocked` contributors unless `allow_blocked=True`.
        - Deduplicates by `record_id` and `(contributor_id, content_hash)`.
        - Stamps `import_batch_id` onto imported records so the entire batch can be rolled back.
        """
        self._ensure_legacy_migrated()
        raw_text = in_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            raise ValueError(f"비어 있는 파일입니다: {in_path.name}")

        integrity_verified = False
        bundle_cid: str | None = None
        bundle_cname: str | None = None
        parsed_records: list[ClearRecord] = []

        if in_path.suffix.lower() == ".jsonl":
            fallback_cid = sanitize_contributor_id(in_path.stem, fallback="external")
            for ln in raw_text.splitlines():
                s = ln.strip()
                if not s:
                    continue
                rec = ClearRecord.model_validate_json(s)
                if rec.contributor_id in ("", "local"):
                    rec = rec.model_copy(update={"contributor_id": fallback_cid})
                parsed_records.append(rec)
            bundle_cid = fallback_cid
        else:
            raw_obj = json.loads(raw_text)
            if isinstance(raw_obj, dict) and "records" in raw_obj and "schema_version" in raw_obj:
                bundle = ClearRecordBundle.model_validate(raw_obj)
                if not bundle.verify_integrity():
                    raise ValueError(
                        f"번들 무결성(SHA-256) 검증 실패: 파일이 손상되었거나 변조되었습니다 ({in_path.name})."
                    )
                integrity_verified = True
                bundle_cid = bundle.contributor_id
                bundle_cname = bundle.contributor_name
                parsed_records = list(bundle.records)
            else:
                items = raw_obj if isinstance(raw_obj, list) else [raw_obj]
                fallback_cid = sanitize_contributor_id(in_path.stem, fallback="external")
                for item in items:
                    rec = ClearRecord.model_validate(item)
                    if rec.contributor_id in ("", "local"):
                        rec = rec.model_copy(update={"contributor_id": fallback_cid})
                    parsed_records.append(rec)
                bundle_cid = fallback_cid

        existing = self.load_all(include_excluded=True)
        seen_ids = {r.record_id for r in existing}
        seen_hashes = {
            (sanitize_contributor_id(r.contributor_id, fallback="local"), r.content_hash())
            for r in existing
        }
        reg = self.load_trust_registry()
        batch_id = f"imp_{uuid.uuid4().hex[:8]}"

        imported_cnt = 0
        skipped_dups = 0
        rejected_blocked = 0
        touched_cids: list[str] = []
        quarantined_cids: list[str] = []

        for rec in parsed_records:
            raw_cid = contributor_override or (
                rec.contributor_id if rec.contributor_id not in ("", "local") else (bundle_cid or "external")
            )
            cid = sanitize_contributor_id(raw_cid, fallback="external")
            cname = (
                contributor_name_override
                or rec.contributor_name
                or (bundle_cname if bundle_cid and sanitize_contributor_id(bundle_cid) == cid else "")
                or cid
            )

            existing_trust = reg.entries.get(cid)
            if existing_trust is not None and existing_trust.status == "blocked" and not allow_blocked:
                rejected_blocked += 1
                continue

            chash = rec.content_hash()
            if rec.record_id in seen_ids or (cid, chash) in seen_hashes:
                skipped_dups += 1
                continue

            stamped = rec.model_copy(
                update={
                    "contributor_id": cid,
                    "contributor_name": cname,
                    "import_batch_id": batch_id,
                }
            )
            self._append_to_shard(stamped)
            seen_ids.add(stamped.record_id)
            seen_hashes.add((cid, chash))
            imported_cnt += 1
            if cid not in touched_cids:
                touched_cids.append(cid)

            if cid not in reg.entries:
                reg.entries[cid] = ContributorTrustEntry(
                    contributor_id=cid,
                    display_name=cname,
                    status=default_status,
                    trust_weight=1.0,
                    reason=("외부 임포트 (검토 대기 격리)" if default_status == "quarantined" else ""),
                )
            elif cname and reg.entries[cid].display_name == cid:
                reg.entries[cid].display_name = cname

            if reg.entries[cid].status == "quarantined" and cid not in quarantined_cids:
                quarantined_cids.append(cid)

        if imported_cnt > 0 or rejected_blocked > 0:
            reg.import_batches.append(
                ImportBatchLog(
                    batch_id=batch_id,
                    contributor_ids=touched_cids,
                    source_file=in_path.name,
                    imported_count=imported_cnt,
                    skipped_duplicates=skipped_dups,
                    rejected_blocked=rejected_blocked,
                )
            )
            self.save_trust_registry(reg)

        bits = [f"임포트 {imported_cnt}건"]
        if skipped_dups > 0:
            bits.append(f"중복 스킵 {skipped_dups}건")
        if rejected_blocked > 0:
            bits.append(f"차단 제출자 거부 {rejected_blocked}건")
        if quarantined_cids:
            bits.append(f"격리 대기 {len(quarantined_cids)}명")
        if integrity_verified:
            bits.append("SHA-256 검증됨")
        summary_kr = " · ".join(bits)

        return ImportReport(
            batch_id=batch_id,
            contributor_ids=touched_cids,
            imported_count=imported_cnt,
            skipped_duplicates=skipped_dups,
            rejected_blocked=rejected_blocked,
            quarantined_contributors=quarantined_cids,
            integrity_verified=integrity_verified,
            summary_kr=summary_kr,
        )

    def import_json(self, json_path: Path) -> int:
        """Backwards-compatible wrapper returning imported record count."""
        return self.import_bundle(json_path).imported_count

    # ------------------------------------------------------------------ Contributor Listing & Anomaly Audit
    def list_contributors(
        self,
        *,
        outlier_checker: Callable[[ClearRecord], bool] | None = None,
    ) -> list[ContributorStatsSummary]:
        """List all known contributors with shard stats, trust status & anomaly/contradiction audit."""
        self._ensure_legacy_migrated()
        reg = self.load_trust_registry()
        all_recs = self.load_all(include_excluded=True)

        by_cid: dict[str, list[ClearRecord]] = {}
        for r in all_recs:
            cid = sanitize_contributor_id(r.contributor_id, fallback="local")
            by_cid.setdefault(cid, []).append(r)

        all_cids = sorted(set(by_cid.keys()) | set(reg.entries.keys()))
        summaries: list[ContributorStatsSummary] = []

        for cid in all_cids:
            recs = by_cid.get(cid, [])
            ent = self.get_contributor_trust(cid, registry=reg)
            dname = ent.display_name
            if (not dname or dname == cid) and recs:
                for r in reversed(recs):
                    if r.contributor_name:
                        dname = r.contributor_name
                        break
            clears = sum(1 for r in recs if r.cleared)
            fails = len(recs) - clears
            stages = len({r.stage_id for r in recs})
            latest = max((r.created_at for r in recs), default="")

            # 1) Self-contradictions: identical (stage_id, squad_signature) logged as BOTH cleared & failed!
            outcomes_by_sig: dict[tuple[str, tuple[tuple[str, int, int, int], ...]], set[bool]] = {}
            for r in recs:
                outcomes_by_sig.setdefault((r.stage_id, r.squad_signature()), set()).add(r.cleared)
            contradictions = sum(1 for s_out in outcomes_by_sig.values() if len(s_out) > 1)

            # 2) Optional physics-prior / model outlier check
            outliers = 0
            if outlier_checker is not None:
                for r in recs:
                    try:
                        if outlier_checker(r):
                            outliers += 1
                    except Exception:
                        pass

            # Compute normalized suspicion score (0.0 = clean, 1.0 = highly suspicious)
            n = max(1, len(recs))
            susp_raw = (contradictions * 0.45 + outliers * 0.35) / max(1.0, n * 0.5)
            susp_score = round(min(1.0, susp_raw), 3) if recs else 0.0
            if contradictions >= 2 or susp_score >= 0.55:
                susp_label = "의심 높음"
            elif contradictions >= 1 or outliers >= 1 or susp_score >= 0.25:
                susp_label = "검토 권장"
            else:
                susp_label = "정상"

            summaries.append(
                ContributorStatsSummary(
                    contributor_id=cid,
                    display_name=dname or cid,
                    status=ent.status,
                    trust_weight=ent.trust_weight,
                    reason=ent.reason,
                    shard_path=str(self.shard_path_for(cid)),
                    total_records=len(recs),
                    clear_count=clears,
                    fail_count=fails,
                    unique_stages=stages,
                    self_contradictions=contradictions,
                    physics_outliers=outliers,
                    suspect_score=susp_score,
                    suspect_label=susp_label,
                    latest_record_at=latest,
                )
            )

        # Sort: local profile first, then trusted, then quarantined/blocked, by record count desc
        local_cid = self.get_local_profile().contributor_id if self._sharded else ""
        status_rank = {"trusted": 0, "quarantined": 1, "blocked": 2}
        summaries.sort(
            key=lambda s: (0 if s.contributor_id == local_cid else 1, status_rank.get(s.status, 3), -s.total_records, s.contributor_id)
        )
        return summaries

    @staticmethod
    def _squad_dominates(strong: ClearRecord, weak: ClearRecord) -> bool:
        """True if `strong` contains every `(char_id, skill_slot)` of `weak` at >= `(phase, level)`."""
        s_map: dict[tuple[str, int], tuple[int, int]] = {}
        for m in strong.squad:
            key = (m.char_id, m.skill_slot)
            cur = (m.phase, m.level)
            if key not in s_map or cur > s_map[key]:
                s_map[key] = cur
        for wm in weak.squad:
            key = (wm.char_id, wm.skill_slot)
            if key not in s_map or s_map[key] < (wm.phase, wm.level):
                return False
        return True

    def audit_records(
        self,
        *,
        prob_evaluator: Callable[[ClearRecord], float | None] | None = None,
        valid_char_ids: set[str] | None = None,
        include_excluded: bool = True,
    ) -> dict[str, RecordAuditFinding]:
        """Audit every individual record for contradictions, subset counterexamples, outliers & schema anomalies."""
        records = self.load_all(include_excluded=include_excluded)
        reasons_map: dict[str, list[str]] = {r.record_id: [] for r in records}
        ce_map: dict[str, list[str]] = {r.record_id: [] for r in records}
        sev_rank: dict[str, int] = {r.record_id: 0 for r in records}  # 0=ok, 1=warn, 2=error
        badge_map: dict[str, str] = {r.record_id: "정상" for r in records}
        prob_map: dict[str, float | None] = {r.record_id: None for r in records}

        def _flag(rid: str, rank: int, badge: str, reason: str, ce_id: str | None = None) -> None:
            reasons_map[rid].append(reason)
            if ce_id and ce_id not in ce_map[rid]:
                ce_map[rid].append(ce_id)
            if rank > sev_rank[rid]:
                sev_rank[rid] = rank
                badge_map[rid] = badge

        # 1) Per-stage pairwise contradiction & monotonicity counterexample detection
        by_stage: dict[tuple[str, bool], list[ClearRecord]] = {}
        for r in records:
            by_stage.setdefault((r.stage_id, r.challenge_mode), []).append(r)

        for (_sid, _cm), grp in by_stage.items():
            clears = [r for r in grp if r.cleared]
            fails = [r for r in grp if not r.cleared]
            for c_rec in clears:
                c_sig = c_rec.squad_signature()
                for f_rec in fails:
                    if c_sig == f_rec.squad_signature():
                        _flag(
                            c_rec.record_id,
                            2,
                            "동일 모순",
                            f"동일 편성이 실패 기록 [{f_rec.record_id}]과 충돌합니다.",
                            ce_id=f_rec.record_id,
                        )
                        _flag(
                            f_rec.record_id,
                            2,
                            "동일 모순",
                            f"동일 편성이 성공 기록 [{c_rec.record_id}]과 충돌합니다.",
                            ce_id=c_rec.record_id,
                        )
                    elif self._squad_dominates(f_rec, c_rec):
                        # Weaker/subset squad cleared, yet strictly stronger/superset squad failed -> proven counterexample!
                        _flag(
                            f_rec.record_id,
                            2,
                            "반례 존재",
                            f"하위/소수 편성 [{c_rec.record_id}] ({len(c_rec.squad)}명)이 이미 성공했습니다 (단조성 반례).",
                            ce_id=c_rec.record_id,
                        )
                        _flag(
                            c_rec.record_id,
                            2,
                            "반례 존재",
                            f"상위 편성 [{f_rec.record_id}] ({len(f_rec.squad)}명)이 실패로 기록되어 있습니다 (단조성 반례).",
                            ce_id=f_rec.record_id,
                        )

        # 2) Schema / data integrity checks + optional model/physics probability outlier check
        for r in records:
            if r.cleared and r.stars == 0:
                _flag(r.record_id, 1, "데이터 이상", "성공 기록인데 별점이 0★로 저장되어 있습니다.")
            elif (not r.cleared) and r.stars > 0:
                _flag(r.record_id, 1, "데이터 이상", f"실패 기록인데 별점이 {r.stars}★로 저장되어 있습니다.")

            seen_chars: set[str] = set()
            dup_chars: list[str] = []
            unknown_chars: list[str] = []
            for m in r.squad:
                if m.char_id in seen_chars:
                    dup_chars.append(m.char_id)
                seen_chars.add(m.char_id)
                if valid_char_ids is not None and m.char_id not in valid_char_ids:
                    unknown_chars.append(m.char_id)
            if dup_chars:
                _flag(r.record_id, 1, "데이터 이상", f"편성에 중복 오퍼레이터가 있습니다: {', '.join(dup_chars)}")
            if unknown_chars:
                _flag(r.record_id, 1, "데이터 이상", f"알 수 없는 오퍼레이터 ID: {', '.join(unknown_chars)}")

            if prob_evaluator is not None:
                try:
                    p = prob_evaluator(r)
                except Exception:
                    p = None
                prob_map[r.record_id] = p
                if p is not None:
                    if r.cleared and p < 0.18:
                        _flag(
                            r.record_id,
                            1,
                            "물리 괴리",
                            f"부정확 의심: 물리/모델 예측 클리어 확률이 {p*100:.0f}%인데 성공으로 기록됨.",
                        )
                    elif (not r.cleared) and p > 0.85:
                        _flag(
                            r.record_id,
                            1,
                            "물리 괴리",
                            f"부정확 의심: 물리/모델 예측 클리어 확률이 {p*100:.0f}%인데 실패로 기록됨.",
                        )

        sev_names: dict[int, Literal["ok", "warn", "error"]] = {0: "ok", 1: "warn", 2: "error"}
        return {
            r.record_id: RecordAuditFinding(
                record_id=r.record_id,
                severity=sev_names[sev_rank[r.record_id]],
                badge=badge_map[r.record_id],
                reasons=tuple(reasons_map[r.record_id]),
                counterexample_ids=tuple(ce_map[r.record_id]),
                predicted_prob=prob_map[r.record_id],
            )
            for r in records
        }
