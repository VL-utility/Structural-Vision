"""Strict readers and resumable import for predecessor VL storage formats.

The reader imports the on-disk format from The Virtual Layer's vl.store:
structural_memory.jsonl plus DiskPageSpace .vlpage files. Imported records
remain archival source records; their legacy epistemic flag is not silently
promoted into a Structural Vision Ground admission.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Mapping

from .contracts import canonical_bytes, canonical_digest
from .memory import MemoryConflict, MemoryIntegrityError, PersistentStructuralMemory
from .storage import StorageIntegrityError, strict_json

VL_LEDGER_RECORD_SCHEMA = "vl.structural-memory.v1"
VL_PAGE_SCHEMA = "vl.m1-page.v1"
VL_MIGRATION_SCHEMA = "structural-vision.legacy-vl-store-migration.v1"
VL_IMPORTED_RECORD_SCHEMA = "structural-vision.legacy-vl-memory-record.v1"
VL_PAGE_MAP_SCHEMA = "structural-vision.legacy-vl-page-map.v1"
VL_IMPORT_NAMESPACE = "legacy/vl-store-v1"
VL_PAGE_SIZE = 4096
_HEX = frozenset("0123456789abcdef")


class LegacyMigrationError(ValueError):
    """A predecessor store is malformed, incomplete, or fails its identity checks."""


@dataclass(frozen=True, slots=True)
class _LegacyRecord:
    line_number: int
    raw_line: bytes
    value: dict[str, Any]
    core_bytes: bytes


@dataclass(frozen=True, slots=True)
class LegacyMigrationReport:
    """Deterministic outcome for one imported VL v1 storage bundle."""

    source_format: str
    source_digest: str
    source_ledger_sha256: str
    record_count: int
    unique_page_count: int
    page_payload_bytes: int
    record_payload_bytes: int
    migration_key: str
    report_digest: str

    SCHEMA = VL_MIGRATION_SCHEMA

    def __post_init__(self) -> None:
        for name in (
            "record_count", "unique_page_count", "page_payload_bytes",
            "record_payload_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise LegacyMigrationError(f"{name} must be a non-negative integer")
        _require_digest(self.source_digest, "source_digest")
        _require_digest(self.source_ledger_sha256, "source_ledger_sha256")
        if self.source_format != "vl.store.PersistentStructuralMemory+DiskPageSpace":
            raise LegacyMigrationError("unsupported legacy source format")
        if type(self.migration_key) is not str or not self.migration_key.strip() or chr(0) in self.migration_key:
            raise LegacyMigrationError("migration_key must be a non-empty memory key")
        _require_digest(self.report_digest, "report_digest")
        if self.report_digest != canonical_digest(self.SCHEMA, self.payload_dict()):
            raise LegacyMigrationError("legacy migration report digest mismatch")

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "source_format": self.source_format,
            "source_digest": self.source_digest,
            "source_ledger_sha256": self.source_ledger_sha256,
            "record_count": self.record_count,
            "unique_page_count": self.unique_page_count,
            "page_payload_bytes": self.page_payload_bytes,
            "record_payload_bytes": self.record_payload_bytes,
            "migration_key": self.migration_key,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload_dict(), "report_digest": self.report_digest}

    @classmethod
    def create(
        cls,
        *,
        source_digest: str,
        source_ledger_sha256: str,
        record_count: int,
        unique_page_count: int,
        page_payload_bytes: int,
        record_payload_bytes: int,
        migration_key: str,
    ) -> "LegacyMigrationReport":
        body = {
            "schema": cls.SCHEMA,
            "source_format": "vl.store.PersistentStructuralMemory+DiskPageSpace",
            "source_digest": source_digest,
            "source_ledger_sha256": source_ledger_sha256,
            "record_count": record_count,
            "unique_page_count": unique_page_count,
            "page_payload_bytes": page_payload_bytes,
            "record_payload_bytes": record_payload_bytes,
            "migration_key": migration_key,
        }
        return cls(
            source_format=body["source_format"],
            source_digest=source_digest,
            source_ledger_sha256=source_ledger_sha256,
            record_count=record_count,
            unique_page_count=unique_page_count,
            page_payload_bytes=page_payload_bytes,
            record_payload_bytes=record_payload_bytes,
            migration_key=migration_key,
            report_digest=canonical_digest(cls.SCHEMA, body),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LegacyMigrationReport":
        expected = {
            "schema", "source_format", "source_digest", "source_ledger_sha256",
            "record_count", "unique_page_count", "page_payload_bytes",
            "record_payload_bytes", "migration_key", "report_digest",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise LegacyMigrationError("legacy migration receipt fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise LegacyMigrationError("unsupported legacy migration receipt schema")
        report = cls.create(
            source_digest=payload["source_digest"],
            source_ledger_sha256=payload["source_ledger_sha256"],
            record_count=payload["record_count"],
            unique_page_count=payload["unique_page_count"],
            page_payload_bytes=payload["page_payload_bytes"],
            record_payload_bytes=payload["record_payload_bytes"],
            migration_key=payload["migration_key"],
        )
        if report.to_dict() != dict(payload):
            raise LegacyMigrationError("legacy migration receipt digest or totals are invalid")
        return report


def _require_digest(value: Any, label: str) -> str:
    if type(value) is not str or len(value) != 64 or any(ch not in _HEX for ch in value):
        raise LegacyMigrationError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _legacy_page_digest(payload: bytes) -> str:
    if type(payload) is not bytes or len(payload) > VL_PAGE_SIZE:
        raise LegacyMigrationError("legacy M1 page payload exceeds 4096 bytes")
    padded = payload + b"\x00" * (VL_PAGE_SIZE - len(payload))
    return canonical_digest(
        VL_PAGE_SCHEMA,
        {"len": len(payload), "raw_sha256": hashlib.sha256(padded).hexdigest()},
    )


def _read_legacy_page(page_root: Path, digest: str) -> bytes:
    _require_digest(digest, "legacy page digest")
    pages_root = page_root / "pages"
    digest_root = pages_root / digest[:2]
    path = digest_root / f"{digest}.vlpage"
    if pages_root.is_symlink() or digest_root.is_symlink() or path.is_symlink() or not path.is_file():
        raise LegacyMigrationError(f"legacy M1 page is missing or is a symlink: {digest}")
    raw = path.read_bytes()
    if len(raw) < 4:
        raise LegacyMigrationError(f"legacy M1 page is truncated: {digest}")
    length = struct.unpack_from("<I", raw, 0)[0]
    if length > VL_PAGE_SIZE or len(raw) != 4 + length:
        raise LegacyMigrationError(f"legacy M1 page has an invalid length header: {digest}")
    payload = raw[4:]
    if _legacy_page_digest(payload) != digest:
        raise LegacyMigrationError(f"legacy M1 page digest mismatch: {digest}")
    return payload


def _parse_ledger(path: Path) -> tuple[bytes, list[_LegacyRecord], set[str]]:
    if path.is_symlink() or not path.is_file():
        raise LegacyMigrationError("source structural_memory.jsonl is missing or is a symlink")
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise LegacyMigrationError("legacy structural-memory ledger has an incomplete final line")
    records: list[_LegacyRecord] = []
    required = {
        "digest", "law_family", "page_digests", "record_id",
        "signature_key", "spec", "status",
    }
    page_digests: set[str] = set()
    for line_number, line in enumerate(raw.splitlines(keepends=True), start=1):
        if not line.endswith(b"\n") or line == b"\n":
            raise LegacyMigrationError(f"legacy ledger line {line_number} is empty or incomplete")
        payload_bytes = line[:-1]
        try:
            record = strict_json(payload_bytes, label=f"legacy ledger line {line_number}")
        except StorageIntegrityError as exc:
            raise LegacyMigrationError(str(exc)) from exc
        if not isinstance(record, dict) or set(record) != required:
            raise LegacyMigrationError(f"legacy ledger line {line_number} has an unsupported field set")
        if canonical_bytes(record) != payload_bytes:
            raise LegacyMigrationError(f"legacy ledger line {line_number} is not canonical JSON")

        record_id = record["record_id"]
        law_family = record["law_family"]
        status = record["status"]
        spec = record["spec"]
        signature_key = record["signature_key"]
        page_list = record["page_digests"]
        if type(record_id) is not str or not record_id.strip():
            raise LegacyMigrationError(f"legacy ledger line {line_number} has an invalid record_id")
        if type(law_family) is not str or not law_family.strip():
            raise LegacyMigrationError(f"legacy ledger line {line_number} has an invalid law_family")
        # vl.store only writes this ledger after EpistemicStatus.require_certified().
        # Preserve this historical status, but never interpret it as a new Ground.
        if status != "certified_ground":
            raise LegacyMigrationError(f"legacy ledger line {line_number} is not CERTIFIED_GROUND")
        if law_family in {"tape", "fitted", "raw_tape"}:
            raise LegacyMigrationError(f"legacy ledger line {line_number} uses a refused law family")
        if not isinstance(spec, dict):
            raise LegacyMigrationError(f"legacy ledger line {line_number} spec must be an object")
        if signature_key is not None and type(signature_key) is not str:
            raise LegacyMigrationError(f"legacy ledger line {line_number} signature_key is invalid")
        if not isinstance(page_list, list):
            raise LegacyMigrationError(f"legacy ledger line {line_number} page_digests must be an array")
        for page_digest in page_list:
            page_digests.add(_require_digest(page_digest, f"line {line_number} page digest"))

        digest_body = {
            "law_family": law_family,
            "record_id": record_id,
            "spec": spec,
            "status": status,
        }
        try:
            expected_digest = canonical_digest(VL_LEDGER_RECORD_SCHEMA, digest_body)
        except (TypeError, ValueError) as exc:
            raise LegacyMigrationError(f"legacy ledger line {line_number} has invalid canonical fields") from exc
        if record["digest"] != expected_digest:
            raise LegacyMigrationError(f"legacy ledger record digest mismatch at line {line_number}")

        core = {
            "digest": expected_digest,
            "law_family": law_family,
            "record_id": record_id,
            "spec": spec,
            "status": status,
        }
        records.append(
            _LegacyRecord(
                line_number=line_number,
                raw_line=payload_bytes,
                value=record,
                core_bytes=canonical_bytes(core),
            )
        )
    return raw, records, page_digests


def _put_immutable(
    target: PersistentStructuralMemory,
    key: str,
    value: dict[str, Any],
) -> None:
    """Idempotently publish one deterministic migration object by CAS."""
    try:
        existing = target.get(key)
    except KeyError:
        try:
            target.put(key, value, expected_revision=0)
            return
        except MemoryConflict:
            existing = target.get(key)
    if existing != value:
        raise MemoryIntegrityError(f"conflicting object already exists at migration key {key!r}")


def migrate_vl_store_v1(
    source_memory_root: str | Path,
    target: PersistentStructuralMemory,
    *,
    page_store_root: str | Path | None = None,
    namespace: str = VL_IMPORT_NAMESPACE,
) -> LegacyMigrationReport:
    """Verify and resumably import a vl.store v1 memory ledger and M1 page store.

    source_memory_root contains structural_memory.jsonl. page_store_root is
    the DiskPageSpace root containing pages/<prefix>/<digest>.vlpage; it
    defaults to source_memory_root. The source must remain offline/immutable
    for the duration of the import.

    A source record with page_digests must have its complete matching M1 page
    blob available. Each source record is preserved as an inert archival
    object; the import does not re-run or grant the old system's Ground status.
    """
    if not isinstance(target, PersistentStructuralMemory):
        raise TypeError("target must be a PersistentStructuralMemory")
    if type(namespace) is not str or not namespace.strip() or "\x00" in namespace:
        raise LegacyMigrationError("namespace must be a non-empty memory-key prefix")
    source_root = Path(source_memory_root)
    page_root = source_root if page_store_root is None else Path(page_store_root)
    ledger_bytes, records, page_digests = _parse_ledger(source_root / "structural_memory.jsonl")

    # Verify the complete M1 page set and every per-record reconstruction before
    # touching the destination. This is a read-only preflight pass.
    verified_pages: dict[str, bytes] = {}
    for digest in sorted(page_digests):
        verified_pages[digest] = _read_legacy_page(page_root, digest)
    if page_digests:
        for record in records:
            if not record.value["page_digests"]:
                continue
            ordered_pages = [verified_pages[digest] for digest in record.value["page_digests"]]
            expected_page_count = (len(record.core_bytes) + VL_PAGE_SIZE - 1) // VL_PAGE_SIZE
            if len(ordered_pages) != expected_page_count:
                raise LegacyMigrationError(f"legacy page count does not match record at line {record.line_number}")
            for index, payload in enumerate(ordered_pages):
                expected_length = min(VL_PAGE_SIZE, len(record.core_bytes) - index * VL_PAGE_SIZE)
                if len(payload) != expected_length:
                    raise LegacyMigrationError(f"legacy page length does not match record at line {record.line_number}")
            if b"".join(ordered_pages) != record.core_bytes:
                raise LegacyMigrationError(f"legacy page reconstruction differs from ledger record at line {record.line_number}")

    ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()
    source_digest = canonical_digest(
        VL_MIGRATION_SCHEMA,
        {
            "source_format": "vl.store.PersistentStructuralMemory+DiskPageSpace",
            "ledger_sha256": ledger_sha,
            "legacy_page_digests": sorted(page_digests),
        },
    )
    migration_key = f"{namespace}/{source_digest}"
    page_payload_bytes = sum(len(value) for value in verified_pages.values())
    record_payload_bytes = sum(len(record.core_bytes) for record in records)

    # Old and new M1 page digest domains are different by design. Store each
    # payload through the destination CAS and persist the explicit translation.
    target_page_map: dict[str, dict[str, Any]] = {}
    for digest, payload in sorted(verified_pages.items()):
        blob_ref = target.store_blob(payload)
        mapping = {
            "schema": VL_PAGE_MAP_SCHEMA,
            "source_format": VL_PAGE_SCHEMA,
            "source_digest": digest,
            "byte_length": len(payload),
            "target_blob": blob_ref.to_dict(),
        }
        _put_immutable(target, f"{migration_key}/pages/{digest}", mapping)
        target_page_map[digest] = blob_ref.to_dict()

    for record in records:
        entry_blob = target.store_blob(record.core_bytes)
        imported = {
            "schema": VL_IMPORTED_RECORD_SCHEMA,
            "source_format": "vl.store.PersistentStructuralMemory",
            "source_line": record.line_number,
            "source_line_sha256": hashlib.sha256(record.raw_line).hexdigest(),
            "source_ledger_sha256": ledger_sha,
            "legacy_record": record.value,
            "legacy_core_blob": entry_blob.to_dict(),
            "legacy_page_map": [
                {"source_digest": digest, "target_blob": target_page_map[digest]}
                for digest in record.value["page_digests"]
            ],
            "epistemic_treatment": "archival_only_not_re_admitted",
        }
        _put_immutable(target, f"{migration_key}/records/{record.line_number:012d}", imported)

    report = LegacyMigrationReport.create(
        source_digest=source_digest,
        source_ledger_sha256=ledger_sha,
        record_count=len(records),
        unique_page_count=len(verified_pages),
        page_payload_bytes=page_payload_bytes,
        record_payload_bytes=record_payload_bytes,
        migration_key=migration_key,
    )
    _put_immutable(target, f"{migration_key}/receipt", report.to_dict())
    return LegacyMigrationReport.from_dict(target.get(f"{migration_key}/receipt"))


MAILCPU_REGISTRY_SCHEMA = "mailcpu.structural-memory-registry.v1"
MAILCPU_PAGE_BACKING_KIND = "structural_memory_page_backing"
MAILCPU_PAGE_BACKING_VERSION = 1
MAILCPU_CHECKPOINT_FORMAT = "mailcpu-checkpoint-v1"
MAILCPU_ARCHIVE_SCHEMA = "structural-vision.legacy-mailcpu-checkpoint-archive.v1"
MAILCPU_IMPORT_NAMESPACE = "legacy/mailcpu-checkpoint-v1"


@dataclass(frozen=True, slots=True)
class MailCPUCheckpointMigrationReport:
    """Digest-bound report for an archived E-CPU checkpoint and its structural-memory evidence."""

    source_digest: str
    checkpoint_digest: str
    checkpoint_sha256: str
    journal_head: str
    journal_event_count: int
    proposal_count: int
    admitted_count: int
    page_reference_count: int
    local_page_count: int
    local_page_bytes: int
    migration_key: str
    report_digest: str

    SCHEMA = MAILCPU_ARCHIVE_SCHEMA

    def __post_init__(self) -> None:
        for name in (
            "journal_event_count", "proposal_count", "admitted_count",
            "page_reference_count", "local_page_count", "local_page_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise LegacyMigrationError(f"{name} must be a non-negative integer")
        for name in ("source_digest", "checkpoint_digest", "checkpoint_sha256", "journal_head", "report_digest"):
            _require_digest(getattr(self, name), name)
        if type(self.migration_key) is not str or not self.migration_key.strip() or chr(0) in self.migration_key:
            raise LegacyMigrationError("migration_key must be a non-empty memory key")
        if self.admitted_count > self.proposal_count:
            raise LegacyMigrationError("admitted_count cannot exceed proposal_count")
        if self.report_digest != canonical_digest(self.SCHEMA, self.payload_dict()):
            raise LegacyMigrationError("MailCPU checkpoint migration report digest mismatch")

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "source_format": MAILCPU_CHECKPOINT_FORMAT,
            "source_digest": self.source_digest,
            "checkpoint_digest": self.checkpoint_digest,
            "checkpoint_sha256": self.checkpoint_sha256,
            "journal_head": self.journal_head,
            "journal_event_count": self.journal_event_count,
            "proposal_count": self.proposal_count,
            "admitted_count": self.admitted_count,
            "page_reference_count": self.page_reference_count,
            "local_page_count": self.local_page_count,
            "local_page_bytes": self.local_page_bytes,
            "migration_key": self.migration_key,
            "activation": "archival_only_host_policy_not_rebound",
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload_dict(), "report_digest": self.report_digest}

    @classmethod
    def create(cls, **values: Any) -> "MailCPUCheckpointMigrationReport":
        body = {
            "schema": cls.SCHEMA,
            "source_format": MAILCPU_CHECKPOINT_FORMAT,
            **values,
            "activation": "archival_only_host_policy_not_rebound",
        }
        return cls(
            source_digest=values["source_digest"],
            checkpoint_digest=values["checkpoint_digest"],
            checkpoint_sha256=values["checkpoint_sha256"],
            journal_head=values["journal_head"],
            journal_event_count=values["journal_event_count"],
            proposal_count=values["proposal_count"],
            admitted_count=values["admitted_count"],
            page_reference_count=values["page_reference_count"],
            local_page_count=values["local_page_count"],
            local_page_bytes=values["local_page_bytes"],
            migration_key=values["migration_key"],
            report_digest=canonical_digest(cls.SCHEMA, body),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MailCPUCheckpointMigrationReport":
        expected = {
            "schema", "source_format", "source_digest", "checkpoint_digest",
            "checkpoint_sha256", "journal_head", "journal_event_count",
            "proposal_count", "admitted_count", "page_reference_count",
            "local_page_count", "local_page_bytes", "migration_key",
            "activation", "report_digest",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise LegacyMigrationError("MailCPU checkpoint migration receipt fields are invalid")
        if (
            payload["schema"] != cls.SCHEMA
            or payload["source_format"] != MAILCPU_CHECKPOINT_FORMAT
            or payload["activation"] != "archival_only_host_policy_not_rebound"
        ):
            raise LegacyMigrationError("unsupported MailCPU checkpoint migration receipt")
        report = cls.create(**{
            name: payload[name]
            for name in (
                "source_digest", "checkpoint_digest", "checkpoint_sha256",
                "journal_head", "journal_event_count", "proposal_count",
                "admitted_count", "page_reference_count", "local_page_count",
                "local_page_bytes", "migration_key",
            )
        })
        if report.to_dict() != dict(payload):
            raise LegacyMigrationError("MailCPU migration receipt digest or totals are invalid")
        return report


def _mailcpu_canonical_bytes(value: Any) -> bytes:
    """Match E-CPU's json.dumps(sort_keys=True, separators=(',', ':')) profile (ASCII escaping enabled)."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise LegacyMigrationError("MailCPU checkpoint contains non-canonical JSON data") from exc


def _validate_mailcpu_journal(payload: Any) -> tuple[list[dict[str, Any]], str, set[str], set[str]]:
    if not isinstance(payload, list):
        raise LegacyMigrationError("MailCPU event journal must be an array")
    previous = "0" * 64
    proposals: set[str] = set()
    admissions: set[str] = set()
    seen_proposals: set[str] = set()
    seen_admissions: set[str] = set()
    normalized: list[dict[str, Any]] = []
    structural_kinds = {
        "structural_memory.propose",
        "structural_memory.admit",
        "structural_memory.read",
        "structural_memory.read_revision",
        "structural_memory.read_revision_range",
    }
    for index, record in enumerate(payload, start=1):
        required = {"sequence", "kind", "payload", "previous_digest", "digest"}
        if not isinstance(record, dict) or set(record) != required:
            raise LegacyMigrationError(f"MailCPU journal record {index} has invalid fields")
        sequence = record["sequence"]
        kind = record["kind"]
        event_payload = record["payload"]
        previous_digest = record["previous_digest"]
        digest = record["digest"]
        if type(sequence) is not int or sequence != index:
            raise LegacyMigrationError(f"MailCPU journal sequence is invalid at record {index}")
        if type(kind) is not str or not kind:
            raise LegacyMigrationError(f"MailCPU journal kind is invalid at record {index}")
        if not isinstance(event_payload, dict):
            raise LegacyMigrationError(f"MailCPU journal payload is invalid at record {index}")
        if _require_digest(previous_digest, f"journal record {index} previous_digest") != previous:
            raise LegacyMigrationError(f"MailCPU journal chain link is invalid at record {index}")
        _require_digest(digest, f"journal record {index} digest")
        canonical = _mailcpu_canonical_bytes({
            "kind": kind,
            "payload": event_payload,
            "previous_digest": previous_digest,
            "sequence": sequence,
        })
        expected = hashlib.sha256(bytes.fromhex(previous) + canonical).hexdigest()
        if digest != expected:
            raise LegacyMigrationError(f"MailCPU journal digest mismatch at record {index}")
        if kind.startswith("structural_memory."):
            if kind not in structural_kinds:
                raise LegacyMigrationError(f"unknown MailCPU structural-memory event {kind!r}")
            if kind in {"structural_memory.propose", "structural_memory.admit"}:
                if set(event_payload) != {
                    "proposal_id", "memory_id", "revision", "spec_digest", "certificate_digest"
                } and kind == "structural_memory.propose":
                    raise LegacyMigrationError(f"MailCPU proposal event {index} has invalid fields")
                if kind == "structural_memory.admit" and set(event_payload) != {
                    "proposal_id", "memory_id", "revision", "spec_digest",
                    "certificate_digest", "expected_revision",
                }:
                    raise LegacyMigrationError(f"MailCPU admission event {index} has invalid fields")
                proposal_id = _require_digest(event_payload.get("proposal_id"), f"journal event {index} proposal_id")
                target = proposals if kind.endswith(".propose") else admissions
                seen = seen_proposals if kind.endswith(".propose") else seen_admissions
                if proposal_id in seen:
                    raise LegacyMigrationError(f"duplicate MailCPU {kind} event for proposal {proposal_id}")
                seen.add(proposal_id)
                target.add(proposal_id)
            elif set(event_payload) != {"receipt"} or not isinstance(event_payload["receipt"], dict):
                raise LegacyMigrationError(f"MailCPU read event {index} has invalid payload")
        normalized.append(record)
        previous = digest
    return normalized, previous, proposals, admissions


def _validate_mailcpu_registry(
    payload: Any,
    journal_records: list[dict[str, Any]],
    journal_head: str,
    journal_proposals: set[str],
    journal_admissions: set[str],
) -> tuple[int, int]:
    expected = {"schema", "proposals", "admitted", "active", "read_cache", "journal_anchor"}
    if not isinstance(payload, dict) or set(payload) != expected:
        raise LegacyMigrationError("MailCPU structural-memory registry snapshot fields are invalid")
    if payload["schema"] != MAILCPU_REGISTRY_SCHEMA:
        raise LegacyMigrationError("unsupported MailCPU structural-memory registry schema")
    raw_proposals = payload["proposals"]
    raw_admitted = payload["admitted"]
    active = payload["active"]
    read_cache = payload["read_cache"]
    if not isinstance(raw_proposals, list) or not isinstance(raw_admitted, list):
        raise LegacyMigrationError("MailCPU registry proposals/admissions must be arrays")
    if not isinstance(active, dict) or not isinstance(read_cache, list):
        raise LegacyMigrationError("MailCPU registry active/read_cache fields are malformed")

    proposal_ids: set[str] = set()
    proposal_memory_ids: dict[str, str] = {}
    for index, proposal in enumerate(raw_proposals):
        if not isinstance(proposal, dict) or set(proposal) != {"proposal_id", "spec", "certificate", "witnesses"}:
            raise LegacyMigrationError(f"MailCPU proposal {index} has invalid fields")
        proposal_id = _require_digest(proposal["proposal_id"], f"MailCPU proposal {index} ID")
        if proposal_id in proposal_ids:
            raise LegacyMigrationError("duplicate MailCPU proposal identity")
        spec = proposal["spec"]
        certificate = proposal["certificate"]
        witnesses = proposal["witnesses"]
        if not isinstance(spec, dict) or not isinstance(certificate, dict) or not isinstance(witnesses, list):
            raise LegacyMigrationError(f"MailCPU proposal {index} contains malformed nested data")
        memory_id = spec.get("memory_id")
        if type(memory_id) is not str or not memory_id.strip():
            raise LegacyMigrationError(f"MailCPU proposal {index} has an invalid memory_id")
        proposal_ids.add(proposal_id)
        proposal_memory_ids[proposal_id] = memory_id

    admitted_ids: list[str] = []
    for proposal_id in raw_admitted:
        _require_digest(proposal_id, "MailCPU admitted proposal ID")
        if proposal_id in admitted_ids:
            raise LegacyMigrationError("duplicate MailCPU admitted proposal identity")
        if proposal_id not in proposal_ids:
            raise LegacyMigrationError("MailCPU admission references an unknown proposal")
        admitted_ids.append(proposal_id)

    if set(journal_proposals) != proposal_ids:
        raise LegacyMigrationError("MailCPU proposal journal and registry snapshot differ")
    if set(journal_admissions) != set(admitted_ids):
        raise LegacyMigrationError("MailCPU admission journal and registry snapshot differ")

    admitted_by_memory: dict[str, list[tuple[int, str]]] = {}
    for proposal_id in admitted_ids:
        proposal = next(item for item in raw_proposals if item["proposal_id"] == proposal_id)
        revision = proposal["spec"].get("revision")
        if type(revision) is not int or revision < 1:
            raise LegacyMigrationError("MailCPU admitted proposal has an invalid revision")
        admitted_by_memory.setdefault(proposal_memory_ids[proposal_id], []).append((revision, proposal_id))
    for memory_id, versions in admitted_by_memory.items():
        revisions = sorted(revision for revision, _ in versions)
        if revisions != list(range(1, len(revisions) + 1)):
            raise LegacyMigrationError(f"MailCPU memory {memory_id!r} has a non-contiguous admitted revision history")
        latest_id = max(versions)[1]
        if active.get(memory_id) != latest_id:
            raise LegacyMigrationError(f"MailCPU active head for {memory_id!r} is not its latest admitted revision")
    if set(active) != set(admitted_by_memory):
        raise LegacyMigrationError("MailCPU active heads do not correspond to admitted memories")

    for index, receipt in enumerate(read_cache):
        if not isinstance(receipt, dict):
            raise LegacyMigrationError(f"MailCPU read-cache receipt {index} is malformed")

    anchor = payload["journal_anchor"]
    if anchor is None:
        if journal_records:
            raise LegacyMigrationError("MailCPU registry omits its journal anchor for a non-empty journal")
        if proposal_ids or admitted_ids:
            raise LegacyMigrationError("MailCPU registry has proposals but no journal anchor")
    else:
        if not isinstance(anchor, dict) or set(anchor) != {"sequence", "digest"}:
            raise LegacyMigrationError("MailCPU structural-memory journal anchor is malformed")
        sequence = anchor["sequence"]
        if type(sequence) is not int or sequence != len(journal_records):
            raise LegacyMigrationError("MailCPU structural-memory journal anchor sequence mismatch")
        if _require_digest(anchor["digest"], "MailCPU journal anchor digest") != journal_head:
            raise LegacyMigrationError("MailCPU structural-memory journal anchor digest mismatch")
    return len(proposal_ids), len(admitted_ids)


def _validate_mailcpu_page_backing(payload: Any) -> tuple[dict[str, dict[str, Any]], dict[str, bytes]]:
    if not isinstance(payload, dict) or set(payload) != {
        "provider_type", "schema_version", "pages", "local_pages"
    }:
        raise LegacyMigrationError("MailCPU page-backing snapshot fields are invalid")
    if (
        payload["provider_type"] != MAILCPU_PAGE_BACKING_KIND
        or payload["schema_version"] != MAILCPU_PAGE_BACKING_VERSION
    ):
        raise LegacyMigrationError("unsupported MailCPU structural-memory page-backing format")
    pages = payload["pages"]
    local_pages = payload["local_pages"]
    if not isinstance(pages, dict) or not isinstance(local_pages, dict):
        raise LegacyMigrationError("MailCPU page-backing pages/local_pages must be objects")

    references: dict[str, dict[str, Any]] = {}
    for digest, reference in pages.items():
        _require_digest(digest, "MailCPU structural page digest")
        expected_ref = {
            "memory_id", "revision", "context", "coordinate_start",
            "size", "spec_digest", "certificate_digest",
        }
        if not isinstance(reference, dict) or set(reference) != expected_ref:
            raise LegacyMigrationError(f"MailCPU structural page reference {digest} is malformed")
        memory_id = reference["memory_id"]
        if type(memory_id) is not str or not memory_id.strip():
            raise LegacyMigrationError(f"MailCPU page reference {digest} has an invalid memory_id")
        if not isinstance(reference["context"], dict):
            raise LegacyMigrationError(f"MailCPU page reference {digest} context must be an object")
        revision = reference["revision"]
        coordinate = reference["coordinate_start"]
        size = reference["size"]
        if type(revision) is not int or revision < 1:
            raise LegacyMigrationError(f"MailCPU page reference {digest} revision is invalid")
        if type(coordinate) is not int or coordinate < 0:
            raise LegacyMigrationError(f"MailCPU page reference {digest} coordinate is invalid")
        if type(size) is not int or not 1 <= size <= 65536 or size & (size - 1):
            raise LegacyMigrationError(f"MailCPU page reference {digest} size is invalid")
        _require_digest(reference["spec_digest"], f"MailCPU page reference {digest} spec_digest")
        _require_digest(reference["certificate_digest"], f"MailCPU page reference {digest} certificate_digest")
        references[digest] = reference

    local: dict[str, bytes] = {}
    for digest, encoded in local_pages.items():
        _require_digest(digest, "MailCPU local page digest")
        if digest in references:
            raise LegacyMigrationError("MailCPU page cannot be both local and structurally referenced")
        if type(encoded) is not str:
            raise LegacyMigrationError(f"MailCPU local page {digest} must be hexadecimal text")
        try:
            data = bytes.fromhex(encoded)
        except ValueError as exc:
            raise LegacyMigrationError(f"MailCPU local page {digest} is not valid hexadecimal") from exc
        if not data or data.hex() != encoded:
            raise LegacyMigrationError(f"MailCPU local page {digest} has invalid size or non-canonical hex")
        if hashlib.sha256(data).hexdigest() != digest:
            raise LegacyMigrationError(f"MailCPU local page content digest mismatch: {digest}")
        local[digest] = data
    return references, local


def migrate_mailcpu_checkpoint_v1(
    checkpoint_path: str | Path,
    target: PersistentStructuralMemory,
    *,
    namespace: str = MAILCPU_IMPORT_NAMESPACE,
) -> MailCPUCheckpointMigrationReport:
    """Verify and archive a MailCPU checkpoint, structural-memory registry, journal chain and page-backing descriptors.

    The checkpoint is validated under the predecessor's exact
    mailcpu-checkpoint-v1 digest and EventJournal hash-chain rules. Registry
    proposal/admission identities are cross-checked against journal event IDs.
    Local page bytes are verified and re-addressed through the current CAS;
    structural page references remain inert revision-pinned descriptors.

    This is an archival migration, not a runtime restore: generator
    implementations, admission policies, host callbacks and witness semantics
    are not rebound or granted by the import.
    """
    if not isinstance(target, PersistentStructuralMemory):
        raise TypeError("target must be a PersistentStructuralMemory")
    if (
        type(namespace) is not str
        or not namespace.strip()
        or namespace != namespace.strip("/")
        or chr(0) in namespace
        or any(part in {"", ".", ".."} for part in namespace.split("/"))
    ):
        raise LegacyMigrationError("namespace must be a safe memory-key prefix")
    source_path = Path(checkpoint_path)
    if source_path.is_symlink() or not source_path.is_file():
        raise LegacyMigrationError("MailCPU checkpoint is missing or is a symlink")
    raw_checkpoint = source_path.read_bytes()
    try:
        document = strict_json(raw_checkpoint, label="MailCPU checkpoint")
    except StorageIntegrityError as exc:
        raise LegacyMigrationError(str(exc)) from exc
    if not isinstance(document, dict) or set(document) != {"format", "digest", "state"}:
        raise LegacyMigrationError("MailCPU checkpoint envelope fields are invalid")
    if document["format"] != MAILCPU_CHECKPOINT_FORMAT:
        raise LegacyMigrationError("unsupported MailCPU checkpoint format")
    state = document["state"]
    if not isinstance(state, dict):
        raise LegacyMigrationError("MailCPU checkpoint state must be an object")
    checkpoint_digest = _require_digest(document["digest"], "MailCPU checkpoint digest")
    state_bytes = _mailcpu_canonical_bytes(state)
    if hashlib.sha256(state_bytes).hexdigest() != checkpoint_digest:
        raise LegacyMigrationError("MailCPU checkpoint state digest mismatch")

    structural_registry = state.get("structural_memory")
    if structural_registry is None:
        raise LegacyMigrationError("MailCPU checkpoint does not contain a structural-memory registry")
    vm = state.get("vm")
    if not isinstance(vm, dict):
        raise LegacyMigrationError("MailCPU checkpoint VM state is missing")
    environment = vm.get("environment")
    if not isinstance(environment, dict):
        raise LegacyMigrationError("MailCPU checkpoint VM environment is missing")
    kernel = environment.get("kernel")
    if not isinstance(kernel, dict):
        raise LegacyMigrationError("MailCPU checkpoint kernel state is missing")
    journal_records, journal_head, journal_proposals, journal_admissions = _validate_mailcpu_journal(
        kernel.get("journal")
    )
    proposal_count, admitted_count = _validate_mailcpu_registry(
        structural_registry,
        journal_records,
        journal_head,
        journal_proposals,
        journal_admissions,
    )

    page_backing = vm.get("page_backing_state")
    references: dict[str, dict[str, Any]] = {}
    local_pages: dict[str, bytes] = {}
    if page_backing is not None:
        references, local_pages = _validate_mailcpu_page_backing(page_backing)

    checkpoint_sha = hashlib.sha256(raw_checkpoint).hexdigest()
    registry_bytes = _mailcpu_canonical_bytes(structural_registry)
    journal_bytes = _mailcpu_canonical_bytes(journal_records)
    page_backing_bytes = (
        None if page_backing is None else _mailcpu_canonical_bytes(page_backing)
    )
    source_digest = canonical_digest(
        MAILCPU_ARCHIVE_SCHEMA,
        {
            "checkpoint_digest": checkpoint_digest,
            "checkpoint_sha256": checkpoint_sha,
            "registry_sha256": hashlib.sha256(registry_bytes).hexdigest(),
            "journal_head": journal_head,
            "page_backing_sha256": (
                None if page_backing_bytes is None
                else hashlib.sha256(page_backing_bytes).hexdigest()
            ),
        },
    )
    migration_key = f"{namespace}/{source_digest}"

    state_ref = target.store_blob(state_bytes)
    registry_ref = target.store_blob(registry_bytes)
    journal_ref = target.store_blob(journal_bytes)
    page_backing_ref = (
        None if page_backing_bytes is None else target.store_blob(page_backing_bytes)
    )

    local_page_map: list[dict[str, Any]] = []
    for digest, data in sorted(local_pages.items()):
        blob_ref = target.store_blob(data)
        mapping = {
            "schema": VL_PAGE_MAP_SCHEMA,
            "source_format": "mailcpu.structural-memory-page-backing.v1",
            "source_digest": digest,
            "byte_length": len(data),
            "target_blob": blob_ref.to_dict(),
        }
        _put_immutable(target, f"{migration_key}/local-pages/{digest}", mapping)
        local_page_map.append(mapping)

    archive = {
        "schema": MAILCPU_ARCHIVE_SCHEMA,
        "source_format": MAILCPU_CHECKPOINT_FORMAT,
        "source_checkpoint_sha256": checkpoint_sha,
        "source_checkpoint_digest": checkpoint_digest,
        "journal_head": journal_head,
        "journal_event_count": len(journal_records),
        "registry_snapshot": structural_registry,
        "registry_blob": registry_ref.to_dict(),
        "journal_blob": journal_ref.to_dict(),
        "state_blob": state_ref.to_dict(),
        "page_backing_snapshot": page_backing,
        "page_backing_blob": (
            None if page_backing_ref is None else page_backing_ref.to_dict()
        ),
        "local_page_mappings": local_page_map,
        "structural_page_references": references,
        "activation": "archival_only_host_policy_not_rebound",
    }
    _put_immutable(target, f"{migration_key}/checkpoint", archive)

    report = MailCPUCheckpointMigrationReport.create(
        source_digest=source_digest,
        checkpoint_digest=checkpoint_digest,
        checkpoint_sha256=checkpoint_sha,
        journal_head=journal_head,
        journal_event_count=len(journal_records),
        proposal_count=proposal_count,
        admitted_count=admitted_count,
        page_reference_count=len(references),
        local_page_count=len(local_pages),
        local_page_bytes=sum(len(data) for data in local_pages.values()),
        migration_key=migration_key,
    )
    _put_immutable(target, f"{migration_key}/receipt", report.to_dict())
    return MailCPUCheckpointMigrationReport.from_dict(
        target.get(f"{migration_key}/receipt")
    )
