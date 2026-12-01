"""Strict readers and resumable import for predecessor VL storage formats.

The reader imports the on-disk format from The Virtual Layer's vl.store:
structural_memory.jsonl plus DiskPageSpace .vlpage files. Imported records
remain archival source records; their legacy epistemic flag is not silently
promoted into a Structural Vision Ground admission.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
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
