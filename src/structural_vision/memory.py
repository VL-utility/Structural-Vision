"""Append-only, revisioned Structural Vision memory with replay-verified checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import threading
from typing import Any, Mapping

from .contracts import (
    GroundSpec,
    ObservationReceipt,
    canonical_bytes,
    canonical_digest,
)
from .model_ground import ModelGroundSpec
from .storage import (
    BlobRef,
    ContentAddressedPageStore,
    StorageError,
    StorageIntegrityError,
    atomic_write,
    exclusive_file_lock,
    require_digest,
    strict_json,
)

ZERO_HASH = "0" * 64
EVENT_SCHEMA = "structural-vision.memory-event.v1"
CHECKPOINT_SCHEMA = "structural-vision.memory-checkpoint.v1"


class MemoryErrorBase(ValueError):
    """Base class for persistent Structural Vision memory failures."""


class MemoryIntegrityError(MemoryErrorBase):
    """An object, event, checkpoint, or revision lineage failed verification."""


class MemoryConflict(MemoryErrorBase):
    """A compare-and-swap write used a stale expected revision."""


class MemoryAdmissionError(MemoryErrorBase):
    """An artifact is outside the persistent-memory or cache admission contract."""


@dataclass(frozen=True, slots=True)
class MemoryRevision:
    """One immutable key revision in the append-only memory journal."""

    key: str
    revision: int
    object_digest: str
    parent_digest: str | None
    sequence: int
    record_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "revision": self.revision,
            "object_digest": self.object_digest,
            "parent_digest": self.parent_digest,
            "sequence": self.sequence,
            "record_hash": self.record_hash,
        }


class PersistentStructuralMemory:
    """Content-addressed artifacts, immutable revisions, journal, and checkpoints.

    The append-only journal is the authority. Checkpoints are independently
    validated snapshots of a journal prefix. Source blobs are stored in the
    accompanying 4 KiB content-addressed page store.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.objects_dir = self.root / "objects"
        self.root.mkdir(parents=True, exist_ok=True)
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.root / "journal.jsonl"
        self.checkpoint_path = self.root / "checkpoint.json"
        self.lock_path = self.root / ".memory.lock"
        self._lock = threading.RLock()
        self.pages = ContentAddressedPageStore(self.root / "blob-store")
        self._history: dict[str, list[MemoryRevision]] = {}
        self._head = ZERO_HASH
        self._sequence = 0
        with exclusive_file_lock(self.lock_path, self._lock):
            self._restore_locked()

    def _object_path(self, digest: str) -> Path:
        require_digest(digest, "object_digest")
        return self.objects_dir / digest[:2] / f"{digest[2:]}.json"

    def _write_object(self, value: Any) -> str:
        raw = canonical_bytes(value)
        digest = hashlib.sha256(raw).hexdigest()
        path = self._object_path(digest)
        if path.exists():
            existing = path.read_bytes()
            if hashlib.sha256(existing).hexdigest() != digest or existing != raw:
                raise MemoryIntegrityError("existing content-addressed object is corrupted")
        else:
            atomic_write(path, raw)
        return digest

    def _read_object(self, digest: str) -> Any:
        path = self._object_path(digest)
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise MemoryIntegrityError(f"missing content object {digest}") from exc
        if hashlib.sha256(raw).hexdigest() != digest:
            raise MemoryIntegrityError(f"content object digest mismatch {digest}")
        value = strict_json(raw, label=f"content object {digest}")
        if canonical_bytes(value) != raw:
            raise MemoryIntegrityError(f"content object {digest} is not canonical JSON")
        return value

    def _truncate_torn_tail(self, raw: bytes) -> bytes:
        if not raw or raw.endswith(b"\n"):
            return raw
        boundary = raw.rfind(b"\n") + 1
        with self.journal_path.open("r+b") as handle:
            handle.truncate(boundary)
            handle.flush()
            os.fsync(handle.fileno())
        return raw[:boundary]

    @staticmethod
    def _state_at(records: list[MemoryRevision]) -> dict[str, dict[str, Any]]:
        state: dict[str, dict[str, Any]] = {}
        for record in records:
            state[record.key] = {
                "revision": record.revision,
                "object_digest": record.object_digest,
                "parent_digest": record.parent_digest,
                "record_hash": record.record_hash,
            }
        return dict(sorted(state.items()))

    def _validate_checkpoint(self, records: list[MemoryRevision]) -> None:
        if not self.checkpoint_path.exists():
            return
        raw = self.checkpoint_path.read_bytes()
        payload_bytes = raw[:-1] if raw.endswith(b"\n") else raw
        checkpoint = strict_json(payload_bytes, label="memory checkpoint")
        if not isinstance(checkpoint, dict):
            raise MemoryIntegrityError("memory checkpoint must be an object")
        expected_fields = {
            "schema", "version", "sequence", "journal_head", "state", "checkpoint_digest"
        }
        if set(checkpoint) != expected_fields:
            raise MemoryIntegrityError("memory checkpoint fields are invalid")
        if (raw != canonical_bytes(checkpoint) + b"\n"):
            raise MemoryIntegrityError("memory checkpoint is not canonical JSON")
        body = {key: value for key, value in checkpoint.items() if key != "checkpoint_digest"}
        expected_digest = canonical_digest(CHECKPOINT_SCHEMA, body)
        if checkpoint.get("schema") != CHECKPOINT_SCHEMA or checkpoint.get("checkpoint_digest") != expected_digest:
            raise MemoryIntegrityError("memory checkpoint digest mismatch")
        if checkpoint.get("version") != 1:
            raise MemoryIntegrityError("unsupported memory checkpoint version")
        sequence = checkpoint.get("sequence")
        if type(sequence) is not int or not 0 <= sequence <= len(records):
            raise MemoryIntegrityError("checkpoint sequence is outside the journal")
        expected_head = ZERO_HASH if sequence == 0 else records[sequence - 1].record_hash
        if checkpoint.get("journal_head") != expected_head:
            raise MemoryIntegrityError("checkpoint journal head does not match")
        if checkpoint.get("state") != self._state_at(records[:sequence]):
            raise MemoryIntegrityError("checkpoint state does not match its journal prefix")

    def _restore_locked(self) -> None:
        self.journal_path.touch(exist_ok=True)
        raw = self._truncate_torn_tail(self.journal_path.read_bytes())
        history: dict[str, list[MemoryRevision]] = {}
        records: list[MemoryRevision] = []
        previous_hash = ZERO_HASH

        for expected_sequence, line in enumerate(raw.splitlines(), start=1):
            if not line:
                raise MemoryIntegrityError(f"empty journal record at sequence {expected_sequence}")
            payload = strict_json(line, label=f"journal record {expected_sequence}")
            if not isinstance(payload, dict):
                raise MemoryIntegrityError("journal record must be an object")
            expected_fields = {
                "schema", "sequence", "key", "revision", "object_digest",
                "parent_digest", "previous_hash", "record_hash",
            }
            if set(payload) != expected_fields:
                raise MemoryIntegrityError(f"journal fields are invalid at sequence {expected_sequence}")
            if canonical_bytes(payload) != line:
                raise MemoryIntegrityError(f"journal record is not canonical at sequence {expected_sequence}")
            body = {key: value for key, value in payload.items() if key != "record_hash"}
            record_hash = canonical_digest(EVENT_SCHEMA, body)
            if payload.get("schema") != EVENT_SCHEMA or payload.get("record_hash") != record_hash:
                raise MemoryIntegrityError(f"journal record digest mismatch at sequence {expected_sequence}")
            if type(payload.get("sequence")) is not int or payload.get("sequence") != expected_sequence:
                raise MemoryIntegrityError("journal sequence is discontinuous")
            if payload.get("previous_hash") != previous_hash:
                raise MemoryIntegrityError("journal hash chain is discontinuous")
            key = payload.get("key")
            if type(key) is not str or not key.strip() or "\x00" in key:
                raise MemoryIntegrityError("journal key must be a valid non-empty string")
            revision = payload.get("revision")
            if type(revision) is not int or revision < 1:
                raise MemoryIntegrityError("journal revision must be a positive integer")
            prior = history.get(key, [])
            expected_revision = len(prior) + 1
            expected_parent = prior[-1].object_digest if prior else None
            if revision != expected_revision or payload.get("parent_digest") != expected_parent:
                raise MemoryIntegrityError(f"revision lineage is discontinuous for key {key!r}")
            object_digest = payload.get("object_digest")
            try:
                require_digest(object_digest, "object_digest")
            except StorageError as exc:
                raise MemoryIntegrityError(str(exc)) from exc
            self._read_object(object_digest)
            record = MemoryRevision(
                key=key,
                revision=revision,
                object_digest=object_digest,
                parent_digest=expected_parent,
                sequence=expected_sequence,
                record_hash=record_hash,
            )
            history.setdefault(key, []).append(record)
            records.append(record)
            previous_hash = record_hash

        self._validate_checkpoint(records)
        self._history = history
        self._sequence = len(records)
        self._head = previous_hash

    def put(self, key: str, value: Any, *, expected_revision: int) -> MemoryRevision:
        """Commit a new immutable revision using a required compare-and-swap head."""
        if type(key) is not str or not key.strip() or "\x00" in key:
            raise MemoryErrorBase("memory key must be a valid non-empty string")
        if type(expected_revision) is not int or expected_revision < 0:
            raise MemoryErrorBase("expected_revision must be a non-negative integer")
        object_bytes = canonical_bytes(value)
        object_digest = hashlib.sha256(object_bytes).hexdigest()

        with exclusive_file_lock(self.lock_path, self._lock):
            self._restore_locked()
            history = self._history.get(key, [])
            current_revision = history[-1].revision if history else 0
            if expected_revision != current_revision:
                raise MemoryConflict(
                    f"stale memory head for {key!r}: expected {expected_revision}, current {current_revision}"
                )
            if history and history[-1].object_digest == object_digest:
                return history[-1]

            if self._write_object(value) != object_digest:
                raise MemoryIntegrityError("canonical object digest changed during write")
            sequence = self._sequence + 1
            body = {
                "schema": EVENT_SCHEMA,
                "sequence": sequence,
                "key": key,
                "revision": current_revision + 1,
                "object_digest": object_digest,
                "parent_digest": history[-1].object_digest if history else None,
                "previous_hash": self._head,
            }
            record_hash = canonical_digest(EVENT_SCHEMA, body)
            payload = {**body, "record_hash": record_hash}
            line = canonical_bytes(payload) + b"\n"
            self.journal_path.touch(exist_ok=True)
            start_size = self.journal_path.stat().st_size
            try:
                with self.journal_path.open("ab") as handle:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                with self.journal_path.open("r+b") as handle:
                    handle.truncate(start_size)
                    handle.flush()
                    os.fsync(handle.fileno())
                raise

            self._restore_locked()
            return self._history[key][-1]

    def get(self, key: str, *, revision: int | None = None) -> Any:
        if type(key) is not str or not key.strip():
            raise MemoryErrorBase("memory key must be a non-empty string")
        with exclusive_file_lock(self.lock_path, self._lock):
            self._restore_locked()
            history = self._history.get(key)
            if not history:
                raise KeyError(key)
            if revision is None:
                selected = history[-1]
            else:
                if type(revision) is not int or revision < 1 or revision > len(history):
                    raise KeyError(revision)
                selected = history[revision - 1]
            return self._read_object(selected.object_digest)

    def history(self, key: str) -> tuple[MemoryRevision, ...]:
        if type(key) is not str or not key.strip():
            raise MemoryErrorBase("memory key must be a non-empty string")
        with exclusive_file_lock(self.lock_path, self._lock):
            self._restore_locked()
            return tuple(self._history.get(key, ()))

    def keys(self) -> tuple[str, ...]:
        with exclusive_file_lock(self.lock_path, self._lock):
            self._restore_locked()
            return tuple(sorted(self._history))

    def checkpoint(self) -> Path:
        """Persist a checksummed snapshot bound to the current journal head."""
        with exclusive_file_lock(self.lock_path, self._lock):
            self._restore_locked()
            ordered = [
                record
                for entries in self._history.values()
                for record in entries
            ]
            ordered.sort(key=lambda item: item.sequence)
            body = {
                "schema": CHECKPOINT_SCHEMA,
                "version": 1,
                "sequence": self._sequence,
                "journal_head": self._head,
                "state": self._state_at(ordered),
            }
            payload = {
                **body,
                "checkpoint_digest": canonical_digest(CHECKPOINT_SCHEMA, body),
            }
            atomic_write(self.checkpoint_path, canonical_bytes(payload) + b"\n")
            return self.checkpoint_path

    def put_ground_spec(
        self,
        key: str,
        spec: GroundSpec,
        *,
        expected_revision: int,
    ) -> MemoryRevision:
        """Store a validated immutable Ground specification with its canonical digest."""
        if not isinstance(spec, GroundSpec):
            raise MemoryAdmissionError("put_ground_spec requires a GroundSpec")
        value = {
            "schema": "structural-vision.memory-ground-spec.v1",
            "ground": spec.to_dict(),
            "ground_digest": spec.digest,
        }
        return self.put(key, value, expected_revision=expected_revision)

    def get_ground_spec(
        self,
        key: str,
        *,
        revision: int | None = None,
    ) -> GroundSpec:
        """Load and reconstruct a GroundSpec after checking its canonical identity."""
        value = self.get(key, revision=revision)
        expected_schema = "structural-vision.memory-ground-spec.v1"
        if not isinstance(value, dict) or value.get("schema") != expected_schema:
            raise MemoryIntegrityError("memory object is not a GroundSpec record")
        payload = value.get("ground")
        if not isinstance(payload, dict):
            raise MemoryIntegrityError("GroundSpec record payload is malformed")
        try:
            spec = GroundSpec(
                ground_id=payload["ground_id"],
                revision=payload["revision"],
                language=payload["language"],
                state_space=payload["state_space"],
                transitions=tuple(payload["transitions"]),
                invariants=tuple(payload["invariants"]),
                observers=tuple(payload["observers"]),
                cost_model=payload["cost_model"],
                evidence=payload["evidence"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise MemoryIntegrityError("GroundSpec record cannot be reconstructed") from exc
        if spec.digest != value.get("ground_digest"):
            raise MemoryIntegrityError("GroundSpec canonical digest mismatch")
        return spec

    def put_model_ground(
        self,
        key: str,
        model_ground: ModelGroundSpec,
        *,
        expected_revision: int,
    ) -> MemoryRevision:
        """Store a validated model Ground and its source-bound tensor directory."""
        if not isinstance(model_ground, ModelGroundSpec):
            raise MemoryAdmissionError("put_model_ground requires a ModelGroundSpec")
        value = {
            "schema": "structural-vision.memory-model-ground.v1",
            "model_ground": model_ground.to_dict(),
            "model_ground_digest": model_ground.digest,
        }
        return self.put(key, value, expected_revision=expected_revision)

    def get_model_ground(
        self,
        key: str,
        *,
        revision: int | None = None,
    ) -> dict[str, Any]:
        """Load a canonical ModelGroundSpec record and verify its immutable digest."""
        value = self.get(key, revision=revision)
        if (
            not isinstance(value, dict)
            or value.get("schema") != "structural-vision.memory-model-ground.v1"
        ):
            raise MemoryIntegrityError("memory object is not a ModelGroundSpec record")
        model_ground = value.get("model_ground")
        if not isinstance(model_ground, dict) or model_ground.get("schema") != ModelGroundSpec.SCHEMA:
            raise MemoryIntegrityError("ModelGroundSpec payload is malformed")
        expected = canonical_digest(ModelGroundSpec.SCHEMA, model_ground)
        if value.get("model_ground_digest") != expected:
            raise MemoryIntegrityError("ModelGroundSpec canonical digest mismatch")
        return model_ground

    def put_receipt(
        self,
        key: str,
        receipt: ObservationReceipt,
        *,
        expected_revision: int,
    ) -> MemoryRevision:
        """Store a valid observation receipt under an immutable memory revision."""
        if not isinstance(receipt, ObservationReceipt) or not receipt.verify():
            raise MemoryAdmissionError("put_receipt requires a valid ObservationReceipt")
        value = {
            "schema": "structural-vision.memory-observation-receipt.v1",
            "receipt": receipt.to_dict(),
            "receipt_digest": receipt.receipt_digest,
        }
        return self.put(key, value, expected_revision=expected_revision)

    def get_receipt(
        self,
        key: str,
        *,
        revision: int | None = None,
    ) -> dict[str, Any]:
        """Load and verify the immutable receipt payload and its content digest."""
        value = self.get(key, revision=revision)
        if (
            not isinstance(value, dict)
            or value.get("schema") != "structural-vision.memory-observation-receipt.v1"
        ):
            raise MemoryIntegrityError("memory object is not an ObservationReceipt record")
        receipt = value.get("receipt")
        if not isinstance(receipt, dict):
            raise MemoryIntegrityError("ObservationReceipt record payload is malformed")
        body = {name: item for name, item in receipt.items() if name != "receipt_digest"}
        expected = canonical_digest(ObservationReceipt.SCHEMA, body)
        if value.get("receipt_digest") != expected or receipt.get("receipt_digest") != expected:
            raise MemoryIntegrityError("ObservationReceipt digest mismatch")
        return receipt

    def store_blob(self, data: bytes) -> BlobRef:
        return self.pages.put_blob(data)

    def load_blob(self, ref: BlobRef | Mapping[str, Any]) -> bytes:
        return self.pages.get_blob(ref)

    def read_blob_range(self, ref: BlobRef | Mapping[str, Any], offset: int, length: int) -> bytes:
        return self.pages.read_range(ref, offset, length)

    def verify(self) -> dict[str, Any]:
        """Replay all journal events, validate objects/checkpoints, and verify page storage."""
        with exclusive_file_lock(self.lock_path, self._lock):
            self._restore_locked()
            page_report = self.pages.verify_all_pages()
            unique_objects = {
                record.object_digest
                for entries in self._history.values()
                for record in entries
            }
            return {
                "status": "PASS",
                "journal_events": self._sequence,
                "keys": len(self._history),
                "objects_verified": len(unique_objects),
                "journal_head": self._head,
                "page_store": page_report,
            }
