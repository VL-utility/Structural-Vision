"""Typed, source-bound model-state snapshots over immutable content-addressed pages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
from types import MappingProxyType
from typing import Any

from .contracts import (
    ContractError,
    EpistemicStatus,
    ObservationReceipt,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import MAX_WINDOW
from .model_ground import DTYPE_BITS, ModelGroundSpec
from .neural_graph import NeuralGraphSpec
from .storage import BlobRef, ContentAddressedPageStore, PAGE_SIZE


MODEL_STATE_TENSOR_SCHEMA = "structural-vision.model-state-tensor.v1"
MODEL_STATE_SNAPSHOT_SCHEMA = "structural-vision.model-state-snapshot.v1"
MODEL_STATE_RECORD_SCHEMA = "structural-vision.memory-model-state.v1"
MODEL_STATE_KINDS = frozenset({
    "recurrent",
    "kv-cache",
    "attention-cache",
    "convolution",
    "hidden-intermediate",
    "custom",
})


class ModelStateRefused(ValueError):
    """A model-state snapshot does not satisfy its identity or lineage contract."""


def _digest(value: str, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{name} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True, slots=True)
class ModelStateTensor:
    """One named state tensor stored as a content-addressed BlobRef."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    element_bits: int
    byte_length: int
    content_digest: str
    blob_ref: BlobRef

    SCHEMA = MODEL_STATE_TENSOR_SCHEMA

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ContractError("model-state tensor name must be a non-empty string")
        if type(self.dtype) is not str or self.dtype not in DTYPE_BITS:
            raise ContractError("model-state tensor dtype is not in the declared dtype table")
        if type(self.element_bits) is not int or self.element_bits != DTYPE_BITS[self.dtype]:
            raise ContractError("model-state tensor bit width differs from the declared dtype")
        shape = tuple(self.shape)
        if any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ContractError("model-state tensor shape must contain non-negative integers")
        object.__setattr__(self, "shape", shape)
        expected_bits = self.element_bits
        for dimension in shape:
            expected_bits *= dimension
        if expected_bits % 8:
            raise ContractError("model-state tensor shape is not byte-aligned for its dtype")
        expected_bytes = expected_bits // 8
        if type(self.byte_length) is not int or self.byte_length != expected_bytes:
            raise ContractError("model-state tensor byte length differs from dtype and shape")
        _digest(self.content_digest, "content_digest")
        if not isinstance(self.blob_ref, BlobRef):
            raise ContractError("blob_ref must be a BlobRef")
        if (
            self.blob_ref.content_digest != self.content_digest
            or self.blob_ref.byte_length != self.byte_length
        ):
            raise ContractError("model-state tensor BlobRef differs from its byte identity")

    @classmethod
    def from_bytes(
        cls,
        name: str,
        dtype: str,
        shape: tuple[int, ...],
        data: bytes,
        page_store: ContentAddressedPageStore,
    ) -> "ModelStateTensor":
        if not isinstance(page_store, ContentAddressedPageStore):
            raise ContractError("page_store must be a ContentAddressedPageStore")
        if type(data) is not bytes:
            raise ModelStateRefused("model-state tensor bytes must be immutable bytes")
        if type(dtype) is not str or dtype not in DTYPE_BITS:
            raise ModelStateRefused("model-state tensor dtype is not admitted")
        bits = DTYPE_BITS[dtype]
        dims = tuple(shape)
        if any(type(dimension) is not int or dimension < 0 for dimension in dims):
            raise ModelStateRefused("model-state tensor dimensions must be non-negative integers")
        total_bits = bits
        for dimension in dims:
            total_bits *= dimension
        if total_bits % 8 or len(data) != total_bits // 8:
            raise ModelStateRefused("model-state tensor bytes do not match dtype and shape")
        ref = page_store.put_blob(data)
        return cls(
            name=name,
            dtype=dtype,
            shape=dims,
            element_bits=bits,
            byte_length=len(data),
            content_digest=ref.content_digest,
            blob_ref=ref,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "element_bits": self.element_bits,
            "byte_length": self.byte_length,
            "content_digest": self.content_digest,
            "blob_ref": self.blob_ref.to_dict(),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    def restore(self, page_store: ContentAddressedPageStore, *, max_bytes: int = PAGE_SIZE) -> bytes:
        """Materialize only when the caller supplies an explicit byte ceiling."""
        if not isinstance(page_store, ContentAddressedPageStore):
            raise ContractError("page_store must be a ContentAddressedPageStore")
        if type(max_bytes) is not int or max_bytes < 0:
            raise ModelStateRefused("max_bytes must be a non-negative integer")
        if self.byte_length > max_bytes:
            raise ModelStateRefused("state tensor exceeds the caller's materialization ceiling")
        data = page_store.get_blob(self.blob_ref)
        if len(data) != self.byte_length or hashlib.sha256(data).hexdigest() != self.content_digest:
            raise ModelStateRefused("restored state tensor bytes differ from their manifest")
        return data

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ModelStateTensor":
        expected = {
            "schema", "name", "dtype", "shape", "element_bits",
            "byte_length", "content_digest", "blob_ref",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ModelStateRefused("model-state tensor record fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise ModelStateRefused("unsupported model-state tensor schema")
        if not isinstance(payload["shape"], (list, tuple)):
            raise ModelStateRefused("model-state tensor shape must be a sequence")
        return cls(
            name=payload["name"],
            dtype=payload["dtype"],
            shape=tuple(payload["shape"]),
            element_bits=payload["element_bits"],
            byte_length=payload["byte_length"],
            content_digest=payload["content_digest"],
            blob_ref=BlobRef.from_dict(payload["blob_ref"]),
        )


@dataclass(frozen=True, slots=True)
class ModelStateSnapshot:
    """One complete model state at a causal position, linked to its previous snapshot."""

    model_id: str
    model_revision: str
    model_ground_digest: str
    neural_graph_digest: str
    sequence_id: str
    state_kind: str
    position: int
    input_prefix_digest: str
    realizer_digest: str
    observation_receipt_digest: str
    tensors: tuple[ModelStateTensor, ...]
    parent_snapshot_digest: str | None = None
    parent_position: int | None = None
    cursor: Mapping[str, Any] = field(default_factory=dict)

    SCHEMA = MODEL_STATE_SNAPSHOT_SCHEMA

    def __post_init__(self) -> None:
        for value, name in (
            (self.model_id, "model_id"),
            (self.model_revision, "model_revision"),
            (self.sequence_id, "sequence_id"),
        ):
            if type(value) is not str or not value.strip():
                raise ContractError(f"{name} must be a non-empty string")
        if type(self.state_kind) is not str or self.state_kind not in MODEL_STATE_KINDS:
            raise ContractError("state_kind must be one of the declared model-state kinds")
        if type(self.position) is not int or self.position < 0:
            raise ContractError("position must be a non-negative integer")
        for value, name in (
            (self.model_ground_digest, "model_ground_digest"),
            (self.neural_graph_digest, "neural_graph_digest"),
            (self.input_prefix_digest, "input_prefix_digest"),
            (self.realizer_digest, "realizer_digest"),
            (self.observation_receipt_digest, "observation_receipt_digest"),
        ):
            _digest(value, name)

        if self.parent_snapshot_digest is None:
            if self.parent_position is not None or self.position != 0:
                raise ModelStateRefused("genesis snapshot must have position zero and no parent")
        else:
            _digest(self.parent_snapshot_digest, "parent_snapshot_digest")
            if (
                type(self.parent_position) is not int
                or self.parent_position < 0
                or self.position != self.parent_position + 1
            ):
                raise ModelStateRefused("child snapshot position must immediately follow its parent")

        tensors = tuple(self.tensors)
        if not tensors or any(not isinstance(tensor, ModelStateTensor) for tensor in tensors):
            raise ContractError("model-state snapshot requires one or more typed state tensors")
        if len({tensor.name for tensor in tensors}) != len(tensors):
            raise ModelStateRefused("model-state tensor names must be unique")
        object.__setattr__(self, "tensors", tuple(sorted(tensors, key=lambda item: item.name)))
        if not isinstance(self.cursor, Mapping):
            raise ContractError("runtime cursor must be a mapping")
        object.__setattr__(self, "cursor", freeze_mapping(self.cursor, "runtime cursor"))

    @classmethod
    def create(
        cls,
        *,
        model_ground: ModelGroundSpec,
        graph: NeuralGraphSpec,
        sequence_id: str,
        state_kind: str,
        position: int,
        input_prefix_digest: str,
        receipt: ObservationReceipt,
        tensors: tuple[ModelStateTensor, ...],
        parent: "ModelStateSnapshot | None" = None,
        cursor: Mapping[str, Any] | None = None,
    ) -> "ModelStateSnapshot":
        if not isinstance(model_ground, ModelGroundSpec):
            raise ContractError("model_ground must be a ModelGroundSpec")
        if not isinstance(graph, NeuralGraphSpec):
            raise ContractError("graph must be a NeuralGraphSpec")
        if graph.model_ground.digest != model_ground.digest:
            raise ModelStateRefused("neural graph belongs to a different ModelGround")
        if not isinstance(receipt, ObservationReceipt) or not receipt.verify():
            raise ModelStateRefused("model-state snapshot requires a valid observation receipt")
        if receipt.ground.digest != model_ground.ref.digest:
            raise ModelStateRefused("state receipt Ground differs from the supplied ModelGround")
        if receipt.intention.subject.content_digest != input_prefix_digest:
            raise ModelStateRefused("input prefix digest differs from the receipt's observed source")
        if receipt.status not in (EpistemicStatus.EXACT, EpistemicStatus.BOUNDED):
            raise ModelStateRefused("model-state snapshot requires exact or bounded receipt evidence")
        if parent is not None and not isinstance(parent, ModelStateSnapshot):
            raise ContractError("parent must be a ModelStateSnapshot or None")
        if parent is not None and (
            parent.model_ground_digest != model_ground.digest
            or parent.neural_graph_digest != graph.digest
            or parent.sequence_id != sequence_id
            or parent.state_kind != state_kind
            or parent.position + 1 != position
        ):
            raise ModelStateRefused("parent snapshot does not belong to the same causal state stream")
        snapshot = cls(
            model_id=model_ground.model_id,
            model_revision=model_ground.revision,
            model_ground_digest=model_ground.digest,
            neural_graph_digest=graph.digest,
            sequence_id=sequence_id,
            state_kind=state_kind,
            position=position,
            input_prefix_digest=input_prefix_digest,
            realizer_digest=receipt.realizer.digest,
            observation_receipt_digest=receipt.receipt_digest,
            tensors=tensors,
            parent_snapshot_digest=parent.digest if parent is not None else None,
            parent_position=parent.position if parent is not None else None,
            cursor=cursor or {},
        )
        if receipt.output_digest != snapshot.state_payload_digest:
            raise ModelStateRefused("receipt output digest does not bind the exact state tensor set")
        expected_observation = {
            "kind": "model-state-snapshot",
            "sequence_id": sequence_id,
            "state_kind": state_kind,
            "position": position,
            "input_prefix_digest": input_prefix_digest,
            "model_ground_digest": model_ground.digest,
            "neural_graph_digest": graph.digest,
            "state_payload_digest": snapshot.state_payload_digest,
            "tensors": [tensor.name for tensor in snapshot.tensors],
            "runtime_cursor": thaw_json(snapshot.cursor),
        }
        if (
            receipt.intention.task != "model-state.capture.v1"
            or receipt.intention.subject.content_digest != input_prefix_digest
            or thaw_json(receipt.intention.observation) != expected_observation
            or receipt.intention.projection != tuple(tensor.name for tensor in snapshot.tensors)
        ):
            raise ModelStateRefused("receipt intention does not bind this causal state snapshot")
        return snapshot

    @property
    def state_payload_digest(self) -> str:
        """Digest of the typed tensor set, excluding position and sequence metadata."""
        return canonical_digest(
            "structural-vision.model-state-payload.v1",
            {"tensors": [tensor.to_dict() for tensor in self.tensors]},
        )

    @property
    def memory_key(self) -> str:
        sequence_digest = canonical_digest(
            "structural-vision.model-state-sequence.v1",
            {"sequence_id": self.sequence_id},
        )
        return (
            f"model-state/{self.model_ground_digest}/"
            f"{self.neural_graph_digest}/{sequence_digest}/{self.state_kind}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "model_ground_digest": self.model_ground_digest,
            "neural_graph_digest": self.neural_graph_digest,
            "sequence_id": self.sequence_id,
            "state_kind": self.state_kind,
            "position": self.position,
            "input_prefix_digest": self.input_prefix_digest,
            "realizer_digest": self.realizer_digest,
            "observation_receipt_digest": self.observation_receipt_digest,
            "tensors": [tensor.to_dict() for tensor in self.tensors],
            "parent_snapshot_digest": self.parent_snapshot_digest,
            "parent_position": self.parent_position,
            "cursor": thaw_json(self.cursor),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ModelStateSnapshot":
        expected = {
            "schema", "model_id", "model_revision", "model_ground_digest",
            "neural_graph_digest", "sequence_id", "state_kind", "position",
            "input_prefix_digest", "realizer_digest", "observation_receipt_digest",
            "tensors", "parent_snapshot_digest", "parent_position", "cursor", "snapshot_digest",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ModelStateRefused("model-state snapshot fields are invalid")
        if payload["schema"] != cls.SCHEMA or not isinstance(payload["tensors"], (list, tuple)):
            raise ModelStateRefused("unsupported model-state snapshot schema or tensor list")
        snapshot = cls(
            model_id=payload["model_id"],
            model_revision=payload["model_revision"],
            model_ground_digest=payload["model_ground_digest"],
            neural_graph_digest=payload["neural_graph_digest"],
            sequence_id=payload["sequence_id"],
            state_kind=payload["state_kind"],
            position=payload["position"],
            input_prefix_digest=payload["input_prefix_digest"],
            realizer_digest=payload["realizer_digest"],
            observation_receipt_digest=payload["observation_receipt_digest"],
            tensors=tuple(ModelStateTensor.from_dict(item) for item in payload["tensors"]),
            parent_snapshot_digest=payload["parent_snapshot_digest"],
            parent_position=payload["parent_position"],
            cursor=payload["cursor"],
        )
        if payload["snapshot_digest"] != snapshot.digest:
            raise ModelStateRefused("model-state snapshot digest mismatch")
        return snapshot

    def to_record(self) -> dict[str, Any]:
        body = self.to_dict()
        return {**body, "snapshot_digest": self.digest}


@dataclass(frozen=True, slots=True)
class RestoredModelState:
    """Verified snapshot metadata with page-backed, bounded tensor access."""

    snapshot: ModelStateSnapshot
    receipt: Mapping[str, Any]
    page_store: ContentAddressedPageStore

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, ModelStateSnapshot):
            raise ContractError("snapshot must be a ModelStateSnapshot")
        if not isinstance(self.receipt, Mapping):
            raise ContractError("restored receipt must be a mapping")
        if not isinstance(self.page_store, ContentAddressedPageStore):
            raise ContractError("page_store must be a ContentAddressedPageStore")
        object.__setattr__(self, "receipt", MappingProxyType(dict(self.receipt)))

    @property
    def tensors(self) -> Mapping[str, ModelStateTensor]:
        return MappingProxyType({tensor.name: tensor for tensor in self.snapshot.tensors})

    def verify_tensor(self, name: str) -> dict[str, int | str]:
        """Verify each page independently and stream the whole-tensor digest."""
        try:
            descriptor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(name) from exc
        digest = hashlib.sha256()
        total = 0
        pages = 0
        for page_digest in descriptor.blob_ref.page_digests:
            page = self.page_store.get_page(page_digest)
            expected_length = min(PAGE_SIZE, descriptor.byte_length - total)
            if len(page) != expected_length:
                raise ModelStateRefused("state page length differs from its blob manifest")
            digest.update(page)
            total += len(page)
            pages += 1
        if total != descriptor.byte_length or digest.hexdigest() != descriptor.content_digest:
            raise ModelStateRefused("state tensor reconstruction digest mismatch")
        return {"status": "PASS", "pages_verified": pages, "byte_length": total}

    def verify_all(self) -> dict[str, Any]:
        reports = {name: self.verify_tensor(name) for name in self.tensors}
        return {
            "status": "PASS",
            "tensor_count": len(reports),
            "pages_verified": sum(item["pages_verified"] for item in reports.values()),
            "bytes_verified": sum(item["byte_length"] for item in reports.values()),
        }

    def read_tensor_range(self, name: str, offset: int, length: int) -> bytes:
        """Read a bounded tensor range without materializing the full state tensor."""
        try:
            descriptor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(name) from exc
        if type(offset) is not int or type(length) is not int or offset < 0 or length < 0:
            raise ModelStateRefused("tensor range offset and length must be non-negative integers")
        if length > MAX_WINDOW:
            raise ModelStateRefused(f"state tensor range reads are bounded to {MAX_WINDOW} bytes")
        if offset > descriptor.byte_length or length > descriptor.byte_length - offset:
            raise ModelStateRefused("state tensor read exceeds the declared tensor length")
        return self.page_store.read_range(descriptor.blob_ref, offset, length)

    def iter_tensor_chunks(self, name: str, chunk_size: int = PAGE_SIZE):
        """Yield a complete state tensor as bounded chunks."""
        try:
            descriptor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(name) from exc
        if type(chunk_size) is not int or not 1 <= chunk_size <= MAX_WINDOW:
            raise ModelStateRefused(f"chunk_size must be between 1 and {MAX_WINDOW}")
        for offset in range(0, descriptor.byte_length, chunk_size):
            yield self.read_tensor_range(
                name, offset, min(chunk_size, descriptor.byte_length - offset)
            )

    def materialize_tensor(self, name: str, *, max_bytes: int) -> bytes:
        """Materialize a state tensor only under an explicit caller byte ceiling."""
        try:
            descriptor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(name) from exc
        if type(max_bytes) is not int or max_bytes < 0:
            raise ModelStateRefused("max_bytes must be a non-negative integer")
        if descriptor.byte_length > max_bytes:
            raise ModelStateRefused("state tensor exceeds the caller's materialization ceiling")
        data = b"".join(self.iter_tensor_chunks(name))
        if hashlib.sha256(data).hexdigest() != descriptor.content_digest:
            raise ModelStateRefused("materialized state tensor digest mismatch")
        return data


__all__ = [
    "MODEL_STATE_KINDS",
    "MODEL_STATE_RECORD_SCHEMA",
    "MODEL_STATE_SNAPSHOT_SCHEMA",
    "MODEL_STATE_TENSOR_SCHEMA",
    "ModelStateRefused",
    "ModelStateSnapshot",
    "ModelStateTensor",
    "RestoredModelState",
]
