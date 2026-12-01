"""Optional bridge for the native VL-I single-head Qwen causal checkpoint.

The core package does not import VL-I or VL-64. Callers pass the native
QwenCausalHead class and its already-qualified trained Ground explicitly.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping
from typing import Any

from ..contracts import (
    ContractError,
    EpistemicStatus,
    ObservationReceipt,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    SourceRef,
    canonical_digest,
)
from ..contracts.canonical import thaw_json
from ..model_ground import ModelGroundSpec
from ..model_state import (
    ModelStateRefused,
    ModelStateSnapshot,
    ModelStateTensor,
    RestoredModelState,
)
from ..neural_graph import NeuralGraphSpec
from ..storage import ContentAddressedPageStore
from ..data_ground import MAX_WINDOW


QWEN_CAUSAL_HEAD_SCHEMA = "vl-i.qwen-causal-head.v1"
QWEN_CAUSAL_CHECKPOINT_SCHEMA = "vl-i.qwen-causal-head-checkpoint.v1"
QWEN_CURSOR_FAMILY = "vl-i.qwen-causal-head.runtime-cursor.v1"
QWEN_ADAPTER_ID = "structural-vision.integration.vli-qwen-causal-head"
QWEN_HEAD_WIDTH = 128
QWEN_HISTORY_WIDTH = 384
QWEN_MAX_HISTORY = 3
QWEN_MAX_STEPS = 32


class QwenStateAdapterRefused(ValueError):
    """The native Qwen runtime checkpoint is outside the bridge contract."""


def _native_canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _native_digest(schema: str, value: Any) -> str:
    """Reproduce VL-I ground._digest's domain-separated checkpoint digest."""
    return hashlib.sha256(
        schema.encode("utf-8") + b"\x00" + _native_canonical_bytes(value)
    ).hexdigest()


def _native_state_digest(value: Any) -> str | None:
    """Reproduce VL-64 architecture_ops.state_digest exactly."""
    if value is None:
        return None

    def check(item: Any) -> Any:
        if isinstance(item, (list, tuple)):
            return [check(child) for child in item]
        if type(item) in (float, int) and math.isfinite(item):
            return float(item)
        raise QwenStateAdapterRefused("native causal state contains a non-finite or non-numeric value")

    raw = _native_canonical_bytes(check(value))
    return hashlib.sha256(b"vl64.architecture-state.v1\x00" + raw).hexdigest()


def _finite_rows(value: Any, *, width: int, maximum_rows: int, label: str) -> list[list[float]] | None:
    if value is None:
        return None
    if type(value) is not list or not 1 <= len(value) <= maximum_rows:
        raise QwenStateAdapterRefused(f"{label} must contain between 1 and {maximum_rows} rows")
    result: list[list[float]] = []
    for row in value:
        if (
            type(row) is not list
            or len(row) != width
            or any(type(item) not in (float, int) or not math.isfinite(item) for item in row)
        ):
            raise QwenStateAdapterRefused(f"{label} rows must contain exactly {width} finite values")
        result.append([float(item) for item in row])
    return result


def _pack_f64(rows: list[list[float]] | None) -> tuple[tuple[int, int], bytes]:
    if rows is None:
        return (0, 0), b""
    width = len(rows[0])
    values = [value for row in rows for value in row]
    return (len(rows), width), struct.pack(f"<{len(values)}d", *values)


def _unpack_f64(restored: RestoredModelState, name: str, *, expected_width: int,
                present: bool, max_bytes: int) -> list[list[float]] | None:
    try:
        descriptor = restored.tensors[name]
    except KeyError as exc:
        raise QwenStateAdapterRefused(f"missing native Qwen tensor {name!r}") from exc
    if descriptor.dtype != "F64" or descriptor.element_bits != 64:
        raise QwenStateAdapterRefused("native Qwen state arrays must be stored as F64")
    rows, width = descriptor.shape
    if present:
        if not 1 <= rows <= QWEN_MAX_HISTORY and expected_width == QWEN_HISTORY_WIDTH:
            raise QwenStateAdapterRefused("native convolution history row count is invalid")
        if rows != QWEN_HEAD_WIDTH and expected_width == QWEN_HEAD_WIDTH:
            raise QwenStateAdapterRefused("native recurrent-state row count is invalid")
        if width != expected_width:
            raise QwenStateAdapterRefused("native Qwen state tensor width differs")
    elif descriptor.shape != (0, expected_width):
        raise QwenStateAdapterRefused("absent native state must use the canonical empty tensor shape")
    if descriptor.byte_length > max_bytes:
        raise QwenStateAdapterRefused("native state exceeds the caller's runtime restore ceiling")
    raw = b"".join(restored.iter_tensor_chunks(name, chunk_size=MAX_WINDOW))
    if len(raw) != descriptor.byte_length or len(raw) % 8:
        raise QwenStateAdapterRefused("native F64 state byte length is invalid")
    if not present:
        return None
    count = rows * width
    values = struct.unpack(f"<{count}d", raw)
    if any(not math.isfinite(value) for value in values):
        raise QwenStateAdapterRefused("native Qwen state contains NaN or infinity")
    return [
        list(values[row * width:(row + 1) * width])
        for row in range(rows)
    ]


def _validate_trained_ground(
    trained_ground: Mapping[str, Any],
    *,
    model_id: str,
    revision: str,
) -> dict[str, Any]:
    if not isinstance(trained_ground, Mapping):
        raise ContractError("trained_ground must be the native VL-I Ground mapping")
    ground = dict(trained_ground)
    required = {
        "route", "model", "revision", "ground_digest",
        "index_sha256", "index_ground_digest",
    }
    if not required.issubset(ground):
        raise QwenStateAdapterRefused("native Qwen Ground lacks source/index identities")
    for name in ("ground_digest", "index_sha256", "index_ground_digest"):
        value = ground[name]
        if (
            type(value) is not str
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise QwenStateAdapterRefused(f"native Qwen Ground {name} is not a SHA-256 digest")
    if (
        ground["route"] != "qwen-27b"
        or ground["model"] != model_id
        or ground["revision"] != revision
    ):
        raise QwenStateAdapterRefused("native Qwen Ground differs from the Structural Vision ModelGround")
    return ground


def _checkpoint_payload(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "schema", "ground_digest", "head_id", "position", "genesis",
        "chain", "history", "state", "history_state_digest",
        "recurrent_state_digest", "checkpoint_digest",
    }
    if not isinstance(checkpoint, Mapping) or set(checkpoint) != expected:
        raise QwenStateAdapterRefused("native Qwen checkpoint fields differ from the pinned schema")
    if checkpoint["schema"] != QWEN_CAUSAL_CHECKPOINT_SCHEMA:
        raise QwenStateAdapterRefused("unsupported native Qwen checkpoint schema")
    payload = {key: value for key, value in checkpoint.items() if key != "checkpoint_digest"}
    actual = _native_digest(QWEN_CAUSAL_CHECKPOINT_SCHEMA, payload)
    if checkpoint["checkpoint_digest"] != actual:
        raise QwenStateAdapterRefused("native Qwen checkpoint digest mismatch")
    return payload


class QwenCausalStateAdapter:
    """Translate one native VL-I Qwen value-head checkpoint into ModelStateSnapshot v2.

    The adapter preserves the native head's own checkpoint digest and chain
    identity. It does not reinterpret or replace the Qwen transition equations.
    """

    def __init__(self, *, revision: str = "1") -> None:
        if type(revision) is not str or not revision:
            raise ContractError("adapter revision must be a non-empty string")
        self.revision = revision
        self.realizer = RealizerSpec(
            QWEN_ADAPTER_ID,
            revision,
            ("model-state.capture.v1", "model-state.restore.v1"),
            numerical_semantics="native-vli-qwen-causal-head-checkpoint",
            evidence_tier="local",
        )

    @staticmethod
    def _head_tensor_names(head_id: int) -> tuple[str, str]:
        if type(head_id) is not int or not 0 <= head_id < 48:
            raise QwenStateAdapterRefused("native Qwen value head must be in [0, 48)")
        prefix = f"qwen.head.{head_id:02d}"
        return f"{prefix}.convolution_history", f"{prefix}.recurrent_state"

    def capture(
        self,
        native_head: Any,
        *,
        trained_ground: Mapping[str, Any],
        model_ground: ModelGroundSpec,
        graph: NeuralGraphSpec,
        input_prefix: SourceRef,
        sequence_id: str,
        page_store: ContentAddressedPageStore,
        parent: ModelStateSnapshot | None = None,
    ) -> tuple[ModelStateSnapshot, ObservationReceipt]:
        """Capture a native head checkpoint as F64 CAS tensors and a bound receipt."""
        if not isinstance(model_ground, ModelGroundSpec) or not isinstance(graph, NeuralGraphSpec):
            raise ContractError("capture requires ModelGroundSpec and NeuralGraphSpec")
        if graph.model_ground.digest != model_ground.digest:
            raise QwenStateAdapterRefused("neural graph is not bound to the supplied ModelGround")
        if not isinstance(input_prefix, SourceRef):
            raise ContractError("input_prefix must be the SourceRef of the consumed token prefix")
        if not isinstance(page_store, ContentAddressedPageStore):
            raise ContractError("page_store must be a ContentAddressedPageStore")
        if not hasattr(native_head, "checkpoint") or not callable(native_head.checkpoint):
            raise ContractError("native_head must expose checkpoint()")
        ground = _validate_trained_ground(
            trained_ground, model_id=model_ground.model_id, revision=model_ground.revision
        )
        native_head_ground = getattr(native_head, "g", None)
        if not isinstance(native_head_ground, Mapping) or any(
            native_head_ground.get(key) != ground[key]
            for key in ("model", "revision", "ground_digest")
        ):
            raise QwenStateAdapterRefused("native head instance is bound to a different trained Ground")

        native_checkpoint = native_head.checkpoint()
        checkpoint = _checkpoint_payload(native_checkpoint)
        native_checkpoint_digest = native_checkpoint["checkpoint_digest"]
        head_id = checkpoint["head_id"]
        history = _finite_rows(
            checkpoint["history"], width=QWEN_HISTORY_WIDTH,
            maximum_rows=QWEN_MAX_HISTORY, label="native convolution history",
        )
        recurrent = _finite_rows(
            checkpoint["state"], width=QWEN_HEAD_WIDTH,
            maximum_rows=QWEN_HEAD_WIDTH, label="native recurrent state",
        )
        if recurrent is not None and len(recurrent) != QWEN_HEAD_WIDTH:
            raise QwenStateAdapterRefused("native recurrent state must be 128x128")
        if _native_state_digest(history) != checkpoint["history_state_digest"]:
            raise QwenStateAdapterRefused("native convolution history digest differs")
        if _native_state_digest(recurrent) != checkpoint["recurrent_state_digest"]:
            raise QwenStateAdapterRefused("native recurrent state digest differs")

        history_name, recurrent_name = self._head_tensor_names(head_id)
        if history is None:
            history_shape, history_bytes = (0, QWEN_HISTORY_WIDTH), b""
        else:
            history_shape, history_bytes = _pack_f64(history)
        if recurrent is None:
            recurrent_shape, recurrent_bytes = (0, QWEN_HEAD_WIDTH), b""
        else:
            recurrent_shape, recurrent_bytes = _pack_f64(recurrent)

        tensors = (
            ModelStateTensor.from_bytes(
                history_name, "F64", history_shape, history_bytes, page_store
            ),
            ModelStateTensor.from_bytes(
                recurrent_name, "F64", recurrent_shape, recurrent_bytes, page_store
            ),
        )
        if type(checkpoint["position"]) is not int or not 0 <= checkpoint["position"] <= QWEN_MAX_STEPS:
            raise QwenStateAdapterRefused("native Qwen checkpoint position is outside its 32-step contract")
        if checkpoint["ground_digest"] != ground["ground_digest"]:
            raise QwenStateAdapterRefused("native checkpoint Ground digest differs")
        if checkpoint["head_id"] != getattr(native_head, "head_id", None):
            raise QwenStateAdapterRefused("native checkpoint head ID differs from runtime instance")
        if checkpoint["position"] != getattr(native_head, "position", None):
            raise QwenStateAdapterRefused("native checkpoint position differs from runtime instance")
        if checkpoint["chain"] != getattr(native_head, "chain", None):
            raise QwenStateAdapterRefused("native checkpoint chain differs from runtime instance")
        if checkpoint["genesis"] != getattr(native_head, "genesis", None):
            raise QwenStateAdapterRefused("native checkpoint genesis differs from runtime instance")

        cursor = {
            "runtime_family": QWEN_CURSOR_FAMILY,
            "native_checkpoint_schema": QWEN_CAUSAL_CHECKPOINT_SCHEMA,
            "native_checkpoint_digest": native_checkpoint_digest,
            "native_ground_digest": ground["ground_digest"],
            "native_model": ground["model"],
            "native_revision": ground["revision"],
            "index_sha256": ground["index_sha256"],
            "index_ground_digest": ground["index_ground_digest"],
            "head_id": head_id,
            "native_position": checkpoint["position"],
            "genesis": checkpoint["genesis"],
            "chain": checkpoint["chain"],
            "history_present": history is not None,
            "recurrent_state_present": recurrent is not None,
            "history_state_digest": checkpoint["history_state_digest"],
            "recurrent_state_digest": checkpoint["recurrent_state_digest"],
        }

        state_payload_digest = canonical_digest(
            "structural-vision.model-state-payload.v1",
            {"tensors": [tensor.to_dict() for tensor in sorted(tensors, key=lambda item: item.name)]},
        )
        observation = {
            "kind": "model-state-snapshot",
            "sequence_id": sequence_id,
            "state_kind": "recurrent",
            "position": checkpoint["position"],
            "input_prefix_digest": input_prefix.content_digest,
            "model_ground_digest": model_ground.digest,
            "neural_graph_digest": graph.digest,
            "state_payload_digest": state_payload_digest,
            "tensors": sorted(tensor.name for tensor in tensors),
            "runtime_cursor": cursor,
        }
        intention = ObserverIntention(
            ground=model_ground.ref,
            subject=input_prefix,
            task="model-state.capture.v1",
            observation=observation,
            coordinate_domain="vl-i.qwen-causal-head.state.v1",
            projection=tuple(sorted(tensor.name for tensor in tensors)),
            action_alphabet=(),
            horizon=None,
            budget=ResourceVector(
                latency_ns=10_000_000_000,
                compute_ops=1_000_000,
                memory_bytes=sum(tensor.byte_length for tensor in tensors),
                bytes_read=sum(tensor.byte_length for tensor in tensors),
                verification_ops=1_000_000,
                recovery_ops=1_000_000,
            ),
            authority_requirements=("read-pinned-qwen-source", "capture-native-causal-head-state"),
        )
        receipt = ObservationReceipt(
            source=input_prefix,
            representation=RepresentationRef.from_payload(
                "structural-vision.vli-qwen-causal-head-state",
                self.revision,
                {
                    "native_checkpoint_digest": native_checkpoint_digest,
                    "native_ground_digest": ground["ground_digest"],
                    "cursor": cursor,
                    "tensor_descriptors": [tensor.to_dict() for tensor in sorted(tensors, key=lambda item: item.name)],
                },
            ),
            ground=model_ground.ref,
            intention=intention,
            realizer=self.realizer,
            status=EpistemicStatus.BOUNDED,
            output_digest=state_payload_digest,
            evidence_scope="native-vli-qwen-selected-head-state-and-upstream-checkpoint-digest",
            resources=ResourceVector(
                latency_ns=1,
                compute_ops=0,
                memory_bytes=sum(tensor.byte_length for tensor in tensors),
                bytes_read=sum(tensor.byte_length for tensor in tensors),
                verification_ops=2,
            ),
            metadata={
                "native_runtime_schema": QWEN_CAUSAL_HEAD_SCHEMA,
                "native_checkpoint_digest": native_checkpoint_digest,
                "native_index_sha256": ground["index_sha256"],
                "native_head_id": head_id,
                "native_position": checkpoint["position"],
                "full_model_inference": False,
                "transition_replay_verified": False,
            },
        )
        snapshot = ModelStateSnapshot.create(
            model_ground=model_ground,
            graph=graph,
            sequence_id=sequence_id,
            state_kind="recurrent",
            position=checkpoint["position"],
            input_prefix_digest=input_prefix.content_digest,
            receipt=receipt,
            tensors=tensors,
            parent=parent,
            cursor=cursor,
        )
        return snapshot, receipt

    @staticmethod
    def _restore_bytes(restored: RestoredModelState, name: str, max_state_bytes: int) -> bytes:
        descriptor = restored.tensors[name]
        if descriptor.byte_length > max_state_bytes:
            raise QwenStateAdapterRefused("native state tensor exceeds restore byte ceiling")
        # The underlying reads remain bounded; only the native runtime's own
        # required state arrays are materialized here.
        return b"".join(restored.iter_tensor_chunks(name, chunk_size=MAX_WINDOW))

    def restore(
        self,
        restored: RestoredModelState,
        *,
        native_head_type: Any,
        trained_ground: Mapping[str, Any],
        max_state_bytes: int = 2 * 1024 * 1024,
    ) -> Any:
        """Reconstruct the upstream checkpoint and delegate final admission to VL-I."""
        if not isinstance(restored, RestoredModelState):
            raise ContractError("restored must be a RestoredModelState")
        if type(max_state_bytes) is not int or max_state_bytes < 0:
            raise ContractError("max_state_bytes must be a non-negative integer")
        if not callable(getattr(native_head_type, "restore", None)):
            raise ContractError("native_head_type must expose classmethod restore()")
        snapshot = restored.snapshot
        if snapshot.state_kind != "recurrent":
            raise QwenStateAdapterRefused("native Qwen selected-head checkpoint requires recurrent state kind")
        if (
            restored.receipt.get("realizer", {}).get("realizer_id") != QWEN_ADAPTER_ID
            or restored.receipt.get("realizer", {}).get("revision") != self.revision
        ):
            raise QwenStateAdapterRefused("state snapshot was not captured by this Qwen adapter revision")
        try:
            restored.verify_all()
        except Exception as exc:
            raise QwenStateAdapterRefused("restored Qwen state pages failed verification") from exc
        cursor = thaw_json(snapshot.cursor)
        required_cursor = {
            "runtime_family", "native_checkpoint_schema", "native_checkpoint_digest",
            "native_ground_digest", "native_model", "native_revision", "index_sha256",
            "index_ground_digest", "head_id", "native_position", "genesis", "chain",
            "history_present", "recurrent_state_present", "history_state_digest",
            "recurrent_state_digest",
        }
        if set(cursor) != required_cursor or cursor["runtime_family"] != QWEN_CURSOR_FAMILY:
            raise QwenStateAdapterRefused("snapshot runtime cursor is not a Qwen causal-head cursor")
        for field in (
            "native_checkpoint_digest", "native_ground_digest", "index_sha256",
            "index_ground_digest", "genesis", "chain",
        ):
            value = cursor[field]
            if (
                type(value) is not str or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise QwenStateAdapterRefused(f"native cursor field {field} is not a SHA-256 digest")
        if (
            type(cursor["head_id"]) is not int or not 0 <= cursor["head_id"] < 48
            or type(cursor["native_position"]) is not int
            or not 0 <= cursor["native_position"] <= QWEN_MAX_STEPS
            or type(cursor["history_present"]) is not bool
            or type(cursor["recurrent_state_present"]) is not bool
        ):
            raise QwenStateAdapterRefused("native Qwen cursor position or presence flags are invalid")
        ground = _validate_trained_ground(
            trained_ground, model_id=snapshot.model_id, revision=snapshot.model_revision
        )
        if (
            cursor["native_checkpoint_schema"] != QWEN_CAUSAL_CHECKPOINT_SCHEMA
            or cursor["native_ground_digest"] != ground["ground_digest"]
            or cursor["native_model"] != ground["model"]
            or cursor["native_revision"] != ground["revision"]
            or cursor["index_sha256"] != ground["index_sha256"]
            or cursor["index_ground_digest"] != ground["index_ground_digest"]
            or snapshot.model_id != ground["model"]
            or snapshot.model_revision != ground["revision"]
            or snapshot.position != cursor["native_position"]
        ):
            raise QwenStateAdapterRefused("Qwen cursor source or position identity differs from the supplied Ground")

        history_name, recurrent_name = self._head_tensor_names(cursor["head_id"])
        history = _unpack_f64(
            restored, history_name, expected_width=QWEN_HISTORY_WIDTH,
            present=cursor["history_present"], max_bytes=max_state_bytes,
        )
        recurrent = _unpack_f64(
            restored, recurrent_name, expected_width=QWEN_HEAD_WIDTH,
            present=cursor["recurrent_state_present"], max_bytes=max_state_bytes,
        )
        if _native_state_digest(history) != cursor["history_state_digest"]:
            raise QwenStateAdapterRefused("restored native convolution state digest mismatch")
        if _native_state_digest(recurrent) != cursor["recurrent_state_digest"]:
            raise QwenStateAdapterRefused("restored native recurrent state digest mismatch")
        payload = {
            "schema": QWEN_CAUSAL_CHECKPOINT_SCHEMA,
            "ground_digest": ground["ground_digest"],
            "head_id": cursor["head_id"],
            "position": cursor["native_position"],
            "genesis": cursor["genesis"],
            "chain": cursor["chain"],
            "history": history,
            "state": recurrent,
            "history_state_digest": cursor["history_state_digest"],
            "recurrent_state_digest": cursor["recurrent_state_digest"],
        }
        expected_checkpoint_digest = cursor["native_checkpoint_digest"]
        if _native_digest(QWEN_CAUSAL_CHECKPOINT_SCHEMA, payload) != expected_checkpoint_digest:
            raise QwenStateAdapterRefused("reconstructed native Qwen checkpoint digest mismatch")
        checkpoint = {**payload, "checkpoint_digest": expected_checkpoint_digest}
        native_head = native_head_type.restore(
            dict(ground),
            checkpoint,
            expected_checkpoint_digest=expected_checkpoint_digest,
        )
        if (
            getattr(native_head, "head_id", None) != cursor["head_id"]
            or getattr(native_head, "position", None) != cursor["native_position"]
            or getattr(native_head, "genesis", None) != cursor["genesis"]
            or getattr(native_head, "chain", None) != cursor["chain"]
        ):
            raise QwenStateAdapterRefused("VL-I native restore returned a different causal cursor")
        restored_checkpoint = native_head.checkpoint()
        if _checkpoint_payload(restored_checkpoint) != payload:
            raise QwenStateAdapterRefused("VL-I native restore did not reproduce the exact native checkpoint")
        return native_head

    @staticmethod
    def compare_next_step(
        uninterrupted_head: Any,
        resumed_head: Any,
        *,
        uninterrupted_nav: Any,
        resumed_nav: Any,
        hidden: list[float],
        row_witness: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Compare one continuation step on independent but source-equivalent navigators."""
        for attribute in ("head_id", "position", "genesis", "chain"):
            if getattr(uninterrupted_head, attribute, None) != getattr(resumed_head, attribute, None):
                raise QwenStateAdapterRefused("native heads do not begin from the same causal cursor")
        left = uninterrupted_head.next(
            uninterrupted_nav, hidden, dict(row_witness),
            expected_head=uninterrupted_head.chain,
        )
        right = resumed_head.next(
            resumed_nav, hidden, dict(row_witness),
            expected_head=resumed_head.chain,
        )
        left_checkpoint = _checkpoint_payload(uninterrupted_head.checkpoint())
        right_checkpoint = _checkpoint_payload(resumed_head.checkpoint())
        if left != right or left_checkpoint != right_checkpoint:
            raise QwenStateAdapterRefused("resumed native Qwen step differs from uninterrupted execution")
        return {
            "status": "PASS",
            "model": left.get("model"),
            "revision": left.get("revision"),
            "head_id": left.get("head"),
            "position": uninterrupted_head.position,
            "observation_digest": left.get("observation_digest"),
            "native_checkpoint_digest": uninterrupted_head.checkpoint()["checkpoint_digest"],
            "uninterrupted_state_digest": _native_state_digest(uninterrupted_head.state),
            "resumed_state_digest": _native_state_digest(resumed_head.state),
            "output_and_next_state_equal": True,
            "scope": "one native trained Qwen Gated DeltaNet value head; not full-model inference",
        }



QWEN_HEAD_SET_CURSOR_FAMILY = "vl-i.qwen-causal-head-set.runtime-cursor.v1"
QWEN_HEAD_SET_ADAPTER_ID = "structural-vision.integration.vli-qwen-causal-head-set"


class QwenCausalHeadSetAdapter:
    """Atomic snapshot/restore and staged advancement for a set of native Qwen heads.

    The default set contains all 48 Gated DeltaNet value heads. Tests and
    partial experiments may provide a smaller explicit head_ids tuple; the
    cursor records that exact coverage and never implies a complete layer
    unless all 48 IDs are present.
    """

    def __init__(self, *, head_ids: tuple[int, ...] = tuple(range(48)), revision: str = "1") -> None:
        if isinstance(head_ids, (str, bytes)):
            raise ContractError("head_ids must be a sequence of integer IDs")
        ids = tuple(head_ids)
        if (
            not ids
            or any(type(head_id) is not int or not 0 <= head_id < 48 for head_id in ids)
            or len(ids) != len(set(ids))
        ):
            raise ContractError("head_ids must be a non-empty set of unique IDs in [0,48)")
        self.head_ids = tuple(sorted(ids))
        self.revision = revision
        self.realizer = RealizerSpec(
            QWEN_HEAD_SET_ADAPTER_ID,
            revision,
            ("model-state.capture.v1", "model-state.restore.v1", "model-state.advance.transactional.v1"),
            numerical_semantics="native-vli-qwen-causal-head-set-checkpoints",
            evidence_tier="local",
        )
        self._single = QwenCausalStateAdapter(revision=revision)

    @property
    def is_complete_48_head_set(self) -> bool:
        return self.head_ids == tuple(range(48))

    def _validate_heads(self, heads: Mapping[int, Any], trained_ground: Mapping[str, Any]) -> tuple[dict[int, Any], dict[str, Any], int]:
        if not isinstance(heads, Mapping) or set(heads) != set(self.head_ids):
            raise QwenStateAdapterRefused("native head mapping does not match the adapter's declared head IDs")
        if not isinstance(trained_ground, Mapping):
            raise ContractError("trained_ground must be the native VL-I Ground mapping")
        ground = _validate_trained_ground(
            trained_ground,
            model_id=str(trained_ground.get("model", "")),
            revision=str(trained_ground.get("revision", "")),
        )
        normalized: dict[int, Any] = {}
        positions: set[int] = set()
        for head_id in self.head_ids:
            head = heads[head_id]
            if (
                getattr(head, "head_id", None) != head_id
                or not callable(getattr(head, "checkpoint", None))
            ):
                raise QwenStateAdapterRefused(f"native head {head_id} does not match its mapping key")
            native_ground = getattr(head, "g", None)
            if not isinstance(native_ground, Mapping) or any(
                native_ground.get(key) != ground[key]
                for key in ("model", "revision", "ground_digest", "index_sha256", "index_ground_digest")
            ):
                raise QwenStateAdapterRefused("head set contains mixed native Ground or index identities")
            checkpoint = _checkpoint_payload(head.checkpoint())
            if (
                checkpoint["head_id"] != head_id
                or checkpoint["ground_digest"] != ground["ground_digest"]
                or checkpoint["position"] != getattr(head, "position", None)
            ):
                raise QwenStateAdapterRefused(f"native head {head_id} checkpoint identity differs")
            positions.add(checkpoint["position"])
            normalized[head_id] = head
        if len(positions) != 1:
            raise QwenStateAdapterRefused("all heads in one causal layer set must share the same native position")
        return normalized, ground, positions.pop()

    def capture(
        self,
        heads: Mapping[int, Any],
        *,
        trained_ground: Mapping[str, Any],
        model_ground: ModelGroundSpec,
        graph: NeuralGraphSpec,
        input_prefix: SourceRef,
        sequence_id: str,
        page_store: ContentAddressedPageStore,
        parent: ModelStateSnapshot | None = None,
    ) -> tuple[ModelStateSnapshot, ObservationReceipt]:
        """Capture every configured head in one ModelStateSnapshot and one receipt."""
        if not isinstance(model_ground, ModelGroundSpec) or not isinstance(graph, NeuralGraphSpec):
            raise ContractError("capture requires ModelGroundSpec and NeuralGraphSpec")
        if graph.model_ground.digest != model_ground.digest:
            raise QwenStateAdapterRefused("neural graph is not bound to the supplied ModelGround")
        if not isinstance(input_prefix, SourceRef):
            raise ContractError("input_prefix must identify the exact consumed token prefix")
        if not isinstance(page_store, ContentAddressedPageStore):
            raise ContractError("page_store must be a ContentAddressedPageStore")
        if not isinstance(trained_ground, Mapping):
            raise ContractError("trained_ground must be the native VL-I Ground mapping")
        if (
            model_ground.model_id != trained_ground.get("model")
            or model_ground.revision != trained_ground.get("revision")
        ):
            raise QwenStateAdapterRefused("Structural Vision ModelGround differs from native Qwen source")
        normalized, ground, position = self._validate_heads(heads, trained_ground)

        tensors: list[ModelStateTensor] = []
        head_cursors: list[dict[str, Any]] = []
        for head_id in self.head_ids:
            native_head = normalized[head_id]
            native_checkpoint = native_head.checkpoint()
            checkpoint = _checkpoint_payload(native_checkpoint)
            history = _finite_rows(
                checkpoint["history"], width=QWEN_HISTORY_WIDTH,
                maximum_rows=QWEN_MAX_HISTORY, label=f"head {head_id} convolution history",
            )
            recurrent = _finite_rows(
                checkpoint["state"], width=QWEN_HEAD_WIDTH,
                maximum_rows=QWEN_HEAD_WIDTH, label=f"head {head_id} recurrent state",
            )
            if recurrent is not None and len(recurrent) != QWEN_HEAD_WIDTH:
                raise QwenStateAdapterRefused(f"head {head_id} recurrent state is not 128x128")
            if (
                _native_state_digest(history) != checkpoint["history_state_digest"]
                or _native_state_digest(recurrent) != checkpoint["recurrent_state_digest"]
            ):
                raise QwenStateAdapterRefused(f"head {head_id} native state digest mismatch")

            history_name, recurrent_name = self._single._head_tensor_names(head_id)
            history_shape, history_bytes = (
                ((0, QWEN_HISTORY_WIDTH), b"") if history is None else _pack_f64(history)
            )
            recurrent_shape, recurrent_bytes = (
                ((0, QWEN_HEAD_WIDTH), b"") if recurrent is None else _pack_f64(recurrent)
            )
            tensors.extend((
                ModelStateTensor.from_bytes(
                    history_name, "F64", history_shape, history_bytes, page_store
                ),
                ModelStateTensor.from_bytes(
                    recurrent_name, "F64", recurrent_shape, recurrent_bytes, page_store
                ),
            ))
            head_cursors.append({
                "head_id": head_id,
                "native_checkpoint_digest": native_checkpoint["checkpoint_digest"],
                "genesis": checkpoint["genesis"],
                "chain": checkpoint["chain"],
                "history_present": history is not None,
                "recurrent_state_present": recurrent is not None,
                "history_state_digest": checkpoint["history_state_digest"],
                "recurrent_state_digest": checkpoint["recurrent_state_digest"],
            })

        cursor = {
            "runtime_family": QWEN_HEAD_SET_CURSOR_FAMILY,
            "native_checkpoint_schema": QWEN_CAUSAL_CHECKPOINT_SCHEMA,
            "native_model": ground["model"],
            "native_revision": ground["revision"],
            "native_ground_digest": ground["ground_digest"],
            "index_sha256": ground["index_sha256"],
            "index_ground_digest": ground["index_ground_digest"],
            "head_ids": list(self.head_ids),
            "native_position": position,
            "heads": head_cursors,
            "coverage": "complete_48_value_heads" if self.is_complete_48_head_set else "declared_head_subset",
        }
        tensor_tuple = tuple(tensors)
        ordered_tensors = tuple(sorted(tensor_tuple, key=lambda item: item.name))
        state_payload_digest = canonical_digest(
            "structural-vision.model-state-payload.v1",
            {"tensors": [tensor.to_dict() for tensor in ordered_tensors]},
        )
        observation = {
            "kind": "model-state-snapshot",
            "sequence_id": sequence_id,
            "state_kind": "recurrent",
            "position": position,
            "input_prefix_digest": input_prefix.content_digest,
            "model_ground_digest": model_ground.digest,
            "neural_graph_digest": graph.digest,
            "state_payload_digest": state_payload_digest,
            "tensors": [tensor.name for tensor in ordered_tensors],
            "runtime_cursor": cursor,
        }
        intention = ObserverIntention(
            ground=model_ground.ref,
            subject=input_prefix,
            task="model-state.capture.v1",
            observation=observation,
            coordinate_domain="vl-i.qwen-causal-head-set.state.v1",
            projection=tuple(tensor.name for tensor in ordered_tensors),
            budget=ResourceVector(
                latency_ns=10_000_000_000,
                compute_ops=10_000_000,
                memory_bytes=sum(tensor.byte_length for tensor in ordered_tensors),
                bytes_read=sum(tensor.byte_length for tensor in ordered_tensors),
                verification_ops=10_000_000,
                recovery_ops=10_000_000,
            ),
            authority_requirements=("read-pinned-qwen-source", "capture-all-configured-native-head-states"),
        )
        receipt = ObservationReceipt(
            source=input_prefix,
            representation=RepresentationRef.from_payload(
                "structural-vision.vli-qwen-causal-head-set-state",
                self.revision,
                {
                    "native_ground_digest": ground["ground_digest"],
                    "index_sha256": ground["index_sha256"],
                    "head_cursors": head_cursors,
                    "tensor_descriptors": [tensor.to_dict() for tensor in ordered_tensors],
                },
            ),
            ground=model_ground.ref,
            intention=intention,
            realizer=self.realizer,
            status=EpistemicStatus.BOUNDED,
            output_digest=state_payload_digest,
            evidence_scope="native-vli-qwen-selected-head-set-state-and-upstream-checkpoint-digests",
            resources=ResourceVector(
                latency_ns=1,
                compute_ops=0,
                memory_bytes=sum(tensor.byte_length for tensor in ordered_tensors),
                bytes_read=sum(tensor.byte_length for tensor in ordered_tensors),
                verification_ops=len(ordered_tensors),
            ),
            metadata={
                "native_runtime_schema": QWEN_CAUSAL_HEAD_SCHEMA,
                "head_ids": list(self.head_ids),
                "head_coverage": cursor["coverage"],
                "native_position": position,
                "full_model_inference": False,
                "full_transformer_layer": False,
                "transition_replay_verified": False,
            },
        )
        snapshot = ModelStateSnapshot.create(
            model_ground=model_ground,
            graph=graph,
            sequence_id=sequence_id,
            state_kind="recurrent",
            position=position,
            input_prefix_digest=input_prefix.content_digest,
            receipt=receipt,
            tensors=ordered_tensors,
            parent=parent,
            cursor=cursor,
        )
        return snapshot, receipt

    def restore(
        self,
        restored: RestoredModelState,
        *,
        native_head_type: Any,
        trained_ground: Mapping[str, Any],
        max_state_bytes: int = 2 * 1024 * 1024,
    ) -> dict[int, Any]:
        """Restore the declared head set only after every page and native checkpoint verifies."""
        if not isinstance(restored, RestoredModelState):
            raise ContractError("restored must be a RestoredModelState")
        if type(max_state_bytes) is not int or max_state_bytes < 0:
            raise ContractError("max_state_bytes must be a non-negative integer")
        if not callable(getattr(native_head_type, "restore", None)):
            raise ContractError("native_head_type must expose classmethod restore()")
        snapshot = restored.snapshot
        if snapshot.state_kind != "recurrent":
            raise QwenStateAdapterRefused("Qwen head-set snapshot must use recurrent state kind")
        if restored.receipt.get("realizer", {}).get("realizer_id") != QWEN_HEAD_SET_ADAPTER_ID:
            raise QwenStateAdapterRefused("snapshot was not captured by the Qwen head-set adapter")
        try:
            restored.verify_all()
        except Exception as exc:
            raise QwenStateAdapterRefused("Qwen head-set tensor pages failed verification") from exc

        cursor = thaw_json(snapshot.cursor)
        receipt = thaw_json(restored.receipt)
        intention = receipt.get("intention", {})
        if (
            receipt.get("output_digest") != snapshot.state_payload_digest
            or receipt.get("receipt_digest") != snapshot.observation_receipt_digest
            or intention.get("task") != "model-state.capture.v1"
            or intention.get("subject", {}).get("content_digest") != snapshot.input_prefix_digest
            or intention.get("observation", {}).get("runtime_cursor") != cursor
            or intention.get("ground", {}).get("spec_digest") != snapshot.model_ground_digest
        ):
            raise QwenStateAdapterRefused("restored head-set receipt does not bind the exact cursor and tensor payload")
        required = {
            "runtime_family", "native_checkpoint_schema", "native_model", "native_revision",
            "native_ground_digest", "index_sha256", "index_ground_digest",
            "head_ids", "native_position", "heads", "coverage",
        }
        if set(cursor) != required or cursor["runtime_family"] != QWEN_HEAD_SET_CURSOR_FAMILY:
            raise QwenStateAdapterRefused("snapshot cursor is not a native Qwen head-set cursor")
        if cursor["head_ids"] != list(self.head_ids) or not isinstance(cursor["heads"], list) or len(cursor["heads"]) != len(self.head_ids):
            raise QwenStateAdapterRefused("persisted head coverage differs from the adapter configuration")
        expected_tensor_names = {
            name
            for head_id in self.head_ids
            for name in self._single._head_tensor_names(head_id)
        }
        if set(restored.tensors) != expected_tensor_names:
            raise QwenStateAdapterRefused("persisted tensor directory differs from the exact declared head set")
        ground = _validate_trained_ground(
            trained_ground, model_id=snapshot.model_id, revision=snapshot.model_revision
        )
        for key in (
            "native_ground_digest", "index_sha256", "index_ground_digest",
        ):
            value = cursor[key]
            if (
                type(value) is not str or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                or value != ground[{"native_ground_digest": "ground_digest"}.get(key, key)]
            ):
                raise QwenStateAdapterRefused(f"native head-set cursor {key} differs from trained Ground")
        if (
            cursor["native_model"] != ground["model"]
            or cursor["native_revision"] != ground["revision"]
            or cursor["native_checkpoint_schema"] != QWEN_CAUSAL_CHECKPOINT_SCHEMA
            or cursor["native_position"] != snapshot.position
        ):
            raise QwenStateAdapterRefused("native head-set source or position identity differs")
        if cursor["coverage"] != (
            "complete_48_value_heads" if self.is_complete_48_head_set else "declared_head_subset"
        ):
            raise QwenStateAdapterRefused("native head-set coverage label differs from declared head IDs")

        output: dict[int, Any] = {}
        common_position = cursor["native_position"]
        for meta in cursor["heads"]:
            expected_meta = {
                "head_id", "native_checkpoint_digest", "genesis", "chain",
                "history_present", "recurrent_state_present",
                "history_state_digest", "recurrent_state_digest",
            }
            if not isinstance(meta, dict) or set(meta) != expected_meta:
                raise QwenStateAdapterRefused("native per-head cursor fields are malformed")
            head_id = meta["head_id"]
            if type(head_id) is not int or head_id not in self.head_ids or head_id in output:
                raise QwenStateAdapterRefused("native per-head cursor ID is duplicated or unexpected")
            for field in ("native_checkpoint_digest", "genesis", "chain"):
                value = meta[field]
                if (
                    type(value) is not str or len(value) != 64
                    or any(character not in "0123456789abcdef" for character in value)
                ):
                    raise QwenStateAdapterRefused(f"native head {head_id} {field} is not a SHA-256 digest")
            for field in ("history_present", "recurrent_state_present"):
                if type(meta[field]) is not bool:
                    raise QwenStateAdapterRefused(f"native head {head_id} {field} must be boolean")

            history_name, recurrent_name = self._single._head_tensor_names(head_id)
            history = _unpack_f64(
                restored, history_name, expected_width=QWEN_HISTORY_WIDTH,
                present=meta["history_present"], max_bytes=max_state_bytes,
            )
            recurrent = _unpack_f64(
                restored, recurrent_name, expected_width=QWEN_HEAD_WIDTH,
                present=meta["recurrent_state_present"], max_bytes=max_state_bytes,
            )
            if (
                _native_state_digest(history) != meta["history_state_digest"]
                or _native_state_digest(recurrent) != meta["recurrent_state_digest"]
            ):
                raise QwenStateAdapterRefused(f"native head {head_id} state digest mismatch")
            payload = {
                "schema": QWEN_CAUSAL_CHECKPOINT_SCHEMA,
                "ground_digest": ground["ground_digest"],
                "head_id": head_id,
                "position": common_position,
                "genesis": meta["genesis"],
                "chain": meta["chain"],
                "history": history,
                "state": recurrent,
                "history_state_digest": meta["history_state_digest"],
                "recurrent_state_digest": meta["recurrent_state_digest"],
            }
            expected_digest = meta["native_checkpoint_digest"]
            if _native_digest(QWEN_CAUSAL_CHECKPOINT_SCHEMA, payload) != expected_digest:
                raise QwenStateAdapterRefused(f"native head {head_id} checkpoint digest mismatch")
            native_head = native_head_type.restore(
                dict(ground),
                {**payload, "checkpoint_digest": expected_digest},
                expected_checkpoint_digest=expected_digest,
            )
            if (
                getattr(native_head, "head_id", None) != head_id
                or getattr(native_head, "position", None) != common_position
                or getattr(native_head, "genesis", None) != meta["genesis"]
                or getattr(native_head, "chain", None) != meta["chain"]
                or _checkpoint_payload(native_head.checkpoint()) != payload
            ):
                raise QwenStateAdapterRefused(f"native head {head_id} did not restore its exact checkpoint")
            output[head_id] = native_head
        if set(output) != set(self.head_ids):
            raise QwenStateAdapterRefused("native restored head set is incomplete")
        return output

    def advance_transactionally(
        self,
        heads: Mapping[int, Any],
        *,
        native_head_type: Any,
        trained_ground: Mapping[str, Any],
        nav: Any,
        hidden: list[float],
        row_witness: Mapping[str, Any],
    ) -> tuple[dict[int, Any], dict[int, dict[str, Any]]]:
        """Execute on restored clones; live input heads are never mutated by a partial failure."""
        normalized, ground, _position = self._validate_heads(heads, trained_ground)
        if not callable(getattr(native_head_type, "restore", None)):
            raise ContractError("native_head_type must expose classmethod restore()")
        staged: dict[int, Any] = {}
        for head_id in self.head_ids:
            checkpoint = normalized[head_id].checkpoint()
            _checkpoint_payload(checkpoint)
            clone = native_head_type.restore(
                dict(ground),
                checkpoint,
                expected_checkpoint_digest=checkpoint["checkpoint_digest"],
            )
            if _checkpoint_payload(clone.checkpoint()) != _checkpoint_payload(checkpoint):
                raise QwenStateAdapterRefused(f"failed to stage exact checkpoint for head {head_id}")
            staged[head_id] = clone

        results: dict[int, dict[str, Any]] = {}
        for head_id in self.head_ids:
            clone = staged[head_id]
            results[head_id] = clone.next(
                nav, hidden, dict(row_witness), expected_head=clone.chain
            )
        return staged, results

    def compare_next_step(
        self,
        uninterrupted_heads: Mapping[int, Any],
        resumed_heads: Mapping[int, Any],
        *,
        native_head_type: Any,
        trained_ground: Mapping[str, Any],
        uninterrupted_nav: Any,
        resumed_nav: Any,
        hidden: list[float],
        row_witness: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Require exact next observation and all-head next checkpoints after restoration."""
        left_input, _ground, _position = self._validate_heads(uninterrupted_heads, trained_ground)
        right_input, _right_ground, _right_position = self._validate_heads(resumed_heads, trained_ground)
        for head_id in self.head_ids:
            if _checkpoint_payload(left_input[head_id].checkpoint()) != _checkpoint_payload(
                right_input[head_id].checkpoint()
            ):
                raise QwenStateAdapterRefused(f"uninterrupted and resumed head {head_id} do not share an exact initial checkpoint")
        left_heads, left_results = self.advance_transactionally(
            uninterrupted_heads, native_head_type=native_head_type,
            trained_ground=trained_ground, nav=uninterrupted_nav,
            hidden=hidden, row_witness=row_witness,
        )
        right_heads, right_results = self.advance_transactionally(
            resumed_heads, native_head_type=native_head_type,
            trained_ground=trained_ground, nav=resumed_nav,
            hidden=hidden, row_witness=row_witness,
        )
        if left_results != right_results:
            raise QwenStateAdapterRefused("resumed Qwen head-set observations differ")
        for head_id in self.head_ids:
            if _checkpoint_payload(left_heads[head_id].checkpoint()) != _checkpoint_payload(
                right_heads[head_id].checkpoint()
            ):
                raise QwenStateAdapterRefused(f"resumed Qwen head {head_id} next-state differs")
        return {
            "status": "PASS",
            "head_ids": list(self.head_ids),
            "coverage": "complete_48_value_heads" if self.is_complete_48_head_set else "declared_head_subset",
            "position": next(iter(left_heads.values())).position,
            "per_head_observation_digests": {
                head_id: left_results[head_id].get("observation_digest")
                for head_id in self.head_ids
            },
            "per_head_checkpoint_digests": {
                head_id: left_heads[head_id].checkpoint()["checkpoint_digest"]
                for head_id in self.head_ids
            },
            "all_outputs_and_next_states_equal": True,
            "scope": "native Qwen Gated DeltaNet value-head set; not complete Transformer layer or model",
        }




__all__ = [
    "QWEN_ADAPTER_ID",
    "QWEN_CAUSAL_CHECKPOINT_SCHEMA",
    "QWEN_CAUSAL_HEAD_SCHEMA",
    "QWEN_CURSOR_FAMILY",
    "QWEN_HEAD_SET_ADAPTER_ID",
    "QWEN_HEAD_SET_CURSOR_FAMILY",
    "QwenCausalHeadSetAdapter",
    "QwenCausalStateAdapter",
    "QwenStateAdapterRefused",
]
