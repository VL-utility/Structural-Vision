"""Independently reproducible graph-lift and tensor source-range evidence receipts.

These receipts prove structural linkage and exact range coverage. They do not
authenticate arbitrary observed model bytes or certify declared operator laws.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from typing import Any

from .contracts import SourceScope, canonical_digest
from .contracts.canonical import freeze_mapping, thaw_json
from .model_ground import ModelGroundSpec, TensorDescriptor
from .neural_graph import NeuralGraphSpec
from .tensor_stream import TENSOR_STREAM_SCHEMA, TensorStreamRefused, TensorWindowStream


SOURCE_RANGE_RECEIPT_SCHEMA = "structural-vision.tensor-source-range-evidence.v1"
GRAPH_LIFT_RECEIPT_SCHEMA = "structural-vision.neural-graph-lift-receipt.v1"
GRAPH_LIFT_SCOPE = "model-bound-topology-and-parameter-range-linkage-only"


class GraphEvidenceRefused(ValueError):
    """A graph lift or tensor source-range evidence set is incomplete or inconsistent."""


def _digest(value: Any, label: str) -> str:
    if type(value) is not str or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise GraphEvidenceRefused(f"{label} must be a lowercase SHA-256 digest")
    return value


def _nonnegative(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise GraphEvidenceRefused(f"{label} must be a non-negative integer")
    return value


def _source_scope_summary(scopes: tuple[str, ...]) -> str:
    if not scopes:
        return "empty-complete-cover"
    unique = set(scopes)
    if unique == {SourceScope.OBSERVED_RANGE.value}:
        return "observed-complete-cover"
    if unique == {SourceScope.VERIFIED_RANGE.value}:
        return "verified-complete-cover"
    return "mixed-complete-cover"


@dataclass(frozen=True, slots=True)
class TensorSourceRangeEvidenceReceipt:
    """Digest-bound complete-cover evidence for one exact ModelGround tensor."""

    tensor_name: str
    tensor_descriptor_digest: str
    model_file_ref_digest: str
    header_digest: str
    stream_digest: str
    byte_length: int
    content_sha256: str
    source_scope_summary: str
    window_evidence: tuple[Mapping[str, Any], ...]
    receipt_digest: str = ""

    SCHEMA = SOURCE_RANGE_RECEIPT_SCHEMA

    def __post_init__(self) -> None:
        for value, name in (
            (self.tensor_name, "tensor_name"),
            (self.source_scope_summary, "source_scope_summary"),
        ):
            if type(value) is not str or not value.strip():
                raise GraphEvidenceRefused(f"{name} must be non-empty text")
        for value, name in (
            (self.tensor_descriptor_digest, "tensor_descriptor_digest"),
            (self.model_file_ref_digest, "model_file_ref_digest"),
            (self.header_digest, "header_digest"),
            (self.stream_digest, "stream_digest"),
            (self.content_sha256, "content_sha256"),
        ):
            _digest(value, name)
        _nonnegative(self.byte_length, "byte_length")
        windows = tuple(freeze_mapping(item, "window_evidence") for item in self.window_evidence)
        scopes: list[str] = []
        cursor = 0
        for index, window in enumerate(windows):
            expected = {
                "source",
                "source_digest",
                "scope",
                "tensor_range_offset",
                "byte_start",
                "byte_end",
                "byte_length",
                "window_sha256",
            }
            if set(window) != expected:
                raise GraphEvidenceRefused(f"window evidence {index} has an invalid field set")
            source = window["source"]
            if not isinstance(source, Mapping):
                raise GraphEvidenceRefused(f"window evidence {index} source is malformed")
            source_body = dict(source)
            source_digest = _digest(window["source_digest"], f"window {index} source_digest")
            if source.get("schema") != "structural-vision.source-ref.v1":
                raise GraphEvidenceRefused(f"window evidence {index} has an invalid SourceRef schema")
            if canonical_digest("structural-vision.source-ref.v1", source_body) != source_digest:
                raise GraphEvidenceRefused(f"window evidence {index} SourceRef digest mismatch")
            scope = window["scope"]
            if scope not in {
                SourceScope.OBSERVED_RANGE.value,
                SourceScope.VERIFIED_RANGE.value,
            }:
                raise GraphEvidenceRefused(f"window evidence {index} has an inadmissible source scope")
            source_scope = source.get("scope")
            if source_scope != scope:
                raise GraphEvidenceRefused(f"window evidence {index} scope differs from its SourceRef")
            offset = _nonnegative(window["tensor_range_offset"], f"window {index} offset")
            start = _nonnegative(window["byte_start"], f"window {index} byte_start")
            end = _nonnegative(window["byte_end"], f"window {index} byte_end")
            length = _nonnegative(window["byte_length"], f"window {index} byte_length")
            window_digest = _digest(window["window_sha256"], f"window {index} hash")
            if end - start != length:
                raise GraphEvidenceRefused(f"window evidence {index} byte range length is inconsistent")
            if self.byte_length > 0 and length == 0:
                raise GraphEvidenceRefused("zero-byte windows are not admissible in a non-empty tensor cover")
            if source.get("content_digest") != window_digest:
                raise GraphEvidenceRefused(f"window evidence {index} bytes differ from SourceRef content digest")
            locator = source.get("locator")
            if not isinstance(locator, Mapping):
                raise GraphEvidenceRefused(f"window evidence {index} SourceRef locator is malformed")
            if (
                locator.get("byte_start") != start
                or locator.get("byte_end") != end
                or locator.get("tensor_range_offset") != offset
            ):
                raise GraphEvidenceRefused(f"window evidence {index} SourceRef coordinates differ")
            if offset != cursor:
                relation = "overlap" if offset < cursor else "gap"
                raise GraphEvidenceRefused(f"window evidence contains a {relation} at relative byte {cursor}")
            cursor = offset + length
            scopes.append(scope)
        if cursor != self.byte_length:
            if self.byte_length == 0 and not windows:
                pass
            else:
                raise GraphEvidenceRefused(
                    f"source-range receipt covers {cursor} of {self.byte_length} bytes"
                )
        if _source_scope_summary(tuple(scopes)) != self.source_scope_summary:
            raise GraphEvidenceRefused("source scope summary differs from its window evidence")
        object.__setattr__(self, "window_evidence", windows)
        expected_digest = canonical_digest(self.SCHEMA, self.payload_dict())
        if self.receipt_digest:
            _digest(self.receipt_digest, "source range receipt_digest")
            if self.receipt_digest != expected_digest:
                raise GraphEvidenceRefused("source-range receipt digest mismatch")
        else:
            object.__setattr__(self, "receipt_digest", expected_digest)

    @classmethod
    def from_stream(cls, stream: TensorWindowStream) -> "TensorSourceRangeEvidenceReceipt":
        if not isinstance(stream, TensorWindowStream):
            raise GraphEvidenceRefused("source-range receipt requires a TensorWindowStream")
        window_evidence: list[dict[str, Any]] = []
        scopes: list[str] = []
        for window in stream.windows:
            source = window.source
            raw_digest = hashlib.sha256(window.data).hexdigest()
            if raw_digest != source.content_digest:
                raise GraphEvidenceRefused("tensor window bytes differ from their SourceRef content digest")
            locator = source.locator
            scope = source.scope.value
            scopes.append(scope)
            window_evidence.append({
                "source": source.to_dict(),
                "source_digest": source.digest,
                "scope": scope,
                "tensor_range_offset": locator.get("tensor_range_offset"),
                "byte_start": locator.get("byte_start"),
                "byte_end": locator.get("byte_end"),
                "byte_length": len(window.data),
                "window_sha256": raw_digest,
            })
        return cls(
            tensor_name=stream.tensor_name,
            tensor_descriptor_digest=stream.descriptor.digest,
            model_file_ref_digest=stream.model_file_ref_digest,
            header_digest=stream.header.header_digest,
            stream_digest=stream.digest,
            byte_length=stream.byte_length,
            content_sha256=stream.content_digest,
            source_scope_summary=_source_scope_summary(tuple(scopes)),
            window_evidence=tuple(window_evidence),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TensorSourceRangeEvidenceReceipt":
        expected = {
            "schema", "tensor_name", "tensor_descriptor_digest",
            "model_file_ref_digest", "header_digest", "stream_digest",
            "byte_length", "content_sha256", "source_scope_summary",
            "window_evidence", "complete_cover", "receipt_digest",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise GraphEvidenceRefused("tensor source-range receipt fields are invalid")
        if payload["schema"] != cls.SCHEMA or payload["complete_cover"] is not True:
            raise GraphEvidenceRefused("unsupported or incomplete tensor source-range receipt")
        try:
            receipt = cls(
                tensor_name=payload["tensor_name"],
                tensor_descriptor_digest=payload["tensor_descriptor_digest"],
                model_file_ref_digest=payload["model_file_ref_digest"],
                header_digest=payload["header_digest"],
                stream_digest=payload["stream_digest"],
                byte_length=payload["byte_length"],
                content_sha256=payload["content_sha256"],
                source_scope_summary=payload["source_scope_summary"],
                window_evidence=tuple(payload["window_evidence"]),
                receipt_digest=payload["receipt_digest"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, GraphEvidenceRefused):
                raise
            raise GraphEvidenceRefused("tensor source-range receipt could not be reconstructed") from exc
        if receipt.to_dict() != dict(payload):
            raise GraphEvidenceRefused("tensor source-range receipt is not canonically normalized")
        return receipt

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "tensor_name": self.tensor_name,
            "tensor_descriptor_digest": self.tensor_descriptor_digest,
            "model_file_ref_digest": self.model_file_ref_digest,
            "header_digest": self.header_digest,
            "stream_digest": self.stream_digest,
            "byte_length": self.byte_length,
            "content_sha256": self.content_sha256,
            "source_scope_summary": self.source_scope_summary,
            "window_evidence": [thaw_json(item) for item in self.window_evidence],
            "complete_cover": True,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload_dict(), "receipt_digest": self.receipt_digest}

    @property
    def digest(self) -> str:
        return self.receipt_digest

    def verify(self) -> bool:
        return self.receipt_digest == canonical_digest(self.SCHEMA, self.payload_dict())


@dataclass(frozen=True, slots=True)
class GraphLiftReceipt:
    """Source-bound proof of graph topology linkage and complete tensor parameter ranges."""

    model_id: str
    model_revision: str
    model_ground_digest: str
    tensor_directory_digest: str
    graph_digest: str
    graph_inputs: tuple[str, ...]
    graph_outputs: tuple[str, ...]
    parameter_bindings: tuple[Mapping[str, Any], ...]
    source_range_receipts: tuple[TensorSourceRangeEvidenceReceipt, ...]
    node_lifts: tuple[Mapping[str, Any], ...]
    unresolved_node_ids: tuple[str, ...]
    graph_lift_scope: str = GRAPH_LIFT_SCOPE
    operator_semantics_verified: bool = False
    receipt_digest: str = ""

    SCHEMA = GRAPH_LIFT_RECEIPT_SCHEMA

    def __post_init__(self) -> None:
        for value, name in (
            (self.model_id, "model_id"),
            (self.model_revision, "model_revision"),
            (self.graph_lift_scope, "graph_lift_scope"),
        ):
            if type(value) is not str or not value.strip():
                raise GraphEvidenceRefused(f"{name} must be non-empty text")
        for value, name in (
            (self.model_ground_digest, "model_ground_digest"),
            (self.tensor_directory_digest, "tensor_directory_digest"),
            (self.graph_digest, "graph_digest"),
        ):
            _digest(value, name)
        if self.graph_lift_scope != GRAPH_LIFT_SCOPE:
            raise GraphEvidenceRefused("unsupported graph-lift evidence scope")
        if self.operator_semantics_verified is not False:
            raise GraphEvidenceRefused(
                "graph-lift receipts do not certify operator semantics"
            )
        graph_inputs = tuple(self.graph_inputs)
        graph_outputs = tuple(self.graph_outputs)
        unresolved = tuple(self.unresolved_node_ids)
        if (
            any(type(item) is not str or not item for item in (*graph_inputs, *graph_outputs, *unresolved))
            or len(graph_inputs) != len(set(graph_inputs))
            or len(graph_outputs) != len(set(graph_outputs))
            or len(unresolved) != len(set(unresolved))
        ):
            raise GraphEvidenceRefused("graph-lift value and node identifiers must be unique non-empty text")
        bindings = tuple(freeze_mapping(item, "parameter_binding") for item in self.parameter_bindings)
        binding_ids: set[str] = set()
        for index, item in enumerate(bindings):
            expected = {
                "value_id",
                "value_digest",
                "tensor_descriptor_digest",
                "source_range_receipt_digest",
                "stream_digest",
            }
            if set(item) != expected:
                raise GraphEvidenceRefused(f"parameter binding {index} has an invalid field set")
            value_id = item["value_id"]
            if type(value_id) is not str or not value_id or value_id in binding_ids:
                raise GraphEvidenceRefused("parameter binding value IDs must be unique non-empty text")
            binding_ids.add(value_id)
            _digest(item["value_digest"], "parameter value digest")
            _digest(item["tensor_descriptor_digest"], "parameter tensor descriptor digest")
            _digest(item["source_range_receipt_digest"], "parameter source-range receipt digest")
            _digest(item["stream_digest"], "parameter tensor stream digest")
        range_receipts = tuple(self.source_range_receipts)
        if any(
            not isinstance(item, TensorSourceRangeEvidenceReceipt) or not item.verify()
            for item in range_receipts
        ):
            raise GraphEvidenceRefused("graph-lift receipt contains an invalid source-range receipt")
        range_by_descriptor = {
            item.tensor_descriptor_digest: item for item in range_receipts
        }
        if len(range_by_descriptor) != len(range_receipts):
            raise GraphEvidenceRefused("graph-lift source-range receipts contain duplicate tensor descriptors")
        for item in bindings:
            range_receipt = range_by_descriptor.get(item["tensor_descriptor_digest"])
            if (
                range_receipt is None
                or range_receipt.digest != item["source_range_receipt_digest"]
                or range_receipt.stream_digest != item["stream_digest"]
            ):
                raise GraphEvidenceRefused("parameter binding does not resolve to its source-range receipt")
        if {item["tensor_descriptor_digest"] for item in bindings} != set(range_by_descriptor):
            raise GraphEvidenceRefused("source-range receipts do not exactly cover graph parameter descriptors")
        nodes = tuple(freeze_mapping(item, "node_lift") for item in self.node_lifts)
        node_ids: list[str] = []
        for index, item in enumerate(nodes):
            expected = {
                "node_id", "node_digest", "operation", "semantics_id",
                "semantics_status", "version", "input_value_digests",
                "output_value_digests",
            }
            if set(item) != expected:
                raise GraphEvidenceRefused(f"node lift {index} has an invalid field set")
            node_id = item["node_id"]
            if type(node_id) is not str or not node_id:
                raise GraphEvidenceRefused("node lift IDs must be non-empty text")
            node_ids.append(node_id)
            _digest(item["node_digest"], "node digest")
            if item["semantics_status"] not in {"declared", "unresolved"}:
                raise GraphEvidenceRefused("node lift semantics status is invalid")
            if not isinstance(item["input_value_digests"], tuple) or not isinstance(item["output_value_digests"], tuple):
                raise GraphEvidenceRefused("node lift value digests must be immutable sequences")
            for digest in (*item["input_value_digests"], *item["output_value_digests"]):
                _digest(digest, "node value digest")
        if len(node_ids) != len(set(node_ids)):
            raise GraphEvidenceRefused("node lift IDs must be unique")
        if tuple(item["node_id"] for item in nodes if item["semantics_status"] == "unresolved") != unresolved:
            raise GraphEvidenceRefused("unresolved node IDs differ from the node lift directory")
        object.__setattr__(self, "graph_inputs", graph_inputs)
        object.__setattr__(self, "graph_outputs", graph_outputs)
        object.__setattr__(self, "parameter_bindings", bindings)
        object.__setattr__(self, "source_range_receipts", range_receipts)
        object.__setattr__(self, "node_lifts", nodes)
        object.__setattr__(self, "unresolved_node_ids", unresolved)
        expected_digest = canonical_digest(self.SCHEMA, self.payload_dict())
        if self.receipt_digest:
            _digest(self.receipt_digest, "graph-lift receipt_digest")
            if self.receipt_digest != expected_digest:
                raise GraphEvidenceRefused("graph-lift receipt digest mismatch")
        else:
            object.__setattr__(self, "receipt_digest", expected_digest)

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "model_ground_digest": self.model_ground_digest,
            "tensor_directory_digest": self.tensor_directory_digest,
            "graph_digest": self.graph_digest,
            "graph_inputs": list(self.graph_inputs),
            "graph_outputs": list(self.graph_outputs),
            "parameter_bindings": [thaw_json(item) for item in self.parameter_bindings],
            "source_range_receipts": [item.to_dict() for item in self.source_range_receipts],
            "node_lifts": [thaw_json(item) for item in self.node_lifts],
            "unresolved_node_ids": list(self.unresolved_node_ids),
            "graph_lift_scope": self.graph_lift_scope,
            "operator_semantics_verified": self.operator_semantics_verified,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload_dict(), "receipt_digest": self.receipt_digest}

    @property
    def digest(self) -> str:
        return self.receipt_digest

    def verify(self) -> bool:
        return (
            self.receipt_digest == canonical_digest(self.SCHEMA, self.payload_dict())
            and all(item.verify() for item in self.source_range_receipts)
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GraphLiftReceipt":
        expected = {
            "schema", "model_id", "model_revision", "model_ground_digest",
            "tensor_directory_digest", "graph_digest", "graph_inputs",
            "graph_outputs", "parameter_bindings", "source_range_receipts",
            "node_lifts", "unresolved_node_ids", "graph_lift_scope",
            "operator_semantics_verified", "receipt_digest",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise GraphEvidenceRefused("graph-lift receipt fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise GraphEvidenceRefused("unsupported graph-lift receipt schema")
        try:
            ranges = tuple(
                TensorSourceRangeEvidenceReceipt.from_dict(item)
                for item in payload["source_range_receipts"]
            )
            receipt = cls(
                model_id=payload["model_id"],
                model_revision=payload["model_revision"],
                model_ground_digest=payload["model_ground_digest"],
                tensor_directory_digest=payload["tensor_directory_digest"],
                graph_digest=payload["graph_digest"],
                graph_inputs=tuple(payload["graph_inputs"]),
                graph_outputs=tuple(payload["graph_outputs"]),
                parameter_bindings=tuple(payload["parameter_bindings"]),
                source_range_receipts=ranges,
                node_lifts=tuple(payload["node_lifts"]),
                unresolved_node_ids=tuple(payload["unresolved_node_ids"]),
                graph_lift_scope=payload["graph_lift_scope"],
                operator_semantics_verified=payload["operator_semantics_verified"],
                receipt_digest=payload["receipt_digest"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, GraphEvidenceRefused):
                raise
            raise GraphEvidenceRefused("graph-lift receipt could not be reconstructed") from exc
        if receipt.to_dict() != dict(payload):
            raise GraphEvidenceRefused("graph-lift receipt is not in canonical normalized form")
        return receipt


def _node_lift(graph: NeuralGraphSpec) -> tuple[dict[str, Any], ...]:
    values = graph.values
    result: list[dict[str, Any]] = []
    for node in graph.nodes:
        result.append({
            "node_id": node.node_id,
            "node_digest": node.digest,
            "operation": node.operation,
            "semantics_id": node.semantics_id,
            "semantics_status": node.semantics_status,
            "version": node.version,
            "input_value_digests": [values[value_id].digest for value_id in node.inputs],
            "output_value_digests": [values[value_id].digest for value_id in node.outputs],
        })
    return tuple(result)


def _descriptor_directory(model_ground: ModelGroundSpec) -> dict[str, TensorDescriptor]:
    return {descriptor.digest: descriptor for descriptor in model_ground.tensors}


def _validate_stream_model_binding(
    graph: NeuralGraphSpec,
    stream: TensorWindowStream,
) -> TensorDescriptor:
    if not isinstance(stream, TensorWindowStream):
        raise GraphEvidenceRefused("every graph parameter source must be a TensorWindowStream")
    model_ground = graph.model_ground
    file_by_digest = {item.digest: item for item in model_ground.files}
    model_file = stream.header.model_file
    pinned_file = file_by_digest.get(model_file.digest)
    if pinned_file is None or pinned_file.to_dict() != model_file.to_dict():
        raise GraphEvidenceRefused("tensor stream model file is not pinned by the graph ModelGround")
    descriptor = stream.header.tensor(stream.tensor_name)
    pinned_descriptor = _descriptor_directory(model_ground).get(descriptor.digest)
    if pinned_descriptor is None or pinned_descriptor.to_dict() != descriptor.to_dict():
        raise GraphEvidenceRefused("tensor stream descriptor is not present in the graph ModelGround")
    if stream.model_file_ref_digest != model_file.digest:
        raise GraphEvidenceRefused("tensor stream model-file identity mismatch")
    return descriptor


def build_graph_lift_receipt(
    graph: NeuralGraphSpec,
    streams: Sequence[TensorWindowStream],
) -> GraphLiftReceipt:
    """Build a source-range-complete graph lift from one stream per unique parameter tensor."""
    if not isinstance(graph, NeuralGraphSpec):
        raise GraphEvidenceRefused("graph must be a NeuralGraphSpec")
    if isinstance(streams, (str, bytes)) or not isinstance(streams, Sequence):
        raise GraphEvidenceRefused("streams must be a finite sequence of TensorWindowStream objects")
    stream_by_descriptor: dict[str, TensorWindowStream] = {}
    for stream in streams:
        descriptor = _validate_stream_model_binding(graph, stream)
        if descriptor.digest in stream_by_descriptor:
            raise GraphEvidenceRefused("duplicate tensor stream supplied for one parameter descriptor")
        stream_by_descriptor[descriptor.digest] = stream

    needed = {graph.values[value_id].tensor_descriptor_digest for value_id in graph.parameter_values}
    if set(stream_by_descriptor) != needed:
        missing = sorted(needed - set(stream_by_descriptor))
        extra = sorted(set(stream_by_descriptor) - needed)
        raise GraphEvidenceRefused(
            f"tensor stream set differs from graph parameters; missing={missing}, extra={extra}"
        )

    range_receipts: list[TensorSourceRangeEvidenceReceipt] = []
    range_by_descriptor: dict[str, TensorSourceRangeEvidenceReceipt] = {}
    for descriptor_digest in sorted(needed):
        stream = stream_by_descriptor[descriptor_digest]
        receipt = TensorSourceRangeEvidenceReceipt.from_stream(stream)
        range_receipts.append(receipt)
        range_by_descriptor[descriptor_digest] = receipt

    bindings: list[dict[str, Any]] = []
    for value_id in graph.parameter_values:
        value = graph.values[value_id]
        range_receipt = range_by_descriptor[value.tensor_descriptor_digest]
        bindings.append({
            "value_id": value_id,
            "value_digest": value.digest,
            "tensor_descriptor_digest": value.tensor_descriptor_digest,
            "source_range_receipt_digest": range_receipt.digest,
            "stream_digest": range_receipt.stream_digest,
        })
    bindings.sort(key=lambda item: item["value_id"])

    return GraphLiftReceipt(
        model_id=graph.model_ground.model_id,
        model_revision=graph.model_ground.revision,
        model_ground_digest=graph.model_ground.digest,
        tensor_directory_digest=graph.model_ground.tensor_directory_digest,
        graph_digest=graph.digest,
        graph_inputs=graph.graph_inputs,
        graph_outputs=graph.graph_outputs,
        parameter_bindings=tuple(bindings),
        source_range_receipts=tuple(range_receipts),
        node_lifts=_node_lift(graph),
        unresolved_node_ids=graph.unresolved_nodes,
    )


def _independent_range_receipt(
    graph: NeuralGraphSpec,
    stream: TensorWindowStream,
) -> TensorSourceRangeEvidenceReceipt:
    """Re-check the stream cover from its raw windows without relying on stream.digest."""
    descriptor = _validate_stream_model_binding(graph, stream)
    model_file = stream.header.model_file
    expected_source_id = f"{model_file.model_id}:{model_file.file_path}:{descriptor.name}"
    segments: list[tuple[int, int, Any]] = []
    evidence: list[dict[str, Any]] = []
    scopes: list[str] = []

    for window in stream.windows:
        source = window.source
        if source.scope not in {SourceScope.OBSERVED_RANGE, SourceScope.VERIFIED_RANGE}:
            raise GraphEvidenceRefused("source-range evidence requires observed or verified range scope")
        if (
            source.source_id != expected_source_id
            or source.revision != model_file.revision
            or source.content_digest != hashlib.sha256(window.data).hexdigest()
        ):
            raise GraphEvidenceRefused("source-range window identity or content hash mismatch")
        locator = source.locator
        provenance = source.provenance
        offset = locator.get("tensor_range_offset")
        start = locator.get("byte_start")
        end = locator.get("byte_end")
        if type(offset) is not int or offset < 0:
            raise GraphEvidenceRefused("source-range tensor offset is invalid")
        if (
            locator.get("file_path") != model_file.file_path
            or locator.get("file_size") != model_file.file_size
            or locator.get("tensor_name") != descriptor.name
            or locator.get("tensor_start") != descriptor.absolute_start
            or locator.get("tensor_end") != descriptor.absolute_end
            or locator.get("model_file_ref_digest") != model_file.digest
            or provenance.get("model_file_ref_digest") != model_file.digest
            or provenance.get("header_digest") != stream.header.header_digest
            or provenance.get("tensor_descriptor_digest") != descriptor.digest
        ):
            raise GraphEvidenceRefused("source-range window does not match the pinned header/descriptor")
        length = len(window.data)
        if (
            type(start) is not int
            or type(end) is not int
            or start != descriptor.absolute_start + offset
            or end != start + length
            or offset > descriptor.byte_length
            or length > descriptor.byte_length - offset
        ):
            raise GraphEvidenceRefused("source-range absolute coordinates are inconsistent")
        segments.append((offset, offset + length, window))
        scopes.append(source.scope.value)
        evidence.append({
            "source": source.to_dict(),
            "source_digest": source.digest,
            "scope": source.scope.value,
            "tensor_range_offset": offset,
            "byte_start": start,
            "byte_end": end,
            "byte_length": length,
            "window_sha256": hashlib.sha256(window.data).hexdigest(),
        })

    segments.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, _window in segments:
        if start != cursor:
            relation = "overlap" if start < cursor else "gap"
            raise GraphEvidenceRefused(f"independent source-range check found a {relation} at byte {cursor}")
        cursor = end
    if cursor != descriptor.byte_length:
        raise GraphEvidenceRefused(
            f"independent source-range check covers {cursor} of {descriptor.byte_length} bytes"
        )
    ordered = [window for _start, _end, window in segments]
    content_hasher = hashlib.sha256()
    for window in ordered:
        content_hasher.update(window.data)
    content_digest = content_hasher.hexdigest()
    stream_window_digests = [window.source.digest for window in ordered]
    reconstructed_stream_digest = canonical_digest(
        TENSOR_STREAM_SCHEMA,
        {
            "header_digest": stream.header.header_digest,
            "model_file_ref_digest": model_file.digest,
            "tensor_descriptor_digest": descriptor.digest,
            "tensor_name": descriptor.name,
            "byte_length": descriptor.byte_length,
            "content_digest": content_digest,
            "window_source_digests": stream_window_digests,
            "complete_cover": True,
        },
    )
    if reconstructed_stream_digest != stream.digest or content_digest != stream.content_digest:
        raise GraphEvidenceRefused("independent tensor stream digest reconstruction mismatch")
    # Reorder window receipts by verified byte offset, not caller-supplied tuple order.
    evidence_by_source = {item["source_digest"]: item for item in evidence}
    ordered_evidence = tuple(
        evidence_by_source[window.source.digest] for window in ordered
    )
    return TensorSourceRangeEvidenceReceipt(
        tensor_name=descriptor.name,
        tensor_descriptor_digest=descriptor.digest,
        model_file_ref_digest=model_file.digest,
        header_digest=stream.header.header_digest,
        stream_digest=reconstructed_stream_digest,
        byte_length=descriptor.byte_length,
        content_sha256=content_digest,
        source_scope_summary=_source_scope_summary(tuple(window.source.scope.value for window in ordered)),
        window_evidence=ordered_evidence,
    )


class GraphLiftVerifier:
    """Independent structural verifier for graph-to-model and graph-to-source range linkage."""

    VERIFIER_ID = "structural-vision.graph-lift-independent-verifier"
    REVISION = "1"

    def __init__(self) -> None:
        self.last_failure: str | None = None
        self.last_verification_digest: str | None = None

    @property
    def spec(self) -> Mapping[str, str]:
        return {
            "schema": "structural-vision.graph-lift-verifier-spec.v1",
            "verifier_id": self.VERIFIER_ID,
            "revision": self.REVISION,
            "method": "independent-source-window-reconstruction",
            "scope": GRAPH_LIFT_SCOPE,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(
            "structural-vision.graph-lift-verifier-spec.v1",
            dict(self.spec),
        )

    def verify(
        self,
        graph: NeuralGraphSpec,
        streams: Sequence[TensorWindowStream],
        receipt: GraphLiftReceipt,
    ) -> bool:
        self.last_failure = None
        self.last_verification_digest = None
        try:
            if not isinstance(graph, NeuralGraphSpec) or not isinstance(receipt, GraphLiftReceipt):
                raise GraphEvidenceRefused("verifier requires a NeuralGraphSpec and GraphLiftReceipt")
            if not receipt.verify():
                raise GraphEvidenceRefused("graph-lift receipt digest is invalid")
            stream_by_descriptor: dict[str, TensorWindowStream] = {}
            for stream in streams:
                descriptor = _validate_stream_model_binding(graph, stream)
                if descriptor.digest in stream_by_descriptor:
                    raise GraphEvidenceRefused("duplicate tensor stream supplied for one parameter descriptor")
                stream_by_descriptor[descriptor.digest] = stream
            needed = {graph.values[value_id].tensor_descriptor_digest for value_id in graph.parameter_values}
            if set(stream_by_descriptor) != needed:
                raise GraphEvidenceRefused("source-range evidence does not exactly cover graph parameters")

            independently_verified_ranges = tuple(
                _independent_range_receipt(graph, stream_by_descriptor[digest])
                for digest in sorted(needed)
            )
            ranges_by_digest = {
                item.tensor_descriptor_digest: item for item in independently_verified_ranges
            }
            bindings: list[dict[str, Any]] = []
            for value_id in graph.parameter_values:
                value = graph.values[value_id]
                range_receipt = ranges_by_digest[value.tensor_descriptor_digest]
                bindings.append({
                    "value_id": value_id,
                    "value_digest": value.digest,
                    "tensor_descriptor_digest": value.tensor_descriptor_digest,
                    "source_range_receipt_digest": range_receipt.digest,
                    "stream_digest": range_receipt.stream_digest,
                })
            bindings.sort(key=lambda item: item["value_id"])
            expected = GraphLiftReceipt(
                model_id=graph.model_ground.model_id,
                model_revision=graph.model_ground.revision,
                model_ground_digest=graph.model_ground.digest,
                tensor_directory_digest=graph.model_ground.tensor_directory_digest,
                graph_digest=graph.digest,
                graph_inputs=graph.graph_inputs,
                graph_outputs=graph.graph_outputs,
                parameter_bindings=tuple(bindings),
                source_range_receipts=independently_verified_ranges,
                node_lifts=_node_lift(graph),
                unresolved_node_ids=graph.unresolved_nodes,
            )
            if expected.to_dict() != receipt.to_dict():
                raise GraphEvidenceRefused("graph-lift receipt differs from independently reconstructed evidence")
            verification_body = {
                "schema": "structural-vision.graph-lift-verification-event.v1",
                "verifier_spec": dict(self.spec),
                "verifier_digest": self.digest,
                "graph_digest": graph.digest,
                "receipt_digest": receipt.digest,
                "tensor_stream_digests": sorted(
                    stream.digest for stream in stream_by_descriptor.values()
                ),
                "result": "PASS",
            }
            self.last_verification_digest = canonical_digest(
                "structural-vision.graph-lift-verification-record.v1",
                verification_body,
            )
            return True
        except (GraphEvidenceRefused, TensorStreamRefused, KeyError, TypeError, ValueError) as exc:
            self.last_failure = str(exc)
            return False
