"""Graph-lift and source-range evidence receipts are independently reconstructible."""

import json
import struct

import pytest

from structural_vision import (
    GraphEvidenceRefused,
    GraphLiftReceipt,
    GraphLiftVerifier,
    DataGroundRefused,
    MemoryAdmissionError,
    ModelGroundSpec,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    PersistentStructuralMemory,
    SafetensorsHeader,
    build_graph_lift_receipt,
)
from structural_vision.tensor_stream import (
    TensorStreamRefused,
    assemble_tensor_windows,
)


def fixture_model_graph():
    raw_header = {
        "weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 16],
        },
        "bias": {
            "dtype": "F32",
            "shape": [2],
            "data_offsets": [16, 24],
        },
    }
    encoded = json.dumps(raw_header, separators=(",", ":")).encode("utf-8")
    header_length = ((len(encoded) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + encoded + b" " * (
        header_length - len(encoded)
    )
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="evidence/dense-fixture",
        revision="pinned-commit-1",
        file_path="model.safetensors",
        file_size=8 + header_length + 24,
    )
    model_ground = ModelGroundSpec.from_headers(
        model_id="evidence/dense-fixture",
        revision="pinned-commit-1",
        architecture={"model_type": "dense-fixture", "hidden_size": 2},
        headers=(header,),
    )
    weight = header.tensor("weight")
    bias = header.tensor("bias")
    graph = NeuralGraphSpec(
        model_ground=model_ground,
        values={
            "x": NeuralValueSpec("x", "F32", (2,), "input"),
            "W": NeuralValueSpec(
                "W", "F32", (2, 2), "parameter",
                tensor_descriptor_digest=weight.digest,
            ),
            "b": NeuralValueSpec(
                "b", "F32", (2,), "parameter",
                tensor_descriptor_digest=bias.digest,
            ),
            "h": NeuralValueSpec(
                "h", "F32", (2,), "activation", producer_node="projection"
            ),
            "y": NeuralValueSpec(
                "y", "F32", (2,), "activation", producer_node="bias_add"
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id="structural-vision.operator.linear.v1",
                semantics_status="declared",
                inputs=("x", "W"),
                outputs=("h",),
                attributes={"transpose": False},
            ),
            NeuralOperatorNode(
                node_id="bias_add",
                operation="add",
                semantics_id="structural-vision.operator.add.v1",
                semantics_status="unresolved",
                inputs=("h", "b"),
                outputs=("y",),
                attributes={},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    return header, model_ground, graph


def fixture_streams(header):
    raw = struct.pack("<6f", 1.0, -2.0, 3.5, 4.25, 0.5, -0.5)
    weight_stream = assemble_tensor_windows(
        header,
        "weight",
        (
            header.tensor_range_ground("weight", raw[8:16], range_offset=8),
            header.tensor_range_ground("weight", raw[:8], range_offset=0),
        ),
    )
    bias_stream = assemble_tensor_windows(
        header,
        "bias",
        (header.tensor_range_ground("bias", raw[16:24], range_offset=0),),
    )
    return (weight_stream, bias_stream)


def test_graph_lift_binds_every_parameter_to_complete_source_ranges():
    header, model_ground, graph = fixture_model_graph()
    streams = fixture_streams(header)

    receipt = build_graph_lift_receipt(graph, streams)
    verifier = GraphLiftVerifier()

    assert receipt.verify()
    assert verifier.verify(graph, streams, receipt)
    assert receipt.model_ground_digest == model_ground.digest
    assert receipt.graph_digest == graph.digest
    assert receipt.graph_inputs == ("x",)
    assert receipt.graph_outputs == ("y",)
    assert [item["value_id"] for item in receipt.parameter_bindings] == ["W", "b"]
    assert len(receipt.source_range_receipts) == 2
    assert all(item.source_scope_summary == "observed-complete-cover" for item in receipt.source_range_receipts)
    assert [item.semantics_status for item in graph.nodes] == ["declared", "unresolved"]
    assert receipt.unresolved_node_ids == ("bias_add",)
    assert receipt.operator_semantics_verified is False
    assert receipt.graph_lift_scope == "model-bound-topology-and-parameter-range-linkage-only"


def test_graph_lift_receipt_round_trips_through_typed_structural_memory(tmp_path):
    header, _model_ground, graph = fixture_model_graph()
    streams = fixture_streams(header)
    receipt = build_graph_lift_receipt(graph, streams)
    memory = PersistentStructuralMemory(tmp_path / "memory")

    revision = memory.put_graph_lift_receipt(
        "models/evidence-dense/graph-lifts/main",
        receipt,
        graph=graph,
        streams=streams,
        expected_revision=0,
    )
    assert revision.revision == 1

    reopened = PersistentStructuralMemory(tmp_path / "memory")
    restored = reopened.get_graph_lift_receipt(
        "models/evidence-dense/graph-lifts/main"
    )
    assert restored == receipt
    assert restored.verify()
    assert GraphLiftVerifier().verify(graph, streams, restored)


def test_graph_lift_receipt_rejects_missing_or_duplicate_parameter_streams():
    header, _model_ground, graph = fixture_model_graph()
    streams = fixture_streams(header)

    with pytest.raises(GraphEvidenceRefused, match="missing"):
        build_graph_lift_receipt(graph, streams[:1])

    with pytest.raises(GraphEvidenceRefused, match="duplicate"):
        build_graph_lift_receipt(graph, (streams[0], streams[0], streams[1]))


def test_graph_lift_receipt_rejects_extra_unreferenced_tensor_stream():
    raw_header = {
        "weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
        "bias": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]},
        "unused": {"dtype": "U8", "shape": [1], "data_offsets": [24, 25]},
    }
    encoded = json.dumps(raw_header, separators=(",", ":")).encode("utf-8")
    header_length = ((len(encoded) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + encoded + b" " * (header_length - len(encoded))
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="evidence/dense-fixture",
        revision="pinned-commit-1",
        file_path="model.safetensors",
        file_size=8 + header_length + 25,
    )
    model_ground = ModelGroundSpec.from_headers(
        model_id="evidence/dense-fixture",
        revision="pinned-commit-1",
        architecture={"model_type": "dense-fixture"},
        headers=(header,),
    )
    _header, _old_ground, graph = fixture_model_graph()
    graph = NeuralGraphSpec(
        model_ground=model_ground,
        values={
            "x": graph.values["x"],
            "W": NeuralValueSpec(
                "W", "F32", (2, 2), "parameter",
                tensor_descriptor_digest=header.tensor("weight").digest,
            ),
            "b": NeuralValueSpec(
                "b", "F32", (2,), "parameter",
                tensor_descriptor_digest=header.tensor("bias").digest,
            ),
            "h": graph.values["h"],
            "y": graph.values["y"],
        },
        nodes=graph.nodes,
        graph_inputs=graph.graph_inputs,
        graph_outputs=graph.graph_outputs,
    )
    data = bytes(range(25))
    streams = (
        assemble_tensor_windows(
            header, "weight",
            (header.tensor_range_ground("weight", data[:16]),),
        ),
        assemble_tensor_windows(
            header, "bias",
            (header.tensor_range_ground("bias", data[16:24]),),
        ),
        assemble_tensor_windows(
            header, "unused",
            (header.tensor_range_ground("unused", data[24:25]),),
        ),
    )
    with pytest.raises(GraphEvidenceRefused, match="extra"):
        build_graph_lift_receipt(graph, streams)


def test_graph_lift_verifier_rejects_receipt_from_a_different_graph():
    header, _model_ground, graph = fixture_model_graph()
    streams = fixture_streams(header)
    receipt = build_graph_lift_receipt(graph, streams)

    changed_nodes = (
        NeuralOperatorNode(
            node_id="projection",
            operation="linear",
            semantics_id="vendor.different.linear.v9",
            semantics_status="declared",
            inputs=("x", "W"),
            outputs=("h",),
            attributes={"transpose": True},
        ),
        graph.nodes[1],
    )
    changed_graph = NeuralGraphSpec(
        model_ground=graph.model_ground,
        values=graph.values,
        nodes=changed_nodes,
        graph_inputs=graph.graph_inputs,
        graph_outputs=graph.graph_outputs,
    )

    verifier = GraphLiftVerifier()
    assert not verifier.verify(changed_graph, streams, receipt)
    assert verifier.last_failure


def test_graph_lift_receipt_from_dict_rejects_tampered_nested_range_evidence():
    header, _model_ground, graph = fixture_model_graph()
    receipt = build_graph_lift_receipt(graph, fixture_streams(header))
    payload = receipt.to_dict()
    payload["source_range_receipts"][0]["window_evidence"][0]["tensor_range_offset"] += 1

    with pytest.raises(GraphEvidenceRefused):
        GraphLiftReceipt.from_dict(payload)


def test_graph_lift_requires_complete_tensor_range_cover_before_receipting():
    header, _model_ground, graph = fixture_model_graph()
    with pytest.raises(TensorStreamRefused, match="cover"):
        assemble_tensor_windows(
            header,
            "weight",
            (header.tensor_range_ground("weight", raw[:8], range_offset=0),),
        )
    assert graph.model_ground.digest


def test_graph_lift_refuses_observed_bytes_whose_source_digest_was_not_updated():
    header, _model_ground, graph = fixture_model_graph()
    streams = list(fixture_streams(header))
    stream = streams[0]
    original = stream.windows[0]
    forged = type(original)(
        data=b"tampered!",
        source=original.source,
    )
    with pytest.raises(DataGroundRefused, match="SourceRef digest"):
        assemble_tensor_windows(
            header,
            "weight",
            (forged, stream.windows[1]),
        )


def test_typed_memory_admission_refuses_receipt_for_a_different_graph(tmp_path):
    header, _model_ground, graph = fixture_model_graph()
    streams = fixture_streams(header)
    receipt = build_graph_lift_receipt(graph, streams)
    changed_graph = NeuralGraphSpec(
        model_ground=graph.model_ground,
        values=graph.values,
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id="different.linear.v99",
                semantics_status="declared",
                inputs=("x", "W"),
                outputs=("h",),
                attributes={"transpose": True},
            ),
            graph.nodes[1],
        ),
        graph_inputs=graph.graph_inputs,
        graph_outputs=graph.graph_outputs,
    )
    memory = PersistentStructuralMemory(tmp_path / "memory")

    with pytest.raises(MemoryAdmissionError, match="failed independent verification"):
        memory.put_graph_lift_receipt(
            "models/evidence-dense/graph-lifts/main",
            receipt,
            graph=changed_graph,
            streams=streams,
            expected_revision=0,
        )
    assert memory.keys() == ()
