"""Build, independently verify, and persist a source-bound neural graph lift."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile

from structural_vision import (
    GraphLiftVerifier,
    ModelGroundSpec,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    PersistentStructuralMemory,
    SafetensorsHeader,
    assemble_tensor_windows,
    build_graph_lift_receipt,
)


def main() -> None:
    tensor_header = {
        "projection.weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 16],
        },
        "projection.bias": {
            "dtype": "F32",
            "shape": [2],
            "data_offsets": [16, 24],
        },
    }
    encoded = json.dumps(tensor_header, separators=(",", ":")).encode("utf-8")
    padded_length = ((len(encoded) + 7) // 8) * 8
    prefix = padded_length.to_bytes(8, "little") + encoded + b" " * (
        padded_length - len(encoded)
    )
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/dense",
        revision="pinned-fixture-r1",
        file_path="model.safetensors",
        file_size=8 + padded_length + 24,
    )
    model_ground = ModelGroundSpec.from_headers(
        model_id="example/dense",
        revision="pinned-fixture-r1",
        architecture={"model_type": "dense-fixture", "hidden_size": 2},
        headers=(header,),
    )

    weight = header.tensor("projection.weight")
    bias = header.tensor("projection.bias")
    graph = NeuralGraphSpec(
        model_ground=model_ground,
        values={
            "hidden_in": NeuralValueSpec("hidden_in", "F32", (2,), "input"),
            "weight": NeuralValueSpec(
                "weight", "F32", (2, 2), "parameter",
                tensor_descriptor_digest=weight.digest,
            ),
            "bias": NeuralValueSpec(
                "bias", "F32", (2,), "parameter",
                tensor_descriptor_digest=bias.digest,
            ),
            "projected": NeuralValueSpec(
                "projected", "F32", (2,), "activation",
                producer_node="projection",
            ),
            "output": NeuralValueSpec(
                "output", "F32", (2,), "activation",
                producer_node="bias-add",
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id="structural-vision.operator.linear.v1",
                semantics_status="declared",
                inputs=("hidden_in", "weight"),
                outputs=("projected",),
                attributes={"transpose": False},
            ),
            NeuralOperatorNode(
                node_id="bias-add",
                operation="add",
                semantics_id="structural-vision.operator.add.v1",
                semantics_status="unresolved",
                inputs=("projected", "bias"),
                outputs=("output",),
                attributes={},
            ),
        ),
        graph_inputs=("hidden_in",),
        graph_outputs=("output",),
    )

    payload = struct.pack("<6f", 1.0, -2.0, 3.5, 4.25, 0.5, -0.5)
    weight_stream = assemble_tensor_windows(
        header,
        "projection.weight",
        (
            header.tensor_range_ground(
                "projection.weight", payload[:8], range_offset=0
            ),
            header.tensor_range_ground(
                "projection.weight", payload[8:16], range_offset=8
            ),
        ),
    )
    bias_stream = assemble_tensor_windows(
        header,
        "projection.bias",
        (header.tensor_range_ground("projection.bias", payload[16:24]),),
    )
    streams = (weight_stream, bias_stream)

    receipt = build_graph_lift_receipt(graph, streams)
    verifier = GraphLiftVerifier()
    assert receipt.verify()
    assert verifier.verify(graph, streams, receipt), verifier.last_failure

    with tempfile.TemporaryDirectory(prefix="structural-vision-graph-lift-") as directory:
        root = Path(directory) / "memory"
        memory = PersistentStructuralMemory(root)
        memory.put_model_ground(
            "models/example-dense",
            model_ground,
            expected_revision=0,
        )
        memory.put_graph_lift_receipt(
            "models/example-dense/graph-lifts/main",
            receipt,
            graph=graph,
            streams=streams,
            expected_revision=0,
        )

        restarted = PersistentStructuralMemory(root)
        restored = restarted.get_graph_lift_receipt(
            "models/example-dense/graph-lifts/main"
        )
        assert verifier.verify(graph, streams, restored), verifier.last_failure

    print(json.dumps({
        "status": "PASS",
        "model_ground_digest": model_ground.digest,
        "neural_graph_digest": graph.digest,
        "graph_lift_receipt_digest": receipt.digest,
        "parameter_count": len(receipt.parameter_bindings),
        "source_range_receipt_count": len(receipt.source_range_receipts),
        "unresolved_node_ids": list(receipt.unresolved_node_ids),
        "operator_semantics_verified": receipt.operator_semantics_verified,
        "source_scope_summaries": [
            item.source_scope_summary for item in receipt.source_range_receipts
        ],
        "persisted_and_verified_after_restart": True,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
