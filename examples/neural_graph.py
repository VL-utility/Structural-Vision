"""Build a typed neural DAG bound to a pinned model tensor directory."""

from __future__ import annotations

import json

from structural_vision import (
    ModelGroundSpec,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    SafetensorsHeader,
)


def main() -> None:
    raw_header = {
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
    raw = json.dumps(raw_header, separators=(",", ":")).encode("utf-8")
    header_length = ((len(raw) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + raw + b" " * (header_length - len(raw))
    file_size = 8 + header_length + 24

    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/neural-dag",
        revision="fixture-commit",
        file_path="model.safetensors",
        file_size=file_size,
    )
    model = ModelGroundSpec.from_headers(
        model_id="example/neural-dag",
        revision="fixture-commit",
        architecture={"model_type": "dense-fixture", "hidden_size": 2},
        headers=(header,),
    )
    weight = header.tensor("projection.weight")
    bias = header.tensor("projection.bias")

    graph = NeuralGraphSpec(
        model_ground=model,
        values={
            "input": NeuralValueSpec("input", "F32", (2,), "input"),
            "weight": NeuralValueSpec(
                "weight", weight.dtype, weight.shape, "parameter",
                tensor_descriptor_digest=weight.digest,
            ),
            "bias": NeuralValueSpec(
                "bias", bias.dtype, bias.shape, "parameter",
                tensor_descriptor_digest=bias.digest,
            ),
            "projected": NeuralValueSpec(
                "projected", "F32", (2,), "activation",
                producer_node="linear",
            ),
            "output": NeuralValueSpec(
                "output", "F32", (2,), "activation",
                producer_node="bias_add",
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="linear",
                operation="linear",
                semantics_id="structural-vision.operator.linear.v1",
                semantics_status="declared",
                inputs=("input", "weight"),
                outputs=("projected",),
                attributes={"transpose": False},
            ),
            NeuralOperatorNode(
                node_id="bias_add",
                operation="add",
                semantics_id="structural-vision.operator.add.v1",
                semantics_status="declared",
                inputs=("projected", "bias"),
                outputs=("output",),
                attributes={},
            ),
        ),
        graph_inputs=("input",),
        graph_outputs=("output",),
    )
    print({
        "model_ground": model.digest,
        "neural_graph": graph.digest,
        "parameter_values": graph.parameter_values,
        "unresolved_nodes": graph.unresolved_nodes,
    })


if __name__ == "__main__":
    main()
