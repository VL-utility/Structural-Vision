"""Assess a dense feed-forward graph using the versioned M6-B family contracts."""

from __future__ import annotations

import json

from structural_vision import (
    ArchitectureFamilyVerifier,
    ModelGroundSpec,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    SafetensorsHeader,
    assess_architecture_families,
    standard_architecture_family_contracts,
)


def main() -> None:
    raw_header = {
        "up_projection.weight": {
            "dtype": "F32",
            "shape": [4, 8],
            "data_offsets": [0, 128],
        },
        "down_projection.weight": {
            "dtype": "F32",
            "shape": [8, 4],
            "data_offsets": [128, 256],
        },
    }
    encoded = json.dumps(raw_header, separators=(",", ":")).encode("utf-8")
    header_length = ((len(encoded) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + encoded + b" " * (
        header_length - len(encoded)
    )
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/dense-ffn",
        revision="pinned-fixture-r1",
        file_path="model.safetensors",
        file_size=8 + header_length + 256,
    )
    model_ground = ModelGroundSpec.from_headers(
        model_id="example/dense-ffn",
        revision="pinned-fixture-r1",
        architecture={
            "model_type": "synthetic-transformer",
            "architecture_family": "dense-ffn",
        },
        headers=(header,),
    )
    up = header.tensor("up_projection.weight")
    down = header.tensor("down_projection.weight")
    graph = NeuralGraphSpec(
        model_ground=model_ground,
        values={
            "hidden_in": NeuralValueSpec("hidden_in", "F32", (4,), "input"),
            "up_weight": NeuralValueSpec(
                "up_weight", "F32", up.shape, "parameter",
                tensor_descriptor_digest=up.digest,
            ),
            "down_weight": NeuralValueSpec(
                "down_weight", "F32", down.shape, "parameter",
                tensor_descriptor_digest=down.digest,
            ),
            "expanded": NeuralValueSpec(
                "expanded", "F32", (8,), "activation",
                producer_node="up-projection",
            ),
            "activated": NeuralValueSpec(
                "activated", "F32", (8,), "activation",
                producer_node="gelu",
            ),
            "output": NeuralValueSpec(
                "output", "F32", (4,), "activation",
                producer_node="down-projection",
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="up-projection",
                operation="linear",
                semantics_id="structural-vision.operator.linear.v1",
                semantics_status="declared",
                inputs=("hidden_in", "up_weight"),
                outputs=("expanded",),
                attributes={"transpose": False},
            ),
            NeuralOperatorNode(
                node_id="gelu",
                operation="gelu",
                semantics_id="structural-vision.operator.gelu.v1",
                semantics_status="declared",
                inputs=("expanded",),
                outputs=("activated",),
                attributes={"approximation": "unspecified"},
            ),
            NeuralOperatorNode(
                node_id="down-projection",
                operation="linear",
                semantics_id="structural-vision.operator.linear.v1",
                semantics_status="declared",
                inputs=("activated", "down_weight"),
                outputs=("output",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("hidden_in",),
        graph_outputs=("output",),
    )

    contracts = standard_architecture_family_contracts()
    classification = assess_architecture_families(graph, contracts)
    verifier = ArchitectureFamilyVerifier()
    assert verifier.verify_classification(graph, contracts, classification)

    print(json.dumps({
        "status": classification.status,
        "selected_family": classification.selected_family_id,
        "classification_digest": classification.digest,
        "model_ground_digest": model_ground.digest,
        "graph_digest": graph.digest,
        "assessments": [
            {
                "family_id": assessment.family_id,
                "status": assessment.status,
                "missing_requirements": list(assessment.missing_requirements),
                "unresolved_nodes": list(assessment.matched_unresolved_node_ids),
                "assessment_digest": assessment.digest,
            }
            for assessment in classification.assessments
        ],
        "operator_laws_certified": False,
        "architecture_config_authenticated": False,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
