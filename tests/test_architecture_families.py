"""Conformance tests for evidence-backed neural architecture-family contracts."""

import json

import pytest

from structural_vision.architecture_families import (
    ASSESSMENT_CONFLICT,
    ASSESSMENT_PARTIAL,
    ASSESSMENT_SUPPORTED,
    CLASSIFICATION_AMBIGUOUS,
    CLASSIFICATION_SUPPORTED,
    ArchitectureFamilyAssessment,
    ArchitectureFamilyRefused,
    ArchitectureFamilyVerifier,
    assess_architecture_families,
    assess_architecture_family,
    standard_architecture_family_contracts,
)
from structural_vision.model_ground import ModelGroundSpec, SafetensorsHeader
from structural_vision.neural_graph import (
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    SEMANTICS_UNRESOLVED,
)


def build_graph(
    architecture_claim,
    input_ids,
    node_specs,
    *,
    graph_outputs=None,
    model_id="fixture/architecture-families",
    revision="pinned-family-fixture-r1",
):
    raw_header = {
        "w1": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        "w2": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
    }
    encoded = json.dumps(raw_header, separators=(",", ":")).encode("utf-8")
    header_length = ((len(encoded) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + encoded + b" " * (header_length - len(encoded))
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id=model_id,
        revision=revision,
        file_path="model.safetensors",
        file_size=8 + header_length + 8,
    )
    model_ground = ModelGroundSpec.from_headers(
        model_id=model_id,
        revision=revision,
        architecture={
            "model_type": "fixture",
            **(
                {}
                if architecture_claim is None
                else {"architecture_family": architecture_claim}
            ),
        },
        headers=(header,),
    )
    descriptors = {
        "w1": header.tensor("w1"),
        "w2": header.tensor("w2"),
    }
    values = {
        value_id: NeuralValueSpec(value_id, "F32", (1,), "input")
        for value_id in input_ids
    }
    values["p1"] = NeuralValueSpec(
        "p1", "F32", (1,), "parameter",
        tensor_descriptor_digest=descriptors["w1"].digest,
    )
    values["p2"] = NeuralValueSpec(
        "p2", "F32", (1,), "parameter",
        tensor_descriptor_digest=descriptors["w2"].digest,
    )
    nodes = []
    for index, spec in enumerate(node_specs):
        node_id = spec["node_id"]
        output_id = spec["output"]
        values[output_id] = NeuralValueSpec(
            output_id, "F32", (1,), "activation", producer_node=node_id
        )
        nodes.append(NeuralOperatorNode(
            node_id=node_id,
            operation=spec["operation"],
            semantics_id=spec.get("semantics_id", f"fixture.operator.{spec['operation']}.v1"),
            semantics_status=spec.get("semantics_status", "declared"),
            inputs=tuple(spec["inputs"]),
            outputs=(output_id,),
            attributes=spec.get("attributes", {}),
        ))
    return NeuralGraphSpec(
        model_ground=model_ground,
        values=values,
        nodes=tuple(nodes),
        graph_inputs=tuple(input_ids),
        graph_outputs=tuple(graph_outputs) if graph_outputs is not None else (node_specs[-1]["output"],),
    )


def dense_graph(claim="dense"):
    return build_graph(
        claim,
        ("x",),
        (
            {"node_id": "project-up", "operation": "linear", "inputs": ("x", "p1"), "output": "h0"},
            {"node_id": "nonlinearity", "operation": "gelu", "inputs": ("h0",), "output": "h1"},
            {"node_id": "project-down", "operation": "linear", "inputs": ("h1", "p2"), "output": "y"},
        ),
    )


def hybrid_graph(claim="hybrid-linear-attention", *, unresolved=False):
    return build_graph(
        claim,
        ("x",),
        (
            {"node_id": "q-projection", "operation": "linear", "inputs": ("x", "p1"), "output": "q"},
            {"node_id": "k-projection", "operation": "linear", "inputs": ("x", "p2"), "output": "k"},
            {"node_id": "causal-conv", "operation": "causal_conv1d", "inputs": ("q",), "output": "conv"},
            {
                "node_id": "delta-update",
                "operation": "gated_delta_update",
                "inputs": ("conv", "k"),
                "output": "state",
                "semantics_status": SEMANTICS_UNRESOLVED if unresolved else "declared",
            },
            {"node_id": "output-gate", "operation": "output_gate", "inputs": ("state",), "output": "y"},
        ),
    )


def moe_graph(claim="moe"):
    return build_graph(
        claim,
        ("x",),
        (
            {"node_id": "router", "operation": "topk_router", "inputs": ("x", "p1"), "output": "route"},
            {"node_id": "dispatch", "operation": "expert_dispatch", "inputs": ("route",), "output": "dispatch"},
            {"node_id": "expert-0", "operation": "expert_mlp", "inputs": ("dispatch", "p2"), "output": "e0", "attributes": {"expert_id": "0"}},
            {"node_id": "expert-1", "operation": "expert_mlp", "inputs": ("dispatch", "p2"), "output": "e1", "attributes": {"expert_id": "1"}},
            {"node_id": "combine", "operation": "expert_combine", "inputs": ("e0", "e1"), "output": "y"},
        ),
    )


def multimodal_graph(claim="multimodal"):
    return build_graph(
        claim,
        ("text-input", "image-input"),
        (
            {"node_id": "text-encoder", "operation": "encoder", "inputs": ("text-input", "p1"), "output": "text-embedding", "attributes": {"modality": "text", "modality_input": "text-input"}},
            {"node_id": "image-encoder", "operation": "encoder", "inputs": ("image-input", "p2"), "output": "image-embedding", "attributes": {"modality": "image", "modality_input": "image-input"}},
            {"node_id": "cross-attention", "operation": "cross_attention", "inputs": ("text-embedding", "image-embedding"), "output": "y"},
        ),
    )


def hybrid_multimodal_graph():
    return build_graph(
        ["hybrid-linear-attention", "multimodal"],
        ("text-input", "image-input"),
        (
            {"node_id": "text-encoder", "operation": "encoder", "inputs": ("text-input", "p1"), "output": "text-embedding", "attributes": {"modality": "text", "modality_input": "text-input"}},
            {"node_id": "image-encoder", "operation": "encoder", "inputs": ("image-input", "p2"), "output": "image-embedding", "attributes": {"modality": "image", "modality_input": "image-input"}},
            {"node_id": "q-projection", "operation": "linear", "inputs": ("text-embedding",), "output": "q"},
            {"node_id": "k-projection", "operation": "linear", "inputs": ("image-embedding",), "output": "k"},
            {"node_id": "causal-conv", "operation": "causal_conv1d", "inputs": ("q",), "output": "conv"},
            {"node_id": "delta-update", "operation": "gated_delta_update", "inputs": ("conv", "k"), "output": "state"},
            {"node_id": "output-gate", "operation": "output_gate", "inputs": ("state",), "output": "gated"},
            {"node_id": "fusion", "operation": "multimodal_fusion", "inputs": ("gated", "image-embedding"), "output": "y"},
        ),
    )


def contract_map():
    return {item.family_id: item for item in standard_architecture_family_contracts()}


@pytest.mark.parametrize(
    ("family_id", "graph"),
    [
        ("dense-ffn", dense_graph()),
        ("hybrid-linear-attention", hybrid_graph()),
        ("moe-routing", moe_graph()),
        ("multimodal-subgraph", multimodal_graph()),
    ],
)
def test_standard_architecture_family_contracts_support_matching_graphs(family_id, graph):
    contract = contract_map()[family_id]
    assessment = assess_architecture_family(graph, contract)

    assert assessment.status == ASSESSMENT_SUPPORTED
    assert assessment.family_id == family_id
    assert assessment.model_ground_digest == graph.model_ground.digest
    assert assessment.graph_digest == graph.digest
    assert len(assessment.matched_requirements) == len(contract.requirements) + 1
    assert assessment.missing_requirements == ()
    assert assessment.digest
    assert ArchitectureFamilyVerifier().verify_assessment(graph, contract, assessment)

    restored = ArchitectureFamilyAssessment.from_dict(assessment.to_dict())
    assert restored == assessment


def test_unlabelled_but_structurally_matching_graph_remains_partial():
    graph = hybrid_graph(claim=None)
    assessment = assess_architecture_family(
        graph,
        contract_map()["hybrid-linear-attention"],
    )

    assert assessment.status == ASSESSMENT_PARTIAL
    assert assessment.architecture_claim is None
    assert assessment.missing_requirements == ()
    assert assessment.conflict_reasons == ()


def test_declared_family_claim_cannot_substitute_for_missing_graph_structure():
    graph = build_graph(
        "moe",
        ("x",),
        (
            {"node_id": "linear-0", "operation": "linear", "inputs": ("x", "p1"), "output": "h"},
            {"node_id": "linear-1", "operation": "linear", "inputs": ("h", "p2"), "output": "y"},
        ),
    )
    assessment = assess_architecture_family(graph, contract_map()["moe-routing"])

    assert assessment.status == ASSESSMENT_PARTIAL
    assert set(assessment.missing_requirements) >= {
        "router", "expert-dispatch", "expert-branches", "expert-combine"
    }


def test_conflicting_model_ground_family_claim_is_reported():
    graph = dense_graph(claim="moe")
    assessment = assess_architecture_family(graph, contract_map()["dense-ffn"])

    assert assessment.status == ASSESSMENT_CONFLICT
    assert assessment.conflict_reasons == (
        "architecture_family_claim_does_not_match_contract",
    )


def test_unresolved_operator_semantics_prevent_supported_family_status():
    graph = hybrid_graph(unresolved=True)
    assessment = assess_architecture_family(
        graph,
        contract_map()["hybrid-linear-attention"],
    )

    assert assessment.status == ASSESSMENT_PARTIAL
    assert assessment.matched_unresolved_node_ids == ("delta-update",)


def test_disconnected_operator_nodes_do_not_satisfy_family_requirements():
    graph = build_graph(
        "dense",
        ("x",),
        (
            {"node_id": "used-linear", "operation": "linear", "inputs": ("x", "p1"), "output": "used"},
            {"node_id": "output", "operation": "add", "inputs": ("used",), "output": "y"},
            {"node_id": "unused-gelu", "operation": "gelu", "inputs": ("x",), "output": "dead"},
            {"node_id": "unused-linear", "operation": "linear", "inputs": ("dead", "p2"), "output": "dead2"},
        ),
        graph_outputs=("y",),
    )
    assessment = assess_architecture_family(graph, contract_map()["dense-ffn"])

    assert assessment.status == ASSESSMENT_PARTIAL
    assert assessment.missing_requirements == (
        "projection-pair",
        "pointwise-nonlinearity",
    )
    assert assessment.matched_requirements["projection-pair"] == ("used-linear",)


def test_moe_requires_distinct_expert_identities_not_repeated_expert_nodes():
    graph = build_graph(
        "moe",
        ("x",),
        (
            {"node_id": "router", "operation": "topk_router", "inputs": ("x", "p1"), "output": "route"},
            {"node_id": "dispatch", "operation": "expert_dispatch", "inputs": ("route",), "output": "dispatch"},
            {"node_id": "expert-0", "operation": "expert_mlp", "inputs": ("dispatch", "p2"), "output": "e0", "attributes": {"expert_id": "0"}},
            {"node_id": "expert-1", "operation": "expert_mlp", "inputs": ("e0",), "output": "e1", "attributes": {"expert_id": "0"}},
            {"node_id": "combine", "operation": "expert_combine", "inputs": ("e1",), "output": "y"},
        ),
    )
    assessment = assess_architecture_family(graph, contract_map()["moe-routing"])

    assert assessment.status == ASSESSMENT_PARTIAL
    assert "expert-branches" in assessment.missing_requirements


def test_multimodal_contract_requires_distinct_modalities_connected_to_graph_inputs():
    graph = build_graph(
        "multimodal",
        ("text-input", "image-input"),
        (
            {"node_id": "text-encoder", "operation": "encoder", "inputs": ("text-input", "p1"), "output": "text-embedding", "attributes": {"modality": "text"}},
            {"node_id": "second-text-encoder", "operation": "encoder", "inputs": ("text-input", "p2"), "output": "second-text", "attributes": {"modality": "text"}},
            {"node_id": "fusion", "operation": "fusion", "inputs": ("text-embedding", "second-text"), "output": "y"},
        ),
    )
    assessment = assess_architecture_family(graph, contract_map()["multimodal-subgraph"])

    assert assessment.status == ASSESSMENT_PARTIAL
    assert "modality-encoders" in assessment.missing_requirements


def test_family_classification_exposes_multiple_structurally_supported_claims_as_ambiguous():
    graph = hybrid_multimodal_graph()
    contracts = (
        contract_map()["hybrid-linear-attention"],
        contract_map()["multimodal-subgraph"],
    )
    classification = assess_architecture_families(graph, contracts)

    assert classification.status == CLASSIFICATION_AMBIGUOUS
    assert classification.selected_family_id is None
    assert len([
        item for item in classification.assessments
        if item.status == ASSESSMENT_SUPPORTED
    ]) == 2
    assert ArchitectureFamilyVerifier().verify_classification(
        graph, contracts, classification
    )
    from structural_vision.architecture_families import ArchitectureFamilyClassification
    assert ArchitectureFamilyClassification.from_dict(classification.to_dict()) == classification


def test_assessment_verifier_rejects_tampered_evidence():
    graph = dense_graph()
    contract = contract_map()["dense-ffn"]
    assessment = assess_architecture_family(graph, contract)
    payload = assessment.to_dict()
    payload["matched_requirements"]["projection-pair"] = ["made-up-node"]
    with pytest.raises(ArchitectureFamilyRefused):
        ArchitectureFamilyAssessment.from_dict(payload)


def test_assessment_verifier_rejects_contract_from_another_model_graph():
    graph = dense_graph()
    other = build_graph(
        "dense",
        ("x",),
        (
            {"node_id": "project-up", "operation": "linear", "inputs": ("x", "p1"), "output": "h0"},
            {"node_id": "nonlinearity", "operation": "gelu", "inputs": ("h0",), "output": "h1"},
            {"node_id": "project-down", "operation": "linear", "inputs": ("h1", "p2"), "output": "y"},
        ),
        model_id="fixture/other-model",
        revision="different-commit",
    )
    contract = contract_map()["dense-ffn"]
    assessment = assess_architecture_family(graph, contract)

    assert graph.model_ground.digest != other.model_ground.digest
    assert not ArchitectureFamilyVerifier().verify_assessment(
        other, contract, assessment
    )


def test_contract_rejects_duplicate_requirement_ids():
    from structural_vision.architecture_families import (
        ArchitectureFamilyContract,
        ArchitectureNodeRequirement,
    )

    requirement = ArchitectureNodeRequirement("same", ("linear",))
    with pytest.raises(ArchitectureFamilyRefused, match="unique"):
        ArchitectureFamilyContract(
            family_id="bad",
            revision="1",
            config_claims=("bad",),
            requirements=(requirement, requirement),
            description="invalid duplicate requirements",
        )


def test_multimodal_contract_rejects_unknown_modality_labels():
    graph = build_graph(
        "multimodal",
        ("text-input", "image-input"),
        (
            {"node_id": "text-encoder", "operation": "encoder", "inputs": ("text-input", "p1"), "output": "text-embedding", "attributes": {"modality": "text", "modality_input": "text-input"}},
            {"node_id": "unknown-encoder", "operation": "encoder", "inputs": ("image-input", "p2"), "output": "unknown-embedding", "attributes": {"modality": "spatial", "modality_input": "image-input"}},
            {"node_id": "fusion", "operation": "fusion", "inputs": ("text-embedding", "unknown-embedding"), "output": "y"},
        ),
    )
    assessment = assess_architecture_family(
        graph, contract_map()["multimodal-subgraph"]
    )
    assert assessment.status == ASSESSMENT_PARTIAL
    assert "modality-encoders" in assessment.missing_requirements


def test_standard_family_contracts_round_trip_with_stable_digests():
    from structural_vision.architecture_families import ArchitectureFamilyContract

    for contract in standard_architecture_family_contracts():
        restored = ArchitectureFamilyContract.from_dict(contract.to_dict())
        assert restored == contract
        assert restored.digest == contract.digest
