import json

import pytest

from structural_vision.model_ground import ModelGroundSpec, SafetensorsHeader
from structural_vision.accumulation import (
    BINARY32_FMA_ACCUMULATION,
    bind_accumulation_policy,
    verify_accumulation_policy_binding,
)
from structural_vision.neural_graph import (
    NeuralGraphRefused,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
)


def model_ground():
    header = {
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
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_length = ((len(raw) + 7) // 8) * 8
    padded = raw + b" " * (header_length - len(raw))
    prefix = header_length.to_bytes(8, "little") + padded
    parsed = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/neural-fixture",
        revision="commit-graph-1",
        file_path="model.safetensors",
        file_size=8 + header_length + 24,
    )
    return ModelGroundSpec.from_headers(
        model_id="example/neural-fixture",
        revision="commit-graph-1",
        architecture={"model_type": "dense-fixture", "hidden_size": 2},
        headers=(parsed,),
    )


def graph_values(ground):
    weight = next(item for item in ground.tensors if item.name == "weight")
    bias = next(item for item in ground.tensors if item.name == "bias")
    return weight, bias, {
        "x": NeuralValueSpec("x", "F32", (2,), "input"),
        "W": NeuralValueSpec(
            "W", "F32", (2, 2), "parameter",
            tensor_descriptor_digest=weight.digest,
        ),
        "b": NeuralValueSpec(
            "b", "F32", (2,), "parameter",
            tensor_descriptor_digest=bias.digest,
        ),
        "h": NeuralValueSpec("h", "F32", (2,), "activation", producer_node="linear"),
        "y": NeuralValueSpec("y", "F32", (2,), "activation", producer_node="bias_add"),
    }


def valid_graph():
    ground = model_ground()
    _, _, values = graph_values(ground)
    nodes = (
        NeuralOperatorNode(
            node_id="linear",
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
            semantics_status="declared",
            inputs=("h", "b"),
            outputs=("y",),
            attributes={},
        ),
    )
    return NeuralGraphSpec(
        model_ground=ground,
        values=values,
        nodes=nodes,
        graph_inputs=("x",),
        graph_outputs=("y",),
    )


def test_neural_graph_binds_parameters_to_exact_model_tensor_descriptors():
    graph = valid_graph()
    assert graph.digest
    assert graph.parameter_values == ("W", "b")
    assert graph.unresolved_nodes == ()
    assert graph.values["W"].tensor_descriptor_digest in {
        tensor.digest for tensor in graph.model_ground.tensors
    }
    assert tuple(graph.nodes[0].inputs) == ("x", "W")


def test_neural_graph_keeps_unresolved_operator_semantics_explicit():
    ground = model_ground()
    weight, _, all_values = graph_values(ground)
    values = {
        "x": all_values["x"],
        "W": all_values["W"],
        "y": NeuralValueSpec("y", "F32", (2,), "activation", producer_node="opaque_op"),
    }
    nodes = (
        NeuralOperatorNode(
            node_id="opaque_op",
            operation="vendor.custom",
            semantics_id="vendor.custom.v0",
            semantics_status="unresolved",
            inputs=("x", "W"),
            outputs=("y",),
            attributes={"provider": "vendor"},
        ),
    )
    graph = NeuralGraphSpec(
        model_ground=ground,
        values=values,
        nodes=nodes,
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    assert graph.unresolved_nodes == ("opaque_op",)


def test_neural_graph_rejects_parameter_not_in_model_tensor_directory():
    ground = model_ground()
    _, _, values = graph_values(ground)
    values["W"] = NeuralValueSpec(
        "W", "F32", (2, 2), "parameter",
        tensor_descriptor_digest="0" * 64,
    )
    with pytest.raises(NeuralGraphRefused, match="outside this ModelGround"):
        NeuralGraphSpec(
            model_ground=ground,
            values=values,
            nodes=(
                NeuralOperatorNode(
                    node_id="linear",
                    operation="linear",
                    semantics_id="linear.v1",
                    semantics_status="declared",
                    inputs=("x", "W"),
                    outputs=("h",),
                    attributes={},
                ),
                NeuralOperatorNode(
                    node_id="bias_add",
                    operation="add",
                    semantics_id="add.v1",
                    semantics_status="declared",
                    inputs=("h", "b"),
                    outputs=("y",),
                    attributes={},
                ),
            ),
            graph_inputs=("x",),
            graph_outputs=("y",),
        )


def test_neural_graph_rejects_parameter_dtype_or_shape_mismatch():
    ground = model_ground()
    _, _, values = graph_values(ground)
    values["W"] = NeuralValueSpec(
        "W", "F16", (2, 2), "parameter",
        tensor_descriptor_digest=values["W"].tensor_descriptor_digest,
    )
    with pytest.raises(NeuralGraphRefused, match="dtype/shape"):
        NeuralGraphSpec(
            model_ground=ground,
            values=values,
            nodes=(
                NeuralOperatorNode(
                    "linear", "linear", "linear.v1", "declared",
                    ("x", "W"), ("h",), {},
                ),
                NeuralOperatorNode(
                    "bias_add", "add", "add.v1", "declared",
                    ("h", "b"), ("y",), {},
                ),
            ),
            graph_inputs=("x",),
            graph_outputs=("y",),
        )


def test_neural_graph_enforces_topological_dependency_order():
    ground = model_ground()
    _, _, values = graph_values(ground)
    reversed_nodes = (
        NeuralOperatorNode(
            "bias_add", "add", "add.v1", "declared",
            ("h", "b"), ("y",), {},
        ),
        NeuralOperatorNode(
            "linear", "linear", "linear.v1", "declared",
            ("x", "W"), ("h",), {},
        ),
    )
    with pytest.raises(NeuralGraphRefused, match="before they are available"):
        NeuralGraphSpec(
            model_ground=ground,
            values=values,
            nodes=reversed_nodes,
            graph_inputs=("x",),
            graph_outputs=("y",),
        )


def test_neural_graph_requires_each_activation_to_have_one_declared_producer():
    ground = model_ground()
    _, _, values = graph_values(ground)
    values["orphan"] = NeuralValueSpec(
        "orphan", "F32", (2,), "activation", producer_node="missing"
    )
    with pytest.raises(NeuralGraphRefused, match="every activation"):
        NeuralGraphSpec(
            model_ground=ground,
            values=values,
            nodes=(
                NeuralOperatorNode(
                    "linear", "linear", "linear.v1", "declared",
                    ("x", "W"), ("h",), {},
                ),
                NeuralOperatorNode(
                    "bias_add", "add", "add.v1", "declared",
                    ("h", "b"), ("y",), {},
                ),
            ),
            graph_inputs=("x",),
            graph_outputs=("y",),
        )


def test_neural_graph_rejects_duplicate_node_ids_and_outputs():
    ground = model_ground()
    _, _, values = graph_values(ground)
    duplicate = (
        NeuralOperatorNode("linear", "linear", "linear.v1", "declared", ("x", "W"), ("h",), {}),
        NeuralOperatorNode("linear", "add", "add.v1", "declared", ("h", "b"), ("y",), {}),
    )
    with pytest.raises(NeuralGraphRefused, match="node IDs"):
        NeuralGraphSpec(
            model_ground=ground,
            values=values,
            nodes=duplicate,
            graph_inputs=("x",),
            graph_outputs=("y",),
        )


def test_neural_graph_and_nodes_are_immutable():
    graph = valid_graph()
    with pytest.raises(TypeError):
        graph.values["new"] = NeuralValueSpec("new", "F32", (1,), "input")
    with pytest.raises(TypeError):
        graph.nodes[0].attributes["transpose"] = True


def test_accumulation_binding_is_part_of_neural_node_and_graph_identity():
    graph = valid_graph()
    original = graph.nodes[0]
    bound = bind_accumulation_policy(original, BINARY32_FMA_ACCUMULATION)
    bound_again = bind_accumulation_policy(original, BINARY32_FMA_ACCUMULATION)
    rebound = NeuralGraphSpec(
        model_ground=graph.model_ground,
        values=graph.values,
        nodes=(bound, graph.nodes[1]),
        graph_inputs=graph.graph_inputs,
        graph_outputs=graph.graph_outputs,
    )
    rebound_again = NeuralGraphSpec(
        model_ground=graph.model_ground,
        values=graph.values,
        nodes=(bound_again, graph.nodes[1]),
        graph_inputs=graph.graph_inputs,
        graph_outputs=graph.graph_outputs,
    )

    assert verify_accumulation_policy_binding(bound) == BINARY32_FMA_ACCUMULATION
    assert bound.digest != original.digest
    assert rebound.digest != graph.digest
    assert rebound.digest == rebound_again.digest
    assert bound.digest == bound_again.digest
    assert bound.attributes["accumulation_binding"]["operator_semantics_id"] == (
        original.semantics_id
    )
    assert bound.attributes["accumulation_binding"]["policy_id"] == (
        BINARY32_FMA_ACCUMULATION.policy_id
    )
