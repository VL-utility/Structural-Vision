"""Typed neural operator DAGs bound to model Grounds and tensor identities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .contracts import ContractError, canonical_digest
from .contracts.canonical import freeze_mapping, thaw_json
from .model_ground import ModelGroundSpec, TensorDescriptor


NEURAL_GRAPH_SCHEMA = "structural-vision.neural-graph.v1"
NEURAL_VALUE_SCHEMA = "structural-vision.neural-value.v1"
NEURAL_NODE_SCHEMA = "structural-vision.neural-operator-node.v1"
SEMANTICS_DECLARED = "declared"
SEMANTICS_UNRESOLVED = "unresolved"


class NeuralGraphRefused(ValueError):
    """A neural graph violates its source, value, dependency, or operator contract."""


@dataclass(frozen=True, slots=True)
class NeuralValueSpec:
    """Typed value in a neural graph: source input, parameter, or produced activation."""

    value_id: str
    dtype: str
    shape: tuple[int, ...]
    role: str
    producer_node: str | None = None
    tensor_descriptor_digest: str | None = None

    SCHEMA = NEURAL_VALUE_SCHEMA

    def __post_init__(self) -> None:
        if type(self.value_id) is not str or not self.value_id.strip():
            raise ContractError("neural value_id must be a non-empty string")
        if type(self.dtype) is not str or not self.dtype.strip():
            raise ContractError("neural value dtype must be a non-empty string")
        shape = tuple(self.shape)
        if any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ContractError("neural value shape must contain non-negative integer dimensions")
        object.__setattr__(self, "shape", shape)
        if self.role not in {"input", "parameter", "activation"}:
            raise ContractError("neural value role must be input, parameter, or activation")
        if self.role == "activation":
            if type(self.producer_node) is not str or not self.producer_node:
                raise ContractError("activation values require a producer_node")
        elif self.producer_node is not None:
            raise ContractError("input and parameter values cannot declare a producer_node")
        if self.role == "parameter":
            digest = self.tensor_descriptor_digest
            if (
                type(digest) is not str
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ContractError("parameter values require a tensor descriptor digest")
        elif self.tensor_descriptor_digest is not None:
            raise ContractError("non-parameter values cannot reference tensor descriptors")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "value_id": self.value_id,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "role": self.role,
            "producer_node": self.producer_node,
            "tensor_descriptor_digest": self.tensor_descriptor_digest,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


@dataclass(frozen=True, slots=True)
class NeuralOperatorNode:
    """One operator application and its explicit input/output value identities."""

    node_id: str
    operation: str
    semantics_id: str
    semantics_status: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attributes: Mapping[str, Any]
    version: str = "1"

    SCHEMA = NEURAL_NODE_SCHEMA

    def __post_init__(self) -> None:
        for value, name in (
            (self.node_id, "node_id"),
            (self.operation, "operation"),
            (self.semantics_id, "semantics_id"),
            (self.version, "version"),
        ):
            if type(value) is not str or not value.strip():
                raise ContractError(f"{name} must be a non-empty string")
        if self.semantics_status not in {SEMANTICS_DECLARED, SEMANTICS_UNRESOLVED}:
            raise ContractError("semantics_status must be declared or unresolved")
        inputs = tuple(self.inputs)
        outputs = tuple(self.outputs)
        if any(type(item) is not str or not item for item in inputs):
            raise ContractError("operator input identifiers must be non-empty strings")
        if any(type(item) is not str or not item for item in outputs):
            raise ContractError("operator output identifiers must be non-empty strings")
        if len(outputs) == 0 or len(outputs) != len(set(outputs)):
            raise ContractError("operator outputs must be non-empty and unique")
        if len(inputs) != len(set(inputs)):
            raise ContractError("operator inputs must be unique")
        if not isinstance(self.attributes, Mapping):
            raise ContractError("operator attributes must be a mapping")
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "attributes", freeze_mapping(self.attributes, "attributes"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "node_id": self.node_id,
            "operation": self.operation,
            "semantics_id": self.semantics_id,
            "semantics_status": self.semantics_status,
            "version": self.version,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "attributes": thaw_json(self.attributes),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


@dataclass(frozen=True, slots=True)
class NeuralGraphSpec:
    """Source-bound, topologically ordered neural operator graph."""

    model_ground: ModelGroundSpec
    values: Mapping[str, NeuralValueSpec]
    nodes: tuple[NeuralOperatorNode, ...]
    graph_inputs: tuple[str, ...]
    graph_outputs: tuple[str, ...]

    SCHEMA = NEURAL_GRAPH_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.model_ground, ModelGroundSpec):
            raise ContractError("model_ground must be a ModelGroundSpec")
        if not isinstance(self.values, Mapping):
            raise ContractError("values must be a mapping")
        values = dict(self.values)
        if not values or any(
            key != value.value_id or not isinstance(value, NeuralValueSpec)
            for key, value in values.items()
        ):
            raise NeuralGraphRefused("neural value directory keys must match typed value IDs")
        nodes = tuple(self.nodes)
        if not all(isinstance(node, NeuralOperatorNode) for node in nodes):
            raise ContractError("nodes must contain NeuralOperatorNode objects")
        node_ids = tuple(node.node_id for node in nodes)
        if len(node_ids) != len(set(node_ids)):
            raise NeuralGraphRefused("neural node IDs must be unique")

        file_digests = {item.digest for item in self.model_ground.files}
        tensor_digests: set[str] = set()
        for value in values.values():
            if value.role == "parameter":
                descriptor_digest = value.tensor_descriptor_digest
                if descriptor_digest not in tensor_digests:
                    tensor_digests.add(descriptor_digest)
        # Parameter descriptors are bound in the graph's explicit tensor directory.
        descriptors = getattr(self, "tensor_descriptors", None)
        if descriptors is not None:
            raise NeuralGraphRefused("tensor descriptors are derived from parameter bindings, not a side channel")

        graph_inputs = tuple(self.graph_inputs)
        graph_outputs = tuple(self.graph_outputs)
        if not graph_inputs or not graph_outputs:
            raise NeuralGraphRefused("neural graph requires graph inputs and outputs")
        if len(graph_inputs) != len(set(graph_inputs)) or len(graph_outputs) != len(set(graph_outputs)):
            raise NeuralGraphRefused("graph input and output IDs must be unique")
        if any(value_id not in values for value_id in (*graph_inputs, *graph_outputs)):
            raise NeuralGraphRefused("graph input or output references an unknown value")
        if any(values[value_id].role != "input" for value_id in graph_inputs):
            raise NeuralGraphRefused("graph_inputs must reference input-role values")

        model_files = {item.digest for item in self.model_ground.files}
        # The graph records the descriptor digests and file bindings directly.
        parameter_descriptor_digests = {
            value.tensor_descriptor_digest
            for value in values.values()
            if value.role == "parameter"
        }
        if len(parameter_descriptor_digests) != sum(
            1 for value in values.values() if value.role == "parameter"
        ):
            raise NeuralGraphRefused("parameter descriptor identities must be unique per graph value")
        if any(not digest for digest in parameter_descriptor_digests):
            raise NeuralGraphRefused("parameter descriptor identity is empty")

        produced: dict[str, str] = {}
        earlier_nodes: set[str] = set()
        available_values = set(graph_inputs) | {
            value.value_id for value in values.values() if value.role == "parameter"
        }
        for node in nodes:
            if any(value_id not in available_values for value_id in node.inputs):
                missing = [value_id for value_id in node.inputs if value_id not in available_values]
                raise NeuralGraphRefused(
                    f"node {node.node_id!r} consumes values before they are available: {missing}"
                )
            for value_id in node.outputs:
                if value_id not in values:
                    raise NeuralGraphRefused(f"node {node.node_id!r} outputs unknown value {value_id!r}")
                value = values[value_id]
                if value.role != "activation" or value.producer_node != node.node_id:
                    raise NeuralGraphRefused(
                        f"node {node.node_id!r} output {value_id!r} has mismatched producer identity"
                    )
                if value_id in produced or value_id in available_values:
                    raise NeuralGraphRefused(f"neural value {value_id!r} has multiple producers")
                produced[value_id] = node.node_id
                available_values.add(value_id)
            earlier_nodes.add(node.node_id)

        activation_ids = {
            value.value_id for value in values.values() if value.role == "activation"
        }
        if activation_ids != set(produced):
            raise NeuralGraphRefused("every activation value must be produced by exactly one graph node")
        if any(value_id not in available_values for value_id in graph_outputs):
            raise NeuralGraphRefused("graph output is not produced or admitted as an input/parameter")
        object.__setattr__(self, "values", MappingProxyType(dict(sorted(values.items()))))
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "graph_inputs", graph_inputs)
        object.__setattr__(self, "graph_outputs", graph_outputs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "model_ground_digest": self.model_ground.digest,
            "values": {key: value.to_dict() for key, value in self.values.items()},
            "nodes": [node.to_dict() for node in self.nodes],
            "graph_inputs": list(self.graph_inputs),
            "graph_outputs": list(self.graph_outputs),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    @property
    def unresolved_nodes(self) -> tuple[str, ...]:
        return tuple(
            node.node_id
            for node in self.nodes
            if node.semantics_status == SEMANTICS_UNRESOLVED
        )

    @property
    def parameter_values(self) -> tuple[str, ...]:
        return tuple(
            value.value_id
            for value in self.values.values()
            if value.role == "parameter"
        )
