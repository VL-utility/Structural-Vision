"""Run an F32 linear graph node under an explicitly bound accumulation policy."""

import json
import os
import struct

from structural_vision import (
    BINARY32_FMA_ACCUMULATION,
    POLICY_LINEAR_BASE_SEMANTICS,
    POLICY_LINEAR_OPERATION,
    DataGround,
    ModelGroundSpec,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    ObserverIntention,
    PolicyLinearPlan,
    PolicyLinearRealizer,
    PolicyLinearVerifier,
    VLCoreNativePolicyLinearRealizer,
    RealizationRequest,
    RealizerRegistry,
    ResourceVector,
    SafetensorsHeader,
    assemble_tensor_windows,
    bind_accumulation_policy,
)


# The weight and bias payloads are caller-supplied observed bytes in this
# standalone fixture. They are not represented as remotely authenticated.
weight_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
bias_bytes = struct.pack("<2f", 0.5, -1.0)
header_value = {
    "projection.weight": {
        "dtype": "F32",
        "shape": [2, 2],
        "data_offsets": [0, len(weight_bytes)],
    },
    "projection.bias": {
        "dtype": "F32",
        "shape": [2],
        "data_offsets": [len(weight_bytes), len(weight_bytes) + len(bias_bytes)],
    },
}
header_json = json.dumps(header_value, separators=(",", ":")).encode("utf-8")
header_length = ((len(header_json) + 7) // 8) * 8
header_prefix = (
    header_length.to_bytes(8, "little")
    + header_json
    + b" " * (header_length - len(header_json))
)
header = SafetensorsHeader.from_prefix(
    header_prefix,
    model_id="example/policy-linear",
    revision="pinned-fixture-revision",
    file_path="model.safetensors",
    file_size=8 + header_length + len(weight_bytes) + len(bias_bytes),
)
weight_stream = assemble_tensor_windows(
    header,
    "projection.weight",
    (
        header.tensor_range_ground(
            "projection.weight", weight_bytes, range_offset=0
        ),
    ),
)
bias_stream = assemble_tensor_windows(
    header,
    "projection.bias",
    (
        header.tensor_range_ground(
            "projection.bias", bias_bytes, range_offset=0
        ),
    ),
)
model_ground = ModelGroundSpec.from_headers(
    model_id="example/policy-linear",
    revision="pinned-fixture-revision",
    architecture={"model_type": "dense-fixture", "hidden_size": 2},
    headers=(header,),
)

weight_descriptor = header.tensor("projection.weight")
bias_descriptor = header.tensor("projection.bias")
base_node = NeuralOperatorNode(
    node_id="projection",
    operation="linear",
    semantics_id=POLICY_LINEAR_BASE_SEMANTICS,
    semantics_status="declared",
    inputs=("x", "W", "b"),
    outputs=("y",),
    attributes={"transpose": False},
)
bound_node = bind_accumulation_policy(base_node, BINARY32_FMA_ACCUMULATION)
graph = NeuralGraphSpec(
    model_ground=model_ground,
    values={
        "x": NeuralValueSpec("x", "F32", (2,), "input"),
        "W": NeuralValueSpec(
            "W", "F32", (2, 2), "parameter",
            tensor_descriptor_digest=weight_descriptor.digest,
        ),
        "b": NeuralValueSpec(
            "b", "F32", (2,), "parameter",
            tensor_descriptor_digest=bias_descriptor.digest,
        ),
        "y": NeuralValueSpec(
            "y", "F32", (2,), "activation",
            producer_node="projection",
        ),
    },
    nodes=(bound_node,),
    graph_inputs=("x",),
    graph_outputs=("y",),
)
plan = PolicyLinearPlan(
    graph=graph,
    node_id="projection",
    weight_stream=weight_stream,
    bias_stream=bias_stream,
)

input_data = DataGround.from_bytes(
    struct.pack("<2f", 1.5, -2.0),
    source_id="example:policy-linear-input",
    revision="input-r1",
)
budget = ResourceVector(
    latency_ns=10_000_000_000,
    compute_ops=10_000,
    memory_bytes=1_000_000,
    bytes_read=1_000_000,
    communication_bytes=0,
    verification_ops=10_000,
    recovery_ops=0,
)
intention = ObserverIntention(
    ground=model_ground.ref,
    subject=input_data.source,
    task=POLICY_LINEAR_OPERATION,
    observation=plan.observation(),
    coordinate_domain="tensor-vector.f32.v1",
    projection=("y",),
    action_alphabet=(),
    horizon=None,
    budget=budget,
    authority_requirements=("read-input", "read-observed-model-parameters"),
)
request = RealizationRequest(POLICY_LINEAR_OPERATION, input_data, intention)

native_library = os.environ.get("VL_CORE_LIBRARY")
if native_library:
    realizer = VLCoreNativePolicyLinearRealizer(plan, native_library)
else:
    realizer = PolicyLinearRealizer(plan)
verifier = PolicyLinearVerifier(plan, realizer)
registry = RealizerRegistry()
registry.register(realizer, verifier=verifier)
report = registry.realize(request)

values = struct.unpack(
    "<2f", bytes.fromhex(report.response.output_payload["values_le_hex"])
)
print("policy:", report.response.output_payload["policy_id"])
print("output:", values)
print("receipt verified:", report.response.receipt.verify())
print("runtime qualification:", report.response.receipt.metadata["runtime_qualification"])
