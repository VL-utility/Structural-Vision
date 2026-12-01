from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import struct

import pytest

from structural_vision import (
    DataGround,
    ModelGroundSpec,
    NeuralGraphRefused,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    RealizationRequest,
    RealizerRegistry,
    RealizerSelectionError,
    SafetensorsHeader,
    assemble_tensor_windows,
)
from structural_vision.contracts import (
    EpistemicStatus,
    ObserverIntention,
    ResourceVector,
    canonical_digest,
)
from structural_vision.contracts.canonical import thaw_json
from structural_vision.data_ground import MAX_WINDOW
from structural_vision.f32_linear import (
    F32_LINEAR_OPERATION,
    F32_LINEAR_SEMANTICS,
    F32LinearPlan,
    F32LinearRealizer,
    F32LinearRefused,
    F32LinearVerifier,
    fraction_to_f32_bits,
)
from structural_vision.realization import RealizerVerificationError


def build_fixture():
    """One pinned model file with a 2x2 F32 weight and a length-2 F32 bias."""
    raw_weights = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    raw_bias = struct.pack("<2f", 0.5, -1.0)
    header_value = {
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
    header_json = json.dumps(header_value, separators=(",", ":")).encode("utf-8")
    header_length = ((len(header_json) + 7) // 8) * 8
    header_padded = header_json + b" " * (header_length - len(header_json))
    data_start = 8 + header_length
    prefix = header_length.to_bytes(8, "little") + header_padded
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/f32-linear",
        revision="pinned-commit-1",
        file_path="model.safetensors",
        file_size=data_start + 24,
    )
    weight_descriptor = header.tensor("projection.weight")
    bias_descriptor = header.tensor("projection.bias")
    weight_ground = header.tensor_range_ground(
        "projection.weight", raw_weights, range_offset=0
    )
    bias_ground = header.tensor_range_ground(
        "projection.bias", raw_bias, range_offset=0
    )
    weight_stream = assemble_tensor_windows(header, "projection.weight", (weight_ground,))
    bias_stream = assemble_tensor_windows(header, "projection.bias", (bias_ground,))
    model_ground = ModelGroundSpec.from_headers(
        model_id="example/f32-linear",
        revision="pinned-commit-1",
        architecture={"model_type": "dense-fixture", "hidden_size": 2},
        headers=(header,),
    )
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
                "y", "F32", (2,), "activation", producer_node="projection"
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id=F32_LINEAR_SEMANTICS,
                semantics_status="declared",
                inputs=("x", "W", "b"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    plan = F32LinearPlan(
        graph=graph,
        node_id="projection",
        weight_stream=weight_stream,
        bias_stream=bias_stream,
    )
    input_data = DataGround.from_bytes(
        struct.pack("<2f", 1.5, -2.0),
        source_id="example:f32-input",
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
        task=F32_LINEAR_OPERATION,
        observation=plan.observation(),
        coordinate_domain="tensor-vector.f32.v1",
        projection=("y",),
        action_alphabet=(),
        horizon=None,
        budget=budget,
        authority_requirements=("read-input", "read-observed-model-parameters"),
    )
    request = RealizationRequest(
        operation=F32_LINEAR_OPERATION,
        data_ground=input_data,
        intention=intention,
    )
    return {
        "header": header,
        "model_ground": model_ground,
        "graph": graph,
        "plan": plan,
        "input": input_data,
        "request": request,
        "weight_stream": weight_stream,
        "bias_stream": bias_stream,
    }


def test_exact_rational_rounding_to_binary32_handles_normal_subnormal_and_ties():
    assert fraction_to_f32_bits(Fraction(1, 1)) == 0x3F800000
    assert fraction_to_f32_bits(Fraction(1, 1) + Fraction(1, 1 << 24)) == 0x3F800000
    assert fraction_to_f32_bits(Fraction(1, 1) + Fraction(3, 1 << 24)) == 0x3F800002
    assert fraction_to_f32_bits(Fraction(1, 1 << 149)) == 0x00000001
    assert fraction_to_f32_bits(Fraction(1, 1 << 150)) == 0x00000000
    assert fraction_to_f32_bits(Fraction(3, 1 << 150)) == 0x00000002
    assert fraction_to_f32_bits(Fraction(-1, 1 << 149)) == 0x80000001
    with pytest.raises(F32LinearRefused, match="overflows"):
        fraction_to_f32_bits(Fraction(1 << 128, 1))


def test_f32_linear_candidate_is_accepted_by_independent_exact_rational_verifier():
    fixture = build_fixture()
    plan = fixture["plan"]
    realizer = F32LinearRealizer(plan)
    verifier = F32LinearVerifier(plan, realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)

    report = registry.realize(fixture["request"])

    output_bytes = bytes.fromhex(report.response.output_payload["values_le_hex"])
    assert struct.unpack("<2f", output_bytes) == (-2.0, -4.5)
    assert report.response.output_payload["values_sha256"] == hashlib.sha256(output_bytes).hexdigest()
    assert report.response.receipt.status is EpistemicStatus.BOUNDED
    assert report.response.receipt.verify()
    assert report.response.receipt.ground.digest == fixture["model_ground"].ref.digest
    assert report.response.receipt.representation.digest == plan.representation(fixture["request"]).digest
    assert report.verifier.digest == verifier.spec.digest
    assert report.response.measured_resources.within(fixture["request"].intention.budget)


def test_f32_linear_without_bias_is_supported():
    fixture = build_fixture()
    # Make the graph node consume only x and W.
    graph = NeuralGraphSpec(
        model_ground=fixture["model_ground"],
        values={
            "x": fixture["graph"].values["x"],
            "W": fixture["graph"].values["W"],
            "y": fixture["graph"].values["y"],
        },
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id=F32_LINEAR_SEMANTICS,
                semantics_status="declared",
                inputs=("x", "W"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    plan = F32LinearPlan(
        graph=graph,
        node_id="projection",
        weight_stream=fixture["weight_stream"],
    )
    input_data = fixture["input"]
    intention = ObserverIntention(
        ground=graph.model_ground.ref,
        subject=input_data.source,
        task=F32_LINEAR_OPERATION,
        observation=plan.observation(),
        coordinate_domain="tensor-vector.f32.v1",
        projection=("y",),
        budget=fixture["request"].intention.budget,
    )
    request = RealizationRequest(F32_LINEAR_OPERATION, input_data, intention)
    realizer = F32LinearRealizer(plan)
    verifier = F32LinearVerifier(plan, realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    report = registry.realize(request)
    assert struct.unpack("<2f", bytes.fromhex(report.response.output_payload["values_le_hex"])) == (
        -2.5, -3.5
    )


class SelfConsistentWrongOutputRealizer(F32LinearRealizer):
    def execute(self, request):
        valid = super().execute(request)
        payload = thaw_json(valid.output_payload)
        wrong_bytes = struct.pack("<2f", 123.0, -456.0)
        payload["values_le_hex"] = wrong_bytes.hex()
        payload["values_sha256"] = hashlib.sha256(wrong_bytes).hexdigest()
        digest = canonical_digest(valid.output_digest_domain, payload)
        receipt = replace(valid.receipt, output_digest=digest, receipt_digest="")
        return replace(
            valid,
            output_payload=payload,
            output_digest=digest,
            receipt=receipt,
        )


def test_exact_rational_verifier_rejects_self_consistent_wrong_candidate_output():
    fixture = build_fixture()
    plan = fixture["plan"]
    realizer = SelfConsistentWrongOutputRealizer(plan)
    verifier = F32LinearVerifier(plan, realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    with pytest.raises(RealizerVerificationError, match="rejected"):
        registry.realize(fixture["request"])


def test_f32_linear_resource_feasibility_is_checked_before_backend_execution():
    fixture = build_fixture()
    request = fixture["request"]
    tiny_budget = ResourceVector(
        latency_ns=request.intention.budget.latency_ns,
        compute_ops=1,
        memory_bytes=request.intention.budget.memory_bytes,
        bytes_read=request.intention.budget.bytes_read,
        verification_ops=request.intention.budget.verification_ops,
    )
    constrained = replace(
        request,
        intention=replace(request.intention, budget=tiny_budget),
    )
    registry = RealizerRegistry()
    realizer = F32LinearRealizer(fixture["plan"])
    verifier = F32LinearVerifier(fixture["plan"], realizer)
    registry.register(realizer, verifier=verifier)
    with pytest.raises(RealizerSelectionError, match="budget"):
        registry.select(constrained)


@pytest.mark.parametrize(
    "operation,semantics_id",
    [
        ("matmul", F32_LINEAR_SEMANTICS),
        ("linear", "unrecognized.linear.semantics.v0"),
    ],
)
def test_f32_linear_plan_refuses_unsupported_operator_semantics(operation, semantics_id):
    fixture = build_fixture()
    bad_node = NeuralOperatorNode(
        node_id="projection",
        operation=operation,
        semantics_id=semantics_id,
        semantics_status="declared",
        inputs=("x", "W", "b"),
        outputs=("y",),
        attributes={"transpose": False},
    )
    bad_graph = NeuralGraphSpec(
        model_ground=fixture["model_ground"],
        values=dict(fixture["graph"].values),
        nodes=(bad_node,),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    with pytest.raises(F32LinearRefused):
        F32LinearPlan(
            bad_graph,
            "projection",
            fixture["weight_stream"],
            fixture["bias_stream"],
        )


def test_f32_linear_plan_rejects_parameter_dtype_mismatch_at_graph_admission():
    fixture = build_fixture()
    bad_value = NeuralValueSpec(
        "W", "F16", (2, 2), "parameter",
        tensor_descriptor_digest=fixture["graph"].values["W"].tensor_descriptor_digest,
    )
    with pytest.raises(NeuralGraphRefused):
        NeuralGraphSpec(
            model_ground=fixture["model_ground"],
            values={**dict(fixture["graph"].values), "W": bad_value},
            nodes=fixture["graph"].nodes,
            graph_inputs=("x",),
            graph_outputs=("y",),
        )


def test_f32_intention_binds_the_exact_observed_parameter_streams():
    fixture = build_fixture()
    original_plan = fixture["plan"]
    header = fixture["header"]
    changed_bytes = struct.pack("<4f", 10.0, 20.0, 30.0, 40.0)
    changed_window = header.tensor_range_ground(
        "projection.weight", changed_bytes, range_offset=0
    )
    changed_stream = assemble_tensor_windows(
        header, "projection.weight", (changed_window,)
    )
    changed_plan = F32LinearPlan(
        graph=fixture["graph"],
        node_id="projection",
        weight_stream=changed_stream,
        bias_stream=fixture["bias_stream"],
    )
    assert changed_plan.digest != original_plan.digest
    assert changed_plan.observation()["weight_stream_digest"] != (
        original_plan.observation()["weight_stream_digest"]
    )
    # The original intention must not silently authorize the substituted bytes.
    request = fixture["request"]
    assert changed_plan.supports(request) is False


def test_tiled_f32_linear_streams_weight_matrix_larger_than_one_window():
    input_features = 128
    output_features = 129
    row = struct.pack(
        f"<{input_features}f",
        1.0,
        *([0.0] * (input_features - 1)),
    )
    weight_bytes = row * output_features
    bias_bytes = struct.pack(f"<{output_features}f", *([0.5] * output_features))
    weight_size = len(weight_bytes)
    header_value = {
        "projection.weight": {
            "dtype": "F32",
            "shape": [output_features, input_features],
            "data_offsets": [0, weight_size],
        },
        "projection.bias": {
            "dtype": "F32",
            "shape": [output_features],
            "data_offsets": [weight_size, weight_size + len(bias_bytes)],
        },
    }
    header_json = json.dumps(header_value, separators=(",", ":")).encode("utf-8")
    header_length = ((len(header_json) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + header_json + b" " * (
        header_length - len(header_json)
    )
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/tiled-linear",
        revision="pinned-large-weight",
        file_path="model.safetensors",
        file_size=8 + header_length + weight_size + len(bias_bytes),
    )
    split = MAX_WINDOW - 128
    weight_windows = (
        header.tensor_range_ground(
            "projection.weight", weight_bytes[:split], range_offset=0
        ),
        header.tensor_range_ground(
            "projection.weight", weight_bytes[split:], range_offset=split
        ),
    )
    weight_stream = assemble_tensor_windows(
        header, "projection.weight", weight_windows
    )
    bias_stream = assemble_tensor_windows(
        header,
        "projection.bias",
        (header.tensor_range_ground("projection.bias", bias_bytes),),
    )
    assert weight_stream.byte_length > MAX_WINDOW
    crossing_row_offset = 127 * input_features * 4
    assert crossing_row_offset < split < crossing_row_offset + input_features * 4
    assert weight_stream.read_range(crossing_row_offset, input_features * 4) == (
        weight_bytes[crossing_row_offset:crossing_row_offset + input_features * 4]
    )

    model = ModelGroundSpec.from_headers(
        model_id="example/tiled-linear",
        revision="pinned-large-weight",
        architecture={"model_type": "dense", "hidden_size": input_features},
        headers=(header,),
    )
    weight_descriptor = header.tensor("projection.weight")
    bias_descriptor = header.tensor("projection.bias")
    graph = NeuralGraphSpec(
        model_ground=model,
        values={
            "x": NeuralValueSpec("x", "F32", (input_features,), "input"),
            "W": NeuralValueSpec(
                "W", "F32", (output_features, input_features), "parameter",
                tensor_descriptor_digest=weight_descriptor.digest,
            ),
            "b": NeuralValueSpec(
                "b", "F32", (output_features,), "parameter",
                tensor_descriptor_digest=bias_descriptor.digest,
            ),
            "y": NeuralValueSpec(
                "y", "F32", (output_features,), "activation",
                producer_node="projection",
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id=F32_LINEAR_SEMANTICS,
                semantics_status="declared",
                inputs=("x", "W", "b"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    plan = F32LinearPlan(
        graph=graph,
        node_id="projection",
        weight_stream=weight_stream,
        bias_stream=bias_stream,
    )
    input_data = DataGround.from_bytes(
        struct.pack(f"<{input_features}f", 2.0, *([0.0] * (input_features - 1))),
        source_id="example:tiled-linear-input",
        revision="input-r1",
    )
    intention = ObserverIntention(
        ground=model.ref,
        subject=input_data.source,
        task=F32_LINEAR_OPERATION,
        observation=plan.observation(),
        coordinate_domain="tensor-vector.f32.v1",
        projection=("y",),
        budget=ResourceVector(
            latency_ns=10_000_000_000,
            compute_ops=1_000_000,
            memory_bytes=1_000_000,
            bytes_read=1_000_000,
            verification_ops=1_000_000,
        ),
    )
    request = RealizationRequest(F32_LINEAR_OPERATION, input_data, intention)
    estimate = plan.estimate(request)
    assert estimate.memory_bytes < weight_stream.byte_length
    assert estimate.bytes_read >= weight_stream.byte_length

    realizer = F32LinearRealizer(plan)
    verifier = F32LinearVerifier(plan, realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    report = registry.realize(request)
    output = struct.unpack(
        f"<{output_features}f",
        bytes.fromhex(report.response.output_payload["values_le_hex"]),
    )
    assert output == (2.5,) * output_features
    assert report.response.receipt.verify()
