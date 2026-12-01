"""Exact BF16 linear candidate and independent rational-verifier conformance."""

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
from structural_vision.bf16_linear import (
    BF16_LINEAR_OPERATION,
    BF16_LINEAR_SEMANTICS,
    BF16LinearPlan,
    BF16LinearRealizer,
    BF16LinearRefused,
    BF16LinearVerifier,
    fraction_to_bf16_bits,
)
from structural_vision.realization import RealizerVerificationError


def build_fixture():
    """One pinned Safetensors file with a 2x2 BF16 weight and length-2 bias."""
    raw_weights = struct.pack("<4H", 0x3F80, 0x4000, 0x4040, 0x4080)
    raw_bias = struct.pack("<2H", 0x3F00, 0xBF80)
    header_value = {
        "projection.weight": {
            "dtype": "BF16",
            "shape": [2, 2],
            "data_offsets": [0, 8],
        },
        "projection.bias": {
            "dtype": "BF16",
            "shape": [2],
            "data_offsets": [8, 12],
        },
    }
    header_json = json.dumps(header_value, separators=(",", ":")).encode("utf-8")
    header_length = ((len(header_json) + 7) // 8) * 8
    header_padded = header_json + b" " * (header_length - len(header_json))
    data_start = 8 + header_length
    prefix = header_length.to_bytes(8, "little") + header_padded
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/bf16-linear",
        revision="pinned-commit-1",
        file_path="model.safetensors",
        file_size=data_start + 12,
    )
    weight_descriptor = header.tensor("projection.weight")
    bias_descriptor = header.tensor("projection.bias")
    weight_ground = header.tensor_range_ground(
        "projection.weight", raw_weights, range_offset=0
    )
    bias_ground = header.tensor_range_ground(
        "projection.bias", raw_bias, range_offset=0
    )
    weight_stream = assemble_tensor_windows(
        header, "projection.weight", (weight_ground,)
    )
    bias_stream = assemble_tensor_windows(
        header, "projection.bias", (bias_ground,)
    )
    model_ground = ModelGroundSpec.from_headers(
        model_id="example/bf16-linear",
        revision="pinned-commit-1",
        architecture={"model_type": "dense-fixture", "hidden_size": 2},
        headers=(header,),
    )
    graph = NeuralGraphSpec(
        model_ground=model_ground,
        values={
            "x": NeuralValueSpec("x", "BF16", (2,), "input"),
            "W": NeuralValueSpec(
                "W", "BF16", (2, 2), "parameter",
                tensor_descriptor_digest=weight_descriptor.digest,
            ),
            "b": NeuralValueSpec(
                "b", "BF16", (2,), "parameter",
                tensor_descriptor_digest=bias_descriptor.digest,
            ),
            "y": NeuralValueSpec(
                "y", "BF16", (2,), "activation", producer_node="projection"
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id=BF16_LINEAR_SEMANTICS,
                semantics_status="declared",
                inputs=("x", "W", "b"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    plan = BF16LinearPlan(
        graph=graph,
        node_id="projection",
        weight_stream=weight_stream,
        bias_stream=bias_stream,
    )
    input_data = DataGround.from_bytes(
        struct.pack("<2H", 0x3FC0, 0xC000),
        source_id="example:bf16-input",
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
        task=BF16_LINEAR_OPERATION,
        observation=plan.observation(),
        coordinate_domain="tensor-vector.bf16.v1",
        projection=("y",),
        action_alphabet=(),
        horizon=None,
        budget=budget,
        authority_requirements=("read-input", "read-observed-model-parameters"),
    )
    request = RealizationRequest(
        operation=BF16_LINEAR_OPERATION,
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


def test_exact_rational_rounding_to_bfloat16_handles_normal_subnormal_and_ties():
    assert fraction_to_bf16_bits(Fraction(1, 1)) == 0x3F80
    assert fraction_to_bf16_bits(Fraction(1, 1) + Fraction(1, 1 << 8)) == 0x3F80
    assert fraction_to_bf16_bits(Fraction(1, 1) + Fraction(3, 1 << 8)) == 0x3F82
    assert fraction_to_bf16_bits(Fraction(1, 1 << 133)) == 0x0001
    assert fraction_to_bf16_bits(Fraction(1, 1 << 134)) == 0x0000
    assert fraction_to_bf16_bits(Fraction(3, 1 << 134)) == 0x0002
    assert fraction_to_bf16_bits(Fraction(-1, 1 << 133)) == 0x8001
    with pytest.raises(BF16LinearRefused, match="overflows"):
        fraction_to_bf16_bits(Fraction(1 << 128, 1))


def test_bf16_linear_candidate_is_accepted_by_independent_exact_rational_verifier():
    fixture = build_fixture()
    plan = fixture["plan"]
    realizer = BF16LinearRealizer(plan)
    verifier = BF16LinearVerifier(plan, realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)

    report = registry.realize(fixture["request"])

    output_bytes = bytes.fromhex(report.response.output_payload["values_le_hex"])
    assert struct.unpack("<2H", output_bytes) == (0xC000, 0xC090)
    assert report.response.output_payload["values_sha256"] == hashlib.sha256(output_bytes).hexdigest()
    assert report.response.receipt.status is EpistemicStatus.BOUNDED
    assert report.response.receipt.verify()
    assert report.response.receipt.ground.digest == fixture["model_ground"].ref.digest
    assert report.response.receipt.representation.digest == plan.representation(fixture["request"]).digest
    assert report.verifier.digest == verifier.spec.digest
    assert report.response.measured_resources.within(fixture["request"].intention.budget)


def test_bf16_linear_without_bias_is_supported():
    fixture = build_fixture()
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
                semantics_id=BF16_LINEAR_SEMANTICS,
                semantics_status="declared",
                inputs=("x", "W"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    plan = BF16LinearPlan(
        graph=graph,
        node_id="projection",
        weight_stream=fixture["weight_stream"],
    )
    intention = ObserverIntention(
        ground=graph.model_ground.ref,
        subject=fixture["input"].source,
        task=BF16_LINEAR_OPERATION,
        observation=plan.observation(),
        coordinate_domain="tensor-vector.bf16.v1",
        projection=("y",),
        budget=fixture["request"].intention.budget,
    )
    request = RealizationRequest(BF16_LINEAR_OPERATION, fixture["input"], intention)
    realizer = BF16LinearRealizer(plan)
    verifier = BF16LinearVerifier(plan, realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    report = registry.realize(request)
    assert struct.unpack(
        "<2H", bytes.fromhex(report.response.output_payload["values_le_hex"])
    ) == (0xC020, 0xC060)


class SelfConsistentWrongOutputRealizer(BF16LinearRealizer):
    def execute(self, request):
        valid = super().execute(request)
        payload = thaw_json(valid.output_payload)
        wrong_bytes = struct.pack("<2H", 0x42F6, 0xC3E4)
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
    realizer = SelfConsistentWrongOutputRealizer(fixture["plan"])
    verifier = BF16LinearVerifier(fixture["plan"], realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    with pytest.raises(RealizerVerificationError, match="rejected"):
        registry.realize(fixture["request"])


def test_bf16_linear_resource_feasibility_is_checked_before_backend_execution():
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
    realizer = BF16LinearRealizer(fixture["plan"])
    verifier = BF16LinearVerifier(fixture["plan"], realizer)
    registry.register(realizer, verifier=verifier)
    with pytest.raises(RealizerSelectionError, match="budget"):
        registry.select(constrained)


@pytest.mark.parametrize(
    "operation,semantics_id",
    [
        ("matmul", BF16_LINEAR_SEMANTICS),
        ("linear", "unrecognized.linear.semantics.v0"),
    ],
)
def test_bf16_linear_plan_refuses_unsupported_operator_semantics(operation, semantics_id):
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
    with pytest.raises(BF16LinearRefused):
        BF16LinearPlan(
            bad_graph,
            "projection",
            fixture["weight_stream"],
            fixture["bias_stream"],
        )


def test_bf16_linear_plan_rejects_parameter_dtype_mismatch_at_graph_admission():
    fixture = build_fixture()
    wrong_weight = NeuralValueSpec(
        "W", "F16", (2, 2), "parameter",
        tensor_descriptor_digest=fixture["graph"].values["W"].tensor_descriptor_digest,
    )
    with pytest.raises(NeuralGraphRefused):
        NeuralGraphSpec(
            model_ground=fixture["model_ground"],
            values={**dict(fixture["graph"].values), "W": wrong_weight},
            nodes=fixture["graph"].nodes,
            graph_inputs=("x",),
            graph_outputs=("y",),
        )


def test_bf16_intention_binds_the_exact_observed_parameter_streams():
    fixture = build_fixture()
    changed_bytes = struct.pack("<4H", 0x4120, 0x41A0, 0x41F0, 0x4220)
    changed_window = fixture["header"].tensor_range_ground(
        "projection.weight", changed_bytes, range_offset=0
    )
    changed_stream = assemble_tensor_windows(
        fixture["header"], "projection.weight", (changed_window,)
    )
    changed_plan = BF16LinearPlan(
        graph=fixture["graph"],
        node_id="projection",
        weight_stream=changed_stream,
        bias_stream=fixture["bias_stream"],
    )
    assert changed_plan.digest != fixture["plan"].digest
    assert changed_plan.observation()["weight_stream_digest"] != (
        fixture["plan"].observation()["weight_stream_digest"]
    )
    assert changed_plan.supports(fixture["request"]) is False


def test_bf16_decoder_refuses_nan_and_infinity_payloads():
    from structural_vision.bf16_linear import _decode_bf16_fractions, _decode_bf16_values

    for bits in (0x7F80, 0x7FC1, 0xFF80):
        raw = struct.pack("<H", bits)
        with pytest.raises(BF16LinearRefused, match="NaN or infinity"):
            _decode_bf16_values(raw)
        with pytest.raises(BF16LinearRefused, match="NaN or infinity"):
            _decode_bf16_fractions(raw)


def test_tiled_bf16_linear_streams_weight_matrix_larger_than_one_window():
    input_features = 256
    output_features = 129
    row = struct.pack(
        f"<{input_features}H",
        0x3F80,
        *([0x0000] * (input_features - 1)),
    )
    weight_bytes = row * output_features
    bias_bytes = struct.pack(f"<{output_features}H", *([0x3F00] * output_features))
    weight_size = len(weight_bytes)
    header_value = {
        "projection.weight": {
            "dtype": "BF16",
            "shape": [output_features, input_features],
            "data_offsets": [0, weight_size],
        },
        "projection.bias": {
            "dtype": "BF16",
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
        model_id="example/tiled-bf16-linear",
        revision="pinned-large-weight",
        file_path="model.safetensors",
        file_size=8 + header_length + weight_size + len(bias_bytes),
    )
    split = MAX_WINDOW - 128
    weight_stream = assemble_tensor_windows(
        header,
        "projection.weight",
        (
            header.tensor_range_ground(
                "projection.weight", weight_bytes[:split], range_offset=0
            ),
            header.tensor_range_ground(
                "projection.weight", weight_bytes[split:], range_offset=split
            ),
        ),
    )
    bias_stream = assemble_tensor_windows(
        header,
        "projection.bias",
        (header.tensor_range_ground("projection.bias", bias_bytes),),
    )
    model_ground = ModelGroundSpec.from_headers(
        model_id="example/tiled-bf16-linear",
        revision="pinned-large-weight",
        architecture={"model_type": "dense-fixture"},
        headers=(header,),
    )
    graph_values = {
        "x": NeuralValueSpec("x", "BF16", (input_features,), "input"),
        "W": NeuralValueSpec(
            "W", "BF16", (output_features, input_features), "parameter",
            tensor_descriptor_digest=header.tensor("projection.weight").digest,
        ),
        "b": NeuralValueSpec(
            "b", "BF16", (output_features,), "parameter",
            tensor_descriptor_digest=header.tensor("projection.bias").digest,
        ),
        "y": NeuralValueSpec(
            "y", "BF16", (output_features,), "activation",
            producer_node="projection",
        ),
    }
    graph = NeuralGraphSpec(
        model_ground=model_ground,
        values=graph_values,
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id=BF16_LINEAR_SEMANTICS,
                semantics_status="declared",
                inputs=("x", "W", "b"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    plan = BF16LinearPlan(
        graph=graph,
        node_id="projection",
        weight_stream=weight_stream,
        bias_stream=bias_stream,
    )
    input_data = DataGround.from_bytes(
        struct.pack(
            f"<{input_features}H",
            0x4000,
            *([0x0000] * (input_features - 1)),
        ),
        source_id="example:tiled-bf16-input",
        revision="input-r1",
    )
    intention = ObserverIntention(
        ground=model_ground.ref,
        subject=input_data.source,
        task=BF16_LINEAR_OPERATION,
        observation=plan.observation(),
        coordinate_domain="tensor-vector.bf16.v1",
        projection=("y",),
        budget=ResourceVector(
            latency_ns=30_000_000_000,
            compute_ops=10_000_000,
            memory_bytes=2_000_000,
            bytes_read=2_000_000,
            verification_ops=10_000_000,
        ),
        authority_requirements=("read-input", "read-observed-model-parameters"),
    )
    request = RealizationRequest(BF16_LINEAR_OPERATION, input_data, intention)
    realizer = BF16LinearRealizer(plan)
    verifier = BF16LinearVerifier(plan, realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    report = registry.realize(request)
    output_bytes = bytes.fromhex(report.response.output_payload["values_le_hex"])
    assert len(weight_bytes) > MAX_WINDOW
    assert output_bytes == struct.pack(f"<{output_features}H", *([0x4020] * output_features))


def test_exact_verifier_rejects_binary64_candidate_on_a_bf16_midpoint_plus_tiny_term():
    # Exact dot product = 1 + 2^-8 + 2^-266, just above the midpoint
    # between BF16 1.0 (even) and the next representable value.
    # Binary64 summation loses 2^-266 at that scale and lands on the midpoint.
    weights = struct.pack("<3H", 0x3F80, 0x3B80, 0x0001)
    header_value = {
        "projection.weight": {
            "dtype": "BF16",
            "shape": [1, 3],
            "data_offsets": [0, 6],
        }
    }
    header_json = json.dumps(header_value, separators=(",", ":")).encode("utf-8")
    header_length = ((len(header_json) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + header_json + b" " * (
        header_length - len(header_json)
    )
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/bf16-midpoint",
        revision="pinned-midpoint-r1",
        file_path="model.safetensors",
        file_size=8 + header_length + len(weights),
    )
    stream = assemble_tensor_windows(
        header,
        "projection.weight",
        (header.tensor_range_ground("projection.weight", weights),),
    )
    model = ModelGroundSpec.from_headers(
        model_id="example/bf16-midpoint",
        revision="pinned-midpoint-r1",
        architecture={"model_type": "dense-fixture"},
        headers=(header,),
    )
    graph = NeuralGraphSpec(
        model_ground=model,
        values={
            "x": NeuralValueSpec("x", "BF16", (3,), "input"),
            "W": NeuralValueSpec(
                "W", "BF16", (1, 3), "parameter",
                tensor_descriptor_digest=header.tensor("projection.weight").digest,
            ),
            "y": NeuralValueSpec(
                "y", "BF16", (1,), "activation", producer_node="projection"
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id=BF16_LINEAR_SEMANTICS,
                semantics_status="declared",
                inputs=("x", "W"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    plan = BF16LinearPlan(graph, "projection", stream)
    input_data = DataGround.from_bytes(
        struct.pack("<3H", 0x3F80, 0x3F80, 0x0001),
        source_id="example:bf16-midpoint-input",
        revision="input-r1",
    )
    request = RealizationRequest(
        BF16_LINEAR_OPERATION,
        input_data,
        ObserverIntention(
            ground=model.ref,
            subject=input_data.source,
            task=BF16_LINEAR_OPERATION,
            observation=plan.observation(),
            coordinate_domain="tensor-vector.bf16.v1",
            projection=("y",),
            budget=ResourceVector(
                latency_ns=10_000_000_000,
                compute_ops=100,
                memory_bytes=100_000,
                bytes_read=100_000,
                verification_ops=100,
            ),
        ),
    )
    realizer = BF16LinearRealizer(plan)
    verifier = BF16LinearVerifier(plan, realizer)
    candidate = realizer.execute(request)
    exact = Fraction(1, 1) + Fraction(1, 1 << 8) + Fraction(1, 1 << 266)

    assert fraction_to_bf16_bits(exact) == 0x3F81
    assert bytes.fromhex(candidate.output_payload["values_le_hex"]) == struct.pack(
        "<H", 0x3F80
    )
    assert not verifier.verify(request, candidate)

    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    with pytest.raises(RealizerVerificationError, match="rejected"):
        registry.realize(request)


def test_bf16_codec_round_trips_every_finite_positive_and_negative_encoding():
    from structural_vision.bf16_linear import _decode_bf16_fractions

    for bits in range(1 << 16):
        if ((bits >> 7) & 0xFF) == 0xFF:
            continue
        value = _decode_bf16_fractions(struct.pack("<H", bits))[0]
        expected = 0 if bits == 0x8000 else bits
        assert fraction_to_bf16_bits(value) == expected
