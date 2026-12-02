from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import os
import random
import struct

import pytest

from structural_vision import (
    BINARY32_FMA_ACCUMULATION,
    BINARY32_SEPARATE_ACCUMULATION,
    BINARY64_FMA_ACCUMULATION,
    BINARY64_SEPARATE_ACCUMULATION,
    EXACT_RATIONAL_ACCUMULATION,
    DataGround,
    ModelGroundSpec,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    POLICY_LINEAR_BASE_SEMANTICS,
    POLICY_LINEAR_OPERATION,
    PolicyLinearPlan,
    PolicyLinearRealizer,
    PolicyLinearRefused,
    PolicyLinearVerifier,
    VLCoreNativePolicyLinearRealizer,
    VLCoreUnavailable,
    RealizationRequest,
    RealizerRegistry,
    SafetensorsHeader,
    assemble_tensor_windows,
    bind_accumulation_policy,
)
from structural_vision.binary_float import IEEE_BINARY32, fraction_to_binary_bits
from structural_vision.contracts import (
    EpistemicStatus,
    ObserverIntention,
    ResourceVector,
    canonical_digest,
)
from structural_vision.contracts.canonical import thaw_json
from structural_vision.data_ground import MAX_WINDOW
from structural_vision.realization import RealizerVerificationError


def build_fixture(
    policy=EXACT_RATIONAL_ACCUMULATION,
    *,
    input_values=(1.5, -2.0),
    weight_values=(1.0, 2.0, 3.0, 4.0),
    bias_values=(0.5, -1.0),
):
    input_features = len(input_values)
    output_features = len(weight_values) // input_features
    assert output_features * input_features == len(weight_values)
    assert bias_values is None or len(bias_values) == output_features

    raw_weights = struct.pack(f"<{len(weight_values)}f", *weight_values)
    raw_bias = (
        struct.pack(f"<{len(bias_values)}f", *bias_values)
        if bias_values is not None
        else b""
    )
    header_value = {
        "projection.weight": {
            "dtype": "F32",
            "shape": [output_features, input_features],
            "data_offsets": [0, len(raw_weights)],
        }
    }
    if bias_values is not None:
        header_value["projection.bias"] = {
            "dtype": "F32",
            "shape": [output_features],
            "data_offsets": [len(raw_weights), len(raw_weights) + len(raw_bias)],
        }
    header_json = json.dumps(header_value, separators=(",", ":")).encode("utf-8")
    header_length = ((len(header_json) + 7) // 8) * 8
    padded = header_json + b" " * (header_length - len(header_json))
    prefix = header_length.to_bytes(8, "little") + padded
    data_start = 8 + header_length
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/policy-linear",
        revision="pinned-policy-linear-commit",
        file_path="model.safetensors",
        file_size=data_start + len(raw_weights) + len(raw_bias),
    )
    weight_descriptor = header.tensor("projection.weight")
    weight_ground = header.tensor_range_ground(
        "projection.weight", raw_weights, range_offset=0
    )
    weight_stream = assemble_tensor_windows(
        header, "projection.weight", (weight_ground,)
    )
    bias_stream = None
    bias_descriptor = None
    if bias_values is not None:
        bias_descriptor = header.tensor("projection.bias")
        bias_ground = header.tensor_range_ground(
            "projection.bias", raw_bias, range_offset=0
        )
        bias_stream = assemble_tensor_windows(
            header, "projection.bias", (bias_ground,)
        )

    model_ground = ModelGroundSpec.from_headers(
        model_id="example/policy-linear",
        revision="pinned-policy-linear-commit",
        architecture={"model_type": "dense-policy-fixture", "hidden_size": input_features},
        headers=(header,),
    )

    base_node = NeuralOperatorNode(
        node_id="projection",
        operation="linear",
        semantics_id=POLICY_LINEAR_BASE_SEMANTICS,
        semantics_status="declared",
        inputs=("x", "W", "b") if bias_values is not None else ("x", "W"),
        outputs=("y",),
        attributes={"transpose": False},
    )
    bound_node = bind_accumulation_policy(base_node, policy)
    values = {
        "x": NeuralValueSpec("x", "F32", (input_features,), "input"),
        "W": NeuralValueSpec(
            "W", "F32", (output_features, input_features), "parameter",
            tensor_descriptor_digest=weight_descriptor.digest,
        ),
        "y": NeuralValueSpec(
            "y", "F32", (output_features,), "activation",
            producer_node="projection",
        ),
    }
    if bias_descriptor is not None:
        values["b"] = NeuralValueSpec(
            "b", "F32", (output_features,), "parameter",
            tensor_descriptor_digest=bias_descriptor.digest,
        )
    graph = NeuralGraphSpec(
        model_ground=model_ground,
        values=values,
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
        struct.pack(f"<{input_features}f", *input_values),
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
    request = RealizationRequest(
        operation=POLICY_LINEAR_OPERATION,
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


def realize_fixture(fixture):
    realizer = PolicyLinearRealizer(fixture["plan"])
    verifier = PolicyLinearVerifier(fixture["plan"], realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    return registry.realize(fixture["request"]), realizer, verifier


@pytest.mark.parametrize(
    "policy",
    [
        EXACT_RATIONAL_ACCUMULATION,
        BINARY32_FMA_ACCUMULATION,
        BINARY32_SEPARATE_ACCUMULATION,
        BINARY64_FMA_ACCUMULATION,
        BINARY64_SEPARATE_ACCUMULATION,
    ],
)
def test_policy_linear_executes_graph_bound_policy_over_observed_tensor_streams(policy):
    fixture = build_fixture(policy)
    report, realizer, verifier = realize_fixture(fixture)
    output = bytes.fromhex(report.response.output_payload["values_le_hex"])

    assert struct.unpack("<2f", output) == (-2.0, -4.5)
    assert report.response.output_payload["policy_id"] == policy.policy_id
    assert report.response.output_payload["graph_digest"] == fixture["graph"].digest
    assert report.response.output_payload["weight_stream_digest"] == (
        fixture["weight_stream"].digest
    )
    assert report.response.output_payload["bias_stream_digest"] == (
        fixture["bias_stream"].digest
    )
    assert report.response.output_payload["input_data_digest"] == (
        fixture["input"].digest
    )
    assert report.response.receipt.status is EpistemicStatus.BOUNDED
    assert report.response.receipt.verify()
    assert thaw_json(report.response.receipt.metadata)["runtime_qualification"] == (
        "reference-only"
    )
    assert report.verifier.digest == verifier.spec.digest
    assert report.response.measured_resources.within(
        fixture["request"].intention.budget
    )
    assert realizer.checkpoint()["state"] == "stateless"
    assert verifier.checkpoint()["state"] == "stateless"


def test_f32_fma_and_separate_policy_produce_different_source_bound_outputs():
    input_value = Fraction(1) + Fraction(1, 1 << 23)
    weight_value = Fraction(1) - Fraction(1, 1 << 24)
    exact_result = Fraction(1, 1 << 24) - Fraction(1, 1 << 47)

    fused_fixture = build_fixture(
        BINARY32_FMA_ACCUMULATION,
        input_values=(float(input_value),),
        weight_values=(float(weight_value),),
        bias_values=(-1.0,),
    )
    separate_fixture = build_fixture(
        BINARY32_SEPARATE_ACCUMULATION,
        input_values=(float(input_value),),
        weight_values=(float(weight_value),),
        bias_values=(-1.0,),
    )
    fused_report, _, _ = realize_fixture(fused_fixture)
    separate_report, _, _ = realize_fixture(separate_fixture)

    fused_bytes = bytes.fromhex(fused_report.response.output_payload["values_le_hex"])
    separate_bytes = bytes.fromhex(separate_report.response.output_payload["values_le_hex"])
    assert fused_bytes == fraction_to_binary_bits(
        exact_result, IEEE_BINARY32
    ).to_bytes(4, "little")
    assert separate_bytes == b"\x00\x00\x00\x00"
    assert fused_bytes != separate_bytes


def test_policy_linear_without_bias_is_supported():
    fixture = build_fixture(
        BINARY32_FMA_ACCUMULATION,
        bias_values=None,
    )
    report, _, _ = realize_fixture(fixture)
    assert struct.unpack(
        "<2f", bytes.fromhex(report.response.output_payload["values_le_hex"])
    ) == (-2.5, -3.5)


def test_policy_linear_plan_refuses_unbound_or_wrong_base_semantics():
    fixture = build_fixture()
    graph = fixture["graph"]
    original = graph.nodes[0]
    unbound = NeuralOperatorNode(
        node_id=original.node_id,
        operation=original.operation,
        semantics_id=POLICY_LINEAR_BASE_SEMANTICS,
        semantics_status="declared",
        inputs=original.inputs,
        outputs=original.outputs,
        attributes={"transpose": False},
    )
    unbound_graph = NeuralGraphSpec(
        model_ground=graph.model_ground,
        values=graph.values,
        nodes=(unbound,),
        graph_inputs=graph.graph_inputs,
        graph_outputs=graph.graph_outputs,
    )
    with pytest.raises(PolicyLinearRefused, match="verified accumulation binding"):
        PolicyLinearPlan(
            unbound_graph,
            "projection",
            fixture["weight_stream"],
            fixture["bias_stream"],
        )


def test_policy_linear_plan_refuses_a_bound_policy_for_another_operator_semantics():
    fixture = build_fixture()
    graph = fixture["graph"]
    original = graph.nodes[0]
    other_base = "structural-vision.operator.linear.other-row-law.v1"
    other = bind_accumulation_policy(
        NeuralOperatorNode(
            node_id=original.node_id,
            operation="linear",
            semantics_id=other_base,
            semantics_status="declared",
            inputs=original.inputs,
            outputs=original.outputs,
            attributes={"transpose": False},
        ),
        BINARY32_FMA_ACCUMULATION,
    )
    other_graph = NeuralGraphSpec(
        model_ground=graph.model_ground,
        values=graph.values,
        nodes=(other,),
        graph_inputs=graph.graph_inputs,
        graph_outputs=graph.graph_outputs,
    )
    with pytest.raises(PolicyLinearRefused, match="base semantics"):
        PolicyLinearPlan(
            other_graph,
            "projection",
            fixture["weight_stream"],
            fixture["bias_stream"],
        )


def test_policy_linear_plan_rejects_rows_larger_than_one_window():
    input_features = MAX_WINDOW // 4 + 1
    raw_weights = b"\x00" * (input_features * 4)
    header_value = {
        "projection.weight": {
            "dtype": "F32",
            "shape": [1, input_features],
            "data_offsets": [0, len(raw_weights)],
        }
    }
    header_json = json.dumps(header_value, separators=(",", ":")).encode()
    header_length = ((len(header_json) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + header_json + b" " * (
        header_length - len(header_json)
    )
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/oversized-policy-linear",
        revision="r1",
        file_path="model.safetensors",
        file_size=8 + header_length + len(raw_weights),
    )
    windows = (
        header.tensor_range_ground(
            "projection.weight", raw_weights[:MAX_WINDOW], range_offset=0
        ),
        header.tensor_range_ground(
            "projection.weight",
            raw_weights[MAX_WINDOW:],
            range_offset=MAX_WINDOW,
        ),
    )
    stream = assemble_tensor_windows(header, "projection.weight", windows)
    descriptor = header.tensor("projection.weight")
    model_ground = ModelGroundSpec.from_headers(
        model_id="example/oversized-policy-linear",
        revision="r1",
        architecture={"model_type": "dense"},
        headers=(header,),
    )
    base_node = NeuralOperatorNode(
        node_id="projection",
        operation="linear",
        semantics_id=POLICY_LINEAR_BASE_SEMANTICS,
        semantics_status="declared",
        inputs=("x", "W"),
        outputs=("y",),
        attributes={"transpose": False},
    )
    node = bind_accumulation_policy(base_node, BINARY32_FMA_ACCUMULATION)
    graph = NeuralGraphSpec(
        model_ground=model_ground,
        values={
            "x": NeuralValueSpec("x", "F32", (input_features,), "input"),
            "W": NeuralValueSpec(
                "W", "F32", (1, input_features), "parameter",
                tensor_descriptor_digest=descriptor.digest,
            ),
            "y": NeuralValueSpec(
                "y", "F32", (1,), "activation", producer_node="projection"
            ),
        },
        nodes=(node,),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    with pytest.raises(PolicyLinearRefused, match="row reads are bounded"):
        PolicyLinearPlan(graph, "projection", stream)


def test_policy_linear_plan_and_intention_bind_exact_weight_stream_contents():
    fixture = build_fixture()
    changed_bytes = struct.pack("<4f", 10.0, 20.0, 30.0, 40.0)
    changed_window = fixture["header"].tensor_range_ground(
        "projection.weight", changed_bytes, range_offset=0
    )
    changed_stream = assemble_tensor_windows(
        fixture["header"], "projection.weight", (changed_window,)
    )
    changed_plan = PolicyLinearPlan(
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


class SelfConsistentWrongPolicyLinearRealizer(PolicyLinearRealizer):
    def execute(self, request):
        valid = super().execute(request)
        payload = thaw_json(valid.output_payload)
        wrong = struct.pack("<2f", 123.0, -456.0)
        payload["values_le_hex"] = wrong.hex()
        payload["values_sha256"] = hashlib.sha256(wrong).hexdigest()
        digest = canonical_digest(valid.output_digest_domain, payload)
        receipt = replace(valid.receipt, output_digest=digest, receipt_digest="")
        return replace(
            valid,
            output_payload=payload,
            output_digest=digest,
            receipt=receipt,
        )


def test_policy_linear_verifier_rejects_self_consistent_wrong_output():
    fixture = build_fixture(BINARY32_FMA_ACCUMULATION)
    plan = fixture["plan"]
    realizer = SelfConsistentWrongPolicyLinearRealizer(plan)
    verifier = PolicyLinearVerifier(plan, realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    with pytest.raises(RealizerVerificationError, match="rejected"):
        registry.realize(fixture["request"])


def test_policy_linear_verifier_rejects_policy_and_node_digest_substitution():
    fixture = build_fixture(BINARY32_FMA_ACCUMULATION)
    report, _, verifier = realize_fixture(fixture)
    payload = thaw_json(report.response.output_payload)
    payload["policy_id"] = BINARY32_SEPARATE_ACCUMULATION.policy_id
    digest = canonical_digest(report.response.output_digest_domain, payload)
    receipt = replace(report.response.receipt, output_digest=digest, receipt_digest="")
    tampered = replace(
        report.response,
        output_payload=payload,
        output_digest=digest,
        receipt=receipt,
    )
    assert verifier.verify(fixture["request"], tampered) is False


def test_policy_linear_refuses_non_finite_input_and_checkpoint_substitution():
    fixture = build_fixture(BINARY32_FMA_ACCUMULATION)
    realizer = PolicyLinearRealizer(fixture["plan"])
    bad_input = DataGround.from_bytes(
        struct.pack("<2f", float("nan"), 1.0),
        source_id="example:policy-linear-nan",
        revision="input-r1",
    )
    intention = replace(
        fixture["request"].intention,
        subject=bad_input.source,
    )
    bad_request = RealizationRequest(
        POLICY_LINEAR_OPERATION,
        bad_input,
        intention,
    )
    with pytest.raises(PolicyLinearRefused, match="NaN or infinity"):
        realizer.execute(bad_request)

    snapshot = dict(realizer.checkpoint())
    snapshot["plan_digest"] = "0" * 64
    assert realizer.validate_checkpoint(snapshot) is False
    assert realizer.validate_checkpoint(realizer.checkpoint()) is True


@pytest.fixture(scope="session")
def native_vl_core_library():
    library_path = os.environ.get("VL_CORE_LIBRARY")
    if not library_path:
        pytest.skip("VL_CORE_LIBRARY is only set by the native conformance workflow")
    return library_path


@pytest.mark.parametrize(
    "policy",
    [
        BINARY32_FMA_ACCUMULATION,
        BINARY32_SEPARATE_ACCUMULATION,
        BINARY64_FMA_ACCUMULATION,
        BINARY64_SEPARATE_ACCUMULATION,
    ],
)
def test_vl_core_native_policy_linear_matches_independent_python_verifier(
    native_vl_core_library, policy
):
    fixture = build_fixture(policy)
    native = VLCoreNativePolicyLinearRealizer(
        fixture["plan"], native_vl_core_library
    )
    verifier = PolicyLinearVerifier(fixture["plan"], native)
    registry = RealizerRegistry()
    registry.register(native, verifier=verifier)
    report = registry.realize(fixture["request"])

    reference = PolicyLinearRealizer(fixture["plan"]).execute(fixture["request"])
    assert report.response.output_payload["values_le_hex"] == (
        reference.output_payload["values_le_hex"]
    )
    assert report.response.receipt.verify()
    metadata = thaw_json(report.response.receipt.metadata)
    assert metadata["runtime_qualification"] == "native-scalar-cpu-kernel"
    assert metadata["native_symbol"] == "vl_policy_linear_f32"
    assert metadata["native_abi_version"] == 1
    assert metadata["native_mode"] in {0, 1, 2, 3}
    assert metadata["native_library_sha256"] == native.library_sha256
    assert report.response.realizer.revision.endswith(native.library_sha256)
    assert report.response.realizer.evidence_tier == "native"
    assert report.verifier.realizer_digest == native.spec.digest


@pytest.mark.parametrize(
    "policy",
    [
        BINARY32_FMA_ACCUMULATION,
        BINARY32_SEPARATE_ACCUMULATION,
        BINARY64_FMA_ACCUMULATION,
        BINARY64_SEPARATE_ACCUMULATION,
    ],
)
def test_vl_core_native_policy_linear_matches_seeded_finite_corpus(
    native_vl_core_library, policy
):
    rng = random.Random(0x5EED_2026)
    for case in range(6):
        input_features = 7
        output_features = 3

        def finite_value():
            mantissa = rng.uniform(-1.0, 1.0)
            exponent = rng.randint(-8, 8)
            return mantissa * (2.0 ** exponent)

        input_values = tuple(finite_value() for _ in range(input_features))
        weight_values = tuple(
            finite_value() for _ in range(input_features * output_features)
        )
        bias_values = tuple(finite_value() for _ in range(output_features))
        fixture = build_fixture(
            policy,
            input_values=input_values,
            weight_values=weight_values,
            bias_values=bias_values,
        )
        native = VLCoreNativePolicyLinearRealizer(
            fixture["plan"], native_vl_core_library
        )
        verifier = PolicyLinearVerifier(fixture["plan"], native)
        registry = RealizerRegistry()
        registry.register(native, verifier=verifier)
        report = registry.realize(fixture["request"])
        reference = PolicyLinearRealizer(fixture["plan"]).execute(
            fixture["request"]
        )

        assert report.response.output_payload["values_le_hex"] == (
            reference.output_payload["values_le_hex"]
        ), f"policy={policy.policy_id}, case={case}"
        assert report.response.receipt.verify()


def test_vl_core_native_policy_linear_preserves_fma_vs_separate_divergence(
    native_vl_core_library,
):
    input_value = Fraction(1) + Fraction(1, 1 << 23)
    weight_value = Fraction(1) - Fraction(1, 1 << 24)
    fixtures = {
        BINARY32_FMA_ACCUMULATION: build_fixture(
            BINARY32_FMA_ACCUMULATION,
            input_values=(float(input_value),),
            weight_values=(float(weight_value),),
            bias_values=(-1.0,),
        ),
        BINARY32_SEPARATE_ACCUMULATION: build_fixture(
            BINARY32_SEPARATE_ACCUMULATION,
            input_values=(float(input_value),),
            weight_values=(float(weight_value),),
            bias_values=(-1.0,),
        ),
    }
    outputs = {}
    for policy, fixture in fixtures.items():
        native = VLCoreNativePolicyLinearRealizer(
            fixture["plan"], native_vl_core_library
        )
        verifier = PolicyLinearVerifier(fixture["plan"], native)
        registry = RealizerRegistry()
        registry.register(native, verifier=verifier)
        report = registry.realize(fixture["request"])
        outputs[policy] = bytes.fromhex(
            report.response.output_payload["values_le_hex"]
        )
    assert outputs[BINARY32_FMA_ACCUMULATION] != outputs[
        BINARY32_SEPARATE_ACCUMULATION
    ]
    assert outputs[BINARY32_SEPARATE_ACCUMULATION] == b"\x00" * 4


def test_vl_core_native_policy_verifier_rejects_library_identity_substitution(
    native_vl_core_library,
):
    fixture = build_fixture(BINARY32_FMA_ACCUMULATION)
    native = VLCoreNativePolicyLinearRealizer(
        fixture["plan"], native_vl_core_library
    )
    verifier = PolicyLinearVerifier(fixture["plan"], native)
    valid = native.execute(fixture["request"])
    payload = thaw_json(valid.receipt.metadata)
    payload["native_library_sha256"] = "0" * 64
    receipt = replace(valid.receipt, metadata=payload, receipt_digest="")
    tampered = replace(valid, receipt=receipt)
    assert verifier.verify(fixture["request"], tampered) is False


def test_vl_core_native_policy_linear_refuses_exact_rational_mode(
    native_vl_core_library,
):
    fixture = build_fixture(EXACT_RATIONAL_ACCUMULATION)
    with pytest.raises(VLCoreUnavailable, match="exact-rational mode remains reference-only"):
        VLCoreNativePolicyLinearRealizer(
            fixture["plan"], native_vl_core_library
        )


def test_vl_core_native_policy_linear_checkpoint_binds_binary_and_plan(
    native_vl_core_library,
):
    fixture = build_fixture(BINARY64_FMA_ACCUMULATION)
    native = VLCoreNativePolicyLinearRealizer(
        fixture["plan"], native_vl_core_library
    )
    checkpoint = native.checkpoint()
    assert native.validate_checkpoint(checkpoint)
    altered = dict(checkpoint)
    altered["library_sha256"] = "0" * 64
    assert not native.validate_checkpoint(altered)
