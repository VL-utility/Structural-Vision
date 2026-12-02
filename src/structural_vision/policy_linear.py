"""Source-bound F32 linear reference execution under graph-bound accumulation policies.

This module executes declared numerical policies over observed, bounded tensor
streams. It is a local semantic reference implementation; it does not claim
framework, accelerator, or hardware-kernel conformance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import time
from typing import Any, Mapping

from .accumulation import (
    AccumulationPolicy,
    AccumulationRefused,
    BINARY32_FMA_ACCUMULATION,
    BINARY32_SEPARATE_ACCUMULATION,
    BINARY64_FMA_ACCUMULATION,
    BINARY64_SEPARATE_ACCUMULATION,
    accumulate_dot_products,
    verify_accumulation_policy_binding,
)
from .binary_float import (
    IEEE_BINARY32,
    BinaryFloatCodecRefused,
    BinaryFloatFormat,
    binary_bytes_to_fractions,
    fraction_to_binary_bytes,
)
from .contracts import (
    ContractError,
    EpistemicStatus,
    ObservationReceipt,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    canonical_digest,
)
from .contracts.canonical import thaw_json
from .data_ground import DataGround, MAX_WINDOW
from .neural_graph import NeuralGraphSpec
from .realization import (
    RealizationRequest,
    RealizationResponse,
    VerifierSpec,
)
from .tensor_stream import TensorStreamRefused, TensorWindowStream


POLICY_LINEAR_OPERATION = "neural.linear.policy-f32.v1"
POLICY_LINEAR_BASE_SEMANTICS = "structural-vision.operator.linear.row-major-f32.v1"
POLICY_LINEAR_OUTPUT_DOMAIN = "structural-vision.policy-linear-output.v1"
POLICY_LINEAR_OUTPUT_SCHEMA = "structural-vision.policy-linear-output.v1"
POLICY_LINEAR_OBSERVATION_SCHEMA = "structural-vision.policy-linear-observation.v1"
POLICY_LINEAR_PLAN_SCHEMA = "structural-vision.policy-linear-plan.v1"


class PolicyLinearRefused(ValueError):
    """The source-bound graph or operands violate policy-linear semantics."""


class PolicyLinearRealizationError(RuntimeError):
    """The policy-linear reference executor could not produce a finite output."""


def _decode_f32_fractions(raw: bytes) -> tuple[Fraction, ...]:
    try:
        return binary_bytes_to_fractions(
            raw, IEEE_BINARY32, error_type=PolicyLinearRefused
        )
    except BinaryFloatCodecRefused as exc:
        raise PolicyLinearRefused(str(exc)) from exc


def _round_to_format(value: Fraction, format: BinaryFloatFormat) -> Fraction:
    """Independent verifier primitive: round one exact value and decode its word."""
    try:
        payload = fraction_to_binary_bytes(value, format)
        return binary_bytes_to_fractions(payload, format)[0]
    except BinaryFloatCodecRefused as exc:
        raise PolicyLinearRefused(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class PolicyLinearPlan:
    """One bound linear graph node plus its complete observed parameter streams."""

    graph: NeuralGraphSpec
    node_id: str
    weight_stream: TensorWindowStream
    bias_stream: TensorWindowStream | None = None
    policy: AccumulationPolicy = field(init=False, repr=False, compare=True)

    def __post_init__(self) -> None:
        if not isinstance(self.graph, NeuralGraphSpec):
            raise ContractError("graph must be a NeuralGraphSpec")
        if type(self.node_id) is not str or not self.node_id.strip():
            raise ContractError("node_id must be a non-empty string")
        if not isinstance(self.weight_stream, TensorWindowStream):
            raise ContractError("weight_stream must be a TensorWindowStream")
        if self.bias_stream is not None and not isinstance(
            self.bias_stream, TensorWindowStream
        ):
            raise ContractError("bias_stream must be a TensorWindowStream or None")

        matches = [node for node in self.graph.nodes if node.node_id == self.node_id]
        if len(matches) != 1:
            raise PolicyLinearRefused("selected policy-linear node is absent or ambiguous")
        node = matches[0]
        if (
            node.operation != "linear"
            or node.semantics_status != "declared"
            or len(node.outputs) != 1
            or len(node.inputs) not in {2, 3}
        ):
            raise PolicyLinearRefused("node is outside the declared policy-linear structure")

        try:
            policy = verify_accumulation_policy_binding(node)
        except (AccumulationRefused, TypeError) as exc:
            raise PolicyLinearRefused(
                "policy-linear node must carry a verified accumulation binding"
            ) from exc

        attributes = thaw_json(node.attributes)
        binding = attributes.pop("accumulation_binding", None)
        if (
            not isinstance(binding, dict)
            or binding.get("operator_semantics_id") != POLICY_LINEAR_BASE_SEMANTICS
            or node.semantics_id
            != f"{POLICY_LINEAR_BASE_SEMANTICS}.accumulation.{binding.get('digest')}"
            or attributes != {"transpose": False}
        ):
            raise PolicyLinearRefused(
                "node must bind the row-major F32 policy-linear base semantics"
            )

        input_id, weight_id = node.inputs[:2]
        bias_id = node.inputs[2] if len(node.inputs) == 3 else None
        if (bias_id is None) != (self.bias_stream is None):
            raise PolicyLinearRefused(
                "bias input and bias tensor stream must be declared together"
            )

        input_value = self.graph.values[input_id]
        weight_value = self.graph.values[weight_id]
        output_value = self.graph.values[node.outputs[0]]
        descriptor = self.weight_stream.descriptor
        if (
            input_value.role != "input"
            or input_value.dtype != "F32"
            or len(input_value.shape) != 1
            or input_id not in self.graph.graph_inputs
        ):
            raise PolicyLinearRefused(
                "policy-linear input must be a rank-1 F32 graph input"
            )
        if (
            weight_value.role != "parameter"
            or weight_value.dtype != "F32"
            or weight_value.tensor_descriptor_digest != descriptor.digest
            or descriptor.dtype != "F32"
            or len(descriptor.shape) != 2
        ):
            raise PolicyLinearRefused(
                "weight parameter must bind to a rank-2 F32 tensor stream"
            )
        if (
            output_value.role != "activation"
            or output_value.dtype != "F32"
            or len(output_value.shape) != 1
            or output_value.producer_node != node.node_id
            or node.outputs[0] not in self.graph.graph_outputs
        ):
            raise PolicyLinearRefused(
                "policy-linear output must be a rank-1 F32 graph output"
            )

        output_features, input_features = descriptor.shape
        if input_value.shape != (input_features,) or output_value.shape != (
            output_features,
        ):
            raise PolicyLinearRefused(
                "graph input/output shapes differ from the weight tensor shape"
            )
        if self.weight_stream.header.model_file.digest not in {
            item.digest for item in self.graph.model_ground.files
        }:
            raise PolicyLinearRefused("weight stream is outside the graph ModelGround files")
        if descriptor.digest not in {
            item.digest for item in self.graph.model_ground.tensors
        }:
            raise PolicyLinearRefused(
                "weight descriptor is outside the graph ModelGround tensor directory"
            )

        row_bytes = input_features * 4
        output_bytes = output_features * 4
        if row_bytes > MAX_WINDOW:
            raise PolicyLinearRefused(
                "F32 policy-linear row reads are bounded to one DataGround window"
            )
        if output_bytes > MAX_WINDOW:
            raise PolicyLinearRefused(
                "F32 policy-linear output vector is bounded to one DataGround window"
            )

        if bias_id is not None and self.bias_stream is not None:
            bias_value = self.graph.values[bias_id]
            bias_descriptor = self.bias_stream.descriptor
            if (
                bias_value.role != "parameter"
                or bias_value.dtype != "F32"
                or bias_value.tensor_descriptor_digest != bias_descriptor.digest
                or bias_descriptor.dtype != "F32"
                or bias_descriptor.shape != (output_features,)
                or self.bias_stream.byte_length > MAX_WINDOW
            ):
                raise PolicyLinearRefused(
                    "bias parameter must bind to an F32 vector matching output features"
                )
            if self.bias_stream.header.model_file.digest not in {
                item.digest for item in self.graph.model_ground.files
            }:
                raise PolicyLinearRefused(
                    "bias stream is outside the graph ModelGround files"
                )
            if bias_descriptor.digest not in {
                item.digest for item in self.graph.model_ground.tensors
            }:
                raise PolicyLinearRefused(
                    "bias descriptor is outside the graph ModelGround tensor directory"
                )

        object.__setattr__(self, "policy", policy)

    @property
    def node(self):
        return next(node for node in self.graph.nodes if node.node_id == self.node_id)

    @property
    def input_value_id(self) -> str:
        return self.node.inputs[0]

    @property
    def weight_value_id(self) -> str:
        return self.node.inputs[1]

    @property
    def bias_value_id(self) -> str | None:
        return self.node.inputs[2] if len(self.node.inputs) == 3 else None

    @property
    def output_value_id(self) -> str:
        return self.node.outputs[0]

    @property
    def input_features(self) -> int:
        return self.graph.values[self.input_value_id].shape[0]

    @property
    def output_features(self) -> int:
        return self.graph.values[self.output_value_id].shape[0]

    @property
    def parameter_bytes(self) -> int:
        return self.weight_stream.byte_length + (
            self.bias_stream.byte_length if self.bias_stream is not None else 0
        )

    @property
    def digest(self) -> str:
        return canonical_digest(
            POLICY_LINEAR_PLAN_SCHEMA,
            {
                "graph_digest": self.graph.digest,
                "node_id": self.node_id,
                "node_digest": self.node.digest,
                "policy_id": self.policy.policy_id,
                "weight_stream_digest": self.weight_stream.digest,
                "bias_stream_digest": (
                    self.bias_stream.digest if self.bias_stream is not None else None
                ),
                "output_dtype": "F32",
                "output_rounding": "binary32-rne-on-final-accumulator-value",
            },
        )

    def observation(self) -> dict[str, Any]:
        return {
            "schema": POLICY_LINEAR_OBSERVATION_SCHEMA,
            "node_id": self.node_id,
            "node_digest": self.node.digest,
            "node_semantics_id": self.node.semantics_id,
            "graph_digest": self.graph.digest,
            "plan_digest": self.digest,
            "policy_id": self.policy.policy_id,
            "weight_stream_digest": self.weight_stream.digest,
            "bias_stream_digest": (
                self.bias_stream.digest if self.bias_stream is not None else None
            ),
            "input_value_id": self.input_value_id,
            "weight_value_id": self.weight_value_id,
            "bias_value_id": self.bias_value_id,
            "output_value_id": self.output_value_id,
            "input_shape": [self.input_features],
            "output_shape": [self.output_features],
            "input_dtype": "F32",
            "parameter_dtype": "F32",
            "output_dtype": "F32",
            "feature_order": "node-input-order",
            "output_rounding": "binary32-rne-on-final-accumulator-value",
        }

    def supports(self, request: RealizationRequest) -> bool:
        if request.operation != POLICY_LINEAR_OPERATION:
            return False
        intention = request.intention
        if (
            intention.ground.digest != self.graph.model_ground.ref.digest
            or intention.subject.digest != request.data_ground.source.digest
            or intention.task != POLICY_LINEAR_OPERATION
            or intention.coordinate_domain != "tensor-vector.f32.v1"
            or intention.projection != (self.output_value_id,)
            or intention.action_alphabet
            or intention.horizon is not None
            or thaw_json(intention.observation) != self.observation()
        ):
            return False
        return len(request.data_ground.data) == self.input_features * 4

    def representation(self, request: RealizationRequest) -> RepresentationRef:
        return RepresentationRef.from_payload(
            "structural-vision.policy-linear-operands",
            "1",
            {
                "graph_digest": self.graph.digest,
                "plan_digest": self.digest,
                "node_digest": self.node.digest,
                "policy_id": self.policy.policy_id,
                "input_source": request.data_ground.source.to_dict(),
                "input_data_digest": request.data_ground.digest,
                "weight_stream_digest": self.weight_stream.digest,
                "bias_stream_digest": (
                    self.bias_stream.digest if self.bias_stream is not None else None
                ),
            },
        )

    def estimate(self, request: RealizationRequest) -> ResourceVector:
        input_bytes = len(request.data_ground.data)
        row_bytes = self.input_features * 4
        output_bytes = self.output_features * 4
        bias_bytes = self.bias_stream.byte_length if self.bias_stream is not None else 0
        compute_ops = self.output_features * self.input_features * 2
        if self.bias_stream is not None:
            compute_ops += self.output_features
        return ResourceVector(
            latency_ns=max(1, compute_ops) * 500,
            compute_ops=compute_ops,
            memory_bytes=input_bytes + row_bytes + bias_bytes + output_bytes,
            bytes_read=input_bytes + self.parameter_bytes,
            verification_ops=compute_ops,
        )


class PolicyLinearRealizer:
    """Python reference executor for a graph-bound ordered accumulation policy."""

    def __init__(self, plan: PolicyLinearPlan) -> None:
        if not isinstance(plan, PolicyLinearPlan):
            raise ContractError("plan must be a PolicyLinearPlan")
        self.plan = plan
        self._spec = RealizerSpec(
            "structural-vision.python-policy-linear-reference",
            "1",
            (POLICY_LINEAR_OPERATION,),
            numerical_semantics=plan.policy.policy_id,
            evidence_tier="local",
        )

    @property
    def spec(self) -> RealizerSpec:
        return self._spec

    def supports(self, request: RealizationRequest) -> bool:
        return self.plan.supports(request)

    def estimate(self, request: RealizationRequest) -> ResourceVector:
        return self.plan.estimate(request)

    def execute(self, request: RealizationRequest) -> RealizationResponse:
        if not self.supports(request):
            raise PolicyLinearRealizationError(
                "request is outside the source-bound policy-linear plan"
            )
        started = time.perf_counter_ns()
        input_values = _decode_f32_fractions(request.data_ground.data)
        bias_values = (
            _decode_f32_fractions(
                self.plan.bias_stream.to_bytes(max_bytes=MAX_WINDOW)
            )
            if self.plan.bias_stream is not None
            else ()
        )
        output_bytes = bytearray()
        row_bytes = self.plan.input_features * 4
        for row in range(self.plan.output_features):
            weight_values = _decode_f32_fractions(
                self.plan.weight_stream.read_range(row * row_bytes, row_bytes)
            )
            terms = (
                (input_values[column], weight_values[column])
                for column in range(self.plan.input_features)
            )
            bias = bias_values[row] if bias_values else Fraction(0)
            try:
                accumulator = accumulate_dot_products(
                    terms, self.plan.policy, bias=bias
                )
                output_bytes.extend(
                    fraction_to_binary_bytes(
                        accumulator,
                        IEEE_BINARY32,
                        error_type=PolicyLinearRefused,
                    )
                )
            except (AccumulationRefused, BinaryFloatCodecRefused, PolicyLinearRefused) as exc:
                raise PolicyLinearRealizationError(str(exc)) from exc

        final_bytes = bytes(output_bytes)
        output_payload = _make_output_payload(self.plan, request, final_bytes)
        output_digest = canonical_digest(POLICY_LINEAR_OUTPUT_DOMAIN, output_payload)
        elapsed = time.perf_counter_ns() - started
        estimate = self.plan.estimate(request)
        resources = ResourceVector(
            latency_ns=elapsed,
            compute_ops=estimate.compute_ops,
            memory_bytes=estimate.memory_bytes,
            bytes_read=estimate.bytes_read,
            verification_ops=0,
        )
        representation = self.plan.representation(request)
        receipt = ObservationReceipt(
            source=request.data_ground.source,
            representation=representation,
            ground=self.plan.graph.model_ground.ref,
            intention=request.intention,
            realizer=self.spec,
            status=EpistemicStatus.BOUNDED,
            output_digest=output_digest,
            evidence_scope="complete-observed-input-and-parameter-window-coverage",
            resources=resources,
            metadata={
                "numerical_semantics": self.plan.policy.policy_id,
                "node_semantics_id": self.plan.node.semantics_id,
                "accumulation_policy_id": self.plan.policy.policy_id,
                "feature_order": "node-input-order",
                "output_rounding": "binary32-rne-on-final-accumulator-value",
                "independent_verification": "required",
                "runtime_qualification": "reference-only",
                "parameter_scope": "observed-range",
                "memory_estimate_scope": "bounded-input-one-weight-row-bias-and-output",
            },
        )
        return RealizationResponse(
            request_digest=request.digest,
            realizer=self.spec,
            output_payload=output_payload,
            output_digest_domain=POLICY_LINEAR_OUTPUT_DOMAIN,
            output_digest=output_digest,
            measured_resources=resources,
            receipt=receipt,
        )

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "schema": "structural-vision.policy-linear-realizer-checkpoint.v1",
            "realizer_digest": self.spec.digest,
            "plan_digest": self.plan.digest,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            set(snapshot) == {"schema", "realizer_digest", "plan_digest", "state"}
            and snapshot.get("schema")
            == "structural-vision.policy-linear-realizer-checkpoint.v1"
            and snapshot.get("realizer_digest") == self.spec.digest
            and snapshot.get("plan_digest") == self.plan.digest
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise PolicyLinearRealizationError(
                "policy-linear realizer checkpoint identity mismatch"
            )


class PolicyLinearVerifier:
    """Separate exact reference verifier with its own ordered transition loop."""

    def __init__(self, plan: PolicyLinearPlan, realizer: PolicyLinearRealizer) -> None:
        if not isinstance(plan, PolicyLinearPlan) or not isinstance(
            realizer, PolicyLinearRealizer
        ):
            raise ContractError(
                "verifier requires a PolicyLinearPlan and PolicyLinearRealizer"
            )
        if realizer.plan.digest != plan.digest:
            raise ContractError("verifier plan must match the realizer plan")
        self.plan = plan
        self._realizer_spec = realizer.spec
        self._realizer_library_sha256 = getattr(realizer, "library_sha256", None)
        self._realizer_native_mode = getattr(realizer, "_mode", None)
        self._realizer_native_abi = getattr(realizer, "_native_abi", None)
        self._spec = VerifierSpec(
            verifier_id="structural-vision.python-policy-linear-independent-verifier",
            revision="1",
            realizer_digest=realizer.spec.digest,
            capabilities=(POLICY_LINEAR_OPERATION,),
        )

    @property
    def spec(self) -> VerifierSpec:
        return self._spec

    def supports(self, realizer: RealizerSpec, request: RealizationRequest) -> bool:
        return (
            realizer.digest == self._realizer_spec.digest
            and request.operation in self.spec.capabilities
            and self.plan.supports(request)
        )

    def verify(self, request: RealizationRequest, response: RealizationResponse) -> bool:
        if not self.supports(response.realizer, request):
            return False
        if response.request_digest != request.digest or not response.verify():
            return False
        try:
            input_values = _decode_f32_fractions(request.data_ground.data)
            bias_values = (
                _decode_f32_fractions(
                    self.plan.bias_stream.to_bytes(max_bytes=MAX_WINDOW)
                )
                if self.plan.bias_stream is not None
                else ()
            )
            expected_bytes = bytearray()
            format = self.plan.policy.accumulator_format
            row_bytes = self.plan.input_features * 4
            for row in range(self.plan.output_features):
                weights = _decode_f32_fractions(
                    self.plan.weight_stream.read_range(row * row_bytes, row_bytes)
                )
                accumulator = Fraction(0)
                bias = bias_values[row] if bias_values else Fraction(0)
                if format is None:
                    accumulator = bias
                else:
                    accumulator = _round_to_format(bias, format)
                for column in range(self.plan.input_features):
                    product = input_values[column] * weights[column]
                    if format is None:
                        accumulator += product
                    elif self.plan.policy.product_mode == "fused":
                        accumulator = _round_to_format(accumulator + product, format)
                    else:
                        rounded_product = _round_to_format(product, format)
                        accumulator = _round_to_format(
                            accumulator + rounded_product, format
                        )
                expected_bytes.extend(
                    fraction_to_binary_bytes(
                        accumulator,
                        IEEE_BINARY32,
                        error_type=PolicyLinearRefused,
                    )
                )

            final_bytes = bytes(expected_bytes)
            expected_payload = _make_output_payload(
                self.plan, request, final_bytes
            )
            if thaw_json(response.output_payload) != expected_payload:
                return False
            expected_digest = canonical_digest(
                POLICY_LINEAR_OUTPUT_DOMAIN, expected_payload
            )
            if response.output_digest != expected_digest:
                return False
            if response.receipt.representation.digest != (
                self.plan.representation(request).digest
            ):
                return False
            if response.receipt.status is not EpistemicStatus.BOUNDED:
                return False
            if response.receipt.ground.digest != (
                self.plan.graph.model_ground.ref.digest
            ):
                return False
            if response.receipt.source.digest != request.data_ground.source.digest:
                return False
            if response.receipt.intention.digest != request.intention.digest:
                return False
            if response.receipt.realizer.digest != response.realizer.digest:
                return False
            if response.receipt.output_digest != expected_digest:
                return False
            if response.receipt.evidence_scope != (
                "complete-observed-input-and-parameter-window-coverage"
            ):
                return False
            metadata = thaw_json(response.receipt.metadata)
            if metadata.get("node_semantics_id") != self.plan.node.semantics_id:
                return False
            if metadata.get("accumulation_policy_id") != self.plan.policy.policy_id:
                return False
            qualification = metadata.get("runtime_qualification")
            if qualification == "reference-only":
                if response.realizer.evidence_tier != "local":
                    return False
            elif qualification == "native-scalar-cpu-kernel":
                expected_modes = {
                    BINARY32_FMA_ACCUMULATION.policy_id: 0,
                    BINARY32_SEPARATE_ACCUMULATION.policy_id: 1,
                    BINARY64_FMA_ACCUMULATION.policy_id: 2,
                    BINARY64_SEPARATE_ACCUMULATION.policy_id: 3,
                }
                library_digest = metadata.get("native_library_sha256")
                expected_mode = expected_modes.get(self.plan.policy.policy_id)
                if (
                    response.realizer.evidence_tier != "native"
                    or response.realizer.realizer_id
                    != "the-virtual-layer.vl-core.policy-linear-f32-native"
                    or library_digest != self._realizer_library_sha256
                    or metadata.get("native_mode") != self._realizer_native_mode
                    or metadata.get("native_abi_version") != self._realizer_native_abi
                    or type(library_digest) is not str
                    or len(library_digest) != 64
                    or any(ch not in "0123456789abcdef" for ch in library_digest)
                    or metadata.get("native_symbol") != "vl_policy_linear_f32"
                    or metadata.get("native_abi_version") != 1
                    or metadata.get("native_mode") != expected_mode
                    or not response.realizer.revision.endswith(library_digest[:16])
                ):
                    return False
            else:
                return False
            return response.receipt.verify()
        except (
            PolicyLinearRefused,
            PolicyLinearRealizationError,
            AccumulationRefused,
            BinaryFloatCodecRefused,
            TensorStreamRefused,
            OverflowError,
            ValueError,
        ):
            return False

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "schema": "structural-vision.policy-linear-verifier-checkpoint.v1",
            "verifier_digest": self.spec.digest,
            "plan_digest": self.plan.digest,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            set(snapshot) == {"schema", "verifier_digest", "plan_digest", "state"}
            and snapshot.get("schema")
            == "structural-vision.policy-linear-verifier-checkpoint.v1"
            and snapshot.get("verifier_digest") == self.spec.digest
            and snapshot.get("plan_digest") == self.plan.digest
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise PolicyLinearRefused(
                "policy-linear verifier checkpoint identity mismatch"
            )


def _make_output_payload(
    plan: PolicyLinearPlan,
    request: RealizationRequest,
    output_bytes: bytes,
) -> dict[str, Any]:
    return {
        "schema": POLICY_LINEAR_OUTPUT_SCHEMA,
        "operation": POLICY_LINEAR_OPERATION,
        "node_id": plan.node_id,
        "node_semantics_id": plan.node.semantics_id,
        "node_digest": plan.node.digest,
        "graph_digest": plan.graph.digest,
        "plan_digest": plan.digest,
        "policy_id": plan.policy.policy_id,
        "input_source_digest": request.data_ground.source.digest,
        "input_data_digest": request.data_ground.digest,
        "weight_stream_digest": plan.weight_stream.digest,
        "bias_stream_digest": (
            plan.bias_stream.digest if plan.bias_stream is not None else None
        ),
        "output_value_id": plan.output_value_id,
        "dtype": "F32",
        "shape": [plan.output_features],
        "values_le_hex": output_bytes.hex(),
        "values_sha256": hashlib.sha256(output_bytes).hexdigest(),
    }


__all__ = [
    "POLICY_LINEAR_BASE_SEMANTICS",
    "POLICY_LINEAR_OBSERVATION_SCHEMA",
    "POLICY_LINEAR_OPERATION",
    "POLICY_LINEAR_OUTPUT_DOMAIN",
    "POLICY_LINEAR_OUTPUT_SCHEMA",
    "POLICY_LINEAR_PLAN_SCHEMA",
    "PolicyLinearPlan",
    "PolicyLinearRealizationError",
    "PolicyLinearRealizer",
    "PolicyLinearRefused",
    "PolicyLinearVerifier",
]
