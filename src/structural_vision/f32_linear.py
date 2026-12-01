"""A narrow F32 linear operator with independent exact-rational verification."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import struct
import time
from typing import Any, Mapping

from .contracts import (
    ContractError,
    EpistemicStatus,
    ObservationReceipt,
    ObserverIntention,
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


F32_LINEAR_OPERATION = "neural.linear.f32.v1"
F32_LINEAR_SEMANTICS = "structural-vision.operator.linear.f32.exact-rational-round.v1"
F32_LINEAR_OUTPUT_DOMAIN = "structural-vision.f32-linear-output.v1"
F32_LINEAR_OUTPUT_SCHEMA = "structural-vision.f32-linear-output.v1"
F32_LINEAR_OBSERVATION_SCHEMA = "structural-vision.f32-linear-observation.v1"


class F32LinearRefused(ValueError):
    """The graph, tensor streams, or numerical operands are outside the F32 linear contract."""


class F32LinearRealizationError(RuntimeError):
    """The F32 linear backend could not produce a valid candidate result."""


def _round_ratio_to_even(numerator: int, denominator: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and quotient & 1):
        quotient += 1
    return quotient


def _round_scaled_fraction_to_even(numerator: int, denominator: int, shift: int) -> int:
    if shift >= 0:
        return _round_ratio_to_even(numerator << shift, denominator)
    return _round_ratio_to_even(numerator, denominator << (-shift))


def fraction_to_f32_bits(value: Fraction) -> int:
    """Round an exact rational to IEEE-754 binary32, round-to-nearest ties-to-even.

    Exact zero is canonicalized to positive zero. Overflow is refused rather than
    producing infinity; NaN is impossible because the input is a rational.
    """
    if not isinstance(value, Fraction):
        raise TypeError("value must be a Fraction")
    sign = 0
    if value < 0:
        sign = 1
        value = -value
    sign_bits = sign << 31
    if value == 0:
        return sign_bits

    numerator = value.numerator
    denominator = value.denominator

    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        if numerator < (denominator << exponent):
            exponent -= 1
    elif (numerator << (-exponent)) < denominator:
        exponent -= 1

    if exponent > 127:
        raise F32LinearRefused("exact result overflows finite binary32")

    if exponent >= -126:
        significand = _round_scaled_fraction_to_even(
            numerator, denominator, 23 - exponent
        )
        if significand == (1 << 24):
            significand >>= 1
            exponent += 1
        if exponent > 127:
            raise F32LinearRefused("rounded result overflows finite binary32")
        exponent_bits = exponent + 127
        fraction_bits = significand - (1 << 23)
        if not 0 <= fraction_bits < (1 << 23):
            raise F32LinearRefused("binary32 normal significand is outside its range")
    else:
        significand = _round_scaled_fraction_to_even(numerator, denominator, 149)
        if significand == 0:
            return sign_bits
        if significand >= (1 << 23):
            # Rounding the largest subnormal interval can produce the minimum normal.
            exponent_bits = 1
            fraction_bits = 0
        else:
            exponent_bits = 0
            fraction_bits = significand

    return sign_bits | (exponent_bits << 23) | fraction_bits


def fraction_to_f32_bytes(value: Fraction) -> bytes:
    return struct.pack("<I", fraction_to_f32_bits(value))


def _decode_f32_values(raw: bytes) -> tuple[float, ...]:
    if type(raw) is not bytes or len(raw) % 4:
        raise F32LinearRefused("F32 payload must be immutable bytes with a length divisible by four")
    count = len(raw) // 4
    values = struct.unpack(f"<{count}f", raw) if count else ()
    if any(not math.isfinite(item) for item in values):
        raise F32LinearRefused("F32 payload contains NaN or infinity")
    return tuple(values)


def _decode_f32_fractions(raw: bytes) -> tuple[Fraction, ...]:
    """Independent verifier decoding: preserve each finite binary32 as an exact rational."""
    if type(raw) is not bytes or len(raw) % 4:
        raise F32LinearRefused("F32 payload must be immutable bytes with a length divisible by four")
    count = len(raw) // 4
    result: list[Fraction] = []
    for offset in range(0, count * 4, 4):
        bits = struct.unpack_from("<I", raw, offset)[0]
        sign = -1 if bits >> 31 else 1
        exponent = (bits >> 23) & 0xFF
        fraction = bits & ((1 << 23) - 1)
        if exponent == 0xFF:
            raise F32LinearRefused("F32 payload contains NaN or infinity")
        if exponent == 0:
            significand = fraction
            power = -149
        else:
            significand = (1 << 23) | fraction
            power = exponent - 127 - 23
        numerator = sign * significand
        if power >= 0:
            result.append(Fraction(numerator << power, 1))
        else:
            result.append(Fraction(numerator, 1 << (-power)))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class F32LinearPlan:
    """A graph node plus the complete observed tensor streams it consumes."""

    graph: NeuralGraphSpec
    node_id: str
    weight_stream: TensorWindowStream
    bias_stream: TensorWindowStream | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.graph, NeuralGraphSpec):
            raise ContractError("graph must be a NeuralGraphSpec")
        if type(self.node_id) is not str or not self.node_id.strip():
            raise ContractError("node_id must be a non-empty string")
        if not isinstance(self.weight_stream, TensorWindowStream):
            raise ContractError("weight_stream must be a TensorWindowStream")
        if self.bias_stream is not None and not isinstance(self.bias_stream, TensorWindowStream):
            raise ContractError("bias_stream must be a TensorWindowStream or None")

        node_matches = [node for node in self.graph.nodes if node.node_id == self.node_id]
        if len(node_matches) != 1:
            raise F32LinearRefused("selected F32 linear node is absent or ambiguous")
        node = node_matches[0]
        if (
            node.operation != "linear"
            or node.semantics_id != F32_LINEAR_SEMANTICS
            or node.semantics_status != "declared"
            or len(node.outputs) != 1
            or len(node.inputs) not in {2, 3}
            or thaw_json(node.attributes) != {"transpose": False}
        ):
            raise F32LinearRefused("node is outside the declared F32 linear semantics")

        input_id, weight_id = node.inputs[:2]
        bias_id = node.inputs[2] if len(node.inputs) == 3 else None
        if (bias_id is None) != (self.bias_stream is None):
            raise F32LinearRefused("bias input and bias tensor stream must be declared together")

        input_value = self.graph.values[input_id]
        weight_value = self.graph.values[weight_id]
        output_value = self.graph.values[node.outputs[0]]
        if (
            input_value.role != "input"
            or input_value.dtype != "F32"
            or len(input_value.shape) != 1
            or input_id not in self.graph.graph_inputs
        ):
            raise F32LinearRefused("F32 linear input must be a rank-1 F32 graph input")
        if (
            weight_value.role != "parameter"
            or weight_value.dtype != "F32"
            or weight_value.tensor_descriptor_digest != self.weight_stream.descriptor.digest
            or self.weight_stream.descriptor.dtype != "F32"
            or len(self.weight_stream.descriptor.shape) != 2
        ):
            raise F32LinearRefused("weight parameter must bind to a rank-2 F32 tensor stream")
        if (
            output_value.role != "activation"
            or output_value.dtype != "F32"
            or len(output_value.shape) != 1
            or output_value.producer_node != node.node_id
            or node.outputs[0] not in self.graph.graph_outputs
        ):
            raise F32LinearRefused("F32 linear output must be a rank-1 F32 graph output")

        output_features, input_features = self.weight_stream.descriptor.shape
        if input_value.shape != (input_features,) or output_value.shape != (output_features,):
            raise F32LinearRefused("graph input/output shapes differ from the weight tensor shape")
        if self.weight_stream.header.model_file.digest not in {
            item.digest for item in self.graph.model_ground.files
        }:
            raise F32LinearRefused("weight stream is outside the graph's ModelGround files")
        if self.weight_stream.descriptor.digest not in {
            item.digest for item in self.graph.model_ground.tensors
        }:
            raise F32LinearRefused("weight descriptor is outside the graph's ModelGround tensor directory")
        row_bytes = input_features * 4
        output_bytes = output_features * 4
        if row_bytes > MAX_WINDOW:
            raise F32LinearRefused("F32 linear row reads are bounded to one DataGround window")
        if output_bytes > MAX_WINDOW:
            raise F32LinearRefused("F32 linear output vector is bounded to one DataGround window")

        if bias_id is not None and self.bias_stream is not None:
            bias_value = self.graph.values[bias_id]
            descriptor = self.bias_stream.descriptor
            if (
                bias_value.role != "parameter"
                or bias_value.dtype != "F32"
                or bias_value.tensor_descriptor_digest != descriptor.digest
                or descriptor.dtype != "F32"
                or descriptor.shape != (output_features,)
                or self.bias_stream.byte_length > MAX_WINDOW
            ):
                raise F32LinearRefused("bias parameter must bind to an F32 vector matching output features")
            if self.bias_stream.header.model_file.digest not in {
                item.digest for item in self.graph.model_ground.files
            }:
                raise F32LinearRefused("bias stream is outside the graph's ModelGround files")
            if descriptor.digest not in {
                item.digest for item in self.graph.model_ground.tensors
            }:
                raise F32LinearRefused("bias descriptor is outside the graph's ModelGround tensor directory")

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
            "structural-vision.f32-linear-plan.v1",
            {
                "graph_digest": self.graph.digest,
                "node_id": self.node_id,
                "weight_stream_digest": self.weight_stream.digest,
                "bias_stream_digest": self.bias_stream.digest if self.bias_stream else None,
                "semantics_id": F32_LINEAR_SEMANTICS,
            },
        )

    def observation(self) -> dict[str, Any]:
        return {
            "schema": F32_LINEAR_OBSERVATION_SCHEMA,
            "node_id": self.node_id,
            "graph_digest": self.graph.digest,
            "plan_digest": self.digest,
            "weight_stream_digest": self.weight_stream.digest,
            "bias_stream_digest": self.bias_stream.digest if self.bias_stream else None,
            "semantics_id": F32_LINEAR_SEMANTICS,
            "input_value_id": self.input_value_id,
            "weight_value_id": self.weight_value_id,
            "bias_value_id": self.bias_value_id,
            "output_value_id": self.output_value_id,
            "input_shape": [self.input_features],
            "output_shape": [self.output_features],
            "dtype": "F32",
            "rounding": "exact-rational-to-binary32-rne",
        }

    def supports(self, request: RealizationRequest) -> bool:
        if request.operation != F32_LINEAR_OPERATION:
            return False
        intention = request.intention
        if (
            intention.ground.digest != self.graph.model_ground.ref.digest
            or intention.subject.digest != request.data_ground.source.digest
            or intention.task != F32_LINEAR_OPERATION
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
            "structural-vision.f32-linear-operands",
            "1",
            {
                "graph_digest": self.graph.digest,
                "plan_digest": self.digest,
                "input_source": request.data_ground.source.to_dict(),
                "weight_stream_digest": self.weight_stream.digest,
                "bias_stream_digest": self.bias_stream.digest if self.bias_stream else None,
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
        bytes_read = input_bytes + self.parameter_bytes
        # Candidate and verifier hold the input, one weight row, optional bias,
        # and bounded output; the complete weight tensor is never materialized.
        memory_bytes = input_bytes + row_bytes + bias_bytes + output_bytes
        return ResourceVector(
            latency_ns=max(1, compute_ops) * 500,
            compute_ops=compute_ops,
            memory_bytes=memory_bytes,
            bytes_read=bytes_read,
            verification_ops=compute_ops,
        )


class F32LinearRealizer:
    """Candidate F32 linear backend using binary64 products/summation, rounded to F32."""

    def __init__(self, plan: F32LinearPlan) -> None:
        if not isinstance(plan, F32LinearPlan):
            raise ContractError("plan must be an F32LinearPlan")
        self.plan = plan
        self._spec = RealizerSpec(
            "structural-vision.python-f32-linear-candidate",
            "2",
            (F32_LINEAR_OPERATION,),
            numerical_semantics="binary64-fsum-candidate-then-binary32",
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
            raise F32LinearRealizationError("request is outside the F32 linear plan")
        started = time.perf_counter_ns()
        input_values = _decode_f32_values(request.data_ground.data)
        bias = self.plan.bias_stream.decode_f32() if self.plan.bias_stream else ()
        outputs: list[float] = []
        row_bytes = self.plan.input_features * 4
        for row in range(self.plan.output_features):
            weight_row = _decode_f32_values(
                self.plan.weight_stream.read_range(row * row_bytes, row_bytes)
            )
            terms = [
                weight_row[column] * input_values[column]
                for column in range(self.plan.input_features)
            ]
            if bias:
                terms.append(bias[row])
            value = math.fsum(terms)
            if not math.isfinite(value):
                raise F32LinearRealizationError("candidate output is not finite")
            # Canonicalize exact zero to positive zero.
            if value == 0.0:
                value = 0.0
            try:
                encoded = struct.pack("<f", value)
            except (OverflowError, struct.error) as exc:
                raise F32LinearRealizationError("candidate output overflows binary32") from exc
            decoded = struct.unpack("<f", encoded)[0]
            if not math.isfinite(decoded):
                raise F32LinearRealizationError("candidate output overflows finite binary32")
            outputs.append(decoded)

        output_bytes = b"".join(struct.pack("<f", value) for value in outputs)
        output_payload = {
            "schema": F32_LINEAR_OUTPUT_SCHEMA,
            "operation": F32_LINEAR_OPERATION,
            "node_id": self.plan.node_id,
            "graph_digest": self.plan.graph.digest,
            "plan_digest": self.plan.digest,
            "input_source_digest": request.data_ground.source.digest,
            "weight_stream_digest": self.plan.weight_stream.digest,
            "bias_stream_digest": self.plan.bias_stream.digest if self.plan.bias_stream else None,
            "output_value_id": self.plan.output_value_id,
            "dtype": "F32",
            "shape": [self.plan.output_features],
            "values_le_hex": output_bytes.hex(),
            "values_sha256": hashlib.sha256(output_bytes).hexdigest(),
        }
        output_digest = canonical_digest(F32_LINEAR_OUTPUT_DOMAIN, output_payload)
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
                "numerical_semantics": F32_LINEAR_SEMANTICS,
                "candidate_semantics": "binary64-fsum-then-binary32",
                "independent_verification": "required",
                "parameter_scope": "observed-range",
            },
        )
        return RealizationResponse(
            request_digest=request.digest,
            realizer=self.spec,
            output_payload=output_payload,
            output_digest_domain=F32_LINEAR_OUTPUT_DOMAIN,
            output_digest=output_digest,
            measured_resources=resources,
            receipt=receipt,
        )

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "schema": "structural-vision.f32-linear-realizer-checkpoint.v1",
            "realizer_digest": self.spec.digest,
            "plan_digest": self.plan.digest,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            set(snapshot) == {"schema", "realizer_digest", "plan_digest", "state"}
            and snapshot.get("schema") == "structural-vision.f32-linear-realizer-checkpoint.v1"
            and snapshot.get("realizer_digest") == self.spec.digest
            and snapshot.get("plan_digest") == self.plan.digest
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise F32LinearRealizationError("F32 linear realizer checkpoint identity mismatch")


class F32LinearVerifier:
    """Independent exact-rational oracle for the F32 linear output contract."""

    def __init__(self, plan: F32LinearPlan, realizer: F32LinearRealizer) -> None:
        if not isinstance(plan, F32LinearPlan) or not isinstance(realizer, F32LinearRealizer):
            raise ContractError("verifier requires an F32LinearPlan and F32LinearRealizer")
        if realizer.plan.digest != plan.digest:
            raise ContractError("verifier plan must match the realizer plan")
        self.plan = plan
        self._realizer_spec = realizer.spec
        self._spec = VerifierSpec(
            verifier_id="structural-vision.python-f32-linear-exact-rational-verifier",
            revision="2",
            realizer_digest=realizer.spec.digest,
            capabilities=(F32_LINEAR_OPERATION,),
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
                _decode_f32_fractions(self.plan.bias_stream.to_bytes(max_bytes=MAX_WINDOW))
                if self.plan.bias_stream is not None
                else ()
            )
            output_bytes = bytearray()
            row_bytes = self.plan.input_features * 4
            for row in range(self.plan.output_features):
                weight_values = _decode_f32_fractions(
                    self.plan.weight_stream.read_range(row * row_bytes, row_bytes)
                )
                total = Fraction(0)
                for column in range(self.plan.input_features):
                    total += weight_values[column] * input_values[column]
                if bias_values:
                    total += bias_values[row]
                output_bytes.extend(fraction_to_f32_bytes(total))
            expected_bytes = bytes(output_bytes)
            expected_payload = {
                "schema": F32_LINEAR_OUTPUT_SCHEMA,
                "operation": F32_LINEAR_OPERATION,
                "node_id": self.plan.node_id,
                "graph_digest": self.plan.graph.digest,
                "plan_digest": self.plan.digest,
                "input_source_digest": request.data_ground.source.digest,
                "weight_stream_digest": self.plan.weight_stream.digest,
                "bias_stream_digest": self.plan.bias_stream.digest if self.plan.bias_stream else None,
                "output_value_id": self.plan.output_value_id,
                "dtype": "F32",
                "shape": [self.plan.output_features],
                "values_le_hex": expected_bytes.hex(),
                "values_sha256": hashlib.sha256(expected_bytes).hexdigest(),
            }
            if thaw_json(response.output_payload) != expected_payload:
                return False
            if response.output_digest != canonical_digest(F32_LINEAR_OUTPUT_DOMAIN, expected_payload):
                return False
            if response.receipt.representation.digest != self.plan.representation(request).digest:
                return False
            if response.receipt.status is not EpistemicStatus.BOUNDED:
                return False
            if response.receipt.ground.digest != self.plan.graph.model_ground.ref.digest:
                return False
            return response.receipt.verify()
        except (F32LinearRefused, F32LinearRealizationError, TensorStreamRefused, OverflowError, struct.error):
            return False

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "schema": "structural-vision.f32-linear-verifier-checkpoint.v1",
            "verifier_digest": self.spec.digest,
            "plan_digest": self.plan.digest,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            set(snapshot) == {"schema", "verifier_digest", "plan_digest", "state"}
            and snapshot.get("schema") == "structural-vision.f32-linear-verifier-checkpoint.v1"
            and snapshot.get("verifier_digest") == self.spec.digest
            and snapshot.get("plan_digest") == self.plan.digest
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise F32LinearRefused("F32 linear verifier checkpoint identity mismatch")


__all__ = [
    "F32_LINEAR_OPERATION",
    "F32_LINEAR_SEMANTICS",
    "F32LinearPlan",
    "F32LinearRealizationError",
    "F32LinearRealizer",
    "F32LinearRefused",
    "F32LinearVerifier",
    "fraction_to_f32_bits",
    "fraction_to_f32_bytes",
]
