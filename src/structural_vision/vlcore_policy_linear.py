"""ctypes adapter for The Virtual Layer's ordered F32 policy-linear C ABI."""

from __future__ import annotations

import ctypes
import hashlib
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any, Mapping

from .contracts import (
    ContractError,
    EpistemicStatus,
    ObservationReceipt,
    RealizerSpec,
    ResourceVector,
)
from .data_ground import MAX_WINDOW
from .policy_linear import (
    POLICY_LINEAR_OPERATION,
    PolicyLinearPlan,
    PolicyLinearRealizationError,
    PolicyLinearRealizer,
    _make_output_payload,
)
from .realization import RealizationRequest, RealizationResponse
from .vlcore import VLCoreUnavailable


class VLCorePolicyLinearExecutionError(PolicyLinearRealizationError):
    """The native vl-core F32 policy kernel refused or failed an execution."""


class VLCoreNativePolicyLinearRealizer(PolicyLinearRealizer):
    """Native scalar CPU realization of the four floating accumulation policies."""

    ABI_VERSION = 1
    CRATE_VERSION = "0.1.0"
    NATIVE_MODES = {
        "structural-vision.accumulation.binary32-fma.input-order.v1": 0,
        "structural-vision.accumulation.binary32-separate.input-order.v1": 1,
        "structural-vision.accumulation.binary64-fma.input-order.v1": 2,
        "structural-vision.accumulation.binary64-separate.input-order.v1": 3,
    }
    REALIZER_ID = "the-virtual-layer.vl-core.policy-linear-f32-native"

    def __init__(
        self,
        plan: PolicyLinearPlan,
        library_path: str | Path,
    ) -> None:
        if not isinstance(plan, PolicyLinearPlan):
            raise ContractError("native policy-linear adapter requires a PolicyLinearPlan")
        if plan.policy.policy_id not in self.NATIVE_MODES:
            raise VLCoreUnavailable(
                "vl-core native policy-linear supports F32/F64 accumulators only; "
                "exact-rational mode remains reference-only"
            )
        if sys.byteorder != "little":
            raise VLCoreUnavailable(
                "vl-core policy-linear adapter currently requires a little-endian host"
            )

        path = Path(library_path).expanduser().resolve()
        if not path.is_file():
            raise VLCoreUnavailable(f"vl-core shared library does not exist: {path}")
        try:
            binary = path.read_bytes()
            library = ctypes.CDLL(str(path))
            kernel = library.vl_policy_linear_f32
            abi_version = library.vl_policy_linear_f32_abi_version
        except (OSError, AttributeError) as exc:
            raise VLCoreUnavailable(
                "shared library is missing the required policy-linear C-ABI symbols"
            ) from exc

        float_pointer = ctypes.POINTER(ctypes.c_float)
        kernel.argtypes = [
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.c_size_t,
            float_pointer,
            float_pointer,
            float_pointer,
            float_pointer,
        ]
        kernel.restype = ctypes.c_int
        abi_version.argtypes = []
        abi_version.restype = ctypes.c_uint32
        observed_abi = abi_version()
        if observed_abi != self.ABI_VERSION:
            raise VLCoreUnavailable(
                f"unsupported vl-core policy-linear ABI {observed_abi}; "
                f"expected {self.ABI_VERSION}"
            )

        # A small ABI and arithmetic sentinel catches wrong symbols, calling
        # conventions, argument order, and incompatible kernel semantics.
        sentinel_input = (ctypes.c_float * 1)(1.25)
        sentinel_weight = (ctypes.c_float * 1)(2.0)
        sentinel_bias = (ctypes.c_float * 1)(0.5)
        sentinel_output = (ctypes.c_float * 1)()
        status = kernel(
            self.NATIVE_MODES[
                "structural-vision.accumulation.binary32-fma.input-order.v1"
            ],
            1,
            1,
            sentinel_input,
            sentinel_weight,
            sentinel_bias,
            sentinel_output,
        )
        if status != 0 or sentinel_output[0] != 3.0:
            raise VLCoreUnavailable("vl-core policy-linear ABI sentinel failed")

        super().__init__(plan)
        self.library_path = path
        self.library_sha256 = hashlib.sha256(binary).hexdigest()
        self._library = library
        self._kernel = kernel
        self._mode = self.NATIVE_MODES[plan.policy.policy_id]
        self._native_abi = observed_abi
        self._spec = RealizerSpec(
            realizer_id=self.REALIZER_ID,
            revision=(
                f"{self.CRATE_VERSION}-abi{self._native_abi}-"
                f"{self.library_sha256[:16]}"
            ),
            capabilities=(POLICY_LINEAR_OPERATION,),
            numerical_semantics=plan.policy.policy_id,
            evidence_tier="native",
        )

    def supports(self, request: RealizationRequest) -> bool:
        return (
            request.operation == POLICY_LINEAR_OPERATION
            and super().supports(request)
            and self.plan.policy.policy_id in self.NATIVE_MODES
        )

    def estimate(self, request: RealizationRequest) -> ResourceVector:
        if not self.supports(request):
            raise VLCorePolicyLinearExecutionError(
                "native vl-core policy-linear does not support this request"
            )
        return self.plan.estimate(request)

    def execute(self, request: RealizationRequest) -> RealizationResponse:
        if not self.supports(request):
            raise VLCorePolicyLinearExecutionError(
                "native vl-core policy-linear does not support this request"
            )
        estimate = self.estimate(request)
        if not estimate.within(request.intention.budget):
            raise VLCorePolicyLinearExecutionError(
                "native vl-core policy-linear resource estimate exceeds the intention budget"
            )

        input_raw = request.data_ground.data
        if len(input_raw) != self.plan.input_features * 4 or len(input_raw) > MAX_WINDOW:
            raise VLCorePolicyLinearExecutionError(
                "native input vector exceeds the declared F32 input window"
            )
        input_buffer = (ctypes.c_float * self.plan.input_features).from_buffer_copy(
            input_raw
        )
        float_pointer = ctypes.POINTER(ctypes.c_float)
        output_bytes = bytearray()
        row_bytes = self.plan.input_features * 4

        started = time.perf_counter_ns()
        for row in range(self.plan.output_features):
            weight_raw = self.plan.weight_stream.read_range(row * row_bytes, row_bytes)
            weight_buffer = (ctypes.c_float * self.plan.input_features).from_buffer_copy(
                weight_raw
            )
            if self.plan.bias_stream is None:
                bias_pointer = float_pointer()
            else:
                bias_raw = self.plan.bias_stream.read_range(row * 4, 4)
                bias_buffer = (ctypes.c_float * 1).from_buffer_copy(bias_raw)
                bias_pointer = ctypes.cast(bias_buffer, float_pointer)
            output_buffer = (ctypes.c_float * 1)()
            status = self._kernel(
                self._mode,
                1,
                self.plan.input_features,
                input_buffer,
                weight_buffer,
                bias_pointer,
                output_buffer,
            )
            if status != 0:
                reasons = {
                    -1: "native kernel rejected a pointer span or shape",
                    -2: "native kernel encountered a non-finite value or overflow",
                    -3: "native kernel refused the accumulation mode",
                }
                raise VLCorePolicyLinearExecutionError(
                    reasons.get(status, f"native kernel returned status {status}")
                )
            value = float(output_buffer[0])
            if not math.isfinite(value):
                raise VLCorePolicyLinearExecutionError(
                    "native kernel returned a non-finite F32 output"
                )
            output_bytes.extend(struct.pack("<f", value))
        elapsed = max(0, time.perf_counter_ns() - started)

        final_bytes = bytes(output_bytes)
        output_payload = _make_output_payload(self.plan, request, final_bytes)
        from .contracts import canonical_digest

        output_digest = canonical_digest(
            "structural-vision.policy-linear-output.v1", output_payload
        )
        resources = ResourceVector(
            latency_ns=elapsed,
            compute_ops=estimate.compute_ops,
            memory_bytes=estimate.memory_bytes,
            bytes_read=estimate.bytes_read,
            verification_ops=0,
        )
        if not resources.within(request.intention.budget):
            raise VLCorePolicyLinearExecutionError(
                "native vl-core policy-linear execution exceeded the intention budget"
            )
        receipt = ObservationReceipt(
            source=request.data_ground.source,
            representation=self.plan.representation(request),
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
                "runtime_qualification": "native-scalar-cpu-kernel",
                "native_library_sha256": self.library_sha256,
                "native_symbol": "vl_policy_linear_f32",
                "native_abi_version": self._native_abi,
                "native_mode": self._mode,
                "native_rows_per_invocation": 1,
                "parameter_scope": "observed-range",
                "memory_estimate_scope": "bounded-input-one-weight-row-one-bias-and-one-output",
            },
        )
        return RealizationResponse(
            request_digest=request.digest,
            realizer=self.spec,
            output_payload=output_payload,
            output_digest_domain="structural-vision.policy-linear-output.v1",
            output_digest=output_digest,
            measured_resources=resources,
            receipt=receipt,
        )

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "schema": "structural-vision.vl-core-policy-linear-checkpoint.v1",
            "realizer_digest": self.spec.digest,
            "library_sha256": self.library_sha256,
            "abi_version": self._native_abi,
            "plan_digest": self.plan.digest,
            "mode": self._mode,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            isinstance(snapshot, Mapping)
            and set(snapshot)
            == {
                "schema",
                "realizer_digest",
                "library_sha256",
                "abi_version",
                "plan_digest",
                "mode",
                "state",
            }
            and snapshot.get("schema")
            == "structural-vision.vl-core-policy-linear-checkpoint.v1"
            and snapshot.get("realizer_digest") == self.spec.digest
            and snapshot.get("library_sha256") == self.library_sha256
            and snapshot.get("abi_version") == self._native_abi
            and snapshot.get("plan_digest") == self.plan.digest
            and snapshot.get("mode") == self._mode
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise VLCorePolicyLinearExecutionError(
                "native vl-core policy-linear checkpoint identity mismatch"
            )


__all__ = [
    "VLCoreNativePolicyLinearRealizer",
    "VLCorePolicyLinearExecutionError",
]
