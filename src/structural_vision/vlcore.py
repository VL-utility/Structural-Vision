"""Optional native realizer for The Virtual Layer's exact Rust Rule 90 kernel.

This module binds one existing C-ABI operator. It does not claim that vl-core
implements Structural Vision's finite-observer quotient protocol.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping

from .contracts import (
    ContractError,
    EpistemicStatus,
    GroundSpec,
    ObserverIntention,
    ObservationReceipt,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    canonical_bytes,
    canonical_digest,
)
from .contracts.canonical import thaw_json
from .data_ground import DataGround, MAX_WINDOW
from .realization import (
    RealizationError,
    RealizationRequest,
    RealizationResponse,
    VerifierSpec,
)

RULE90_GROUND_SCHEMA = "structural-vision.rule90-ground.v1"
RULE90_OUTPUT_SCHEMA = "structural-vision.rule90-output.v1"
RULE90_OUTPUT_DOMAIN = "structural-vision.vlcore-rule90-output.v1"
RULE90_BOUNDARY = "periodic-ring"
MAX_RULE90_CELLS = 24_000
MAX_RULE90_STEPS = (1 << 64) - 1
MAX_VERIFIER_CELL_STEPS = 2_000_000


class VLCoreUnavailable(RealizationError):
    """The optional vl-core shared library cannot be loaded or does not match its ABI."""


class Rule90GroundRefused(ValueError):
    """A Rule 90 Ground document or intention is outside this adapter's contract."""


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise Rule90GroundRefused(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(token: str) -> Any:
    raise Rule90GroundRefused(f"non-finite JSON number {token!r} is not admitted")


@dataclass(frozen=True, slots=True)
class Rule90Ground:
    """Parsed, source-bound initial state and operation parameters for Rule 90."""

    data_ground: DataGround
    cells: tuple[int, ...]
    steps: int
    ground: GroundSpec
    representation: RepresentationRef

    @classmethod
    def from_data_ground(cls, data_ground: DataGround) -> "Rule90Ground":
        if not isinstance(data_ground, DataGround):
            raise Rule90GroundRefused("Rule 90 construction requires a DataGround")
        try:
            text = data_ground.data.decode("utf-8", errors="strict")
            payload = json.loads(
                text,
                object_pairs_hook=_unique_pairs,
                parse_constant=_reject_constant,
            )
        except Rule90GroundRefused:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
            raise Rule90GroundRefused("Rule 90 source must be valid UTF-8 JSON") from exc

        expected = {"schema", "ground_id", "revision", "cells", "steps", "boundary"}
        if not isinstance(payload, dict) or set(payload) != expected:
            raise Rule90GroundRefused("Rule 90 source fields are invalid")
        if payload["schema"] != RULE90_GROUND_SCHEMA:
            raise Rule90GroundRefused("unsupported Rule 90 Ground schema")

        ground_id = payload["ground_id"]
        revision = payload["revision"]
        if type(ground_id) is not str or not ground_id.strip():
            raise Rule90GroundRefused("ground_id must be non-empty text")
        if type(revision) is not str or not revision.strip():
            raise Rule90GroundRefused("revision must be non-empty text")
        if payload["boundary"] != RULE90_BOUNDARY:
            raise Rule90GroundRefused(
                "vl-core Rule 90 requires periodic-ring boundary semantics"
            )

        raw_cells = payload["cells"]
        if not isinstance(raw_cells, list) or not 1 <= len(raw_cells) <= MAX_RULE90_CELLS:
            raise Rule90GroundRefused(
                f"cells must contain 1..{MAX_RULE90_CELLS} entries"
            )
        if any(type(cell) is not int or cell not in (0, 1) for cell in raw_cells):
            raise Rule90GroundRefused("Rule 90 cells must be integer bits 0 or 1")

        steps = payload["steps"]
        if type(steps) is not int or not 0 <= steps <= MAX_RULE90_STEPS:
            raise Rule90GroundRefused("steps must be an unsigned 64-bit integer")

        cells = tuple(raw_cells)
        ground = GroundSpec(
            ground_id=ground_id,
            revision=revision,
            language=RULE90_GROUND_SCHEMA,
            state_space={
                "cell_count": len(cells),
                "alphabet": [0, 1],
                "boundary": RULE90_BOUNDARY,
                "initial_state_sha256": hashlib.sha256(bytes(cells)).hexdigest(),
            },
            transitions=("rule90-left-xor-right", "periodic-neighbor-wrap"),
            invariants=(
                "binary-valued-cells",
                "fixed-ring-cardinality",
                "synchronous-update",
            ),
            observers=("cell-value",),
            cost_model={
                "native_kernel": "vl_rule90_navigate_u8",
                "algorithm": "characteristic-two-frobenius",
                "complexity": "O(popcount(steps)*cell_count)",
            },
            evidence={
                "source_ref_digest": data_ground.source.digest,
                "data_ground_digest": data_ground.digest,
                "source_scope": data_ground.source.scope.value,
            },
        )
        representation = RepresentationRef.from_payload(
            "structural-vision.rule90-periodic-cell-vector",
            "1",
            {
                "source_ref": data_ground.source.to_dict(),
                "ground_ref": ground.ref.to_dict(),
                "cells": list(cells),
                "boundary": RULE90_BOUNDARY,
            },
        )
        return cls(data_ground, cells, steps, ground, representation)

    @property
    def estimated_kernel_ops(self) -> int:
        # A zero-step request performs an O(n) copy; each active Frobenius bit
        # performs one O(n) neighborhood pass.
        return len(self.cells) * max(1, self.steps.bit_count())

    @property
    def estimated_native_working_bytes(self) -> int:
        # Two Rust work vectors plus distinct C-ABI input/output buffers.
        # Python interpreter objects and allocator overhead are not included.
        return 4 * len(self.cells)

    def expected_intention(self, budget: ResourceVector) -> ObserverIntention:
        return ObserverIntention(
            ground=self.ground.ref,
            subject=self.data_ground.source,
            task="navigate-rule90",
            observation={
                "kind": "rule90-future-state",
                "steps": self.steps,
                "boundary": RULE90_BOUNDARY,
                "projection": "all-cells",
            },
            coordinate_domain="cyclic-cell-index.v1",
            projection=("cell-value",),
            action_alphabet=("tick",),
            horizon=self.steps,
            budget=budget,
            authority_requirements=("read-source", "exact-periodic-rule90"),
        )

    def matches_intention(self, intention: ObserverIntention) -> bool:
        if not isinstance(intention, ObserverIntention):
            return False
        try:
            expected = self.expected_intention(intention.budget)
        except ContractError:
            return False
        return intention.to_dict() == expected.to_dict()

    def output_payload(self, cells: tuple[int, ...] | list[int]) -> dict[str, Any]:
        return {
            "schema": RULE90_OUTPUT_SCHEMA,
            "source_ref_digest": self.data_ground.source.digest,
            "ground_ref": self.ground.ref.to_dict(),
            "representation_ref": self.representation.to_dict(),
            "steps": self.steps,
            "boundary": RULE90_BOUNDARY,
            "cell_count": len(self.cells),
            "cells": list(cells),
        }


def make_rule90_request(
    cells: list[int] | tuple[int, ...],
    steps: int,
    *,
    ground_id: str = "rule90-ring",
    revision: str = "1",
    source_id: str = "synthetic:rule90",
    source_revision: str = "1",
    budget: ResourceVector | None = None,
) -> RealizationRequest:
    """Construct an exact source, Ground, and intention contract for Rule 90."""
    if type(cells) not in (list, tuple):
        raise Rule90GroundRefused("cells must be a finite list or tuple of integer bits")
    if not 1 <= len(cells) <= MAX_RULE90_CELLS:
        raise Rule90GroundRefused(
            f"cells must contain 1..{MAX_RULE90_CELLS} entries"
        )
    if any(type(cell) is not int or cell not in (0, 1) for cell in cells):
        raise Rule90GroundRefused("Rule 90 cells must be integer bits 0 or 1")
    if type(steps) is not int or not 0 <= steps <= MAX_RULE90_STEPS:
        raise Rule90GroundRefused("steps must be an unsigned 64-bit integer")
    payload = {
        "schema": RULE90_GROUND_SCHEMA,
        "ground_id": ground_id,
        "revision": revision,
        "cells": list(cells),
        "steps": steps,
        "boundary": RULE90_BOUNDARY,
    }
    data = canonical_bytes(payload)
    data_ground = DataGround.from_bytes(
        data,
        source_id=source_id,
        revision=source_revision,
    )
    document = Rule90Ground.from_data_ground(data_ground)
    if budget is None:
        budget = ResourceVector(
            latency_ns=30_000_000_000,
            compute_ops=MAX_RULE90_CELLS * 64,
            # Covers the optional WASM backend's fixed 128 KiB ring/work areas
            # as well as the smaller native backend's operation buffers.
            memory_bytes=4 * 1024 * 1024,
            bytes_read=MAX_WINDOW,
            verification_ops=MAX_VERIFIER_CELL_STEPS,
        )
    intention = document.expected_intention(budget)
    return RealizationRequest(
        operation=VLCoreNativeRule90Realizer.OPERATION,
        data_ground=data_ground,
        intention=intention,
    )


class VLCoreNativeRule90Realizer:
    """Optional ctypes realizer over vl-core's exact Rule 90 C ABI."""

    OPERATION = "rule90.navigate.periodic-ring.u8.v1"
    ABI_VERSION = 1
    CRATE_VERSION = "0.1.0"

    def __init__(self, library_path: str | Path) -> None:
        path = Path(library_path).expanduser().resolve()
        if not path.is_file():
            raise VLCoreUnavailable(f"vl-core shared library does not exist: {path}")
        try:
            binary = path.read_bytes()
            library = ctypes.CDLL(str(path))
            navigate = library.vl_rule90_navigate_u8
            sha = library.vl_sha256
        except (OSError, AttributeError) as exc:
            raise VLCoreUnavailable(
                "shared library is missing the required vl-core C-ABI symbols"
            ) from exc

        byte_pointer = ctypes.POINTER(ctypes.c_uint8)
        navigate.argtypes = [
            byte_pointer,
            ctypes.c_size_t,
            ctypes.c_uint64,
            byte_pointer,
        ]
        navigate.restype = ctypes.c_int
        sha.argtypes = [byte_pointer, ctypes.c_size_t, byte_pointer]
        sha.restype = ctypes.c_int

        # ABI sentinel: confirm the loaded library implements the expected
        # SHA-256 C signature before registering the native backend identity.
        sentinel = b"vl-core-abi-v1"
        input_buffer = (ctypes.c_uint8 * len(sentinel)).from_buffer_copy(sentinel)
        output_buffer = (ctypes.c_uint8 * 32)()
        code = sha(input_buffer, len(sentinel), output_buffer)
        if code != 0 or bytes(output_buffer) != hashlib.sha256(sentinel).digest():
            raise VLCoreUnavailable("vl-core SHA-256 ABI sentinel failed")

        self.library_path = path
        self.library_sha256 = hashlib.sha256(binary).hexdigest()
        self._library = library
        self._navigate = navigate
        self._spec = RealizerSpec(
            realizer_id="the-virtual-layer.vl-core.rule90-native",
            revision=f"{self.CRATE_VERSION}-abi{self.ABI_VERSION}-{self.library_sha256[:16]}",
            capabilities=(self.OPERATION,),
            numerical_semantics="exact-discrete",
            evidence_tier="native",
        )

    @property
    def spec(self) -> RealizerSpec:
        return self._spec

    def _document(self, request: RealizationRequest) -> Rule90Ground:
        try:
            return Rule90Ground.from_data_ground(request.data_ground)
        except (Rule90GroundRefused, ValueError) as exc:
            raise RealizationError(
                "vl-core Rule 90 requires a valid periodic-ring Ground"
            ) from exc

    def supports(self, request: RealizationRequest) -> bool:
        if not isinstance(request, RealizationRequest) or request.operation != self.OPERATION:
            return False
        try:
            document = self._document(request)
        except RealizationError:
            return False
        return document.matches_intention(request.intention)

    def estimate(self, request: RealizationRequest) -> ResourceVector:
        if not self.supports(request):
            raise RealizationError("vl-core Rule 90 does not support this request")
        document = self._document(request)
        return ResourceVector(
            compute_ops=document.estimated_kernel_ops,
            memory_bytes=document.estimated_native_working_bytes,
            bytes_read=len(request.data_ground.data),
        )

    def execute(self, request: RealizationRequest) -> RealizationResponse:
        if not self.supports(request):
            raise RealizationError("vl-core Rule 90 does not support this request")
        document = self._document(request)
        estimate = self.estimate(request)
        if not estimate.within(request.intention.budget):
            raise RealizationError(
                "vl-core Rule 90 resource estimate exceeds the intention budget"
            )
        size = len(document.cells)
        input_buffer = (ctypes.c_uint8 * size)(*document.cells)
        output_buffer = (ctypes.c_uint8 * size)()

        started = time.perf_counter_ns()
        code = self._navigate(
            input_buffer,
            size,
            document.steps,
            output_buffer,
        )
        elapsed = max(0, time.perf_counter_ns() - started)
        if code != 0:
            raise RealizationError(
                f"vl_rule90_navigate_u8 rejected the request with status {code}"
            )

        output_cells = tuple(int(value) for value in output_buffer)
        output_payload = document.output_payload(output_cells)
        output_digest = canonical_digest(RULE90_OUTPUT_DOMAIN, output_payload)
        # Only latency and source bytes are measured at this boundary. Kernel
        # operations and native working memory remain estimates in metadata.
        resources = ResourceVector(
            latency_ns=elapsed,
            bytes_read=len(request.data_ground.data),
        )
        if not resources.within(request.intention.budget):
            raise RealizationError(
                "vl-core Rule 90 execution exceeded the intention resource budget"
            )

        receipt = ObservationReceipt(
            source=request.data_ground.source,
            representation=document.representation,
            ground=document.ground.ref,
            intention=request.intention,
            realizer=self.spec,
            status=EpistemicStatus.EXACT,
            output_digest=output_digest,
            evidence_scope="complete-source-periodic-rule90-native-kernel",
            resources=resources,
            metadata={
                "native_library_sha256": self.library_sha256,
                "native_symbol": "vl_rule90_navigate_u8",
                "native_abi_version": self.ABI_VERSION,
                "boundary": RULE90_BOUNDARY,
                "latency_scope": "native C-ABI invocation only",
                "estimated_compute_ops": document.estimated_kernel_ops,
                "estimated_native_working_bytes": document.estimated_native_working_bytes,
                "measured_resource_dimensions": ["latency_ns", "bytes_read"],
                "unmeasured_resource_dimensions": [
                    "compute_ops", "memory_bytes", "communication_bytes",
                    "verification_ops", "recovery_ops",
                ],
                "process_memory_overhead": "not_measured",
            },
        )
        return RealizationResponse(
            request_digest=request.digest,
            realizer=self.spec,
            output_payload=output_payload,
            output_digest_domain=RULE90_OUTPUT_DOMAIN,
            output_digest=output_digest,
            measured_resources=resources,
            receipt=receipt,
        )

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "schema": "structural-vision.vl-core-native-rule90-checkpoint.v1",
            "realizer_digest": self.spec.digest,
            "library_sha256": self.library_sha256,
            "abi_version": self.ABI_VERSION,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            isinstance(snapshot, Mapping)
            and set(snapshot) == {
                "schema", "realizer_digest", "library_sha256", "abi_version", "state"
            }
            and snapshot.get("schema")
            == "structural-vision.vl-core-native-rule90-checkpoint.v1"
            and snapshot.get("realizer_digest") == self.spec.digest
            and snapshot.get("library_sha256") == self.library_sha256
            and snapshot.get("abi_version") == self.ABI_VERSION
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise RealizationError("vl-core native Rule 90 checkpoint identity mismatch")


class PythonRule90Verifier:
    """Backend-neutral stepwise reference verifier for exact periodic Rule 90."""

    def __init__(self, realizer: RealizerSpec | Any) -> None:
        realizer_spec = (
            realizer
            if isinstance(realizer, RealizerSpec)
            else getattr(realizer, "spec", None)
        )
        if (
            not isinstance(realizer_spec, RealizerSpec)
            or VLCoreNativeRule90Realizer.OPERATION not in realizer_spec.capabilities
        ):
            raise ContractError(
                "Rule 90 verifier requires a RealizerSpec declaring the periodic-ring operation"
            )
        self._realizer_spec = realizer_spec
        self._spec = VerifierSpec(
            verifier_id="structural-vision.python-rule90-stepwise-verifier",
            revision="2-backend-neutral",
            realizer_digest=realizer_spec.digest,
            capabilities=(VLCoreNativeRule90Realizer.OPERATION,),
        )
        self.last_failure: str | None = None

    @property
    def spec(self) -> VerifierSpec:
        return self._spec

    def supports(self, realizer: RealizerSpec, request: RealizationRequest) -> bool:
        if (
            realizer.digest != self._realizer_spec.digest
            or request.operation not in self.spec.capabilities
        ):
            return False
        try:
            document = Rule90Ground.from_data_ground(request.data_ground)
        except (Rule90GroundRefused, ValueError):
            return False
        work = len(document.cells) * document.steps
        return (
            document.matches_intention(request.intention)
            and work <= MAX_VERIFIER_CELL_STEPS
            and work <= request.intention.budget.verification_ops
        )

    @staticmethod
    def _navigate_stepwise(cells: tuple[int, ...], steps: int) -> tuple[int, ...]:
        current = list(cells)
        size = len(current)
        for _ in range(steps):
            current = [
                current[(index - 1) % size] ^ current[(index + 1) % size]
                for index in range(size)
            ]
        return tuple(current)

    def verify(self, request: RealizationRequest, response: RealizationResponse) -> bool:
        self.last_failure = None
        if not self.supports(response.realizer, request):
            self.last_failure = "request is outside the bounded stepwise verifier contract"
            return False
        if response.request_digest != request.digest:
            self.last_failure = "request digest mismatch"
            return False
        document = Rule90Ground.from_data_ground(request.data_ground)
        expected_cells = self._navigate_stepwise(document.cells, document.steps)
        expected_payload = document.output_payload(expected_cells)
        if (
            response.output_digest_domain != RULE90_OUTPUT_DOMAIN
            or response.receipt.source.digest != request.data_ground.source.digest
            or response.receipt.intention.digest != request.intention.digest
            or response.receipt.ground.digest != request.intention.ground.digest
            or response.receipt.representation.digest != document.representation.digest
            or response.receipt.realizer.digest != response.realizer.digest
            or response.receipt.status is not EpistemicStatus.EXACT
        ):
            self.last_failure = "receipt provenance or exactness differs from the requested execution"
            return False
        if thaw_json(response.output_payload) != expected_payload:
            self.last_failure = "native result differs from independent stepwise Rule 90 execution"
            return False
        expected_digest = canonical_digest(RULE90_OUTPUT_DOMAIN, expected_payload)
        if response.output_digest != expected_digest or not response.receipt.verify():
            self.last_failure = "output or receipt digest mismatch"
            return False
        return True

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "schema": "structural-vision.python-rule90-verifier-checkpoint.v1",
            "verifier_digest": self.spec.digest,
            "realizer_digest": self._realizer_spec.digest,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            isinstance(snapshot, Mapping)
            and set(snapshot) == {
                "schema", "verifier_digest", "realizer_digest", "state"
            }
            and snapshot.get("schema")
            == "structural-vision.python-rule90-verifier-checkpoint.v1"
            and snapshot.get("verifier_digest") == self.spec.digest
            and snapshot.get("realizer_digest") == self._realizer_spec.digest
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise RealizationError("Python Rule 90 verifier checkpoint identity mismatch")
