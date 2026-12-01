"""Optional Wasmtime realizer for the import-free vl-wasm Rule 90 kernel.

The upstream kernel mutates its input scratch buffer in place. This adapter
serializes access to one Wasmtime Store/Instance and verifies the module's
zero-import and SHA-256 ABI contracts before registering its identity.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
import threading
import time
from typing import Any, Mapping

from .contracts import (
    EpistemicStatus,
    ObservationReceipt,
    RealizerSpec,
    ResourceVector,
    canonical_digest,
)
from .realization import RealizationError, RealizationRequest, RealizationResponse
from .vlcore import (
    RULE90_BOUNDARY,
    RULE90_OUTPUT_DOMAIN,
    VLCoreUnavailable,
    VLCoreNativeRule90Realizer,
    Rule90Ground,
)

WASM_RULE90_ABI_VERSION = 1
WASM_RULE90_CRATE_VERSION = "0.1.0"
WASM_RULE90_SCRATCH_CAPACITY = 65_536
WASM_RULE90_WORKING_BYTES = 2 * WASM_RULE90_SCRATCH_CAPACITY


class VLWasmUnavailable(VLCoreUnavailable):
    """The optional Wasmtime runtime or expected import-free WASM ABI is unavailable."""


class VLWasmRule90Realizer:
    """Optional Wasmtime adapter for vl_wasm_rule90_navigate_u8."""

    OPERATION = VLCoreNativeRule90Realizer.OPERATION

    def __init__(self, wasm_path: str | Path) -> None:
        path = Path(wasm_path).expanduser().resolve()
        if not path.is_file():
            raise VLWasmUnavailable(f"vl-wasm module does not exist: {path}")

        binary = path.read_bytes()
        if not binary.startswith(b"\\x00asm"):
            raise VLWasmUnavailable("WASM module is invalid or missing the WebAssembly magic header")

        try:
            import wasmtime
        except ImportError as exc:
            raise VLWasmUnavailable(
                "install the optional 'wasm' extra to use the Wasmtime backend"
            ) from exc

        try:
            engine = wasmtime.Engine()
            module = wasmtime.Module(engine, binary)
            imports = tuple(module.imports())
            if imports:
                names = ", ".join(
                    f"{item.module}.{item.name}" for item in imports
                )
                raise VLWasmUnavailable(
                    f"vl-wasm module must have zero imports; found: {names}"
                )

            store = wasmtime.Store(engine)
            instance = wasmtime.Instance(store, module, [])
            exports = instance.exports(store)
            memory = exports["memory"]
            scratch_in_ptr = int(exports["vl_wasm_scratch_in_ptr"](store))
            scratch_out_ptr = int(exports["vl_wasm_scratch_out_ptr"](store))
            navigate = exports["vl_wasm_rule90_navigate_u8"]
            sha256 = exports["vl_wasm_sha256"]

            memory_bytes = memory.data_len(store)
            if (
                scratch_in_ptr < 0
                or scratch_in_ptr + WASM_RULE90_SCRATCH_CAPACITY > memory_bytes
                or scratch_out_ptr < 0
                or scratch_out_ptr + 32 > memory_bytes
            ):
                raise VLWasmUnavailable(
                    "vl-wasm scratch pointers fall outside exported linear memory"
                )

            # Exercise the existing SHA-256 ABI with a known sentinel before
            # accepting this binary as a trusted implementation of the ABI.
            sentinel = b"vl-wasm-rule90-abi-v1"
            written = memory.write(store, sentinel, start=scratch_in_ptr)
            if written != len(sentinel):
                raise VLWasmUnavailable("could not write the WASM ABI sentinel")
            status = int(sha256(store, len(sentinel)))
            actual = bytes(memory.read(
                store, scratch_out_ptr, scratch_out_ptr + 32
            ))
            if status != 0 or actual != hashlib.sha256(sentinel).digest():
                raise VLWasmUnavailable("vl-wasm SHA-256 ABI sentinel failed")
        except VLWasmUnavailable:
            raise
        except Exception as exc:
            raise VLWasmUnavailable(
                "WASM module is invalid or missing the required import-free Rule 90 ABI"
            ) from exc

        self.wasm_path = path
        self.wasm_sha256 = hashlib.sha256(binary).hexdigest()
        try:
            self.wasmtime_version = package_version("wasmtime")
        except PackageNotFoundError:
            self.wasmtime_version = "unknown"
        self._wasmtime = wasmtime
        self._engine = engine
        self._module = module
        self._store = store
        self._instance = instance
        self._memory = memory
        self._scratch_in_ptr = scratch_in_ptr
        self._navigate = navigate
        self._lock = threading.RLock()
        self._linear_memory_bytes = memory_bytes
        self._spec = RealizerSpec(
            realizer_id="the-virtual-layer.vl-wasm.rule90",
            revision=(
                f"{WASM_RULE90_CRATE_VERSION}-abi{WASM_RULE90_ABI_VERSION}-"
                f"wasmtime{self.wasmtime_version}-{self.wasm_sha256[:16]}"
            ),
            capabilities=(self.OPERATION,),
            numerical_semantics="exact-discrete",
            evidence_tier="wasm",
        )

    @property
    def spec(self) -> RealizerSpec:
        return self._spec

    def _document(self, request: RealizationRequest) -> Rule90Ground:
        try:
            return Rule90Ground.from_data_ground(request.data_ground)
        except (ValueError, TypeError) as exc:
            raise RealizationError(
                "vl-wasm Rule 90 requires a valid periodic-ring Ground"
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
            raise RealizationError("vl-wasm Rule 90 does not support this request")
        document = self._document(request)
        return ResourceVector(
            compute_ops=document.estimated_kernel_ops,
            memory_bytes=self._linear_memory_bytes,
            bytes_read=len(request.data_ground.data),
        )

    def execute(self, request: RealizationRequest) -> RealizationResponse:
        if not self.supports(request):
            raise RealizationError("vl-wasm Rule 90 does not support this request")
        document = self._document(request)
        estimate = self.estimate(request)
        if not estimate.within(request.intention.budget):
            raise RealizationError(
                "vl-wasm Rule 90 resource estimate exceeds the intention budget"
            )

        source_bytes = bytes(document.cells)
        with self._lock:
            try:
                written = self._memory.write(
                    self._store, source_bytes, start=self._scratch_in_ptr
                )
                if written != len(source_bytes):
                    raise RealizationError("WASM scratch buffer accepted a partial input")
                started = time.perf_counter_ns()
                status = int(
                    self._navigate(
                        self._store, len(document.cells), document.steps
                    )
                )
                elapsed = max(0, time.perf_counter_ns() - started)
                if status != 0:
                    raise RealizationError(
                        f"vl_wasm_rule90_navigate_u8 refused the request with status {status}"
                    )
                output_cells = tuple(
                    self._memory.read(
                        self._store,
                        self._scratch_in_ptr,
                        self._scratch_in_ptr + len(document.cells),
                    )
                )
                linear_memory_bytes = self._memory.data_len(self._store)
            except RealizationError:
                raise
            except Exception as exc:
                raise RealizationError("vl-wasm Rule 90 execution trapped") from exc

        output_payload = document.output_payload(output_cells)
        output_digest = canonical_digest(RULE90_OUTPUT_DOMAIN, output_payload)
        resources = ResourceVector(
            latency_ns=elapsed,
            bytes_read=len(request.data_ground.data),
            memory_bytes=linear_memory_bytes,
        )
        if not resources.within(request.intention.budget):
            raise RealizationError(
                "vl-wasm Rule 90 execution exceeded the intention resource budget"
            )

        receipt = ObservationReceipt(
            source=request.data_ground.source,
            representation=document.representation,
            ground=document.ground.ref,
            intention=request.intention,
            realizer=self.spec,
            status=EpistemicStatus.EXACT,
            output_digest=output_digest,
            evidence_scope="complete-source-periodic-rule90-import-free-wasm-kernel",
            resources=resources,
            metadata={
                "wasm_sha256": self.wasm_sha256,
                "wasm_export": "vl_wasm_rule90_navigate_u8",
                "wasm_abi_version": WASM_RULE90_ABI_VERSION,
                "wasm_import_count": 0,
                "boundary": RULE90_BOUNDARY,
                "estimated_compute_ops": document.estimated_kernel_ops,
                "fixed_rule90_scratch_bytes": WASM_RULE90_WORKING_BYTES,
                "wasm_linear_memory_bytes": linear_memory_bytes,
                "measured_resource_dimensions": [
                    "latency_ns",
                    "bytes_read",
                    "wasm_linear_memory_bytes",
                ],
                "latency_scope": "WASM export invocation only",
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
            "schema": "structural-vision.vl-wasm-rule90-checkpoint.v1",
            "realizer_digest": self.spec.digest,
            "wasm_sha256": self.wasm_sha256,
            "wasmtime_version": self.wasmtime_version,
            "abi_version": WASM_RULE90_ABI_VERSION,
            "module_import_count": 0,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            isinstance(snapshot, Mapping)
            and set(snapshot) == {
                "schema", "realizer_digest", "wasm_sha256", "wasmtime_version",
                "abi_version", "module_import_count", "state",
            }
            and snapshot.get("schema")
            == "structural-vision.vl-wasm-rule90-checkpoint.v1"
            and snapshot.get("realizer_digest") == self.spec.digest
            and snapshot.get("wasm_sha256") == self.wasm_sha256
            and snapshot.get("wasmtime_version") == self.wasmtime_version
            and snapshot.get("abi_version") == WASM_RULE90_ABI_VERSION
            and snapshot.get("module_import_count") == 0
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise RealizationError("vl-wasm Rule 90 checkpoint identity mismatch")
