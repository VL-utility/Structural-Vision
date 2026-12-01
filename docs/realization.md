# Realizers and execution verification

Structural Vision separates the requested observation from the implementation that produces it. A Realizer declares the operations it can perform, estimates their resource requirements, executes a request, and independently verifies the returned result.

## Contracts

### RealizationRequest

A request binds:

- an operation identifier;
- a source-bound DataGround;
- an ObserverIntention with its Ground, projection, coordinate domain, action alphabet, horizon, and resource ceiling.

Construction verifies that the DataGround and intention refer to the same SourceRef.

### Realizer protocol

A realizer provides:

- `spec`: immutable RealizerSpec with identity, version, operation capabilities, numerical semantics, and evidence tier;
- `supports(request)`: compatibility predicate for the exact operation and intention;
- `estimate(request)`: multidimensional ResourceVector estimate;
- `execute(request)`: a RealizationResponse;
- `checkpoint()`: serialize backend-owned continuation state;
- `validate_checkpoint(snapshot)`: validate state identity and compatibility before recovery;
- `restore(snapshot)`: restore the previously validated backend state.

A realizer returns evidence and measurements for the operation. It does not supply the verification authority.

A separate `RealizerVerifier` has a VerifierSpec bound to one exact RealizerSpec digest. It declares the operations it verifies, decides whether the request/backend pair is within its verification contract, independently verifies the response, and implements its own checkpoint/restore protocol.

A response binds the request digest, realizer identity, output payload, output-digest domain, measured resources, and ObservationReceipt. Its `verify()` method checks payload/receipt integrity; semantic correctness is evaluated by the separately registered verifier.

### RealizerRegistry

The registry filters candidates by declared capability, source/intention compatibility, and estimated resource feasibility. It computes the componentwise Pareto frontier over all ResourceVector dimensions.

When several nondominated candidates remain, selection uses an explicit ordered resource preference, followed by the realizer content digest for deterministic tie-breaking. This retains the Pareto alternatives in the selection report rather than collapsing unlike units into an implicit scalar cost.

The registry checkpoint binds every registered realizer and verifier by immutable spec digest, along with each verifier-to-realizer binding. Recovery verifies the checkpoint digest, requires exact matches with both registered component sets and their bindings, validates every backend and verifier snapshot, and then delegates restoration. Stateful components make `validate_checkpoint` a complete preflight for their `restore` operation.

After execution, the registry checks:

1. Request digest and selected realizer identity.
2. SourceRef, GroundRef, and ObserverIntention identity in the receipt.
3. Output payload digest and receipt integrity.
4. Measured resource usage against the intention budget.
5. The separately registered verifier's identity, operation coverage, and verification result.

The report retains the feasible candidates, Pareto frontier, selected estimate, response, verifier identity, and verifier latency. Execution and verification latency are checked together against the intention's latency ceiling.

## Reference backend

`PythonFiniteObserverRealizer` implements `finite-observer.quotient.v1`. It admits a source-bound finite total deterministic Ground, forms the exact quotient for the supplied ObserverIntention, and returns its output and shortest distinguishing-witness receipt.

`PythonFiniteObserverVerifier` is a separately registered verifier. It checks the claimed partition directly, validates current observation agreement and transition congruence within every block, and performs product-state breadth-first searches to establish that every pair of retained blocks has a shortest distinguishing word. It also checks the output table, register width, receipt witnesses, representation identity, and result digest. This verification procedure does not call the quotient minimizer.

The reference estimator uses the source state's cardinality and action alphabet to bound quotient refinement and pairwise distinguishing searches. The receipt records measured observer latency and source bytes read; registry verification time is reported separately.

## Example

```python
from structural_vision import (
    DataGround,
    FiniteGroundDocument,
    PythonFiniteObserverRealizer,
    PythonFiniteObserverVerifier,
    RealizationRequest,
    RealizerRegistry,
)

data = DataGround.from_bytes(raw_json, source_id="experiment:counter", revision="1")
document = FiniteGroundDocument.from_data_ground(data)
intention = document.observe(("parity",)).intention

request = RealizationRequest(
    operation=PythonFiniteObserverRealizer.OPERATION,
    data_ground=data,
    intention=intention,
)
registry = RealizerRegistry()
realizer = PythonFiniteObserverRealizer()
registry.register(realizer, verifier=PythonFiniteObserverVerifier(realizer))

report = registry.realize(request)
assert report.response.receipt.verify()
print(report.response.receipt.output_digest)
```

See `examples/realization.py` for a complete in-memory three-state system.

## Optional Rust native Rule 90 adapter

The initial native integration is deliberately scoped to one operation already
exported by the pinned The Virtual Layer Rust crate:

- C ABI symbol: `vl_rule90_navigate_u8`
- operation: `rule90.navigate.periodic-ring.u8.v1`
- boundary condition: a periodic finite ring
- cell alphabet: exact bytes 0 and 1
- step count: unsigned 64-bit integer
- native algorithm: characteristic-two/Frobenius navigation in
  `O(popcount(steps) * cell_count)`

The adapter does not claim that `vl-core` implements the finite-observer
quotient or the complete Structural Vision realizer surface. It binds one
existing Rust kernel to a source-bound Rule 90 Ground and returns the ordinary
`RealizationResponse` and `ObservationReceipt` contracts.

Build the optional shared library from the pinned upstream commit
`bbd1e4a113a2b4d5980012ff9b065ea9bcf5a179`:

```bash
git clone https://github.com/VL-utility/The-Virtual-Layer.git
cd "The Virtual Layer"
git checkout bbd1e4a113a2b4d5980012ff9b065ea9bcf5a179
cargo test --release -p vl-core
cargo build --release -p vl-core
```

Then point `VL_CORE_LIBRARY` to the resulting shared library
(`target/release/libvl_core.so` on Linux, with the platform-specific library
name on macOS or Windows). `VLCoreNativeRule90Realizer` checks the C ABI by
calling the crate's SHA-256 symbol with a known sentinel. Its immutable
`RealizerSpec` identity includes the SHA-256 digest of the loaded library.

Register the native realizer with `PythonRule90Verifier` through
`RealizerRegistry`. The verifier uses a separate, step-by-step Python Rule 90
implementation and checks the complete output payload, source, Ground,
intention, realizer and receipt identities. Its work is limited to two million
cell-steps and also respects the intention's `verification_ops` budget. A
request outside that bound is refused before native execution; this is a
verification limit, not a limit of the Rust kernel.

The realizer reports native-call latency and source payload bytes as measured
resources. Kernel operation count and native working-buffer size are resource
estimates used for preflight feasibility and are repeated as estimates in
receipt metadata. Python object overhead, process high-water memory and
physical device I/O are not claimed as measurements.

The native conformance workflow builds the pinned Rust crate, runs its Rust
tests, and then compares the C ABI result with the independent Python verifier.
Ordinary Python CI runs the adapter's source validation tests and skips native
integration cases unless `VL_CORE_LIBRARY` is configured.

## Optional import-free WASM Rule 90 adapter

The companion `vlwasm.py` adapter executes the same
`rule90.navigate.periodic-ring.u8.v1` operation through the import-free
`vl-wasm` WebAssembly export. Install the optional runtime with:

```bash
python -m pip install "structural-vision[wasm]"
```

Build The Virtual Layer's pinned `vl-wasm` crate for
`wasm32-unknown-unknown`. The integration workflow pins upstream commit
`041224fedc18d61e8e626f0bad2ea899368229b3`, builds the module, runs its
zero-import/1,001-case Node audit, and supplies the artifact through
`VL_CORE_WASM` to the Python conformance tests.

```python
from structural_vision import (
    VLWasmRule90Realizer,
    PythonRule90Verifier,
    RealizerRegistry,
    make_rule90_request,
)

realizer = VLWasmRule90Realizer("path/to/vl_wasm.wasm")
verifier = PythonRule90Verifier(realizer)
registry = RealizerRegistry()
registry.register(realizer, verifier=verifier)
report = registry.realize(make_rule90_request([1, 0, 1, 0, 0], 19))
assert report.response.verify()
```

The adapter verifies that the module has zero imports, binds the SHA-256 of
the exact compiled bytes into its `RealizerSpec`, and exercises the module's
SHA-256 export as an ABI sentinel. It uses the existing scratch-in pointer and
in-place Rule 90 export. A lock serializes calls because a Wasmtime Store,
Instance and scratch memory are shared.

The same independent stepwise Python verifier used for native Rust checks the
entire output and source/Ground/intention/representation/realizer/receipt
provenance. Verification is bounded by the same two-million cell-step ceiling
and the intention's verification budget.

The measured resource vector contains native WebAssembly export latency,
source bytes consumed, and the exact WebAssembly linear-memory size. The kernel
operation count and fixed Rule 90 scratch requirement remain estimates or
declared module properties, not fabricated CPU-operation or process-RAM
measurements. Wasmtime engine overhead and host process high-water memory are
not included.

## Backend integration path

The protocol is designed for multiple implementations of the same operation contract:

- Python reference algorithms provide deterministic semantics; separately registered replay verifiers check their returned partitions and witnesses.
- The Virtual Layer Rust core and import-free WASM build can implement arithmetic and structural operators behind the same source and output contracts.
- CUDA can provide accelerated numerical realizers with explicit precision semantics and resource receipts.
- E-CPU can provide stateful, distributed realizers through its existing Hypervisor, receiver-side authority, and durable effect ledger.
- VL-64 can expose a constrained profile with the same Ground and intention identity.

An execution backend returns its result and its evidence. The registry validates contract identity, resources, and the backend's verification response; receiver-owned authority remains a property of the realizer integration that controls a stateful or external effect.
