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

## Backend integration path

The protocol is designed for multiple implementations of the same operation contract:

- Python reference algorithms provide deterministic semantics; separately registered replay verifiers check their returned partitions and witnesses.
- The Virtual Layer Rust core and import-free WASM build can implement arithmetic and structural operators behind the same source and output contracts.
- CUDA can provide accelerated numerical realizers with explicit precision semantics and resource receipts.
- E-CPU can provide stateful, distributed realizers through its existing Hypervisor, receiver-side authority, and durable effect ledger.
- VL-64 can expose a constrained profile with the same Ground and intention identity.

An execution backend returns its result and its evidence. The registry validates contract identity, resources, and the backend's verification response; receiver-owned authority remains a property of the realizer integration that controls a stateful or external effect.
