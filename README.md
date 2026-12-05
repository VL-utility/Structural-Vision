# Structural Vision

**A research implementation of data vision: observing arbitrary information through a shared, inspectable latent structural model.**

> Constructing an internal geometry of what has been observed.

Structural Vision is a general-purpose observer for web pages, images, spreadsheets, documents, structured data, and raw byte streams. It identifies structure, preserves relationships and provenance, forms an internal representation, predicts incoming observations, and directs attention toward uncertainty and deviation.


---

## The central idea

A webpage, spreadsheet, video, image, and byte stream have different native geometries:

- A webpage has hierarchy, text, attributes, layout, and links.
- A spreadsheet has cells, rows, columns, formulas, and dependencies.
- An image has spatial regions, scale, texture, and local continuity.
- A byte stream has offsets, distributions, repetitions, boundaries, and encoding.
- A document may combine several of these structures.

The observer preserves modality-specific distinctions while translating evidence into a common internal language. The shared representation captures discovered relationships across source formats.

The original source remains authoritative. Every latent structure stays linked to its source evidence.

## Architecture at a glance

```mermaid
flowchart TD
    A[External observations] --> B1[HTML / web adapter]
    A --> B2[Image adapter]
    A --> B3[Table adapter]
    A --> B4[JSON / text adapter]
    A --> B5[Raw byte adapter]
    B1 --> C[Observation units + relationships]
    B2 --> C
    B3 --> C
    B4 --> C
    B5 --> C
    C --> D[Multi-perspective structural features]
    D --> E[Shared latent observation field]
    E --> F[Relational context propagation]
    F --> G[Predictive observation]
    G --> H[Residuals / uncertainty / anomalies]
    H --> I[Active attention policy]
    I --> J[Inspection targets]
    J -. request deeper observation .-> A
    E --> K[Classification and reasoning interfaces]
    E <--> L[Future structural memory]
```

![Structural Vision predictive-observation loop](docs/structural-vision-loop.svg)

Observation is a continuing loop. A system may inspect an object coarsely, identify an uncertain region, acquire a higher-resolution observation of that region, and revise its internal model.

## Ecosystem integration

Structural Vision is the flagship for the shared mathematical, observational, memory, and realization work across the VL research repositories. Its architecture composes their strongest utilities through common contracts while preserving source provenance and specialized implementations.

The [Ecosystem programme](docs/ecosystem/README.md) contains the [source inventory](docs/ecosystem/source-inventory.md), [unified architecture](docs/ecosystem/architecture.md), [consolidation roadmap](docs/ecosystem/roadmap.md), and the governing [composition decision](docs/ecosystem/decisions/0001-compose-by-contract.md).

For MCP peers, the optional signed-contribution profile is documented in [Authenticated peer contributions](docs/peer-authentication.md); it builds on the [agent interoperability interface](docs/agent-interoperability.md).

The peer trust lifecycle now adds authority-signed registry versions, dual-key rotation, terminal revocation, and replay-resistant sequence admission through [PeerTrustStore](docs/peer-authentication.md). Run the [multi-peer end-to-end example](examples/peer_trust_lifecycle.py) to exercise independent contributions, durable admission, key rotation, revocation, crash/restart restoration, and live MCP preflight.

## Design principles

1. **Observe before interpreting.** Acquisition and structural description should be distinguishable from semantic conclusions.
2. **One internal contract, multiple adapters.** Modality-specific adapters expose different evidence through shared observation objects.
3. **Preserve provenance.** Every unit should remain traceable to a source and, where possible, an offset, path, region, or coordinate.
4. **Preserve relationships.** Hierarchy, adjacency, containment, sequence, and dependencies are first-class data.
5. **Use multiple resolutions.** Local detail and global structure should be available at independently chosen levels of attention.
6. **Separate evidence from inference.** Keep observed features, latent vectors, predictions, residuals, and attention priorities as distinct evidence layers.
7. **Make uncertainty actionable.** Use prediction error to prioritize further inspection and gather discriminating evidence.
8. **Keep a deterministic reference.** Evaluate learned models against simple, reproducible controls.
9. **Preserve source linkage.** Every compression stage retains a path back to the original evidence.
10. **Build through falsifiable experiments.** Each architectural claim should lead to an experiment, a metric, and a test.

## What exists in v0.0.2

| Layer | Method | Output |
|---|---|---|
| Shared observation model | Typed source-neutral contract | Units, numeric features, positions, provenance, relationships |
| Raw byte observation | Windowed statistics and histograms | Byte-window units with offsets |
| Text observation | Line-level structural and statistical features | Ordered text units |
| HTML observation | Element hierarchy, attributes, and text statistics | Linked structural units |
| CSV / TSV observation | Table, row, column, and cell extraction | Relational table units |
| JSON observation | Recursive object, array, and scalar traversal | Nested data units |
| Image observation | Multi-scale grayscale patch statistics | Spatial feature units; requires Pillow |
| Latent field | Deterministic feature hashing and relational aggregation | Fixed-width vectors with graph context |
| Batch prediction | Neighbor and global-context centroids | Predictions, residuals, and context coverage |
| Active attention | Residual and context-uncertainty ranking | Ordered inspection targets |
| Incremental stream observer | Predict-before-update with fast and slow traces | Per-unit prediction, residual, and route |
| Stream latency receipt | Encode, predict, adapt, and total CPU timing | Stage-level nanosecond measurements |
| Stream state snapshot | Versioned JSON-safe state | Configuration-checked restoration |
| Exact finite future quotient | Partition refinement and replay verification | Minimal future-observation classes |

### Reference representation and prediction

The latent projector uses deterministic feature hashing: a simple, dependency-light, reproducible reference geometry for evaluating richer representations. The same encoder is shared by the batch and streaming paths.

The predictor estimates a unit's latent representation from its relational neighborhood, falling back to the source-wide context when necessary. Its residual supplies a structural-surprise signal for comparison, routing, and targeted inspection.

## Installation

Python 3.11 or newer is required.

```bash
git clone https://github.com/VL-utility/Structural-Vision.git
cd Structural-Vision
python -m pip install -e .
```

For image support:

```bash
python -m pip install -e ".[image]"
```

For development and tests:

```bash
python -m pip install -e ".[dev,image]"
pytest
```

The core package has no mandatory third-party runtime dependencies.

For authenticated peer-contribution signatures:

```bash
python -m pip install -e ".[security]"
```

Ed25519 support is optional; the observation and exchange core remains dependency-light.

Compare the batch and incremental paths with a synthetic workload:

```bash
python benchmarks/bench_stream.py --units 512 --repeats 5
```

This local microbenchmark supports same-host comparisons. Run it on the same host and interpreter when comparing revisions.

## Shared Ground and evidence contracts

The companion research is being integrated through a canonical contract layer: immutable source and representation identities, versioned Grounds, declared interpretation lenses, observer intentions, multidimensional resource budgets, realizer identities, and evidence-bearing observation receipts.

See [Canonical contracts](docs/contracts.md) and the [ecosystem programme](docs/ecosystem/README.md).

## DataGround and observer-relative reasoning

Structural Vision now admits bounded byte windows as source-linked DataGround objects. Declared lenses provide exact byte, integer, UTF-8, rational-JSON, and IPv4 views while retaining the original source identity. Candidate interpretations are enumerated as separate representations.

A finite deterministic Ground can be described in JSON and reduced for a requested observer projection. The exact quotient includes shortest distinguishing witnesses, a replay-verified result, a typed ObserverIntention, and a content-addressed ObservationReceipt.

The formal kernel combines the representation and observer results from VL-Math with future-equivalence, action-sufficiency, fiber-factorization, and Ground-transformation theorems from VL-Buildout. Build it with `cd formal && lake build`; see [formal kernel](formal/README.md).

See [DataGround and exact finite observers](docs/data-ground.md) and run:

```bash
python examples/finite_observer.py
```

## Shared polynomial transition acquisition

When polynomial trace identification is underdetermined, Structural Vision can
select a least-cost set of shared action/state transitions whose successor
vectors jointly complete the coefficient-nullspace rank for every action.
The exhaustive optimum is scoped to the declared candidate set and is bound
to the trace source and identification receipt.

See [Shared polynomial transition acquisition](docs/polynomial-shared-acquisition.md)
and run:

```bash
python examples/polynomial_shared_acquisition.py
```

The reusable [polynomial insight engine](docs/polynomial-insight-engine.md)
extends this search to every state in a bounded finite carrier. It uses an
exact weighted linear-matroid greedy algorithm (rather than subset
enumeration), explains each selected query through the polynomial ambiguity
modes it separates, and reports any modes still unresolved for a restricted
candidate set. Its optimality scope is the complete enumerated carrier or the
explicit caller-supplied candidates; it does not itself execute acquisitions.
Run the full-carrier example with:

```bash
python examples/polynomial_insight_engine.py
```

The insight report can be bound to its trace SourceRef and parent identification
receipt with `PolynomialTraceIdentificationResult.discover_acquisition_insights`.
`PolynomialHypothesisExpansionEngine` then advances the declared total-degree
bound by one, computes the new nullspace quotient directions, and proposes
states that distinguish them. See [weighted greedy, source-bound insights, and
hypothesis expansion](docs/polynomial-hypothesis-expansion.md). No acquisition
is executed by either engine.

PolynomialHypothesisFrontierEngine iterates the adjacent-degree comparison
through the maximum reduced-polynomial degree (or a declared step budget). It
retains each nested source-bound expansion and acquisition-insight receipt,
aggregates resource use, and reports whether the entire reduced hypothesis
frontier was traversed. A completed frontier can still be epistemically
indeterminate when the final degree class contains nonzero nullspace directions;
no proposed query is silently treated as an acquired measurement.

## Source-grounded polynomial trace identification

Observed transition traces can now be bound to a finite-field polynomial
hypothesis Ground. The exact identifier returns either a unique law within the
declared total-degree class or the full affine family of compatible laws with
distinguishing inputs. Only unique fits can be materialized as candidate
PolynomialGrounds; their provenance retains the parent trace SourceRef and
identification receipt.

See [Source-grounded polynomial trace identification](docs/polynomial-trace-identification.md)
and run:

```bash
python examples/polynomial_trace_identification.py
```

## Durable structural memory

Ground specifications, observation receipts, and deterministic results can be stored as immutable content-addressed revisions. Source bytes are held in verified 4 KiB CAS pages with range reads; an append-only hash-chained journal controls revision history and checkpoints are checked against their journal prefix. Cache admission binds the exact source, representation, Ground, intention, realizer, operation contract, and evidence scope.

See [Durable structural memory](docs/memory.md).

## Pluggable realizers

The realizer protocol separates a requested observation from the backend that performs it. The registry checks declared capability and cost feasibility, selects from a componentwise Pareto frontier, executes, verifies source/Ground/intention/realizer identity, enforces measured budgets, and independently replays the result.

The Python finite-observer backend is the reference realizer. The protocol includes backend checkpoint validation and recovery for stateful implementations.

See [Realizers and execution verification](docs/realization.md) and run:

```bash
python examples/realization.py
```

## Neural architecture Grounds

Typed neural graphs bind inputs and activation values to explicit operator dependencies and parameter values to exact tensor descriptors inside ModelGround v2. The model Ground digest covers the actual descriptor list. Each operator carries a declared semantics identity or an explicit unresolved status.

Tensor windows use the `OBSERVED_RANGE` evidence scope unless a separate acquisition proof authenticates them against the full model file.

See [Model Grounds and Safetensors observation](docs/model-grounds.md) and [Neural graph contracts](docs/neural-graphs.md).

## Tensor streams and numerical realization

Complete tensors can be assembled from bounded, source-bound DataGround windows without materializing an unbounded byte string. The first numerical realizer is a narrow F32 linear operator with an independently registered exact-rational verifier. It checks row-major weights, optional bias, little-endian binary32 inputs, and round-to-nearest-even output bytes; a candidate result that differs from the exact rational contract is rejected.

The F32 backend bounds the input vector, each weight row, optional bias vector, and output vector to 65,536 bytes, but streams the full weight matrix row by row even when the matrix itself is larger. Observed parameter windows are not misrepresented as cryptographically verified against the full model file.

See [Tensor window streams](docs/tensor-streams.md), [F32 linear realization](docs/f32-linear.md), and run:

```bash
python examples/f32_linear.py
```

## Causal model-state memory

Recurrent, KV-cache, attention-cache, convolution, and hidden-intermediate tensors can now be captured as typed page-backed snapshots. Each snapshot binds a pinned ModelGround, NeuralGraphSpec, input-prefix SourceRef, realizer receipt, position, parent snapshot digest, and immutable model-specific runtime cursor. The append-only journal enforces compare-and-swap sequence updates; restore verifies the receipt and each 4 KiB content-addressed page while exposing bounded tensor-range and chunk reads.

The storage contract proves preservation of the captured bytes and their revision lineage. It does not by itself prove that a state is the correct output of a model transition; that requires a model-specific realizer and independent verifier.

See [Causal model-state memory](docs/model-state.md) and run:

```bash
python examples/model_state_roundtrip.py
```

## Native causal-runtime integration

An optional VL-I Qwen adapter maps native convolution-history and 128×128 gated-delta recurrent state into F64 CAS tensors. Its head-set path groups a configured set (up to all 48 value heads) into one position-bound snapshot and stages token advancement on clones; the live set is replaced only after all heads succeed and the group snapshot is committed. After a Structural Memory restart, the adapter reconstructs each native checkpoint and delegates final validation to the upstream restore method.

The integration includes protocol-level tests for single-head and grouped-head restart parity, plus rollback when one staged head fails. The CI fixture is deliberately synthetic; certification against the actual pinned VL-I/VL-64 trained-weight path remains a separate integration run.

See [VL-I Qwen state integration](docs/integrations/vli-qwen-state.md).

## Agent interoperability

Structural Vision can be connected to independent assistants, local models, and other MCP clients through an optional read-only Model Context Protocol server.

Install the optional adapter and start a local stdio server:

```bash
python -m pip install -e ".[agents]"
python -m structural_vision mcp
```

The peer interface exposes capability discovery and bounded structural inspection. It returns source-linked observation units, numeric features, relationships, deterministic latent projections, predictions, and attention targets. It does not open local paths, persist data, or execute realizers. See [Agent interoperability](docs/agent-interoperability.md) for client configuration, request semantics, limits, and the remote-transport security boundary. See [Shared structural state](docs/shared-structural-state.md) for portable peer contributions, deterministic merge, divergence handling, and explicit memory persistence.

For image inspection, install `.[agents,image]`. The optional MCP SDK is not required by the core package.

## First observation

Inspect a local file from the command line:

```bash
python -m structural_vision inspect path/to/file.csv
python -m structural_vision inspect path/to/page.html --modality html
python -m structural_vision inspect path/to/image.png --top-k 8
python -m structural_vision inspect path/to/unknown.bin --modality bytes
```

The CLI emits a JSON report containing the observation summary, latent-field dimensions, prediction residuals, and attention targets. Image inspection requires the optional Pillow dependency.

Use the API directly:

```python
from pathlib import Path

from structural_vision import StructuralVision, observe_payload

payload = Path("sample.csv").read_bytes()
observation = observe_payload(payload, source="sample.csv", modality="auto")

engine = StructuralVision(latent_dim=64)
result = engine.inspect(observation, top_k=5)

print(result.summary)
for target in result.attention.targets:
    print(target.unit_id, target.priority, target.reason)
```

Route bytes directly to the byte adapter:

```python
from structural_vision import StructuralVision
from structural_vision.adapters import BytesAdapter

observation = BytesAdapter(window_size=512).observe(
    b"repeated structure " * 100,
    source="memory-buffer",
)
result = StructuralVision().inspect(observation)
```

## Observation contract

An `Observation` contains:

- **ObservationUnit** — one inspectable region, element, row, cell, text segment, or byte window.
- **Features** — finite numeric measurements derived from that unit.
- **Position** — modality-neutral coordinates such as normalized x/y, depth, row/column, order, or byte offset.
- **Provenance** — source identity and an optional locator or byte range.
- **Relationship** — a directed, typed edge between two units.
- **Metadata** — bounded descriptive context kept separate from numeric feature projection.

The contract is intentionally small. An adapter can retain modality-specific information in metadata while exposing comparable numeric evidence through features and positions.

See [docs/architecture.md](docs/architecture.md) for the data model and processing stages.

## Continuous prediction and adaptation

The online observer treats each new unit as an event in a continuing process:

1. Predict the unit from the prior fast and slow traces.
2. Measure its residual against that prediction.
3. Route routine observations cheaply and direct unusual observations toward closer inspection.
4. Adapt the fast trace quickly and the slow trace cautiously.
5. Continue from the updated state.

The online observer updates incrementally after each feature projection. Its prediction and correction path is O(d) in latent dimension and keeps constant-size state per stream. Each receipt records encoding, prediction, adaptation, and total observer CPU nanoseconds.

```python
from structural_vision import OnlineObserver, observe_payload

# A source adapter produces an Observation; its units can be fed incrementally.
observation = observe_payload(b"alpha\nbeta\ngamma", source="stream.txt")
observer = OnlineObserver(dimension=64, stream_id="demo")

for unit in observation.units:
    step = observer.observe(unit)
    print(step.route, step.residual, step.latency.total_ns)

# Explicitly persist the online state in your own storage layer.
snapshot = observer.state_dict()
```

The *settled* marker records a configured run of low residual ratios under the observer's current feature projection and thresholds. See [Latency, prediction, and adaptation](docs/latency-and-adaptation.md).

The exact quotient module handles finite, total, deterministic state/action systems. It merges states precisely when their complete future observable behaviour agrees. Continuous latent geometry provides a separate, approximate representation.

## Research questions

The repository is organized around open questions:

1. **Latent geometry:** Can a shared latent field organize observations through discovered relationships, independent of source-native coordinates?
2. **Cross-modal structure:** Which features and relationships are genuinely reusable across modalities, and which require modality-specific encoders?
3. **Hierarchical observation:** How should coarse-to-fine units be created, merged, split, and revisited?
4. **Predictive learning:** Can predicting hidden structural representations produce better understanding than reconstructing raw input?
5. **Active perception:** Can the observer learn where to spend computation based on uncertainty, expected information gain, and task relevance?
6. **Epistemic versus representational failure:** Can the system identify whether a failure calls for prediction correction or an expanded latent basis?
7. **Memory:** Which discovered structures should persist, how should they be versioned, and how can they be reconstructed and verified?
8. **Evaluation:** What tests measure transfer across sources and isolate the contributions of format detection, feature design, and representation learning?


## Repository map

```text
src/structural_vision/
  adapters/       Modality-specific observation adapters
  models.py       Observation, unit, relationship, and result contracts
  contracts/      Source, representation, Ground, intention, and receipt contracts\n  data_ground.py  Finite byte Grounds and declared structural lenses\n  finite_observer.py  Source-bound finite Ground and exact observer workflow\n  storage.py      Content-addressed pages and range reads\n  memory.py       Immutable revisions, journal, checkpoints, and recovery\n  cache.py        Pure deterministic observer-result cache\n  realization.py Backend-neutral realizer protocol, Pareto routing, and verification
  latent.py       Deterministic latent-field baseline
  prediction.py  Contextual prediction and residuals
  streaming.py   Incremental predict-before-update observer
  quotient.py    Exact finite future-observation quotient
  attention.py   Active-inspection prioritization
  engine.py      End-to-end batch observer
  cli.py         Local-file inspection interface
tests/            Contract, adapter, and engine tests
examples/         Small reproducible examples
benchmarks/       Informational batch-versus-stream benchmark
docs/             Architecture, DataGround, realization, durable memory, contracts, roadmap, and SVG
.github/workflows/ Continuous integration
```

## Execution, data, and safety contracts

- The core processes supplied inputs locally; URL acquisition and downstream actions are controlled by the calling application.
- HTML markup is parsed as inert source data. Scripts, external resources, and link targets remain caller-controlled.
- Set input-size, parser, memory, and time budgets for untrusted or large sources.
- Features and latent vectors can retain source-identifying information. Handle inspection reports with the same care as their inputs.
- Residuals and route labels support prioritization and review. Production decisions require task-specific calibration, domain validation, and an evidence trail.
- The table adapter maps delimited text into table, row, column, and cell units.
- The image adapter maps multi-scale grayscale patches into spatial feature units.
- PDF byte streams enter through the byte adapter; semantic document extraction belongs in a dedicated adapter.

See [docs/system-contracts.md](docs/system-contracts.md) and [docs/latency-and-adaptation.md](docs/latency-and-adaptation.md).

## Development philosophy

The implementation should evolve through small, reviewable steps:

- Prefer explicit contracts over implicit conventions.
- Keep core interfaces dependency-light.
- Add a failing test before fixing a discovered defect.
- Record assumptions and experimental baselines.
- Preserve reproducibility and source provenance.
- Label each signal by its evidence type and validation level.
- Compare each learned component against the deterministic baseline.
- Let evidence change the architecture.



**Version:** 0.0.15 · **Research program:** structural perception through predictive observation

This project investigates perception as an internal observer that continuously builds, predicts, and refines structure from information.
