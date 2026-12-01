# Ecosystem consolidation roadmap

This roadmap consolidates the six companion repositories into one flagship architecture while preserving their independent evidence, implementations, and specialized roles.

## M0 — Source intake and architecture

<badge color="success">Completed</badge>

- [x] Enumerate the companion repositories visible under the flagship account.
- [x] Pin the source snapshots and inventory their package, documentation, and test structure.
- [x] Identify overlapping contracts: Ground, lenses, canonical identity, observer quotient, Hankel law, structural memory, costs, authority, and execution receipts.
- [x] Define the three-geometry architecture: capacity, observation, and realization.
- [x] Define the initial source-to-flagship placement map.
- [x] Establish composition-by-contract as the consolidation rule.

Deliverables: [Source inventory](source-inventory.md), [Architecture](architecture.md), [Decision 0001](decisions/0001-compose-by-contract.md).

## M1 — Canonical Ground and intention contracts

**Goal:** make the current Structural Vision Observation model the evidence layer for versioned, typed Grounds and task-specific observer intentions.

Deliver:

- [ ] Add immutable `SourceRef`, `RepresentationRef`, and `GroundRef` identities with canonical serialization and domain-separated digests.
- [ ] Add a validated `GroundSpec` matching the shared eight-part contract.
- [ ] Add a typed `LensSpec` and `TranslationContract` for source-to-representation mappings.
- [ ] Add `ObserverIntention` with projection, action alphabet, coordinate domain, horizon, cost ceiling, and authority requirements.
- [ ] Add typed epistemic outcomes and multidimensional `ResourceVector`.
- [ ] Add versioned `ObservationReceipt` that binds source, Ground, intention, result, evidence scope, witnesses, and realizer.
- [ ] Keep the existing `Observation` and adapter API stable while introducing the Ground layer above it.

**Acceptance tests**

1. Canonical identities are stable across key order, process restart, and supported language implementations.
2. Content changes, scope changes, schema changes, and revision changes produce distinct identities.
3. A source range receipt identifies exactly the observed range and its parent source.
4. Multiple candidate lenses remain explicit until an intention selects one.
5. Ground invariants, domains, observer projections, and transition declarations are validated at construction.
6. Receipt verification rejects identity substitution and unsupported evidence scope.

## M2 — Universal data Ground and structural lenses

**Goal:** let all inputs enter the same source-evidence and interpretation pipeline while preserving modality-specific structure.

Prioritize the portable `DataGround` and lens work from E-CPU and The Virtual Layer.

- [ ] Add a raw-byte Ground over `(Z/256Z)^n` with a bounded window and exact source digest.
- [ ] Add declared lenses for opaque bytes, unsigned integers, UTF-8, exact rational JSON, and IPv4 datagrams.
- [ ] Add round-trip and observation-equivalence contracts for each lens.
- [ ] Unify range-based data access with the existing provenance model.
- [ ] Add tensor and Safetensors header/range adapters from the model research.
- [ ] Add model architecture and neural operator graph adapters as separately typed views.
- [ ] Add conversion from each source-specific `Observation` into a source-linked Ground seed.

**Acceptance tests**

- Exact byte reconstruction for every reversible lens.
- Exact rational JSON normalization across integer and decimal forms.
- Explicit ambiguity where several lenses apply.
- Invalid, incomplete, oversized, or contradictory ranges produce typed refusals.
- Tensor metadata and tensor payload bytes carry separate identities and scopes.
- All resulting units retain source coordinates and provenance.

## M3 — Mathematical observer engine

**Goal:** expose the existing mathematical research as a common set of observer and navigation algorithms.

Prioritize:

1. Exact finite future-observation quotient and shortest distinguishing words.
2. Observer-relative finite-horizon quotient and action-sufficiency tests.
3. Affine observable quotients over prime fields.
4. Exact rational weighted Hankel realization and residual geometry.
5. Counterexample-guided basis and observer refinement.
6. Cost-aware active measurement and predictive description selection.
7. Typed obstruction and diagnostic-to-constraint translation.

Additional domain libraries—projective geometry, Hodge structures, sheaves, symplectic transfer, SAT, and nonlinear operator Ground construction—enter as optional mathematics modules behind the same result and resource contracts.

**Acceptance tests**

- Finite quotient producer and independent verifier agree on exhaustive finite systems.
- Every claimed merge has a future-equivalence argument; every split has a distinguishing witness.
- Affine quotient identities hold exactly over the declared field.
- Hankel realizations reproduce all supplied training and challenge traces exactly.
- Counterexamples expand the basis and are retained as replayable artifacts.
- Finite-horizon evidence remains distinct from all-horizon or infinite claims.
- Every result includes arithmetic, preparation, verification, and memory costs.

## M4 — Structural memory and replay

**Goal:** give observations, Grounds, learned descriptions, and accepted results a durable, revisioned history.

Converge E-CPU Structural Memory and The Virtual Layer's persistent storage mechanisms into one chosen authority.

- [ ] Select the canonical page store, content-addressed object format, and journal encoding.
- [ ] Store immutable Ground specs, certificates, observation receipts, and experiment artifacts.
- [ ] Add append-only event journaling, atomic checkpoints, immutable revisions, and explicit parent links.
- [ ] Add CAS admission and stale-revision protection.
- [ ] Add deterministic restore and replay across process restart.
- [ ] Add migration readers for predecessor Structural Memory and page-store formats.
- [ ] Make cache admission depend on source identity, pure transition contract, observer intention, and evidence scope.

**Acceptance tests**

- Crash at every write/commit boundary and verify deterministic recovery.
- Checkpoint/restore equivalence with uninterrupted execution.
- Journal hash-chain integrity and tamper rejection.
- Immutable revisions and parent lineage.
- CAS conflict and stale-write refusal.
- Content-addressed page corruption and range substitution rejection.
- Cached result reused only under an identical source, intention, Ground, and realizer contract.
- Memory and I/O costs are included in operation receipts.

## M5 — Realization and execution backends

**Goal:** make Ground navigation independent of a particular host while retaining receiver-owned execution authority.

- [ ] Define the realizer protocol: capability declaration, accepted contracts, execute, verify, resource receipt, checkpoint, and recovery.
- [ ] Add the pure Python reference realizer.
- [ ] Integrate The Virtual Layer's Rust `vl-core` as an optional native realizer.
- [ ] Integrate the import-free WASM build and verify its module contract.
- [ ] Add optional CUDA/accelerator adapters with explicit numerical precision and fallback semantics.
- [ ] Connect E-CPU MailCPU/HeadlessOS/Hypervisor as a separate stateful and distributed realizer.
- [ ] Preserve VL-64 as a constrained profile with the same source and observer contracts.
- [ ] Add backend selection by feasibility and Pareto cost, followed by result verification.

**Acceptance tests**

- Differential parity across backends for exact deterministic operations.
- Typed precision and error-enclosure reports for approximate numerical paths.
- Resource budgets enforced before execution and at commit.
- Authority and effect policy checked by the receiving realizer.
- No backend can upgrade an epistemic result merely by producing a receipt.
- Recovery and placement changes preserve semantic identities and accepted state.

## M6 — Model and learned-system Grounds

**Goal:** apply the unified observer to model weights, neural graphs, causal state, and model behavior.

Use VL-I as the domain research source and VL-64/E-CPU/The Virtual Layer as realization sources.

- [ ] Add model source identity, architecture identity, parameter-snapshot identity, and execution identity.
- [ ] Add pinned model config, tokenizer, graph, tensor index, and bounded parameter-range adapters.
- [ ] Add a neural operator graph Ground with explicit tensor dependencies and operator semantics.
- [ ] Add qualified numerical model realizers with independent reference comparisons.
- [ ] Add causal-state and KV/recurrent-state page identities and checkpoint memory.
- [ ] Add trained-result memory scoped by model, source bytes, input, intention, precision, and output contract.
- [ ] Add observer-relative neural future quotients with finite action alphabets and declared horizon.
- [ ] Add description-native generative Grounds as a distinct experiment family from source-checkpoint fidelity.
- [ ] Measure generation quality, exactness, latency, memory, bytes read, arithmetic work, and recovery together.

**Acceptance tests**

- Source metadata and parameter bytes have independent provenance.
- Missing parameter ranges remain explicit unresolved dependencies.
- Model graph claims are checked against supported operator schemas.
- Trained behavior is compared against a separate reference implementation.
- Synthetic fixtures, partial operators, full-layer execution, and full-model execution receive distinct labels.
- Cached trained results require exact identity matches.
- Description-native behavior is tested on held-out intentions and compared with template/null baselines.

## M7 — Unified workbench and release discipline

**Goal:** provide one Structural Vision interface for observing, interpreting, predicting, navigating, remembering, verifying, and realizing.

- [ ] Unify the CLI while preserving source-specific subcommands.
- [ ] Add an experiment manifest format with seed, source, Ground, intention, code revision, realizer, costs, and outputs.
- [ ] Publish source provenance for imported modules and data formats.
- [ ] Run a cross-version Python CI matrix, Lean CI, Rust/WASM CI, and optional accelerator jobs.
- [ ] Add end-to-end benchmark families spanning bytes, documents, tables, images, finite systems, signals, and model graphs.
- [ ] Publish capability matrices generated from tests and conformance results.

## First vertical slice — evidence to an exact observer result

This is the first integration target because it composes the existing Structural Vision observer with the smallest useful subset of the companion research:

```text
caller-supplied bytes
  -> SourceRef + bounded DataGround
  -> one or more declared lenses
  -> Structural Vision Observation
  -> finite deterministic Ground
  -> ObserverIntention (selected output projection)
  -> exact future-observation quotient
  -> independently verified quotient receipt
  -> optional persistent memory entry
```

The slice should use:
- Structural Vision byte and JSON observations;
- the DataGround lens contract from E-CPU/The Virtual Layer;
- the finite future quotient and shortest witness mechanism from Structural Vision/VL-Buildout;
- the observer-intention quotient contract from E-CPU INTENT-001;
- the formal preservation and fiber results from VL-Math/VL-Buildout.

The first result should demonstrate that the same finite source Ground can produce different exact quotients for different observer intentions, while retaining one source identity and replayable evidence.

## Ordering rules

- M1 precedes new data-lens and memory work because all later artifacts depend on stable identities.
- M2 and M3 may proceed in parallel after the Ground/lens contracts stabilize.
- M4 consumes the canonical identity, certificate, and receipt schemas from M1–M3.
- M5 consumes the realizer protocol and evidence contracts.
- M6 consumes the same Ground, memory, and realization interfaces; its specialized numerical work remains modular.
- M7 consolidates user-facing operations after conformance suites are stable.
