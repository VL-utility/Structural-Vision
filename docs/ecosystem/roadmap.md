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

- [x] Add immutable `SourceRef`, `RepresentationRef`, and `GroundRef` identities with canonical serialization and domain-separated digests.
- [x] Add a validated `GroundSpec` matching the shared eight-part contract.
- [x] Add typed `LensSpec` declarations; paired source/target translation execution is an M5 realizer contract.
- [x] Add `ObserverIntention` with projection, action alphabet, coordinate domain, horizon, cost ceiling, and authority requirements.
- [x] Add typed epistemic outcomes and multidimensional `ResourceVector`.
- [x] Add versioned `ObservationReceipt` that binds source, Ground, intention, result, evidence scope, witnesses, and realizer.
- [x] Keep the existing `Observation` and adapter API stable while introducing the Ground layer above it.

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

- [x] Add a raw-byte Ground over `(Z/256Z)^n` with a bounded window and exact source digest.
- [x] Add declared lenses for opaque bytes, unsigned integers, UTF-8, exact rational JSON, and IPv4 datagrams.
- [x] Add round-trip and observation-equivalence contracts for each lens.
- [ ] Unify range-based data access with the existing provenance model.
- [ ] Add tensor and Safetensors header/range adapters from the model research.
- [ ] Add model architecture and neural operator graph adapters as separately typed views.
- [x] Add conversion from byte `Observation` into a source-linked DataGround view.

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
2. [x] Observer-relative finite-horizon quotient and action-sufficiency tests for finite deterministic Grounds; neural Ground composition remains in M6.
3. [x] Exact affine observable quotients over prime fields, including action-dependent bias projection and source-bound Ground receipts.
4. [x] Exact all-state rational weighted residual geometry over finite deterministic Grounds.
5. [x] Ground-guided rational Hankel prefix/suffix refinement for finite weighted Grounds, with exact all-word equivalence, shortest distinguishing words, and UNKNOWN on budget exhaustion or stall.
6. [x] Bounded exact minimum-cost affine sensor subset selection against a required observable target; general online active measurement and predictive description selection remain open.
7. [x] Typed affine observation non-factorization witnesses and necessary sensor-acquisition constraints; generalized diagnostics for other Ground families remain open.
8. [x] Exact sparse polynomial Koopman observer closure for declared nonlinear finite-field Grounds, with feature/term/work budgets and source-bound receipts; black-box law discovery and online nonlinear refinement remain open.
9. [x] Exact bounded-degree polynomial action identification from source-bound transition traces, including complete coefficient nullspaces, rank-complete recovery-query bases, distinguishing inputs, epistemic receipts, and unique-only candidate Ground materialization; unrestricted black-box law discovery remains open.
10. [x] Exact minimum-cost shared action/state acquisition over a bounded declared candidate set, jointly completing every output-coordinate coefficient rank with one successor-vector acquisition per action/state; global carrier-wide acquisition optimization and executing external measurements remain open.

Additional domain libraries—projective geometry, Hodge structures, sheaves, symplectic transfer, SAT, and nonlinear operator Ground construction—enter as optional mathematics modules behind the same result and resource contracts.

**Acceptance tests**

- Finite quotient producer and independent verifier agree on exhaustive finite systems.
- Every claimed merge has a future-equivalence argument; every split has a distinguishing witness.
- Affine quotient identities hold exactly over the declared field.
- Hankel realizations reproduce all supplied training and challenge traces exactly.
- Counterexamples expand the basis and are retained as replayable artifacts.
- Finite-horizon evidence remains distinct from all-horizon or infinite claims.
- Every result includes arithmetic, preparation, verification, and memory costs.

**M1 delivered:** all Python contract types and identity tests are merged. Cross-language serialization vectors and paired translation execution are scheduled with M5.

**M2 delivered in the first vertical slice:** bounded raw-byte Grounds, five typed lenses, source-linked byte observations, rational JSON, and exact lens tests are merged. Remote tensor/Safetensors acquisition and model graph lenses remain scheduled with M6.

**M3 now includes exact finite future-observation quotients (all-horizon and bounded-horizon), all-state rational weighted residual geometry, Ground-guided finite-window WFA refinement challenged by an exact all-word verifier, prime-field affine observer quotients, bounded exhaustive sensor selection, dual non-factorization diagnostics, and sparse polynomial Koopman closure for declared nonlinear finite-field Grounds. The Lean kernel formalizes quotient preservation, bounded-horizon layer transitions, residual-coordinate commuting, affine source/quotient transition commutation with biases, affine obstruction-to-non-factorization, and linearity of nonlinear Koopman pullback. Bounded-degree exact finite-field law identification from admitted traces and minimum-cost shared acquisition planning over an explicit candidate set are now implemented, while unrestricted black-box nonlinear law discovery, carrier-wide active measurement optimization, measurement execution, and neural-Ground observer composition remain open.

## M4 — Structural memory and replay

**Goal:** give observations, Grounds, learned descriptions, and accepted results a durable, revisioned history.

Converge E-CPU Structural Memory and The Virtual Layer's persistent storage mechanisms into one chosen authority.

- [x] Select the canonical page store, content-addressed object format, and journal encoding.
- [x] Store immutable Ground specs and observation receipts through typed memory helpers.
- [x] Add append-only event journaling, atomic checkpoints, immutable revisions, and explicit parent links.
- [x] Add compare-and-swap revision updates and stale-head protection.
- [x] Add deterministic restore and full journal replay across process restart.
- [x] Import The Virtual Layer's `vl.store` PersistentStructuralMemory JSONL v1 and DiskPageSpace M1 `.vlpage` format into current CAS with explicit old-to-new page identity mapping.
- [x] Archive E-CPU's `mailcpu-checkpoint-v1`, `mailcpu.structural-memory-registry.v1`, hash-chained EventJournal, and `structural_memory_page_backing` v1 descriptors; preserve journal anchors and pinned references without implicit host-policy admission.
- [x] Make deterministic cache admission depend on source, representation, Ground, intention, realizer, operation contract, and evidence scope.

**Acceptance tests**

- [x] Inject crashes at page/object/journal/checkpoint persistence boundaries and verify deterministic recovery through software fault injection. This validates the modeled atomic-replacement and journal/checkpoint transitions; it does not claim physical power-loss or storage-device failure coverage.
- [x] Checkpoint/restore equivalence with uninterrupted execution.
- [x] Journal hash-chain integrity and tamper rejection.
- [x] Immutable revisions and parent lineage.
- [x] CAS conflict and stale-write refusal.
- [x] Content-addressed page corruption, manifest-length, and range checks.
- [x] Cached result reused only under an identical source, representation, intention, Ground, realizer, operation contract, and evidence scope.
- [x] Add measured, digest-bound operation receipts for application-visible page/object/journal/checkpoint bytes and I/O operations, journal replay, object/checkpoint verification, and recovery work. Physical device-sector I/O and memory high-water allocation remain outside this accounting boundary.

**Implementation:** `storage.py`, `memory.py`, `legacy_migration.py`, `cache.py`, `tests/test_memory.py`, `tests/test_memory_crash_recovery.py`, and `tests/test_legacy_memory_migration.py`. Crash recovery, operation receipts, and both predecessor import families are documented in [Durable structural memory](../memory.md).

## M5 — Realization and execution backends

**Goal:** make Ground navigation independent of a particular host while retaining receiver-owned execution authority.

- [x] Define the realizer protocol: capability declaration, accepted operations, estimate, execute, resource receipt, and checkpoint/recovery.
- [x] Define a separate verifier protocol with its own identity, supported operation set, checkpoint, and restore contract.
- [x] Add the pure Python finite-observer realizer and product-state BFS verifier.
- [x] Add an optional native realizer for the pinned `vl-core` periodic-ring Rule 90 C ABI; this is a kernel-level conformance slice, not a claim that the full Rust core implements the finite-observer quotient protocol.
- [ ] Expand native integration to additional `vl-core` operators and Grounds through separately verified operation contracts.
- [ ] Integrate the import-free WASM build and verify its module contract.
- [ ] Add optional CUDA/accelerator adapters with explicit numerical precision and fallback semantics.
- [ ] Connect E-CPU MailCPU/HeadlessOS/Hypervisor as a separate stateful and distributed realizer.
- [ ] Preserve VL-64 as a constrained profile with the same source and observer contracts.
- [x] Add feasibility filtering, componentwise Pareto selection, and result verification.

**Acceptance tests**

- [x] Differential parity between the pinned Rust Rule 90 kernel and an independent stepwise Python verifier, under the same source/Ground/intention contract.
- [ ] Extend differential parity across Python, Rust, WASM, and accelerator backends for additional exact deterministic operations.
- [ ] Typed precision and error-enclosure reports for approximate numerical paths.
- [x] Resource estimates are checked before execution; execution and verifier latency are checked against the intention budget.
- [ ] Receiver-owned authority and effect policy for stateful and external operations.
- [x] Separate verifier identity is bound to the selected realizer and its requested operation.
- [x] Source, Ground, intention, selected realizer, representation, output digest, and receipt integrity are verified.
- [x] Registry checkpoints bind exact backend/verifier identities, validate all snapshots, and then delegate restoration.
- [ ] Recovery and placement changes preserve semantic identities and accepted state across heterogeneous hosts.

**Implemented protocol:** `realization.py`, `vlcore.py`, `tests/test_realization.py`, `tests/test_vlcore_native.py`, `.github/workflows/vl-core-native.yml`, `docs/realization.md`, and `examples/realization.py`. The Python finite-observer path remains the quotient reference; the optional native Rule 90 kernel is a separately scoped parity target.

## M6 — Model and learned-system Grounds

**Goal:** apply the unified observer to model weights, neural graphs, causal state, and model behavior.

Use VL-I as the model-domain research source and VL-64/E-CPU/The Virtual Layer as acquisition and realization sources.

### M6-A — Pinned model files and tensor addressability

- [x] Add model ID, immutable revision, model-file path, file-size, and partial header-capture identities.
- [x] Parse bounded Safetensors headers with duplicate-key and malformed-JSON rejection.
- [x] Build typed tensor descriptors with dtype, shape, relative offsets, absolute file coordinates, and model-file identity.
- [x] Validate known dtype/shape bit sizes, byte alignment, range bounds, non-overlap, and full buffer coverage.
- [x] Keep unknown dtype ranges addressable while marking numerical interpretation unresolved.
- [x] Convert supplied bounded tensor windows into `OBSERVED_RANGE` DataGround objects; verified-range scope is reserved for acquisitions with inclusion/authenticity evidence.
- [x] Persist ModelGroundSpec records and tensor windows through Structural Memory CAS pages.
- [x] Add an offline commit-pinned Hugging Face snapshot importer for config, tokenizer, auxiliary metadata, Safetensors indexes, and multi-shard header captures; reconcile every index tensor-to-shard mapping against parsed headers and persist complete metadata/header evidence in CAS.

### M6-B — Neural architecture Grounds

- [x] Add a typed neural operator graph with node schemas, tensor dependencies, operator semantics, and explicit unresolved operators.
- [x] Add versioned architecture-family contracts for dense FFN, hybrid linear attention, MoE routing, and multimodal subgraphs; require explicit ModelGround claims, output-reachable graph patterns, and tensor-bound parameter values, with partial/conflict/unresolved/ambiguous outcomes.
- [x] Bind each graph to the matching ModelGround v2 file and actual tensor descriptor identities.
- [x] Add independently checked graph-lift and source-range evidence receipts; complete parameter covers remain scope-preserving, and declared operator semantics are not certified.

### M6-C — Numerical and causal realization

- [x] Add complete tensor streams from bounded observed windows with exact coordinate coverage, gap/overlap rejection, bounded range reads, and digest identities.
- [x] Add a narrow F32 linear candidate realizer with explicit little-endian, row-major, finite-value, and shape semantics.
- [x] Add a separate exact-rational verifier that reconstructs binary32 operands as dyadic rationals and performs round-to-nearest-even conversion independently.
- [x] Bind observed parameter stream digests into the ObserverIntention so parameter-window substitution changes request identity.
- [x] Add row-tiled F32 linear execution: stream one bounded weight row at a time; candidate uses `math.fsum` over binary64 products, while the independent verifier computes exact dyadic-rational dot products and rounds once to binary32 ties-to-even.
- [x] Add a bounded BF16 linear candidate with an independent exact-rational verifier and one final round-to-nearest-even BF16 output conversion. The candidate may be rejected when binary64 summation loses a term that changes the exact BF16 rounding decision.
- [x] Add a separately versioned F16 linear candidate with independent exact-rational verification, binary16 round-to-nearest-even conversion, and an explicit rejection test for binary64 midpoint double-rounding.
- [x] Consolidate binary16, bfloat16, and binary32 exact encoding/decoding into one immutable format-described codec, while retaining dtype-specific public wrappers and operator semantics.
- [x] Add ordered exact-rational, binary32/binary64 fused, and binary32/binary64 separate dot-product accumulation policies, with a distinct bias initialization and output-conversion boundary.
- [x] Bind qualified accumulation policies to declared neural linear node semantics, with the original operator law and policy ID included in the node and graph identities.
- [x] Execute graph-bound accumulation policies over source-bound F32 input and parameter windows, with one-row streaming, final F32 RNE conversion, a policy-bound receipt, and an independently implemented ordered verifier.
- [x] Add an optional native scalar `vl-core` F32 executor for ordered binary32/binary64 FMA and separate modes, with versioned C ABI, full library SHA-256 identity, bounded row calls, and independent rational differential verification.
- [ ] Independently compare selected accumulation policies against real framework/device kernels and qualify each matching backend separately.
- [ ] Add qualified numerical model realizers for additional dtypes and operators, with independent reference comparisons.
- [x] Add typed recurrent, KV-cache, attention-cache, convolution, and hidden-intermediate state tensors as immutable CAS-page-backed snapshots.
- [x] Bind state payload, input-prefix identity, model/graph Ground, realizer receipt, position, parent snapshot, and immutable runtime cursor into the memory contract.
- [x] Add compare-and-swap sequence revisions, restart restoration, page-by-page digest verification, and bounded state range/chunk reads.
- [x] Add an optional VL-I Qwen selected-head adapter that stores native convolution/recurrent tensors, native checkpoint digest, head ID, position, genesis, and causal chain.
- [x] Add protocol-fixture resume parity: compare the next native observation and complete next-state checkpoint after a Structural Memory restart.
- [x] Add one-position multi-head snapshots with per-head native checkpoint digests, recurrent/convolution pages, and shared model/index identity.
- [x] Add staged all-head token advancement: failed head execution or failed persistence leaves the caller's live mapping unchanged.
- [x] Add exact initial-checkpoint and next-output/next-state parity for a declared multi-head subset.
- [ ] Run the adapter with all 48 heads against the actual pinned VL-I/VL-64 Qwen trained-weight source and independently initialized qualified navigators.
- [ ] Extend the actual Qwen integration from one selected Gated DeltaNet head to all 48 heads, the complete layer/FFN, and full model logits/generation.
- [ ] Add trained-result memory scoped by model, source bytes, input, intention, precision, and output contract.
- [ ] Add observer-relative neural future quotients with finite action alphabets and declared horizon.
- [ ] Add description-native generative Grounds as a distinct experiment family from source-checkpoint fidelity.
- [ ] Measure generation quality, exactness, latency, memory, bytes read, arithmetic work, and recovery together.

**M6-A implementation:** `model_ground.py`, `huggingface_snapshot.py`, `memory.py`, `tests/test_model_ground.py`, `tests/test_huggingface_snapshot.py`, `docs/model-grounds.md`, `examples/model_ground.py`, and `examples/huggingface_snapshot_import.py`.

**M6-B implementation:** `neural_graph.py`, `architecture_families.py`, `graph_evidence.py`, typed graph-lift receipt methods in `memory.py`, `tests/test_neural_graph.py`, `tests/test_architecture_families.py`, `tests/test_graph_evidence.py`, `docs/neural-graphs.md`, `examples/neural_graph.py`, and `examples/graph_lift_evidence.py`.

**M6-C implementation:** `tensor_stream.py`, `binary_float.py`, `accumulation.py`, `policy_linear.py`, `vlcore_policy_linear.py`, `f32_linear.py`, `bf16_linear.py`, `f16_linear.py`, `tests/test_tensor_stream.py`, `tests/test_binary_float.py`, `tests/test_accumulation.py`, `tests/test_policy_linear.py`, `tests/test_f32_linear.py`, `tests/test_bf16_linear.py`, `tests/test_f16_linear.py`, `docs/tensor-streams.md`, `docs/binary-float-codecs.md`, `docs/accumulation-policies.md`, `docs/policy-linear.md`, `docs/f32-linear.md`, `docs/bf16-linear.md`, `docs/f16-linear.md`, `examples/policy_linear.py`, `examples/f32_linear.py`, `examples/bf16_linear.py`, `examples/f16_linear.py`, and `examples/accumulation_policies.py`. The optional native backend is implemented by `VL-utility/The-Virtual-Layer` `vl-core` and pinned by exact source revision; it is not a framework/accelerator parity claim. Both candidates stream row-major weight matrices; BF16 uses an exact-rational dot-product contract and a separately bounded candidate/verifier pair.

**M6-D implementation:** `model_state.py`, typed methods in `memory.py`, `tests/test_model_state.py`, `docs/model-state.md`, and `examples/model_state_roundtrip.py`. Snapshot v2 binds an immutable runtime cursor in addition to typed tensor pages, receipt, and causal parent lineage.

**M6-E implementation:** `integrations/vli_qwen.py`, `tests/test_vli_qwen_state_adapter.py`, and `docs/integrations/vli-qwen-state.md`. The deterministic protocol fixture verifies single-head and grouped-head storage restart, staged all-or-nothing advancement, and next-step parity; actual all-48-head pretrained-weight Qwen parity remains a separate integration gate.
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
