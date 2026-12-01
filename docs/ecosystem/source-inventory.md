# Ecosystem source inventory

**Inventory date:** 2026-11-30  
**Target:** `VL-utility/Structural-Vision`  
**Method:** default-branch tree inspection, README review, selected source/document review. This is an architecture intake, not a fresh execution of every upstream test suite.

Structural Vision now has six companion research repositories available under the flagship account. They form a coherent body of work across mathematical foundations, structural observation, generative memory, execution, and model operation.

## Repository map

| Source repository | Main contribution | Inventory snapshot | Recommended role |
|---|---|---:|---|
| [VL-Math](https://github.com/VL-utility/VL-Math) | Lean kernel for structures, representations, observers, and representation transformations | 22 files · commit `5fc3c6a38f4f1f04a2b7b194564bf7d2c28c4ef4` | Formal foundations for shared Structural Vision contracts |
| [VL-Buildout](https://github.com/VL-utility/VL-Buildout) | Exact mathematics for observers, quotients, weighted Hankel realizations, counterexample refinement, sheaves, algebra, costs, and structural memory | 103 files · commit `aa0e13dc0efefa0bbb9e7b5052ee7cd8f615d16d` | Mathematical and algorithmic library |
| [E-CPU](https://github.com/VL-utility/E-CPU) | Computational Grounds, data lenses, law certification, structural memory, intention-formed processors, MailCPU runtime, Hypervisor, and distributed fabric | 1,030 files · 211 docs · 309 test/fixture paths · commit `dc359d8f9e4f1f29fef7de4ee9ff51e3f63fe145` | Full computational realization and authority backend |
| [The-Virtual-Layer](https://github.com/VL-utility/The-Virtual-Layer) | Cross-platform Python/Rust/WASM substrate, Ground and IR contracts, persistent storage, exact Hankel methods, authority, verifiers, and CPU/GPU adapters | 76 files · commit `72a4001badcb7adedd5fafb7c23fabd34fddf869` | Portable runtime and backend reference |
| [VL-64](https://github.com/VL-utility/VL-64) | Bounded 65,536-byte virtual-layer runtime, observed-byte Grounds, compact algebraic operators, model addressing, and constrained navigation | 328 files · 37 docs · 164 experiment paths · 80 test paths · commit `e3242bcf5cb51bd54b3b195f4b2148128169380d` | Small-footprint profile and constrained realization target |
| [VL-I](https://github.com/VL-utility/VL-I) | Model Grounds, neural graph and tensor observation, pretrained range memory, causal-state memory, observer quotients, and description-native model research | 415 files · 74 docs · 67 examples · 60 experiment paths · 79 test paths · commit `9ccd0efa3037da6f5709ffd0865a517a2f3c9a65` | Model and learned-system integration domain |

File counts describe the inspected default-branch Git trees. Test/fixture path counts are inventory counts, not test-pass counts. Commit identifiers pin the source snapshots used for this intake; future imports must record their own exact source commit.

## 1. VL-Math — formal representation kernel

**Current shape:** Lean 4 project pinned to Lean 4.36.0 and Mathlib 4.36.0, with a formal CI workflow. The current core contains:

- `Structure`: a carrier type.
- `Representation`: a code type and an encoding from the carrier.
- `Observer`: an observation map from representation codes to an observer-specific view.
- `RepresentationTransformation`: an encoding-compatible map between two representations.

The first theorem family establishes that an encoding is injective exactly when every unrestricted source predicate can be represented as a predicate over codes. Observer results then distinguish information erased by representation from information erased by an observer. Compatible injective code transformations preserve faithfulness.

**Integration value:** These definitions provide a small formal vocabulary for the distinction between source structure, representation, and observer. They should become the formal kernel for Structural Vision's corresponding contracts.

**Placement:** `formal/VLMath/` or a carefully synchronized Lean library under Structural Vision. Preserve the original proofs and Lean toolchain. Extend the carrier-level core only when concrete Structural Vision constructions require additional operations, relations, or signatures.

## 2. VL-Buildout — exact observer mathematics

**Current shape:** a dependency-light Python package `vl_observer`, tests, research notes, and a separate Lean project.

Major capability groups:

- Exact rational and prime-field linear algebra; projective geometry, exact Gaussian-rational Hodge projectors, and algebraic-cycle span certificates.
- Cellular sheaves, cochains, higher cohomology, harmonic representatives, and explicit Fredholm obstruction witnesses.
- Finite future-observation quotients, finite-horizon task quotients, affine observable quotients over GF(p), contextual operation monoids, and action-policy refinement.
- Rational Hankel evidence, weighted observer realizations, exact residual-space closure, and counterexample-guided refinement.
- Signal and communication observers, vector clocks, host identity, bandwidth-delay capacity, spectral fusion, and anomaly sensors.
- Pareto resource navigation, typed epistemic outcomes, diagnostic-to-constraint adapters, solution-space generation, durable experiment specifications, deterministic replay, and append-only structural memory.
- Lean proofs for observer quotients, action sufficiency, fiber factorization, and Ground transformation preservation.

**Integration value:** This is the strongest source for reusable observer algorithms and exact mathematical tests. The immediate candidates are the exact quotient, affine quotient, weighted Hankel realization, counterexample refinement, cost vector, epistemic result types, and deterministic experiment/replay interfaces.

**Placement:** `structural_vision.math`, `structural_vision.observers`, and `structural_vision.experiments`, with formal proofs under `formal/`. Specialized projective/Hodge/sheaf work should remain an optional mathematical domain package until a vision task requires it.

## 3. E-CPU — generative Grounds and computational realization

**Current shape:** a large Python/MailCPU system with extensive specifications, examples, experiments, tests, and GitHub workflows.

Major capability groups:

- **Data Ground:** finite byte windows as exact elements of `(Z/256Z)^n`; declared lenses for opaque bytes, integer encodings, UTF-8, exact JSON/rational values, and IPv4 datagrams; source-range provenance and translation comparisons.
- **Ground and law model:** typed computational state spaces, transition laws, invariants, observers, coordinate systems, direct navigation, inverse navigation, and law certification.
- **Structural Memory:** immutable, content-addressed generator descriptions with context, witness certificates, revisions, staged proposals, admission, and guarded reads.
- **Observer and intention machinery:** observation receipts, active acquisition, observer-relative quotient formation, predictive description selection, and cost-aware navigation.
- **Execution:** computation DAGs, program dataflow, instruction interpreter, HeadlessOS, MailCPU, virtual memory, journal/checkpoint recovery, and typed I/O.
- **Authority and realization:** Hypervisor arbitration, effect ledgers, capability checks, observer-hosts, evidence-path resolution, placement, quorum, communication, and federated computational fabric.
- **Model interfaces:** Hugging Face model Grounds, model-weight Grounds, pretrained layer realization, model-to-graph bridges, and VL-I integration experiments.

**Integration value:** E-CPU supplies the most complete generative-computation and operational authority model. Its finite data interpretation and observer-formed processor are particularly relevant to the first Structural Vision vertical slice. Structural Memory and receipt/journal mechanics are important for durable observation history.

**Placement:** Generic data-lens and Ground contracts belong in Structural Vision. MailCPU, HeadlessOS, Hypervisor, network fabric, and effectful execution should remain a distinct realizer/backend with an explicit adapter. Structural Vision should not create a second competing virtual operating system.

## 4. The Virtual Layer — portable runtime and realizers

**Current shape:** a compact multi-language workspace with a Python control plane, zero-dependency Rust core, import-free WASM build, CLI, standalone cross-language verifiers, domain adapters, and tests.

Major capability groups:

- Shared Ground specification, exact coordinate frames, Pareto cost vectors, typed epistemic admissions, and canonical digests.
- Data Ground with partial typed lenses and round-trip verification.
- Exact law, nonlinear, causal, symplectic, sheaf, and Hankel tools.
- Persistent 4 KiB content-addressed pages, atomic writes, persistent Structural Memory, range indexing, and a monotonic CAS register.
- VL-IR task representation and resource-aware routing among CPU, Rust, WASM, and optional CUDA implementations.
- Receiver-owned Hypervisor, write-ahead effect ledger, Ed25519 identity/quorum utilities, and standalone auditors.
- Linux networking, RV32IM lifting, algebraic/SAT adapters, model inference adapters, and CUDA kernels.

**Integration value:** This is the strongest candidate for a reusable, portable realization substrate. Its Ground/IR/cost/authority contracts should be compared against E-CPU and VL-Buildout and then adopted as one canonical contract set. The Rust and WASM components should be optional execution backends behind Structural Vision interfaces.

**Placement:** `structural_vision.realizers` and optional native build targets. Keep Rust/WASM/CPU/GPU implementation details outside the pure-Python observation core.

## 5. VL-64 — constrained runtime profile

**Current shape:** a Python standard-library package constrained to a 65,536-byte source budget, with a compact micro-kernel, algebraic operators, substrate/page-space utilities, model-addressing experiments, docs, and tests.

Major capability groups:

- Observed snapshots lifted into candidate byte views and evaluated against held-out transitions.
- Deterministic law families and affine/GF(2) composition for fast coordinate navigation.
- Observer intentions, explicit output projections, and future-state navigation.
- Copy-on-write pages, content digests, bounded tensor-range observation, and standalone model seeds.
- Model architecture and operator research, including hosted pretrained model paths.
- Compact verification and CLI interfaces.

**Integration value:** VL-64 is both a source of small, sharp utilities and a valuable constrained deployment target. Its byte-budget requirement is a profile constraint, not a limit for Structural Vision's flagship architecture.

**Placement:** extract portable byte, affine, and observer utilities into shared modules with parity tests. Keep `vld` as a minimal runtime profile that consumes the same contracts.

## 6. VL-I — model and causal research

**Current shape:** a Python package `vli`, formal/experiment material, and a large collection of model-specific and observer research.

Major capability groups:

- Model-source identity, architecture identity, parameter-snapshot identity, and execution identity.
- Model Ground construction from source metadata, tensor schemas, Safetensors ranges, and typed neural operator graphs.
- Pretrained range memory, verified trained-result memory, and immutable causal checkpoints.
- Token-conditioned laws, generative operators and responses, learned morphology, constructive data Grounds, and intention-state spaces.
- Counterfactual causal navigation, exact computational-state quotients, finite-horizon observer-future equivalence, and source-Hankel discovery/refinement.
- Connectome/hidden-manifold experiments, adaptive observer navigation, model parity experiments, and description-native operation research.

**Integration value:** VL-I provides the model-specific use cases that will stress the shared observer architecture: high-dimensional tensor sources, partial parameter pages, model graph semantics, causal state, large-scale memory, and observer-relative future equivalence.

**Placement:** `structural_vision.adapters.models`, `structural_vision.domains.neural`, and model experiment suites. Preserve source and trained-snapshot identity separately from candidate Grounds and derived model behavior.

## Cross-repository overlap requiring one canonical implementation

| Concern | Current sources | Consolidation rule |
|---|---|---|
| Ground descriptor | E-CPU, The Virtual Layer, VL-64, VL-I, VL-Buildout | One versioned canonical schema, with source-specific import/export adapters |
| Canonical identity and hashing | E-CPU, The Virtual Layer, VL-64, VL-I | One domain-separated canonicalization implementation and cross-language vectors |
| Data lenses | E-CPU, The Virtual Layer, VL-64 | One typed lens contract; separate lens implementations, common round-trip and evidence tests |
| Structural memory / CAS | E-CPU, The Virtual Layer, VL-I | One storage authority and immutable revision model; adapters for predecessor formats |
| Observer quotient | Structural Vision, VL-Buildout, E-CPU, The Virtual Layer, VL-I, VL-64 | One generic finite observer contract; multiple algorithms share a verifier |
| Hankel discovery | VL-Buildout, The Virtual Layer, VL-I | One rational weighted-observer interface and common witness format |
| Cost and epistemic result | VL-Buildout, The Virtual Layer, E-CPU | One dimensional resource vector and typed outcome vocabulary |
| Execution / Hypervisor / fabric | E-CPU, The Virtual Layer | One authority boundary; selectable realizer implementations |
| Model data and inference | VL-I, VL-64, E-CPU, The Virtual Layer | One model Ground contract; model-specific readers and realizers remain plugins |
| Formal verification | VL-Math, VL-Buildout, The Virtual Layer auditors | Lean owns theorem proofs; Python/Rust/JS verifiers check runtime artifacts and receipts |

## Intake rule

A source module enters the flagship through one of three paths:

1. **Core adoption:** a generic, stable primitive becomes part of the canonical Structural Vision package and has source provenance plus conformance tests.
2. **Backend integration:** a specialized runtime or hardware implementation is exposed behind a stable Structural Vision protocol.
3. **Research retention:** a specialized domain or experimental implementation remains in its source domain until a concrete flagship task requires it.

Every imported module records its source repository, source commit, original path, license, adaptation notes, and retained tests. README claims and historical experiment reports are source pointers; they do not transfer verification status automatically.
