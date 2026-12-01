# Ecosystem architecture

Structural Vision is the flagship observer: it turns heterogeneous inputs into source-linked evidence, constructs candidate representations, reasons over the structures those representations describe, and navigates toward requested observations under explicit evidence and resource constraints.

The companion repositories supply mature mathematical methods, Ground contracts, memory, execution, and model-specific machinery. Structural Vision becomes the integration point by defining the shared interfaces between them.

## 1. The central composition

The system is a sequence of distinct semantic objects:

```text
source bytes / pixels / signals / model pages
                   |
                   v
            Source Evidence
      identity · scope · provenance · digest
                   |
                   v
          Observation + Lens Set
       units · relations · typed projections
                   |
                   v
             Computational Ground
       language · state space · laws · invariants
                   |
                   v
           Observer Intention
       requested distinction · task · budget
                   |
                   v
        Observer / Navigator / Planner
       predict · quotient · search · refine
                   |
                   v
           Selected Realizer
       Python · Rust · WASM · CUDA · MailCPU
                   |
                   v
       Verified Observation + Receipt
       output · witnesses · costs · evidence
                   |
                   v
          Structural Memory / Replay
```

Each layer has its own identity, contract, and evidence. A successful observation does not automatically prove a source interpretation; a valid Ground does not automatically authorize an effect; a numerical execution does not automatically establish a general law.

## 2. The three geometries

The architecture adopts VL-Buildout's three-geometry decomposition as its primary organizing model.

### Capacity geometry

Describes which structures and distinctions a representation can express.

Its objects include source carriers, code spaces, coordinates, bases, domains, state spaces, typed signatures, transformations, and invariants. Representation faithfulness, expressiveness, recoverability, basis expansion, and information loss belong here.

VL-Math supplies the foundational distinction between an underlying carrier, an encoding, and an observer-specific view. Its faithful-representation theorem is an appropriate formal starting point.

### Observation geometry

Describes which distinctions a chosen observer can make, including distinctions revealed only by future actions or queries.

Its objects include observation maps, fibers, finite future-observation equivalence, contextual quotients, weighted Hankel rank, predictive residual spaces, sheaf restrictions, and active measurement plans.

This geometry answers: which differences matter for the requested observation, what additional evidence would separate candidate states, and what is the smallest observer that preserves the requested behavior?

### Realization geometry

Describes how a valid observation or transition is carried out.

Its objects include navigation plans, interpreters, hardware and software backends, communication paths, storage pages, execution authority, verification procedures, and resource costs.

This geometry answers: where will the work run, what evidence authorizes it, what resources are consumed, and how can the result be replayed or recovered?

The three geometries interact, but their claims remain separate. A reduction in observation distinctions does not prove that the underlying representation is faithful. A valid mathematical transformation does not establish that a particular runtime executed it. A low-cost realization does not excuse a loss of required distinctions.

## 3. Canonical contracts

The following contracts are the proposed shared interface. Their concrete schemas and Python types should be introduced in small increments with versioned serialization and formal companions where appropriate.

### 3.1 SourceRef — what was actually observed

A source reference identifies the exact evidence and its coverage:

[
S=(id, revision, digest, scope, locator, provenance).
]

- `id` identifies the source within its owning repository or acquisition domain.
- `revision` binds an immutable revision, capture, or version.
- `digest` identifies the observed bytes or canonical capture.
- `scope` distinguishes complete objects, verified ranges, partial captures, and synthetic fixtures.
- `locator` records byte ranges, JSON paths, DOM paths, tensor coordinates, image regions, or other stable coordinates.
- `provenance` records how the evidence was acquired and by which adapter.

A byte digest establishes byte identity for the declared scope. It does not establish source intent, authenticity, complete-object coverage, or the semantics of a chosen interpretation.

### 3.2 Observation — source-linked evidence

The existing Structural Vision `Observation` remains the source-evidence container. It groups uniquely identified `ObservationUnit` objects, typed relationships, features, positions, provenance, and metadata.

Adapters produce observations for bytes, text, HTML, delimited tables, JSON, images, tensor ranges, neural graph fragments, network captures, and other admitted sources.

An observation may have several candidate lenses. Ambiguity remains explicit until a declared observer intention and validation contract select a view.

### 3.3 RepresentationRef and Lens — how evidence is interpreted

A representation reference identifies a schema-versioned interpretation. A lens is a declared mapping between representations:

[
L=(S,R_s,R_t,M,O,C,E),
]

where (S) is the source reference, (R_s) and (R_t) are source and target representations, (M) is the mapping, (O) is the observation-equivalence contract, (C) is context, and (E) is its evidence and resource requirement.

A lens may be invertible, partially invertible, or observational. Its contract states what round-trip or projection property is tested. Candidate lens discovery produces candidates and evidence; it does not assign semantic intent by itself.

### 3.4 Ground — a versioned generative structure

The shared Ground contract follows the eight-part structure already used in E-CPU and The Virtual Layer:

[
G=(mathcal L,Sigma_G,Delta_G,mathcal I_G,
mathcal O_G,mathcal C_G,mathcal E_G,
u_G).
]

- (mathcal L): description and representation language.
- (Sigma_G): state space or structured domain described by the Ground.
- (Delta_G): admitted transitions, transformations, and composition rules.
- (mathcal I_G): invariants, domain conditions, and admissibility rules.
- (mathcal O_G): observer projections and predicates.
- (mathcal C_G): navigation, materialization, compute, storage, communication, verification, and recovery costs.
- (mathcal E_G): evidence supporting the Ground and its operations.
- (
u_G): immutable version and schema identity.

A Ground can represent a mathematical law, a finite-state machine, a structural document graph, an image-region hierarchy, a neural architecture, a trained parameter snapshot, a causal process, or a composed system.

A Ground is a versioned interpretation of source evidence. It does not replace the source reference from which it was constructed.

### 3.5 ObserverIntention — which information matters

An intention identifies the requested observation, not merely a generic execution request:

[
I=(G_s,G_c,D,	heta,x,	au,mathcal O,B,A).
]

Here (G_s) is the subject Ground, (G_c) the computational Ground, (D) the interpreted description, (	heta) the task, (x) the input or state reference, (	au) the coordinate or time domain, (mathcal O) the requested observation, (B) the resource budget, and (A) the required authority.

Intention is what allows one source Ground to yield different observers, quotients, processors, and navigation plans while preserving the source identity.

### 3.6 NavigationPlan and Realizer — how the observation is produced

A plan binds the requested intention to an admissible strategy, preconditions, cost estimate, required evidence, and a named realizer.

Strategy families include direct law evaluation, inverse navigation, finite quotient construction, affine or linear realization, weighted Hankel prediction, bounded graph traversal, active measurement, cached observation, and conventional numerical execution.

A realizer declares its supported input/output contracts, numerical semantics, capabilities, resource bounds, and version. Candidate backends may include the pure Python reference implementation, The Virtual Layer Rust/WASM core, CUDA adapters, E-CPU MailCPU, and the constrained VL-64 runtime.

### 3.7 Outcome and Receipt — what the result establishes

Every result carries a typed epistemic outcome and a content-addressed receipt. The initial outcome vocabulary should support:

- `EXACT`: a result checked against an exact contract or proof.
- `BOUNDED`: a result valid under stated finite bounds, horizon, or domain.
- `HEURISTIC`: an advisory result from a heuristic or learned selector.
- `INDETERMINATE`: the available evidence does not decide the requested property.
- `UNKNOWN`: the system has no admitted method for the request.
- `REFUSED`: an explicit domain, authority, or resource contract rejects it.
- `FAILED`: an admitted operation encountered a runtime failure.

A receipt binds source identities, representation and Ground identities, intention digest, realizer/version, output digest, witness or replay artifact, evidence scope, and a multidimensional resource vector. A receipt reports the execution that occurred; it does not automatically certify every upstream claim.

## 4. Identity boundaries

VL-I identifies four distinct identities for model work. Structural Vision should generalize the distinction to every domain:

1. **Source identity:** repository/path, immutable revision, content digest, and observed byte scope.
2. **Representation identity:** schema, lens, interpretation parameters, and resulting representation digest.
3. **Ground identity:** language, state-space description, transitions, invariants, observers, context, and revision.
4. **Execution identity:** intention, input/state, navigation plan, realizer version, precision, causal-state root, output, and authority/evidence receipt.

This prevents a common error: treating a model configuration, a parameter snapshot, a decoded representation, and a successful execution as one interchangeable identity.

## 5. Where the current Structural Vision implementation fits

The current package already supplies the observation and initial observer path:

| Existing component | Architectural role |
|---|---|
| `models.py` — Observation, unit, relationship, provenance | Observation evidence |
| Byte, text, HTML, table, JSON, image adapters | Source-specific evidence acquisition |
| `features.py` and `latent.py` | Initial representation geometry |
| `prediction.py` | Contextual observation prediction |
| `attention.py` | Initial active-inspection prioritization |
| `streaming.py` | Incremental predict-before-update observer |
| `quotient.py` | Exact finite future-observation minimization |
| Batch engine and CLI | Initial end-to-end observation workflow |

The next architectural addition is the Ground and intention layer between source observations and observer algorithms. It should consume existing observations and preserve their identities, rather than replacing the proven adapter and batch contracts.

## 6. Source-to-flagship placement

| Source | Canonical Structural Vision destination | Integration form |
|---|---|---|
| VL-Math | `formal/` | Lean definitions and theorems for structure, representation, observer, and transformations |
| VL-Buildout | `math/`, `observers/`, `experiments/` | Exact reusable algorithms, independent tests, formal companions |
| E-CPU | `grounds/`, `memory/`, `realizers/ecpu/` | Ground/data-lens contracts in core; MailCPU and fabric behind an adapter |
| The Virtual Layer | `realizers/virtual_layer/`, `native/` | Rust/WASM runtime, persistent storage, verifier and backend adapters |
| VL-64 | `profiles/vl64/` | Constrained implementation profile over shared contracts |
| VL-I | `adapters/models/`, `domains/neural/`, `experiments/models/` | Model source, tensor, architecture, causal-state, and predictive-observation support |

This is the intended destination map. It is not a directive to copy each repository's current package tree wholesale.

## 7. Resource and verification model

Use a vector cost model rather than reducing unlike units into a single scalar:

[
mathbf C=
(c_{mathrm{latency}},c_{mathrm{compute}},c_{mathrm{memory}},
c_{mathrm{bytes}},c_{mathrm{communication}},
c_{mathrm{verification}},c_{mathrm{recovery}}).
]

Pareto dominance may remove a plan that is no better in any dimension and worse in at least one. Any weighted scalar score must state its policy and units.

Measure preparation, acquisition, encoding, navigation, realization, verification, serialization, persistence, and recovery separately. Keep stage timing distinct from end-to-end timing.

Formal and executable verification work together:

- Lean proves abstract laws and preservation properties.
- Exact rational and finite-field code checks executable constructions.
- Independent verifiers inspect receipts and canonical artifacts.
- Differential tests compare alternative realizers.
- Experiments report finite evidence, resource costs, and counterexamples.

A theorem about an abstract Ground does not certify a concrete source interpretation or runtime. Each bridge between abstract and executable layers requires its own contract and tests.

## 8. Package boundary principles

1. The core contracts and default observation path remain dependency-light.
2. Rust, WASM, CUDA, MailCPU, network, and model-host features are optional realizers.
3. Each realizer must pass the same contract-level conformance suite.
4. One canonical implementation owns source identity, canonical serialization, Ground references, outcome types, and receipt schemas.
5. Structural Memory, page storage, and journals have one selected authority and a documented migration protocol.
6. Exact, bounded, heuristic, unknown, refused, and failed outcomes remain distinguishable.
7. Source provenance is retained at every migration boundary.
