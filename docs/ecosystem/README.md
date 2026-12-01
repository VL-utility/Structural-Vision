# Structural Vision ecosystem programme

Structural Vision is the flagship for the shared observation, representation, prediction, and navigation work across the VL research repositories.

The objective is to compose their strongest utilities into one coherent architecture while retaining the provenance, mathematical assumptions, and specialized strengths of each source.

## Read this first

1. [Source inventory](source-inventory.md) — the six companion repositories, their current capabilities, and their recommended destination in Structural Vision.
2. [Architecture](architecture.md) — the shared SourceRef, Observation, Lens, Ground, ObserverIntention, NavigationPlan, Realizer, Outcome, and Receipt model.
3. [Roadmap](roadmap.md) — staged integration, acceptance tests, and the first vertical slice.
4. [Decision 0001](decisions/0001-compose-by-contract.md) — why the flagship integrates by contract instead of mechanically copying entire runtimes.

## The source portfolio

- **VL-Math** provides the Lean foundations for structure, representation, observers, and transformations.
- **VL-Buildout** provides exact observer mathematics, predictive quotients, weighted Hankel methods, counterexample refinement, costs, and structural memory research.
- **E-CPU** provides DataGround, computational Grounds, Structural Memory, MailCPU execution, authority, and distributed fabric.
- **The Virtual Layer** provides the portable Rust/WASM/Python runtime, persistent page store, Ground/IR routing, and cross-language verification.
- **VL-64** provides a constrained 65,536-byte profile and useful byte, algebra, and model-addressing utilities.
- **VL-I** provides model-specific Grounds, tensor and causal-state memory, observer quotients, and model-operation research.

Structural Vision's current observation, adapter, batch, streaming, and finite-quotient code provides the integration base.

## Current integration stage

<badge color="success">Architecture intake complete</badge>

- Source repositories and default-branch snapshots inventoried.
- Reusable capabilities grouped by shared responsibility.
- Canonical Ground/Intention/Receipt architecture drafted.
- Composition-by-contract decision recorded.
- First vertical slice defined: bytes → DataGround → Observation → finite Ground → observer-relative quotient → verified receipt.

The next implementation milestone is M1 in the roadmap: introduce canonical, versioned source, representation, Ground, intention, outcome, resource, and receipt contracts while preserving the existing Observation API.

## Governing principle

**One flagship contract surface. Multiple specialized mathematical and computational realizers. One provenance trail from source evidence to accepted result.**
