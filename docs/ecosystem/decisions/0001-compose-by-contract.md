# Decision 0001 — Compose by contract, not by mechanical copy

- **Status:** Accepted for the ecosystem integration programme
- **Date:** 2026-11-30
- **Decision owner:** Structural Vision flagship
- **Scope:** All companion repositories inventoried in [source inventory](../source-inventory.md)

## Context

The companion repositories contain a large amount of useful work, but they overlap in foundational concerns:

- Ground and representation schemas.
- Canonical serialization and content identity.
- Data lenses and source-range interpretation.
- Observer and future-equivalence quotients.
- Weighted Hankel realization and counterexample refinement.
- Structural Memory, page spaces, journals, and CAS admission.
- Epistemic outcomes, resource vectors, and result receipts.
- Execution authority, realizer selection, model operations, and recovery.

Several projects already provide integrated runtimes. E-CPU includes MailCPU, HeadlessOS, Hypervisor, and a computational fabric. The Virtual Layer provides a portable Rust/WASM/Python substrate and its own durable store and authority protocol. VL-64 is a constrained runtime profile. VL-I composes model and causal research on top of predecessor capabilities.

Copying each repository wholesale into Structural Vision would create competing identities, memory stores, authority systems, and runtime contracts. It would also obscure the provenance of mathematical and empirical claims.

## Decision

Structural Vision owns the flagship's **canonical observation and Ground interfaces**, shared observer algorithms, experiment contracts, and conformance tests.

The companion projects contribute through three controlled paths:

1. **Core adoption:** a generic and stable primitive is adapted into the canonical Structural Vision package, with source commit, original path, retained tests, and conformance evidence.
2. **Backend integration:** a specialized runtime, accelerator, model executor, or network fabric is exposed through the realizer protocol.
3. **Research retention:** a domain-specific or exploratory implementation remains in its current research location until an actual flagship task calls for it.

Structural Vision will own one canonical implementation of source identity, representation/Ground identity, canonical serialization, outcome types, resource accounting, receipts, and the chosen persistent-memory authority.

The exact mathematical and formal work remains attached to its originating source commit and test/proof history until its migration is complete. Lean proofs remain theorem artifacts; Python/Rust/JavaScript implementations remain executable realizers and verifiers.

## Consequences

### Positive

- One flagship API composes observation, mathematical reasoning, memory, and execution.
- Existing implementations remain available as references and specialized backends.
- The source of each imported definition, implementation, and experiment remains inspectable.
- Multiple realizer implementations can be compared through common contract tests.
- Small, optional core dependencies remain possible while native, WASM, CUDA, network, and model capabilities are added as extras.

### Costs and constraints

- Integration requires explicit adapters and conformance tests.
- Duplicate schemas and storage formats need migration plans.
- Some modules will remain outside the core package as backends or optional domains.
- A source README or historical experiment does not transfer its verification status; each imported claim must be revalidated at its new boundary.

## Non-decisions

This decision does not select the final persistent store, native runtime, authority backend, or exact Python package tree. Those choices require side-by-side contract and failure-recovery tests.

It also does not require every experimental utility to become a permanent public API. The flagship should collect reusable capability, not accumulate every historical branch of exploration.

## Review triggers

Revisit this decision if:

- a source package cannot be isolated behind a stable protocol;
- two candidate canonical stores or authority systems demonstrate materially different recovery guarantees;
- the integration boundary adds cost or destroys a capability that a direct implementation preserves;
- a formal or experimental result requires a different separation of representation, observation, and realization.
