# Architecture

Structural Vision separates source acquisition, structural observation, latent representation, prediction, and action.

The ecosystem-level design extends this observer into a Ground, intention, memory, and realization architecture. See the [unified ecosystem architecture](ecosystem/architecture.md) and [consolidation roadmap](ecosystem/roadmap.md).

## Batch path

1. A modality adapter turns supplied bytes or text into an Observation.
2. Units carry numeric features, positions, provenance, and typed relationships.
3. A deterministic feature hasher projects each unit into a fixed-width vector.
4. One relational aggregation step creates the baseline latent field.
5. A contextual predictor estimates each node from its neighbors.
6. Residuals and context scarcity determine a heuristic attention ranking.

## Online path (v0.0.2)

The \`OnlineObserver\` is a second execution path for sequences of already extracted observation units:

1. Encode the current unit with the same feature hasher.
2. Predict from prior fast and slow traces.
3. Compute residual and residual-scale ratio.
4. Route to routine, inspect, or novel handling.
5. Increase the fast update rate when surprise is high.
6. Update both traces and the residual scale.
7. Return a latency receipt and a JSON-safe state snapshot.

The online path is O(d) after unit feature extraction, where d is the latent dimension. The batch path provides whole-source relational analysis; the online path provides low-latency sequential prediction. Together they cover source-level structure and event-level adaptation.

## DataGround and Ground formation

A bounded raw byte window is bound to a SourceRef and admitted as a DataGround over `(Z/256Z)^n`. Declared lenses produce typed RepresentationRefs and preserve the source identity. The existing byte adapter maps the same DataGround into Observation units and relationships.

A finite transition Ground can be loaded from the `structural-vision.finite-transition-system.v1` JSON schema. Each ObserverIntention selects a projection from the Ground's declared output fields. The exact quotient is formed for all finite action words and carries shortest distinguishing witnesses plus an ObservationReceipt.

See [DataGround and exact finite observers](data-ground.md) for the schema and API.

## Realization and backend selection

A `RealizationRequest` binds an operation, source DataGround, and ObserverIntention. A realizer declares operation capabilities, estimates a multidimensional resource vector, executes, returns an identity-bound receipt, independently verifies the result, and exposes checkpoint/restore contracts.

`RealizerRegistry` filters for operation and budget feasibility, computes the componentwise Pareto frontier, applies an explicit ordered resource preference to nondominated candidates, and verifies the chosen backend's result. See [Realizers and execution verification](realization.md).

## Exact finite quotient path

\`FiniteObservationSystem\` is an optional symbolic contract with a finite state set, finite action set, total deterministic transition function, and hashable observation labels. Partition refinement merges two states precisely when their current observations and every action's successor classes agree. The generated quotient is replay-verified.

The quotient supplies a certified reducer for sources and tasks that satisfy this finite deterministic contract. Continuous latent similarity is a separate representation with its own evaluation criteria.

## Data and evidence boundaries

- Source inputs remain authoritative, and every latent unit retains a provenance path to its source.
- Every unit retains its locator, position, and typed relationships.
- Anomaly and route scores are exposed as heuristic signals for inspection prioritization.
- Online timing receipts report encode, predict, adapt, and total observer CPU time.
- Network acquisition and external actions are controlled by the calling application.
- HTML adapters parse markup as inert data; link and resource handling remains caller-controlled.
