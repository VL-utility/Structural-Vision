# Architecture

Structural Vision separates source acquisition, structural observation, latent representation, prediction, and action.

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

The online path is O(d) after unit feature extraction, where d is the latent dimension. The batch path remains available for relational structure and whole-source analysis. They are complementary, not substitutes.

## Exact finite quotient path

\`FiniteObservationSystem\` is an optional symbolic contract with a finite state set, finite action set, total deterministic transition function, and hashable observation labels. Partition refinement merges two states only if their current observations and every action's successor classes agree. The generated quotient is replay-verified.

This exact path must not be confused with approximate similarity in a continuous latent field. It supplies a certified reducer when a source/task really does have the finite deterministic contract.

## Data and evidence boundaries

- Source inputs remain authoritative; latent vectors do not replace source evidence.
- Every unit retains provenance.
- Anomaly and route scores are heuristics unless independently calibrated.
- The online timing receipt covers internal encode/predict/adapt stages only.
- Network acquisition and external action are outside the core package.
- No adapter executes HTML or follows links.
