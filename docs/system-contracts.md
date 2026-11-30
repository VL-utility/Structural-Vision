# System contracts

Structural Vision is organized around explicit contracts for observation, representation, prediction, adaptation, and evidence.

## Observation

An `Observation` groups uniquely identified units and typed relationships. Each unit carries finite numeric features, modality-neutral position, source provenance, and bounded metadata. Adapters retain modality-specific details while presenting comparable measurements through the shared contract.

## Representation

The deterministic feature hasher maps named measurements into a fixed-width vector. The batch builder combines each unit with one step of relational context. The online observer uses the same feature projection, giving both execution paths a shared reference geometry.

## Prediction and adaptation

The batch predictor estimates each unit from its relational neighborhood, with source-wide context as a fallback. The online observer predicts each incoming unit from prior fast and slow traces, records its residual, routes the observation, and updates its state.

The `settled` marker reports a configured run of low residual ratios after the required warm-up count. Route labels are selected by declared residual-scale thresholds. Both signals are available to downstream controllers with their source measurements and configuration.

## Exact finite quotient

The quotient operates over a finite state set, a finite action set, a total deterministic transition function, and hashable observation labels. Partition refinement merges states with identical current observations and equivalent successor classes for every action. The result includes representatives, quotient transitions, refinement rounds, and replay verification.

## Adapter contracts

- **Bytes:** windowed byte distributions, entropy, repeated-byte structure, and source offsets.
- **Text:** line-level lexical and statistical measurements.
- **HTML:** element hierarchy, tag and attribute evidence, text statistics, and containment relationships. Markup is parsed as inert source data.
- **Delimited tables:** table, row, column, and cell units with value-derived features.
- **JSON:** recursive object, array, and scalar structure.
- **Images:** multi-scale grayscale patch measurements with spatial positions.

URL acquisition, resource fetching, and downstream actions are controlled by the calling application. Input-size, parser, memory, and time budgets belong at the ingestion boundary.

## Evidence and operations

Residuals, uncertainty values, and routing labels are diagnostic signals. A production controller should validate them against task-specific data, preserve provenance, and record the evidence behind each consequential action.

Latency receipts report feature encoding, prediction, adaptation, and total observer CPU time. End-to-end measurements add acquisition, decoding, queuing, and downstream processing at their respective boundaries.

Feature vectors and reports can retain source-identifying information. Apply access control, retention, and handling rules appropriate to the source material.
