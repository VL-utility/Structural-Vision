# Roadmap

The roadmap is hypothesis-driven. Milestones should close through reproducible tests and recorded results, not by adding components alone.

## M0 — v0.0.1: executable structural-observation baseline

- [x] Shared observation, unit, provenance, and relationship contracts
- [x] Raw-byte, text, HTML, delimited-table, and JSON adapters
- [x] Optional multi-scale grayscale image adapter
- [x] Deterministic feature-hash latent field
- [x] One-step relationship aggregation
- [x] Contextual latent prediction and residuals
- [x] Heuristic active-inspection ranking
- [x] CLI, examples, unit tests, and continuous integration scaffold

## M1 — contract hardening and reproducibility

- [ ] Add property-based tests for malformed and boundary inputs
- [ ] Specify versioned serialization for observations and latent fields
- [ ] Add resource budgets and streaming interfaces
- [ ] Define canonical modality and relationship vocabularies
- [ ] Measure determinism across supported Python versions

## M2 — hierarchical observation and active re-observation

- [ ] Standardize coarse-to-fine parent/child relations
- [ ] Add region and range query interfaces for each adapter
- [ ] Implement an observation controller with explicit cost budgets
- [ ] Measure whether targeted inspection reduces work without losing recall

## M3 — benchmark and baselines

- [ ] Create synthetic structural datasets with known graph and anomaly ground truth
- [ ] Separate within-modality evaluation from cross-modal transfer
- [ ] Establish precision/recall, calibration, retrieval, and compute-cost metrics
- [ ] Compare feature hashing, random projection, learned encoders, and graph baselines

## M4 — learned latent observation

- [ ] Add pluggable encoder interfaces without changing the observation contract
- [ ] Implement masked latent prediction experiments
- [ ] Compare reconstruction objectives with latent prediction objectives
- [ ] Test whether relational geometry captures reusable structure across modalities
- [ ] Track representation collapse, modality leakage, and loss of provenance

## M5 — adaptive representation

- [ ] Detect epistemic prediction error separately from representational failure
- [ ] Explore expandable latent dimensions and basis selection
- [ ] Test local re-encoding when the current basis cannot express an observed relation
- [ ] Require measurable gains over fixed-capacity baselines

## M6 — structural memory

- [ ] Define memory objects, provenance, and immutable revisions
- [ ] Add content-addressed storage and append-only journal
- [ ] Add checkpoints, deterministic restore, and crash-recovery tests
- [ ] Store reusable structural patterns separately from source-specific observations
- [ ] Evaluate retrieval, reconstruction, and memory update behavior

## M7 — task-facing systems

- [ ] Add pluggable classifiers and retrieval tasks over the observer interface
- [ ] Add explicit human-review and evidence-inspection surfaces
- [ ] Define task-specific calibration and deployment constraints
- [ ] Document supported use cases and unsupported claims

## Research gates

A milestone should not be considered complete solely because code exists. Record:

- the hypothesis and competing explanations;
- the dataset and test conditions;
- the baseline and metrics;
- failure cases and confidence intervals where appropriate;
- reproducible commands and environment;
- the decision to retain, revise, or abandon the approach.
