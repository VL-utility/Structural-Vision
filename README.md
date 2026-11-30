# Structural Vision

**A research implementation of data vision: observing arbitrary information through a shared, inspectable latent structural model.**

> Vision need not mean converting information into something visible. It can mean constructing an internal geometry of what has been observed.

Structural Vision explores a general-purpose observer for web pages, images, spreadsheets, documents, structured data, and raw byte streams. Its purpose is not to render every input as a picture or force every source through one native format. It is to identify useful structure, preserve relationships and provenance, form an internal representation, predict what structure should be present, and direct further attention toward uncertainty or deviation.

---

## The central idea

A webpage, spreadsheet, image, and byte stream have different native geometries:

- A webpage has hierarchy, text, attributes, layout, and links.
- A spreadsheet has cells, rows, columns, formulas, and dependencies.
- An image has spatial regions, scale, texture, and local continuity.
- A byte stream has offsets, distributions, repetitions, boundaries, and encoding.
- A document may combine several of these structures.

The observer should preserve the distinctions that matter while translating observations into a common internal language. The common representation should describe discovered relationships, not merely imitate the source format.

The original source remains authoritative. A latent field is an internal model of that source—not a replacement for it.

## Architecture at a glance

```mermaid
flowchart TD
    A[External observations] --> B1[HTML / web adapter]
    A --> B2[Image adapter]
    A --> B3[Table adapter]
    A --> B4[JSON / text adapter]
    A --> B5[Raw byte adapter]
    B1 --> C[Observation units + relationships]
    B2 --> C
    B3 --> C
    B4 --> C
    B5 --> C
    C --> D[Multi-perspective structural features]
    D --> E[Shared latent observation field]
    E --> F[Relational context propagation]
    F --> G[Predictive observation]
    G --> H[Residuals / uncertainty / anomalies]
    H --> I[Active attention policy]
    I --> J[Inspection targets]
    J -. request deeper observation .-> A
    E --> K[Classification and reasoning interfaces]
    E <--> L[Future structural memory]
```

The loop is important: observation is not necessarily a one-time pass. A system may first inspect an object coarsely, identify an uncertain region, acquire a higher-resolution observation of that region, and revise its internal model.

## Design principles

1. **Observe before interpreting.** Acquisition and structural description should be distinguishable from semantic conclusions.
2. **One internal contract, multiple adapters.** Modality-specific adapters expose different evidence through shared observation objects.
3. **Preserve provenance.** Every unit should remain traceable to a source and, where possible, an offset, path, region, or coordinate.
4. **Preserve relationships.** Hierarchy, adjacency, containment, sequence, and dependencies are first-class data.
5. **Use multiple resolutions.** Local detail and global structure should be available without requiring equal attention everywhere.
6. **Separate evidence from inference.** Observed features, latent vectors, predictions, residuals, and attention priorities must not be conflated.
7. **Make uncertainty actionable.** Prediction error is a signal for further inspection, not proof that an observation is wrong or malicious.
8. **Keep a deterministic baseline.** Learned models should be evaluated against simple, reproducible controls.
9. **Do not discard the source.** Latent compression must not sever the link to the original evidence.
10. **Build through falsifiable experiments.** Each architectural claim should lead to an experiment, a metric, and a test.

## What exists in v0.0.1

| Capability | v0.0.1 status | Notes |
|---|---|---|
| Shared observation schema | Implemented | Units, typed features, positions, provenance, relationships |
| Raw byte observation | Implemented | Windowed byte statistics and histograms |
| Text observation | Implemented | Line-level structural and statistical features |
| HTML observation | Implemented | Tag hierarchy, attributes, text statistics, links as evidence |
| CSV / TSV observation | Implemented | Table, row, column, and cell units |
| JSON observation | Implemented | Recursive object, array, and scalar structure |
| Image observation | Optional | Multi-scale grayscale patches; requires Pillow |
| Shared latent field | Baseline | Deterministic feature hashing and relational aggregation |
| Predictive observation | Baseline | Neighbor/global-context centroid prediction |
| Anomaly signal | Baseline | Latent residual, with explicit unscored cases |
| Active attention | Baseline | Ranks units for follow-up inspection |
| General semantic classification | Not implemented | Requires task-specific data and evaluation |
| Learned universal encoder | Not implemented | Research objective, not a current claim |
| PDF semantic extraction | Not implemented | PDF bytes can still be inspected as bytes |
| Network crawling / URL fetching | Not implemented | Acquisition is deliberately outside the core |
| Persistent structural memory | Not implemented | Future integration target |

### What the baseline means

The v0.0.1 latent projector uses deterministic feature hashing. It is intentionally simple, dependency-light, reproducible, and useful as a control. It is **not** a learned embedding model and does not establish that unrelated modalities have acquired semantically aligned representations.

The predictor estimates a unit's latent representation from its relational neighborhood, falling back to other units in the observation when necessary. Its residual is a heuristic structural surprise score. It is not a calibrated probability, a semantic judgment, or a security verdict.

## Installation

Python 3.11 or newer is required.

```bash
git clone https://github.com/VL-utility/Structural-Vision.git
cd Structural-Vision
python -m pip install -e .
```

For image support:

```bash
python -m pip install -e ".[image]"
```

For development and tests:

```bash
python -m pip install -e ".[dev,image]"
pytest
```

The core package has no mandatory third-party runtime dependencies.

## First observation

Inspect a local file from the command line:

```bash
python -m structural_vision inspect path/to/file.csv
python -m structural_vision inspect path/to/page.html --modality html
python -m structural_vision inspect path/to/image.png --top-k 8
python -m structural_vision inspect path/to/unknown.bin --modality bytes
```

The CLI emits a JSON report containing the observation summary, latent-field dimensions, prediction residuals, and attention targets. Image inspection requires the optional Pillow dependency.

Use the API directly:

```python
from pathlib import Path

from structural_vision import StructuralVision, observe_payload

payload = Path("sample.csv").read_bytes()
observation = observe_payload(payload, source="sample.csv", modality="auto")

engine = StructuralVision(latent_dim=64)
result = engine.inspect(observation, top_k=5)

print(result.summary)
for target in result.attention.targets:
    print(target.unit_id, target.priority, target.reason)
```

Or inspect bytes without format detection:

```python
from structural_vision import StructuralVision
from structural_vision.adapters import BytesAdapter

observation = BytesAdapter(window_size=512).observe(
    b"repeated structure " * 100,
    source="memory-buffer",
)
result = StructuralVision().inspect(observation)
```

## Observation contract

An `Observation` contains:

- **ObservationUnit** — one inspectable region, element, row, cell, text segment, or byte window.
- **Features** — finite numeric measurements derived from that unit.
- **Position** — modality-neutral coordinates such as normalized x/y, depth, row/column, order, or byte offset.
- **Provenance** — source identity and an optional locator or byte range.
- **Relationship** — a directed, typed edge between two units.
- **Metadata** — bounded descriptive context that is not treated as a learned feature by default.

The contract is intentionally small. An adapter can retain modality-specific information in metadata while exposing comparable numeric evidence through features and positions.

See [docs/architecture.md](docs/architecture.md) for the data model and processing stages.

## Research questions

The repository is organized around open questions:

1. **Latent geometry:** Can a shared latent field organize observations by discovered relationships rather than source-native coordinates?
2. **Cross-modal structure:** Which features and relationships are genuinely reusable across modalities, and which require modality-specific encoders?
3. **Hierarchical observation:** How should coarse-to-fine units be created, merged, split, and revisited?
4. **Predictive learning:** Can predicting hidden structural representations produce better understanding than reconstructing raw input?
5. **Active perception:** Can the observer learn where to spend computation based on uncertainty, expected information gain, and task relevance?
6. **Epistemic versus representational failure:** Can the system distinguish a wrong prediction from a latent basis that cannot express the structure?
7. **Memory:** Which discovered structures should persist, how should they be versioned, and how can they be reconstructed and verified?
8. **Evaluation:** What tests demonstrate transfer across sources without confusing format detection, feature engineering, and genuine generalization?


## Repository map

```text
src/structural_vision/
  adapters/       Modality-specific observation adapters
  models.py       Observation, unit, relationship, and result contracts
  latent.py       Deterministic latent-field baseline
  prediction.py  Contextual prediction and residuals
  attention.py   Active-inspection prioritization
  engine.py       End-to-end observer
  cli.py          Local-file inspection interface
tests/            Contract, adapter, and engine tests
examples/         Small reproducible examples
docs/             Architecture, limitations, and roadmap
.github/workflows/ Continuous integration
```




**Status:** early research scaffold · **Version:** 0.0.1 · **License:** not yet selected

This project is an invitation to investigate a different abstraction for perception: not information rendered for an observer, but structure made available to an internal observer.
