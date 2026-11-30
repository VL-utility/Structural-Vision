# Structural Vision

**A research implementation of data vision: observing arbitrary information through a shared, inspectable latent structural model.**

> Vision need not mean converting information into something visible. It can mean constructing an internal geometry of what has been observed.

Structural Vision explores a general-purpose observer for web pages, images, spreadsheets, documents, structured data, and raw byte streams. Its purpose is not to render every input as a picture or force every source through one native format. It is to identify useful structure, preserve relationships and provenance, form an internal representation, predict what structure should be present, and direct further attention toward uncertainty or deviation.

This repository begins with a deliberately modest, testable foundation. It does **not** claim to contain a trained universal perception model. Version **0.0.2** adds a predict-before-update streaming observer with fast and slow traces, per-step latency receipts, restorable state, and an exact finite future-observation quotient. The deterministic batch baseline remains available for whole-source and relational analysis. These components give us a working object to measure, challenge, and improve.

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

![Structural Vision predictive-observation loop](docs/structural-vision-loop.svg)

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

## What exists in v0.0.2

| Capability | v0.0.2 status | Notes |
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
| Incremental stream observer | Baseline | Predict-before-update with fast and slow traces |
| Stream latency receipt | Implemented | Encode, prediction, adaptation, and total CPU nanoseconds |
| Stream state snapshot | Implemented | JSON-safe state with configuration-checked restoration |
| Exact finite future quotient | Implemented | Replay-checked compression for finite deterministic systems |
| General semantic classification | Not implemented | Requires task-specific data and evaluation |
| Learned universal encoder | Not implemented | Research objective, not a current claim |
| PDF semantic extraction | Not implemented | PDF bytes can still be inspected as bytes |
| Network crawling / URL fetching | Not implemented | Acquisition is deliberately outside the core |
| Persistent structural memory | Not implemented | Future integration target |

### What the baseline means

The latent projector uses deterministic feature hashing. It is intentionally simple, dependency-light, reproducible, and useful as a control. It is **not** a learned embedding model and does not establish that unrelated modalities have acquired semantically aligned representations.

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

Compare the batch and incremental paths with a synthetic workload:

```bash
python benchmarks/bench_stream.py --units 512 --repeats 5
```

This is an informational microbenchmark, not a CI performance assertion. Run it on the same host and interpreter when comparing revisions.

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

## Continuous prediction and adaptation

The online observer treats each new unit as an event in a continuing process:

1. Predict the unit from the prior fast and slow traces.
2. Measure its residual against that prediction.
3. Route routine observations cheaply and direct unusual observations toward closer inspection.
4. Adapt the fast trace quickly and the slow trace cautiously.
5. Continue from the updated state.

The observer does not need to rebuild the entire source graph for every unit. After feature projection, its prediction and correction path is O(d) in latent dimension and keeps constant-size state per stream. Timing receipts currently cover encoding, prediction, and adaptation—not acquisition or document decoding.

```python
from structural_vision import OnlineObserver, observe_payload

# A source adapter produces an Observation; its units can be fed incrementally.
observation = observe_payload(b"alpha\nbeta\ngamma", source="stream.txt")
observer = OnlineObserver(dimension=64, stream_id="demo")

for unit in observation.units:
    step = observer.observe(unit)
    print(step.route, step.residual, step.latency.total_ns)

# Explicitly persist the online state in your own storage layer.
snapshot = observer.state_dict()
```

The word *settled* refers only to a configurable run of low residual ratios. It does not mean semantic understanding has been proven. See [Latency, prediction, and adaptation](docs/latency-and-adaptation.md).

The exact quotient module addresses a different case: when a task has a finite, total, deterministic state/action contract, states can be merged only if their entire future observable behaviour agrees. This exact compression must not be confused with approximate latent-vector similarity.

## Research questions

The repository is organized around open questions, not assumptions that have already been proven:

1. **Latent geometry:** Can a shared latent field organize observations by discovered relationships rather than source-native coordinates?
2. **Cross-modal structure:** Which features and relationships are genuinely reusable across modalities, and which require modality-specific encoders?
3. **Hierarchical observation:** How should coarse-to-fine units be created, merged, split, and revisited?
4. **Predictive learning:** Can predicting hidden structural representations produce better understanding than reconstructing raw input?
5. **Active perception:** Can the observer learn where to spend computation based on uncertainty, expected information gain, and task relevance?
6. **Epistemic versus representational failure:** Can the system distinguish a wrong prediction from a latent basis that cannot express the structure?
7. **Memory:** Which discovered structures should persist, how should they be versioned, and how can they be reconstructed and verified?
8. **Evaluation:** What tests demonstrate transfer across sources without confusing format detection, feature engineering, and genuine generalization?

A key research risk is that a single common vector space can erase meaningful differences. The architecture therefore retains modality, provenance, explicit relationships, and adapter-specific evidence alongside latent vectors.

## Repository map

```text
src/structural_vision/
  adapters/       Modality-specific observation adapters
  models.py       Observation, unit, relationship, and result contracts
  latent.py       Deterministic latent-field baseline
  prediction.py  Contextual prediction and residuals
  streaming.py   Incremental predict-before-update observer
  quotient.py    Exact finite future-observation quotient
  attention.py   Active-inspection prioritization
  engine.py      End-to-end batch observer
  cli.py         Local-file inspection interface
tests/            Contract, adapter, and engine tests
examples/         Small reproducible examples
benchmarks/       Informational batch-versus-stream benchmark
docs/             Architecture, limitations, roadmap, research notes, and SVG
.github/workflows/ Continuous integration
```

## Safety, scope, and data handling

- The core does not fetch URLs, execute scripts, open network connections, or follow embedded links.
- HTML is parsed as supplied data; scripts and markup are not executed.
- File input limits and adapter limits should be set deliberately for untrusted or very large inputs.
- Features and latent vectors may reveal information about source content. Treat generated reports as derived data, not automatically anonymous data.
- Anomaly scores are exploratory signals only. Do not use this baseline for security, medical, legal, financial, or other high-stakes decisions.
- The initial table adapter supports delimited text, not the full Excel workbook format or formula recalculation.
- The image adapter currently measures grayscale patch statistics; it does not perform object recognition or semantic image understanding.

See [docs/limitations.md](docs/limitations.md) and [docs/latency-and-adaptation.md](docs/latency-and-adaptation.md).

## Development philosophy

The implementation should evolve through small, reviewable steps:

- Prefer explicit contracts over implicit conventions.
- Keep core interfaces dependency-light.
- Add a failing test before fixing a discovered defect.
- Record assumptions and experimental baselines.
- Preserve reproducibility and source provenance.
- Do not call a heuristic a model capability without evidence.
- Compare each learned component against the deterministic baseline.
- Let evidence change the architecture.

## Roadmap

The initial milestones are tracked in [docs/roadmap.md](docs/roadmap.md). The near-term sequence is:

1. Validate and harden the common observation contract.
2. Improve multi-scale and hierarchical observation for each adapter.
3. Add an explicit query/read interface for selective re-observation.
4. Establish cross-modal and within-modal evaluation datasets.
5. Compare deterministic hashing against learned encoders and Perceiver-style latent bottlenecks.
6. Add JEPA-inspired latent prediction experiments.
7. Investigate adaptive latent capacity, structural basis expansion, and memory integration.

## Research references

These works inform parts of the design; they are precedents, not evidence that this repository has reproduced their results.

- Jaegle et al., [Perceiver: General Perception with Iterative Attention](https://arxiv.org/abs/2103.03206), 2021.
- Jaegle et al., [Perceiver IO: A General Architecture for Structured Inputs & Outputs](https://arxiv.org/abs/2107.14795), 2021.
- Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)](https://arxiv.org/abs/2301.08243), 2023.
- Bardes et al., [Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA)](https://arxiv.org/abs/2404.08471), 2024.
- Dosovitskiy et al., [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929), 2020.
- Xue et al., [ByT5: Towards a token-free future with pre-trained byte-to-byte models](https://arxiv.org/abs/2105.13626), 2021.

---

**Status:** early research scaffold · **Version:** 0.0.1 · **License:** not yet selected

This project is an invitation to investigate a different abstraction for perception: not information rendered for an observer, but structure made available to an internal observer.
