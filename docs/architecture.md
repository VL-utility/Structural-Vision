# Architecture

This document specifies the v0.0.1 execution path and separates implemented behavior from research hypotheses.

## 1. Observation boundary

The package accepts bytes or text that have already been acquired. It does not crawl a website, download a file, execute HTML, evaluate spreadsheet formulas, or invoke an external parser implicitly. Network acquisition and source-specific extraction belong in separately permissioned integrations.

Each adapter maps its input into an Observation:

- source identity: a deterministic digest tied to the supplied source label and observed payload;
- units: inspectable pieces with modality, kind, numeric features, position, provenance, and descriptive metadata;
- relationships: directed typed edges between units;
- metadata: source-level limits and acquisition facts.

The contract does not require every modality to produce the same kinds of units. A cell and an image patch remain distinguishable while being consumable by the same downstream engine.

## 2. Adapter perspectives

### Bytes

Fixed-size windows produce byte count, entropy, unique-byte ratio, printable and zero ratios, normalized mean and deviation, adjacent-byte change, and a 16-bin histogram. These features characterize distributions, not the semantic meaning of an unknown encoding.

### Text

A document root and line units expose text length, word count, character diversity, character-class ratios, entropy, order, and line provenance. The original text is not copied into the feature vector.

### HTML

The standard-library HTML parser emits a document root and element units. Containment edges preserve parsed hierarchy. Tag identity, depth, attribute presence, text statistics, and selected structural markers are retained. Links and resource attributes are recorded as evidence; they are not followed.

### Delimited tables

Delimited text produces a table root, row units, column units, cell units, and containment edges. The initial parser supports CSV/TSV-like data, not workbook internals, formula evaluation, merged cells, or formatting. Header interpretation is configurable at the adapter level.

### JSON

JSON is traversed recursively into object, array, and scalar units. Paths and containment edges preserve structural location. Depth and node-count limits bound traversal.

### Images

The optional Pillow adapter converts an image to grayscale, downsamples it to a bounded maximum side, and computes statistics over configurable patch grids. Coarse patches connect to finer patches with refines edges. This is a multi-scale measurement adapter, not a semantic image encoder.

## 3. Feature projection

For each unit, the baseline combines:

- adapter-produced numeric features;
- one-hot modality and unit-kind indicators;
- numeric position fields.

Feature names are mapped into a fixed-dimensional vector using stable signed hashing (BLAKE2b). The result is L2-normalized. This provides bounded, deterministic vectors without training data or runtime model weights.

Hash collisions are expected. Two features may occupy the same slot, and the representation is only as informative as the adapter's features. The hash projection does not create cross-modal semantic alignment.

## 4. Relational latent field

The baseline creates one latent node per observation unit. It collects adjacent units from the explicit relationship graph and performs one synchronous neighbor-aggregation step:

\`z_i = normalize((1 - alpha) h_i + alpha * mean(h_j : j in N(i)))\`

where \`h_i\` is the projected unit vector, \`N(i)\` is the set of adjacent units, and \`alpha\` is the configured neighbor weight. Nodes without neighbors retain their own projected vector.

This is intentionally shallow message passing. It is not an iterative graph neural network and is not learned. The source relationship graph and provenance remain available alongside the field.

## 5. Predictive observation

For each node, the baseline predicts its vector from its graph neighbors. If no graph neighbors exist, it uses all other nodes in the observation. A one-node observation has no valid context and is explicitly marked unscored.

The residual is root-mean-square coordinate error between the observed latent vector and the contextual prediction. Context count determines a simple confidence heuristic:

\`confidence = |context| / (|context| + 2)\`

This score is not a probability and is not calibrated across modalities or datasets.

## 6. Active inspection

The initial policy ranks targets using normalized residual and uncertainty:

\`priority = 0.75 * normalized_residual + 0.25 * uncertainty\`

Units with no context are prioritized as insufficiently observed, not as anomalous. A reason code accompanies every target. The policy returns identifiers only; a future observation controller must decide how to acquire a higher-resolution or alternate-perspective observation for those identifiers.

## 7. Pipeline result

StructuralVision composes:

1. adapter-produced Observation;
2. LatentFieldBuilder;
3. PredictiveObserver;
4. AttentionPolicy;
5. serializable InspectionResult.

Each stage can be called independently. This is deliberate: the same observation should support experiments with different encoders, predictors, and attention strategies.

## 8. Planned research extensions

- multi-resolution units with explicit parent/child scale semantics across every modality;
- queryable observation stores, enabling the model to request a region, byte range, DOM subtree, cell neighborhood, or document span;
- learned latent encoders compared against the deterministic hashing baseline;
- masked latent prediction and JEPA-inspired objectives;
- adaptive basis expansion when a representation cannot express an observed relation;
- uncertainty decomposition separating epistemic uncertainty from representational inadequacy;
- persistent, content-addressed structural memory with immutable revisions and deterministic restoration;
- benchmark suites for intra-modal structure, cross-modal transfer, active-observation efficiency, and calibration.
