# Latency, prediction, and adaptation

This research axis starts from a practical requirement: an observer should not rebuild its understanding from scratch for every new unit. It should predict from its current state, compare incoming evidence with that prediction, and correct only what the evidence requires.

## 1. Operational hypothesis

> Continuous prediction can become an operational form of perception when the internal state predicts incoming structure accurately enough, and updates quickly when that prediction stops working.

This is a design hypothesis, not a claim that a low residual is identical to human perception or semantic understanding. A trivial or over-general model can also produce low error. Useful prediction must remain tied to a task, source, and evaluation set.

The loop is:

\`\`\`text
prior observer state
       |
       v
predict current latent structure
       |
       v
receive one observation unit
       |
       v
measure residual and uncertainty
       |
       +------ routine ------> small correction
       |
       +------ novel --------> fast adaptation + targeted inspection
       |
       v
updated observer state
       |
       +---------------------> next prediction
\`\`\`

The online path predicts **before** updating. A unit therefore cannot make itself appear unsurprising by being incorporated before its own prediction is scored.

## 2. Implemented online baseline (v0.0.2)

\`OnlineObserver\` consumes one \`ObservationUnit\` at a time. It shares the deterministic feature hasher with the batch latent-field baseline, but it does not rebuild the source graph on each event.

It maintains a **fast trace**, a **slow trace**, an exponentially weighted RMS of prior residuals, and a count of consecutive low-surprise observations.

The prediction is:

\[
\hat z_t = \omega z^{fast}_{t-1} + (1-\omega)z^{slow}_{t-1}.
\]

The residual is:

\[
e_t = \sqrt{\frac{1}{d}\sum_{j=1}^{d}(z_{t,j}-\hat z_{t,j})^2}.
\]

The routing ratio is:

\[
\rho_t = \frac{e_t}{\max(s_{t-1},\epsilon)},
\]

where \(s\) is the prior residual RMS and \(\epsilon\) is a positive floor. \`ROUTINE\`, \`INSPECT\`, and \`NOVEL\` are threshold-based routing labels, not calibrated probabilities.

A bounded novelty factor increases the fast and slow update rates. The fast trace responds quickly; the slow trace changes more conservatively. This is a two-timescale adaptive baseline, not a learned optimizer.

After feature hashing, prediction and correction use O(d) arithmetic and constant-size state. Feature projection is O(k) in the number of numeric feature keys. Memory is O(d) per active stream; the online observer does not retain an unbounded event history.

Each step reports encode, prediction, adaptation, and total CPU nanoseconds. These measurements exclude acquisition, decompression, HTML parsing, image decoding, queuing, and downstream actions. Wall-clock results are host-dependent and must be measured under intended load.

## 3. What "settled" means

A stream step carries a \`settled\` flag after a configured number of consecutive observations whose residual ratio falls below a declared threshold. This means only that the baseline is tracking its input under the selected features and thresholds.

It does **not** establish semantic recognition. A constant but meaningless signal can settle; a meaningful but irregular signal may never do so. Later work must make settlement task-conditioned and measure predictive usefulness.

## 4. Connection to VL-Buildout

[VL-Buildout](https://github.com/VL-utility/VL-Buildout) supplies mathematical tools that complement this online baseline.

### 4.1 Future-observation quotients

[\`adaptive.py\`](https://github.com/VL-utility/VL-Buildout/blob/main/src/vl_observer/adaptive.py) minimizes finite deterministic systems under equivalence of all future observations. Two internal states may be merged only when their current observations agree and every action preserves the same quotient class.

This is stronger than vector similarity. The first finite quotient implementation is in \`structural_vision.quotient\`. It is exact for finite, total, deterministic systems; it is not applied automatically to arbitrary files or continuous latent vectors.

### 4.2 Weighted residuals and Hankel geometry

[\`weighted_observer.py\`](https://github.com/VL-utility/VL-Buildout/blob/main/src/vl_observer/weighted_observer.py) and [the residual-geometry note](https://github.com/VL-utility/VL-Buildout/blob/main/docs/weighted_residual_geometry.md) distinguish:

\[
r=\operatorname{rank}(H)\le q=|S/{\sim_\lambda}|\le |S|.
\]

The count of distinct deterministic future behaviours and the linear dimension of their weighted span are different compression measures. A smaller linear realization must not be mistaken for a partition of states.

This suggests two linked views for future Structural Vision: a discrete quotient for exact distinctions and a weighted latent realization for efficiently predicting task-relevant measurements.

### 4.3 Counterexample-guided refinement

[\`ground_guided_refinement.py\`](https://github.com/VL-utility/VL-Buildout/blob/main/src/vl_observer/ground_guided_refinement.py) learns a candidate weighted observer, challenges it against an exact finite Ground, and adds prefixes and suffixes from a distinguishing counterexample. It certifies all-word equivalence only when the exact equivalence procedure succeeds; finite holdout agreement remains finite evidence.

This is the desired adaptation discipline: do not merely tune until residuals look small. Retain the counterexample, expand or revise the representation, then replay the result.

### 4.4 Typed latency and resource accounting

[\`complexity.py\`](https://github.com/VL-utility/VL-Buildout/blob/main/src/vl_observer/complexity.py) models costs as a vector instead of hiding trade-offs in one scalar. [\`epistemics.py\`](https://github.com/VL-utility/VL-Buildout/blob/main/src/vl_observer/epistemics.py) separates exact, bounded, heuristic, unknown, refused, and failed evidence.

Structural Vision should report latency by stage and keep representation size, memory, compute, communication, and uncertainty as separate coordinates. A faster observer that silently loses important distinctions is not automatically better.

### 4.5 Signal routing and sensor fusion

[\`signal_sensors.py\`](https://github.com/VL-utility/VL-Buildout/blob/main/src/vl_observer/signal_sensors.py) supplies spectral routing, multi-observer Wiener fusion, and anomaly receipts. These are candidates for future streaming adapters: route stable signals through inexpensive predictors and spend richer computation where event structure or observer disagreement warrants it.

The current online implementation uses simple residual-driven routing. It does not yet import this sensor package or claim spectral optimality.

## 5. Latency is a budget

The complete path should account for acquisition, decode, observation, encoding, prediction, correction, decision, verification, and commit.

Measure at least median, p95, and p99 under cold and warm conditions. Report work per unit, memory per stream, queueing delay, and missed deadlines. Do not compare stage-only timing with end-to-end timing.

The online unit path currently measures only encode, predict, and adapt. The remaining stages are explicit instrumentation targets.

## 6. Distinguishing failure modes

A large residual is evidence of disagreement, not an explanation. The next controller should distinguish:

- **Epistemic error:** the prediction is wrong under a representation that can express the observation.
- **Representational failure:** the current basis or state vocabulary cannot encode the new structure.
- **Sensor failure:** evidence is corrupted, missing, delayed, or inconsistent.
- **Resource failure:** a correct update exists but cannot be computed or communicated within budget.
- **Task mismatch:** the predicted signal is insufficient for the downstream task.

Every refinement should name its failure class, attach witnesses, and specify what evidence would retire the obstruction.

## 7. Next experiments

1. Compare batch and streaming paths on stable, periodic, abrupt-shift, and noisy streams.
2. Measure p50/p95/p99 by unit count, feature count, latent dimension, and concurrent streams.
3. Compare fixed-rate, two-timescale, and residual-adaptive update policies.
4. Measure detection delay and false inspection rate under controlled regime shifts.
5. Compare exact quotient size with predictive realization rank on finite-state benchmarks.
6. Add counterexample-driven basis expansion and test that it fixes the witness without regressing prior contracts.
7. Connect stream snapshots to content-addressed structural memory and deterministic replay.

Every experiment should retain its input seed, observer configuration, software revision, outputs, latency receipts, and replay status.


## 8. Research references

- [Hybrid predictive coding: Inferring, fast and slow](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011280) explores the relationship between iterative prediction-error minimization and rapid perception. It motivates explicit fast and slow pathways as an engineering hypothesis, not as a settled biological explanation.
- [Rethinking Predictive Processing](https://pubmed.ncbi.nlm.nih.gov/41990389/) (Furutachi and Hofer, 2026) reviews recent circuit-level evidence and open questions in predictive processing.
- [I-JEPA](https://arxiv.org/abs/2301.08243) demonstrates masked prediction of target representations from context representations rather than pixel reconstruction.
- [VJEPA: Variational Joint-Embedding Predictive Architectures as Probabilistic World Models](https://proceedings.mlr.press/v306/huang26ba.html) extends latent prediction with probabilistic future-state estimates, directly relevant to uncertainty-aware prediction.
