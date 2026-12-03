# DataGround and exact finite observers

Structural Vision represents every admitted finite byte window as an exact source-linked object, then applies declared lenses to construct typed views.

## Byte domain

A DataGround stores an immutable byte window (b\in(\mathbb Z/256\mathbb Z)^n), subject to a 65,536-byte admission limit. Its SourceRef binds the raw SHA-256 digest, source identifier, revision, scope, locator, and acquisition provenance.

The source identity remains the same across candidate interpretations. Each lens produces a separate RepresentationRef and LensSpec.

## Supported lenses

| Lens | Domain | Result | Round-trip |
|---|---|---|---|
| `opaque` | Every finite byte window | Byte coordinates in ((Z/256Z)^n) | Exact |
| `uint-be` | 1–16 bytes | Unsigned integer, big-endian | Exact |
| `uint-le` | 1–16 bytes | Unsigned integer, little-endian | Exact |
| `utf8` | Strict valid UTF-8 | Unicode scalar sequence | Exact |
| `json` | Strict JSON within depth and numeric-expansion bounds | Typed values with exact rational numbers | Typed structural observation |
| `ipv4-datagram` | Complete IPv4 datagram with valid header checksum | Header fields, payload digest, and offsets | Typed structural observation |

JSON admission rejects duplicate keys, non-finite numbers, UTF-8 BOMs, malformed encodings, unpaired surrogates, excessive nesting, and excessive numeric expansion. Decimal tokens are represented as exact `Fraction` values.

`candidate_views()` tests the declared lens set and records every valid interpretation. Its result retains `interpretation_selected=None`; an observer intention selects the view required by its task.

## Observation integration

`DataGround.to_observation()` uses the existing byte adapter. It retains the canonical SourceRef and DataGround identities in Observation metadata, while the observation units preserve byte-window offsets and relationships.

## Finite Ground JSON schema

The exact observer workflow consumes a finite deterministic transition system described by this schema:

```json
{
  "schema": "structural-vision.finite-transition-system.v1",
  "ground_id": "example-system",
  "revision": "1",
  "states": ["s0", "s1"],
  "actions": ["stay", "flip"],
  "transitions": {
    "s0": {"stay": "s0", "flip": "s1"},
    "s1": {"stay": "s1", "flip": "s0"}
  },
  "observations": {
    "s0": {"parity": 0, "identity": "s0"},
    "s1": {"parity": 1, "identity": "s1"}
  }
}
```

The declaration requires unique state and action labels, one total transition per state/action pair, in-set transition targets, and a consistent non-empty observer field set across states.

## Observer-relative quotient

`FiniteGroundDocument.from_data_ground()` constructs a versioned Ground from the JSON declaration. Calling `observe(projection)` creates an ObserverIntention and minimizes the system under equality of the selected output fields after every finite action word:

[
x\sim_F y
\iff
\forall w\in A^*:\quad
O_F(\delta^*(x,w))=O_F(\delta^*(y,w)).
]

The quotient returns state classes, representatives, projected outputs, transitions, register width, and refinement rounds. It computes a shortest distinguishing word for every pair of quotient representatives and binds each witness digest into an ObservationReceipt. The result is replay-verified against the original finite system.

Different projections over the same Ground produce different observer and quotient identities. For example, a three-state source may reduce to two parity classes while an identity projection retains all three states.

## Finite-horizon observer

The same Ground can also be observed under an explicit finite action horizon. Calling \`observe(projection, horizon=h)\` requests:

\[
x\sim_{F,\le h}y
\iff
\forall w\in A^{\le h}:
O_F(\delta^*(x,w))=O_F(\delta^*(y,w)).
\]

The initial partition (\(h=0\)) preserves only the current projected observation. Each refinement layer adds one more action to the maximum distinguishing word. The result carries the requested horizon, every refinement layer through the effective fixed point, shortest distinguishing words bounded by the requested horizon, and a replay verifier.

A crucial structural distinction: horizon-\(h\) equivalence is not generally a congruence under transitions within the same horizon. One action consumes one unit of remaining observation budget. Consequently, the transition rows in a bounded result map representatives in the horizon-\(h\) partition into block IDs in the horizon-\((h-1)\) partition. They must not be interpreted as transitions between classes of the same horizon.

Refinement stops early when the partition reaches a fixed point. The requested horizon remains in the intention and receipt; the effective refinement depth is reported separately. This makes very large requested horizons safe without silently changing the declared request.

A bounded intention uses \`ObserverIntention.horizon=h\`, an observation declaration with \`equivalence="action-words-up-to-horizon"\`, and a horizon-specific representation identity. Its receipt is marked \`BOUNDED\` and names the maximum action-word length in its evidence scope. This is deliberately distinct from the all-future quotient, which uses \`horizon=None\`, \`EXACT\`, and the all-finite-words evidence scope.

The bounded implementation is available as \`minimize_bounded_future_observer(system, horizon)\`; the source-bound workflow exposes it through \`FiniteGroundDocument.observe(..., horizon=h)\`. The Lean counterpart in \`formal/VLObserver/BoundedObserverQuotient.lean\` proves the adjacent-layer transition law.

## Exact weighted residual geometry

A finite Ground can expose a scalar field as a task-specific weight function. For each action word \(w\), define the state-indexed output vector

\[
h_w(s)=\tau(\delta^*(s,w)).
\]

The all-state Hankel column space is

\[
\mathcal H_\tau
=\operatorname{span}_{\mathbb Q}\{h_w:w\in A^*\}.
\]

The implementation starts with the current output vector \(h_\epsilon\) and repeatedly closes its span under every transition pullback \(T_a h(s)=h(\delta(s,a))\). Because the source Ground has finitely many states, each strict extension increases rank and the process reaches an invariant subspace.

For a basis matrix \(B\) of this space, the result carries action matrices \(M_a\) and output coordinates \(c\) satisfying the exact identities

\[
T_aB=BM_a,\qquad h_\epsilon=Bc.
\]

These identities imply that every future scalar output can be evaluated from the current state's residual coordinates and the reduced action matrices. No floating-point arithmetic or finite-holdout extrapolation is involved.

The weighted residual result is compared with the Moore quotient induced by the same scalar output. If \(r\) is the all-state Hankel rank, \(q\) the Moore state count, and \(n\) the source state count, the implementation verifies

\[
r\leq q\leq n.
\]

The first inequality can be strict: distinct future-output residual functions may be linearly dependent. The included three-state cycle has three distinct Moore behaviours but a two-dimensional rational Hankel residual space.

Use \`FiniteGroundDocument.observe_weighted(field)\` to bind the result to the DataGround source, lens, Ground, ObserverIntention, and an EXACT ObservationReceipt. The field must be an exact scalar: integer, Fraction, or rational string. JSON decimal tokens are preserved as exact Fractions by the JSON lens. Booleans and binary floats are refused.

Run the source-bound example with:

\`\`\`bash
python examples/weighted_residual.py
\`\`\`

The example reports the three Moore classes and two-dimensional rational residual space of the same Ground, then checks an exact two-step prediction and the bound receipt.

This is an all-state residual realization for a finite deterministic Ground. It is not yet the finite prefix/suffix WFA identification loop, does not infer an external Ground from measurements, and does not establish any neural model's learned weights or numerical operator semantics.

## Ground-guided Hankel identification and counterexample refinement

The all-state weighted residual construction above is an exact realization of the finite Ground's scalar future-output functions. A separate problem is to identify a compact rational WFA from a finite prefix/suffix window, then determine whether that candidate really matches the Ground on every action word.

For finite prefix set \(P\) and suffix set \(S\), the learner forms the rational Hankel block

\[
H[p,s]=\tau(\delta^*(s_0,p\,s)),
\qquad p\in P,\ s\in S,
\]

where \(s_0\) is the selected initial Ground state. Independent rows and columns determine a square core minor. Its exact inverse defines the candidate initial vector, final vector, and rational action matrices. The finite window is a hypothesis, not an all-word certificate. Sampled transition-closure witnesses are retained even when they expose an unresolved candidate.

The independent equivalence verifier combines the Ground's all-state residual realization with the candidate WFA as a direct-sum difference system. It closes the reachable rational row span from the selected initial state. Every newly reached independent vector is checked against the output-difference functional before dependence pruning. A nonzero value returns a shortest distinguishing action word. If the functional vanishes on the entire invariant span, every possible finite action word has zero difference and the candidate is certified for that selected initial state.

The refinement loop adds every prefix and suffix of the shortest counterexample, rebuilds the finite Hankel candidate, checks that sampled rank has not decreased, and challenges it again. A same-rank expansion may still change a candidate, so it is allowed to continue while new prefix or suffix coordinates are added. It reports:

- **CERTIFIED**: exact all-word equivalence from the selected initial Ground state.
- **BUDGET_EXHAUSTED**: a counterexample still disproves the candidate when the refinement limit is reached.
- **STALLED**: a counterexample remains, but its prefixes and suffixes add no new window coordinates.

Only CERTIFIED receives an EXACT receipt. The other two outcomes receive UNKNOWN status and preserve the counterexample. Neither a training-window fit nor a finite holdout match is treated as proof.

Use the source-bound method:

~~~python
result = document.refine_weighted(
    "weight",
    initial_state="s0",
    max_refinements=12,
)
assert result.verify(document)
~~~

The result binds the selected field, initial state, finite Ground, prefix/suffix window, candidate matrices, every refinement step, the final counterexample or all-word status, and the source receipt. Verification re-derives the scalar field from the original JSON-lens view and replays the whole refinement sequence. Its theorem is relative to the declared finite Ground and chosen initial state; it does not establish that an external physical system is faithfully modelled by that Ground.

## Affine observable quotients over prime fields

An affine Ground describes the full vector space \(\mathrm{GF}(p)^n\) using a prime \(p\), an observation matrix \(H\), and a finite family of named actions

\[
x' = A_a x + b_a.
\]

It does not enumerate the \(p^n\) source states. Each action is a complete \(n\times n\) matrix and an \(n\)-coordinate bias vector. The observer reads \(Hx\).

The algorithm starts with the row space generated by \(H\). It repeatedly closes that space under every action pullback \(B\mapsto BA_a\). Since each strict extension raises rank and the state dimension is \(n\), closure reaches a fixed point in at most \(n+1\) passes. For a row basis \(B\), it derives reduced action matrices \(M_a\), projected biases \(c_a\), and an observation decoder \(D\):

\[
BA_a=M_aB,\qquad c_a=Bb_a,\qquad H=DB.
\]

With quotient coordinate \(z=Bx\), the reduced Ground is therefore

\[
z'=M_a z+c_a,\qquad Hx=Dz.
\]

The bias is part of the quotient transition, not metadata and not an optional correction. Omitting it would generally make the reduced dynamics wrong. Actions retain their declared order; no commutativity assumption is made.

The exact implementation is available as affine_observable_quotient(observation, actions, prime=p). The source-bound workflow consumes the JSON schema structural-vision.affine-ground.v1 through AffineGroundDocument.from_data_ground(...), then calls document.observe_affine(). A result carries its source identity, lens, Ground revision, prime, full action family, quotient basis and matrices, bias vectors, decoder, witness digests, and an EXACT ObservationReceipt. Replay reconstructs the quotient from the source-bound declaration and checks every matrix identity.

Exact integer and rational JSON scalars are reduced into the selected prime field only when the rational denominator is invertible modulo \(p\). Booleans, binary floating-point values, composite moduli, singular rational denominators, malformed matrix dimensions, and incomplete action declarations are refused. The core is bounded to prime moduli no greater than \(2^{31}-1\), state dimension at most 256, at most 256 observation rows, and at most 32 actions.

The first useful distinction is between unobservable and not initially measured. If a hidden coordinate never influences any future observation under the declared actions, it remains outside the quotient basis. If an action mixes it into an observed coordinate, closure adds the missing direction even if that coordinate was absent from the initial sensor row. The quotient is thus task- and action-relative, not a naive projection onto the rows of \(H\).

The Lean companion formal/VLObserver/AffineObserver.lean formalizes the commuting law for a source transition and an affine quotient transition. It proves that applying any ordered finite action word in the quotient gives the projection of the source Ground after the same word, and consequently reproduces every factored observation. The Python layer constructs the concrete prime-field basis and independently checks its exact identities.

Run the source-bound example:

~~~bash
python examples/affine_observer.py
~~~

This slice covers exact linear observation maps and affine state transitions over prime fields. It does not yet discover a prime-field model from arbitrary measurements, handle nonlinear state-dependent guards, or claim that a chosen affine Ground is a faithful model of an external process.

## Cost-aware affine sensor selection

After defining an affine Ground and its initial observation map, a caller can declare a bounded set of candidate sensors. Each option contains one or more exact linear observation rows and a non-negative rational acquisition cost. A target matrix declares which observation rows must become recoverable.

A candidate subset is admissible when the affine quotient formed from the existing observation rows plus the selected sensor rows has an action-closed basis B through which every target row factors. This is stronger than counting initially measured coordinates: a sensor can reveal extra directions after closure under the Ground's future action maps.

The planner enumerates every subset of the supplied candidates, computes its exact affine observer quotient, and selects the lowest total declared cost. Equal-cost plans are resolved by the lexicographically smallest sorted sensor-name tuple. No greedy rank-per-cost approximation is used. The bounded implementation accepts at most sixteen candidates, so at most 65,536 subsets are considered. Costs are exact rational values.

Use the AffineGroundDocument.plan_affine_sensors(options, required_observation, max_cost=...) method. It returns no plan when no candidate subset preserves the required target within the cost ceiling. A successful result includes every subset evaluation, selected names, total cost, the resulting affine quotient, a digest of the optimality trace, and a source-bound ObservationReceipt. Verification reruns the exhaustive search against the same Ground, candidate set, target, and cost ceiling.

The receipt certifies an optimal plan only relative to the supplied candidate sensors and declared costs. It does not certify that those costs match real-world prices, that a sensor has been physically acquired, or that a measurement has already been observed. Acquisition and measurement require separate follow-on evidence.

The example at examples/affine_sensor_planning.py shows a hybrid sensor that becomes sufficient only after closure under a shear action. Its direct row does not itself span the whole target, but the action reveals the missing coordinate.

## Dual obstructions and sensor-acquisition constraints

An affine observer quotient gives a positive factorization result when a requested observation row belongs to its action-closed row space. The dual diagnostic now gives a constructive negative certificate when it does not.

Let (B) be the closed observer basis and (r) a requested row. The implementation finds a canonical state-difference direction (v) over the same prime field such that

[
Bv=0,qquad rv=1.
]

The first identity means that the current observer cannot distinguish (x) from (x+v). Because (B) is closed under every declared action pullback, it also cannot distinguish the two trajectories after any finite action word. Affine biases cancel when taking the difference between the two trajectories. The second identity proves that the requested target observation does distinguish this pair. This is an exact non-factorization witness, not a probabilistic or finite-horizon failure.

Each obstruction can be translated into a necessary sensor-acquisition constraint: at least one new sensor row (c) must satisfy (cv
e0) to distinguish the particular pair certified by (v). This is necessary for resolving that obstruction, but it is not by itself sufficient to recover every target row. The exhaustive affine sensor-subset planner remains the complete sufficiency and optimality check.

Use the source-bound method:

~~~python
diagnosis = document.diagnose_affine_observations(
    required_observation=((0, 1), (1, 0))
)
assert diagnosis.verify(document)

for obstruction in diagnosis.obstructions:
    constraint = obstruction.acquisition_constraint
    assert constraint.verify(diagnosis.quotient)
    print("unseen direction:", obstruction.invisible_direction)
    print("target row:", obstruction.target_row)
~~~

The diagnosis has an EXACT receipt because it exactly characterizes factorization against the declared affine Ground. It binds the source, JSON lens, Ground revision, requested rows, quotient identity, normalized nullspace witnesses, and the associated necessary sensor constraints. Verification rebuilds the quotient and every witness from the source document.

The Lean companion `VLObserver/AffineObstruction.lean` formalizes the abstract separation principle: a witness annihilated by every current factor but not by the requested target rules out any factorization through those coordinates. It also states the corresponding necessary condition for an additional sensor.

## Exact nonlinear polynomial Koopman observers

The affine observer above treats state transitions as affine maps. A more general exact slice is available when the state carrier is a finite prime-field vector space and each action is declared by polynomial coordinate functions.

For prime (p), the carrier is (X=\mathrm{GF}(p)^n). Its scalar-valued polynomial functions have unique reduced representatives in the finite quotient algebra

\[
R_p=\mathrm{GF}(p)[x_0,\ldots,x_{n-1}]/(x_0^p-x_0,\ldots,x_{n-1}^p-x_{n-1}),
\]

so each variable exponent can be reduced to (0,\ldots,p-1). A declared action is a polynomial map (F_a:X\to X). Its Koopman pullback on observables is

\[
U_a(f)=f\circ F_a.
\]

The key distinction is that (F_a) may be nonlinear in the state coordinates, while (U_a) is linear on the finite-dimensional function space: composition distributes over pointwise addition and scalar multiplication. Starting from selected observations (h_1,\ldots,h_m), the observer computes the smallest span closed under every (U_a):

\[
\mathcal K=\operatorname{span}_{\mathrm{GF}(p)}\{U_w h_j: w\in A^*,\ 1\le j\le m\}.
\]

For a basis feature vector (\phi(x)), the result carries exact action matrices (M_a) and an observation decoder (D):

\[
\phi(F_a(x))=M_a\phi(x),\qquad
(h_1(x),\ldots,h_m(x))^T=D\phi(x).
\]

Thus feature evolution reproduces the declared observations after every finite action word. The source carrier remains symbolic: the algorithm does not enumerate the (p^n) states. The source-bound schema is structural-vision.polynomial-ground.v1; construct a document with PolynomialGroundDocument.from_data_ground(...) and call document.observe_polynomial(...).

### Feature rank is not the number of behaviour classes

Consider the nonlinear action (F(x,y)=(x,xy)) over GF(2), with observation (h(x,y)=y). Its pullbacks satisfy (U(h)=xy) and (U(xy)=xy), so the invariant function span has rank two. Yet the four source states fall into three distinct future-observation classes: the state with (x=0,y=1) is observed as one now and zero next; the state with (x=1,y=1) remains observed as one; states with (y=0) remain observed as zero. The rank of a linear feature representation and the cardinality of the exact Moore quotient therefore describe different aspects of the same observer.

### Exactness and limits

The implementation uses sparse canonical polynomial terms and exact prime-field arithmetic. Its default guards are prime at most 257, state dimension at most 64, at most 16 actions and 64 requested observations, feature rank at most 512, at most 20,000 terms per polynomial, at most 200,000 terms across the basis, and at most 5,000,000 charged symbolic work units. Each limit is explicit and configurable. Exceeding a limit refuses the construction; it never truncates the basis and never marks a partial span as exact.

The work units count declared symbolic multiplication and sparse-elimination charges. They are not CPU instruction counts or latency guarantees. The memory figure in the result is a deterministic encoded-structure estimate, not process RSS. The ObservationReceipt records source identity, selected observation names, polynomial Ground, basis, action matrices, decoder, construction work, independent verification work, and the budget used.

This exact closure can still be exponentially large. E-CPU's PFG-001 polynomial-flow experiment provides a useful warning: a simple modular increment source can require an exponentially growing scalar observable recurrence for a particular readout, even though direct arithmetic is efficient. Therefore an exact polynomial Koopman observer is a representation capability, not a promise that every nonlinear system has a compact representation. Future work should compare direct execution, exact polynomial closure, factored/switching closure, and learned or conventional models under the same acquisition, verification, memory, and recovery costs.

The Lean companion in formal/VLObserver/PolynomialKoopman.lean proves that precomposition by any declared state action preserves pointwise addition and scalar multiplication of observables. The general residual-coordinate theorem then gives the all-word feature-dynamics law. The Python implementation constructs and replays the concrete sparse basis and its finite-field matrices.

Run the source-bound example:

~~~bash
python examples/polynomial_koopman_observer.py
~~~

This slice handles fully declared polynomial maps and exact finite-field observations. It does not infer an unknown nonlinear transition law from arbitrary measurement traces, discover a minimal polynomial Ground from black-box samples, or provide a general efficient reachability/decision procedure.

## Resource accounting and receipts

The finite observer workflow records measured latency and source bytes read. These dimensions are enforced against the intention's declared budget. Other ResourceVector dimensions remain available to realizers that expose corresponding measurements. The receipt records which dimensions were measured and enforced.

The receipt binds the same SourceRef and GroundRef used by the intention, its selected representation, the realizer identity, exact output digest, evidence scope, distinguishing witnesses, and measured resource vector.

## API

```python
from structural_vision import DataGround, FiniteGroundDocument

source = DataGround.from_bytes(
    open("system.json", "rb").read(),
    source_id="experiment:system",
    revision="snapshot-1",
)
ground = FiniteGroundDocument.from_data_ground(source)

parity = ground.observe(("parity",))
identity = ground.observe(("identity",))

assert parity.receipt.verify()
assert identity.receipt.verify()
print(parity.state_count, identity.state_count)
```

See `examples/finite_observer.py` for a complete in-memory example.
