# Formal mathematical kernel

Structural Vision uses Lean 4 for foundational statements about representation, observation, all-future and bounded future equivalence, layered quotient transitions, action sufficiency, and Ground transformations.

The bounded observer development is in `VLObserver/BoundedObserverQuotient.lean`. It defines horizon-indexed future equivalence, proves that equivalence weakens monotonically as the horizon decreases, and gives the transition map from a horizon-(n+1) quotient to the horizon-n quotient. This adjacent-layer map is the correct contract for bounded observers; same-horizon transition closure is not assumed.


The weighted residual contract is in `VLObserver/WeightedResidual.lean`. It states two separate laws: scalar outputs factor through residual coordinates, and every source transition commutes with an action on those coordinates. An induction proves that the reduced-coordinate system reproduces the source output after every finite action word. The Python implementation additionally constructs the minimal exact rational invariant span and checks its matrix identities.


The affine observer contract is in `VLObserver/AffineObserver.lean`. Its quotient transition has an explicit action-specific bias term. The Lean proof establishes that the projection of a source trajectory equals the trajectory of the affine quotient for every ordered finite action word, and that a factored observation is consequently preserved. The concrete prime-field basis and matrix identities are constructed and replay-checked in Python.


The affine dual-obstruction contract is in `VLObserver/AffineObstruction.lean`. It formalizes that a state-difference witness annihilated by every current observer factor, but separated by a requested target, rules out any factorization through the current coordinates. The sensor contract isolates the necessary nonzero-pairing condition without claiming that one such condition is sufficient for a full sensor plan.


The polynomial Koopman contract is in VLObserver/PolynomialKoopman.lean. It proves that precomposition by an arbitrary source action preserves pointwise addition and scalar multiplication of observables; no linearity of the underlying state transition is assumed. Its realization alias reuses the general residual-coordinate theorem to state all-word feature evolution. The concrete reduced-polynomial prime-field basis and action matrices are constructed and replay-checked in Python.

## Polynomial response innovation and rank growth

`VLObserver/InnovationRank.lean` separates the response-row innovation criterion into explicit mathematical layers. `ResponseRowSpaceDuality.outsideRowSpan_iff_nonzeroKernelPairing` states that a candidate row is outside the current row span exactly when it pairs nontrivially with some current right-kernel mode. `ResponseRowRankModel.rankInsert_iff_nonzeroKernelPairing` composes that duality with the rank-one insertion law.

`PivotedKernelCoordinates` then records a nonzero pivot profile entry and the exact elimination/reconstruction laws for that pivot. The kernel after adding the response is proved bijective with the assignments to the remaining free coordinates; the accompanying rank-nullity theorem shows that a one-coordinate kernel reduction raises rank by exactly one.

Important proof boundary: the duality law, rank insertion law, and pivot solve/reconstruction laws are explicit certificate fields. The module proves their consequences without external algebra dependencies, but does not yet derive those fields from the concrete finite-field RREF implementation. The Python acquisition tests independently exercise the innovation/rank equivalence on exhaustive small-field matrix families. The next formal refinement is the verified RREF-to-certificate construction.
## Build

The project is pinned to Lean 4.36.0:

```bash
cd formal
lake build
```

The package includes two source lineages:

- `VLMath` — structure, representation, observer, compatible transformations, and finite examples from VL-Math.
- `VLObserver` — future-observation equivalence, quotient transition preservation, action-sufficiency, fiber factorization, and Ground-preservation results from VL-Buildout.

`StructuralVision.lean` is the unified import root. The copied source files retain their original namespaces and theorem names so the mathematical lineage remains visible.

## Canonical shared VL-Math extensions

The small `formal/VLMath` tree in this repository is a vendored foundational subset, not a second source of truth for the complete evolving quotient theory. The canonical Lean developments are maintained in [VL-Math](https://github.com/VL-utility/VL-Math):

- [Time-varying future-observer completion](https://github.com/VL-utility/VL-Math/blob/main/VLMath/Core/TimeVaryingFutureObserver.lean) composes changing observer families with scheduled source dynamics. It proves maximality of the evolving future kernel and constructs the quotient transition between adjacent future quotients ([PR #38](https://github.com/VL-utility/VL-Math/pull/38)).
- [Nested affine observer row spaces](https://github.com/VL-utility/VL-Math/blob/main/VLMath/Core/AffineObserverSubspace.lean) proves restriction and affine-commutation laws for nested pullback-invariant covector spaces ([PR #32](https://github.com/VL-utility/VL-Math/pull/32)).
- [Affine observer coordinates](https://github.com/VL-utility/VL-Math/blob/main/VLMath/Core/AffineObserverCoordinates.lean) provides the chosen-basis matrix realization of the intrinsic future-observable feature space.
- [Finite-field affine certificates](https://github.com/VL-utility/VL-Math/blob/main/VLMath/Core/FiniteAffineCertificate.lean) verifies finite-field packet witnesses for exact future-observable row-space span, minimal rank, observer equivalence, and quotient execution ([PR #39](https://github.com/VL-utility/VL-Math/pull/39)).

Keep Structural Vision's `VLObserver` contracts focused on its own source-evidence, bounded-horizon, weighted-residual, and Ground-preservation boundaries. When a new theorem is general-purpose representation or quotient mathematics, extend VL-Math first and reference the canonical theorem here rather than copying a fork that can drift.

## Proof/implementation relationship

The Lean library specifies mathematical properties of representations and observers. The Python finite-quotient implementation independently computes and replay-checks a quotient for an explicitly declared finite transition system. The Lean theorems establish general contracts over their stated types and hypotheses; the Python tests establish conformance of concrete implementations to finite test cases.

The formal build runs independently of the Python test matrix in GitHub Actions.
