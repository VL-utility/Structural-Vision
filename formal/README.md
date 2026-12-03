# Formal mathematical kernel

Structural Vision uses Lean 4 for foundational statements about representation, observation, all-future and bounded future equivalence, layered quotient transitions, action sufficiency, and Ground transformations.

The bounded observer development is in `VLObserver/BoundedObserverQuotient.lean`. It defines horizon-indexed future equivalence, proves that equivalence weakens monotonically as the horizon decreases, and gives the transition map from a horizon-(n+1) quotient to the horizon-n quotient. This adjacent-layer map is the correct contract for bounded observers; same-horizon transition closure is not assumed.


The weighted residual contract is in `VLObserver/WeightedResidual.lean`. It states two separate laws: scalar outputs factor through residual coordinates, and every source transition commutes with an action on those coordinates. An induction proves that the reduced-coordinate system reproduces the source output after every finite action word. The Python implementation additionally constructs the minimal exact rational invariant span and checks its matrix identities.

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

## Proof/implementation relationship

The Lean library specifies mathematical properties of representations and observers. The Python finite-quotient implementation independently computes and replay-checks a quotient for an explicitly declared finite transition system. The Lean theorems establish general contracts over their stated types and hypotheses; the Python tests establish conformance of concrete implementations to finite test cases.

The formal build runs independently of the Python test matrix in GitHub Actions.
