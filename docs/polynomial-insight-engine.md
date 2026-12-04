# Polynomial insight and acquisition engines

## Why a greedy engine is exact here

Fix an action a with k_a remaining coefficient directions. Every candidate
transition state x contributes one row r_(a,x) in GF(p)^k_a. The candidate
set is partitioned by action. Embed each row into the corresponding block of
the direct sum V = direct_sum_a GF(p)^k_a, with zeros in every other action
block. A set of acquisitions is independent exactly when its response rows
are independent within every action. These rows therefore represent a
direct-sum linear matroid.

A rank-complete acquisition set spans V. Any minimum-cost spanning set can
be reduced to a basis without increasing cost; with the declared non-negative
costs, a minimum-cost solution is a minimum-weight basis. The weighted
matroid greedy theorem gives an exact algorithm:

1. Sort candidate transitions by exact rational cost, then by stable name.
2. Accept a candidate exactly when its response row increases current rank.
3. Stop after considering the declared candidate set.

The accepted rows form a minimum-cost basis whenever the candidate set spans
all action coefficient spaces. If it does not span them, the result is a
minimum-cost maximal independent set and reports precisely which dimensions
remain unidentified. This avoids enumerating all 2^n subsets and removes the
legacy planner's 16-option limit for this new engine.

This is not a heuristic. The optimality claim is exact but scoped to the
declared candidate set. Full-carrier mode enumerates every state in GF(p)^n,
subject to an explicit state and candidate budget; in that mode, the result
is optimal across the entire finite state carrier for the declared polynomial
hypothesis class.

In full-carrier mode, rank completeness is guaranteed for the repository's
reduced-polynomial representation: the nullspace directions are linearly
independent canonical reduced polynomials, and a nonzero reduced polynomial
cannot vanish at every point of GF(p)^n. Therefore evaluation over the whole
carrier separates every nonzero coefficient combination. The engine treats a
failure of this invariant as an internal error rather than returning an
apparently complete report.

## The linear acquisition engine

The LinearAcquisitionEngine is reusable beyond polynomial identification. It
accepts action-labelled finite-field response rows and exact non-negative
rational costs. Its output includes:

- the selected minimum-cost independent rows;
- exact rank before and after each accepted row;
- the right-kernel basis immediately before that experiment;
- the innovation profile, obtained by pairing the candidate row with each
  unresolved mode;
- redundant candidates already in the span of earlier, cheaper (or
  tie-broken earlier) rows;
- each action's remaining right-kernel basis.

A candidate row r increases rank precisely when it does not annihilate the
current right kernel. If that kernel has canonical basis v_1,...,v_s, its
innovation profile is

    (r dot v_1, ..., r dot v_s).

The profile is nonzero exactly when the new measurement contributes an
independent constraint. Its coordinates are interpreted relative to the
stored unresolved_modes_before basis, not as basis-free physical labels.

## The polynomial insight engine

The PolynomialInsightEngine builds those response rows directly from a
PolynomialIdentificationResult.

By default it enumerates every state in the finite carrier GF(p)^n for every
action that still has a nonzero coefficient nullspace. Every state is
evaluated against the common nullspace basis once per action. Because one
transition returns the entire successor vector, one selected state supplies
the same response row to every output-coordinate fit for that action; the
acquisition cost is charged once.

For each selected experiment the report includes:

- the input state and its exact nullspace response vector;
- the innovation profile against the previously unresolved polynomial
  combinations;
- those polynomial combinations themselves;
- how many output coordinates benefit from that one transition;
- the rank increase and the remaining dimension.

If the candidate set is incomplete, the report also constructs explicit
polynomial combinations that still vanish on every selected acquisition.
These are actionable counterexamples to any claim that the current query
set has finished identifying the law.

For candidate sets of at most 16 options, the engine cross-checks its result
against the existing exhaustive subset planner. Larger sets are checked by
independent exact replay of the greedy procedure; the exhaustive cross-check
is marked as not run. This keeps verification honest while allowing the new
engine to scale past the legacy search bound.

## Example

```python
from structural_vision import (
    PolynomialInsightEngine,
    PolynomialTransitionSample,
    identify_polynomial_actions,
)

samples = (
    PolynomialTransitionSample("hidden", (0, 0), (0, 0)),
    PolynomialTransitionSample("hidden", (1, 0), (1, 0)),
)
identification = identify_polynomial_actions(
    samples,
    ("hidden",),
    prime=2,
    state_dimension=2,
    max_total_degree=1,
)

report = PolynomialInsightEngine().analyze(
    identification,
    acquisition_costs={
        ("hidden", (0, 1)): 3,
        ("hidden", (1, 1)): 1,
    },
)

assert report.complete
print(report.to_dict())
```

## Boundaries

- The engine operates inside the declared finite-field polynomial hypothesis
  class. It does not establish that the real process is polynomial or that the
  degree bound is physically correct.
- Full-carrier enumeration is refused when p^n or the total action/state
  candidate count exceeds configured limits. It never silently samples a
  subset and then claims whole-carrier optimality.
- Exact rational costs are supplied assumptions, not measured operational
  costs unless independently calibrated by the caller.
- The engine identifies informative input states; it does not execute
  physical acquisitions or authenticate returned transition measurements.
  The source-bound planning and observation-reconciliation layers retain that
  separate responsibility.
- The weighted matroid optimality theorem is documented and regression-tested
  against exhaustive subset search on small candidate systems. The current
  Lean kernel has not yet formalized the weighted matroid greedy theorem or
  the finite-field RREF implementation.
