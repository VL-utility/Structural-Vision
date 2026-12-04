# Source-grounded polynomial trace identification

Structural Vision can now move from observed transitions to an exact candidate
family of polynomial action laws, while retaining the original trace bytes,
the declared hypothesis class, and the limits of what the evidence establishes.

## Input Ground

The admitted JSON document uses the
\`structural-vision.polynomial-trace-ground.v1\` schema:

\`\`\`json
{
  "schema": "structural-vision.polynomial-trace-ground.v1",
  "ground_id": "binary-shear-traces",
  "revision": "1",
  "prime": 2,
  "state_dimension": 2,
  "max_total_degree": 1,
  "action_names": ["step"],
  "samples": [
    {"action": "step", "state": [0, 0], "next_state": [0, 0]},
    {"action": "step", "state": [1, 0], "next_state": [1, 1]},
    {"action": "step", "state": [0, 1], "next_state": [1, 0]}
  ]
}
\`\`\`

Every transition sample binds a declared action, an input state, and an output
state. Coordinates are exact integers or exact rational values coercible into
the selected prime field. Binary floating-point and boolean coordinates are
refused. The total-degree bound is part of the Ground identity.

## Exact identification

For each action and output coordinate, the learner builds the finite-field
design matrix by evaluating every reduced monomial in the declared hypothesis
class at every supplied input state.

It solves the exact linear system

\[
A c = b
\]

and computes the complete coefficient nullspace. The result contains:

- A particular polynomial that fits every supplied transition.
- The design rank and monomial count for each action coordinate.
- A basis for every unconstrained coefficient direction.
- An exact distinguishing input for each nonzero nullspace direction.
- A rank-complete recovery-query basis whose response matrix has full column rank on the coefficient nullspace.
- Explicit work and witness-search accounting.

A coordinate is unique precisely when its nullspace is zero. An action is
unique when all of its coordinate fits are unique. The full identification is
unique when every declared action has a unique coordinate map.

This is an exact statement relative to the supplied sample set and the
declared reduced-polynomial total-degree class. It is not unrestricted
nonlinear law discovery, and it does not establish that an external physical
system is faithfully captured by that class.

### Rank-complete recovery queries

The individual distinguishing inputs separate the representative candidate
from each basis direction, but those individual witnesses need not collectively
identify every linear combination of nullspace directions. The identifier
therefore also constructs a recovery-query basis.

Let (N_1,ldots,N_k) be a basis of the coefficient nullspace. A query at state
(x) contributes the row

[
r(x)=(N_1(x),ldots,N_k(x)).
]

The planner maintains the span of previously acquired rows. If its nullspace
still contains a nonzero coefficient vector (lambda), it forms the
nonzero polynomial (G_lambda=sum_ilambda_iN_i) and constructs a state
where (G_lambda(x)
e0). The new row is therefore independent of all
previous rows. After exactly (k) such queries, the response matrix has full
column rank and the remaining coefficient ambiguity is eliminated.

This construction does not enumerate the carrier (GF(p)^n). Each recovery
query records its response against every nullspace basis polynomial, allowing
the predicted output for any affine-family coefficient vector to be evaluated
exactly. For a coordinate with nullity (k), the construction returns exactly (k)
independent queries. Since each transition observation supplies only one
scalar for that output coordinate, this is cardinality-minimal for that
coordinate. Sharing acquisition inputs across output coordinates and
minimizing external measurement cost remain separate planning problems.

## Source, Ground, intention, and receipt

Use \`PolynomialTraceGroundDocument.from_data_ground\` to bind the strict JSON
lens and the original DataGround source identity. Calling \`identify()\`:

1. Constructs a Ground for the declared finite-field and polynomial class.
2. Creates an ObserverIntention covering the action family and degree bound.
3. Solves and deterministically replays the exact affine solution family.
4. Produces a content-addressed RepresentationRef and ObservationReceipt.
5. Marks unique fits EXACT and underdetermined fits INDETERMINATE.
6. Binds every distinguishing query as a receipt witness.

A receipt's EXACT status means the polynomial is uniquely identified within
the declared hypothesis class from the admitted samples. It is not a claim
that those samples are complete observations of the real system.

## Candidate materialization and observer reduction

A single candidate transition Ground may only be materialized when the fit is
unique. The generated DataGround records the original SourceRef, the
identification representation, and the identification receipt in its
provenance.

\`\`\`python
from pathlib import Path

from structural_vision import (
    DataGround,
    PolynomialTraceGroundDocument,
)

source = DataGround.from_bytes(
    Path("traces.json").read_bytes(),
    source_id="experiment-17",
    revision="capture-1",
)
document = PolynomialTraceGroundDocument.from_data_ground(source)
identified = document.identify()

if identified.unique:
    candidate_ground = identified.build_candidate_ground(document)
    observer = identified.observe_candidate(document)
    assert observer.verify(candidate_ground)
else:
    print(identified.distinguishing_queries)
\`\`\`

The resulting PolynomialGround can use the existing exact polynomial Koopman
observer. Its own receipt is bound to the generated candidate source, whose
provenance carries the parent trace source and identification receipt. Thus
the observer reduction remains explicitly connected to the evidence from
which the candidate law was derived.

Underdetermined fits deliberately refuse single-model materialization. The
candidate polynomial is only a representative of an affine family; choosing
it as though it were uniquely identified would discard valid alternatives.

## Limits and status

The implementation uses exact finite-field arithmetic, declared monomial and
work budgets, and deterministic full recomputation for result verification.
The verification replay uses the same Python identification implementation;
it is not yet an independently implemented second solver or a Lean proof of
the interpolation and recovery-query theorems. The recovery-query construction
is checked by exact nullspace recomputation and finite-field tests. The
existing Lean kernel continues to cover the representation, observer, affine,
residual, and Koopman contracts.

Future work should formalize the finite-field interpolation and nullspace
witness theorem, add independent solver cross-checks, and connect distinguishing
queries to an active measurement planner that accounts for acquisition cost.


## Shared acquisition planning

When traces leave coefficient ambiguity, call `identified.plan_acquisitions(document, ...)`. The planner deduplicates action/state inputs across output coordinates because each transition returns the complete successor vector. It exhaustively minimizes exact rational acquisition cost over the generated witness states or explicitly supplied alternatives, subject to full nullspace rank for every action. The source-bound plan has its own intention, representation, receipt, replay, and resource accounting. See [Shared polynomial transition acquisition](polynomial-shared-acquisition.md). The planner does not execute acquisitions and claims optimality only within its declared candidate set.
