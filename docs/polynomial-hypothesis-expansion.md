# Weighted greedy proof, source-bound insights, and hypothesis expansion

## 1. Weighted matroid greedy optimality

The action-labelled response rows form a direct sum of finite-field vector
matroids. The implementation orders candidates by exact cost and accepts a
row exactly when it increases the rank of its action block. On a candidate
set spanning every coefficient space, the selected rows form a minimum-cost
basis of that candidate set.

The formal kernel now contains formal/VLObserver/WeightedMatroidGreedy.lean.
Its WeightedGreedyExchangeSystem.greedyBasis_minimumCost theorem proves the
well-founded exchange argument:

- every feasible competitor is assigned a natural-number distance to the
  greedy basis;
- every non-terminal competitor admits a feasible exchange that strictly
  reduces that distance;
- the exchange does not increase total cost;
- distance zero is the terminal optimal case.

Strong induction proves that no feasible basis is cheaper than the greedy
basis. The interface is cost-representation agnostic; exact rational costs
can be scaled to integer costs using a common positive denominator.

**Formal boundary:** Lean proves global optimality from the weighted
basis-exchange law. It does not yet derive that law from the concrete
finite-field RREF implementation and vector-matroid axioms. The Python engine
continues to produce exact response rows and replayable rank-growth traces,
while small systems are cross-checked against exhaustive subset search.
The Lean file makes the missing instantiation proof explicit rather than
claiming the algorithm itself has already been verified end to end.

## 2. Source-bound insight receipts

PolynomialTraceIdentificationResult.discover_acquisition_insights and
bind_polynomial_acquisition_insights attach a PolynomialAcquisitionInsightReport
to:

- the original DataGround SourceRef;
- the trace Ground and interpretation lens;
- the parent identification receipt;
- the exact weighted response-row analysis;
- the selected candidate transitions, residual ambiguity modes, and declared
  optimality scope.

The receipt includes a canonical output digest, replay witnesses, resource
accounting, and an explicit statement that no acquisition was executed.
Complete candidate-span results receive EXACT status; an exact report that
leaves coefficient modes unresolved receives INDETERMINATE status.

The binder independently replays the full-carrier or caller-declared
candidate analysis before producing the receipt. This turns the insight report
into a durable link in the trace-to-experiment provenance chain.

## 3. Expanding the polynomial hypothesis

PolynomialHypothesisExpansionEngine advances a source-bound hypothesis
from total degree d to d+1, provided d is below the maximum reduced degree
n(p-1).

Let K_d be the coefficient nullspace of the original trace design matrix
inside the degree-d monomial basis. Embed it into the expanded coefficient
space. Let K_(d+1) be the nullspace in the enlarged basis. Since the model
classes are nested, K_d embeds into K_(d+1). The engine constructs a linear
complement for the quotient

    K_(d+1) / K_d.

Each complement vector is a genuinely new ambiguity direction: it is a
sample-invisible polynomial admitted by the enlarged degree class, but it
cannot be represented as an ambiguity already available in the original
degree class.

For each new direction q, the engine finds a state x satisfying q(x) != 0.
At that state, it records the baseline successor vector and a separate
alternative successor vector for each output coordinate obtained by adding
q to that coordinate's candidate polynomial. One acquired transition
returns all coordinates, so a single state can reveal each coordinate's
coefficient in that new direction.

The expanded identification is itself source-bound to a derived Ground whose
revision and evidence name the parent Ground and parent identification
receipt. A nested insight receipt then ranks experiments for the full
expanded nullspace. The outer expansion receipt binds both Ground revisions,
both identification receipts, every quotient direction, distinguishing
state, and the nested insight receipt.

## 4. Interpretation boundaries

- A degree expansion is a model-class sensitivity analysis, not evidence that
  the external process is physically polynomial of the expanded degree.
- A new nullspace direction is an alternative law consistent with the
  admitted samples; it is not itself a discovered physical mechanism.
- A distinguishing state is a proposed experiment. No hardware call or
  physical measurement occurs in these engines.
- Full-carrier insight optimality applies only when the finite carrier can be
  fully enumerated within declared limits. Explicit-candidate optimality is
  scoped to that declared set.
- Cost optimality is relative to supplied exact costs. It is not an empirical
  claim about real-world execution time or resource prices.