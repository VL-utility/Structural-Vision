# Shared polynomial transition acquisition

Structural Vision combines coefficient ambiguity across every output coordinate
of each polynomial action before planning additional measurements.

## Why acquisitions are shared

For one declared action, every output coordinate is fitted using the same input
states and therefore the same design matrix \(A\). Its coefficient nullspace
is common across output coordinates:

\[
\ker(A_0)=\ker(A_1)=\cdots=\ker(A_{n-1})=\ker(A).
\]

A single acquisition at \((a,x)\) returns the full successor vector \(F_a(x)\).
It adds one evaluation row to every output coordinate's coefficient design
simultaneously. The acquisition is charged once per action/state pair, not
once per output coordinate.

## Candidate set and optimization

The default candidate set is the deduplicated union of individual
distinguishing-input states and rank-complete recovery-query states.
Additional candidate action/state pairs can be supplied explicitly through
\`PolynomialAcquisitionOption\`. Costs are exact non-negative rationals.

For each action, the planner evaluates the shared nullspace basis at every
selected candidate state and constructs the response matrix

\[
R_a[x,j]=N_{a,j}(x).
\]

A plan is complete precisely when

\[
\operatorname{rank}(R_a)=\dim\ker(A_a)
\quad\text{for every declared action }a.
\]

The planner exhaustively searches all subsets of at most sixteen candidate
acquisitions, minimizes total declared cost, and breaks exact ties by the
lexicographic tuple of option names. A cost ceiling can make a plan infeasible.

The optimality claim is scoped to the declared candidate set. The search does
not prove global minimum cost over every point in \(GF(p)^n\). The rank
objective is exact for each candidate subset, and the chosen subset is the
minimum-cost complete subset among the enumerated options.

## Source-bound planning

After identifying a trace Ground:

\`\`\`python
document = PolynomialTraceGroundDocument.from_data_ground(source)
identified = document.identify()

plan = identified.plan_acquisitions(
    document,
    default_cost=1,
    max_cost=8,
)

if plan is None:
    print("No rank-complete plan fits the cost ceiling")
else:
    print("Selected:", plan.selected_names)
    print("Cost:", plan.total_cost)
    print("Receipt valid:", plan.receipt.verify())
    print("Source replay:", plan.verify(document))
\`\`\`

Generated-candidate costs may be overridden with a mapping keyed by
\`(action_name, canonical_state_tuple)\`. To explore other possible input
states, provide explicit \`PolynomialAcquisitionOption\` objects. Duplicate
action/state pairs are refused because they represent the same transition
acquisition.

The result is a plan, not an acquisition execution. Its receipt records
\`actual_acquisition_performed: false\`. A separate receiver/realizer must
perform the selected transition requests, retain returned state vectors, and
submit the new traces to identification again.

## Shared action rank and output coordinates

The identifier verifies that all output-coordinate coefficient nullspaces
for one action are identical, as required by their shared input design matrix.
The acquisition planner uses this shared basis once. The receipt records the
number of output coordinates returned by each transition.

## Resource and evidence boundaries

The search returns the exhaustive optimality trace for the candidate pool,
selected action/state pairs, action-wise rank completion, rational costs, and
source/identification identities. It enforces the declared subset-count,
latency, compute, memory, verification, and byte-read budgets.

The finite-field rank construction is exact. The planner is not a minimum-cost
sensor network design across multiple hardware channels, does not combine
different actions into one transition, and does not assert that a planned
measurement has actually been observed.
