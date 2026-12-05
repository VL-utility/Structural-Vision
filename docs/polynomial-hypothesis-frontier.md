# Iterative polynomial hypothesis frontier

The one-step PolynomialHypothesisExpansionEngine compares degree d with degree
d+1. The frontier engine composes that operation until the finite-field
reduced-polynomial degree cap n(p-1) is reached or a caller-declared step bound
is exhausted.

Each edge retains its own derived Ground, source-bound identification,
nullspace quotient decomposition, distinguishing-input witnesses, and weighted
acquisition insight receipt. The aggregate result binds the whole parent chain
to the original SourceRef and reports the degree reached, why traversal stopped,
the added nullity at every adjacent degree, per-action nullity changes,
proposed distinguishing states, insight completeness, and aggregate resource use.

A frontier is marked complete only when the maximum reduced degree is reached.
Completeness does not mean that the transition law is uniquely identified: the
final model class may retain nonzero nullspace directions. The epistemic status
is EXACT only when the full degree frontier has been traversed and the terminal
identification is unique; otherwise it is INDETERMINATE.

No proposed transition is executed. actual_acquisition_performed remains false,
and reported states are experimental designs rather than physical measurements
or hardware attestations.

## Example

```python
frontier = identification.expand_hypothesis_frontier(document)
assert frontier.verify(document)
for step in frontier.frontier_report.steps:
    print(step.base_degree, step.expanded_degree, step.added_nullity)
print(frontier.frontier_report.stop_reason, frontier.terminal_nullity)
```

Use PolynomialHypothesisFrontierEngine(max_degree_steps=...) to cap traversal
explicitly. A capped result is a valid partial frontier and is never reported
as full coverage.

## Verification

```bash
pytest -q tests/test_polynomial_hypothesis_frontier.py tests/test_polynomial_hypothesis_expansion.py
```
