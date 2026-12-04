# Polynomial acquisition observation reconciliation

The shared acquisition planner produces exact action/state requests but never
performs measurements. This layer accepts returned transition records,
checks them against the plan, appends them to a new immutable trace Ground, and
reruns exact polynomial identification.

## Basic flow

~~~python
document = PolynomialTraceGroundDocument.from_data_ground(source)
identified = document.identify()
plan = identified.plan_acquisitions(document)

# These records must come from the caller's acquisition/observation pathway.
returned = [
    PolynomialTransitionSample(
        option.action,
        option.state,
        measured_successor_for(option),
    )
    for option in plan.selected_acquisitions
]

reconciled = plan.reconcile_observations(document, returned)
assert reconciled.complete
assert reconciled.receipt.verify()
assert reconciled.verify(document, plan)

updated_document = reconciled.reconciled_document
updated_identification = reconciled.updated_identification
~~~

The API does not invoke a realizer, sensor, device, or external process.
The measured_successor_for expression above is an application-supplied
operation, not a Structural Vision API. The input records are treated as
caller-supplied assertions. Their numerical values are normalized exactly
into the declared prime field, but their physical origin is not independently
authenticated.

## Strict and partial batches

By default, a batch must contain exactly one returned sample for every
selected action/state pair. Duplicate pairs, unselected pairs, undeclared
actions, malformed vectors, and inexact finite-field scalars are refused.

A receiver may return a partial batch explicitly:

~~~python
partial = plan.reconcile_observations(
    document,
    returned_subset,
    allow_partial=True,
)
assert not partial.complete
print(partial.pending_acquisitions)
~~~

Partial reconciliation preserves the supplied observations and identifies
the remaining ambiguity. The pending requests remain explicit; they are not
silently treated as completed.

## Append-only provenance

The new trace Ground preserves every parent sample and appends the normalized
returned transitions. Its SourceRef provenance binds:

- the parent trace source and Ground;
- the parent identification receipt;
- the exact acquisition-plan receipt and selection digest;
- the observation-batch digest;
- the resulting appended source and updated identification.

The reconciliation receipt is replayable against the parent document and plan.
It records deterministic finite-field normalization, request matching,
append-only construction, and exact re-identification.

## Evidence boundary

This is observation reconciliation, not an execution engine. In particular:

- external_observation_authentication is not-performed;
- physical_acquisition_authentication is not-established;
- the reconciler does not claim that hardware performed a measurement;
- a unique updated fit is unique only within the declared polynomial
  hypothesis class and submitted trace set.

A later realizer integration can provide receiver-owned execution, backend
identity, signed observation bundles, and independent verification. This
module deliberately does not manufacture those guarantees.
