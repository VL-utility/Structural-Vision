import pytest
from dataclasses import replace

from structural_vision.contracts import ResourceVector, canonical_bytes
from structural_vision.data_ground import DataGround
from structural_vision.polynomial_identification import PolynomialTransitionSample
from structural_vision.polynomial_trace_ground import (
    POLYNOMIAL_TRACE_GROUND_SCHEMA,
    PolynomialTraceGroundDocument,
)
from structural_vision.polynomial_acquisition_reconciliation import (
    PolynomialAcquisitionReconciliationRefused,
    reconcile_polynomial_trace_acquisitions,
)


def underdetermined_document():
    payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "acquisition-reconciliation-fixture",
        "revision": "1",
        "prime": 2,
        "state_dimension": 2,
        "max_total_degree": 1,
        "action_names": ["step"],
        "samples": [
            {"action": "step", "state": [0, 0], "next_state": [0, 0]},
        ],
    }
    source = DataGround.from_bytes(
        canonical_bytes(payload),
        source_id="acquisition-reconciliation-fixture",
        revision="capture-1",
    )
    return PolynomialTraceGroundDocument.from_data_ground(source)


def make_plan():
    document = underdetermined_document()
    identification = document.identify()
    plan = identification.plan_acquisitions(document)
    assert plan is not None
    assert plan.verify(document)
    assert plan.recovery_complete
    assert len(plan.selected_acquisitions) >= 2
    return document, plan


def zero_law_observations(plan, options=None):
    selected = plan.selected_acquisitions if options is None else options
    return tuple(
        PolynomialTransitionSample(item.action, item.state, (0, 0))
        for item in selected
    )


def test_complete_reconciliation_appends_and_identifies_a_unique_trace():
    document, plan = make_plan()
    observations = zero_law_observations(plan)

    result = plan.reconcile_observations(document, observations)

    assert result.complete
    assert result.unique
    assert result.receipt.verify()
    assert result.verify(document, plan)
    assert len(result.reconciled_document.samples) == (
        len(document.samples) + len(observations)
    )
    provenance = result.reconciled_document.data_ground.source.provenance
    assert provenance["parent_source_ref_digest"] == document.data_ground.source.digest
    assert provenance["acquisition_plan_receipt_digest"] == plan.receipt.receipt_digest
    assert provenance["observation_origin"] == "caller-supplied-transition-assertions"
    assert provenance["external_observation_authentication"] == "not-performed"
    assert provenance["physical_acquisition_performed_by_reconciler"] is False
    assert result.updated_identification.verify(result.reconciled_document)


def test_partial_reconciliation_is_explicit_and_preserves_pending_requests():
    document, plan = make_plan()
    partial = zero_law_observations(plan, plan.selected_acquisitions[:1])

    with pytest.raises(
        PolynomialAcquisitionReconciliationRefused, match="incomplete"
    ):
        reconcile_polynomial_trace_acquisitions(document, plan, partial)

    result = plan.reconcile_observations(
        document, partial, allow_partial=True
    )

    assert not result.complete
    assert len(result.pending_acquisitions) == len(plan.selected_acquisitions) - 1
    assert len(result.reconciled_document.samples) == len(document.samples) + 1
    assert result.receipt.metadata["complete"] is False
    assert result.verify(document, plan)


def test_reconciliation_rejects_duplicate_unselected_and_malformed_observations():
    document, plan = make_plan()
    first = zero_law_observations(plan, plan.selected_acquisitions[:1])[0]

    with pytest.raises(PolynomialAcquisitionReconciliationRefused, match="duplicate"):
        plan.reconcile_observations(
            document, (first, first), allow_partial=True
        )

    with pytest.raises(PolynomialAcquisitionReconciliationRefused, match="not selected"):
        plan.reconcile_observations(
            document,
            (PolynomialTransitionSample("step", (0, 0), (0, 0)),),
            allow_partial=True,
        )

    with pytest.raises(PolynomialAcquisitionReconciliationRefused, match="dimension"):
        plan.reconcile_observations(
            document,
            (PolynomialTransitionSample("step", first.state, (0,)),),
            allow_partial=True,
        )

    with pytest.raises(PolynomialAcquisitionReconciliationRefused, match="scalar"):
        plan.reconcile_observations(
            document,
            (PolynomialTransitionSample("step", (True, 0), (0, 0)),),
            allow_partial=True,
        )


def test_reconciliation_refuses_a_plan_from_another_parent_source():
    document, plan = make_plan()
    other_payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "different-ground",
        "revision": "1",
        "prime": 2,
        "state_dimension": 2,
        "max_total_degree": 1,
        "action_names": ["step"],
        "samples": [{"action": "step", "state": [0, 0], "next_state": [0, 0]}],
    }
    other = PolynomialTraceGroundDocument.from_data_ground(
        DataGround.from_bytes(
            canonical_bytes(other_payload),
            source_id="different-source",
            revision="capture-1",
        )
    )
    with pytest.raises(PolynomialAcquisitionReconciliationRefused, match="does not verify"):
        plan.reconcile_observations(
            other, zero_law_observations(plan)
        )


def test_reconciliation_receipt_and_payload_tampering_fail_replay():
    document, plan = make_plan()
    result = plan.reconcile_observations(document, zero_law_observations(plan))

    forged_payload = dict(result.result_payload)
    forged_payload["physical_acquisition_authentication"] = "verified"
    forged = replace(result, result_payload=forged_payload)
    assert not forged.verify(document, plan)

    forged_intention = replace(
        result.intention,
        observation={**dict(result.intention.observation), "allow_partial": True},
    )
    assert not replace(result, intention=forged_intention).verify(document, plan)


def test_reconciliation_obeys_its_compute_budget():
    document, plan = make_plan()
    with pytest.raises(PolynomialAcquisitionReconciliationRefused):
        plan.reconcile_observations(
            document,
            zero_law_observations(plan),
            budget=ResourceVector(compute_ops=0),
        )
