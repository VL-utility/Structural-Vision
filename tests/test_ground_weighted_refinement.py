import json
from dataclasses import replace
from fractions import Fraction

import pytest

from structural_vision.contracts import ObserverIntention, ResourceVector
from structural_vision.data_ground import DataGround
from structural_vision.finite_observer import FINITE_GROUND_SCHEMA, FiniteGroundDocument, FiniteGroundRefused
from structural_vision.ground_refinement import GroundGuidedStatus


def four_cycle_document():
    states = ["s0", "s1", "s2", "s3"]
    payload = {
        "schema": FINITE_GROUND_SCHEMA,
        "ground_id": "ground-guided-weighted-cycle",
        "revision": "1",
        "states": states,
        "actions": ["advance"],
        "transitions": {
            "s0": {"advance": "s1"},
            "s1": {"advance": "s2"},
            "s2": {"advance": "s3"},
            "s3": {"advance": "s0"},
        },
        "observations": {
            "s0": {"weight": 1, "tag": "same", "constant": 7},
            "s1": {"weight": 2, "tag": "same", "constant": 7},
            "s2": {"weight": 3, "tag": "same", "constant": 7},
            "s3": {"weight": 4, "tag": "same", "constant": 7},
        },
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return FiniteGroundDocument.from_data_ground(
        DataGround.from_bytes(
            raw,
            source_id="ground-guided-refinement-fixture",
            revision="snapshot-1",
        )
    )


def test_ground_api_refines_to_a_source_bound_all_word_certificate():
    document = four_cycle_document()
    result = document.refine_weighted(
        "weight",
        initial_state="s0",
        max_refinements=12,
    )

    assert result.status is GroundGuidedStatus.CERTIFIED
    assert result.certified
    assert result.refinements_used >= 1
    assert result.receipt.status.value == "exact"
    assert result.receipt.verify()
    assert result.verify(document)
    assert "all-finite-action-words" in result.receipt.evidence_scope
    assert all(
        step.rank_after >= step.rank_before
        for step in result.refinement.steps
    )

    for length in range(40):
        state = document.states[length % 4]
        assert result.model.predict(("advance",) * length) == Fraction(
            document.outputs[state]["weight"]
        )


def test_zero_budget_keeps_disproved_candidate_unknown_and_receipted():
    document = four_cycle_document()
    result = document.refine_weighted(
        "weight",
        initial_state="s0",
        max_refinements=0,
    )

    assert result.status is GroundGuidedStatus.BUDGET_EXHAUSTED
    assert not result.certified
    assert result.last_counterexample is not None
    assert result.refinement.last_ground_output != result.refinement.last_candidate_output
    assert result.receipt.status.value == "unknown"
    assert result.receipt.witnesses
    assert "candidate-not-certified" in result.receipt.evidence_scope
    assert result.verify(document)


def test_constant_scalar_field_certifies_without_refinement():
    document = four_cycle_document()
    result = document.refine_weighted("constant", initial_state="s0")

    assert result.status is GroundGuidedStatus.CERTIFIED
    assert result.refinements_used == 0
    assert result.model.predict(("advance",) * 100) == Fraction(7)
    assert result.verify(document)


def test_ground_guided_result_rejects_payload_and_intention_substitution():
    document = four_cycle_document()
    result = document.refine_weighted("weight", initial_state="s0")

    altered_payload = dict(result.result_payload)
    altered_payload["status"] = "forged"
    forged_result = replace(result, result_payload=altered_payload)
    assert not forged_result.verify(document)

    forged_intention = replace(
        result.intention,
        horizon=1,
    )
    forged_contract = replace(result, intention=forged_intention)
    assert not forged_contract.verify(document)


def test_ground_guided_refinement_enforces_byte_read_budget():
    from structural_vision.contracts import ResourceVector

    document = four_cycle_document()
    with pytest.raises(FiniteGroundRefused, match="byte-read budget"):
        document.refine_weighted(
            "weight",
            budget=ResourceVector(bytes_read=1),
        )


def test_ground_guided_refinement_refuses_unknown_fields_and_inexact_scalars():
    document = four_cycle_document()
    with pytest.raises(FiniteGroundRefused, match="declared"):
        document.refine_weighted("missing")

    bad_payload = json.loads(document.data_ground.data)
    bad_payload["observations"]["s0"]["weight"] = True
    raw = json.dumps(bad_payload, separators=(",", ":")).encode("utf-8")
    bad_document = FiniteGroundDocument.from_data_ground(
        DataGround.from_bytes(raw, source_id="bad-weight", revision="1")
    )
    with pytest.raises(FiniteGroundRefused, match="exact rational"):
        bad_document.refine_weighted("weight")
