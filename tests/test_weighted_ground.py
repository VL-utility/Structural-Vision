import json
from dataclasses import replace
from fractions import Fraction

import pytest

from structural_vision.contracts import ObserverIntention
from structural_vision.data_ground import DataGround
from structural_vision.finite_observer import FINITE_GROUND_SCHEMA, FiniteGroundDocument, FiniteGroundRefused
from structural_vision.weighted_ground import observe_weighted_field


def weighted_document(weights):
    states = ("A", "B", "C")
    payload = {
        "schema": FINITE_GROUND_SCHEMA,
        "ground_id": "weighted-three-cycle",
        "revision": "1",
        "states": list(states),
        "actions": ["shift"],
        "transitions": {
            "A": {"shift": "B"},
            "B": {"shift": "C"},
            "C": {"shift": "A"},
        },
        "observations": {
            state: {"weight": value, "tag": "opaque"}
            for state, value in zip(states, weights)
        },
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return FiniteGroundDocument.from_data_ground(
        DataGround.from_bytes(raw, source_id="weighted-ground-fixture", revision="r1")
    )


def test_weighted_ground_binds_exact_realization_and_receipt():
    document = weighted_document((1, 0, -1))
    result = document.observe_weighted("weight")

    assert result.hankel_rank == 2
    assert result.moore_state_count == 3
    assert result.receipt.status.value == "exact"
    assert result.receipt.verify()
    assert result.verify(document)
    assert result.receipt.source.digest == document.data_ground.source.digest
    assert result.intention.ground.digest == document.ground.ref.digest
    assert result.intention.projection == ("weight",)
    assert result.receipt.evidence_scope.endswith("all-finite-action-words")


def test_weighted_ground_replays_predictions_and_exact_fraction_outputs():
    document = weighted_document(("1/2", "2/3", "-3/2"))
    result = observe_weighted_field(document, "weight")

    expected = {
        "A": Fraction(1, 2),
        "B": Fraction(2, 3),
        "C": Fraction(-3, 2),
    }
    for state in document.states:
        assert result.realization.predict(state) == expected[state]
        assert result.realization.verify(result.system, expected)
    assert result.verify(document)


def test_weighted_ground_preserves_the_zero_rank_case():
    document = weighted_document((0, 0, 0))
    result = observe_weighted_field(document, "weight")

    assert result.hankel_rank == 0
    assert result.moore_state_count == 1
    assert result.realization.predict("A", ("shift",) * 12) == 0
    assert result.verify(document)


def test_weighted_ground_distinguishes_linear_rank_from_moore_state_count():
    document = weighted_document((1, 0, -1))
    result = observe_weighted_field(document, "weight")

    assert result.realization.linear_dimension_gap == 1
    assert result.realization.strict_linear_reduction
    assert len(set(result.realization.residual_coordinates(s) for s in document.states)) == 3


def test_weighted_ground_refuses_non_scalar_or_inexact_values():
    document = weighted_document((True, 0, -1))
    with pytest.raises(FiniteGroundRefused, match="exact rational scalar"):
        observe_weighted_field(document, "weight")


def test_weighted_ground_refuses_unknown_field_and_incompatible_intention():
    document = weighted_document((1, 0, -1))
    with pytest.raises(FiniteGroundRefused, match="declared"):
        observe_weighted_field(document, "missing")

    result = observe_weighted_field(document, "weight")
    forged = replace(result.intention, horizon=2)
    with pytest.raises(FiniteGroundRefused, match="does not match"):
        observe_weighted_field(document, "weight", intention=forged)


def test_weighted_ground_rejects_forged_output_payload():
    document = weighted_document((1, 0, -1))
    result = observe_weighted_field(document, "weight")
    altered = dict(result.result_payload)
    altered["hankel_rank"] = 99
    forged = replace(result, result_payload=altered)

    assert not forged.verify(document)
