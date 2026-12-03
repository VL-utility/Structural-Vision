import json
from dataclasses import replace

import pytest

from structural_vision.data_ground import DataGround
from structural_vision.finite_observer import (
    FINITE_GROUND_SCHEMA,
    FiniteGroundDocument,
    FiniteGroundRefused,
)


def delayed_finite_ground():
    states = ["s0", "s1", "m0", "m1", "x", "y"]
    payload = {
        "schema": FINITE_GROUND_SCHEMA,
        "ground_id": "delayed-observation",
        "revision": "1",
        "states": states,
        "actions": ["advance"],
        "transitions": {
            "s0": {"advance": "m0"},
            "s1": {"advance": "m1"},
            "m0": {"advance": "x"},
            "m1": {"advance": "y"},
            "x": {"advance": "x"},
            "y": {"advance": "y"},
        },
        "observations": {
            "s0": {"signal": "same"},
            "s1": {"signal": "same"},
            "m0": {"signal": "same"},
            "m1": {"signal": "same"},
            "x": {"signal": "left"},
            "y": {"signal": "right"},
        },
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return FiniteGroundDocument.from_data_ground(
        DataGround.from_bytes(raw, source_id="finite-horizon-fixture", revision="r1")
    )


def test_finite_ground_accepts_a_bounded_observer_intention_and_receipt():
    document = delayed_finite_ground()
    result = document.observe(("signal",), horizon=1)

    assert result.intention.horizon == 1
    assert result.intention.observation["equivalence"] == "action-words-up-to-horizon"
    assert result.quotient.block_of["s0"] == result.quotient.block_of["s1"]
    assert result.receipt.status.value == "bounded"
    assert "action-word-length-at-most=1" in result.receipt.evidence_scope
    assert result.quotient.verify(result.system)
    assert result.receipt.verify()

    replayed = document.observe(("signal",), intention=result.intention)
    assert replayed.intention.digest == result.intention.digest
    assert replayed.receipt.output_digest == result.receipt.output_digest


def test_finite_ground_bounded_partition_expands_at_the_required_depth():
    document = delayed_finite_ground()
    horizon_one = document.observe(("signal",), horizon=1)
    horizon_two = document.observe(("signal",), horizon=2)

    assert horizon_one.quotient.block_of["s0"] == horizon_one.quotient.block_of["s1"]
    assert horizon_two.quotient.block_of["s0"] != horizon_two.quotient.block_of["s1"]
    assert horizon_two.quotient.distinguishing_word(
        horizon_two.system, "s0", "s1"
    ) == ("advance", "advance")
    assert horizon_one.intention.digest != horizon_two.intention.digest
    assert horizon_one.receipt.status.value == "bounded"
    assert horizon_two.receipt.status.value == "bounded"


def test_all_future_and_bounded_observers_keep_distinct_evidence_status():
    document = delayed_finite_ground()
    all_future = document.observe(("signal",))
    bounded = document.observe(("signal",), horizon=2)

    assert all_future.receipt.status.value == "exact"
    assert all_future.intention.horizon is None
    assert all_future.receipt.evidence_scope == (
        "complete-finite-total-deterministic-system"
    )
    assert bounded.receipt.status.value == "bounded"
    assert bounded.intention.horizon == 2
    assert bounded.receipt.evidence_scope != all_future.receipt.evidence_scope
    assert bounded.receipt.output_digest != all_future.receipt.output_digest


def test_supplied_bounded_intention_cannot_be_reinterpreted_at_another_horizon():
    document = delayed_finite_ground()
    result = document.observe(("signal",), horizon=1)

    with pytest.raises(FiniteGroundRefused, match="differs"):
        document.observe(("signal",), intention=result.intention, horizon=2)

    forged = replace(result.intention, horizon=2)
    with pytest.raises(FiniteGroundRefused, match="does not match"):
        document.observe(("signal",), intention=forged)


@pytest.mark.parametrize("horizon", [-1, True, 1.5, "2"])
def test_finite_ground_rejects_invalid_horizons(horizon):
    with pytest.raises(FiniteGroundRefused, match="horizon"):
        delayed_finite_ground().observe(("signal",), horizon=horizon)
