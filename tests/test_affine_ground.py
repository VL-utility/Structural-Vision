import json
from dataclasses import replace
from fractions import Fraction

import pytest

from structural_vision.affine_ground import (
    AFFINE_GROUND_SCHEMA,
    AffineGroundDocument,
    AffineGroundRefused,
)
from structural_vision.contracts import ResourceVector
from structural_vision.data_ground import DataGround


def affine_document(
    *,
    prime=5,
    dimension=2,
    observation=((1, 0),),
    actions=(
        {
            "name": "step",
            "matrix": [[2, 0], [0, 3]],
            "bias": [4, 2],
        },
    ),
    source_id="affine-fixture",
):
    payload = {
        "schema": AFFINE_GROUND_SCHEMA,
        "ground_id": "affine-observer-ground",
        "revision": "1",
        "prime": prime,
        "state_dimension": dimension,
        "observation": [list(row) for row in observation],
        "actions": list(actions),
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return AffineGroundDocument.from_data_ground(
        DataGround.from_bytes(raw, source_id=source_id, revision="snapshot-1")
    )


def test_affine_ground_binds_exact_quotient_and_source_receipt():
    document = affine_document()
    result = document.observe_affine()

    assert result.observable_dimension == 1
    assert result.dimension_reduction == 1
    assert result.quotient.basis == ((1, 0),)
    assert result.quotient.quotient_actions == (((2,),),)
    assert result.quotient.quotient_biases == ((4,),)
    assert result.receipt.status.value == "exact"
    assert result.receipt.verify()
    assert result.verify(document)
    assert result.receipt.source.digest == document.data_ground.source.digest
    assert result.receipt.ground.digest == document.ground.ref.digest
    assert result.intention.action_alphabet == ("step",)


def test_source_and_reduced_affine_trajectories_commute():
    document = affine_document()
    result = document.observe_affine()
    original = (2, 4)
    reduced = result.quotient.project_state(original)

    for action_name in ("step",) * 20:
        original = result.quotient.advance_source(action_name, original)
        reduced = result.quotient.advance(action_name, reduced)
        assert reduced == result.quotient.project_state(original)
        assert result.quotient.decode_observation(reduced) == (
            original[0],
        )


def test_source_bound_affine_ground_detects_hidden_state_coupling():
    document = affine_document(
        observation=((1, 0),),
        actions=(
            {
                "name": "mix",
                "matrix": [[1, 1], [0, 1]],
                "bias": [3, 4],
            },
        ),
    )
    result = document.observe_affine()

    assert result.observable_dimension == 2
    assert result.quotient.basis == ((1, 0), (0, 1))
    assert result.verify(document)


def test_source_ground_allows_zero_dimensional_observation_quotient():
    document = affine_document(
        observation=((0, 0),),
        actions=(
            {
                "name": "translate",
                "matrix": [[1, 0], [0, 1]],
                "bias": [4, 2],
            },
        ),
    )
    result = document.observe_affine()

    assert result.observable_dimension == 0
    assert result.quotient.advance("translate", ()) == ()
    assert result.verify(document)


def test_affine_ground_exact_rational_json_scalars_are_reduced_mod_prime():
    document = affine_document(
        observation=((0.5, 0),),
        actions=(
            {
                "name": "translate",
                "matrix": [[1, 0], [0, 1]],
                "bias": ["3/2", 0],
            },
        ),
    )
    result = document.observe_affine()

    assert result.quotient.observation_matrix == ((3, 0),)
    assert result.quotient.quotient_biases == ((4,),)
    assert result.verify(document)


def test_affine_ground_intention_and_source_payload_cannot_be_substituted():
    document = affine_document()
    result = document.observe_affine()

    forged_intention = replace(result.intention, action_alphabet=("other",))
    forged = replace(result, intention=forged_intention)
    assert not forged.verify(document)

    altered = dict(result.result_payload)
    altered["dimension_reduction"] = 99
    forged_payload = replace(result, result_payload=altered)
    assert not forged_payload.verify(document)


def test_affine_ground_rejects_an_incompatible_intention_and_too_small_budget():
    document = affine_document()
    result = document.observe_affine()
    forged_intention = replace(
        result.intention,
        coordinate_domain="GF(5)^2",
    )
    with pytest.raises(AffineGroundRefused, match="does not match"):
        document.observe_affine(intention=forged_intention)

    with pytest.raises(AffineGroundRefused, match="byte-read budget"):
        document.observe_affine(budget=ResourceVector(bytes_read=1))


def test_affine_ground_requires_an_exact_schema_and_valid_prime():
    bad = {
        "schema": AFFINE_GROUND_SCHEMA,
        "ground_id": "invalid-prime",
        "revision": "1",
        "prime": 9,
        "state_dimension": 1,
        "observation": [[1]],
        "actions": [],
    }
    raw = json.dumps(bad, separators=(",", ":")).encode("utf-8")
    with pytest.raises(AffineGroundRefused, match="prime"):
        AffineGroundDocument.from_data_ground(
            DataGround.from_bytes(raw, source_id="bad-prime", revision="1")
        )

    missing = dict(bad)
    missing["prime"] = 5
    missing["extra"] = "not admitted"
    raw = json.dumps(missing, separators=(",", ":")).encode("utf-8")
    with pytest.raises(AffineGroundRefused, match="exactly"):
        AffineGroundDocument.from_data_ground(
            DataGround.from_bytes(raw, source_id="bad-schema", revision="1")
        )


def test_affine_ground_refuses_inexact_binary_floats_and_malformed_actions():
    noninvertible_rational = {
        "schema": AFFINE_GROUND_SCHEMA,
        "ground_id": "noninvertible-rational",
        "revision": "1",
        "prime": 5,
        "state_dimension": 1,
        "observation": [[0.2]],
        "actions": [],
    }
    raw = json.dumps(noninvertible_rational).encode("utf-8")
    with pytest.raises(AffineGroundRefused, match="not invertible"):
        AffineGroundDocument.from_data_ground(DataGround.from_bytes(raw))

    with pytest.raises(AffineGroundRefused, match="exactly name"):
        affine_document(
            actions=(
                {"name": "missing-bias", "matrix": [[1, 0], [0, 1]]},
            )
        )


def test_affine_ground_has_stable_ground_and_quotient_identities():
    one = affine_document(source_id="same-affine-source")
    two = affine_document(source_id="same-affine-source")
    different = affine_document(
        source_id="same-affine-source",
        actions=(
            {
                "name": "step",
                "matrix": [[2, 1], [0, 3]],
                "bias": [4, 2],
            },
        ),
    )

    first_result = one.observe_affine()
    second_result = two.observe_affine()
    different_result = different.observe_affine()

    assert first_result.ground.digest == second_result.ground.digest
    assert first_result.receipt.output_digest == second_result.receipt.output_digest
    assert first_result.ground.digest != different_result.ground.digest
    assert first_result.receipt.output_digest != different_result.receipt.output_digest
