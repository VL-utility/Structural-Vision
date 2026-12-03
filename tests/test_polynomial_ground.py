import json
from dataclasses import replace

import pytest

from structural_vision.contracts import ResourceVector
from structural_vision.data_ground import DataGround
from structural_vision.polynomial_ground import (
    POLYNOMIAL_GROUND_SCHEMA,
    PolynomialGroundDocument,
    PolynomialGroundRefused,
)
from structural_vision.polynomial_observer import PolynomialObserverLimits


def polynomial_document(
    *,
    prime=2,
    dimension=2,
    observations=None,
    actions=None,
    source_id="polynomial-ground-fixture",
):
    if observations is None:
        observations = [
            {"name": "y", "polynomial": [[1, [0, 1]]]},
        ]
    if actions is None:
        actions = [
            {
                "name": "nonlinear-shear",
                "coordinates": [
                    [[1, [1, 0]]],
                    [[1, [1, 1]]],
                ],
            }
        ]
    payload = {
        "schema": POLYNOMIAL_GROUND_SCHEMA,
        "ground_id": "polynomial-koopman-fixture",
        "revision": "1",
        "prime": prime,
        "state_dimension": dimension,
        "observations": observations,
        "actions": actions,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return PolynomialGroundDocument.from_data_ground(
        DataGround.from_bytes(
            raw,
            source_id=source_id,
            revision="snapshot-1",
        )
    )


def test_source_bound_nonlinear_ground_forms_exact_koopman_observer_and_receipt():
    document = polynomial_document()
    result = document.observe_polynomial()

    assert result.feature_dimension == 2
    assert result.quotient.total_basis_terms == 2
    assert result.source_state_count == 4
    assert result.receipt.status.value == "exact"
    assert result.receipt.verify()
    assert result.verify(document)
    assert result.receipt.source.digest == document.data_ground.source.digest
    assert result.receipt.ground.digest == document.ground.ref.digest
    assert result.intention.action_alphabet == ("nonlinear-shear",)
    assert result.quotient.predict((1, 1), ("nonlinear-shear",) * 20) == (1,)


def test_source_bound_koopman_ground_distinguishes_feature_rank_from_moore_classes():
    document = polynomial_document()
    result = document.observe_polynomial()
    assert result.feature_dimension == 2

    # The four carrier states are only enumerated in this test oracle, not by
    # the source parser or polynomial observer.
    state_features = {
        state: result.quotient.project_state(state)
        for state in ((0, 0), (0, 1), (1, 0), (1, 1))
    }
    assert len(set(state_features.values())) == 3


def test_source_ground_supports_multiple_observations_and_projection_specific_closure():
    document = polynomial_document(
        observations=[
            {"name": "x", "polynomial": [[1, [1, 0]]]},
            {"name": "y", "polynomial": [[1, [0, 1]]]},
        ],
    )
    x_only = document.observe_polynomial(("x",))
    both = document.observe_polynomial(("x", "y"))

    assert x_only.selected_observations == ("x",)
    assert both.selected_observations == ("x", "y")
    assert both.feature_dimension >= x_only.feature_dimension
    assert x_only.intention.digest != both.intention.digest
    assert x_only.verify(document)
    assert both.verify(document)


def test_source_bound_polynomial_ground_preserves_nonbinary_prime_field_scalars():
    document = polynomial_document(
        prime=3,
        observations=[
            {
                "name": "quadratic",
                "polynomial": [["2/5", [2, 0]], [1, [0, 1]]],
            }
        ],
        actions=[
            {
                "name": "nonlinear",
                "coordinates": [
                    [[1, [1, 0]], [1, [0, 2]]],
                    [[1, [0, 1]], [2, [1, 1]]],
                ],
            }
        ],
    )
    result = document.observe_polynomial()
    assert result.receipt.status.value == "exact"
    assert result.verify(document)


def test_source_bound_polynomial_ground_tamper_replay_rejects_payload_and_contract():
    document = polynomial_document()
    result = document.observe_polynomial()

    payload = dict(result.result_payload)
    payload["feature_dimension"] = 999
    assert not replace(result, result_payload=payload).verify(document)

    intention = replace(result.intention, horizon=1)
    assert not replace(result, intention=intention).verify(document)

    receipt = replace(result.receipt, witnesses=(), receipt_digest="")
    assert not replace(result, receipt=receipt).verify(document)


def test_source_bound_polynomial_ground_enforces_compute_verification_memory_and_io_budgets():
    document = polynomial_document()
    with pytest.raises(PolynomialGroundRefused, match="compute"):
        document.observe_polynomial(
            budget=ResourceVector(
                compute_ops=0,
                verification_ops=10_000,
                memory_bytes=64 * 1024 * 1024,
                bytes_read=65_536,
            )
        )
    with pytest.raises(PolynomialGroundRefused, match="byte-read"):
        document.observe_polynomial(
            budget=ResourceVector(bytes_read=1)
        )
    with pytest.raises(PolynomialGroundRefused, match="work budget"):
        document.observe_polynomial(
            limits=PolynomialObserverLimits(max_work_units=0)
        )


def test_source_bound_polynomial_ground_refuses_unknown_projection_and_empty_selection():
    document = polynomial_document()
    with pytest.raises(PolynomialGroundRefused, match="selected observations"):
        document.observe_polynomial(())
    with pytest.raises(PolynomialGroundRefused, match="selected observations"):
        document.observe_polynomial(("missing",))
    with pytest.raises(PolynomialGroundRefused, match="selected observations"):
        document.observe_polynomial(("y", "y"))


def test_polynomial_ground_schema_is_strict_and_source_parser_refuses_invalid_polynomials():
    payload = {
        "schema": POLYNOMIAL_GROUND_SCHEMA,
        "ground_id": "bad-polynomial",
        "revision": "1",
        "prime": 4,
        "state_dimension": 1,
        "observations": [{"name": "x", "polynomial": [[1, [1]]]}],
        "actions": [],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with pytest.raises(PolynomialGroundRefused, match="invalid"):
        PolynomialGroundDocument.from_data_ground(
            DataGround.from_bytes(raw, source_id="bad-prime", revision="1")
        )

    payload["prime"] = 5
    payload["extra"] = "not admitted"
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with pytest.raises(PolynomialGroundRefused, match="exactly"):
        PolynomialGroundDocument.from_data_ground(DataGround.from_bytes(raw))

    payload.pop("extra")
    payload["observations"] = [{"name": "x", "polynomial": [[True, [1]]]}]
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with pytest.raises(PolynomialGroundRefused, match="invalid"):
        PolynomialGroundDocument.from_data_ground(DataGround.from_bytes(raw))


def test_polynomial_ground_action_and_observation_names_are_unique_and_total():
    observations = [
        {"name": "x", "polynomial": [[1, [1, 0]]]},
        {"name": "x", "polynomial": [[1, [0, 1]]]},
    ]
    with pytest.raises(PolynomialGroundRefused, match="unique"):
        polynomial_document(observations=observations)

    actions = [
        {
            "name": "step",
            "coordinates": [
                [[1, [1, 0]]],
                [[1, [0, 1]]],
            ],
        },
        {
            "name": "step",
            "coordinates": [
                [[1, [0, 1]]],
                [[1, [1, 0]]],
            ],
        },
    ]
    with pytest.raises(PolynomialGroundRefused, match="unique"):
        polynomial_document(actions=actions)

    with pytest.raises(PolynomialGroundRefused, match="exactly"):
        polynomial_document(
            actions=[
                {
                    "name": "incomplete",
                    "coordinates": [[[1, [1, 0]]]],
                }
            ]
        )
