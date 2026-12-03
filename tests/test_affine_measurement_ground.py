import json
from dataclasses import replace
from fractions import Fraction

import pytest

from structural_vision.affine_ground import (
    AFFINE_GROUND_SCHEMA,
    AffineGroundDocument,
    AffineGroundRefused,
)
from structural_vision.affine_measurement import AffineSensorOption
from structural_vision.contracts import ResourceVector
from structural_vision.data_ground import DataGround


def measurement_document():
    payload = {
        "schema": AFFINE_GROUND_SCHEMA,
        "ground_id": "sensor-planning-shear",
        "revision": "1",
        "prime": 5,
        "state_dimension": 3,
        "observation": [[1, 0, 0]],
        "actions": [
            {
                "name": "shear-y",
                "matrix": [
                    [1, 0, 0],
                    [0, 1, 1],
                    [0, 0, 1],
                ],
                "bias": [0, 0, 0],
            }
        ],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return AffineGroundDocument.from_data_ground(
        DataGround.from_bytes(
            raw,
            source_id="sensor-planning-fixture",
            revision="snapshot-1",
        )
    )


def sensor_options():
    return (
        AffineSensorOption("z-cheap", ((0, 0, 1),), 1),
        AffineSensorOption("y-medium", ((0, 1, 0),), 3),
        AffineSensorOption("hybrid", ((0, 1, 1),), 2),
        AffineSensorOption(
            "both-expensive",
            ((0, 1, 0), (0, 0, 1)),
            5,
        ),
    )


def test_source_bound_sensor_plan_is_exact_optimal_and_receipted():
    document = measurement_document()
    result = document.plan_affine_sensors(
        sensor_options(),
        required_observation=(
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
        ),
    )

    assert result is not None
    assert result.selected_names == ("hybrid",)
    assert result.total_cost == Fraction(2)
    assert result.selection.quotient.observable_dimension == 3
    assert result.receipt.status.value == "exact"
    assert result.receipt.verify()
    assert result.verify(document)
    assert result.selection.searched_subsets == 16
    assert result.receipt.evidence_scope.endswith("target-observation-preserved")


def test_sensor_plan_uses_future_closure_not_initial_sensor_rank():
    document = measurement_document()
    hybrid_only = document.plan_affine_sensors(
        (AffineSensorOption("hybrid", ((0, 1, 1),), 2),),
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )
    z_only = document.plan_affine_sensors(
        (AffineSensorOption("z-cheap", ((0, 0, 1),), 1),),
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )

    assert hybrid_only is not None
    assert hybrid_only.selected_names == ("hybrid",)
    assert hybrid_only.selection.quotient.observable_dimension == 3
    assert z_only is None


def test_sensor_plan_respects_acquisition_cost_ceiling():
    document = measurement_document()
    result = document.plan_affine_sensors(
        sensor_options(),
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        max_cost=1,
    )
    assert result is None


def test_sensor_plan_tie_break_is_part_of_intention_and_receipt():
    payload = {
        "schema": AFFINE_GROUND_SCHEMA,
        "ground_id": "sensor-planning-identity",
        "revision": "1",
        "prime": 5,
        "state_dimension": 3,
        "observation": [[1, 0, 0]],
        "actions": [
            {
                "name": "identity",
                "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "bias": [0, 0, 0],
            }
        ],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    document = AffineGroundDocument.from_data_ground(
        DataGround.from_bytes(raw, source_id="sensor-tie", revision="1")
    )
    options = (
        AffineSensorOption("b-y", ((0, 1, 0),), 1),
        AffineSensorOption("a-y", ((0, 1, 0),), 1),
        AffineSensorOption("z", ((0, 0, 1),), 1),
    )
    result = document.plan_affine_sensors(
        options,
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )

    assert result is not None
    assert result.selected_names == ("a-y", "z")
    assert result.total_cost == 2
    assert result.verify(document)


def test_sensor_plan_intention_source_or_trace_tampering_is_rejected():
    document = measurement_document()
    result = document.plan_affine_sensors(
        sensor_options(),
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )
    assert result is not None

    forged_intention = replace(
        result.intention,
        action_alphabet=("different-action",),
    )
    assert not replace(result, intention=forged_intention).verify(document)

    forged_payload = dict(result.result_payload)
    forged_payload["total_declared_sensor_cost"] = "0/1"
    assert not replace(result, result_payload=forged_payload).verify(document)


def test_sensor_plan_enforces_the_execution_budget():
    document = measurement_document()
    with pytest.raises(AffineGroundRefused, match="byte-read budget"):
        document.plan_affine_sensors(
            sensor_options(),
            required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            budget=ResourceVector(bytes_read=1),
        )


def test_sensor_plan_binds_candidate_set_not_only_selected_sensor():
    document = measurement_document()
    first = document.plan_affine_sensors(
        (AffineSensorOption("hybrid", ((0, 1, 1),), 2),),
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )
    second = document.plan_affine_sensors(
        (
            AffineSensorOption("hybrid", ((0, 1, 1),), 2),
            AffineSensorOption("more", ((0, 1, 0),), 20),
        ),
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )
    assert first is not None and second is not None
    assert first.selected_names == second.selected_names == ("hybrid",)
    assert first.intention.digest != second.intention.digest
    assert first.receipt.output_digest != second.receipt.output_digest
