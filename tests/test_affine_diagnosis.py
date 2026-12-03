import json
from dataclasses import replace

import pytest

from structural_vision.affine_ground import AFFINE_GROUND_SCHEMA, AffineGroundDocument, AffineGroundRefused
from structural_vision.data_ground import DataGround


def affine_document(observation=((1, 0),), actions=None, source_id="affine-diagnosis-fixture"):
    if actions is None:
        actions = [
            {
                "name": "identity",
                "matrix": [[1, 0], [0, 1]],
                "bias": [2, 3],
            }
        ]
    payload = {
        "schema": AFFINE_GROUND_SCHEMA,
        "ground_id": "affine-diagnosis-ground",
        "revision": "1",
        "prime": 5,
        "state_dimension": 2,
        "observation": [list(row) for row in observation],
        "actions": actions,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return AffineGroundDocument.from_data_ground(
        DataGround.from_bytes(raw, source_id=source_id, revision="snapshot-1")
    )


def test_ground_diagnosis_returns_source_bound_obstruction_and_constraint():
    document = affine_document()
    result = document.diagnose_affine_observations(
        ((0, 1), (1, 0))
    )

    assert not result.required_rows_preserved
    assert len(result.obstructions) == 1
    obstruction = result.obstructions[0]
    assert obstruction.target_row_index == 0
    assert obstruction.invisible_direction == (0, 1)
    assert obstruction.verify(result.quotient)
    assert result.acquisition_constraints[0].verify(result.quotient)
    assert result.acquisition_constraints[0].satisfied_by_sensor_rows(((0, 1),))
    assert not result.acquisition_constraints[0].satisfied_by_sensor_rows(((1, 0),))
    assert result.receipt.status.value == "exact"
    assert result.receipt.verify()
    assert result.verify(document)
    assert result.receipt.source.digest == document.data_ground.source.digest
    assert result.intention.action_alphabet == document.action_names


def test_ground_diagnosis_certifies_rows_already_in_the_future_observer():
    document = affine_document()
    result = document.diagnose_affine_observations(
        ((1, 0), (2, 0), ("1/2", 0))
    )

    assert result.required_rows_preserved
    assert result.obstructions == ()
    assert result.acquisition_constraints == ()
    assert result.receipt.status.value == "exact"
    assert result.receipt.verify()
    assert result.verify(document)


def test_ground_diagnosis_uses_future_action_closure_not_only_current_sensor_rows():
    document = affine_document(
        actions=[
            {
                "name": "mix",
                "matrix": [[1, 1], [0, 1]],
                "bias": [4, 2],
            }
        ]
    )
    result = document.diagnose_affine_observations(((0, 1),))

    assert result.required_rows_preserved
    assert result.obstructions == ()
    assert result.verify(document)


def test_ground_diagnosis_tampering_with_payload_intention_or_witness_fails():
    document = affine_document()
    result = document.diagnose_affine_observations(((0, 1),))

    altered_payload = dict(result.result_payload)
    altered_payload["obstruction_count"] = 0
    assert not replace(result, result_payload=altered_payload).verify(document)

    altered_intention = replace(result.intention, horizon=1)
    assert not replace(result, intention=altered_intention).verify(document)

    altered_witness = replace(
        result.receipt,
        witnesses=(),
        receipt_digest="",
    )
    assert not replace(result, receipt=altered_witness).verify(document)


def test_ground_diagnosis_refuses_empty_or_malformed_target_and_small_budget():
    document = affine_document()
    with pytest.raises(AffineGroundRefused, match="at least one"):
        document.diagnose_affine_observations(())
    with pytest.raises(AffineGroundRefused, match="invalid"):
        document.diagnose_affine_observations(((1,),))

    from structural_vision.contracts import ResourceVector
    with pytest.raises(AffineGroundRefused, match="byte-read budget"):
        document.diagnose_affine_observations(
            ((0, 1),),
            budget=ResourceVector(bytes_read=1),
        )
