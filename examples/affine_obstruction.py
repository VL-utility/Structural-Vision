"""Demonstrate exact affine observation obstruction and sensor constraints."""

import json

from structural_vision import (
    AFFINE_GROUND_SCHEMA,
    AffineGroundDocument,
    DataGround,
)


payload = {
    "schema": AFFINE_GROUND_SCHEMA,
    "ground_id": "partially-observed-affine-plane",
    "revision": "1",
    "prime": 5,
    "state_dimension": 2,
    "observation": [[1, 0]],
    "actions": [
        {
            "name": "identity",
            "matrix": [[1, 0], [0, 1]],
            "bias": [2, 3],
        }
    ],
}
raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
document = AffineGroundDocument.from_data_ground(
    DataGround.from_bytes(
        raw,
        source_id="example:affine-obstruction",
        revision="snapshot-1",
    )
)

diagnosis = document.diagnose_affine_observations(
    required_observation=((0, 1),)
)

assert diagnosis.verify(document)
assert len(diagnosis.obstructions) == 1
obstruction = diagnosis.obstructions[0]
constraint = obstruction.acquisition_constraint

print("Target row:", obstruction.target_row)
print("Invisible state difference:", obstruction.invisible_direction)
print("Target pairing:", obstruction.target_pairing)
print("Existing observer annihilates direction:", constraint.verify(diagnosis.quotient))
print(
    "A sensor that measures the hidden coordinate satisfies the constraint:",
    constraint.satisfied_by_sensor_rows(((0, 1),)),
)
print(
    "A sensor that repeats the existing coordinate satisfies the constraint:",
    constraint.satisfied_by_sensor_rows(((1, 0),)),
)
print("Source-bound diagnosis receipt:", diagnosis.receipt.verify())

assert constraint.satisfied_by_sensor_rows(((0, 1),))
assert not constraint.satisfied_by_sensor_rows(((1, 0),))
assert diagnosis.receipt.verify()
