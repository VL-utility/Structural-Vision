"""Plan a minimum-cost affine sensor set over a finite prime field."""

import json

from structural_vision import (
    AFFINE_GROUND_SCHEMA,
    AffineGroundDocument,
    AffineSensorOption,
    DataGround,
)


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
document = AffineGroundDocument.from_data_ground(
    DataGround.from_bytes(
        raw,
        source_id="example:affine-sensor-planning",
        revision="snapshot-1",
    )
)

plan = document.plan_affine_sensors(
    (
        AffineSensorOption("cheap-z", ((0, 0, 1),), 1),
        AffineSensorOption("hybrid-yz", ((0, 1, 1),), 2),
        AffineSensorOption("direct-y", ((0, 1, 0),), 3),
    ),
    required_observation=(
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
    ),
)

assert plan is not None
print("Selected sensors:", plan.selected_names)
print("Declared total cost:", plan.total_cost)
print("Subsets checked:", plan.selection.searched_subsets)
print("Observable dimension:", plan.selection.quotient.observable_dimension)
print("Optimality receipt verified:", plan.receipt.verify())
print("Source replay verified:", plan.verify(document))
assert plan.selected_names == ("hybrid-yz",)
assert plan.total_cost == 2
assert plan.verify(document)
