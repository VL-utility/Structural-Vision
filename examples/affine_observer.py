"""Demonstrate an exact affine observable quotient over GF(5)."""

import json

from structural_vision import AffineGroundDocument, DataGround


payload = {
    "schema": "structural-vision.affine-ground.v1",
    "ground_id": "observable-affine-plane",
    "revision": "1",
    "prime": 5,
    "state_dimension": 2,
    "observation": [[1, 0]],
    "actions": [
        {
            "name": "step",
            "matrix": [[2, 0], [0, 3]],
            "bias": [4, 2],
        }
    ],
}
raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")

ground = AffineGroundDocument.from_data_ground(
    DataGround.from_bytes(
        raw,
        source_id="example:affine-observer",
        revision="snapshot-1",
    )
)
result = ground.observe_affine()

print("Prime:", result.quotient.prime)
print("Source dimension:", result.quotient.state_dimension)
print("Observable dimension:", result.observable_dimension)
print("Basis:", result.quotient.basis)
print("Quotient action:", result.quotient.quotient_actions)
print("Projected action bias:", result.quotient.quotient_biases)
print("Receipt verified:", result.receipt.verify())
print("Source replay verified:", result.verify(ground))

source_state = (2, 4)
quotient_state = result.quotient.project_state(source_state)
source_next = result.quotient.advance_source("step", source_state)
quotient_next = result.quotient.advance("step", quotient_state)

print("Original next state:", source_next)
print("Reduced next state:", quotient_next)
print("Projected original next state:", result.quotient.project_state(source_next))

assert quotient_next == result.quotient.project_state(source_next)
assert quotient_next == (3,)
assert result.verify(ground)
