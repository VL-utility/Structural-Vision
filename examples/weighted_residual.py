"""Demonstrate exact weighted residual geometry on a finite Ground."""

import json
from fractions import Fraction

from structural_vision import DataGround, FiniteGroundDocument


payload = {
    "schema": "structural-vision.finite-transition-system.v1",
    "ground_id": "weighted-cycle",
    "revision": "1",
    "states": ["A", "B", "C"],
    "actions": ["shift"],
    "transitions": {
        "A": {"shift": "B"},
        "B": {"shift": "C"},
        "C": {"shift": "A"},
    },
    "observations": {
        "A": {"weight": 1, "tag": "opaque"},
        "B": {"weight": 0, "tag": "opaque"},
        "C": {"weight": -1, "tag": "opaque"},
    },
}
raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")

ground = FiniteGroundDocument.from_data_ground(
    DataGround.from_bytes(
        raw,
        source_id="example:weighted-cycle",
        revision="snapshot-1",
    )
)
result = ground.observe_weighted("weight")

print("Source states:", result.realization.source_state_count)
print("Moore future classes:", result.moore_state_count)
print("Exact rational Hankel rank:", result.hankel_rank)
print("Dimension saved:", result.realization.linear_dimension_gap)
print("Receipt verified:", result.verify(ground))

for state in ground.states:
    print(state, "->", result.realization.predict(state, ("shift", "shift")))
    assert result.realization.predict(state, ("shift", "shift")) == {
        "A": Fraction(-1),
        "B": Fraction(1),
        "C": Fraction(0),
    }[state]
