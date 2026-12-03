"""Demonstrate Ground-guided exact rational Hankel refinement."""

import json
from fractions import Fraction

from structural_vision import DataGround, FiniteGroundDocument, GroundGuidedStatus


payload = {
    "schema": "structural-vision.finite-transition-system.v1",
    "ground_id": "four-state-weighted-cycle",
    "revision": "1",
    "states": ["s0", "s1", "s2", "s3"],
    "actions": ["advance"],
    "transitions": {
        "s0": {"advance": "s1"},
        "s1": {"advance": "s2"},
        "s2": {"advance": "s3"},
        "s3": {"advance": "s0"},
    },
    "observations": {
        "s0": {"weight": 1},
        "s1": {"weight": 2},
        "s2": {"weight": 3},
        "s3": {"weight": 4},
    },
}
raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")

document = FiniteGroundDocument.from_data_ground(
    DataGround.from_bytes(
        raw,
        source_id="example:four-state-weighted-cycle",
        revision="snapshot-1",
    )
)

result = document.refine_weighted(
    "weight",
    initial_state="s0",
    max_refinements=12,
)

print("Status:", result.status.value)
print("Refinements:", result.refinements_used)
print("Candidate dimension:", result.model.dimension)
print("Candidate closure verified:", result.model.closure_verified)
print("All-word receipt verified:", result.receipt.verify())
print("Source replay verified:", result.verify(document))
if result.last_counterexample is not None:
    print("Final counterexample:", result.last_counterexample)
    print("Ground output:", result.refinement.last_ground_output)
    print("Candidate output:", result.refinement.last_candidate_output)

assert result.status is GroundGuidedStatus.CERTIFIED
assert result.receipt.verify()
assert result.verify(document)

for length in range(20):
    expected = Fraction(payload["observations"][f"s{length % 4}"]["weight"])
    assert result.model.predict(("advance",) * length) == expected
