"""Plan minimum-cost shared polynomial transition acquisitions from trace ambiguity."""

import json

from structural_vision import DataGround, PolynomialTraceGroundDocument

payload = {
    "schema": "structural-vision.polynomial-trace-ground.v1",
    "ground_id": "binary-shear-underobserved",
    "revision": "1",
    "prime": 2,
    "state_dimension": 2,
    "max_total_degree": 1,
    "action_names": ["step"],
    "samples": [
        {"action": "step", "state": [0, 0], "next_state": [0, 0]}
    ],
}
raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
source = DataGround.from_bytes(
    raw,
    source_id="shared-polynomial-acquisition-example",
    revision="capture-1",
)
document = PolynomialTraceGroundDocument.from_data_ground(source)
identified = document.identify()
plan = identified.plan_acquisitions(document, default_cost=1)

if plan is None:
    raise RuntimeError("no rank-complete candidate acquisition set was found")

print("Identification status:", identified.status.value)
print("Candidate acquisitions:", len(plan.selection.options))
print("Selected action/state pairs:")
for option in plan.selected_acquisitions:
    print(f"  {option.action} at {option.state}: cost {option.cost}")
print("Total declared cost:", plan.total_cost)
print("Action rank evidence:")
for rank in plan.selection.selected_evaluation.action_ranks:
    print(rank.to_dict())
print("Receipt valid:", plan.receipt.verify())
print("Source replay valid:", plan.verify(document))
print("Acquisition executed:", plan.receipt.metadata["actual_acquisition_performed"])
