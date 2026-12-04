"""Identify a polynomial action from traces and reduce its unique candidate."""

import json
from pathlib import Path

from structural_vision import DataGround, PolynomialTraceGroundDocument

payload = {
    "schema": "structural-vision.polynomial-trace-ground.v1",
    "ground_id": "binary-shear-example",
    "revision": "1",
    "prime": 2,
    "state_dimension": 2,
    "max_total_degree": 1,
    "action_names": ["step"],
    "samples": [
        {"action": "step", "state": [0, 0], "next_state": [0, 0]},
        {"action": "step", "state": [1, 0], "next_state": [1, 1]},
        {"action": "step", "state": [0, 1], "next_state": [1, 0]},
    ],
}

raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
source = DataGround.from_bytes(
    raw,
    source_id="binary-shear-trace-capture",
    revision="capture-1",
)
document = PolynomialTraceGroundDocument.from_data_ground(source)
identified = document.identify()

print("status:", identified.status.value)
print("unique within declared class:", identified.unique)
print("monomials:", identified.identification.monomials)
print("receipt valid:", identified.receipt.verify())
print("source replay valid:", identified.verify(document))

if identified.unique:
    candidate = identified.build_candidate_ground(document)
    observer = identified.observe_candidate(document)
    print("candidate Ground:", candidate.ground.ref.digest)
    print("observer feature dimension:", observer.feature_dimension)
    print("observer receipt valid:", observer.receipt.verify())
else:
    print("individual alternatives:")
    for query in identified.distinguishing_queries:
        print("distinguish:", query.to_dict())
    print("rank-complete recovery plan:")
    for query in identified.recovery_queries:
        print("acquire transition:", query.to_dict())
