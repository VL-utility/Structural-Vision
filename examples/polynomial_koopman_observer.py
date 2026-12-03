"""Demonstrate exact nonlinear Koopman observer closure over GF(2)."""

import json

from structural_vision import (
    POLYNOMIAL_GROUND_SCHEMA,
    DataGround,
    PolynomialGroundDocument,
)

payload = {
    "schema": POLYNOMIAL_GROUND_SCHEMA,
    "ground_id": "nonlinear-koopman-shear",
    "revision": "1",
    "prime": 2,
    "state_dimension": 2,
    "observations": [
        {"name": "y", "polynomial": [[1, [0, 1]]]}
    ],
    "actions": [
        {
            "name": "nonlinear-shear",
            "coordinates": [
                [[1, [1, 0]]],
                [[1, [1, 1]]],
            ],
        }
    ],
}
raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
document = PolynomialGroundDocument.from_data_ground(
    DataGround.from_bytes(
        raw,
        source_id="example:nonlinear-koopman-shear",
        revision="snapshot-1",
    )
)
result = document.observe_polynomial(("y",))

print("Prime field:", result.quotient.prime)
print("Source carrier:", f"GF({document.prime})^{document.state_dimension}")
print("Source states:", result.source_state_count)
print("Exact Koopman feature rank:", result.feature_dimension)
print("Basis polynomials:")
for polynomial in result.quotient.basis:
    print(" ", polynomial.to_records())
print("Action matrix:", result.quotient.action_matrices[0])
print("Observation decoder:", result.quotient.observation_decoder)
print("Construction work units:", result.quotient.work_units)
print("Independent verification work units:", result.verification_work_units)
print("Receipt verified:", result.receipt.verify())
print("Source replay verified:", result.verify(document))

for state in ((0, 0), (0, 1), (1, 0), (1, 1)):
    print(
        state,
        "features=", result.quotient.project_state(state),
        "initial y=", result.quotient.predict(state),
        "after one action=", result.quotient.predict(
            state, ("nonlinear-shear",)
        ),
    )

assert result.feature_dimension == 2
assert result.quotient.predict((1, 1), ("nonlinear-shear",) * 20) == (1,)
assert result.verify(document)
