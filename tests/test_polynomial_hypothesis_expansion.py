import json
from dataclasses import replace

import pytest

from structural_vision.data_ground import DataGround
from structural_vision.polynomial_hypothesis_expansion import (
    PolynomialHypothesisExpansionEngine,
    PolynomialHypothesisExpansionRefused,
)
from structural_vision.polynomial_trace_ground import (
    POLYNOMIAL_TRACE_GROUND_SCHEMA,
    PolynomialTraceGroundDocument,
)


def make_document(*, degree=1, source_id="degree-expansion-fixture"):
    payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "degree-expansion-fixture",
        "revision": "1",
        "prime": 2,
        "state_dimension": 2,
        "max_total_degree": degree,
        "action_names": ["identity"],
        "samples": [
            {"action": "identity", "state": [0, 0], "next_state": [0, 0]},
            {"action": "identity", "state": [1, 0], "next_state": [1, 0]},
            {"action": "identity", "state": [0, 1], "next_state": [0, 1]},
        ],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode()
    source = DataGround.from_bytes(raw, source_id=source_id, revision="capture-1")
    return PolynomialTraceGroundDocument.from_data_ground(source)


def test_degree_expansion_finds_new_kernel_quotient_direction_and_probe():
    document = make_document()
    base = document.identify()
    assert base.unique

    expansion = PolynomialHypothesisExpansionEngine().analyze(document, base)
    assert expansion.verify(document)
    assert expansion.receipt.verify()
    assert expansion.expanded_document.max_total_degree == 2
    assert expansion.expanded_document.ground.digest != document.ground.digest
    assert expansion.expansion_report.newly_admitted_monomials == ((1, 1),)
    assert expansion.added_nullity == 1

    action = expansion.expansion_report.action_expansions[0]
    assert action.base_nullity == 0
    assert action.expanded_nullity == 1
    assert len(action.directions) == 1
    direction = action.directions[0]
    assert direction.polynomial.evaluate((1, 1)) != 0
    assert direction.distinguishing_state == (1, 1)
    assert direction.response_value == 1
    assert direction.base_candidate_values == (1, 1)
    assert direction.coordinate_alternatives == ((0, 1), (1, 0))

    # Each new direction vanishes on every admitted trace input, so it is an
    # alternative law inside the expanded model class, but outside the base.
    for sample in document.samples:
        assert direction.polynomial.evaluate(sample.state) == 0
    assert expansion.insight_ground_result.complete
    assert expansion.receipt.status.value == "indeterminate"
    assert expansion.insight_ground_result.receipt.source.digest == document.data_ground.source.digest


def test_expansion_can_bind_a_restricted_insight_set_and_report_remaining_modes():
    document = make_document()
    base = document.identify()
    from structural_vision.polynomial_acquisition import PolynomialAcquisitionOption

    expansion = PolynomialHypothesisExpansionEngine().analyze(
        document,
        base,
        (PolynomialAcquisitionOption("origin", "identity", (0, 0), 1),),
    )
    assert expansion.verify(document)
    assert not expansion.insight_ground_result.complete
    assert expansion.insight_ground_result.insight_report.residual_modes
    assert expansion.insight_ground_result.receipt.verify()


def test_expansion_report_and_nested_receipts_reject_tampering():
    document = make_document()
    base = document.identify()
    expansion = PolynomialHypothesisExpansionEngine().analyze(document, base)

    action = expansion.expansion_report.action_expansions[0]
    direction = action.directions[0]
    forged_direction = replace(direction, response_value=0)
    forged_action = replace(action, directions=(forged_direction,))
    forged_report = replace(
        expansion.expansion_report,
        action_expansions=(forged_action,),
    )
    assert not replace(expansion, expansion_report=forged_report).verify(document)

    payload = dict(expansion.result_payload)
    payload["actual_acquisition_performed"] = True
    assert not replace(expansion, result_payload=payload).verify(document)


def test_expansion_refuses_when_already_at_maximum_reduced_degree():
    document = make_document(degree=2)
    base = document.identify()
    with pytest.raises(PolynomialHypothesisExpansionRefused, match="maximum reduced"):
        PolynomialHypothesisExpansionEngine().analyze(document, base)
