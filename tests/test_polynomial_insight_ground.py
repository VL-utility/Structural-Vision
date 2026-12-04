import json
from dataclasses import replace

import pytest

from structural_vision.contracts import EpistemicStatus
from structural_vision.data_ground import DataGround
from structural_vision.polynomial_acquisition import PolynomialAcquisitionOption
from structural_vision.polynomial_insight_engine import PolynomialInsightEngine
from structural_vision.polynomial_insight_ground import (
    PolynomialInsightGroundRefused,
    bind_polynomial_acquisition_insights,
)
from structural_vision.polynomial_trace_ground import (
    POLYNOMIAL_TRACE_GROUND_SCHEMA,
    PolynomialTraceGroundDocument,
)


def make_document(*, source_id="insight-ground-fixture"):
    payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "insight-ground-fixture",
        "revision": "1",
        "prime": 2,
        "state_dimension": 2,
        "max_total_degree": 1,
        "action_names": ["step"],
        "samples": [
            {"action": "step", "state": [0, 0], "next_state": [0, 0]},
            {"action": "step", "state": [1, 0], "next_state": [1, 0]},
        ],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode()
    source = DataGround.from_bytes(raw, source_id=source_id, revision="capture-1")
    return PolynomialTraceGroundDocument.from_data_ground(source)


def test_full_carrier_insight_is_bound_to_source_and_parent_identification():
    document = make_document()
    identification = document.identify()
    report = PolynomialInsightEngine().analyze(identification.identification)
    bound = bind_polynomial_acquisition_insights(document, identification, report)

    assert bound.verify(document)
    assert bound.receipt.verify()
    assert bound.receipt.source.digest == document.data_ground.source.digest
    assert bound.receipt.ground.digest == document.ground.ref.digest
    assert bound.receipt.status is EpistemicStatus.EXACT
    assert bound.receipt.metadata["actual_acquisition_performed"] is False
    assert bound.to_dict()["insight_report"]["selected_names"] == list(report.selected_names)


def test_partial_insight_receipt_preserves_unresolved_modes_and_indeterminate_status():
    document = make_document()
    identification = document.identify()
    options = (PolynomialAcquisitionOption("origin-only", "step", (0, 0), 1),)
    report = PolynomialInsightEngine().analyze(
        identification.identification, options
    )
    bound = bind_polynomial_acquisition_insights(document, identification, report)

    assert not bound.complete
    assert report.residual_modes
    assert bound.receipt.status is EpistemicStatus.INDETERMINATE
    assert bound.verify(document)
    assert bound.receipt.verify()
    assert bound.receipt.metadata["remaining_mode_count"] == len(report.residual_modes)


def test_insight_binding_rejects_unverified_parent_or_tampered_report():
    document = make_document()
    identification = document.identify()
    report = PolynomialInsightEngine().analyze(identification.identification)
    other_document = make_document(source_id="different-source")
    with pytest.raises(PolynomialInsightGroundRefused, match="does not verify"):
        bind_polynomial_acquisition_insights(other_document, identification, report)

    forged = replace(report, selected_names=("forged",))
    with pytest.raises(PolynomialInsightGroundRefused, match="does not replay"):
        bind_polynomial_acquisition_insights(document, identification, forged)


def test_bound_receipt_rejects_result_payload_and_source_tampering():
    document = make_document()
    identification = document.identify()
    report = PolynomialInsightEngine().analyze(identification.identification)
    bound = bind_polynomial_acquisition_insights(document, identification, report)

    payload = dict(bound.result_payload)
    payload["actual_acquisition_performed"] = True
    assert not replace(bound, result_payload=payload).verify(document)
    assert not bound.verify(make_document(source_id="another-source"))
