import json
from dataclasses import replace

from structural_vision.data_ground import DataGround
from structural_vision.polynomial_hypothesis_frontier import (
    PolynomialHypothesisFrontierEngine,
)
from structural_vision.polynomial_trace_ground import (
    POLYNOMIAL_TRACE_GROUND_SCHEMA,
    PolynomialTraceGroundDocument,
)


def make_document(*, degree=1, source_id="degree-frontier-fixture"):
    states = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "degree-frontier-fixture",
        "revision": "1",
        "prime": 2,
        "state_dimension": 3,
        "max_total_degree": degree,
        "action_names": ["identity"],
        "samples": [
            {"action": "identity", "state": list(state), "next_state": list(state)}
            for state in states
        ],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode()
    source = DataGround.from_bytes(raw, source_id=source_id, revision="capture-1")
    return PolynomialTraceGroundDocument.from_data_ground(source)


def test_frontier_traverses_every_degree_and_binds_parent_chain():
    document = make_document()
    base = document.identify()
    assert base.unique

    frontier = PolynomialHypothesisFrontierEngine().analyze(document, base)

    assert frontier.verify(document)
    assert frontier.receipt.verify()
    assert frontier.complete
    assert frontier.frontier_report.stop_reason == "maximum-reduced-degree-reached"
    assert frontier.frontier_report.base_degree == 1
    assert frontier.frontier_report.maximum_degree == 3
    assert frontier.frontier_report.terminal_degree == 3
    assert [step.expanded_degree for step in frontier.frontier_report.steps] == [2, 3]
    assert [step.added_nullity for step in frontier.frontier_report.steps] == [3, 1]
    assert frontier.added_nullity == 4
    assert frontier.terminal_nullity == 4
    assert len(frontier.expansions) == 2
    assert frontier.expansions[0].expanded_document.ground.digest == (
        frontier.expansions[1].base_document.ground.digest
    )
    assert frontier.terminal_document.data_ground.source.digest == (
        document.data_ground.source.digest
    )
    assert frontier.receipt.status.value == "indeterminate"
    assert frontier.receipt.metadata["actual_acquisition_performed"] is False
    assert all(item.receipt.verify() for item in frontier.expansions)


def test_frontier_step_limit_is_explicit_and_never_claims_full_coverage():
    document = make_document()
    base = document.identify()

    frontier = PolynomialHypothesisFrontierEngine(max_degree_steps=1).analyze(
        document, base
    )

    assert frontier.verify(document)
    assert not frontier.complete
    assert frontier.frontier_report.stop_reason == "maximum-expansion-steps-reached"
    assert frontier.frontier_report.terminal_degree == 2
    assert len(frontier.expansions) == 1
    assert frontier.receipt.status.value == "indeterminate"


def test_frontier_receipt_rejects_tampered_step_summary():
    document = make_document()
    base = document.identify()
    frontier = PolynomialHypothesisFrontierEngine().analyze(document, base)

    first = frontier.frontier_report.steps[0]
    forged_first = replace(first, added_nullity=first.added_nullity + 1)
    forged_report = replace(
        frontier.frontier_report,
        steps=(forged_first, *frontier.frontier_report.steps[1:]),
    )
    assert not replace(frontier, frontier_report=forged_report).verify(document)


def test_frontier_at_maximum_degree_can_return_without_expansion():
    document = make_document(degree=3)
    base = document.identify()

    frontier = PolynomialHypothesisFrontierEngine().analyze(document, base)

    assert frontier.verify(document)
    assert frontier.complete
    assert frontier.expansions == ()
    assert frontier.frontier_report.stop_reason == "maximum-reduced-degree-reached"


def test_frontier_rejects_invalid_step_bound():
    try:
        PolynomialHypothesisFrontierEngine(max_degree_steps=0)
    except ValueError as error:
        assert "positive exact integer" in str(error)
    else:
        raise AssertionError("non-positive step limit should be rejected")
