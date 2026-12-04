import json
from dataclasses import replace
from fractions import Fraction

import pytest

from structural_vision.contracts import EpistemicStatus, ResourceVector
from structural_vision.data_ground import DataGround
from structural_vision.polynomial_acquisition import (
    PolynomialAcquisitionOption,
    default_polynomial_acquisition_options,
    minimum_cost_polynomial_acquisitions,
)
from structural_vision.polynomial_acquisition_ground import (
    PolynomialAcquisitionPlanRefused,
)
from structural_vision.polynomial_trace_ground import POLYNOMIAL_TRACE_GROUND_SCHEMA


def trace_document(*, action_names=("step",), samples=None):
    payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "shared-acquisition-fixture",
        "revision": "1",
        "prime": 2,
        "state_dimension": 2,
        "max_total_degree": 1,
        "action_names": list(action_names),
        "samples": [] if samples is None else samples,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return DataGround.from_bytes(raw, source_id="shared-acquisition-traces", revision="capture-1")


def test_default_plan_deduplicates_shared_states_across_output_coordinates():
    source = trace_document()
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(source)
    identified = document.identify()
    assert not identified.unique

    options = default_polynomial_acquisition_options(identified.identification)
    plan = minimum_cost_polynomial_acquisitions(identified.identification)

    assert plan is not None
    assert plan.verify()
    assert plan.recovery_complete
    assert len(plan.selected_names) == len(
        identified.identification.action_fits[0].coordinates[0].nullspace_basis
    )
    assert len(options) <= len(identified.recovery_queries) + len(identified.distinguishing_queries)
    assert len({(item.action, item.state) for item in plan.selected_options}) == len(plan.selected_options)

    rank = plan.selected_evaluation.action_ranks[0]
    assert rank.rank == rank.nullity
    assert rank.output_coordinate_count == document.state_dimension
    assert rank.selected_acquisition_count == rank.nullity


def test_cost_aware_joint_selection_uses_the_cheapest_rank_complete_state_set():
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(trace_document())
    identified = document.identify()
    options = (
        PolynomialAcquisitionOption("a00", "step", (0, 0), 1),
        PolynomialAcquisitionOption("a01", "step", (0, 1), 1),
        PolynomialAcquisitionOption("a10", "step", (1, 0), 1),
        PolynomialAcquisitionOption("z11-expensive", "step", (1, 1), 9),
    )
    plan = minimum_cost_polynomial_acquisitions(identified.identification, options, max_cost=3)

    assert plan is not None
    assert plan.selected_names == ("a00", "a01", "a10")
    assert plan.total_cost == Fraction(3)
    assert plan.recovery_complete
    assert plan.selected_evaluation.action_ranks[0].rank == 3
    assert plan.verify()


def test_source_bound_acquisition_plan_binds_identification_and_replays_optimality():
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(trace_document())
    identified = document.identify()
    plan = identified.plan_acquisitions(document)

    assert plan is not None
    assert plan.receipt.status is EpistemicStatus.EXACT
    assert plan.receipt.verify()
    assert plan.verify(document)
    assert plan.receipt.source.digest == document.data_ground.source.digest
    assert plan.receipt.ground.digest == document.ground.ref.digest
    assert plan.receipt.witnesses
    assert plan.receipt.metadata["actual_acquisition_performed"] is False
    assert plan.receipt.metadata["output_coordinates_per_transition"] == 2


def test_infeasible_cost_ceiling_returns_no_plan():
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(trace_document())
    identified = document.identify()
    options = tuple(
        PolynomialAcquisitionOption(
            f"state-{x}{y}", "step", (x, y), 1
        )
        for x, y in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    assert minimum_cost_polynomial_acquisitions(
        identified.identification, options, max_cost=2
    ) is None


def test_actions_require_separate_transition_acquisitions_even_at_same_state():
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(
        trace_document(action_names=("left", "right"))
    )
    identified = document.identify()
    options = tuple(
        PolynomialAcquisitionOption(f"{action}-{x}{y}", action, (x, y), 1)
        for action in ("left", "right")
        for x, y in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    plan = minimum_cost_polynomial_acquisitions(identified.identification, options)

    assert plan is not None
    assert plan.recovery_complete
    assert {rank.action for rank in plan.selected_evaluation.action_ranks} == {"left", "right"}
    assert all(rank.rank == rank.nullity for rank in plan.selected_evaluation.action_ranks)
    assert len(plan.selected_names) == 6


def test_unique_identification_has_a_zero_acquisition_plan():
    samples = [
        {"action": "step", "state": [0, 0], "next_state": [0, 0]},
        {"action": "step", "state": [1, 0], "next_state": [1, 1]},
        {"action": "step", "state": [0, 1], "next_state": [1, 0]},
    ]
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(trace_document(samples=samples))
    identified = document.identify()
    assert identified.unique

    plan = identified.plan_acquisitions(document)
    assert plan is not None
    assert plan.selected_names == ()
    assert plan.total_cost == 0
    assert plan.recovery_complete
    assert plan.verify(document)


def test_generated_costs_are_exact_and_must_match_generated_candidates():
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(trace_document())
    identified = document.identify()
    options = default_polynomial_acquisition_options(identified.identification)
    first = options[0]
    costs = {(first.action, first.state): Fraction(3, 2)}
    repriced = default_polynomial_acquisition_options(
        identified.identification, acquisition_costs=costs, default_cost=2
    )
    by_key = {(item.action, item.state): item.cost for item in repriced}
    assert by_key[(first.action, first.state)] == Fraction(3, 2)
    assert all(cost >= 0 for cost in by_key.values())

    with pytest.raises(ValueError, match="outside the generated"):
        default_polynomial_acquisition_options(
            identified.identification, acquisition_costs={("other-action", (0, 0)): 1}
        )
    with pytest.raises(TypeError, match="exact integers"):
        default_polynomial_acquisition_options(identified.identification, default_cost=0.5)


def test_duplicate_action_state_and_invalid_candidates_are_refused():
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(trace_document())
    identified = document.identify()
    with pytest.raises(ValueError, match="only once"):
        minimum_cost_polynomial_acquisitions(
            identified.identification,
            (
                PolynomialAcquisitionOption("one", "step", (0, 0), 1),
                PolynomialAcquisitionOption("two", "step", (0, 0), 2),
            ),
        )
    with pytest.raises(ValueError, match="dimension"):
        minimum_cost_polynomial_acquisitions(
            identified.identification,
            (PolynomialAcquisitionOption("bad", "step", (0,), 1),),
        )
    with pytest.raises(TypeError):
        minimum_cost_polynomial_acquisitions(
            identified.identification,
            (PolynomialAcquisitionOption("bool", "step", (True, 0), 1),),
        )
    with pytest.raises(ValueError, match="undeclared"):
        minimum_cost_polynomial_acquisitions(
            identified.identification,
            (PolynomialAcquisitionOption("bad-action", "missing", (0, 0), 1),),
        )


def test_exhaustive_search_limit_is_explicit():
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(trace_document())
    identified = document.identify()
    options = tuple(
        PolynomialAcquisitionOption(f"candidate-{index:02}", "step", (index, index + 1), 1)
        for index in range(17)
    )
    with pytest.raises(ValueError, match="exhaustive search limit"):
        minimum_cost_polynomial_acquisitions(identified.identification, options)


def test_source_bound_plan_enforces_budget_and_rejects_tampering():
    from structural_vision.polynomial_trace_ground import PolynomialTraceGroundDocument
    document = PolynomialTraceGroundDocument.from_data_ground(trace_document())
    identified = document.identify()
    with pytest.raises(PolynomialAcquisitionPlanRefused, match="resource budget"):
        identified.plan_acquisitions(document, budget=ResourceVector(compute_ops=0))

    plan = identified.plan_acquisitions(document)
    assert plan is not None
    forged_payload = dict(plan.result_payload)
    forged_payload["actual_acquisition_performed"] = True
    assert not replace(plan, result_payload=forged_payload).verify(document)

    forged_receipt = replace(plan.receipt, witnesses=("0" * 64,), receipt_digest="")
    assert not replace(plan, receipt=forged_receipt).verify(document)
