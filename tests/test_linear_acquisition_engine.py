from dataclasses import replace
from fractions import Fraction
from itertools import combinations, product

from structural_vision.affine_observer import PrimeField, _rref
from structural_vision.linear_acquisition_engine import (
    LinearAcquisitionCandidate,
    LinearAcquisitionEngine,
    _right_nullspace,
)


def _rank(rows, prime, dimension):
    _reduced, pivots = _rref(tuple(rows), PrimeField(prime), ncols=dimension)
    return len(pivots)


def test_weighted_greedy_returns_minimum_cost_basis_across_action_blocks():
    candidates = (
        LinearAcquisitionCandidate("a-expensive-x", "a", (1, 0), 8),
        LinearAcquisitionCandidate("a-cheap-diagonal", "a", (1, 1), 1),
        LinearAcquisitionCandidate("a-cheap-x", "a", (1, 0), 1),
        LinearAcquisitionCandidate("a-expensive-y", "a", (0, 1), 8),
        LinearAcquisitionCandidate("b-expensive", "b", (1,), 9),
        LinearAcquisitionCandidate("b-cheap", "b", (2,), Fraction(1, 2)),
        LinearAcquisitionCandidate("b-redundant", "b", (2,), 3),
    )
    dimensions = {"a": 2, "b": 1}
    report = LinearAcquisitionEngine(5, dimensions).analyze(candidates)

    feasible_costs = []
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            complete = all(
                _rank(
                    [item.response for item in subset if item.action == action],
                    5,
                    dimension,
                ) == dimension
                for action, dimension in dimensions.items()
            )
            if complete:
                feasible_costs.append(sum((item.cost for item in subset), Fraction(0)))

    assert report.complete
    assert report.total_cost == min(feasible_costs) == Fraction(5, 2)
    assert len(report.steps) == 3
    assert report.verify()
    assert report.to_dict()["algorithm"] == "exact-weighted-direct-sum-linear-matroid-greedy"
    assert {item.action for item in report.selected_candidates} == {"a", "b"}


def test_innovation_profiles_explain_each_exact_rank_increase():
    candidates = (
        LinearAcquisitionCandidate("first", "action", (1, 0, 0), 1),
        LinearAcquisitionCandidate("second", "action", (0, 1, 0), 1),
        LinearAcquisitionCandidate("third", "action", (1, 1, 0), 1),
    )
    report = LinearAcquisitionEngine(2, {"action": 3}).analyze(candidates)

    assert not report.complete
    assert [step.rank_after for step in report.steps] == [1, 2]
    assert all(any(step.innovation_profile) for step in report.steps)
    assert report.action_insights[0].remaining_dimension == 1
    assert report.action_insights[0].remaining_nullspace_basis == ((0, 0, 1),)
    assert report.redundant_candidates[0].candidate.name == "third"
    assert report.verify()


def test_equal_cost_selection_is_deterministic_and_report_tampering_is_detected():
    candidates = (
        LinearAcquisitionCandidate("z-row", "a", (1, 0), 1),
        LinearAcquisitionCandidate("a-row", "a", (1, 0), 1),
        LinearAcquisitionCandidate("y-row", "a", (0, 1), 1),
    )
    engine = LinearAcquisitionEngine(3, {"a": 2})
    first = engine.analyze(candidates)
    second = engine.analyze(tuple(reversed(candidates)))

    assert first.selected_names == second.selected_names == ("a-row", "y-row")
    forged_step = replace(first.steps[0], innovation_profile=(0, 0))
    forged = replace(first, steps=(forged_step,) + first.steps[1:])
    assert not forged.verify()


def test_engine_rejects_noncanonical_and_ill_typed_candidates():
    engine = LinearAcquisitionEngine(3, {"a": 1})
    try:
        engine.analyze((LinearAcquisitionCandidate("bad", "a", (3,), 1),))
    except ValueError as error:
        assert "canonical" in str(error)
    else:
        raise AssertionError("noncanonical response residue was accepted")


def test_innovation_profile_nonzero_iff_rref_rank_increases_exhaustively():
    """Exhaust small GF(p) row families against the production RREF routine."""
    for prime, dimension in ((2, 3), (3, 2)):
        field = PrimeField(prime)
        all_rows = tuple(product(range(prime), repeat=dimension))
        row_families = (
            family
            for size in range(dimension + 1)
            for family in combinations(all_rows, size)
        )
        for rows in row_families:
            rank_before = _rank(rows, prime, dimension)
            kernel_basis = _right_nullspace(
                rows, ncols=dimension, field=field
            )
            for candidate in all_rows:
                profile = tuple(
                    sum(left * right for left, right in zip(candidate, mode))
                    % prime
                    for mode in kernel_basis
                )
                rank_after = _rank(
                    rows + (candidate,), prime, dimension
                )
                assert any(profile) == (rank_after == rank_before + 1)
                assert rank_after in (rank_before, rank_before + 1)
