from dataclasses import replace
from itertools import product

import pytest

from structural_vision.polynomial_acquisition import PolynomialAcquisitionOption
from structural_vision.polynomial_identification import (
    PolynomialTransitionSample,
    identify_polynomial_actions,
)
from structural_vision.polynomial_insight_engine import (
    PolynomialInsightEngine,
    PolynomialInsightRefused,
)


def test_full_carrier_engine_finds_shared_costed_query_and_explains_its_innovation():
    samples = (
        PolynomialTransitionSample("hidden", (0, 0), (0, 0)),
        PolynomialTransitionSample("hidden", (1, 0), (1, 0)),
    )
    identification = identify_polynomial_actions(
        samples,
        ("hidden",),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )
    report = PolynomialInsightEngine().analyze(
        identification,
        acquisition_costs={
            ("hidden", (0, 1)): 3,
            ("hidden", (1, 1)): 1,
        },
    )

    assert report.complete
    assert report.candidate_generation == "full-finite-carrier-enumeration"
    assert report.carrier_size == 4
    assert report.candidate_count == 4
    assert len(report.steps) == 1
    assert report.steps[0].option.state == (1, 1)
    assert report.steps[0].output_coordinate_count == 2
    assert report.steps[0].unresolved_polynomial_modes_before[0].evaluate((1, 1)) == report.steps[0].innovation_profile[0]
    assert report.steps[0].rank_after == 1
    assert any(report.steps[0].innovation_profile)
    assert report.total_cost == 1
    assert report.residual_modes == ()
    assert report.legacy_crosscheck == "passed"
    assert report.verify()
    assert report.to_dict()["optimality_scope"] == "minimum-cost-basis-within-the-enumerated-finite-carrier"


def test_engine_exposes_exact_polynomial_modes_when_candidate_set_is_incomplete():
    identification = identify_polynomial_actions(
        (),
        ("wide",),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )
    options = (
        PolynomialAcquisitionOption("origin", "wide", (0, 0), 1),
    )
    report = PolynomialInsightEngine().analyze(identification, options)

    assert not report.complete
    assert report.legacy_crosscheck == "passed-infeasibility"
    assert report.residual_modes
    for mode in report.residual_modes:
        assert mode.polynomial.evaluate((0, 0)) == 0
    assert report.verify()


def test_finite_carrier_greedy_engine_scales_beyond_exhaustive_subset_limit():
    identification = identify_polynomial_actions(
        (),
        ("wide",),
        prime=2,
        state_dimension=5,
        max_total_degree=1,
    )
    report = PolynomialInsightEngine().analyze(identification)

    assert report.candidate_count == 2**5
    assert report.candidate_count > 16
    assert report.complete
    assert len(report.steps) == 6
    assert report.total_cost == 6
    assert report.legacy_crosscheck == "not-run-candidate-set-exceeds-legacy-limit"
    assert report.verify()


def test_full_carrier_budget_is_never_silently_truncated():
    identification = identify_polynomial_actions(
        (),
        ("wide",),
        prime=3,
        state_dimension=3,
        max_total_degree=1,
    )
    with pytest.raises(PolynomialInsightRefused, match="max_carrier_states"):
        PolynomialInsightEngine(max_carrier_states=20).analyze(identification)


def test_generated_insight_report_rejects_modified_candidate_names_and_steps():
    identification = identify_polynomial_actions(
        (),
        ("step",),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )
    report = PolynomialInsightEngine().analyze(identification)
    tampered_option = replace(report.options[0], name="forged-name")
    tampered_options = (tampered_option,) + report.options[1:]
    forged = replace(report, options=tampered_options)
    assert not forged.verify()


def test_full_carrier_enumeration_covers_each_state_for_each_underdetermined_action():
    identification = identify_polynomial_actions(
        (),
        ("left", "right"),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )
    report = PolynomialInsightEngine().analyze(identification)

    keys = {(option.action, option.state) for option in report.options}
    expected = {
        (action, state)
        for action in ("left", "right")
        for state in product(range(2), repeat=2)
    }
    assert keys == expected
    assert report.complete
    assert len(report.steps) == 6
    assert report.verify()
