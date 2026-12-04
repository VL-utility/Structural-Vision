"""Explore finite-carrier polynomial transition experiments exactly.

Run with:
    python examples/polynomial_insight_engine.py
"""
from __future__ import annotations

import json

from structural_vision import (
    PolynomialInsightEngine,
    PolynomialTransitionSample,
    identify_polynomial_actions,
)


def main() -> None:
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
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
