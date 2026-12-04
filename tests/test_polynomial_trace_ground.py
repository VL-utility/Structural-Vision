import json
from dataclasses import replace

import pytest

from structural_vision.contracts import EpistemicStatus, ResourceVector
from structural_vision.data_ground import DataGround
from structural_vision.polynomial_identification import PolynomialIdentificationLimits
from structural_vision.polynomial_trace_ground import (
    POLYNOMIAL_TRACE_GROUND_SCHEMA,
    PolynomialTraceGroundDocument,
    PolynomialTraceGroundRefused,
)


def trace_document(
    *,
    prime=2,
    dimension=2,
    degree=1,
    action_names=("step",),
    samples=None,
    source_id="polynomial-trace-fixture",
):
    if samples is None:
        samples = [
            {"action": "step", "state": [0, 0], "next_state": [0, 0]},
            {"action": "step", "state": [1, 0], "next_state": [1, 1]},
            {"action": "step", "state": [0, 1], "next_state": [1, 0]},
        ]
    payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "polynomial-trace-fixture",
        "revision": "1",
        "prime": prime,
        "state_dimension": dimension,
        "max_total_degree": degree,
        "action_names": list(action_names),
        "samples": samples,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return PolynomialTraceGroundDocument.from_data_ground(
        DataGround.from_bytes(raw, source_id=source_id, revision="capture-1")
    )


def test_unique_trace_fit_is_source_bound_and_materializes_a_verified_observer():
    document = trace_document()
    result = document.identify()

    assert result.unique
    assert result.status is EpistemicStatus.EXACT
    assert result.receipt.verify()
    assert result.verify(document)
    assert result.receipt.source.digest == document.data_ground.source.digest
    assert result.receipt.ground.digest == document.ground.ref.digest
    assert result.intention.action_alphabet == ("step",)

    candidate = result.build_candidate_ground(document)
    provenance = candidate.data_ground.source.provenance
    assert provenance["parent_source_ref_digest"] == document.data_ground.source.digest
    assert provenance["identification_receipt_digest"] == result.receipt.receipt_digest
    assert provenance["external_model_truth_claim"] is False

    observer = result.observe_candidate(document)
    assert observer.receipt.status is EpistemicStatus.EXACT
    assert observer.receipt.verify()
    assert observer.verify(candidate)
    assert observer.receipt.source.digest == candidate.data_ground.source.digest
    assert (
        observer.receipt.source.provenance["identification_receipt_digest"]
        == result.receipt.receipt_digest
    )


def test_underdetermined_fit_retains_nullspace_and_distinguishing_inputs():
    samples = [
        {"action": "hidden", "state": [0, 0], "next_state": [0, 0]},
        {"action": "hidden", "state": [1, 0], "next_state": [1, 1]},
    ]
    document = trace_document(action_names=("hidden",), samples=samples)
    result = document.identify()

    assert not result.unique
    assert result.status is EpistemicStatus.INDETERMINATE
    assert result.receipt.verify()
    assert result.verify(document)
    assert result.distinguishing_queries
    assert result.recovery_queries
    assert len(result.receipt.witnesses) == (
        len(result.distinguishing_queries) + len(result.recovery_queries)
    )

    for action_fit in result.identification.action_fits:
        for coordinate_fit in action_fit.coordinates:
            for query in coordinate_fit.distinguishing_queries:
                sample_states = {
                    tuple(sample.state) for sample in document.samples
                    if sample.action == query.action
                }
                assert query.state not in sample_states
                assert query.candidate_value != query.alternative_value
                direction = coordinate_fit.nullspace_basis[query.nullspace_index]
                alternative = coordinate_fit.candidate.add(direction)
                for sample in document.samples:
                    if sample.action == query.action:
                        expected = sample.next_state[query.coordinate_index]
                        assert coordinate_fit.candidate.evaluate(sample.state) == expected
                        assert alternative.evaluate(sample.state) == expected

            nullity = len(coordinate_fit.nullspace_basis)
            assert len(coordinate_fit.recovery_queries) == nullity
            # The complete recovery plan separates every nonzero coefficient
            # vector, not merely each basis vector independently.
            from itertools import product
            for coefficients in product(
                range(document.prime), repeat=nullity
            ):
                if not any(coefficients):
                    continue
                assert any(
                    query.predict(coefficients) != query.candidate_value
                    for query in coordinate_fit.recovery_queries
                )


def test_underdetermined_fit_cannot_be_materialized_as_one_transition_law():
    document = trace_document(samples=[
        {"action": "step", "state": [0, 0], "next_state": [0, 0]},
    ])
    result = document.identify()
    with pytest.raises(PolynomialTraceGroundRefused, match="underdetermined"):
        result.build_candidate_ground(document)


def test_empty_trace_set_returns_the_complete_unconstrained_family():
    document = trace_document(samples=[])
    result = document.identify()
    assert not result.unique
    assert result.identification.sample_count == 0
    assert result.distinguishing_queries
    assert result.verify(document)


def test_exact_rational_trace_coordinates_are_reduced_into_the_prime_field():
    document = trace_document(
        prime=3,
        dimension=1,
        degree=1,
        samples=[
            {"action": "step", "state": ["1/2"], "next_state": ["1/2"]},
            {"action": "step", "state": [0], "next_state": [0]},
        ],
    )
    assert document.samples[0].state == (2,)
    result = document.identify()
    assert result.verify(document)


def test_trace_ground_rejects_extra_fields_invalid_primes_and_inexact_scalars():
    payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": "bad",
        "revision": "1",
        "prime": 4,
        "state_dimension": 1,
        "max_total_degree": 1,
        "action_names": ["step"],
        "samples": [],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with pytest.raises(PolynomialTraceGroundRefused, match="prime"):
        PolynomialTraceGroundDocument.from_data_ground(DataGround.from_bytes(raw))

    payload["prime"] = 2
    payload["extra"] = "not admitted"
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with pytest.raises(PolynomialTraceGroundRefused, match="exactly"):
        PolynomialTraceGroundDocument.from_data_ground(DataGround.from_bytes(raw))

    payload.pop("extra")
    payload["samples"] = [
        {"action": "step", "state": [True], "next_state": [0]}
    ]
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with pytest.raises(PolynomialTraceGroundRefused, match="scalar"):
        PolynomialTraceGroundDocument.from_data_ground(DataGround.from_bytes(raw))


def test_trace_ground_rejects_undeclared_actions_and_bad_vector_dimensions():
    with pytest.raises(PolynomialTraceGroundRefused, match="undeclared"):
        trace_document(samples=[
            {"action": "other", "state": [0, 0], "next_state": [0, 0]}
        ])
    with pytest.raises(PolynomialTraceGroundRefused, match="state vectors"):
        trace_document(samples=[
            {"action": "step", "state": [0], "next_state": [0, 0]}
        ])


def test_inconsistent_traces_are_not_fit_by_a_lower_degree_hypothesis():
    samples = [
        {"action": "quadratic", "state": [0, 0], "next_state": [0, 0]},
        {"action": "quadratic", "state": [1, 0], "next_state": [0, 0]},
        {"action": "quadratic", "state": [0, 1], "next_state": [0, 0]},
        {"action": "quadratic", "state": [1, 1], "next_state": [1, 0]},
    ]
    document = trace_document(action_names=("quadratic",), samples=samples)
    with pytest.raises(PolynomialTraceGroundRefused, match="inconsistent"):
        document.identify()


def test_trace_identification_enforces_algorithm_and_resource_budgets():
    document = trace_document()
    with pytest.raises(PolynomialTraceGroundRefused, match="work budget"):
        document.identify(
            limits=PolynomialIdentificationLimits(max_work_units=0)
        )
    with pytest.raises(PolynomialTraceGroundRefused, match="resource budget"):
        document.identify(budget=ResourceVector(compute_ops=0))


def test_tampered_identification_payload_or_receipt_fails_source_replay():
    document = trace_document()
    result = document.identify()
    forged_payload = dict(result.result_payload)
    forged_payload["claim_boundary"] = "unbounded-physical-law-proof"
    forged = replace(result, result_payload=forged_payload)
    assert not forged.verify(document)

    forged_receipt = replace(
        result.receipt,
        witnesses=("0" * 64,),
        receipt_digest="",
    )
    assert not replace(result, receipt=forged_receipt).verify(document)
