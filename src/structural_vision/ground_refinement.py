"""Ground-guided counterexample refinement for rational weighted observers.

A finite Hankel window proposes a rational WFA. An independent exact
all-word verifier challenges it against the selected finite Ground state.
The shortest counterexample expands the prefix/suffix window and produces
a new candidate. Only the all-word equivalence result is CERTIFIED; exhausted
or stalled refinement remains UNKNOWN.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Any, Hashable, Mapping, Sequence

from .contracts import (
    EpistemicStatus,
    ObserverIntention,
    ObservationReceipt,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import LensView
from .finite_observer import FiniteGroundDocument, FiniteGroundRefused
from .models import Observation
from .quotient import FiniteObservationSystem
from .weighted_automata import RationalWFA, Word, build_rational_wfa
from .weighted_equivalence import (
    WeightedEquivalenceStatus,
    WeightedEquivalenceResult,
    verify_weighted_equivalence,
)
from .weighted_observer import _exact_scalar

MAX_WEIGHTED_REFINEMENTS = 256


class GroundGuidedStatus(StrEnum):
    CERTIFIED = "certified"
    BUDGET_EXHAUSTED = "budget-exhausted"
    STALLED = "stalled"


@dataclass(frozen=True, slots=True)
class GroundRefinementStep:
    """One exact counterexample and the Hankel coordinates it introduced."""

    counterexample: Word
    ground_output: Fraction
    candidate_output: Fraction
    rank_before: int
    rank_after: int
    added_prefixes: tuple[Word, ...]
    added_suffixes: tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class GroundGuidedRefinementResult:
    """Result of counterexample-guided WFA identification against one Ground."""

    model: RationalWFA
    status: GroundGuidedStatus
    initial_state: Hashable
    prefixes: tuple[Word, ...]
    suffixes: tuple[Word, ...]
    steps: tuple[GroundRefinementStep, ...]
    last_counterexample: Word | None
    last_ground_output: Fraction | None
    last_candidate_output: Fraction | None

    @property
    def certified(self) -> bool:
        return self.status is GroundGuidedStatus.CERTIFIED

    @property
    def refinements_used(self) -> int:
        return len(self.steps)

    def verify(
        self,
        source: FiniteObservationSystem,
        outputs: Mapping[Hashable, object],
        *,
        max_refinements: int,
    ) -> bool:
        """Replay every candidate, equivalence challenge, and basis expansion."""
        try:
            replay = refine_weighted_against_ground(
                source,
                outputs,
                initial_state=self.initial_state,
                max_refinements=max_refinements,
            )
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        return self == replay


def _unique_additions(
    values: Sequence[Word],
    known: set[Word],
) -> tuple[Word, ...]:
    added: list[Word] = []
    for word in values:
        if word not in known:
            known.add(word)
            added.append(word)
    return tuple(added)


def _prefixes(word: Word) -> tuple[Word, ...]:
    return tuple(word[:index] for index in range(len(word) + 1))


def _suffixes(word: Word) -> tuple[Word, ...]:
    return tuple(word[index:] for index in range(len(word) + 1))


def refine_weighted_against_ground(
    source: FiniteObservationSystem,
    outputs: Mapping[Hashable, object],
    *,
    initial_state: Hashable,
    max_refinements: int = 16,
) -> GroundGuidedRefinementResult:
    """Identify a rational WFA and challenge it against every Ground action word.

    Counterexamples come from exact invariant-span closure, not from a finite
    holdout sample. Their prefixes and suffixes enlarge the finite Hankel
    window. Rank cannot decrease under row/column extension. A candidate is
    certified only when the direct-sum difference verifier proves that every
    future output agrees from the selected initial state.
    """
    if not isinstance(source, FiniteObservationSystem):
        raise TypeError("source must be a FiniteObservationSystem")
    if initial_state not in source.states:
        raise KeyError(initial_state)
    if (
        isinstance(max_refinements, bool)
        or not isinstance(max_refinements, int)
        or not 0 <= max_refinements <= MAX_WEIGHTED_REFINEMENTS
    ):
        raise ValueError(
            f"max_refinements must be an integer from 0 to {MAX_WEIGHTED_REFINEMENTS}"
        )
    if set(outputs) != set(source.states):
        raise ValueError("every Ground state must have exactly one scalar output")

    normalized_outputs = {
        state: _exact_scalar(outputs[state]) for state in source.states
    }
    initial_prefixes: list[Word] = [()]
    initial_suffixes: list[Word] = [()]
    known_prefixes: set[Word] = {()}
    known_suffixes: set[Word] = {()}
    steps: list[GroundRefinementStep] = []

    def weight(word: Word) -> Fraction:
        state = initial_state
        for action in word:
            state = source.transitions[(state, action)]
        return normalized_outputs[state]

    for _iteration in range(max_refinements + 1):
        model = build_rational_wfa(
            source.actions,
            tuple(initial_prefixes),
            tuple(initial_suffixes),
            weight,
        )
        equivalence = verify_weighted_equivalence(
            source,
            normalized_outputs,
            model,
            initial_state=initial_state,
        )
        if equivalence.status is WeightedEquivalenceStatus.EQUIVALENT:
            return GroundGuidedRefinementResult(
                model=model,
                status=GroundGuidedStatus.CERTIFIED,
                initial_state=initial_state,
                prefixes=tuple(initial_prefixes),
                suffixes=tuple(initial_suffixes),
                steps=tuple(steps),
                last_counterexample=None,
                last_ground_output=None,
                last_candidate_output=None,
            )

        counterexample = equivalence.counterexample
        if counterexample is None:
            raise RuntimeError("counterexample result omitted its distinguishing word")
        ground_output = equivalence.ground_output
        candidate_output = equivalence.candidate_output
        if ground_output is None or candidate_output is None:
            raise RuntimeError("counterexample result omitted exact output values")

        if len(steps) >= max_refinements:
            return GroundGuidedRefinementResult(
                model=model,
                status=GroundGuidedStatus.BUDGET_EXHAUSTED,
                initial_state=initial_state,
                prefixes=tuple(initial_prefixes),
                suffixes=tuple(initial_suffixes),
                steps=tuple(steps),
                last_counterexample=counterexample,
                last_ground_output=ground_output,
                last_candidate_output=candidate_output,
            )

        added_prefixes = _unique_additions(
            _prefixes(counterexample), known_prefixes
        )
        added_suffixes = _unique_additions(
            _suffixes(counterexample), known_suffixes
        )
        if not added_prefixes and not added_suffixes:
            return GroundGuidedRefinementResult(
                model=model,
                status=GroundGuidedStatus.STALLED,
                initial_state=initial_state,
                prefixes=tuple(initial_prefixes),
                suffixes=tuple(initial_suffixes),
                steps=tuple(steps),
                last_counterexample=counterexample,
                last_ground_output=ground_output,
                last_candidate_output=candidate_output,
            )

        rank_before = model.dimension
        initial_prefixes.extend(added_prefixes)
        initial_suffixes.extend(added_suffixes)
        expanded = build_rational_wfa(
            source.actions,
            tuple(initial_prefixes),
            tuple(initial_suffixes),
            weight,
        )
        if expanded.dimension < rank_before:
            raise RuntimeError("Hankel rank decreased after prefix/suffix expansion")
        steps.append(
            GroundRefinementStep(
                counterexample=counterexample,
                ground_output=ground_output,
                candidate_output=candidate_output,
                rank_before=rank_before,
                rank_after=expanded.dimension,
                added_prefixes=added_prefixes,
                added_suffixes=added_suffixes,
            )
        )

    raise RuntimeError("unreachable Ground-guided refinement loop exit")


def _rational_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _word_records(words: Sequence[Word]) -> list[list[Hashable]]:
    return [list(word) for word in words]


def _model_payload(model: RationalWFA) -> dict[str, Any]:
    return {
        "alphabet": list(model.alphabet),
        "prefixes": _word_records(model.prefixes),
        "suffixes": _word_records(model.suffixes),
        "basis_prefixes": _word_records(model.basis_prefixes),
        "basis_suffixes": _word_records(model.basis_suffixes),
        "hankel_matrix": [
            [_rational_text(value) for value in row]
            for row in model.hankel_matrix
        ],
        "core_matrix": [
            [_rational_text(value) for value in row]
            for row in model.core_matrix
        ],
        "initial_state": [_rational_text(value) for value in model.initial_state],
        "transitions": [
            [
                action,
                [[_rational_text(value) for value in row] for row in matrix],
            ]
            for action, matrix in model.transitions
        ],
        "final_state": [_rational_text(value) for value in model.final_state],
        "dimension": model.dimension,
        "closure_witnesses": [
            witness.to_dict() for witness in model.closure_witnesses
        ],
        "closure_verified": model.closure_verified,
    }


def _refinement_payload(
    *,
    source_digest: str,
    ground_ref: Mapping[str, Any],
    field: str,
    initial_state: Hashable,
    max_refinements: int,
    outputs: Sequence[tuple[Hashable, Fraction]],
    result: GroundGuidedRefinementResult,
) -> dict[str, Any]:
    return {
        "schema": "structural-vision.ground-guided-hankel-result.v1",
        "source_ref_digest": source_digest,
        "ground_ref": dict(ground_ref),
        "field": field,
        "initial_state": initial_state,
        "max_refinements": max_refinements,
        "status": result.status.value,
        "exact_all_word_certificate": result.certified,
        "outputs": [
            [state, _rational_text(value)] for state, value in outputs
        ],
        "model": _model_payload(result.model),
        "prefixes": _word_records(result.prefixes),
        "suffixes": _word_records(result.suffixes),
        "refinements": [
            {
                "counterexample": list(step.counterexample),
                "ground_output": _rational_text(step.ground_output),
                "candidate_output": _rational_text(step.candidate_output),
                "rank_before": step.rank_before,
                "rank_after": step.rank_after,
                "added_prefixes": _word_records(step.added_prefixes),
                "added_suffixes": _word_records(step.added_suffixes),
            }
            for step in result.steps
        ],
        "last_counterexample": (
            None if result.last_counterexample is None
            else list(result.last_counterexample)
        ),
        "last_ground_output": (
            None if result.last_ground_output is None
            else _rational_text(result.last_ground_output)
        ),
        "last_candidate_output": (
            None if result.last_candidate_output is None
            else _rational_text(result.last_candidate_output)
        ),
    }


@dataclass(frozen=True, slots=True)
class FiniteGroundHankelRefinementResult:
    """Ground-bound CEGAR result, intention, representation, and receipt."""

    source_observation: Observation
    lens_view: LensView
    ground: Any
    field: str
    initial_state: str
    max_refinements: int
    system: FiniteObservationSystem
    output_values: tuple[Fraction, ...]
    refinement: GroundGuidedRefinementResult
    intention: ObserverIntention
    representation: RepresentationRef
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "result_payload", freeze_mapping(self.result_payload, "result_payload")
        )

    @property
    def model(self) -> RationalWFA:
        return self.refinement.model

    @property
    def status(self) -> GroundGuidedStatus:
        return self.refinement.status

    @property
    def certified(self) -> bool:
        return self.refinement.certified

    @property
    def refinements_used(self) -> int:
        return self.refinement.refinements_used

    @property
    def last_counterexample(self) -> Word | None:
        return self.refinement.last_counterexample

    def verify(self, document: FiniteGroundDocument) -> bool:
        """Re-derive the output map and replay the complete refinement from source."""
        if not isinstance(document, FiniteGroundDocument):
            return False
        if (
            document.data_ground.source.digest != self.receipt.source.digest
            or document.data_ground.source.digest != self.lens_view.source.digest
            or document.lens_view.digest != self.lens_view.digest
            or document.source_observation != self.source_observation
            or document.ground.digest != self.ground.digest
            or self.receipt.ground.digest != document.ground.ref.digest
            or self.receipt.intention.digest != self.intention.digest
            or self.intention.ground.digest != document.ground.ref.digest
            or self.intention.subject.digest != document.data_ground.source.digest
            or self.intention.task != "refine-weighted-observer-against-ground"
            or self.intention.projection != (self.field,)
            or self.intention.action_alphabet != document.actions
            or self.intention.coordinate_domain != "finite-action-word.v1"
            or self.intention.horizon is not None
            or self.intention.authority_requirements != (
                "read-source",
                "challenge-weighted-automaton-against-ground",
                "refine-hankel-prefix-suffix-window",
            )
            or not self.receipt.resources.within(self.intention.budget)
            or thaw_json(self.intention.observation) != {
                "kind": "ground-guided-weighted-hankel-refinement",
                "field": self.field,
                "initial_state": self.initial_state,
                "max_refinements": self.max_refinements,
                "semantics": "exact-rational",
                "equivalence": "all-finite-action-words",
            }
        ):
            return False
        if (
            self.field not in document.output_fields
            or self.initial_state not in document.states
        ):
            return False
        try:
            outputs = {
                state: _exact_scalar(document.outputs[state][self.field])
                for state in document.states
            }
        except (TypeError, ValueError, ZeroDivisionError):
            return False
        expected_system = FiniteObservationSystem(
            states=document.states,
            actions=document.actions,
            transitions={
                (state, action): document.transitions[state][action]
                for state in document.states
                for action in document.actions
            },
            observations={state: "weighted-output" for state in document.states},
        )
        if expected_system != self.system:
            return False
        if self.output_values != tuple(outputs[state] for state in document.states):
            return False
        if not self.refinement.verify(
            expected_system,
            outputs,
            max_refinements=self.max_refinements,
        ):
            return False

        output_pairs = tuple((state, outputs[state]) for state in document.states)
        expected_payload = _refinement_payload(
            source_digest=document.data_ground.source.digest,
            ground_ref=document.ground.ref.to_dict(),
            field=self.field,
            initial_state=self.initial_state,
            max_refinements=self.max_refinements,
            outputs=output_pairs,
            result=self.refinement,
        )
        status = (
            EpistemicStatus.EXACT
            if self.refinement.certified
            else EpistemicStatus.UNKNOWN
        )
        evidence_scope = _evidence_scope(
            self.refinement.status,
            self.initial_state,
            self.refinement.last_counterexample,
        )
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.ground-guided-weighted-hankel",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "lens": document.lens_view.contract.to_dict(),
                "field": self.field,
                "initial_state": self.initial_state,
                "max_refinements": self.max_refinements,
                "model_digest": canonical_digest(
                    "structural-vision.rational-wfa.v1",
                    expected_payload["model"],
                ),
                "status": self.refinement.status.value,
            },
        )
        expected_witnesses = _receipt_witnesses(self.refinement)
        expected_capabilities = (
            "finite-prefix-suffix-hankel-identification",
            "all-word-difference-span-verification",
            "shortest-distinguishing-word",
            "counterexample-guided-window-expansion",
            "independent-refinement-replay",
        )
        expected_metadata = {
            "state_count": len(document.states),
            "action_count": len(document.actions),
            "field": self.field,
            "initial_state": self.initial_state,
            "max_refinements": self.max_refinements,
            "refinements_used": self.refinement.refinements_used,
            "candidate_dimension": self.model.dimension,
            "candidate_closure_verified": self.model.closure_verified,
            "termination_status": self.refinement.status.value,
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
        }
        return (
            thaw_json(self.result_payload) == expected_payload
            and self.representation.digest == expected_representation.digest
            and self.receipt.representation.digest == expected_representation.digest
            and self.receipt.intention.digest == self.intention.digest
            and self.receipt.status is status
            and self.receipt.evidence_scope == evidence_scope
            and self.receipt.witnesses == expected_witnesses
            and set(expected_capabilities).issubset(set(self.receipt.realizer.capabilities))
            and thaw_json(self.receipt.metadata) == expected_metadata
            and self.receipt.verify()
            and self.receipt.output_digest
            == canonical_digest(
                "structural-vision.ground-guided-hankel-output.v1",
                expected_payload,
            )
        )


def _evidence_scope(
    status: GroundGuidedStatus,
    initial_state: str,
    last_counterexample: Word | None,
) -> str:
    base = (
        "complete-finite-total-deterministic-system;"
        "exact-rational-scalar-output;"
        f"selected-initial-state={initial_state}"
    )
    if status is GroundGuidedStatus.CERTIFIED:
        return base + ";all-finite-action-words"
    length = 0 if last_counterexample is None else len(last_counterexample)
    return (
        base
        + ";candidate-not-certified"
        + f";termination={status.value}"
        + f";last-counterexample-length={length}"
    )


def _receipt_witnesses(
    result: GroundGuidedRefinementResult,
) -> tuple[str, ...]:
    digests: list[str] = []
    for step in result.steps:
        digests.append(
            canonical_digest(
                "structural-vision.hankel-refinement-counterexample.v1",
                {
                    "word": list(step.counterexample),
                    "ground_output": _rational_text(step.ground_output),
                    "candidate_output": _rational_text(step.candidate_output),
                },
            )
        )
    if result.last_counterexample is not None:
        if result.last_ground_output is None or result.last_candidate_output is None:
            raise RuntimeError("unresolved counterexample omitted exact output values")
        digests.append(
            canonical_digest(
                "structural-vision.hankel-refinement-counterexample.v1",
                {
                    "word": list(result.last_counterexample),
                    "ground_output": _rational_text(result.last_ground_output),
                    "candidate_output": _rational_text(result.last_candidate_output),
                },
            )
        )
    return tuple(dict.fromkeys(digests))


def refine_weighted_field(
    document: FiniteGroundDocument,
    field: str,
    *,
    initial_state: str | None = None,
    max_refinements: int = 16,
    budget: ResourceVector | None = None,
    realizer: RealizerSpec | None = None,
    intention: ObserverIntention | None = None,
) -> FiniteGroundHankelRefinementResult:
    """Refine a rational WFA against one source-bound finite Ground field.

    The scalar field is interpreted exactly. A shortest all-word counterexample
    expands the Hankel prefix/suffix window. Only a completed all-word
    equivalence proof receives EXACT status; budget exhaustion or a stalled
    basis remains UNKNOWN with a counterexample receipt.
    """
    if not isinstance(document, FiniteGroundDocument):
        raise FiniteGroundRefused("Hankel refinement requires a FiniteGroundDocument")
    if type(field) is not str or field not in document.output_fields:
        raise FiniteGroundRefused("weighted output field must be declared by the finite Ground")
    if not document.states:
        raise FiniteGroundRefused("Hankel refinement requires a non-empty state set")
    selected_initial = document.states[0] if initial_state is None else initial_state
    if type(selected_initial) is not str or selected_initial not in document.states:
        raise FiniteGroundRefused("initial_state must name a declared Ground state")
    if (
        isinstance(max_refinements, bool)
        or not isinstance(max_refinements, int)
        or not 0 <= max_refinements <= MAX_WEIGHTED_REFINEMENTS
    ):
        raise FiniteGroundRefused(
            f"max_refinements must be an integer from 0 to {MAX_WEIGHTED_REFINEMENTS}"
        )

    try:
        outputs = {
            state: _exact_scalar(document.outputs[state][field])
            for state in document.states
        }
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise FiniteGroundRefused(
            f"weighted field is not an exact rational scalar: {error}"
        ) from error

    default_budget = ResourceVector(
        latency_ns=60_000_000_000,
        compute_ops=10_000_000,
        memory_bytes=64 * 1024 * 1024,
        bytes_read=65_536,
        communication_bytes=0,
        verification_ops=10_000_000,
        recovery_ops=1_000_000,
    )
    if intention is not None:
        if not isinstance(intention, ObserverIntention):
            raise FiniteGroundRefused("intention must be an ObserverIntention")
        if budget is not None and budget.digest != intention.budget.digest:
            raise FiniteGroundRefused("explicit budget differs from the supplied intention budget")
        expected_observation = {
            "kind": "ground-guided-weighted-hankel-refinement",
            "field": field,
            "initial_state": selected_initial,
            "max_refinements": max_refinements,
            "semantics": "exact-rational",
            "equivalence": "all-finite-action-words",
        }
        if (
            intention.ground.digest != document.ground.ref.digest
            or intention.subject.digest != document.data_ground.source.digest
            or intention.task != "refine-weighted-observer-against-ground"
            or thaw_json(intention.observation) != expected_observation
            or intention.coordinate_domain != "finite-action-word.v1"
            or intention.projection != (field,)
            or intention.action_alphabet != document.actions
            or intention.horizon is not None
        ):
            raise FiniteGroundRefused(
                "ObserverIntention does not match this Ground's weighted refinement request"
            )
        budget_value = intention.budget
    else:
        budget_value = budget or default_budget

    if len(document.data_ground.data) > budget_value.bytes_read:
        raise FiniteGroundRefused("observed source exceeds the intention byte-read budget")

    system = FiniteObservationSystem(
        states=document.states,
        actions=document.actions,
        transitions={
            (state, action): document.transitions[state][action]
            for state in document.states
            for action in document.actions
        },
        observations={state: "weighted-output" for state in document.states},
    )

    started = time.perf_counter_ns()
    try:
        refinement = refine_weighted_against_ground(
            system,
            outputs,
            initial_state=selected_initial,
            max_refinements=max_refinements,
        )
    except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as error:
        raise FiniteGroundRefused(f"Ground-guided Hankel refinement failed: {error}") from error

    output_pairs = tuple((state, outputs[state]) for state in document.states)
    result_payload = _refinement_payload(
        source_digest=document.data_ground.source.digest,
        ground_ref=document.ground.ref.to_dict(),
        field=field,
        initial_state=selected_initial,
        max_refinements=max_refinements,
        outputs=output_pairs,
        result=refinement,
    )
    output_digest = canonical_digest(
        "structural-vision.ground-guided-hankel-output.v1",
        result_payload,
    )
    representation = RepresentationRef.from_payload(
        "structural-vision.ground-guided-weighted-hankel",
        "1",
        {
            "source": document.data_ground.source.to_dict(),
            "lens": document.lens_view.contract.to_dict(),
            "field": field,
            "initial_state": selected_initial,
            "max_refinements": max_refinements,
            "model_digest": canonical_digest(
                "structural-vision.rational-wfa.v1",
                result_payload["model"],
            ),
            "status": refinement.status.value,
        },
    )
    expected_observation = {
        "kind": "ground-guided-weighted-hankel-refinement",
        "field": field,
        "initial_state": selected_initial,
        "max_refinements": max_refinements,
        "semantics": "exact-rational",
        "equivalence": "all-finite-action-words",
    }
    intention_value = intention or ObserverIntention(
        ground=document.ground.ref,
        subject=document.data_ground.source,
        task="refine-weighted-observer-against-ground",
        observation=expected_observation,
        coordinate_domain="finite-action-word.v1",
        projection=(field,),
        action_alphabet=document.actions,
        horizon=None,
        budget=budget_value,
        authority_requirements=(
            "read-source",
            "challenge-weighted-automaton-against-ground",
            "refine-hankel-prefix-suffix-window",
        ),
    )

    elapsed = time.perf_counter_ns() - started
    resources = ResourceVector(
        latency_ns=elapsed,
        bytes_read=len(document.data_ground.data),
    )
    if not resources.within(budget_value):
        raise FiniteGroundRefused("Ground-guided refinement exceeded the declared resource budget")

    epistemic_status = (
        EpistemicStatus.EXACT
        if refinement.certified
        else EpistemicStatus.UNKNOWN
    )
    required_capabilities = (
        "finite-prefix-suffix-hankel-identification",
        "all-word-difference-span-verification",
        "shortest-distinguishing-word",
        "counterexample-guided-window-expansion",
        "independent-refinement-replay",
    )
    if realizer is not None and not set(required_capabilities).issubset(set(realizer.capabilities)):
        raise FiniteGroundRefused("supplied realizer does not declare the weighted-refinement capabilities")
    realizer_value = realizer or RealizerSpec(
        "structural-vision.python-exact-rational",
        "1",
        required_capabilities,
        numerical_semantics="exact-rational",
        evidence_tier="local",
    )
    receipt = ObservationReceipt(
        source=document.data_ground.source,
        representation=representation,
        ground=document.ground.ref,
        intention=intention_value,
        realizer=realizer_value,
        status=epistemic_status,
        output_digest=output_digest,
        evidence_scope=_evidence_scope(
            refinement.status,
            selected_initial,
            refinement.last_counterexample,
        ),
        witnesses=_receipt_witnesses(refinement),
        resources=resources,
        metadata={
            "state_count": len(document.states),
            "action_count": len(document.actions),
            "field": field,
            "initial_state": selected_initial,
            "max_refinements": max_refinements,
            "refinements_used": refinement.refinements_used,
            "candidate_dimension": refinement.model.dimension,
            "candidate_closure_verified": refinement.model.closure_verified,
            "termination_status": refinement.status.value,
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
        },
    )
    result = FiniteGroundHankelRefinementResult(
        source_observation=document.source_observation,
        lens_view=document.lens_view,
        ground=document.ground,
        field=field,
        initial_state=selected_initial,
        max_refinements=max_refinements,
        system=system,
        output_values=tuple(outputs[state] for state in document.states),
        refinement=refinement,
        intention=intention_value,
        representation=representation,
        receipt=receipt,
        result_payload=result_payload,
    )
    if not result.verify(document):
        raise RuntimeError("Ground-guided Hankel result failed independent source replay")
    return result


__all__ = [
    "MAX_WEIGHTED_REFINEMENTS",
    "FiniteGroundHankelRefinementResult",
    "GroundGuidedRefinementResult",
    "GroundGuidedStatus",
    "GroundRefinementStep",
    "refine_weighted_against_ground",
    "refine_weighted_field",
]
