"""Observer-relative exact quotients formed from a DataGround JSON description."""

from __future__ import annotations

from dataclasses import dataclass
import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from .bounded_quotient import (
    FiniteHorizonObservationQuotient,
    minimize_bounded_future_observer,
)
from .contracts import (
    EpistemicStatus,
    GroundSpec,
    ObserverIntention,
    ObservationReceipt,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    canonical_bytes,
    canonical_digest,
)
from .contracts.canonical import thaw_json
from .data_ground import MAX_WINDOW, DataGround, DataLens, LensView, _value_json
from .contracts.canonical import freeze_mapping
from .models import Observation
from .quotient import (
    FiniteObservationSystem,
    FutureObservationQuotient,
    minimize_future_observer,
)

FINITE_GROUND_SCHEMA = "structural-vision.finite-transition-system.v1"
MAX_FINITE_STATES = 256
MAX_FINITE_ACTIONS = 32


class FiniteGroundRefused(ValueError):
    """A finite Ground description does not satisfy its declared contract."""


def _names(value: Any, name: str, limit: int) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not 1 <= len(value) <= limit:
        raise FiniteGroundRefused(f"{name} must contain 1..{limit} entries")
    if any(type(item) is not str or not item.strip() for item in value):
        raise FiniteGroundRefused(f"{name} entries must be non-empty strings")
    if len(value) != len(set(value)):
        raise FiniteGroundRefused(f"{name} entries must be unique")
    return value


@dataclass(frozen=True, slots=True)
class FiniteObserverResult:
    """One intention-specific quotient with source, Ground, and receipt bindings."""

    source_observation: Observation
    lens_view: LensView
    ground: GroundSpec
    intention: ObserverIntention
    system: FiniteObservationSystem
    quotient: FutureObservationQuotient | FiniteHorizonObservationQuotient
    receipt: ObservationReceipt
    quotient_payload: Mapping[str, Any]

    @property
    def state_count(self) -> int:
        return self.quotient.state_count

    @property
    def register_width(self) -> int:
        return self.quotient.register_width

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "quotient_payload", freeze_mapping(self.quotient_payload, "quotient_payload")
        )


@dataclass(frozen=True, slots=True)
class FiniteGroundDocument:
    """A source-bound finite deterministic transition system described by JSON."""

    data_ground: DataGround
    source_observation: Observation
    lens_view: LensView
    ground: GroundSpec
    states: tuple[str, ...]
    actions: tuple[str, ...]
    transitions: Mapping[str, Mapping[str, str]]
    output_fields: tuple[str, ...]
    outputs: Mapping[str, Mapping[str, Any]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "transitions",
            MappingProxyType({
                state: MappingProxyType(dict(row))
                for state, row in self.transitions.items()
            }),
        )
        object.__setattr__(
            self,
            "outputs",
            MappingProxyType({
                state: MappingProxyType(dict(row))
                for state, row in self.outputs.items()
            }),
        )

    @classmethod
    def from_data_ground(cls, data_ground: DataGround) -> "FiniteGroundDocument":
        if not isinstance(data_ground, DataGround):
            raise FiniteGroundRefused("finite Ground construction requires a DataGround")
        source_observation = data_ground.to_observation()
        lens_view = data_ground.interpret(DataLens("json"))
        document = lens_view.value
        if not isinstance(document, Mapping):
            raise FiniteGroundRefused("finite Ground JSON root must be an object")
        if document.get("schema") != FINITE_GROUND_SCHEMA:
            raise FiniteGroundRefused(f"expected schema {FINITE_GROUND_SCHEMA!r}")
        ground_id = document.get("ground_id")
        revision = document.get("revision")
        if type(ground_id) is not str or not ground_id.strip():
            raise FiniteGroundRefused("ground_id must be a non-empty string")
        if type(revision) is not str or not revision.strip():
            raise FiniteGroundRefused("revision must be a non-empty string")

        states = _names(document.get("states"), "states", MAX_FINITE_STATES)
        actions = _names(document.get("actions"), "actions", MAX_FINITE_ACTIONS)
        raw_transitions = document.get("transitions")
        raw_outputs = document.get("observations")
        if not isinstance(raw_transitions, Mapping) or set(raw_transitions) != set(states):
            raise FiniteGroundRefused("transitions must define exactly one row for every state")
        if not isinstance(raw_outputs, Mapping) or set(raw_outputs) != set(states):
            raise FiniteGroundRefused("observations must define exactly one row for every state")

        transitions: dict[str, Mapping[str, str]] = {}
        outputs: dict[str, Mapping[str, Any]] = {}
        fields: tuple[str, ...] | None = None
        for state in states:
            row = raw_transitions[state]
            if not isinstance(row, Mapping) or set(row) != set(actions):
                raise FiniteGroundRefused(f"transition row for {state!r} must define every action exactly")
            if any(type(target) is not str or target not in states for target in row.values()):
                raise FiniteGroundRefused(f"transition row for {state!r} targets an undeclared state")
            transitions[state] = dict(row)

            observation = raw_outputs[state]
            if not isinstance(observation, Mapping) or not observation:
                raise FiniteGroundRefused(f"observation row for {state!r} must be a non-empty object")
            current_fields = tuple(sorted(observation))
            if any(type(field) is not str or not field.strip() for field in current_fields):
                raise FiniteGroundRefused("observation field names must be non-empty strings")
            if fields is None:
                fields = current_fields
            elif current_fields != fields:
                raise FiniteGroundRefused("every state must declare the same observation fields")
            outputs[state] = dict(observation)

        assert fields is not None
        ground = GroundSpec(
            ground_id=ground_id,
            revision=revision,
            language="structural-vision.finite-json-ground.v1",
            state_space={
                "states": list(states),
                "actions": list(actions),
                "observation_fields": list(fields),
            },
            transitions=("total-deterministic",),
            invariants=("successors-in-state-set", "observation-fields-total"),
            observers=tuple(f"field:{field}" for field in fields),
            cost_model={"transition_model": "finite-table"},
            evidence={
                "source_ref_digest": data_ground.source.digest,
                "data_ground_digest": data_ground.digest,
                "lens_view_digest": lens_view.digest,
                "source_scope": data_ground.source.scope.value,
            },
        )
        return cls(
            data_ground=data_ground,
            source_observation=source_observation,
            lens_view=lens_view,
            ground=ground,
            states=states,
            actions=actions,
            transitions=transitions,
            output_fields=fields,
            outputs=outputs,
        )

    def observe(
        self,
        projection: Sequence[str],
        *,
        budget: ResourceVector | None = None,
        realizer: RealizerSpec | None = None,
        intention: ObserverIntention | None = None,
        horizon: int | None = None,
    ) -> FiniteObserverResult:
        """Form an exact all-future or explicitly bounded observer quotient."""
        if isinstance(projection, (str, bytes)):
            raise FiniteGroundRefused("projection must be a sequence of observation fields")
        selected = tuple(projection)
        if not selected or len(selected) != len(set(selected)):
            raise FiniteGroundRefused("projection must be non-empty and contain unique fields")
        if any(type(field) is not str or field not in self.output_fields for field in selected):
            raise FiniteGroundRefused("projection contains an undeclared observation field")

        if horizon is not None and (type(horizon) is not int or horizon < 0):
            raise FiniteGroundRefused("horizon must be a non-negative integer or None")

        if intention is not None:
            if not isinstance(intention, ObserverIntention):
                raise FiniteGroundRefused("intention must be an ObserverIntention")
            if budget is not None and budget.digest != intention.budget.digest:
                raise FiniteGroundRefused("explicit budget differs from the supplied intention budget")
            if horizon is not None and horizon != intention.horizon:
                raise FiniteGroundRefused("explicit horizon differs from the supplied intention horizon")
            budget_value = intention.budget
            requested_horizon = intention.horizon
            if requested_horizon is None:
                expected_observation = {
                    "kind": "finite-future-observation",
                    "fields": list(selected),
                    "equivalence": "all-finite-action-words",
                }
            else:
                expected_observation = {
                    "kind": "finite-horizon-future-observation",
                    "fields": list(selected),
                    "equivalence": "action-words-up-to-horizon",
                    "horizon": requested_horizon,
                }
            if (
                intention.ground.digest != self.ground.ref.digest
                or intention.subject.digest != self.data_ground.source.digest
                or intention.projection != selected
                or intention.action_alphabet != self.actions
                or intention.coordinate_domain != "finite-action-word.v1"
                or thaw_json(intention.observation) != expected_observation
            ):
                raise FiniteGroundRefused("ObserverIntention does not match this finite Ground and projection")
        else:
            budget_value = budget or ResourceVector(
                latency_ns=60_000_000_000,
                compute_ops=10_000_000,
                memory_bytes=64 * 1024 * 1024,
                bytes_read=MAX_WINDOW,
                communication_bytes=0,
                verification_ops=10_000_000,
                recovery_ops=1_000_000,
            )
            requested_horizon = horizon
        if len(self.data_ground.data) > budget_value.bytes_read:
            raise FiniteGroundRefused("observed source exceeds the intention byte-read budget")

        started = time.perf_counter_ns()
        projected: dict[str, str] = {}
        for state in self.states:
            value = [_value_json(self.outputs[state][field]) for field in selected]
            projected[state] = canonical_bytes(value).decode("utf-8")

        system = FiniteObservationSystem(
            states=self.states,
            actions=self.actions,
            transitions={
                (state, action): self.transitions[state][action]
                for state in self.states
                for action in self.actions
            },
            observations=projected,
        )
        quotient = (
            minimize_future_observer(system)
            if requested_horizon is None
            else minimize_bounded_future_observer(system, requested_horizon)
        )

        witnesses: list[str] = []
        witness_records: list[dict[str, Any]] = []
        for left_index, left in enumerate(quotient.representatives):
            for right in quotient.representatives[left_index + 1:]:
                word = quotient.distinguishing_word(system, left, right)
                if word is None:
                    raise RuntimeError("distinct quotient classes lack a distinguishing word")
                witness_record = {"left": left, "right": right, "word": list(word)}
                witness_records.append(witness_record)
                witnesses.append(canonical_digest(
                    "structural-vision.distinguishing-word.v1",
                    witness_record,
                ))

        representation_payload = {
            "source": self.data_ground.source.to_dict(),
            "lens": self.lens_view.contract.to_dict(),
            "projection": list(selected),
            "outputs": projected,
        }
        if requested_horizon is not None:
            representation_payload["horizon"] = requested_horizon
        representation = RepresentationRef.from_payload(
            (
                "structural-vision.finite-projected-observation"
                if requested_horizon is None
                else "structural-vision.finite-horizon-projected-observation"
            ),
            "1",
            representation_payload,
        )

        intention_observation = expected_observation if intention is not None else (
            {
                "kind": "finite-future-observation",
                "fields": list(selected),
                "equivalence": "all-finite-action-words",
            }
            if requested_horizon is None
            else {
                "kind": "finite-horizon-future-observation",
                "fields": list(selected),
                "equivalence": "action-words-up-to-horizon",
                "horizon": requested_horizon,
            }
        )
        intention_value = intention or ObserverIntention(
            ground=self.ground.ref,
            subject=self.data_ground.source,
            task=(
                "minimize-future-observer"
                if requested_horizon is None
                else "minimize-finite-horizon-observer"
            ),
            observation=intention_observation,
            coordinate_domain="finite-action-word.v1",
            projection=selected,
            action_alphabet=self.actions,
            horizon=requested_horizon,
            budget=budget_value,
            authority_requirements=("read-source", "form-exact-finite-quotient"),
        )
        if requested_horizon is None:
            result_payload = {
                "schema": "structural-vision.finite-observer-result.v1",
                "source_ref_digest": self.data_ground.source.digest,
                "ground_ref": self.ground.ref.to_dict(),
                "projection": list(selected),
                "block_of": [[state, quotient.block_of[state]] for state in self.states],
                "representatives": list(quotient.representatives),
                "observations": list(quotient.observations),
                "transitions": [list(row) for row in quotient.transitions],
                "actions": list(quotient.actions),
                "refinement_rounds": quotient.refinement_rounds,
                "state_count": quotient.state_count,
                "register_width": quotient.register_width,
            }
            digest_domain = "structural-vision.finite-observer-output.v1"
        else:
            result_payload = {
                "schema": "structural-vision.finite-horizon-observer-result.v1",
                "source_ref_digest": self.data_ground.source.digest,
                "ground_ref": self.ground.ref.to_dict(),
                "projection": list(selected),
                "requested_horizon": quotient.horizon,
                "effective_horizon": quotient.effective_horizon,
                "partitions": [
                    {
                        "remaining_horizon": index,
                        "block_of": [
                            [state, partition[state]] for state in self.states
                        ],
                        "representatives": list(representatives),
                        "observations": list(observations),
                    }
                    for index, (partition, representatives, observations) in enumerate(
                        zip(
                            quotient.partitions,
                            quotient.representatives_by_horizon,
                            quotient.observations_by_horizon,
                        )
                    )
                ],
                "transition_target_horizon": quotient.transition_target_horizon,
                "transitions_to_previous": [
                    list(row) for row in quotient.transitions_to_previous
                ],
                "actions": list(quotient.actions),
                "witnesses": witness_records,
                "state_count": quotient.state_count,
                "register_width": quotient.register_width,
            }
            digest_domain = "structural-vision.finite-horizon-observer-output.v1"
        output_digest = canonical_digest(digest_domain, result_payload)
        elapsed = time.perf_counter_ns() - started
        measured_resources = ResourceVector(
            latency_ns=elapsed,
            bytes_read=len(self.data_ground.data),
        )
        if not measured_resources.within(budget_value):
            raise FiniteGroundRefused("observer execution exceeded the declared resource budget")
        realizer_operations = (
            ("finite-future-quotient", "shortest-distinguishing-words", "replay-verification")
            if requested_horizon is None
            else (
                "finite-horizon-future-quotient",
                "shortest-bounded-distinguishing-words",
                "layered-transition-verification",
                "replay-verification",
            )
        )
        realizer = realizer or RealizerSpec(
            "structural-vision.python-reference",
            "1",
            realizer_operations,
            numerical_semantics="exact-discrete",
            evidence_tier="local",
        )
        receipt_metadata = {
            "state_count": len(self.states),
            "action_count": len(self.actions),
            "quotient_state_count": quotient.state_count,
            "witness_pair_count": len(witnesses),
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
        }
        if requested_horizon is not None:
            receipt_metadata["requested_horizon"] = requested_horizon
            receipt_metadata["effective_horizon"] = quotient.effective_horizon
            receipt_metadata["transition_target_horizon"] = quotient.transition_target_horizon
        receipt = ObservationReceipt(
            source=self.data_ground.source,
            representation=representation,
            ground=self.ground.ref,
            intention=intention_value,
            realizer=realizer,
            status=(
                EpistemicStatus.EXACT
                if requested_horizon is None
                else EpistemicStatus.BOUNDED
            ),
            output_digest=output_digest,
            evidence_scope=(
                "complete-finite-total-deterministic-system"
                if requested_horizon is None
                else (
                    "complete-finite-total-deterministic-system;"
                    f"action-word-length-at-most={requested_horizon}"
                )
            ),
            witnesses=tuple(witnesses),
            resources=measured_resources,
            metadata=receipt_metadata,
        )
        if not quotient.verify(system) or not receipt.verify():
            raise RuntimeError("finite observer result failed independent verification")
        return FiniteObserverResult(
            source_observation=self.source_observation,
            lens_view=self.lens_view,
            ground=self.ground,
            intention=intention_value,
            system=system,
            quotient=quotient,
            receipt=receipt,
            quotient_payload=result_payload,
        )


    def observe_weighted(
        self,
        field: str,
        *,
        budget: ResourceVector | None = None,
        realizer: RealizerSpec | None = None,
        intention: ObserverIntention | None = None,
    ):
        """Form an exact rational all-future residual realization for one scalar field."""
        from .weighted_ground import observe_weighted_field

        return observe_weighted_field(
            self,
            field,
            budget=budget,
            realizer=realizer,
            intention=intention,
        )


    def refine_weighted(
        self,
        field: str,
        *,
        initial_state: str | None = None,
        max_refinements: int = 16,
        budget: ResourceVector | None = None,
        realizer: RealizerSpec | None = None,
        intention: ObserverIntention | None = None,
    ):
        """Identify and all-word challenge a rational weighted observer for one field."""
        from .ground_refinement import refine_weighted_field

        return refine_weighted_field(
            self,
            field,
            initial_state=initial_state,
            max_refinements=max_refinements,
            budget=budget,
            realizer=realizer,
            intention=intention,
        )
