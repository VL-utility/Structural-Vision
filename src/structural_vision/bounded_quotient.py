"""Exact finite-horizon future-observation quotients.

A horizon-h class preserves the current observation and every observation
reachable by action words of length at most h. Unlike the all-future quotient,
a finite-horizon class is generally not closed under transitions at the same
horizon. Its transition rows therefore target the quotient for horizon h-1.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Hashable, Mapping

from .quotient import FiniteObservationSystem


@dataclass(frozen=True, slots=True)
class FiniteHorizonObservationQuotient:
    """A layered quotient with an explicit finite observation horizon.

    partitions[k] is the equivalence partition for all action words of
    length at most k. The stored layers stop when refinement reaches a fixed
    point; effective_horizon records that depth. If the requested horizon
    is larger, the fixed-point partition is reused without pretending the
    caller requested an all-horizon observation.

    transitions_to_previous maps representatives in the requested top
    layer to block IDs in the layer for horizon - 1. This is deliberately
    not a same-layer transition table: finite-horizon equivalence is not
    generally a transition congruence.
    """

    horizon: int
    effective_horizon: int
    partitions: tuple[Mapping[Hashable, int], ...]
    representatives_by_horizon: tuple[tuple[Hashable, ...], ...]
    observations_by_horizon: tuple[tuple[Hashable, ...], ...]
    transitions_to_previous: tuple[tuple[int, ...], ...]
    transition_target_horizon: int | None
    actions: tuple[Hashable, ...]

    def __post_init__(self) -> None:
        if type(self.horizon) is not int or self.horizon < 0:
            raise ValueError("horizon must be a non-negative integer")
        if type(self.effective_horizon) is not int or self.effective_horizon < 0:
            raise ValueError("effective_horizon must be a non-negative integer")
        partitions = tuple(
            MappingProxyType(dict(partition)) for partition in self.partitions
        )
        representatives = tuple(
            tuple(values) for values in self.representatives_by_horizon
        )
        observations = tuple(
            tuple(values) for values in self.observations_by_horizon
        )
        transitions = tuple(
            tuple(row) for row in self.transitions_to_previous
        )
        actions = tuple(self.actions)
        if not partitions or len(partitions) != self.effective_horizon + 1:
            raise ValueError("partitions must contain every stored refinement layer")
        if not (
            len(representatives) == len(partitions)
            and len(observations) == len(partitions)
        ):
            raise ValueError("representative and observation layers must match partitions")
        if self.horizon == 0:
            if self.transition_target_horizon is not None or transitions:
                raise ValueError("horizon zero has no transition-to-previous layer")
        elif self.transition_target_horizon != self.horizon - 1:
            raise ValueError("transition target must be the immediately previous horizon")
        object.__setattr__(self, "partitions", partitions)
        object.__setattr__(self, "representatives_by_horizon", representatives)
        object.__setattr__(self, "observations_by_horizon", observations)
        object.__setattr__(self, "transitions_to_previous", transitions)
        object.__setattr__(self, "actions", actions)

    @property
    def block_of(self) -> Mapping[Hashable, int]:
        """The partition for the requested horizon (or its fixed-point layer)."""
        return self.partitions[-1]

    @property
    def representatives(self) -> tuple[Hashable, ...]:
        return self.representatives_by_horizon[-1]

    @property
    def observations(self) -> tuple[Hashable, ...]:
        return self.observations_by_horizon[-1]

    @property
    def state_count(self) -> int:
        return len(self.representatives)

    @property
    def register_width(self) -> int:
        return max(0, (self.state_count - 1).bit_length())

    def distinguishing_word(
        self,
        source: FiniteObservationSystem,
        left: Hashable,
        right: Hashable,
    ) -> tuple[Hashable, ...] | None:
        """Return a shortest distinguishing word of length at most horizon."""
        if left not in source.states or right not in source.states:
            raise KeyError("both states must belong to the source system")
        queue = deque([(left, right, ())])
        visited = {(left, right)}
        while queue:
            first, second, word = queue.popleft()
            if source.observations[first] != source.observations[second]:
                return word
            if len(word) >= self.horizon:
                continue
            for action in source.actions:
                pair = (
                    source.transitions[(first, action)],
                    source.transitions[(second, action)],
                )
                if pair not in visited:
                    visited.add(pair)
                    queue.append((pair[0], pair[1], word + (action,)))
        return None

    def verify(self, source: FiniteObservationSystem) -> bool:
        """Recompute all partitions and layered transitions from the source."""
        try:
            expected = _build_layers(source, self.horizon)
        except (KeyError, TypeError, ValueError):
            return False
        return (
            self.effective_horizon == expected[0]
            and tuple(dict(value) for value in self.partitions) == expected[1]
            and self.representatives_by_horizon == expected[2]
            and self.observations_by_horizon == expected[3]
            and self.transitions_to_previous == expected[4]
            and self.transition_target_horizon == expected[5]
            and self.actions == source.actions
        )


def _initial_partition(
    source: FiniteObservationSystem,
) -> dict[Hashable, int]:
    labels_by_observation: dict[Hashable, int] = {}
    labels: dict[Hashable, int] = {}
    for state in source.states:
        observation = source.observations[state]
        if observation not in labels_by_observation:
            labels_by_observation[observation] = len(labels_by_observation)
        labels[state] = labels_by_observation[observation]
    return labels


def _refine_once(
    source: FiniteObservationSystem,
    labels: Mapping[Hashable, int],
) -> dict[Hashable, int]:
    signatures: dict[tuple[Hashable, tuple[int, ...]], int] = {}
    refined: dict[Hashable, int] = {}
    for state in source.states:
        signature = (
            source.observations[state],
            tuple(
                labels[source.transitions[(state, action)]]
                for action in source.actions
            ),
        )
        if signature not in signatures:
            signatures[signature] = len(signatures)
        refined[state] = signatures[signature]
    return refined


def _representatives(
    source: FiniteObservationSystem,
    labels: Mapping[Hashable, int],
) -> tuple[Hashable, ...]:
    count = len(set(labels.values()))
    representatives: list[Hashable | None] = [None] * count
    for state in source.states:
        representatives[labels[state]] = state
    return tuple(representatives)


def _build_layers(
    source: FiniteObservationSystem,
    horizon: int,
) -> tuple[
    int,
    tuple[dict[Hashable, int], ...],
    tuple[tuple[Hashable, ...], ...],
    tuple[tuple[Hashable, ...], ...],
    tuple[tuple[int, ...], ...],
    int | None,
]:
    if type(horizon) is not int or horizon < 0:
        raise ValueError("horizon must be a non-negative integer")

    layers = [_initial_partition(source)]
    for _ in range(horizon):
        refined = _refine_once(source, layers[-1])
        # The partition sequence is monotone. Once a canonical layer repeats,
        # every later layer is identical, so large requested horizons are safe.
        if refined == layers[-1]:
            break
        layers.append(refined)

    effective_horizon = len(layers) - 1
    representatives = tuple(
        _representatives(source, labels) for labels in layers
    )
    observations = tuple(
        tuple(source.observations[state] for state in states)
        for states in representatives
    )

    target_horizon = horizon - 1 if horizon > 0 else None
    if target_horizon is None:
        transitions: tuple[tuple[int, ...], ...] = ()
    else:
        target_layer = min(target_horizon, effective_horizon)
        target_labels = layers[target_layer]
        transitions = tuple(
            tuple(
                target_labels[source.transitions[(state, action)]]
                for action in source.actions
            )
            for state in representatives[-1]
        )

    return (
        effective_horizon,
        tuple(layers),
        representatives,
        observations,
        transitions,
        target_horizon,
    )


def minimize_bounded_future_observer(
    source: FiniteObservationSystem,
    horizon: int,
) -> FiniteHorizonObservationQuotient:
    """Build the exact quotient for all future action words up to horizon.

    The partition is refined one action step at a time. A stored transition
    from the top layer targets the previous-horizon partition, not the top
    partition, unless refinement has already stabilized.
    """
    if not isinstance(source, FiniteObservationSystem):
        raise TypeError("source must be a FiniteObservationSystem")
    (
        effective_horizon,
        partitions,
        representatives,
        observations,
        transitions,
        target_horizon,
    ) = _build_layers(source, horizon)
    result = FiniteHorizonObservationQuotient(
        horizon=horizon,
        effective_horizon=effective_horizon,
        partitions=partitions,
        representatives_by_horizon=representatives,
        observations_by_horizon=observations,
        transitions_to_previous=transitions,
        transition_target_horizon=target_horizon,
        actions=source.actions,
    )
    if not result.verify(source):
        raise RuntimeError("generated finite-horizon quotient failed replay")
    return result
