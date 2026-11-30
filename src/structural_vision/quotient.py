"""Exact future-observation quotients for finite deterministic systems.

This is the discrete exact counterpart to the approximate latent-stream path.
States merge only when their present observations and all future observations
agree under every action.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Hashable, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class FiniteObservationSystem:
    states: tuple[Hashable, ...]
    actions: tuple[Hashable, ...]
    transitions: Mapping[tuple[Hashable, Hashable], Hashable]
    observations: Mapping[Hashable, Hashable]

    def __post_init__(self) -> None:
        if len(set(self.states)) != len(self.states):
            raise ValueError("states must be unique")
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must be unique")
        if set(self.observations) != set(self.states):
            raise ValueError("every state needs exactly one observation")
        for state in self.states:
            hash(self.observations[state])
            for action in self.actions:
                key = (state, action)
                if key not in self.transitions:
                    raise ValueError("transition system must be total")
                if self.transitions[key] not in self.states:
                    raise ValueError("transition target is not a declared state")


@dataclass(frozen=True, slots=True)
class FutureObservationQuotient:
    block_of: Mapping[Hashable, int]
    representatives: tuple[Hashable, ...]
    observations: tuple[Hashable, ...]
    transitions: tuple[tuple[int, ...], ...]
    actions: tuple[Hashable, ...]
    refinement_rounds: int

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
        """Return a shortest action word whose resulting observations differ."""
        if left not in source.states or right not in source.states:
            raise KeyError("both states must belong to the source system")
        queue = deque([(left, right, ())])
        visited = {(left, right)}
        while queue:
            first, second, word = queue.popleft()
            if source.observations[first] != source.observations[second]:
                return word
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
        try:
            expected, rounds = _refine(source)
            representatives = _representatives(source.states, expected)
            observations = tuple(
                source.observations[state] for state in representatives
            )
            transitions = tuple(
                tuple(
                    expected[source.transitions[(state, action)]]
                    for action in source.actions
                )
                for state in representatives
            )
        except (KeyError, TypeError, ValueError):
            return False
        return (
            dict(self.block_of) == expected
            and self.representatives == representatives
            and self.observations == observations
            and self.transitions == transitions
            and self.actions == source.actions
            and self.refinement_rounds == rounds
        )


def _refine(
    source: FiniteObservationSystem,
) -> tuple[dict[Hashable, int], int]:
    labels_by_observation: dict[Hashable, int] = {}
    labels: dict[Hashable, int] = {}
    for state in source.states:
        observation = source.observations[state]
        if observation not in labels_by_observation:
            labels_by_observation[observation] = len(labels_by_observation)
        labels[state] = labels_by_observation[observation]

    rounds = 0
    while source.states:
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
        rounds += 1
        if len(set(refined.values())) == len(set(labels.values())):
            labels = refined
            break
        labels = refined
    return labels, rounds


def _representatives(
    states: Sequence[Hashable],
    block_of: Mapping[Hashable, int],
) -> tuple[Hashable, ...]:
    count = len(set(block_of.values()))
    representatives: list[Hashable | None] = [None] * count
    for state in states:
        representatives[block_of[state]] = state
    return tuple(representatives)


def minimize_future_observer(
    source: FiniteObservationSystem,
) -> FutureObservationQuotient:
    """Build and replay-check the coarsest future-observation quotient."""
    blocks, rounds = _refine(source)
    representatives = _representatives(source.states, blocks)
    observations = tuple(
        source.observations[state] for state in representatives
    )
    transitions = tuple(
        tuple(
            blocks[source.transitions[(state, action)]]
            for action in source.actions
        )
        for state in representatives
    )
    result = FutureObservationQuotient(
        block_of=blocks,
        representatives=representatives,
        observations=observations,
        transitions=transitions,
        actions=source.actions,
        refinement_rounds=rounds,
    )
    if not result.verify(source):
        raise RuntimeError("generated future-observation quotient failed replay")
    return result
