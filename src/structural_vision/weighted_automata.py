"""Exact rational finite-prefix/suffix weighted automata.

A finite Hankel window determines a candidate weighted automaton (WFA).
This module constructs that candidate with exact Fraction arithmetic and
records the finite transition-closure checks induced by the selected basis.
The candidate is only a hypothesis: all-word equivalence is a separate
operation in weighted_equivalence.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Hashable, Mapping, Sequence

from .weighted_observer import (
    Matrix,
    Vector,
    _dot,
    _exact_scalar,
    _matrix_multiply,
    _rank,
    _solve_full_column_rank,
)

Word = tuple[Hashable, ...]
WeightFunction = Callable[[Word], object]


def _weight_value(weight: WeightFunction, word: Word) -> Fraction:
    return _exact_scalar(weight(word))


def _unique_words(
    words: Sequence[Word],
    alphabet: tuple[Hashable, ...],
) -> tuple[Word, ...]:
    allowed = set(alphabet)
    result: list[Word] = []
    seen: set[Word] = set()
    for raw in words:
        word = tuple(raw)
        try:
            if any(symbol not in allowed for symbol in word):
                raise ValueError("word contains a symbol outside the declared alphabet")
            if word not in seen:
                seen.add(word)
                result.append(word)
        except TypeError as error:
            raise ValueError("word symbols must be hashable and belong to the alphabet") from error
    return tuple(result)


def _row_multiply(
    row: Sequence[Fraction],
    matrix: Matrix,
) -> Vector:
    if not matrix:
        if row:
            raise ValueError("row vector and matrix dimensions do not compose")
        return ()
    if len(row) != len(matrix):
        raise ValueError("row vector and matrix dimensions do not compose")
    columns = len(matrix[0])
    if any(len(item) != columns for item in matrix):
        raise ValueError("matrix must be rectangular")
    return tuple(
        sum(
            (Fraction(row[index]) * Fraction(matrix[index][column])
             for index in range(len(row))),
            Fraction(0),
        )
        for column in range(columns)
    )


def _inverse(matrix: Matrix) -> Matrix:
    dimension = len(matrix)
    if dimension == 0:
        return ()
    if any(len(row) != dimension for row in matrix):
        raise ValueError("basis minor must be square")
    inverse_columns: list[Vector] = []
    for column in range(dimension):
        rhs = tuple(
            Fraction(1) if row == column else Fraction(0)
            for row in range(dimension)
        )
        solution = _solve_full_column_rank(matrix, rhs)
        if solution is None:
            raise ValueError("basis minor is singular")
        inverse_columns.append(solution)
    return tuple(
        tuple(inverse_columns[column][row] for column in range(dimension))
        for row in range(dimension)
    )


def _independent_row_indices(
    matrix: Matrix,
    *,
    ncols: int,
) -> tuple[int, ...]:
    selected: list[int] = []
    current_rank = 0
    for index, _row in enumerate(matrix):
        candidate = tuple(matrix[item] for item in selected + [index])
        next_rank = _rank(candidate, ncols=ncols)
        if next_rank > current_rank:
            selected.append(index)
            current_rank = next_rank
    return tuple(selected)


def _independent_column_indices(
    matrix: Matrix,
    *,
    ncols: int,
) -> tuple[int, ...]:
    if not matrix:
        return ()
    selected: list[int] = []
    current_rank = 0
    for column in range(ncols):
        candidate = tuple(
            tuple(row[index] for index in selected + [column])
            for row in matrix
        )
        next_rank = _rank(candidate, ncols=len(selected) + 1)
        if next_rank > current_rank:
            selected.append(column)
            current_rank = next_rank
    return tuple(selected)


@dataclass(frozen=True, slots=True)
class HankelTransitionWitness:
    """One sampled prefix/action transition check in basis coordinates."""

    prefix: Word
    symbol: Hashable
    predicted_state: Vector
    observed_state: Vector

    @property
    def exact(self) -> bool:
        return self.predicted_state == self.observed_state

    def to_dict(self) -> dict[str, object]:
        return {
            "prefix": list(self.prefix),
            "symbol": self.symbol,
            "predicted_state": [f"{x.numerator}/{x.denominator}" for x in self.predicted_state],
            "observed_state": [f"{x.numerator}/{x.denominator}" for x in self.observed_state],
            "exact": self.exact,
        }


@dataclass(frozen=True, slots=True)
class RationalWFA:
    """A finite-dimensional rational weighted automaton candidate.

    The row vector initial_state is multiplied by each transition matrix in
    word order, then paired with final_state. A finite Hankel basis is only
    candidate evidence; use the all-word verifier before claiming equivalence
    with a Ground.
    """

    alphabet: tuple[Hashable, ...]
    prefixes: tuple[Word, ...]
    suffixes: tuple[Word, ...]
    basis_prefixes: tuple[Word, ...]
    basis_suffixes: tuple[Word, ...]
    hankel_matrix: Matrix
    core_matrix: Matrix
    initial_state: Vector
    transitions: tuple[tuple[Hashable, Matrix], ...]
    final_state: Vector
    observed_rank: int
    closure_witnesses: tuple[HankelTransitionWitness, ...]

    @property
    def dimension(self) -> int:
        return self.observed_rank

    @property
    def transition_map(self) -> Mapping[Hashable, Matrix]:
        return dict(self.transitions)

    @property
    def closure_verified(self) -> bool:
        return all(witness.exact for witness in self.closure_witnesses)

    def predict(self, word: Sequence[Hashable]) -> Fraction:
        state = self.initial_state
        transition_map = self.transition_map
        for symbol in tuple(word):
            if symbol not in transition_map:
                raise ValueError(f"symbol {symbol!r} is outside the WFA alphabet")
            state = _row_multiply(state, transition_map[symbol])
        return _dot(state, self.final_state)

    def verify_structure(self) -> bool:
        """Validate the WFA's own exact rational shape and basis declarations.

        This check is intentionally independent of any Ground oracle. A WFA
        learned from another sample or another initial state is still a valid
        candidate to challenge against this Ground.
        """
        try:
            if len(set(self.alphabet)) != len(self.alphabet):
                return False
            if _unique_words(self.prefixes, self.alphabet) != self.prefixes:
                return False
            if _unique_words(self.suffixes, self.alphabet) != self.suffixes:
                return False
            if () not in self.prefixes or () not in self.suffixes:
                return False
            if len(self.hankel_matrix) != len(self.prefixes):
                return False
            if any(len(row) != len(self.suffixes) for row in self.hankel_matrix):
                return False
            if any(
                not isinstance(value, Fraction)
                for row in self.hankel_matrix
                for value in row
            ):
                return False
            if _rank(self.hankel_matrix, ncols=len(self.suffixes)) != self.dimension:
                return False
            if (
                len(self.basis_prefixes) != self.dimension
                or len(self.basis_suffixes) != self.dimension
                or len(self.initial_state) != self.dimension
                or len(self.final_state) != self.dimension
            ):
                return False
            if (
                len(set(self.basis_prefixes)) != len(self.basis_prefixes)
                or len(set(self.basis_suffixes)) != len(self.basis_suffixes)
                or any(word not in self.prefixes for word in self.basis_prefixes)
                or any(word not in self.suffixes for word in self.basis_suffixes)
            ):
                return False
            prefix_index = {word: index for index, word in enumerate(self.prefixes)}
            suffix_index = {word: index for index, word in enumerate(self.suffixes)}
            expected_core = tuple(
                tuple(
                    self.hankel_matrix[prefix_index[prefix]][suffix_index[suffix]]
                    for suffix in self.basis_suffixes
                )
                for prefix in self.basis_prefixes
            )
            if self.core_matrix != expected_core:
                return False
            if self.dimension and _rank(
                self.core_matrix, ncols=self.dimension
            ) != self.dimension:
                return False
            if any(
                not isinstance(value, Fraction)
                for value in self.initial_state + self.final_state
            ):
                return False
            if tuple(action for action, _matrix in self.transitions) != self.alphabet:
                return False
            for _action, matrix in self.transitions:
                if (
                    len(matrix) != self.dimension
                    or any(len(row) != self.dimension for row in matrix)
                    or any(
                        not isinstance(value, Fraction)
                        for row in matrix
                        for value in row
                    )
                ):
                    return False
            expected_pairs = tuple(
                (prefix, symbol)
                for prefix in self.prefixes
                for symbol in self.alphabet
            )
            if len(self.closure_witnesses) != len(expected_pairs):
                return False
            for witness, (prefix, symbol) in zip(
                self.closure_witnesses, expected_pairs
            ):
                if (
                    not isinstance(witness, HankelTransitionWitness)
                    or witness.prefix != prefix
                    or witness.symbol != symbol
                    or len(witness.predicted_state) != self.dimension
                    or len(witness.observed_state) != self.dimension
                    or any(
                        not isinstance(value, Fraction)
                        for value in witness.predicted_state + witness.observed_state
                    )
                ):
                    return False
            return True
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False

    def verify(
        self,
        weight: WeightFunction,
        *,
        test_words: Sequence[Word] = (),
    ) -> bool:
        """Reconstruct the same finite candidate and optionally replay words.

        A false closure_verified flag does not invalidate the candidate: it
        means the supplied finite prefix set exposed a transition-closure
        counterexample. That is precisely the signal the Ground-guided learner
        uses to expand its prefix/suffix window.
        """
        if not self.verify_structure():
            return False
        try:
            rebuilt = _build_rational_wfa_unchecked(
                self.alphabet,
                self.prefixes,
                self.suffixes,
                weight,
            )
            if self != rebuilt:
                return False
            return all(
                self.predict(word) == _weight_value(weight, tuple(word))
                for word in test_words
            )
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False


def _build_rational_wfa_unchecked(
    alphabet: Sequence[Hashable],
    prefixes: Sequence[Word],
    suffixes: Sequence[Word],
    weight: WeightFunction,
) -> RationalWFA:
    """Build a canonical WFA candidate from an exact finite Hankel window.

    The finite matrix is H[p,s] = weight(p+s). Empty prefix and suffix are
    mandatory. The selected independent rows and columns determine a
    nonsingular square core minor; all inversions and induced matrices are
    computed exactly over Q.
    """
    alphabet_tuple = tuple(alphabet)
    try:
        if len(set(alphabet_tuple)) != len(alphabet_tuple):
            raise ValueError("alphabet symbols must be unique")
    except TypeError as error:
        raise ValueError("alphabet symbols must be hashable") from error

    prefix_words = _unique_words(prefixes, alphabet_tuple)
    suffix_words = _unique_words(suffixes, alphabet_tuple)
    if () not in prefix_words or () not in suffix_words:
        raise ValueError("prefix and suffix sets must contain the empty word")
    if not prefix_words or not suffix_words:
        raise ValueError("finite Hankel window must have non-empty prefix and suffix sets")

    hankel = tuple(
        tuple(
            _weight_value(weight, prefix + suffix)
            for suffix in suffix_words
        )
        for prefix in prefix_words
    )
    observed_rank = _rank(hankel, ncols=len(suffix_words))
    row_indices = _independent_row_indices(hankel, ncols=len(suffix_words))
    column_indices = _independent_column_indices(hankel, ncols=len(suffix_words))
    if len(row_indices) != observed_rank or len(column_indices) != observed_rank:
        raise RuntimeError("Hankel basis extraction did not recover the sampled rank")

    basis_prefixes = tuple(prefix_words[index] for index in row_indices)
    basis_suffixes = tuple(suffix_words[index] for index in column_indices)
    core = tuple(
        tuple(hankel[row][column] for column in column_indices)
        for row in row_indices
    )
    inverse = _inverse(core)

    empty_prefix_row = tuple(
        _weight_value(weight, suffix)
        for suffix in basis_suffixes
    )
    initial_state = _row_multiply(empty_prefix_row, inverse)
    final_state = tuple(
        _weight_value(weight, prefix)
        for prefix in basis_prefixes
    )

    transitions: list[tuple[Hashable, Matrix]] = []
    for symbol in alphabet_tuple:
        extension = tuple(
            tuple(
                _weight_value(weight, prefix + (symbol,) + suffix)
                for suffix in basis_suffixes
            )
            for prefix in basis_prefixes
        )
        induced = (
            _matrix_multiply(extension, inverse, right_ncols=observed_rank)
            if observed_rank
            else ()
        )
        transitions.append((symbol, induced))

    transition_map = dict(transitions)
    inverse_by_prefix: dict[Word, Vector] = {}
    for prefix in prefix_words:
        row = tuple(
            _weight_value(weight, prefix + suffix)
            for suffix in basis_suffixes
        )
        inverse_by_prefix[prefix] = _row_multiply(row, inverse)

    witnesses: list[HankelTransitionWitness] = []
    for prefix in prefix_words:
        for symbol in alphabet_tuple:
            observed_row = tuple(
                _weight_value(weight, prefix + (symbol,) + suffix)
                for suffix in basis_suffixes
            )
            observed_state = _row_multiply(observed_row, inverse)
            predicted_state = _row_multiply(
                inverse_by_prefix[prefix],
                transition_map[symbol],
            )
            witnesses.append(
                HankelTransitionWitness(
                    prefix,
                    symbol,
                    predicted_state,
                    observed_state,
                )
            )

    result = RationalWFA(
        alphabet=alphabet_tuple,
        prefixes=prefix_words,
        suffixes=suffix_words,
        basis_prefixes=basis_prefixes,
        basis_suffixes=basis_suffixes,
        hankel_matrix=hankel,
        core_matrix=core,
        initial_state=initial_state,
        transitions=tuple(transitions),
        final_state=final_state,
        observed_rank=observed_rank,
        closure_witnesses=tuple(witnesses),
    )
    return result


def build_rational_wfa(
    alphabet: Sequence[Hashable],
    prefixes: Sequence[Word],
    suffixes: Sequence[Word],
    weight: WeightFunction,
) -> RationalWFA:
    """Build a finite candidate and independently replay its window identity."""
    result = _build_rational_wfa_unchecked(alphabet, prefixes, suffixes, weight)
    if not result.verify(weight):
        raise RuntimeError("constructed rational WFA failed finite-window replay")
    return result


__all__ = [
    "HankelTransitionWitness",
    "RationalWFA",
    "WeightFunction",
    "Word",
    "build_rational_wfa",
]
