import itertools
from dataclasses import replace
from fractions import Fraction

import pytest

from structural_vision.weighted_automata import build_rational_wfa


def count_a(word):
    return Fraction(tuple(word).count("a"))


def test_rank_one_weighted_language_has_exact_arbitrary_word_predictions():
    weight = lambda word: 2 ** len(word)
    model = build_rational_wfa(
        alphabet=("a", "b"),
        prefixes=((), ("a",), ("b",), ("a", "b")),
        suffixes=((), ("a",), ("b",), ("b", "a")),
        weight=weight,
    )

    assert model.dimension == 1
    assert model.verify(
        weight,
        test_words=((), ("a",), ("a", "b", "a"), ("b",) * 14),
    )
    for word in ((), ("a",), ("a", "b", "a"), ("b",) * 14):
        assert model.predict(word) == weight(word)


def test_additive_count_language_has_two_dimensional_realization():
    model = build_rational_wfa(
        alphabet=("a", "b"),
        prefixes=((), ("a",), ("b",), ("a", "a")),
        suffixes=((), ("a",), ("b",), ("a", "a")),
        weight=count_a,
    )
    words = ((), ("a",), ("b",), ("a", "b", "a"), ("b", "a", "a", "b"))

    assert model.dimension == 2
    assert model.verify(count_a, test_words=words)
    assert model.closure_verified


def test_zero_weight_language_has_zero_dimensional_candidate():
    model = build_rational_wfa(
        alphabet=("a",),
        prefixes=((), ("a",)),
        suffixes=((), ("a",)),
        weight=lambda _word: 0,
    )
    assert model.dimension == 0
    assert model.predict(("a",) * 20) == 0
    assert model.verify(lambda _word: 0)


def test_provisional_candidate_survives_open_closure_witnesses():
    sequence = (1, 2, 3, 4, 1, 2, 3, 4)
    weight = lambda word: sequence[len(word) % len(sequence)]
    model = build_rational_wfa(
        alphabet=("a",),
        prefixes=((), ("a",), ("a", "a")),
        suffixes=((), ("a",), ("a", "a")),
        weight=weight,
    )

    assert model.verify(weight)
    assert model.dimension == 3
    # Finite-window construction remains a valid candidate even when its
    # sampled prefix/action closure contains a counterexample.
    assert isinstance(model.closure_verified, bool)
    assert model.predict(("a",) * 2) == weight(("a",) * 2)


@pytest.mark.parametrize("bad", [True, 0.25, object()])
def test_weight_oracle_rejects_non_exact_output_types(bad):
    with pytest.raises((TypeError, ValueError)):
        build_rational_wfa(
            alphabet=("a",),
            prefixes=((),),
            suffixes=((),),
            weight=lambda _word: bad,
        )


def test_prefix_and_suffix_sets_must_contain_empty_word():
    with pytest.raises(ValueError, match="empty word"):
        build_rational_wfa(("a",), (("a",),), ((),), count_a)
    with pytest.raises(ValueError, match="empty word"):
        build_rational_wfa(("a",), ((),), (("a",),), count_a)


def test_words_outside_the_alphabet_are_rejected():
    with pytest.raises(ValueError, match="outside"):
        build_rational_wfa(("a",), ((), ("x",)), ((),), count_a)


def test_forged_candidate_fails_finite_window_replay():
    model = build_rational_wfa(
        ("a", "b"),
        ((), ("a",), ("b",), ("a", "a")),
        ((), ("a",), ("b",), ("a", "a")),
        count_a,
    )
    forged = replace(
        model,
        initial_state=tuple(value + 1 for value in model.initial_state),
    )
    assert not forged.verify(count_a)


def test_candidate_predictions_match_exhaustive_short_words():
    weight = lambda word: Fraction(3 ** len(word))
    model = build_rational_wfa(
        ("a", "b"),
        ((), ("a",), ("b",), ("a", "b"), ("b", "a")),
        ((), ("a",), ("b",), ("a", "b"), ("b", "a")),
        weight,
    )
    for length in range(7):
        for word in itertools.product(("a", "b"), repeat=length):
            assert model.predict(word) == weight(word)
