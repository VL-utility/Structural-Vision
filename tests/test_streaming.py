import json

import pytest

from structural_vision.models import ObservationUnit, Provenance
from structural_vision.streaming import OnlineObserver, StreamRoute


def make_unit(unit_id: str, feature: str) -> ObservationUnit:
    return ObservationUnit(
        id=unit_id,
        modality="synthetic",
        kind="signal",
        features={feature: 1.0},
        provenance=Provenance("stream-test", locator=unit_id),
    )


def test_stream_predicts_before_updating_and_settles_on_stable_input() -> None:
    observer = OnlineObserver(dimension=64, stream_id="stable")
    steps = [
        observer.observe(make_unit(f"u{i}", "same.pattern"))
        for i in range(10)
    ]

    assert steps[0].prediction is None
    assert steps[0].route is StreamRoute.WARMUP
    assert all(step.prediction is not None for step in steps[1:])
    assert all((step.residual or 0.0) < 1e-12 for step in steps[1:])
    assert steps[-1].settled
    assert steps[-1].latency.total_ns >= steps[-1].latency.accounted_ns
    assert steps[-1].latency.encode_ns >= 0
    assert steps[-1].latency.predict_ns >= 0
    assert steps[-1].latency.adapt_ns >= 0


def test_stream_detects_shift_and_increases_fast_adaptation() -> None:
    observer = OnlineObserver(dimension=64, stream_id="shift")
    for index in range(8):
        observer.observe(make_unit(f"left-{index}", "pattern.left"))

    first_shift = observer.observe(make_unit("right-0", "pattern.right"))
    second_shift = observer.observe(make_unit("right-1", "pattern.right"))

    assert first_shift.route is StreamRoute.NOVEL
    assert first_shift.surprise_ratio is not None
    assert first_shift.surprise_ratio >= observer.novelty_ratio
    assert first_shift.fast_alpha == observer.max_fast_alpha
    assert second_shift.residual is not None
    assert first_shift.residual is not None
    assert second_shift.residual < first_shift.residual


def test_stream_state_round_trip_preserves_future_predictions() -> None:
    original = OnlineObserver(dimension=48, stream_id="persisted")
    for index in range(7):
        original.observe(make_unit(f"u{index}", "pattern.a"))

    snapshot = original.state_dict()
    json.dumps(snapshot)
    restored = OnlineObserver(dimension=48, stream_id="persisted")
    restored.load_state_dict(snapshot)

    first = original.observe(make_unit("next", "pattern.b"))
    second = restored.observe(make_unit("next", "pattern.b"))
    assert first.latent == second.latent
    assert first.prediction == second.prediction
    assert first.residual == second.residual
    assert first.route == second.route
    assert first.fast_alpha == second.fast_alpha


def test_stream_restore_rejects_mismatched_configuration() -> None:
    source = OnlineObserver(dimension=32, stream_id="source")
    snapshot = source.state_dict()
    target = OnlineObserver(dimension=64, stream_id="source")
    with pytest.raises(ValueError, match="dimension"):
        target.load_state_dict(snapshot)


def test_stream_rejects_invalid_threshold_order() -> None:
    with pytest.raises(ValueError, match="ratios"):
        OnlineObserver(inspect_ratio=4.0, novelty_ratio=3.0)
