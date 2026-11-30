"""Demonstrate predict-before-update online observation and regime adaptation."""

from structural_vision.models import ObservationUnit, Provenance
from structural_vision.streaming import OnlineObserver


def unit(index: int, pattern: str) -> ObservationUnit:
    return ObservationUnit(
        id=f"event:{index}",
        modality="example",
        kind="event",
        features={pattern: 1.0},
        provenance=Provenance("synthetic-stream", locator=f"event:{index}"),
    )


def main() -> None:
    observer = OnlineObserver(dimension=64, stream_id="demo")
    sequence = (
        ["pattern:calm"] * 8
        + ["pattern:changed"] * 8
        + ["pattern:calm"] * 8
    )
    for index, pattern in enumerate(sequence):
        step = observer.observe(unit(index, pattern))
        residual = "—" if step.residual is None else f"{step.residual:.4f}"
        surprise = "—" if step.surprise_ratio is None else f"{step.surprise_ratio:.2f}"
        print(
            f"{step.sequence:02d} {step.route.value:7s} "
            f"residual={residual:>7s} surprise={surprise:>7s} "
            f"fast_alpha={step.fast_alpha!s:>5s} settled={step.settled} "
            f"latency={step.latency.total_ns}ns"
        )


if __name__ == "__main__":
    main()
