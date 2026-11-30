"""Informational batch-vs-stream microbenchmark; not a CI performance assertion."""

from __future__ import annotations

import argparse
import statistics
from time import perf_counter

from structural_vision.engine import StructuralVision
from structural_vision.models import Observation, ObservationUnit, Provenance
from structural_vision.streaming import OnlineObserver


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def make_units(count: int) -> tuple[ObservationUnit, ...]:
    return tuple(
        ObservationUnit(
            id=f"unit:{index}",
            modality="benchmark",
            kind="event",
            features={
                "signal.value": float(index % 7) / 7.0,
                "signal.phase": float(index % 11) / 11.0,
            },
            position={"order": float(index)},
            provenance=Provenance("synthetic-benchmark", locator=f"unit:{index}"),
        )
        for index in range(count)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--units", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.units < 2 or args.repeats < 1:
        parser.error("--units must be at least 2 and --repeats at least 1")

    units = make_units(args.units)
    observation = Observation("synthetic-benchmark", "benchmark", units)
    batch_times = []
    for _ in range(args.repeats):
        started = perf_counter()
        StructuralVision(latent_dim=64).inspect(observation, top_k=5)
        batch_times.append(perf_counter() - started)

    stream_times = []
    for _ in range(args.repeats):
        observer = OnlineObserver(dimension=64, stream_id="benchmark")
        started = perf_counter()
        for unit in units:
            observer.observe(unit)
        stream_times.append(perf_counter() - started)

    batch_median = statistics.median(batch_times)
    stream_median = statistics.median(stream_times)
    print(f"units:                 {args.units}")
    print(f"repeats:               {args.repeats}")
    print(f"batch median:          {batch_median:.6f}s")
    print(f"stream median:         {stream_median:.6f}s")
    print(f"batch p95:             {percentile(batch_times, 0.95):.6f}s")
    print(f"stream p95:            {percentile(stream_times, 0.95):.6f}s")
    throughput = args.units / stream_median if stream_median else float("inf")
    print(f"stream units/second:   {throughput:.1f}")


if __name__ == "__main__":
    main()
