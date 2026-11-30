"""Run a small, dependency-free observation example."""

from structural_vision import StructuralVision, observe_payload


SAMPLE = b"""name,department,years
Ada,Research,8
Lin,Engineering,5
Grace,Research,12
"""


def main() -> None:
    observation = observe_payload(SAMPLE, source="sample.csv", modality="auto")
    result = StructuralVision(latent_dim=64).inspect(observation, top_k=5)
    print(f"Observed {result.summary['unit_count']} units")
    print(f"Relationships: {result.summary['relationship_count']}")
    print("Attention targets:")
    for target in result.attention.targets:
        print(f"  {target.rank}. {target.unit_id}: {target.reason} ({target.priority:.3f})")


if __name__ == "__main__":
    main()
