import pytest

from structural_vision.models import (
    Observation,
    ObservationUnit,
    Provenance,
    Relationship,
)


def unit(unit_id: str) -> ObservationUnit:
    return ObservationUnit(
        id=unit_id,
        modality="test",
        kind="node",
        features={"x": 1.0},
        provenance=Provenance("test-source"),
    )


def test_observation_rejects_duplicate_unit_ids() -> None:
    with pytest.raises(ValueError, match="unique"):
        Observation("source", "test", (unit("same"), unit("same")))


def test_observation_rejects_dangling_relationships() -> None:
    with pytest.raises(ValueError, match="endpoints"):
        Observation(
            "source",
            "test",
            (unit("one"),),
            (Relationship("one", "missing", "links"),),
        )


def test_unit_rejects_non_finite_features() -> None:
    with pytest.raises(ValueError, match="finite"):
        ObservationUnit("x", "test", "node", {"bad": float("nan")})


def test_provenance_rejects_reversed_byte_range() -> None:
    with pytest.raises(ValueError, match="byte_end"):
        Provenance("source", byte_start=10, byte_end=2)
