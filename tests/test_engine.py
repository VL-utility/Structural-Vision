from structural_vision.adapters import TextAdapter
from structural_vision.engine import StructuralVision
from structural_vision.latent import LatentFieldBuilder, cosine_similarity
from structural_vision.prediction import PredictiveObserver


def test_latent_field_is_deterministic_and_fixed_width() -> None:
    observation = TextAdapter().observe("one\ntwo\nthree")
    builder = LatentFieldBuilder(dimension=24)
    first = builder.build(observation)
    second = builder.build(observation)
    assert first == second
    assert all(len(node.vector) == 24 for node in first.nodes)
    assert cosine_similarity(first.nodes[0].vector, first.nodes[0].vector) > 0.999


def test_predictor_marks_single_unit_as_unscored() -> None:
    observation = TextAdapter().observe("")
    field = LatentFieldBuilder().build(observation)
    predictions = PredictiveObserver().predict(field)
    assert len(predictions) == 1
    assert predictions[0].residual is None
    assert predictions[0].uncertainty == 1.0


def test_engine_returns_attention_and_serializable_report() -> None:
    observation = TextAdapter().observe("alpha\nbeta\ngamma\ndelta")
    result = StructuralVision(latent_dim=32).inspect(observation, top_k=2)
    report = result.to_dict()
    assert report["version"] == "0.0.2"
    assert report["latent_field"]["dimension"] == 32
    assert len(report["attention"]["targets"]) == 2
    assert result.summary["unit_count"] == len(observation.units)


def test_attention_budget_zero_is_valid() -> None:
    observation = TextAdapter().observe("alpha\nbeta")
    result = StructuralVision().inspect(observation, top_k=0)
    assert result.attention.targets == ()
