from io import BytesIO

from PIL import Image

from structural_vision.adapters import ImageAdapter


def test_image_adapter_emits_multiscale_patches_and_refinement_edges() -> None:
    image = Image.new("L", (32, 32))
    image.putdata([(x * 8 + y * 4) % 256 for y in range(32) for x in range(32)])
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    observation = ImageAdapter(grids=(1, 2, 4)).observe(
        buffer.getvalue(),
        source="synthetic.png",
    )

    assert observation.modality == "image"
    assert len(observation.units) == 1 + 4 + 16
    assert sum(edge.kind == "refines" for edge in observation.relationships) == 20
    assert all(
        0.0 <= unit.features["image.intensity_mean"] <= 1.0
        for unit in observation.units
    )
