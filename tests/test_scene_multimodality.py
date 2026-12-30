
import numpy as np
from src.fusion.multimodality import scene_multimodality_fraction


def test_scene_multimodality_fraction():
    y = np.linspace(-10, 10, 1001)

    posteriors = [
        {
            "y_grid": y,
            "density": np.exp(-0.5 * (y / 1.5) ** 2)
        },
        {
            "y_grid": y,
            "density": (
                np.exp(-0.5 * ((y + 3) / 0.8) ** 2)
                + np.exp(-0.5 * ((y - 3) / 0.8) ** 2)
            )
        }
    ]

    result = scene_multimodality_fraction(posteriors)

    assert result["total_scenes"] == 2
    assert result["multimodal_scenes"] == 1
    assert result["multimodality_fraction"] == 0.5


def test_empty_posteriors_raises_error():
    try:
        scene_multimodality_fraction([])
        assert False, "Expected ValueError"
    except ValueError:
        pass
