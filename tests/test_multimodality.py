
import numpy as np
from src.fusion.multimodality import detect_multimodality


def test_single_peak_is_unimodal():
    y = np.linspace(-10, 10, 1001)
    density = np.exp(-0.5 * (y / 1.5) ** 2)

    result = detect_multimodality(y, density)

    assert result["is_multimodal"] is False
    assert result["n_modes"] == 1


def test_double_peak_is_multimodal():
    y = np.linspace(-10, 10, 1001)
    density = (
        np.exp(-0.5 * ((y + 3) / 0.8) ** 2)
        + np.exp(-0.5 * ((y - 3) / 0.8) ** 2)
    )

    result = detect_multimodality(y, density)

    assert result["is_multimodal"] is True
    assert result["n_modes"] == 2


def test_invalid_grid_raises_error():
    y = np.array([0, 2, 1])
    density = np.array([0.2, 0.5, 0.3])

    try:
        detect_multimodality(y, density)
        assert False, "Expected ValueError"
    except ValueError:
        pass
