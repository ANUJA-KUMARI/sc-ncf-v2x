
import numpy as np
import pytest

from src.diagnostics.residuals import (
    calculate_standardized_residuals,
    residual_summary
)


def test_standardized_residuals():
    result = calculate_standardized_residuals(
        [10, 12], [9, 11], [1, 2]
    )
    np.testing.assert_allclose(result, [1.0, 0.5])


def test_residual_summary():
    result = residual_summary(np.array([1, 0.5, 1, 0.5, 1]))

    assert result["count"] == 5
    assert result["mean"] == pytest.approx(0.8)
    assert result["median"] == pytest.approx(1.0)


def test_mismatched_shapes_raise_error():
    with pytest.raises(ValueError):
        calculate_standardized_residuals([1, 2], [1], [1, 1])


def test_nonpositive_sigma_raises_error():
    with pytest.raises(ValueError):
        calculate_standardized_residuals([1], [0], [0])
