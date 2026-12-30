
import numpy as np
import pytest

from src.diagnostics.residuals import (
    calculate_standardized_residuals,
    residual_summary
)
from src.diagnostics.tail_dependence import estimate_tail_dependence
from src.diagnostics.bootstrap import scene_bootstrap


def test_standardized_residuals():
    result = calculate_standardized_residuals(
        [10, 12], [9, 11], [1, 2]
    )
    np.testing.assert_allclose(result, [1, 0.5])


def test_residual_summary():
    result = residual_summary([1, 0.5, 1, 0.5, 1])
    assert result["count"] == 5
    assert result["mean"] == pytest.approx(0.8)


def test_invalid_sigma():
    with pytest.raises(ValueError):
        calculate_standardized_residuals([1], [0], [0])


def test_tail_dependence_shape_and_bounds():
    rng = np.random.default_rng(42)
    x = rng.multivariate_normal(
        [0, 0, 0],
        [[1, .7, .3], [.7, 1, .4], [.3, .4, 1]],
        size=5000
    )

    result = estimate_tail_dependence(x)

    upper = result["upper_tail_dependence"]
    lower = result["lower_tail_dependence"]

    assert upper.shape == (3, 3)
    assert lower.shape == (3, 3)
    np.testing.assert_allclose(upper, upper.T)
    np.testing.assert_allclose(lower, lower.T)
    np.testing.assert_allclose(np.diag(upper), 1)
    np.testing.assert_allclose(np.diag(lower), 1)
    assert np.all((upper >= 0) & (upper <= 1))
    assert np.all((lower >= 0) & (lower <= 1))


def test_tail_dependence_invalid_quantile():
    with pytest.raises(ValueError):
        estimate_tail_dependence(np.random.randn(100, 3), 1.0)


def test_tail_dependence_invalid_shape():
    with pytest.raises(ValueError):
        estimate_tail_dependence(np.random.randn(100))


def test_scene_bootstrap_runs():
    values = np.array([1., 2., 3., 4., 5.])

    result = scene_bootstrap(
        values, n_bootstrap=200, seed=42
    )

    assert result["estimate"] == pytest.approx(3.0)
    assert result["ci_lower"] <= result["ci_upper"]
    assert result["bootstrap_iterations"] == 200


def test_scene_bootstrap_reproducible():
    values = np.arange(10, dtype=float)

    a = scene_bootstrap(values, n_bootstrap=100, seed=42)
    b = scene_bootstrap(values, n_bootstrap=100, seed=42)

    np.testing.assert_array_equal(
        a["bootstrap_estimates"],
        b["bootstrap_estimates"]
    )


def test_scene_bootstrap_invalid_input():
    with pytest.raises(ValueError):
        scene_bootstrap([1.0])

    with pytest.raises(ValueError):
        scene_bootstrap([1.0, 2.0], n_bootstrap=0)
