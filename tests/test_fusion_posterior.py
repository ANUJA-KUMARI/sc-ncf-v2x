
import numpy as np
import pytest

from src.fusion.posterior import fused_posterior


@pytest.fixture
def inputs():
    return {
        "y_grid": np.linspace(-20, 20, 401),
        "mu": np.array([2.0, 2.5, 1.8]),
        "sigma": np.array([2.0, 2.2, 1.8]),
        "R": np.array([
            [1.0, 0.4, 0.2],
            [0.4, 1.0, 0.3],
            [0.2, 0.3, 1.0]
        ]),
        "copula_nu": 5.0,
    }


def test_posterior_normalization(inputs):
    result = fused_posterior(**inputs)
    assert abs(result["integral"] - 1.0) < 1e-4


def test_density_validity(inputs):
    result = fused_posterior(**inputs)
    assert np.all(np.isfinite(result["density"]))
    assert np.all(result["density"] >= 0)


def test_mean_and_map_finite(inputs):
    result = fused_posterior(**inputs)
    assert np.isfinite(result["mean"])
    assert np.isfinite(result["map"])


def test_student_t_marginals(inputs):
    inputs["marginal_family"] = "student_t"
    inputs["marginal_nu"] = 5.0

    result = fused_posterior(**inputs)
    assert abs(result["integral"] - 1.0) < 1e-4


def test_invalid_sigma(inputs):
    inputs["sigma"] = np.array([2.0, 0.0, 1.8])

    with pytest.raises(ValueError):
        fused_posterior(**inputs)
