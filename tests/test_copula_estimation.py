
import numpy as np
import pytest

from src.copula.estimation import (
    estimate_gaussian_copula_correlation
)


def test_estimator_recovers_planted_correlation():
    rng = np.random.default_rng(42)

    R_true = np.array([
        [1.0, 0.6, 0.3],
        [0.6, 1.0, 0.4],
        [0.3, 0.4, 1.0]
    ])

    L = np.linalg.cholesky(R_true)
    residuals = rng.standard_normal((5000, 3)) @ L.T

    R_est = estimate_gaussian_copula_correlation(residuals)

    assert np.mean(np.abs(R_true - R_est)) < 0.03


def test_estimated_matrix_properties():
    rng = np.random.default_rng(42)
    residuals = rng.standard_normal((1000, 4))

    R = estimate_gaussian_copula_correlation(residuals)

    assert R.shape == (4, 4)
    assert np.allclose(R, R.T)
    assert np.allclose(np.diag(R), 1.0)
    assert np.all(np.linalg.eigvalsh(R) > 0)


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        estimate_gaussian_copula_correlation(
            np.ones((100, 1))
        )


def test_insufficient_samples():
    with pytest.raises(ValueError):
        estimate_gaussian_copula_correlation(
            np.ones((2, 3))
        )


def test_non_finite_residuals():
    residuals = np.random.default_rng(42).normal(size=(100, 3))
    residuals[0, 0] = np.nan

    with pytest.raises(ValueError):
        estimate_gaussian_copula_correlation(residuals)


def test_constant_sender_residuals():
    residuals = np.random.default_rng(42).normal(size=(100, 3))
    residuals[:, 1] = 0.0

    with pytest.raises(ValueError):
        estimate_gaussian_copula_correlation(residuals)
