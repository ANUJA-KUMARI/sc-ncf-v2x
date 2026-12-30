
import numpy as np
import pytest

from src.copula.estimation import estimate_scene_correlations


def test_scene_correlation_recovery():
    rng = np.random.default_rng(42)

    scene_residuals = []
    planted = []

    for rho in [0.2, 0.5, 0.75]:
        R = np.full((3, 3), rho)
        np.fill_diagonal(R, 1.0)

        L = np.linalg.cholesky(R)
        residuals = rng.standard_normal((5000, 3)) @ L.T

        scene_residuals.append(residuals)
        planted.append(R)

    estimated = estimate_scene_correlations(
        np.array(scene_residuals)
    )

    planted = np.array(planted)

    assert estimated.shape == (3, 3, 3)
    assert np.mean(np.abs(planted - estimated)) < 0.02


def test_each_scene_has_valid_correlation_matrix():
    rng = np.random.default_rng(42)
    data = rng.standard_normal((3, 500, 4))

    estimated = estimate_scene_correlations(data)

    for R in estimated:
        assert np.allclose(R, R.T)
        assert np.allclose(np.diag(R), 1.0)
        assert np.all(np.linalg.eigvalsh(R) > 0)


def test_invalid_scene_dimensions():
    with pytest.raises(ValueError):
        estimate_scene_correlations(
            np.ones((100, 3))
        )


def test_insufficient_samples_in_scene():
    data = np.random.default_rng(42).normal(size=(2, 2, 3))

    with pytest.raises(ValueError):
        estimate_scene_correlations(data)
