
import numpy as np
import pytest

from src.copula.gaussian import gaussian_copula_logpdf


@pytest.fixture
def correlation_matrix():
    return np.array([
        [1.0, 0.5, 0.3],
        [0.5, 1.0, 0.4],
        [0.3, 0.4, 1.0]
    ])


def test_output_shape(correlation_matrix):
    u = np.full((5, 3), 0.5)
    result = gaussian_copula_logpdf(u, correlation_matrix)
    assert result.shape == (5,)


def test_output_is_finite(correlation_matrix):
    u = np.array([
        [0.2, 0.3, 0.4],
        [0.5, 0.5, 0.5],
        [0.8, 0.7, 0.9]
    ])

    result = gaussian_copula_logpdf(u, correlation_matrix)
    assert np.all(np.isfinite(result))


def test_independence_copula():
    R = np.eye(3)
    u = np.array([
        [0.2, 0.3, 0.4],
        [0.5, 0.5, 0.5],
        [0.8, 0.7, 0.9]
    ])

    result = gaussian_copula_logpdf(u, R)
    assert np.allclose(result, 0.0, atol=1e-10)


def test_invalid_non_positive_definite_matrix():
    R = np.array([
        [1.0, 1.5],
        [1.5, 1.0]
    ])

    u = np.full((2, 2), 0.5)

    with pytest.raises(ValueError):
        gaussian_copula_logpdf(u, R)


def test_invalid_input_dimension(correlation_matrix):
    u = np.full((5, 2), 0.5)

    with pytest.raises(ValueError):
        gaussian_copula_logpdf(u, correlation_matrix)
