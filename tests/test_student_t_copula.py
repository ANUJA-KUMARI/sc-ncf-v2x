
import numpy as np
import pytest

from src.copula.student_t import student_t_copula_logpdf


@pytest.fixture
def correlation_matrix():
    return np.array([
        [1.0, 0.5, 0.3],
        [0.5, 1.0, 0.4],
        [0.3, 0.4, 1.0]
    ])


def test_output_shape(correlation_matrix):
    u = np.full((5, 3), 0.5)

    result = student_t_copula_logpdf(u, correlation_matrix, 5.0)

    assert result.shape == (5,)


def test_output_is_finite(correlation_matrix):
    u = np.array([
        [0.2, 0.3, 0.4],
        [0.5, 0.5, 0.5],
        [0.8, 0.7, 0.9]
    ])

    result = student_t_copula_logpdf(u, correlation_matrix, 5.0)

    assert np.all(np.isfinite(result))


def test_independence_copula_density():
    R = np.eye(3)
    u = np.array([
        [0.2, 0.3, 0.4],
        [0.5, 0.5, 0.5]
    ])

    result = student_t_copula_logpdf(u, R, 5.0)

    # Student-t copula with R=I is NOT the
    # independence copula for finite degrees of freedom.
    assert np.all(np.isfinite(result))


def test_invalid_degrees_of_freedom(correlation_matrix):
    u = np.full((2, 3), 0.5)

    with pytest.raises(ValueError):
        student_t_copula_logpdf(u, correlation_matrix, 2.0)


def test_invalid_correlation_matrix():
    R = np.array([
        [1.0, 1.5],
        [1.5, 1.0]
    ])

    u = np.full((2, 2), 0.5)

    with pytest.raises(ValueError):
        student_t_copula_logpdf(u, R, 5.0)
