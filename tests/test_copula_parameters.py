
import numpy as np
import pytest

from src.copula.parameters import (
    correlation_from_cholesky,
    degrees_of_freedom
)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_correlation_matrix_properties(n):
    rng = np.random.default_rng(42)

    L = np.tril(rng.uniform(0.1, 1.0, (n, n)))
    np.fill_diagonal(L, rng.uniform(0.5, 1.5, n))

    R = correlation_from_cholesky(L)

    assert R.shape == (n, n)
    assert np.allclose(R, R.T)
    assert np.allclose(np.diag(R), 1.0)
    assert np.all(np.linalg.eigvalsh(R) > 0)


def test_invalid_non_square_matrix():
    with pytest.raises(ValueError):
        correlation_from_cholesky(np.ones((2, 3)))


def test_invalid_upper_triangular_values():
    L = np.array([[1.0, 0.5], [0.0, 1.0]])

    with pytest.raises(ValueError):
        correlation_from_cholesky(L)


def test_degrees_of_freedom_lower_bound():
    raw = np.array([-10.0, -2.0, 0.0, 2.0, 10.0])

    nu = degrees_of_freedom(raw)

    assert np.all(nu > 2.1)
    assert np.all(np.isfinite(nu))


def test_degrees_of_freedom_custom_lower_bound():
    nu = degrees_of_freedom(np.array([-2.0, 0.0, 2.0]), nu_min=3.0)

    assert np.all(nu > 3.0)


def test_invalid_degrees_of_freedom_input():
    with pytest.raises(ValueError):
        degrees_of_freedom(np.array([np.nan]))
