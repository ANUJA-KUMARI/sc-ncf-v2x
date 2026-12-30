
import numpy as np


def correlation_from_cholesky(L, eps=1e-8):
    """Convert a lower-triangular factor into a valid correlation matrix."""

    L = np.asarray(L, dtype=float)

    if L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError("L must be a square matrix")

    if not np.all(np.isfinite(L)):
        raise ValueError("L must contain only finite values")

    if not np.allclose(L, np.tril(L)):
        raise ValueError("L must be lower triangular")

    if np.any(np.diag(L) <= 0):
        raise ValueError("Diagonal elements of L must be positive")

    covariance = L @ L.T
    scales = np.sqrt(np.diag(covariance))
    scales = np.maximum(scales, eps)

    R = covariance / np.outer(scales, scales)
    R = (R + R.T) / 2.0
    np.fill_diagonal(R, 1.0)

    return R


def degrees_of_freedom(raw_nu, nu_min=2.1):
    """
    Convert unconstrained neural outputs into valid
    Student-t degrees of freedom using softplus.
    """

    raw_nu = np.asarray(raw_nu, dtype=float)

    if not np.all(np.isfinite(raw_nu)):
        raise ValueError("raw_nu must contain only finite values")

    if nu_min <= 0:
        raise ValueError("nu_min must be positive")

    softplus = np.logaddexp(0.0, raw_nu)

    return nu_min + softplus
