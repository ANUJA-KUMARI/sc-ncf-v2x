
import numpy as np
from scipy.stats import norm


def gaussian_copula_logpdf(u, R, eps=1e-10):
    """
    Calculate Gaussian copula log-density.

    Parameters
    ----------
    u : array_like
        Uniform observations with shape (..., N).
    R : ndarray
        N x N positive-definite correlation matrix.
    eps : float
        Clipping threshold for numerical stability.

    Returns
    -------
    ndarray
        Copula log-density for each observation.
    """

    u = np.asarray(u, dtype=float)
    R = np.asarray(R, dtype=float)

    if u.ndim < 1:
        raise ValueError("u must have at least one dimension")

    if not np.all(np.isfinite(u)):
        raise ValueError("u must contain only finite values")

    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("R must be a square matrix")

    n = R.shape[0]

    if u.shape[-1] != n:
        raise ValueError("Last dimension of u must match R")

    if not np.all(np.isfinite(R)):
        raise ValueError("R must contain only finite values")

    if not np.allclose(R, R.T, atol=1e-8):
        raise ValueError("R must be symmetric")

    if not np.allclose(np.diag(R), 1.0, atol=1e-8):
        raise ValueError("R must have unit diagonal")

    if np.any(np.linalg.eigvalsh(R) <= 0):
        raise ValueError("R must be positive definite")

    if not 0 < eps < 0.5:
        raise ValueError("eps must be between 0 and 0.5")

    u = np.clip(u, eps, 1.0 - eps)

    z = norm.ppf(u)

    sign, logdet = np.linalg.slogdet(R)

    if sign <= 0:
        raise ValueError("R must have positive determinant")

    # Solve R * x = z instead of explicitly calculating inverse.
    solved = np.linalg.solve(R, z.reshape(-1, n).T).T
    solved = solved.reshape(z.shape)

    quadratic = np.sum(z * solved, axis=-1)
    independent_quadratic = np.sum(z ** 2, axis=-1)

    log_density = (
        -0.5 * logdet
        -0.5 * (quadratic - independent_quadratic)
    )

    return log_density
