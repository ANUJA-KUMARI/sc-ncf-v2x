
import numpy as np
from scipy.stats import t, multivariate_t


def student_t_copula_logpdf(u, R, nu, eps=1e-10):
    """
    Calculate the log-density of a multivariate Student-t copula.

    Parameters
    ----------
    u : array_like
        Uniform observations with shape (..., N).
    R : ndarray
        N x N positive-definite correlation matrix.
    nu : float
        Degrees of freedom, strictly greater than 2.1.
    eps : float
        Clipping threshold for numerical stability.

    Returns
    -------
    log_density : ndarray
        Copula log-density for each observation.
    """

    u = np.asarray(u, dtype=float)
    R = np.asarray(R, dtype=float)
    nu = float(nu)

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

    if not np.isfinite(nu) or nu <= 2.1:
        raise ValueError("nu must be greater than 2.1")

    if not 0 < eps < 0.5:
        raise ValueError("eps must be between 0 and 0.5")

    # Keep probabilities away from exactly 0 and 1.
    u = np.clip(u, eps, 1.0 - eps)

    # Transform uniform values into Student-t quantiles.
    x = t.ppf(u, df=nu)

    # Joint multivariate Student-t log-density.
    joint_logpdf = multivariate_t.logpdf(
        x,
        loc=np.zeros(n),
        shape=R,
        df=nu
    )

    # Sum of marginal Student-t log-densities.
    marginal_logpdf = np.sum(
        t.logpdf(x, df=nu),
        axis=-1
    )

    # Copula log-density.
    return joint_logpdf - marginal_logpdf
