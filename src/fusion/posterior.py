
import numpy as np
from scipy.stats import norm, t
from scipy.special import logsumexp

from src.copula.student_t import student_t_copula_logpdf
from src.copula.gaussian import gaussian_copula_logpdf


def fused_posterior(
    y_grid,
    mu,
    sigma,
    R,
    copula_nu,
    marginal_family="gaussian",
    marginal_nu=None,
):
    """
    Compute normalized copula opinion-pooling posterior.

    y_grid: [G]
    mu: [N] sender marginal means
    sigma: [N] sender marginal scales
    R: [N, N] copula correlation matrix
    """

    y_grid = np.asarray(y_grid, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    R = np.asarray(R, dtype=float)

    if y_grid.ndim != 1 or len(y_grid) < 2:
        raise ValueError("y_grid must be a 1D grid with >= 2 points")

    if not np.all(np.isfinite(y_grid)):
        raise ValueError("y_grid must be finite")

    if np.any(np.diff(y_grid) <= 0):
        raise ValueError("y_grid must be strictly increasing")

    if mu.ndim != 1 or sigma.shape != mu.shape:
        raise ValueError("mu and sigma must be matching 1D arrays")

    n_senders = len(mu)

    if n_senders < 2:
        raise ValueError("At least two senders are required")

    if R.shape != (n_senders, n_senders):
        raise ValueError("R shape must match number of senders")

    if not np.all(np.isfinite(mu)):
        raise ValueError("mu must be finite")

    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("sigma must be finite and positive")

    if marginal_family not in ("gaussian", "student_t"):
        raise ValueError("Unsupported marginal family")

    if marginal_family == "student_t":
        if marginal_nu is None:
            raise ValueError("marginal_nu is required for Student-t marginals")

        marginal_nu = np.asarray(marginal_nu, dtype=float)

        if marginal_nu.ndim == 0:
            marginal_nu = np.full(n_senders, float(marginal_nu))

        if marginal_nu.shape != (n_senders,):
            raise ValueError("marginal_nu must have one value per sender")

        if not np.all(np.isfinite(marginal_nu)) or np.any(marginal_nu <= 0):
            raise ValueError("Marginal degrees of freedom must be positive")

    # Evaluate every sender marginal on the common y grid.
    z = (y_grid[:, None] - mu[None, :]) / sigma[None, :]

    if marginal_family == "gaussian":
        log_pdf = norm.logpdf(z) - np.log(sigma)[None, :]
        uniforms = norm.cdf(z)

    else:
        log_pdf = (
            t.logpdf(z, df=marginal_nu[None, :])
            - np.log(sigma)[None, :]
        )
        uniforms = t.cdf(z, df=marginal_nu[None, :])

    # Copula dependence correction.
    if np.isclose(copula_nu, np.inf):
        copula_log_density = gaussian_copula_logpdf(uniforms, R)
    else:
        copula_log_density = student_t_copula_logpdf(
            uniforms, R, copula_nu
        )

    # Log of unnormalized fused posterior.
    log_posterior = (
        copula_log_density + np.sum(log_pdf, axis=1)
    )

    # Stabilize before exponentiation.
    log_posterior -= np.max(log_posterior)
    unnormalized = np.exp(log_posterior)

    normalization = np.trapezoid(unnormalized, y_grid)

    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("Posterior normalization failed")

    posterior = unnormalized / normalization

    return {
        "y_grid": y_grid,
        "density": posterior,
        "normalization": float(normalization),
        "integral": float(np.trapezoid(posterior, y_grid)),
        "mean": float(np.trapezoid(y_grid * posterior, y_grid)),
        "map": float(y_grid[np.argmax(posterior)]),
    }
