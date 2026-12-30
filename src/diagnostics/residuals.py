
import numpy as np


def calculate_standardized_residuals(y_true, y_mu, y_sigma):
    """
    Calculate standardized prediction residuals:
    z = (y_true - y_mu) / y_sigma
    """
    y_true = np.asarray(y_true, dtype=float)
    y_mu = np.asarray(y_mu, dtype=float)
    y_sigma = np.asarray(y_sigma, dtype=float)

    if y_true.shape != y_mu.shape or y_true.shape != y_sigma.shape:
        raise ValueError("All input arrays must have the same shape.")

    if not all(np.all(np.isfinite(x)) for x in [y_true, y_mu, y_sigma]):
        raise ValueError("Inputs must contain only finite values.")

    if np.any(y_sigma <= 0):
        raise ValueError("All sigma values must be positive.")

    return (y_true - y_mu) / y_sigma


def residual_summary(residuals):
    """
    Summarize standardized residual distribution.
    """
    residuals = np.asarray(residuals, dtype=float)

    if residuals.size == 0:
        raise ValueError("Residuals cannot be empty.")

    if not np.all(np.isfinite(residuals)):
        raise ValueError("Residuals must be finite.")

    return {
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals)),
        "median": float(np.median(residuals)),
        "q05": float(np.quantile(residuals, 0.05)),
        "q95": float(np.quantile(residuals, 0.95)),
        "count": int(residuals.size)
    }
