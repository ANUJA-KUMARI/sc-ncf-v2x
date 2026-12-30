
import numpy as np


def estimate_tail_dependence(residuals, quantile=0.95):
    """
    Estimate empirical upper and lower tail dependence.

    residuals: [samples, senders]

    Pairwise coefficient is the average of the two
    directional conditional exceedance probabilities.
    """
    x = np.asarray(residuals, dtype=float)

    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Expected [samples, at least 2 senders].")
    if x.shape[0] < 10:
        raise ValueError("At least 10 samples are required.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Residuals must be finite.")
    if not 0.5 < quantile < 1:
        raise ValueError("Quantile must be between 0.5 and 1.")

    n, senders = x.shape
    upper = np.eye(senders)
    lower = np.eye(senders)

    upper_thresholds = np.quantile(x, quantile, axis=0)
    lower_thresholds = np.quantile(x, 1 - quantile, axis=0)

    upper_events = x > upper_thresholds
    lower_events = x < lower_thresholds

    for i in range(senders):
        for j in range(i + 1, senders):
            # Average of P(j extreme | i extreme)
            # and P(i extreme | j extreme).
            ui = upper_events[:, i]
            uj = upper_events[:, j]
            li = lower_events[:, i]
            lj = lower_events[:, j]

            upper_ij = 0.5 * (
                np.mean(uj[ui]) + np.mean(ui[uj])
            ) if np.any(ui) and np.any(uj) else 0.0

            lower_ij = 0.5 * (
                np.mean(lj[li]) + np.mean(li[lj])
            ) if np.any(li) and np.any(lj) else 0.0

            upper[i, j] = upper[j, i] = upper_ij
            lower[i, j] = lower[j, i] = lower_ij

    return {
        "upper_tail_dependence": upper,
        "lower_tail_dependence": lower
    }
