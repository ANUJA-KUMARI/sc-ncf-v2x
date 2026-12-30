import numpy as np


def estimate_simultaneous_failure_probability(error_samples, threshold):

    errors = np.asarray(error_samples, dtype=float)

    if errors.ndim != 4 or errors.shape[-1] != 2:
        raise ValueError(
            "Expected [n_mc, n_senders, n_timesteps, 2]"
        )

    if not np.all(np.isfinite(errors)):
        raise ValueError("Error samples must be finite.")

    if threshold <= 0:
        raise ValueError("Threshold must be positive.")

    n_mc, n_senders, n_timesteps, _ = errors.shape

    if n_mc < 1 or n_senders < 2 or n_timesteps < 1:
        raise ValueError("Invalid sample dimensions.")

    distances = np.linalg.norm(errors, axis=-1)
    max_errors = np.max(distances, axis=-1)

    sender_failures = max_errors > threshold
    simultaneous_failures = np.all(sender_failures, axis=1)

    failure_count = int(np.sum(simultaneous_failures))
    probability = failure_count / n_mc

    standard_error = np.sqrt(
        probability * (1 - probability) / n_mc
    )

    return {
        "probability": float(probability),
        "standard_error": float(standard_error),
        "failure_count": failure_count,
        "n_mc": int(n_mc),
        "threshold": float(threshold),
    }
