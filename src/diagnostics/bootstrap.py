
import numpy as np


def scene_bootstrap(
    scene_values,
    n_bootstrap=1000,
    confidence_level=0.95,
    seed=42,
    statistic=np.mean
):
    """
    Bootstrap by resampling scenes, not individual frames.

    scene_values: array with scenes on the first axis.
    statistic: function that returns a scalar.
    """
    values = np.asarray(scene_values, dtype=float)

    if values.ndim < 1 or values.shape[0] < 2:
        raise ValueError("At least two scenes are required.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Scene values must be finite.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level.")

    rng = np.random.default_rng(seed)
    n_scenes = values.shape[0]

    estimate = float(statistic(values))

    bootstrap_estimates = np.empty(n_bootstrap)

    for b in range(n_bootstrap):
        indices = rng.integers(0, n_scenes, size=n_scenes)
        bootstrap_estimates[b] = statistic(values[indices])

    alpha = 1 - confidence_level

    lower = float(np.quantile(bootstrap_estimates, alpha / 2))
    upper = float(np.quantile(bootstrap_estimates, 1 - alpha / 2))

    return {
        "estimate": estimate,
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence_level": confidence_level,
        "bootstrap_iterations": n_bootstrap,
        "bootstrap_estimates": bootstrap_estimates
    }
