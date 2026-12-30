
import numpy as np


def _finite_array(value, name):
    x = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must contain finite values.")
    return x


def trajectory_errors(y_true, y_pred):
    """
    y_true, y_pred: [scenes, senders, timesteps, 2]
    Returns Euclidean errors: [scenes, senders, timesteps].
    """
    y_true = _finite_array(y_true, "y_true")
    y_pred = _finite_array(y_pred, "y_pred")

    if y_true.shape != y_pred.shape:
        raise ValueError("Truth and predictions must have identical shapes.")
    if y_true.ndim != 4 or y_true.shape[-1] != 2:
        raise ValueError("Expected [scenes, senders, timesteps, 2].")
    if min(y_true.shape[:3]) < 1:
        raise ValueError("Scenes, senders and timesteps must be non-empty.")

    return np.linalg.norm(y_true - y_pred, axis=-1)


def ade(y_true, y_pred):
    """Mean displacement over scenes, senders and timesteps."""
    return float(np.mean(trajectory_errors(y_true, y_pred)))


def fde(y_true, y_pred):
    """Mean final-timestep displacement over scenes and senders."""
    errors = trajectory_errors(y_true, y_pred)
    return float(np.mean(errors[:, :, -1]))


def miss_rate(y_true, y_pred, threshold=2.0):
    """
    Fraction of scene-sender trajectories whose maximum
    displacement over time exceeds threshold.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive.")

    errors = trajectory_errors(y_true, y_pred)
    misses = np.max(errors, axis=-1) > threshold
    return float(np.mean(misses))


def simultaneous_failure_probability(y_true, y_pred, threshold=2.0):
    """
    Fraction of scenes where every sender has a maximum
    trajectory displacement exceeding threshold.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive.")

    errors = trajectory_errors(y_true, y_pred)
    sender_fails = np.max(errors, axis=-1) > threshold
    scene_fails = np.all(sender_fails, axis=1)

    return float(np.mean(scene_fails))


def fused_nll(log_prob):
    """
    Mean negative log-likelihood.
    log_prob contains one log predictive density per observation.
    """
    log_prob = _finite_array(log_prob, "log_prob")

    if log_prob.size == 0:
        raise ValueError("log_prob cannot be empty.")

    return float(-np.mean(log_prob))


def joint_coverage_and_sharpness(
    y_true,
    predictive_samples,
    coverage_levels=(0.90, 0.95)
):
    """
    Empirical trajectory prediction regions.

    y_true:
        [scenes, senders, timesteps, 2]

    predictive_samples:
        [MC_samples, scenes, senders, timesteps, 2]

    At each sender/timestep, construct a radial region around
    the predictive sample mean. Its radius is the requested
    quantile of sampled radial distances.

    A scene is jointly covered only if every sender and
    timestep is covered.

    Sharpness is mean region diameter (2 * radius).
    """
    truth = _finite_array(y_true, "y_true")
    samples = _finite_array(predictive_samples, "predictive_samples")

    if truth.ndim != 4 or truth.shape[-1] != 2:
        raise ValueError("y_true must have shape [S,N,T,2].")

    if samples.ndim != 5 or samples.shape[1:] != truth.shape:
        raise ValueError(
            "predictive_samples must have shape [M,S,N,T,2]."
        )

    if samples.shape[0] < 2:
        raise ValueError("At least two predictive samples are required.")

    levels = tuple(coverage_levels)

    if not levels or any(
        not np.isfinite(level) or not 0 < level < 1
        for level in levels
    ):
        raise ValueError("Coverage levels must be between 0 and 1.")

    center = np.mean(samples, axis=0)

    sample_distances = np.linalg.norm(
        samples - center[None, ...], axis=-1
    )

    true_distances = np.linalg.norm(truth - center, axis=-1)

    results = {}

    for level in levels:
        radii = np.quantile(
            sample_distances, level, axis=0, method="higher"
        )

        point_covered = true_distances <= radii
        scene_covered = np.all(
            point_covered, axis=(1, 2)
        )

        results[float(level)] = {
            "joint_coverage": float(np.mean(scene_covered)),
            "mean_region_diameter": float(2 * np.mean(radii)),
            "covered_scenes": int(np.sum(scene_covered)),
            "total_scenes": int(len(scene_covered))
        }

    return results


def scene_bootstrap_ci(
    scene_values,
    n_bootstrap=1000,
    confidence_level=0.95,
    seed=42
):
    """
    Bootstrap confidence interval over independent scenes.
    One scalar observation per scene.
    """
    values = _finite_array(scene_values, "scene_values").reshape(-1)

    if len(values) < 2:
        raise ValueError("At least two scene observations are required.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level.")

    rng = np.random.default_rng(seed)
    n = len(values)

    estimates = np.empty(n_bootstrap)

    for b in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        estimates[b] = np.mean(values[indices])

    alpha = 1 - confidence_level

    return {
        "estimate": float(np.mean(values)),
        "ci_lower": float(np.quantile(estimates, alpha / 2)),
        "ci_upper": float(np.quantile(estimates, 1 - alpha / 2)),
        "confidence_level": float(confidence_level),
        "bootstrap_iterations": int(n_bootstrap)
    }
