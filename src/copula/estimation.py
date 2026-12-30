
import numpy as np
from scipy.stats import rankdata, norm


def estimate_gaussian_copula_correlation(residuals, shrinkage=1e-6):
    residuals = np.asarray(residuals, dtype=float)

    if residuals.ndim != 2:
        raise ValueError("residuals must be a 2D array")

    samples, n_senders = residuals.shape

    if samples < 3:
        raise ValueError("At least 3 samples are required")

    if n_senders < 2:
        raise ValueError("At least 2 senders are required")

    if not np.all(np.isfinite(residuals)):
        raise ValueError("residuals must contain finite values")

    if not 0 <= shrinkage < 1:
        raise ValueError("shrinkage must be in [0, 1)")

    if np.any(np.std(residuals, axis=0) == 0):
        raise ValueError("Each sender must have nonzero variance")

    ranks = np.apply_along_axis(
        rankdata, 0, residuals, method="average"
    )

    uniforms = ranks / (samples + 1.0)
    normal_scores = norm.ppf(uniforms)

    R = np.corrcoef(normal_scores, rowvar=False)
    R = (1.0 - shrinkage) * R + shrinkage * np.eye(n_senders)

    scales = np.sqrt(np.diag(R))
    R = R / np.outer(scales, scales)

    return (R + R.T) / 2.0


def estimate_scene_correlations(scene_residuals, shrinkage=1e-6):
    """
    Estimate one static Gaussian copula correlation matrix per scene.

    scene_residuals shape: (scenes, samples, senders)
    """
    scene_residuals = np.asarray(scene_residuals, dtype=float)

    if scene_residuals.ndim != 3:
        raise ValueError(
            "scene_residuals must have shape (scenes, samples, senders)"
        )

    return np.stack([
        estimate_gaussian_copula_correlation(scene, shrinkage)
        for scene in scene_residuals
    ])
