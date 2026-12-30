
import numpy as np
from scipy.signal import find_peaks


def detect_multimodality(
    y_grid,
    density,
    prominence=0.05,
):
    y_grid = np.asarray(y_grid, dtype=float)
    density = np.asarray(density, dtype=float)

    if y_grid.ndim != 1 or density.ndim != 1:
        raise ValueError("Inputs must be 1D arrays")

    if len(y_grid) != len(density) or len(y_grid) < 3:
        raise ValueError("Invalid grid or density length")

    if not np.all(np.isfinite(y_grid)) or not np.all(np.isfinite(density)):
        raise ValueError("Inputs must be finite")

    if np.any(np.diff(y_grid) <= 0):
        raise ValueError("y_grid must be increasing")

    if np.any(density < 0) or np.max(density) <= 0:
        raise ValueError("Density must be non-negative and non-zero")

    if not 0 < prominence < 1:
        raise ValueError("Prominence must be between 0 and 1")

    normalized_density = density / np.max(density)

    peaks, properties = find_peaks(
        normalized_density,
        prominence=prominence
    )

    # Include boundary maxima if they are global/edge peaks.
    if normalized_density[0] > normalized_density[1]:
        peaks = np.append(peaks, 0)

    if normalized_density[-1] > normalized_density[-2]:
        peaks = np.append(peaks, len(y_grid) - 1)

    peaks = np.unique(peaks)

    return {
        "is_multimodal": bool(len(peaks) > 1),
        "n_modes": int(len(peaks)),
        "peak_locations": y_grid[peaks].tolist(),
    }


def scene_multimodality_fraction(posteriors, prominence=0.05):
    """
    Calculate the fraction of scenes with multimodal fused posteriors.

    posteriors: list of dictionaries returned by fused_posterior()
    """
    if not posteriors:
        raise ValueError("At least one posterior is required.")

    results = [
        detect_multimodality(
            posterior["y_grid"],
            posterior["density"],
            prominence=prominence
        )
        for posterior in posteriors
    ]

    multimodal_count = sum(
        result["is_multimodal"] for result in results
    )

    total_scenes = len(results)

    return {
        "multimodal_scenes": int(multimodal_count),
        "total_scenes": total_scenes,
        "multimodality_fraction": multimodal_count / total_scenes
    }
