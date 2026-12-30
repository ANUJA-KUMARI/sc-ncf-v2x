
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def plot_coverage_sharpness(results, save_path=None):
    """
    Plot nominal coverage against achieved joint coverage
    and prediction-region diameter.
    """
    if not results:
        raise ValueError("results cannot be empty.")

    levels = sorted(results)
    achieved = [results[x]["joint_coverage"] for x in levels]
    sharpness = [results[x]["mean_region_diameter"] for x in levels]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(levels, achieved, marker="o", label="Achieved")
    axes[0].plot(levels, levels, linestyle="--", label="Ideal")
    axes[0].set_xlabel("Nominal coverage")
    axes[0].set_ylabel("Joint scene coverage")
    axes[0].set_title("Joint coverage")
    axes[0].legend()

    axes[1].plot(levels, sharpness, marker="o")
    axes[1].set_xlabel("Nominal coverage")
    axes[1].set_ylabel("Mean region diameter")
    axes[1].set_title("Prediction sharpness")

    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")

    return fig


def plot_metric_comparison(metrics, save_path=None):
    """Plot scalar metric comparisons."""
    if not metrics:
        raise ValueError("metrics cannot be empty.")

    names = list(metrics.keys())
    values = [float(metrics[name]) for name in names]

    if not np.all(np.isfinite(values)):
        raise ValueError("Metric values must be finite.")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(names, values)
    ax.set_ylabel("Metric value")
    ax.set_title("Evaluation metric comparison")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")

    return fig
