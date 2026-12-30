
import numpy as np
import pytest

from src.eval.metrics import (
    trajectory_errors,
    ade,
    fde,
    miss_rate,
    simultaneous_failure_probability,
    fused_nll,
    joint_coverage_and_sharpness,
    scene_bootstrap_ci
)


def test_trajectory_metrics():
    truth = np.zeros((2, 2, 3, 2))
    pred = np.ones_like(truth)

    expected = np.sqrt(2)

    assert ade(truth, pred) == pytest.approx(expected)
    assert fde(truth, pred) == pytest.approx(expected)
    assert trajectory_errors(truth, pred).shape == (2, 2, 3)


def test_miss_rate():
    truth = np.zeros((2, 2, 3, 2))
    pred = np.zeros_like(truth)

    pred[0, 0, :, 0] = 3
    pred[0, 1, :, 0] = 3

    assert miss_rate(truth, pred, 2.0) == pytest.approx(0.5)


def test_simultaneous_failure():
    truth = np.zeros((2, 2, 3, 2))
    pred = np.zeros_like(truth)

    pred[0, :, :, 0] = 3

    assert simultaneous_failure_probability(
        truth, pred, 2.0
    ) == pytest.approx(0.5)


def test_fused_nll():
    assert fused_nll([-1, -2, -3]) == pytest.approx(2.0)


def test_joint_coverage_and_sharpness():
    rng = np.random.default_rng(42)

    truth = np.zeros((20, 2, 5, 2))
    samples = rng.normal(
        0, 0.5, size=(500, 20, 2, 5, 2)
    )

    result = joint_coverage_and_sharpness(
        truth, samples, (0.90, 0.95)
    )

    assert 0.0 <= result[0.90]["joint_coverage"] <= 1.0
    assert 0.0 <= result[0.95]["joint_coverage"] <= 1.0
    assert result[0.95]["mean_region_diameter"] >= (
        result[0.90]["mean_region_diameter"]
    )


def test_bootstrap_ci():
    values = np.arange(1, 21, dtype=float)

    result = scene_bootstrap_ci(
        values, n_bootstrap=200, seed=42
    )

    assert result["estimate"] == pytest.approx(10.5)
    assert result["ci_lower"] <= result["ci_upper"]


def test_invalid_trajectory_shape():
    with pytest.raises(ValueError):
        ade(np.zeros((5, 2)), np.zeros((5, 2)))


def test_invalid_fused_nll():
    with pytest.raises(ValueError):
        fused_nll([1, np.nan])


def test_invalid_coverage_samples():
    truth = np.zeros((3, 2, 4, 2))
    samples = np.zeros((1, 3, 2, 4, 2))

    with pytest.raises(ValueError):
        joint_coverage_and_sharpness(truth, samples)


def test_invalid_bootstrap():
    with pytest.raises(ValueError):
        scene_bootstrap_ci([1.0], n_bootstrap=100)
