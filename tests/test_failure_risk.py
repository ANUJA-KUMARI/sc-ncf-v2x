
import numpy as np
import pytest

from src.fusion.failure_risk import (
    estimate_simultaneous_failure_probability
)


def test_all_senders_fail():
    errors = np.ones((100, 3, 10, 2)) * 5

    result = estimate_simultaneous_failure_probability(
        errors, 2.0
    )

    assert result["probability"] == 1.0


def test_no_sender_fails():
    errors = np.ones((100, 3, 10, 2)) * 0.5

    result = estimate_simultaneous_failure_probability(
        errors, 2.0
    )

    assert result["probability"] == 0.0


def test_probability_bounds():
    rng = np.random.default_rng(42)
    errors = rng.normal(size=(1000, 3, 30, 2))

    result = estimate_simultaneous_failure_probability(
        errors, 1.0
    )

    assert 0 <= result["probability"] <= 1
    assert result["standard_error"] >= 0


def test_invalid_shape():
    errors = np.zeros((100, 3, 10))

    with pytest.raises(ValueError):
        estimate_simultaneous_failure_probability(
            errors, 2.0
        )
