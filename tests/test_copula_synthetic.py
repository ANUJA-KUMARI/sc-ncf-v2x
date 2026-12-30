
import numpy as np
import pytest


def make_synthetic_sender_residuals(
    n_senders,
    n_scenes=12,
    samples_per_scene=128,
    seed=42
):
    if n_senders not in (2, 3, 4):
        raise ValueError("n_senders must be 2, 3, or 4")

    rng = np.random.default_rng(seed)

    residuals = np.zeros(
        (n_scenes, samples_per_scene, n_senders)
    )

    planted_corr = np.zeros(
        (n_scenes, n_senders, n_senders)
    )

    planted_nu = np.zeros(n_scenes)

    for scene in range(n_scenes):

        rho = 0.15 + 0.4 * scene / max(n_scenes - 1, 1)

        R = (
            (1 - rho) * np.eye(n_senders)
            + rho * np.ones((n_senders, n_senders))
        )

        nu = float(4 + scene % 7)

        L = np.linalg.cholesky(R)

        z = rng.standard_normal(
            (samples_per_scene, n_senders)
        ) @ L.T

        scale = np.sqrt(
            rng.chisquare(nu, size=samples_per_scene) / nu
        )

        residuals[scene] = z / scale[:, None]
        planted_corr[scene] = R
        planted_nu[scene] = nu

    return residuals, planted_corr, planted_nu


@pytest.mark.parametrize("n_senders", [2, 3, 4])
def test_synthetic_data_shapes_and_values(n_senders):

    residuals, corr, nu = make_synthetic_sender_residuals(
        n_senders=n_senders
    )

    assert residuals.shape == (12, 128, n_senders)
    assert corr.shape == (12, n_senders, n_senders)
    assert nu.shape == (12,)

    assert np.all(np.isfinite(residuals))


@pytest.mark.parametrize("n_senders", [2, 3, 4])
def test_planted_correlation_matrices(n_senders):

    _, corr, _ = make_synthetic_sender_residuals(n_senders)

    for R in corr:

        assert np.allclose(R, R.T)
        assert np.allclose(np.diag(R), 1.0)

        eigenvalues = np.linalg.eigvalsh(R)
        assert np.all(eigenvalues > 0)


def test_planted_degrees_of_freedom():

    _, _, nu = make_synthetic_sender_residuals(2)

    assert np.all(nu > 2.1)
