"""Basic reproducibility and observation tests for the CIR simulator."""
import numpy as np
from scripts.models.financial_diffusion import generate_trajectory


def test_cir_positive_and_reproducible():
    a = generate_trajectory(T=1.0, dt=0.01, observation_dt=0.1, seed=42)
    b = generate_trajectory(T=1.0, dt=0.01, observation_dt=0.1, seed=42)
    assert np.all(a.true_states >= 0)
    np.testing.assert_array_equal(a.true_states, b.true_states)
    np.testing.assert_array_equal(a.observations, b.observations)


def test_noise_variance_does_not_change_latent_path():
    args = dict(T=1.0, dt=0.01, observation_dt=0.1, seed=42)
    a = generate_trajectory(noise_variance=0.01, **args)
    b = generate_trajectory(noise_variance=0.5, **args)
    np.testing.assert_array_equal(a.true_states, b.true_states)
    assert len(a.observations) == len(a.observation_times)
