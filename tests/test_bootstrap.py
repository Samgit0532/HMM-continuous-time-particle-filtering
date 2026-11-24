"""Smoke test of the existing bootstrap filter on its Gaussian validation model."""
import numpy as np
from scripts.models.linear_gaussian import LinearGaussianModel, simulate_data
from scripts.filters.bootstrap import run_bootstrap


def test_bootstrap_returns_finite_estimates():
    params = dict(rho=0.95, sigma_x=0.3, sigma_y=0.5)
    _, observations = simulate_data(T=12, seed=42, **params)
    result = run_bootstrap(LinearGaussianModel(**params), observations, N=100, seed=42)
    assert len(result.means) == len(observations)
    assert np.all(np.isfinite(result.means))


def test_bootstrap_loglik_reproducible():
    params = dict(rho=0.95, sigma_x=0.3, sigma_y=0.5)
    _, observations = simulate_data(T=8, seed=11, **params)
    model = LinearGaussianModel(**params)
    first = run_bootstrap(model, observations, N=120, seed=123)
    second = run_bootstrap(model, observations, N=120, seed=123)
    assert len(first.log_likelihood_increments) == len(observations)
    assert np.all(np.isfinite(first.log_likelihood_increments))
    assert np.isclose(first.log_likelihood, first.log_likelihood_increments.sum())
    assert first.log_likelihood == second.log_likelihood
    assert np.array_equal(first.log_likelihood_increments, second.log_likelihood_increments)
