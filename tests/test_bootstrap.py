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
