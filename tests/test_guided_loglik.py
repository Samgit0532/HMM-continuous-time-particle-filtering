"""Regression tests for the guided filter's marginal likelihood bookkeeping."""
import numpy as np
from scipy.stats import norm
from scripts.filters.guided import run_guided


class DummyModel:
    alpha = 0.5
    beta = 0.2
    sigma = np.sqrt(0.05)
    y0 = 1.0
    observation_dt = 0.2
    noise_variance = 0.01


class ZeroGuidance:
    def grad_log_h(self, t, y, x, T):
        return np.zeros_like(y)


def test_initial_observation_likelihood_is_exact():
    model = DummyModel()
    x = 1.12
    for method in ('lamperti', 'lognormal'):
        result = run_guided(model, [x], ZeroGuidance(), method=method, N=100, seed=11)
        expected = norm.logpdf(x, loc=model.y0, scale=np.sqrt(model.noise_variance))
        np.testing.assert_allclose(result.log_likelihood, expected, atol=1e-12)
        np.testing.assert_allclose(result.log_likelihood_increments, [expected], atol=1e-12)
        np.testing.assert_allclose(result.means, [model.y0], atol=1e-12)
        np.testing.assert_allclose(result.ess, [100], atol=1e-10)


def test_log_likelihood_increments_sum_and_are_reproducible():
    model = DummyModel()
    observations = [1.0, 1.1, 0.95, 1.05]
    for method in ('lamperti', 'lognormal'):
        a = run_guided(model, observations, ZeroGuidance(), method=method,
                       N=200, seed=123, substeps=3, ess_threshold=0.5)
        b = run_guided(model, observations, ZeroGuidance(), method=method,
                       N=200, seed=123, substeps=3, ess_threshold=0.5)
        assert len(a.log_likelihood_increments) == len(observations)
        assert np.isfinite(a.log_likelihood)
        np.testing.assert_allclose(a.log_likelihood, a.log_likelihood_increments.sum())
        np.testing.assert_array_equal(a.log_likelihood_increments, b.log_likelihood_increments)
        np.testing.assert_array_equal(a.means, b.means)
        np.testing.assert_array_equal(a.ess, b.ess)
