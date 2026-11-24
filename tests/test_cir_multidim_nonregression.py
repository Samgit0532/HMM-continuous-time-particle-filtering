"""Exact d=1 regression against the existing guided CIR filter."""
import numpy as np
import pytest
from scripts.models.cir_model import CIRModel
from scripts.filters.guided import run_guided
from scripts.filters.cir_multidim import run_multidim


class ZeroGuidance:
    def grad_log_h(self, t, y, observation, T):
        return np.zeros_like(y)


@pytest.mark.parametrize('method', ['lamperti', 'lognormal'])
@pytest.mark.parametrize('seed', [1000, 1001, 1002])
def test_dimension_one_matches_historical_guided_filter(method, seed):
    model = CIRModel(noise_variance=0.01)
    observations = np.array([1.03, 0.96, 1.12, 1.01, 0.89, 1.06])
    kw = dict(method=method, N=100, seed=seed, substeps=5, ess_threshold=0.5)
    old = run_guided(model, observations, ZeroGuidance(), **kw)
    new = run_multidim(model, observations[:, None], guidance=ZeroGuidance(), **kw)
    np.testing.assert_allclose(new.means[:, 0], old.means, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(new.ess, old.ess, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(new.log_likelihood, old.log_likelihood, rtol=1e-12, atol=1e-12)
