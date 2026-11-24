import numpy as np
from scripts.models.cir_model import CIRModel
from scripts.filters.cir_multidim import run_multidim, simulate_multidim

class ZeroGuidance:
    def grad_log_h(self, t, y, observation, T):
        return np.zeros_like(y)


def test_shapes_and_determinism():
    model = CIRModel(noise_variance=.01)
    states, obs = simulate_multidim(model, dimension=5, n_observations=8, seed=42)
    assert states.shape == obs.shape == (8, 5)
    a = run_multidim(model, obs, N=30, seed=1)
    b = run_multidim(model, obs, N=30, seed=1)
    np.testing.assert_array_equal(a.means, b.means)
    assert a.means.shape == (8, 5)
    assert np.all((a.ess >= 1-1e-9) & (a.ess <= 30+1e-9))


def test_guided_finite_and_joint():
    model = CIRModel(noise_variance=.01)
    _, obs = simulate_multidim(model, dimension=3, n_observations=4, seed=3)
    for method in ('lamperti', 'lognormal'):
        out = run_multidim(model, obs, guidance=ZeroGuidance(), method=method,
                           N=20, substeps=2, seed=7)
        assert np.isfinite(out.means).all()
        assert np.isfinite(out.log_likelihood)
