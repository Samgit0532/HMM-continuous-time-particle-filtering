import numpy as np
from scripts.models.cir_model import CIRModel
from scripts.filters.cir_multidim import simulate_multidim
from scripts.experiments.run_cir_multidim_campaign import reference_means


def test_factorized_grid_reference_shape_and_initial_state():
    model = CIRModel(noise_variance=.01)
    _, obs = simulate_multidim(model, dimension=2, n_observations=3, seed=12)
    means, loss = reference_means(model, obs, n_grid=251, upper=8.)
    assert means.shape == (3, 2)
    np.testing.assert_allclose(means[0], model.y0)
    assert np.isfinite(means).all()
    assert np.isfinite(loss)
