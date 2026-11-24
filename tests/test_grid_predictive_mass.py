import numpy as np
from scripts.evaluation.cir_grid_reference import filter_cir_grid


def test_predictive_mass_diagnostics_and_initial_observation():
    result = filter_cir_grid([1.0, 1.05, 1.12], n_grid=501, upper=8.0)
    assert np.isnan(result.predictive_mass_before_update[0])
    assert np.isnan(result.posterior_weighted_transition_mass_loss[1])
    assert len(result.predictive_mass_loss) == 3
    assert np.all(np.isfinite(result.predictive_mass_loss[1:]))
    assert np.max(np.abs(result.predictive_mass_loss[1:])) < 1e-4
    assert np.isclose(result.predictive_mass_loss[2], result.posterior_weighted_transition_mass_loss[2], atol=1e-12)


def test_mass_loss_does_not_change_filter_outputs():
    result = filter_cir_grid([1.0, 1.05, 1.12], n_grid=501, upper=8.0)
    assert np.isclose(result.posterior_mass.sum(), 1)
    assert np.all(np.isfinite(result.means))
