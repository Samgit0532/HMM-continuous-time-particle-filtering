import numpy as np
from scripts.experiments.diagnose_cir_grid_mass import mass_diagnostics


def test_maximum_error_is_at_upper_boundary():
    r = mass_diagnostics(upper=8., n_grid=501)
    assert r['worst_previous_state'] == 8.
    assert 0.20 < r['max_transition_mass_error'] < 0.23


def test_interior_transition_mass_is_normalized():
    r = mass_diagnostics(upper=8., n_grid=501)
    for state in (1, 2, 4):
        assert np.isclose(r[f'mass_at_{state}'], 1., atol=1e-6)
