import numpy as np
from scripts.evaluation.cir_grid_reference import filter_cir_grid, compare_grids


def test_initial_known_state_and_likelihood():
    x0 = 1.2
    r = filter_cir_grid([x0], y0=1., R=.1, n_grid=51)
    assert r.means.shape == (1,)
    assert r.means[0] == 1.
    expected = -.5 * (np.log(2*np.pi*.1) + .2**2/.1)
    assert np.isclose(r.log_likelihood, expected)


def test_one_step_matches_cir_exact_conditional_mean_when_observation_is_weak():
    # For very large R, the posterior mean is nearly the CIR transition mean.
    r = filter_cir_grid([1., 1.], R=1e8, n_grid=601, upper=8.)
    expected = 1.*np.exp(-.2*.2) + (.5/.2)*(1.-np.exp(-.2*.2))
    assert abs(r.means[1] - expected) < 0.002
    assert abs(r.posterior_mass.sum()-1.) < 1e-10


def test_grid_refinement_stabilizes_filtering_mean():
    rows, runs = compare_grids([1.1, 1.05, 1.12], R=.01,
                               resolutions=(201, 401, 801), upper=6.)
    coarse = abs(runs[1].means[-1] - runs[0].means[-1])
    fine = abs(runs[2].means[-1] - runs[1].means[-1])
    assert fine < coarse + 1e-8
    assert fine < .002
    assert np.isfinite(rows[-1]['log_likelihood'])
