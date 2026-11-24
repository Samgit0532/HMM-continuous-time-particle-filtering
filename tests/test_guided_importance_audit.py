"""Independent numerical checks of the CIR guided proposal change of measure.

These tests check a single substep, not continuous-time Doob convergence.
"""
import numpy as np
import pytest
from scipy.stats import ncx2

from scripts.filters.guided import (
    _cir_logpdf, _step_lamperti, _step_lognormal,
)

ALPHA, BETA, SIGMA = 0.5, 0.2, np.sqrt(0.05)


@pytest.mark.parametrize('method', ['lamperti', 'lognormal'])
@pytest.mark.parametrize('initial', [0.03, 1.0, 3.0])
def test_proposal_change_of_measure(method, initial):
    """Under q, E[p/q]=1 and E[Y p/q]=E_CIR[Y]."""
    n, dt = 50000, 0.02
    y = np.full(n, initial)
    drift = ALPHA - BETA * y + 0.15 * SIGMA * np.sqrt(y)
    rng = np.random.default_rng(1024)
    if method == 'lamperti':
        yn, logq = _step_lamperti(y, drift, ALPHA, BETA, SIGMA, dt, rng)
    else:
        yn, logq = _step_lognormal(y, drift, SIGMA, dt, rng)
    assert np.all(np.isfinite(yn)) and np.all(yn > 0)
    assert np.all(np.isfinite(logq))
    ratio = np.exp(_cir_logpdf(yn, y, ALPHA, BETA, SIGMA, dt) - logq)
    assert np.all(np.isfinite(ratio))
    # The CIR conditional mean is known analytically.
    expected_mean = initial * np.exp(-BETA * dt) + ALPHA / BETA * (1 - np.exp(-BETA * dt))
    # MC tolerances are intentionally conservative for the low-state case.
    assert abs(ratio.mean() - 1) < 0.025
    assert abs(np.mean(ratio * yn) - expected_mean) < 0.025 * max(1, expected_mean)


def test_cir_logpdf_matches_exact_transition():
    y = np.array([0.02, 0.3, 1.0, 4.0])
    dt = 0.02
    e = np.exp(-BETA * dt)
    scale = SIGMA**2 * (-np.expm1(-BETA * dt)) / (4 * BETA)
    df = 4 * ALPHA / SIGMA**2
    nc = e * y / scale
    next_y = np.array([0.03, 0.35, 0.9, 4.1])
    expected = ncx2.logpdf(next_y / scale, df, nc) - np.log(scale)
    np.testing.assert_allclose(_cir_logpdf(next_y, y, ALPHA, BETA, SIGMA, dt), expected)
