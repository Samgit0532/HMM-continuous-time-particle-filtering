import numpy as np
import pytest
from scripts.guidance.cir_numerical import CIRNumericalGuidance
from scripts.guidance.cir_numerical_fast import CIRFastNumericalGuidance


@pytest.mark.parametrize('R', [0.01, 0.1])
@pytest.mark.parametrize('tau', [0.02, 0.2])
def test_matches_independent_quad(R, tau):
    slow = CIRNumericalGuidance(R=R)
    fast = CIRFastNumericalGuidance(R=R)
    states = np.array([0.25, 1.0, 2.0])
    obs = 1.1
    np.testing.assert_allclose(fast.log_h(0, states, obs, tau),
                               slow.log_h(0, states, obs, tau), atol=0.004, rtol=0.002)
    np.testing.assert_allclose(fast.grad_log_h(0, states, obs, tau),
                               slow.grad_log_h(0, states, obs, tau), atol=0.03, rtol=0.015)


def test_terminal_and_shapes():
    fast = CIRFastNumericalGuidance(R=0.01)
    x = np.array([0.4, 1.0])
    np.testing.assert_allclose(fast.grad_log_h(0, x, 0.8, 0), (0.8-x)/0.01, atol=1e-7)
    assert np.isfinite(fast.grad_log_h(0, 1.0, 1.1, 0.2))
