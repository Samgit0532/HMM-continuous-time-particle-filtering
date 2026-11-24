import numpy as np
from scipy.stats import norm
from scripts.guidance.cir_numerical import CIRNumericalGuidance


def test_terminal_condition():
    h = CIRNumericalGuidance(R=0.1)
    x = np.array([0.5, 1., 2.])
    np.testing.assert_allclose(h.log_h(1., x, 1.3, 1.),
                               norm.logpdf(1.3, loc=x, scale=np.sqrt(.1)))
    np.testing.assert_allclose(h.grad_log_h(1., x, 1.3, 1.), (1.3-x)/.1, rtol=1e-3)


def test_positive_finite_and_gradient():
    h = CIRNumericalGuidance(R=.1)
    val = h.log_h(0., 1., 1.1, .2)
    grad = h.grad_log_h(0., 1., 1.1, .2)
    assert np.isfinite(val) and np.isfinite(grad)
    eps = .002
    check = (h.log_h(0., 1.+eps, 1.1, .2)-h.log_h(0., 1.-eps, 1.1, .2))/(2*eps)
    np.testing.assert_allclose(grad, check, rtol=.02, atol=.02)
