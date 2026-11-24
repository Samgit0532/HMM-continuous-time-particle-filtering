"""Sign convention test independent of trained checkpoint."""
import numpy as np
from scripts.guidance.cir_neural_adapter import CIRNeuralAdapter


def test_control_to_gradient_sign():
    adapter = CIRNeuralAdapter.__new__(CIRNeuralAdapter)
    adapter.sigma = 0.2
    class FakeNet:
        def z_value(self, tau, state, obs):
            import tensorflow as tf
            return tf.ones_like(state) * 0.4
    adapter.networks = FakeNet()
    result = adapter.grad_log_h(0., np.array([1., 4.]), 1.5, 0.2)
    np.testing.assert_allclose(result, [-2., -1.])
