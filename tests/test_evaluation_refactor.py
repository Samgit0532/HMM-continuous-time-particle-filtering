"""Regression tests for reusable evaluation helpers."""
import numpy as np
from scripts.evaluation.control_metrics import control_metrics


def test_control_metrics_uses_network_prediction():
    import pytest
    tf = pytest.importorskip("tensorflow")
    class Dummy:
        def z_value(self, tau, state, observation):
            return tf.zeros_like(state)
    ref = dict(tau=np.array([0.1, 0.2], dtype='float32'),
               state=np.array([1., 2.], dtype='float32'),
               observation=np.array([1., 2.], dtype='float32'),
               reference=np.array([3., 4.]))
    result = control_metrics(Dummy(), ref)
    assert np.isclose(result['control_rmse'], np.sqrt(12.5))
    assert np.isclose(result['control_bias'], -3.5)
