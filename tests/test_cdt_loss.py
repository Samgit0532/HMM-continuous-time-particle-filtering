import pytest

tf = pytest.importorskip('tensorflow')
import numpy as np
from scripts.guidance.cir_neural import CIRNeuralGuidance
from scripts.training.cdt_loss import cdt_batch_loss, cir_lamperti_step


def test_positive_lamperti_step():
    z = tf.constant([0.1, 1.0, 3.0])
    dw = tf.constant([-2.0, -0.3, 0.2])
    out = cir_lamperti_step(z, tf.zeros_like(z), dw, 0.01, 0.5, 0.2, np.sqrt(0.05))
    assert np.all(out.numpy() > 0)


def test_cdt_loss_has_gradients():
    tf.keras.utils.set_random_seed(42)
    net = CIRNeuralGuidance()
    rng = np.random.default_rng(42)
    dw = tf.constant(rng.normal(size=(5, 8)) * np.sqrt(0.2 / 5), tf.float32)
    with tf.GradientTape() as tape:
        loss = cdt_batch_loss(net, tf.ones([8]), tf.ones([8]) * 1.1, dw)
    params = net.n0.trainable_variables + net.n.trainable_variables
    grads = tape.gradient(loss, params)
    assert np.isfinite(float(loss.numpy()))
    assert all(g is not None and np.all(np.isfinite(g.numpy())) for g in grads)
