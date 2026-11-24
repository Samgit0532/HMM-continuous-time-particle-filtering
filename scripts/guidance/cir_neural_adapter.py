"""Adapt a trained CDT control N to the guided filter's grad_log_h API."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from scripts.guidance.cir_neural import CIRNeuralGuidance

class CIRNeuralAdapter:
    def __init__(self, checkpoint, *, alpha, beta, sigma, R, horizon, atol=1e-7):
        checkpoint = Path(checkpoint)
        cfg = json.loads((checkpoint / 'config.json').read_text())
        for name, expected in [('alpha', alpha), ('beta', beta), ('sigma', sigma),
                               ('R', R), ('horizon', horizon)]:
            if not np.isclose(float(cfg[name]), float(expected), rtol=1e-5, atol=atol):
                raise ValueError(f'Checkpoint {name}={cfg[name]} != experiment {expected}')
        self.sigma = float(sigma)
        self.networks = CIRNeuralGuidance()
        dummy = tf.ones((1,), dtype=tf.float32)
        self.networks.initial_value(dummy, dummy)
        self.networks.z_value(dummy, dummy, dummy)
        self.networks.n0.load_weights(str(checkpoint / 'n0.weights.h5'))
        self.networks.n.load_weights(str(checkpoint / 'n.weights.h5'))

    def grad_log_h(self, t, y, observation, T):
        y = np.asarray(y, dtype=float)
        if np.any(y <= 0):
            raise ValueError('Neural CIR guidance requires strictly positive states')
        tau = max(0.0, float(T-t))
        n = self.networks.z_value(
            tf.convert_to_tensor(np.full(y.shape, tau), dtype=tf.float32),
            tf.convert_to_tensor(y, dtype=tf.float32),
            tf.convert_to_tensor(np.full(y.shape, observation), dtype=tf.float32)
        ).numpy()
        return -np.asarray(n, dtype=float)/(self.sigma*np.sqrt(y))
