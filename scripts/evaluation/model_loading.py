"""Load trained CDT networks without depending on test scripts."""
from pathlib import Path
import tensorflow as tf
from scripts.guidance.cir_neural import CIRNeuralGuidance


def load_model(checkpoint):
    checkpoint = Path(checkpoint)
    model = CIRNeuralGuidance()
    dummy = tf.ones((1,), dtype=tf.float32)
    model.initial_value(dummy, dummy)
    model.z_value(dummy, dummy, dummy)
    model.n0.load_weights(str(checkpoint / 'n0.weights.h5'))
    model.n.load_weights(str(checkpoint / 'n.weights.h5'))
    return model
