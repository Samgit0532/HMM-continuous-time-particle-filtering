"""TensorFlow networks for the CDT formulation (Paper 1, eqs. 9-13).

N0 approximates -log h at the START of one observation interval.
N approximates Z = sigma_CIR(y) * d_y(-log h).
The optimal state-space control is c = -N.
"""
import tensorflow as tf


def mlp(input_dim, width=64, depth=3):
    layers = [tf.keras.layers.Input(shape=(input_dim,))]
    for _ in range(depth):
        layers.append(tf.keras.layers.Dense(width, activation="tanh"))
    layers.append(tf.keras.layers.Dense(1))
    return tf.keras.Sequential(layers)


class CIRNeuralGuidance(tf.Module):
    def __init__(self, width=64, depth=3, name=None):
        super().__init__(name=name)
        self.n0 = mlp(2, width, depth)
        self.n = mlp(3, width, depth)

    def initial_value(self, state, observation):
        return tf.squeeze(self.n0(tf.stack([state, observation], axis=-1)), -1)

    def z_value(self, tau, state, observation):
        # tau is remaining time until the next observation
        return tf.squeeze(self.n(tf.stack([tau, state, observation], axis=-1)), -1)

    def control(self, tau, state, observation):
        return -self.z_value(tau, state, observation)
