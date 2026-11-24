"""Iterative CDT loss for CIR, using positive Lamperti drift-implicit steps.

Important: the implicit numerical scheme is an adaptation of the paper's
Euler scheme. Its training bias must be checked by refining dt. This module
implements the paper's pathwise terminal objective, not the full guided PF.
"""
import math
import tensorflow as tf


def cir_lamperti_step(z, control, dw, dt, alpha, beta, sigma):
    """Positive drift-implicit step in z=2 sqrt(y)/sigma.

    dz = (a/z - b*z + c)dt + dW, a=2alpha/sigma^2-1/2, b=beta/2.
    Requires a>0 and beta>=0. c is frozen explicitly over the step.
    """
    a = 2.0 * alpha / (sigma * sigma) - 0.5
    b = beta / 2.0
    B = z + control * dt + dw
    denom = 2.0 * (1.0 + b * dt)
    # hypot-style evaluation; small positive root may suffer cancellation if B<0.
    return (B + tf.sqrt(tf.square(B) + 4.0 * (1.0 + b * dt) * a * dt)) / denom


def cdt_batch_loss(networks, x0, obs, dw, *, alpha=0.5, beta=0.2,
                   sigma=math.sqrt(0.05), R=0.01, horizon=0.2):
    """x0, obs: [batch]; dw: [steps,batch] with variance dt.

    The controlled X path is detached from neural parameter gradients as in
    the iterative CDT scheme. V uses the SAME Brownian increments as X.
    """
    x0 = tf.convert_to_tensor(x0, tf.float32)
    obs = tf.convert_to_tensor(obs, tf.float32)
    dw = tf.convert_to_tensor(dw, tf.float32)
    steps = dw.shape[0]
    if steps is None:
        raise ValueError("The number of time steps must be statically known")
    if alpha <= 0 or beta < 0 or sigma <= 0 or R <= 0 or horizon <= 0:
        raise ValueError("Invalid CIR/observation parameters")
    if 2 * alpha / sigma**2 - 0.5 <= 0:
        raise ValueError("Lamperti implicit step requires a>0")
    dt = float(horizon) / steps
    z = 2.0 * tf.sqrt(x0) / sigma
    v = networks.initial_value(x0, obs)
    for j in range(steps):
        x = 0.25 * sigma**2 * tf.square(z)
        tau = tf.ones_like(x) * (horizon - j * dt)
        n = networks.z_value(tau, tf.stop_gradient(x), obs)
        # c = -N; frozen during the forward simulation of X
        c = tf.stop_gradient(-n)
        v = v + (0.5 * tf.square(n) + c * n) * dt + n * dw[j]
        z = tf.stop_gradient(cir_lamperti_step(z, c, dw[j], dt, alpha, beta, sigma))
    terminal_x = 0.25 * sigma**2 * tf.square(z)
    log_likelihood = (-0.5 * tf.math.log(tf.constant(2 * math.pi * R, tf.float32))
                      - 0.5 * tf.square(obs - terminal_x) / R)
    residual = v + log_likelihood
    return tf.reduce_mean(tf.square(residual))
