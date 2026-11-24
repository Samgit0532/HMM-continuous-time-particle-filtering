"""Independent numerical reference for CDT control; no training targets."""
import numpy as np
from scripts.training.cir_training_data import cir_transition
from scripts.guidance.cir_numerical import CIRNumericalGuidance


def make_reference(seed=2026, n_points=40, R=0.01, horizon=0.2,
                   alpha=0.5, beta=0.2, sigma=np.sqrt(0.05)):
    rng = np.random.default_rng(seed)
    h = CIRNumericalGuidance(alpha=alpha, beta=beta, sigma=sigma, R=R)
    states = cir_transition(rng, np.ones(n_points), 2.0, alpha, beta, sigma)
    tau = rng.uniform(0.02, horizon, n_points)
    targets = cir_transition(rng, np.ones(n_points), 2.0 + horizon, alpha, beta, sigma)
    observations = targets + rng.normal(0, np.sqrt(R), n_points)
    reference = np.array([
        -sigma * np.sqrt(y) * h.grad_log_h(0.0, y, obs, float(rem))
        for rem, y, obs in zip(tau, states, observations)
    ])
    if not np.all(np.isfinite(reference)):
        raise FloatingPointError('Non-finite reference controls')
    return dict(tau=tau.astype('float32'), state=states.astype('float32'),
                observation=observations.astype('float32'), reference=reference)


def control_metrics(networks, reference):
    import tensorflow as tf
    pred = networks.z_value(tf.convert_to_tensor(reference['tau']),
                            tf.convert_to_tensor(reference['state']),
                            tf.convert_to_tensor(reference['observation'])).numpy()
    truth = reference['reference']
    error = pred - truth
    return dict(control_rmse=float(np.sqrt(np.mean(error**2))),
                control_mae=float(np.mean(np.abs(error))),
                zero_control_rmse=float(np.sqrt(np.mean(truth**2))),
                control_bias=float(np.mean(error)))
