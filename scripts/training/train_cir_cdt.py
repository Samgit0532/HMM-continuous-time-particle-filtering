"""Train iterative CDT on CIR-based structured batches, with fixed validation."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import tensorflow as tf
from scripts.guidance.cir_neural import CIRNeuralGuidance
from scripts.training.cdt_loss import cdt_batch_loss
from scripts.training.cir_training_data import structured_batch
from scripts.evaluation.control_metrics import make_reference, control_metrics


def train(steps=500, batch_size=1000, seed=42, output='results/cdt_R_0.01',
          R=0.01, horizon=0.2, n_time_steps=20, learning_rate=1e-3,
          n_observations=10, validate_every=100, validation_points=40,
          extreme_fraction=0.0, extreme_sigma=3.0,
          alpha=0.5, beta=0.2, sigma=math.sqrt(0.05)):
    if batch_size % n_observations:
        raise ValueError('batch_size must be divisible by n_observations')
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    networks = CIRNeuralGuidance()
    optimizer = tf.keras.optimizers.Adam(learning_rate)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Fixed Monte Carlo batch, not used for optimization.
    val_rng = np.random.default_rng(seed + 10000)
    val_batch = structured_batch(val_rng, n_observations, batch_size // n_observations,
                                 R, horizon, n_time_steps, alpha=alpha, beta=beta, sigma=sigma,
                                 extreme_fraction=0.0)
    reference = make_reference(seed=seed + 20000, n_points=validation_points,
                               R=R, horizon=horizon, alpha=alpha, beta=beta, sigma=sigma)
    history = []
    for step in range(1, steps + 1):
        x0, obs, dw = structured_batch(rng, n_observations,
                                       batch_size // n_observations,
                                       R, horizon, n_time_steps, alpha=alpha, beta=beta, sigma=sigma,
                                       extreme_fraction=extreme_fraction,
                                       extreme_sigma=extreme_sigma)
        with tf.GradientTape() as tape:
            loss = cdt_batch_loss(networks, x0, obs, dw,
                                  alpha=alpha, beta=beta, sigma=sigma, R=R, horizon=horizon)
        variables = networks.n0.trainable_variables + networks.n.trainable_variables
        grads = tape.gradient(loss, variables)
        if any(g is None for g in grads):
            raise RuntimeError('A network parameter has no gradient')
        optimizer.apply_gradients(zip(grads, variables))
        value = float(loss.numpy())
        if not np.isfinite(value):
            raise FloatingPointError(f'Non-finite loss at step {step}')
        record = {'step': step, 'train_loss': value}
        if step == 1 or step % validate_every == 0 or step == steps:
            record['validation_loss'] = float(cdt_batch_loss(
                networks, *val_batch, alpha=alpha, beta=beta, sigma=sigma, R=R, horizon=horizon).numpy())
            record.update(control_metrics(networks, reference))
            print(f"step={step:5d} train={value:.5g} val={record['validation_loss']:.5g} "
                  f"control_RMSE={record['control_rmse']:.5g} "
                  f"zero_baseline={record['zero_control_rmse']:.5g}")
        history.append(record)
    networks.n0.save_weights(str(output / 'n0.weights.h5'))
    networks.n.save_weights(str(output / 'n.weights.h5'))
    config = dict(steps=steps, batch_size=batch_size, seed=seed, R=R,
                  horizon=horizon, n_time_steps=n_time_steps,
                  learning_rate=learning_rate, n_observations=n_observations,
                  validation_points=validation_points, architecture='3x64 tanh',
                  alpha=alpha, beta=beta, sigma=sigma,
                  extreme_fraction=extreme_fraction, extreme_sigma=extreme_sigma)
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    import csv
    with (output / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step','train_loss','validation_loss',
                'control_rmse','control_mae','zero_control_rmse','control_bias'])
        writer.writeheader()
        writer.writerows(history)
    return networks, history


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=1000)
    parser.add_argument('--n-observations', type=int, default=10)
    parser.add_argument('--validation-points', type=int, default=40)
    parser.add_argument('--validate-every', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--R', type=float, default=0.01)
    parser.add_argument('--output', default='results/cdt_R_0.01')
    parser.add_argument('--extreme-fraction', type=float, default=0.0)
    parser.add_argument('--extreme-sigma', type=float, default=3.0)
    args = parser.parse_args()
    train(steps=args.steps, batch_size=args.batch_size, seed=args.seed,
          R=args.R, output=args.output, n_observations=args.n_observations,
          validation_points=args.validation_points, validate_every=args.validate_every,
          extreme_fraction=args.extreme_fraction, extreme_sigma=args.extreme_sigma)
