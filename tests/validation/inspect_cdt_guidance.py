"""Post-training validation of CIR CDT control against independent quadrature.

Run: python -m tests.validation.inspect_cdt_guidance --checkpoint results/cdt_structured_full
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from scripts.guidance.cir_neural import CIRNeuralGuidance
from scripts.guidance.cir_numerical import CIRNumericalGuidance
from scripts.evaluation.control_metrics import make_reference, control_metrics
from scripts.evaluation.model_loading import load_model


def predict(model, tau, state, observation):
    return np.asarray(model.z_value(
        tf.constant(tau, tf.float32), tf.constant(state, tf.float32),
        tf.constant(observation, tf.float32)).numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--test-points', type=int, default=200)
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--observation', type=float, default=1.5)
    parser.add_argument('--grid-points', type=int, default=50)
    args = parser.parse_args()
    checkpoint = args.checkpoint
    config = json.loads((checkpoint / 'config.json').read_text())
    R = float(config['R'])
    horizon = float(config['horizon'])
    alpha = float(config.get('alpha', 0.5))
    beta = float(config.get('beta', 0.2))
    sigma = float(config.get('sigma', math.sqrt(0.05)))
    model = load_model(checkpoint)
    out = checkpoint / 'validation_extra'
    out.mkdir(parents=True, exist_ok=True)

    # Independent test set; not the validation set used during training.
    ref = make_reference(seed=args.seed, n_points=args.test_points, R=R,
                         horizon=horizon, alpha=alpha, beta=beta, sigma=sigma)
    metrics = control_metrics(model, ref)
    metrics['relative_rmse_to_zero'] = metrics['control_rmse'] / metrics['zero_control_rmse']
    (out / 'test_metrics.json').write_text(json.dumps(metrics, indent=2))
    print('Independent test:', json.dumps(metrics, indent=2))

    pred = predict(model, ref['tau'], ref['state'], ref['observation'])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(ref['reference'], pred, alpha=0.6, s=15)
    bounds = [min(np.min(ref['reference']), np.min(pred)),
              max(np.max(ref['reference']), np.max(pred))]
    ax.plot(bounds, bounds, '--', color='black', linewidth=1)
    ax.set(xlabel='Numerical control N*', ylabel='Neural control N', title='Held-out control predictions')
    fig.tight_layout()
    fig.savefig(out / 'control_scatter.png', dpi=160)
    plt.close(fig)

    # Grid plots at fixed observation and three remaining times.
    h = CIRNumericalGuidance(alpha=alpha, beta=beta, sigma=sigma, R=R)
    y_grid = np.linspace(0.3, 3.0, args.grid_points)
    tau_grid = [0.025, 0.1, horizon]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    with (out / 'control_curves.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['tau', 'state', 'observation', 'numerical_N', 'neural_N'])
        for ax, tau in zip(axes, tau_grid):
            numerical = np.array([-sigma * np.sqrt(y) * h.grad_log_h(
                0.0, float(y), args.observation, float(tau)) for y in y_grid])
            neural = predict(model, np.full_like(y_grid, tau), y_grid,
                             np.full_like(y_grid, args.observation))
            for y, exact, estimated in zip(y_grid, numerical, neural):
                writer.writerow([tau, y, args.observation, exact, estimated])
            ax.plot(y_grid, numerical, label='Numerical', linewidth=2)
            ax.plot(y_grid, neural, '--', label='Neural', linewidth=2)
            ax.set(xlabel='Current state y', title=f'Remaining time = {tau:.3f}')
            ax.grid(alpha=0.25)
        axes[0].set_ylabel('Control N')
        axes[0].legend()
        fig.suptitle(f'CDT control vs numerical reference (observation={args.observation}, R={R})')
        fig.tight_layout()
        fig.savefig(out / 'control_curves.png', dpi=160)
        plt.close(fig)
    print(f'Saved plots and metrics to {out}')


if __name__ == '__main__':
    main()
