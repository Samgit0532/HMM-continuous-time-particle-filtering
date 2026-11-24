"""Repeat an existing CIR Monte Carlo comparison across saved independent datasets.

No model training or data generation occurs. Each dataset is compared using the
same filter seeds and the same neural checkpoint. Run from repository root.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

from scripts.experiments.cir_monte_carlo import MonteCarloConfig, run as run_one


@dataclass(frozen=True)
class MultiTrajectoryConfig:
    experiment_ids: tuple
    checkpoint: str = 'results/cdt_extreme_0.3_seed_42'
    filter_seeds: tuple = tuple(range(1000, 1030))
    N: int = 500
    substeps: int = 20
    methods: tuple = ('lamperti', 'lognormal')
    output_dir: str = 'results/monte_carlo_multi_trajectory'
    numerical_methods: tuple = ()
    numerical_rtol: float = 1e-7
    numerical_gradient_step: float = 1e-3
    numerical_backend: str = "original"


def summarize_datasets(per_dataset):
    """Summarize conditional variances across datasets (not pooled seeds).

    Each dataset contributes one independent conditional-variance estimate.
    The between-dataset SD measures heterogeneity, not an uncertainty interval.
    """
    frame = pd.DataFrame(per_dataset)
    needed = {'experiment_id', 'method', 'noise_variance', 'n_runs',
              'variance_log_likelihood', 'mean_rmse', 'mean_normalized_ess',
              'mean_runtime_s'}
    if not needed.issubset(frame.columns):
        raise ValueError(f'Missing columns: {sorted(needed - set(frame.columns))}')
    if frame.empty or frame.duplicated(['experiment_id', 'method']).any():
        raise ValueError('Empty data or duplicate dataset/method pairs')
    methods = set(frame.method)
    if any(set(group.method) != methods for _, group in frame.groupby('experiment_id')):
        raise ValueError('Every dataset must contain the same methods')
    if frame.noise_variance.nunique() != 1:
        raise ValueError('Use a separate experiment for each R')
    if frame.n_runs.nunique() != 1:
        raise ValueError('Each dataset must have the same number of filter seeds')
    result = frame.groupby('method', as_index=False).agg(
        n_datasets=('experiment_id', 'nunique'),
        n_filter_seeds_per_dataset=('n_runs', 'first'),
        mean_conditional_variance_log_likelihood=('variance_log_likelihood', 'mean'),
        sd_conditional_variance_across_datasets=('variance_log_likelihood', 'std'),
        mean_rmse=('mean_rmse', 'mean'),
        mean_normalized_ess=('mean_normalized_ess', 'mean'),
        mean_runtime_s=('mean_runtime_s', 'mean'),
    )
    return result.sort_values('method').reset_index(drop=True)


def run(config):
    ids = tuple(config.experiment_ids)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError('Provide at least two distinct dataset IDs')
    if len(config.filter_seeds) < 2 or len(set(config.filter_seeds)) != len(config.filter_seeds):
        raise ValueError('Provide at least two distinct filter seeds')
    out = Path(config.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}. Choose a new --output-dir.')
    # Preflight: ensure all datasets exist and have the same R before doing any work.
    from scripts.experiments.cir_data import load_experiment
    r_values = []
    for experiment_id in ids:
        frame = load_experiment(experiment_id)
        r_values.append(float(frame.iloc[0].noise_variance))
    if not np.allclose(r_values, r_values[0], rtol=0, atol=1e-12):
        raise ValueError('Dataset IDs must have the same observation-noise variance R')
    out.mkdir(parents=True, exist_ok=True)
    all_runs, all_summaries = [], []
    for index, experiment_id in enumerate(ids, 1):
        print(f'[{index}/{len(ids)}] Dataset {experiment_id}', flush=True)
        single = MonteCarloConfig(
            checkpoint=config.checkpoint, experiment_id=experiment_id,
            filter_seeds=tuple(config.filter_seeds), N=config.N,
            substeps=config.substeps, methods=tuple(config.methods),
            numerical_methods=tuple(config.numerical_methods),
            numerical_rtol=config.numerical_rtol,
            numerical_gradient_step=config.numerical_gradient_step,
            numerical_backend=config.numerical_backend,
            output_dir=str(out / 'datasets' / experiment_id),
        )
        runs, summary = run_one(single)
        all_runs.append(runs)
        summary = summary.copy()
        summary.insert(0, 'experiment_id', experiment_id)
        summary.insert(1, 'noise_variance', r_values[index - 1])
        all_summaries.append(summary)
    runs = pd.concat(all_runs, ignore_index=True)
    by_dataset = pd.concat(all_summaries, ignore_index=True)
    across = summarize_datasets(by_dataset)
    runs.to_csv(out / 'all_filter_runs.csv', index=False)
    by_dataset.to_csv(out / 'per_dataset_summary.csv', index=False)
    across.to_csv(out / 'across_datasets_summary.csv', index=False)
    (out / 'config.json').write_text(json.dumps({
        'experiment_ids': list(ids), 'checkpoint': config.checkpoint,
        'filter_seeds': list(config.filter_seeds), 'N': config.N,
        'substeps': config.substeps, 'methods': list(config.methods),
        'numerical_methods': list(config.numerical_methods),
        'numerical_rtol': config.numerical_rtol,
        'numerical_gradient_step': config.numerical_gradient_step,
        'numerical_backend': config.numerical_backend,
        'noise_variance': r_values[0],
    }, indent=2) + '\n', encoding='utf-8')
    return runs, by_dataset, across


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-ids', nargs='+', required=True)
    parser.add_argument('--checkpoint', default='results/cdt_extreme_0.3_seed_42')
    parser.add_argument('--filter-seeds', nargs='+', type=int, default=list(range(1000, 1030)))
    parser.add_argument('--N', type=int, default=500)
    parser.add_argument('--substeps', type=int, default=20)
    parser.add_argument('--output-dir', default='results/monte_carlo_multi_trajectory')
    parser.add_argument('--numerical-methods', nargs='*', choices=['lamperti', 'lognormal'], default=[])
    parser.add_argument('--numerical-rtol', type=float, default=1e-7)
    parser.add_argument('--numerical-gradient-step', type=float, default=1e-3)
    parser.add_argument('--numerical-backend', choices=['original', 'fast'], default='original')
    args = parser.parse_args()
    _, _, summary = run(MultiTrajectoryConfig(
        experiment_ids=tuple(args.experiment_ids), checkpoint=args.checkpoint,
        filter_seeds=tuple(args.filter_seeds), N=args.N,
        substeps=args.substeps, output_dir=args.output_dir,
        numerical_methods=tuple(args.numerical_methods),
        numerical_rtol=args.numerical_rtol,
        numerical_gradient_step=args.numerical_gradient_step,
        numerical_backend=args.numerical_backend))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
