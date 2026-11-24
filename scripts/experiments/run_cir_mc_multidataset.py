"""Run the existing CIR grid-reference and MC-error scripts across datasets.

No training; no numerical Doob filtering. Run from the HMM repository root.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def aggregate(raw):
    required = {'experiment_id', 'N', 'method', 'mc_rmse', 'state_rmse',
                'normalized_ess', 'runtime_s', 'filter_seed'}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if raw.duplicated(['experiment_id', 'N', 'method', 'filter_seed']).any():
        raise ValueError('Duplicate dataset/N/method/filter_seed combinations')
    per_dataset = raw.groupby(['experiment_id', 'N', 'method'], as_index=False).agg(
        n_runs=('filter_seed', 'size'), mean_mc_rmse=('mc_rmse', 'mean'),
        sd_mc_rmse=('mc_rmse', 'std'), mean_state_rmse=('state_rmse', 'mean'),
        mean_normalized_ess=('normalized_ess', 'mean'),
        mean_runtime_s=('runtime_s', 'mean'))
    across = per_dataset.groupby(['N', 'method'], as_index=False).agg(
        n_datasets=('experiment_id', 'nunique'),
        mean_mc_rmse=('mean_mc_rmse', 'mean'),
        sd_dataset_mean_mc_rmse=('mean_mc_rmse', 'std'),
        mean_state_rmse=('mean_state_rmse', 'mean'),
        mean_normalized_ess=('mean_normalized_ess', 'mean'),
        mean_runtime_s=('mean_runtime_s', 'mean'))
    return per_dataset, across


def invoke(module, *args):
    subprocess.run([sys.executable, '-m', module, *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--R', default='0.01')
    p.add_argument('--training-seed', type=int, default=42)
    p.add_argument('--particle-counts', nargs='+', type=int, default=[50, 100, 250, 500])
    p.add_argument('--filter-seeds', nargs='+', type=int, default=list(range(1000, 1010)))
    p.add_argument('--substeps', type=int, default=20)
    p.add_argument('--upper', type=float, default=12.0)
    p.add_argument('--grids', nargs='+', type=int, default=[251, 501, 1001])
    p.add_argument('--data-file', default='data/cir_experiments.csv')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--output-dir', default='results/mc_reference_multidataset_R001')
    p.add_argument('--force', action='store_true', help='Recompute completed dataset runs')
    args = p.parse_args()
    if not args.data_seeds or len(set(args.data_seeds)) != len(args.data_seeds):
        p.error('Provide distinct data seeds')
    if not args.filter_seeds or len(set(args.filter_seeds)) != len(args.filter_seeds):
        p.error('Provide distinct filter seeds')
    if min(args.particle_counts) < 2 or args.substeps < 1:
        p.error('Invalid particle count or substeps')
    checkpoint = args.checkpoint or f'results/cdt_multi_r_2000/models/R_{args.R}_extreme_0.3_seed_{args.training_seed}'
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args))
    config['checkpoint'] = checkpoint
    config.pop('force')
    cfg = out / 'config.json'
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        p.error('Existing output directory has different configuration; choose a new --output-dir')
    cfg.write_text(json.dumps(config, indent=2) + '\n')
    all_runs = []
    for data_seed in args.data_seeds:
        experiment_id = f'seed_{data_seed}_R_{args.R}'
        folder = out / experiment_id
        folder.mkdir(exist_ok=True)
        reference_dir = folder / 'grid_reference'
        reference = reference_dir / 'reference_means.csv'
        if args.force or not reference.exists():
            print(f'[{experiment_id}] Building grid reference', flush=True)
            invoke('scripts.experiments.run_cir_grid_reference',
                   '--experiment-id', experiment_id, '--data-file', args.data_file,
                   '--upper', args.upper, '--grids', *args.grids,
                   '--output-dir', reference_dir)
        conv = pd.read_csv(reference_dir / 'grid_convergence.csv')
        if not np.isfinite(conv['log_likelihood']).all():
            raise ValueError(f'Non-finite grid log likelihood: {experiment_id}')
        if len(conv) > 1 and float(conv['max_mean_change_vs_previous'].iloc[-1]) > 1e-5:
            raise ValueError(f'Grid resolution has not converged: {experiment_id}')
        runs_file = folder / 'filter_runs_with_mc_error.csv'
        if args.force or not runs_file.exists():
            print(f'[{experiment_id}] Filtering', flush=True)
            invoke('scripts.experiments.run_cir_mc_reference',
                   '--experiment-id', experiment_id, '--checkpoint', checkpoint,
                   '--reference-csv', reference, '--data-file', args.data_file,
                   '--particle-counts', *args.particle_counts,
                   '--filter-seeds', *args.filter_seeds,
                   '--substeps', args.substeps, '--output-dir', folder)
        runs = pd.read_csv(runs_file)
        expected = {(n, m, s) for n in args.particle_counts
                    for m in ('bootstrap', 'lamperti', 'lognormal')
                    for s in args.filter_seeds}
        actual = set(zip(runs['N'], runs['method'], runs['filter_seed']))
        if actual != expected:
            raise ValueError(f'Incomplete or unexpected runs in {experiment_id}')
        all_runs.append(runs)
    raw = pd.concat(all_runs, ignore_index=True)
    per_dataset, across = aggregate(raw)
    raw.to_csv(out / 'all_filter_runs.csv', index=False)
    per_dataset.to_csv(out / 'per_dataset_summary.csv', index=False)
    across.to_csv(out / 'across_datasets_summary.csv', index=False)
    print('\nAcross-dataset summary:\n' + across.to_string(index=False))
    print(f'\nSaved results to {out}')


if __name__ == '__main__':
    main()
