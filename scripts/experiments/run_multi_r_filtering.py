"""Resumable matched multi-R filtering campaign (no numerical Doob filtering).

Run from repository root. Every completed (R, data seed, training seed) job
is saved separately. Bootstrap is run only for the first training seed.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.experiments.cir_data import make_dataset
from scripts.experiments.cir_monte_carlo import MonteCarloConfig, run as run_one

R_VALUES = (1.0, 0.25, 0.0625, 0.015625, 0.01)


def prepare_data(path, r_values, data_seeds):
    path = Path(path)
    if path.exists():
        frame = pd.read_csv(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = make_dataset(noise_variances=r_values, seeds=data_seeds, output=path)
    expected = {f'seed_{s}_R_{r:g}' for s in data_seeds for r in r_values}
    if not expected.issubset(set(frame.experiment_id)):
        raise ValueError('Dataset file is missing requested experiments')
    for seed in data_seeds:
        blocks = [frame.loc[frame.experiment_id == f'seed_{seed}_R_{r:g}'].sort_values('time') for r in r_values]
        for b in blocks[1:]:
            if not np.array_equal(blocks[0].time.to_numpy(), b.time.to_numpy()) or not np.allclose(blocks[0].true_state, b.true_state, atol=1e-12, rtol=0):
                raise ValueError(f'Latent path mismatch for data seed {seed}')
    return path


def aggregate(raw):
    keys = ['noise_variance', 'experiment_id', 'method', 'training_seed']
    per = raw.groupby(keys, dropna=False).agg(
        n_runs=('filter_seed', 'size'),
        mean_rmse=('rmse', 'mean'),
        sd_rmse=('rmse', 'std'),
        mean_normalized_ess=('mean_normalized_ess', 'mean'),
        mean_log_likelihood=('log_likelihood', 'mean'),
        variance_log_likelihood=('log_likelihood', 'var'),
        mean_runtime_s=('runtime_s', 'mean'),
    ).reset_index()
    across = per.groupby(['noise_variance', 'method'], as_index=False).agg(
        n_combinations=('experiment_id', 'size'),
        mean_rmse=('mean_rmse', 'mean'),
        mean_normalized_ess=('mean_normalized_ess', 'mean'),
        mean_conditional_variance_log_likelihood=('variance_log_likelihood', 'mean'),
        mean_runtime_s=('mean_runtime_s', 'mean'),
    )
    return per, across


def save_csv_atomic(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def run(output_dir, data_seeds=(42, 43, 44), training_seeds=(42, 43, 44),
        filter_seeds=tuple(range(1000, 1005)), N=500, substeps=20,
        r_values=R_VALUES):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if len(filter_seeds) < 2 or len(set(filter_seeds)) != len(filter_seeds):
        raise ValueError('At least two distinct filter seeds required')
    if not training_seeds or not data_seeds or len(set(training_seeds)) != len(training_seeds) or len(set(data_seeds)) != len(data_seeds):
        raise ValueError('Training/data seeds must be nonempty and unique')
    manifest = dict(r_values=list(r_values), data_seeds=list(data_seeds),
                    training_seeds=list(training_seeds), filter_seeds=list(filter_seeds),
                    N=N, substeps=substeps, methods=['lamperti', 'lognormal'],
                    checkpoint_root='results/cdt_multi_r_2000/models')
    manifest_path = out / 'config.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Existing output directory has a different configuration')
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    dataset_path = prepare_data(out / 'cir_multi_r_data.csv', r_values, data_seeds)
    rows = []
    total = len(r_values) * len(data_seeds) * len(training_seeds)
    i = 0
    for r in r_values:
        for data_seed in data_seeds:
            experiment_id = f'seed_{data_seed}_R_{r:g}'
            for training_seed in training_seeds:
                i += 1
                checkpoint = Path('results/cdt_multi_r_2000/models') / f'R_{r:g}_extreme_0.3_seed_{training_seed}'
                if not all((checkpoint / name).exists() for name in ('config.json', 'n0.weights.h5', 'n.weights.h5')):
                    raise FileNotFoundError(f'Incomplete checkpoint: {checkpoint}')
                job_dir = out / 'individual' / f'R_{r:g}' / f'data_{data_seed}' / f'train_{training_seed}'
                csv = job_dir / 'filter_runs.csv'
                if csv.exists():
                    raw = pd.read_csv(csv)
                    expected_methods = {'lamperti', 'lognormal'} | ({'bootstrap'} if training_seed == training_seeds[0] else set())
                    expected_pairs = {(method, seed) for method in expected_methods for seed in filter_seeds}
                    actual_pairs = set(zip(raw.method, raw.filter_seed))
                    if actual_pairs != expected_pairs or len(raw) != len(expected_pairs):
                        raise ValueError(f'Incomplete or unexpected cached job: {csv}')
                    print(f'[{i}/{total}] SKIP {experiment_id} train={training_seed}', flush=True)
                else:
                    print(f'[{i}/{total}] RUN R={r:g} data={data_seed} train={training_seed}', flush=True)
                    cfg = MonteCarloConfig(checkpoint=str(checkpoint), experiment_id=experiment_id,
                        filter_seeds=tuple(filter_seeds), N=N, substeps=substeps,
                        include_bootstrap=(training_seed == training_seeds[0]),
                        output_dir=str(job_dir), data_file=str(dataset_path))
                    raw, _ = run_one(cfg)
                raw = raw.copy()
                raw['training_seed'] = float(training_seed)
                raw.loc[raw.method == 'bootstrap', 'training_seed'] = np.nan
                rows.append(raw)
                # Persist partial results after each completed job.
                combined = pd.concat(rows, ignore_index=True)
                save_csv_atomic(combined, out / 'all_filter_runs.csv')
                per, across = aggregate(combined)
                save_csv_atomic(per, out / 'per_dataset_network_summary.csv')
                save_csv_atomic(across, out / 'across_r_summary.csv')
    return across


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output-dir')
    parser.add_argument('--filter-seeds', nargs='+', type=int)
    args = parser.parse_args()
    if args.smoke:
        kwargs = dict(data_seeds=(42,), training_seeds=(42,),
                      filter_seeds=tuple(args.filter_seeds or (1000, 1001)), N=50, substeps=5)
        default_out = 'results/multi_r_filter_smoke_v2'
    else:
        kwargs = dict(filter_seeds=tuple(args.filter_seeds or range(1000, 1005)))
        default_out = 'results/multi_r_filter_intermediate'
    summary = run(args.output_dir or default_out, **kwargs)
    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()
