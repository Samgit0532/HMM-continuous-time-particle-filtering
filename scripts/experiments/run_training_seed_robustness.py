"""Evaluate CDT training-seed robustness, reusing prior seed-42 results.

Run from HMM repository root. Does not modify existing outputs or train models.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-file', default='results/multi_r_filter_intermediate/cir_multi_r_data.csv')
    p.add_argument('--results-root', default='results')
    p.add_argument('--output-dir', default='results/training_seed_robustness')
    p.add_argument('--R-values', nargs='+', default=['0.01', '0.0625', '1'])
    p.add_argument('--data-seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--training-seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--particle-counts', nargs='+', type=int, default=[100, 500])
    p.add_argument('--filter-seeds', nargs='+', type=int, default=list(range(1000, 1010)))
    p.add_argument('--substeps', type=int, default=20)
    a = p.parse_args()
    for field in ('R_values', 'data_seeds', 'training_seeds', 'particle_counts', 'filter_seeds'):
        values = getattr(a, field)
        if not values or len(values) != len(set(values)):
            p.error(f'{field} must be nonempty and unique')
    if min(a.particle_counts) < 2 or a.substeps < 1:
        p.error('Invalid particle count or substeps')

    root = Path(a.results_root)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = vars(a).copy()
    cfg = out / 'config.json'
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        p.error('Output directory contains a different configuration')
    cfg.write_text(json.dumps(config, indent=2) + '\n')

    from scripts.experiments.cir_data import load_experiment
    from scripts.models.cir_model import CIRModel
    from scripts.filters.guided import run_guided
    from scripts.guidance.cir_neural_adapter import CIRNeuralAdapter
    from scripts.evaluation.monte_carlo_reference_metrics import compare_filter_means

    saved = out / 'all_runs.csv'
    if saved.exists():
        rows = pd.read_csv(saved).to_dict('records')
    else:
        rows = []
    keys = {(str(r['R']), int(r['data_seed']), int(r['training_seed']),
             int(r['N']), int(r['filter_seed']), str(r['method'])) for r in rows}
    for R in a.R_values:
        # Existing source directory names follow the previous experiment convention.
        folder_name = {'0.01': 'mc_ref_multi_R001', '0.0625': 'mc_ref_multi_R00625', '1': 'mc_ref_multi_R1'}.get(R)
        if folder_name is None:
            p.error(f'No existing grid-reference mapping for R={R}')
        old = root / folder_name
        for data_seed in a.data_seeds:
            experiment_id = f'seed_{data_seed}_R_{R}'
            frame = load_experiment(experiment_id, data_file=a.data_file).sort_values('time')
            observed = frame.loc[frame.observation.notna()]
            first = frame.iloc[0]
            model = CIRModel(alpha=float(first.alpha), beta=float(first.beta),
                             sigma=float(first.sigma), y0=float(first.y0),
                             observation_dt=float(first.observation_dt),
                             noise_variance=float(first.noise_variance))
            ref_path = old / experiment_id / 'grid_reference' / 'reference_means.csv'
            old_path = old / experiment_id / 'filter_runs_with_mc_error.csv'
            if not ref_path.exists() or not old_path.exists():
                raise FileNotFoundError(f'Missing existing reference or runs for {experiment_id}: {ref_path} / {old_path}')
            ref = pd.read_csv(ref_path)
            if len(ref) != len(observed):
                raise ValueError(f'Reference length mismatch: {experiment_id}')
            for name in ('time', 'observation', 'true_state'):
                if not np.allclose(ref[name].to_numpy(float), observed[name].to_numpy(float), rtol=1e-10, atol=1e-10):
                    raise ValueError(f'Reference {name} mismatch: {experiment_id}')
            reference = ref.reference_mean.to_numpy(float)
            truth = observed.true_state.to_numpy(float)
            observations = observed.observation.to_numpy(float)
            previous = pd.read_csv(old_path)
            for training_seed in a.training_seeds:
                if training_seed == 42:
                    for _, r in previous.iterrows():
                        N, fs, method = int(r.N), int(r.filter_seed), str(r.method)
                        if N not in a.particle_counts or fs not in a.filter_seeds or method not in ('lamperti', 'lognormal'):
                            continue
                        key = (R, data_seed, training_seed, N, fs, method)
                        if key not in keys:
                            rows.append(dict(R=R, data_seed=data_seed, training_seed=training_seed,
                                             N=N, filter_seed=fs, method=method,
                                             mc_rmse=float(r.mc_rmse), state_rmse=float(r.state_rmse),
                                             normalized_ess=float(r.normalized_ess), runtime_s=float(r.runtime_s),
                                             log_likelihood=float(r.log_likelihood), source='reused'))
                            keys.add(key)
                    continue
                checkpoint = root / 'cdt_multi_r_2000' / 'models' / f'R_{R}_extreme_0.3_seed_{training_seed}'
                if not checkpoint.exists():
                    raise FileNotFoundError(f'Missing checkpoint: {checkpoint}')
                guide = CIRNeuralAdapter(str(checkpoint), alpha=model.alpha, beta=model.beta,
                                         sigma=model.sigma, R=model.noise_variance,
                                         horizon=model.observation_dt)
                for N in a.particle_counts:
                    for fs in a.filter_seeds:
                        for method in ('lamperti', 'lognormal'):
                            key = (R, data_seed, training_seed, N, fs, method)
                            if key in keys:
                                continue
                            print(f'RUN R={R} data={data_seed} train={training_seed} N={N} filter={fs} {method}', flush=True)
                            result = run_guided(model, observations, guide, method=method,
                                                N=N, seed=fs, substeps=a.substeps)
                            metrics = compare_filter_means(result.means, reference, truth)
                            rows.append(dict(R=R, data_seed=data_seed, training_seed=training_seed,
                                             N=N, filter_seed=fs, method=method,
                                             mc_rmse=float(metrics['mc_rmse']),
                                             state_rmse=float(metrics['state_rmse']),
                                             normalized_ess=float(np.mean(result.ess)/N),
                                             runtime_s=float(result.runtime),
                                             log_likelihood=float(result.log_likelihood), source='new'))
                            keys.add(key)
                            pd.DataFrame(rows).to_csv(saved, index=False)
    raw = pd.DataFrame(rows)
    expected = len(a.R_values)*len(a.data_seeds)*len(a.training_seeds)*len(a.particle_counts)*len(a.filter_seeds)*2
    if len(raw) != expected:
        raise ValueError(f'Expected {expected} results but found {len(raw)}; check source seed-42 files')
    per_network = raw.groupby(['R', 'data_seed', 'training_seed', 'N', 'method'], as_index=False).agg(
        n_runs=('filter_seed', 'size'), mean_mc_rmse=('mc_rmse', 'mean'),
        sd_mc_rmse=('mc_rmse', 'std'), mean_state_rmse=('state_rmse', 'mean'),
        mean_normalized_ess=('normalized_ess', 'mean'), mean_runtime_s=('runtime_s', 'mean'))
    per_network.to_csv(out / 'per_dataset_network_summary.csv', index=False)
    per_training = per_network.groupby(['R', 'training_seed', 'N', 'method'], as_index=False).agg(
        n_datasets=('data_seed', 'nunique'), mean_mc_rmse=('mean_mc_rmse', 'mean'),
        sd_across_datasets=('mean_mc_rmse', 'std'), mean_normalized_ess=('mean_normalized_ess', 'mean'))
    per_training.to_csv(out / 'per_training_seed_summary.csv', index=False)
    across = per_training.groupby(['R', 'N', 'method'], as_index=False).agg(
        n_training_seeds=('training_seed', 'nunique'), mean_mc_rmse=('mean_mc_rmse', 'mean'),
        sd_across_training_seeds=('mean_mc_rmse', 'std'),
        mean_normalized_ess=('mean_normalized_ess', 'mean'))
    across.to_csv(out / 'across_training_seeds_summary.csv', index=False)
    print('\nAcross-training-seed summary:\n' + across.to_string(index=False))
    print(f'\nSaved to {out}')


if __name__ == '__main__':
    main()
