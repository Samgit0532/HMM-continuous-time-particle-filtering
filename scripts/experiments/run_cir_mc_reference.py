"""Compare existing CIR particle filters to independently computed grid means.

Run from repository root. Does not retrain networks or run numerical Doob guidance.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.evaluation.monte_carlo_reference_metrics import compare_filter_means


def run(*, experiment_id, checkpoint, reference_csv, data_file,
        particle_counts, filter_seeds, substeps, output_dir):
    from scripts.experiments.cir_data import load_experiment
    from scripts.models.cir_model import CIRModel
    from scripts.filters.bootstrap import run_bootstrap
    from scripts.filters.guided import run_guided
    from scripts.guidance.cir_neural_adapter import CIRNeuralAdapter

    frame = load_experiment(experiment_id, data_file=data_file).sort_values('time')
    observed = frame.loc[frame.observation.notna()]
    first = frame.iloc[0]
    model = CIRModel(alpha=float(first.alpha), beta=float(first.beta),
                     sigma=float(first.sigma), y0=float(first.y0),
                     observation_dt=float(first.observation_dt),
                     noise_variance=float(first.noise_variance))
    ref = pd.read_csv(reference_csv)
    required = {'time', 'observation', 'true_state', 'reference_mean'}
    if not required.issubset(ref):
        raise ValueError(f'Reference missing: {sorted(required-set(ref))}')
    if len(ref) != len(observed):
        raise ValueError('Reference and observed data lengths differ')
    for name in ('time', 'observation', 'true_state'):
        if not np.allclose(ref[name].to_numpy(dtype=float), observed[name].to_numpy(dtype=float),
                           atol=1e-10, rtol=1e-10):
            raise ValueError(f'Reference mismatch in {name}; do not compare unrelated datasets')
    reference = ref.reference_mean.to_numpy(dtype=float)
    truth = observed.true_state.to_numpy(dtype=float)
    observations = observed.observation.to_numpy(dtype=float)
    guide = CIRNeuralAdapter(checkpoint, alpha=model.alpha, beta=model.beta,
                             sigma=model.sigma, R=model.noise_variance,
                             horizon=model.observation_dt)
    rows = []
    for N in particle_counts:
        for seed in filter_seeds:
            print(f'N={N} seed={seed}', flush=True)
            for method in ('bootstrap', 'lamperti', 'lognormal'):
                result = (run_bootstrap(model, observations, N=N, seed=seed)
                          if method == 'bootstrap' else
                          run_guided(model, observations, guide, method=method,
                                     N=N, seed=seed, substeps=substeps))
                metrics = compare_filter_means(result.means, reference, truth)
                rows.append(dict(experiment_id=experiment_id, R=model.noise_variance,
                                 N=N, filter_seed=seed, method=method,
                                 normalized_ess=float(np.mean(result.ess)/N),
                                 log_likelihood=float(result.log_likelihood),
                                 runtime_s=float(result.runtime), **metrics))
    raw = pd.DataFrame(rows)
    summary = raw.groupby(['N', 'method'], as_index=False).agg(
        n_runs=('filter_seed', 'size'),
        mean_mc_rmse=('mc_rmse', 'mean'), sd_mc_rmse=('mc_rmse', 'std'),
        mean_mc_bias=('mc_bias_over_time', 'mean'),
        mean_state_rmse=('state_rmse', 'mean'),
        mean_normalized_ess=('normalized_ess', 'mean'),
        mean_runtime_s=('runtime_s', 'mean'))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out/'filter_runs_with_mc_error.csv', index=False)
    summary.to_csv(out/'mc_error_summary.csv', index=False)
    (out/'config.json').write_text(json.dumps(dict(experiment_id=experiment_id,
        checkpoint=checkpoint, reference_csv=reference_csv, data_file=data_file,
        particle_counts=list(particle_counts), filter_seeds=list(filter_seeds),
        substeps=substeps), indent=2)+'\n')
    return raw, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-id', default='seed_42_R_0.01')
    p.add_argument('--checkpoint', default='results/cdt_multi_r_2000/models/R_0.01_extreme_0.3_seed_42')
    p.add_argument('--reference-csv', default='results/grid_mass_check_12/reference_means.csv')
    p.add_argument('--data-file', default='data/cir_experiments.csv')
    p.add_argument('--particle-counts', type=int, nargs='+', default=[50, 100, 250, 500])
    p.add_argument('--filter-seeds', type=int, nargs='+', default=list(range(1000, 1010)))
    p.add_argument('--substeps', type=int, default=20)
    p.add_argument('--output-dir', default='results/mc_reference_N_study')
    a = p.parse_args()
    if min(a.particle_counts) < 2 or a.substeps < 1 or len(set(a.filter_seeds)) != len(a.filter_seeds):
        p.error('Invalid particle counts, substeps or duplicate seeds')
    _, summary = run(**vars(a))
    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()
