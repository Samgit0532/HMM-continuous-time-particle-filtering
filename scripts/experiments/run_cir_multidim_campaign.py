"""Resumable factorized CIR multidimensional particle-filter experiment.

Run from the repository root. --smoke uses a small fixed design; --intermediate
uses a larger design. Every run is saved as an individual JSON record.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.models.cir_model import CIRModel
from scripts.filters.cir_multidim import run_multidim, simulate_multidim
from scripts.guidance.cir_neural_adapter import CIRNeuralAdapter
from scripts.evaluation.cir_grid_reference import filter_cir_grid


def reference_means(model, observations, *, n_grid=501, upper=12.0):
    """Factorized posterior mean: each coordinate has its own 1D grid filter."""
    means = []
    diagnostics = []
    for j in range(observations.shape[1]):
        r = filter_cir_grid(observations[:, j], alpha=model.alpha, beta=model.beta,
                            sigma=model.sigma, y0=model.y0,
                            observation_dt=model.observation_dt,
                            R=model.noise_variance, n_grid=n_grid, upper=upper)
        means.append(r.means)
        diagnostics.append(float(np.nanmax(np.abs(r.predictive_mass_loss[1:]))))
    return np.stack(means, axis=1), max(diagnostics)


def run_campaign(*, output_dir, dimensions, r_values, particle_counts,
                 data_seeds, filter_seeds, training_seed=42, substeps=20,
                 n_observations=20, grid_points=501, upper=12.0):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(dimensions=list(dimensions), r_values=list(r_values),
                    particle_counts=list(particle_counts), data_seeds=list(data_seeds),
                    filter_seeds=list(filter_seeds), training_seed=training_seed,
                    substeps=substeps, n_observations=n_observations,
                    grid_points=grid_points, upper=upper)
    config = out / 'config.json'
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise ValueError('Output directory contains a different experiment configuration')
    config.write_text(json.dumps(manifest, indent=2) + '\n')
    jobs = out / 'jobs'
    jobs.mkdir(exist_ok=True)
    total = len(dimensions)*len(r_values)*len(particle_counts)*len(data_seeds)*len(filter_seeds)*3
    count = 0
    adapters = {}
    records = []
    for r in r_values:
        model = CIRModel(noise_variance=r)
        checkpoint = Path('results/cdt_multi_r_2000/models') / f'R_{r:g}_extreme_0.3_seed_{training_seed}'
        for d in dimensions:
            for data_seed in data_seeds:
                # Shared latent coordinates across R for a fixed d and seed;
                # observation RNG depends on R only through the noise scale.
                states, obs = simulate_multidim(model, dimension=d,
                                                n_observations=n_observations, seed=data_seed)
                ref_file = out / 'references' / f'R_{r:g}_d{d}_data{data_seed}.npz'
                if ref_file.exists():
                    with np.load(ref_file) as saved:
                        ref = saved['means']
                        max_mass_loss = float(saved['max_mass_loss'])
                else:
                    ref, max_mass_loss = reference_means(model, obs, n_grid=grid_points, upper=upper)
                    ref_file.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(ref_file, means=ref, max_mass_loss=max_mass_loss)
                if max_mass_loss > 1e-5:
                    raise ValueError(f'Grid predictive mass loss too large: {max_mass_loss} for R={r} d={d}')
                for N in particle_counts:
                    for seed in filter_seeds:
                        for method in ('bootstrap', 'lamperti', 'lognormal'):
                            count += 1
                            file = jobs / f'R_{r:g}_d{d}_data{data_seed}_N{N}_seed{seed}_{method}.json'
                            if file.exists():
                                record = json.loads(file.read_text())
                            else:
                                print(f'[{count}/{total}] RUN R={r:g} d={d} data={data_seed} N={N} seed={seed} {method}', flush=True)
                                guidance = None
                                if method != 'bootstrap':
                                    if r not in adapters:
                                        adapters[r] = CIRNeuralAdapter(checkpoint, alpha=model.alpha,
                                            beta=model.beta, sigma=model.sigma, R=r,
                                            horizon=model.observation_dt)
                                    guidance = adapters[r]
                                result = run_multidim(model, obs, guidance=guidance, method=method,
                                                      N=N, seed=seed, substeps=substeps)
                                record = dict(R=r, dimension=d, data_seed=data_seed,
                                              training_seed=training_seed if method != 'bootstrap' else None,
                                              N=N, filter_seed=seed, method=method,
                                              mc_rmse=float(np.sqrt(np.mean((result.means-ref)**2))),
                                              state_rmse=float(np.sqrt(np.mean((result.means-states)**2))),
                                              mean_normalized_ess=float(np.mean(result.ess/N)),
                                              log_likelihood=result.log_likelihood,
                                              runtime_s=result.runtime,
                                              reference_max_mass_loss=max_mass_loss)
                                tmp = file.with_suffix('.tmp')
                                tmp.write_text(json.dumps(record, indent=2) + '\n')
                                tmp.replace(file)
                            records.append(record)
    raw = pd.DataFrame(records)
    raw.to_csv(out / 'all_runs.csv', index=False)
    summary = raw.groupby(['R','dimension','N','method'], as_index=False).agg(
        n_runs=('mc_rmse','size'), mean_mc_rmse=('mc_rmse','mean'),
        sd_mc_rmse=('mc_rmse','std'), mean_state_rmse=('state_rmse','mean'),
        mean_normalized_ess=('mean_normalized_ess','mean'),
        variance_log_likelihood=('log_likelihood','var'), mean_runtime_s=('runtime_s','mean'))
    summary.to_csv(out / 'summary.csv', index=False)
    print(summary.to_string(index=False))
    print(f'Saved results to {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--intermediate', action='store_true')
    mode.add_argument('--full', action='store_true')
    mode.add_argument('--custom', action='store_true')
    p.add_argument('--dimensions', nargs='+', type=int)
    p.add_argument('--R-values', nargs='+', type=float)
    p.add_argument('--particle-counts', nargs='+', type=int)
    p.add_argument('--data-seeds', nargs='+', type=int)
    p.add_argument('--filter-seeds', nargs='+', type=int)
    p.add_argument('--output-dir')
    args = p.parse_args()
    if args.smoke:
        config = dict(dimensions=(1,2,5), r_values=(.01,.0625),
                      particle_counts=(100,), data_seeds=(42,), filter_seeds=(1000,1001))
        output = 'results/cir_multidim_smoke'
    elif args.intermediate:
        config = dict(dimensions=(1,2,5,10), r_values=(.01,.0625,1.),
                      particle_counts=(100,500), data_seeds=(42,43,44),
                      filter_seeds=(1000,1001,1002,1003,1004))
        output = 'results/cir_multidim_intermediate'
    else:
        config = dict(dimensions=(1,2,3,5,10),
                      r_values=(.01,.015625,.0625,.25,1.),
                      particle_counts=(50,100,250,500), data_seeds=(42,43,44),
                      filter_seeds=tuple(range(1000,1010)))
        output = 'results/cir_multidim_final'
    overrides = dict(dimensions=args.dimensions, r_values=args.R_values,
                     particle_counts=args.particle_counts, data_seeds=args.data_seeds,
                     filter_seeds=args.filter_seeds)
    for key, value in overrides.items():
        if value is not None:
            config[key] = tuple(value)
    if args.custom and any(value is None for value in overrides.values()):
        p.error('--custom requires all five parameter lists')
    if any(not values for values in config.values()):
        p.error('Parameter lists cannot be empty')
    if any(x <= 0 for x in config['dimensions'] + config['particle_counts']):
        p.error('Dimensions and particle counts must be positive')
    if any(x <= 0 for x in config['r_values']):
        p.error('R values must be positive')
    run_campaign(output_dir=args.output_dir or output, **config)

if __name__ == '__main__':
    main()
