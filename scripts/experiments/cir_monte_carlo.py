"""Repeated CIR filter comparison on one fixed observed dataset.

Run from the repository root with ``python -m scripts.experiments.cir_monte_carlo``.
This module does not retrain networks or regenerate observations.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MonteCarloConfig:
    checkpoint: str = 'results/cdt_extreme_0.3_seed_42'
    experiment_id: str = 'seed_42_R_0.01'
    filter_seeds: tuple = (123, 124, 125)
    N: int = 500
    substeps: int = 20
    methods: tuple = ('lamperti', 'lognormal')
    output_dir: str = 'results/monte_carlo_smoke'
    numerical_methods: tuple = ()
    numerical_rtol: float = 1e-7
    numerical_gradient_step: float = 1e-3
    numerical_backend: str = "original"
    data_file: str = 'data/cir_experiments.csv'
    include_bootstrap: bool = True


def summarize_runs(runs):
    """Between-filter-seed variability conditional on fixed observations.

    ddof=1 is used for sample variance. Requires >=2 independent seeds.
    """
    frame = pd.DataFrame(runs)
    if frame.empty:
        raise ValueError('No filter runs to summarize')
    required = {'method', 'filter_seed', 'log_likelihood', 'rmse',
                'mean_normalized_ess', 'runtime_s'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(frame.columns))}')
    if frame.duplicated(['method', 'filter_seed']).any():
        raise ValueError('Duplicate method/filter_seed combination')
    counts = frame.groupby('method')['filter_seed'].nunique()
    if (counts < 2).any():
        raise ValueError('At least two distinct filter seeds per method are required')
    if frame.groupby('method')['filter_seed'].apply(lambda x: frozenset(x)).nunique() != 1:
        raise ValueError('All methods must use the same filter seeds')
    result = frame.groupby('method', as_index=False).agg(
        n_runs=('filter_seed', 'size'),
        mean_rmse=('rmse', 'mean'),
        sd_rmse=('rmse', 'std'),
        mean_normalized_ess=('mean_normalized_ess', 'mean'),
        mean_log_likelihood=('log_likelihood', 'mean'),
        variance_log_likelihood=('log_likelihood', 'var'),
        sd_log_likelihood=('log_likelihood', 'std'),
        mean_runtime_s=('runtime_s', 'mean'),
    )
    return result.sort_values('method').reset_index(drop=True)


def run(config=MonteCarloConfig()):
    """Reuse one dataset and checkpoint; write raw and summarized CSVs."""
    from scripts.experiments.cir_data import load_experiment
    from scripts.models.cir_model import CIRModel
    from scripts.filters.bootstrap import run_bootstrap
    from scripts.filters.guided import run_guided
    from scripts.guidance.cir_neural_adapter import CIRNeuralAdapter
    from scripts.guidance.cir_numerical import CIRNumericalGuidance
    from scripts.guidance.cir_numerical_fast import CIRFastNumericalGuidance

    if config.numerical_backend not in ("original", "fast"):
        raise ValueError("numerical_backend must be original or fast")
    seeds = tuple(int(s) for s in config.filter_seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('Provide at least two distinct filter seeds')
    if config.N < 2 or config.substeps < 1:
        raise ValueError('N must be >=2 and substeps >=1')
    if not config.methods or len(set(config.methods)) != len(config.methods):
        raise ValueError('Specify distinct guided methods')
    if any(m not in ('lamperti', 'lognormal') for m in config.methods):
        raise ValueError('Unknown guided method')

    if any(m not in ('lamperti', 'lognormal') for m in config.numerical_methods):
        raise ValueError('Unknown numerical guided method')
    if len(set(config.numerical_methods)) != len(config.numerical_methods):
        raise ValueError('Duplicate numerical guided method')
    frame = load_experiment(config.experiment_id, data_file=config.data_file).sort_values('time')
    p = frame.iloc[0]
    observed = frame.loc[frame.observation.notna()]
    model = CIRModel(alpha=float(p.alpha), beta=float(p.beta),
                     sigma=float(p.sigma), y0=float(p.y0),
                     observation_dt=float(p.observation_dt),
                     noise_variance=float(p.noise_variance))
    x = observed.observation.to_numpy(dtype=float)
    truth = observed.true_state.to_numpy(dtype=float)
    if len(x) == 0 or not np.isfinite(x).all() or not np.isfinite(truth).all():
        raise ValueError('Missing or non-finite observed data')
    guide = CIRNeuralAdapter(config.checkpoint, alpha=model.alpha,
                             beta=model.beta, sigma=model.sigma,
                             R=model.noise_variance,
                             horizon=model.observation_dt)
    numerical_class = CIRFastNumericalGuidance if config.numerical_backend == "fast" else CIRNumericalGuidance
    numerical_guide = (numerical_class(alpha=model.alpha, beta=model.beta,
                         sigma=model.sigma, R=model.noise_variance,
                         rtol=config.numerical_rtol,
                         gradient_step=config.numerical_gradient_step)
                       if config.numerical_methods else None)
    rows = []
    for seed in seeds:
        # Bootstrap exactly once per seed, regardless of guided methods.
        outcomes = ([('bootstrap', run_bootstrap(model, x, N=config.N, seed=seed))]
                    if config.include_bootstrap else [])
        for method in config.methods:
            outcomes.append((method, run_guided(model, x, guide, method=method,
                                                N=config.N, seed=seed,
                                                substeps=config.substeps)))
        for method in config.numerical_methods:
            outcomes.append((f'numerical_{method}', run_guided(
                model, x, numerical_guide, method=method, N=config.N,
                seed=seed, substeps=config.substeps)))
        for method, result in outcomes:
            rows.append(dict(experiment_id=config.experiment_id,
                             noise_variance=model.noise_variance,
                             N=config.N, substeps=config.substeps if method != 'bootstrap' else 0,
                             checkpoint=str(config.checkpoint) if method in config.methods else '',
                             method=method, filter_seed=seed,
                             rmse=float(np.sqrt(np.mean((result.means-truth)**2))),
                             mean_ess=float(np.mean(result.ess)),
                             mean_normalized_ess=float(np.mean(result.ess)/config.N),
                             log_likelihood=float(result.log_likelihood),
                             runtime_s=float(result.runtime)))
    raw = pd.DataFrame(rows)
    summary = summarize_runs(raw)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / 'filter_runs.csv', index=False)
    summary.to_csv(out / 'filter_summary.csv', index=False)
    (out / 'config.json').write_text(json.dumps({
        'checkpoint': config.checkpoint, 'experiment_id': config.experiment_id,
        'filter_seeds': list(seeds), 'N': config.N,
        'substeps': config.substeps, 'methods': list(config.methods),
        'numerical_methods': list(config.numerical_methods),
        'numerical_rtol': config.numerical_rtol,
        'numerical_gradient_step': config.numerical_gradient_step,
        'numerical_backend': config.numerical_backend,
        'noise_variance': model.noise_variance,
        'data_file': config.data_file,
        'include_bootstrap': config.include_bootstrap,
    }, indent=2) + '\n', encoding='utf-8')
    return raw, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-file', default='data/cir_experiments.csv')
    parser.add_argument('--checkpoint', default=MonteCarloConfig.checkpoint)
    parser.add_argument('--experiment-id', default=MonteCarloConfig.experiment_id)
    parser.add_argument('--filter-seeds', nargs='+', type=int, default=[123, 124, 125])
    parser.add_argument('--N', type=int, default=500)
    parser.add_argument('--substeps', type=int, default=20)
    parser.add_argument('--output-dir', default='results/monte_carlo_smoke')
    parser.add_argument('--numerical-methods', nargs='*', choices=['lamperti', 'lognormal'], default=[])
    parser.add_argument('--numerical-rtol', type=float, default=1e-7)
    parser.add_argument('--numerical-gradient-step', type=float, default=1e-3)
    parser.add_argument('--numerical-backend', choices=['original', 'fast'], default='original')
    args = parser.parse_args()
    config = MonteCarloConfig(data_file=args.data_file, checkpoint=args.checkpoint, experiment_id=args.experiment_id,
                              filter_seeds=tuple(args.filter_seeds), N=args.N,
                              substeps=args.substeps, output_dir=args.output_dir,
                              numerical_methods=tuple(args.numerical_methods),
                              numerical_rtol=args.numerical_rtol,
                              numerical_gradient_step=args.numerical_gradient_step,
                              numerical_backend=args.numerical_backend)
    raw, summary = run(config)
    print(f'Completed {len(raw)} filter runs; results saved in {config.output_dir}')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
