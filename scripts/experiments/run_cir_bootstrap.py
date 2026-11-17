"""Run Bootstrap filtering on a saved CIR trajectory (no regeneration)."""
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.experiments.cir_data import DATA_FILE, load_experiment
from scripts.experiments.cir_filtering import filter_experiment
from scripts.experiments.cir_plotting import plot_experiment

RESULTS_DIR = Path("results")

def rerun_experiment(experiment_id, *, N=1000, filter_seed=123,
                     repetitions=1, data_file=DATA_FILE, show=True,
                     save_plot=True):
    """Re-filter one FIXED trajectory; repetitions vary only the filter seed.

    Returns a DataFrame with one row per filtering run. The saved dataset is
    read but never overwritten.
    """
    if repetitions < 1:
        raise ValueError('repetitions must be >= 1')
    frame = load_experiment(experiment_id, data_file=data_file)
    scores = []
    for rep in range(repetitions):
        seed = filter_seed + rep
        observed, result, rmse = filter_experiment(frame, N=N, filter_seed=seed)
        scores.append(dict(experiment_id=experiment_id, N=N, filter_seed=seed,
                           rmse=rmse, mean_ess=float(np.mean(result.ess)),
                           runtime=result.runtime))
        if rep == 0:
            filename = RESULTS_DIR / f'bootstrap_{experiment_id}_N{N}_seed{seed}.png'
            plot_experiment(frame, observed,
                            title=f'{experiment_id} | N={N} | filter seed={seed} | RMSE={rmse:.4f}',
                            output=filename if save_plot else None, show=show)
    return pd.DataFrame(scores)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate CIR experiments or re-filter an existing one')
    parser.add_argument('--experiment-id', help='Existing experiment ID in data/cir_experiments.csv')
    parser.add_argument('--N', type=int, default=1000, help='Number of particles')
    parser.add_argument('--filter-seed', type=int, default=123)
    parser.add_argument('--repetitions', type=int, default=1)
    parser.add_argument('--no-show', action='store_true', help='Save plots without opening windows')
    args = parser.parse_args()
    if args.experiment_id:
        summary = rerun_experiment(args.experiment_id, N=args.N,
                                   filter_seed=args.filter_seed,
                                   repetitions=args.repetitions, show=not args.no_show)
    else:
        parser.error("--experiment-id is required; generate data with scripts.experiments.cir_data")
    print(summary.to_string(index=False))
