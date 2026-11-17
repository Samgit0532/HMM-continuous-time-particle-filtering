"""Repeated Bootstrap runs on fixed CIR data; numerical validation, not pytest."""
import argparse
import numpy as np
import pandas as pd
from scripts.experiments.cir_data import load_experiment
from scripts.experiments.cir_filtering import filter_experiment


def validate_monte_carlo(experiment_id, N=1000, repetitions=10, filter_seed=123):
    frame = load_experiment(experiment_id)
    rows = []
    for j in range(repetitions):
        observed, result, error = filter_experiment(frame, N=N, filter_seed=filter_seed+j)
        rows.append({'filter_seed': filter_seed+j, 'rmse': error,
                     'mean_ess': float(np.mean(result.ess)), 'runtime': result.runtime})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-id', required=True)
    parser.add_argument('--N', type=int, default=1000)
    parser.add_argument('--repetitions', type=int, default=10)
    args = parser.parse_args()
    scores = validate_monte_carlo(args.experiment_id, args.N, args.repetitions)
    print(scores.to_string(index=False))
    print('RMSE mean:', scores.rmse.mean(), 'std:', scores.rmse.std())
