"""Audit particle likelihood estimates against deterministic CIR grid references.

Run from repository root. Read-only: does not rerun filters or change checkpoints.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def audit(raw, ref_root, r_label):
    out = []
    for (experiment_id, method, training_seed), block in raw.groupby(
        ['experiment_id', 'method', 'training_seed'], dropna=False
    ):
        ref_path = ref_root / str(experiment_id) / 'grid_reference' / 'reference_means.csv'
        if not ref_path.exists():
            raise FileNotFoundError(f'Missing grid reference: {ref_path}')
        ref = pd.read_csv(ref_path)
        if 'log_likelihood_increment' not in ref:
            raise ValueError(f'Missing likelihood increments: {ref_path}')
        reference = float(ref.log_likelihood_increment.sum())
        logs = block.log_likelihood.to_numpy(dtype=float)
        if not np.all(np.isfinite(logs)):
            raise ValueError(f'Nonfinite particle likelihood: {experiment_id} {method}')
        lme = float(logsumexp(logs) - np.log(len(logs)))
        out.append(dict(R=r_label, experiment_id=experiment_id, method=method,
                        training_seed=training_seed, n_runs=len(logs),
                        grid_loglik=reference, mean_loglik=float(logs.mean()),
                        logmean_likelihood=lme,
                        logmean_minus_grid=lme-reference,
                        sd_loglik=float(logs.std(ddof=1)) if len(logs)>1 else np.nan))
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-root', default='results')
    p.add_argument('--output-dir', default='results/likelihood_audit')
    args = p.parse_args()
    root = Path(args.results_root)
    folders = {'0.01': 'mc_ref_multi_R001', '0.0625': 'mc_ref_multi_R00625',
               '1': 'mc_ref_multi_R1'}
    pieces = []
    for r, folder in folders.items():
        base = root / folder
        runs = base / 'all_filter_runs.csv'
        if not runs.exists():
            raise FileNotFoundError(f'Missing {runs}; check run_cir_mc_multidataset output')
        frame = pd.read_csv(runs)
        required = {'experiment_id', 'method', 'filter_seed', 'log_likelihood'}
        if not required.issubset(frame):
            raise ValueError(f'Missing columns in {runs}: {required-set(frame.columns)}')
        if 'training_seed' not in frame:
            frame['training_seed'] = np.nan
        if 'N' not in frame:
            raise ValueError(f'Missing N in {runs}')
        for n, block in frame.groupby('N'):
            result = audit(block, base, r)
            result.insert(1, 'N', int(n))
            pieces.append(result)
    full = pd.concat(pieces, ignore_index=True)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    full.to_csv(out / 'likelihood_audit_by_dataset.csv', index=False)
    summary = full.groupby(['R','N','method'], as_index=False).agg(
        n_datasets=('experiment_id','nunique'),
        mean_logmean_minus_grid=('logmean_minus_grid','mean'),
        max_abs_logmean_minus_grid=('logmean_minus_grid', lambda x: float(np.max(np.abs(x)))),
        mean_sd_loglik=('sd_loglik','mean'))
    summary.to_csv(out / 'likelihood_audit_summary.csv', index=False)
    print(summary.to_string(index=False))
    print('Saved:', out)
    print('Note: 10 filter seeds per dataset give noisy log-mean likelihood estimates.')


if __name__ == '__main__':
    main()
