"""Compute independent CIR grid reference for an existing experiment CSV.

Example:
python -m scripts.experiments.run_cir_grid_reference \\
 --data-file data/cir_experiments.csv --experiment-id seed_42_R_0.01 \\
 --output-dir results/grid_reference_seed42
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.evaluation.cir_grid_reference import compare_grids


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-file', default='data/cir_experiments.csv')
    p.add_argument('--experiment-id', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--upper', type=float, default=8.0)
    p.add_argument('--grids', type=int, nargs='+', default=[251, 501, 1001])
    args = p.parse_args()
    df = pd.read_csv(args.data_file)
    frame = df.loc[df.experiment_id == args.experiment_id].sort_values('time')
    if frame.empty:
        raise ValueError(f'Unknown experiment_id: {args.experiment_id}')
    obs = frame.loc[frame.observation.notna()].copy()
    row = frame.iloc[0]
    kw = dict(alpha=float(row.alpha), beta=float(row.beta), sigma=float(row.sigma),
              y0=float(row.y0), observation_dt=float(row.observation_dt), R=float(row.noise_variance))
    rows, runs = compare_grids(obs.observation.to_numpy(), resolutions=args.grids, upper=args.upper, **kw)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'grid_convergence.csv', index=False)
    result = runs[-1]
    pd.DataFrame(dict(time=obs.time.to_numpy(), observation=obs.observation.to_numpy(),
                      true_state=obs.true_state.to_numpy(), reference_mean=result.means,
                      log_likelihood_increment=result.log_likelihood_increments,
                      predictive_mass_before_update=result.predictive_mass_before_update,
                      predictive_mass_loss=result.predictive_mass_loss,
                      posterior_weighted_transition_mass_loss=result.posterior_weighted_transition_mass_loss)).to_csv(out / 'reference_means.csv', index=False)
    (out / 'config.json').write_text(json.dumps(dict(experiment_id=args.experiment_id,
                          data_file=args.data_file, grids=args.grids, upper=args.upper, **kw), indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print('Reference saved to', out)
    print('Check grid convergence and repeat with a larger --upper before using as reference.')


if __name__ == '__main__':
    main()
