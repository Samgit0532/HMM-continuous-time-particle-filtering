"""Compare guided proposals on one saved CIR dataset (no data regeneration)."""
import argparse
import numpy as np
from scripts.experiments.cir_data import load_experiment
from scripts.models.cir_model import CIRModel
from scripts.guidance.base import ConstantGuidance, GaussianProxyGuidance
from scripts.filters.guided import run_guided


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-id', default='seed_42_R_0.01')
    parser.add_argument('--N', type=int, default=1000)
    parser.add_argument('--filter-seed', type=int, default=123)
    parser.add_argument('--substeps', type=int, default=10)
    parser.add_argument('--guidance', choices=['constant','proxy'], default='proxy')
    args = parser.parse_args()
    frame = load_experiment(args.experiment_id)
    p = frame.iloc[0]
    observed = frame.loc[frame.observation.notna()].copy()
    model = CIRModel(alpha=float(p.alpha), beta=float(p.beta), sigma=float(p.sigma),
                     y0=float(p.y0), observation_dt=float(p.observation_dt),
                     noise_variance=float(p.noise_variance))
    guide = (ConstantGuidance() if args.guidance == 'constant' else
             GaussianProxyGuidance(R=model.noise_variance))
    x = observed.observation.to_numpy()
    truth = observed.true_state.to_numpy()
    for method in ('lamperti', 'lognormal'):
        result = run_guided(model, x, guide, method=method, N=args.N,
                            seed=args.filter_seed, substeps=args.substeps)
        rmse = np.sqrt(np.mean((result.means-truth)**2))
        print(f'{method:10s} RMSE={rmse:.5f} mean_ESS={result.ess.mean():.1f} '
              f'runtime={result.runtime:.3f}s')

if __name__ == '__main__':
    main()
