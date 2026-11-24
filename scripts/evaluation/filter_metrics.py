"""Run bootstrap and guided filters on one stored CIR experiment."""
import numpy as np
from scripts.experiments.cir_data import load_experiment
from scripts.models.cir_model import CIRModel
from scripts.filters.bootstrap import run_bootstrap
from scripts.filters.guided import run_guided
from scripts.guidance.cir_neural_adapter import CIRNeuralAdapter


def compare_neural(checkpoint, experiment_id, *, N=1000, filter_seed=123,
                   substeps=20, methods=('lamperti', 'lognormal')):
    frame = load_experiment(experiment_id).sort_values('time')
    p = frame.iloc[0]
    observed = frame.loc[frame.observation.notna()]
    model = CIRModel(alpha=float(p.alpha), beta=float(p.beta), sigma=float(p.sigma),
                     y0=float(p.y0), observation_dt=float(p.observation_dt),
                     noise_variance=float(p.noise_variance))
    x = observed.observation.to_numpy()
    truth = observed.true_state.to_numpy()
    guide = CIRNeuralAdapter(checkpoint, alpha=model.alpha, beta=model.beta,
                             sigma=model.sigma, R=model.noise_variance,
                             horizon=model.observation_dt)
    baseline = run_bootstrap(model, x, N=N, seed=filter_seed)
    rows = [dict(method='bootstrap', rmse=float(np.sqrt(np.mean((baseline.means-truth)**2))),
                 mean_ess=float(np.mean(baseline.ess)), mean_normalized_ess=float(np.mean(baseline.ess) / N), log_likelihood=float(baseline.log_likelihood), runtime_s=float(baseline.runtime))]
    for method in methods:
        result = run_guided(model, x, guide, method=method, N=N,
                            seed=filter_seed, substeps=substeps)
        rows.append(dict(method=method, rmse=float(np.sqrt(np.mean((result.means-truth)**2))),
                         mean_ess=float(np.mean(result.ess)), mean_normalized_ess=float(np.mean(result.ess) / N), log_likelihood=float(result.log_likelihood), runtime_s=float(result.runtime)))
    return rows
