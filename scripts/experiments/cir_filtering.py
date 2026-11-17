"""Apply the existing Bootstrap filter to one saved CIR experiment."""
import numpy as np
from scripts.models.cir_model import CIRModel
from scripts.filters.bootstrap import run_bootstrap

def filter_experiment(frame, N=1000, filter_seed=123):
    """Filter one experiment; input is a CSV slice, including fine-grid rows."""
    frame = frame.sort_values('time')
    observed = frame.loc[frame['observation'].notna()].copy()
    p = frame.iloc[0]
    model = CIRModel(alpha=float(p['alpha']), beta=float(p['beta']),
                     sigma=float(p['sigma']), y0=float(p['y0']),
                     observation_dt=float(p['observation_dt']),
                     noise_variance=float(p['noise_variance']))
    result = run_bootstrap(model, observed['observation'].to_numpy(),
                           N=N, seed=filter_seed)
    observed['filtered_mean'] = result.means
    observed['ess'] = result.ess
    rmse = np.sqrt(np.mean((observed['filtered_mean'] - observed['true_state']) ** 2))
    return observed, result, float(rmse)

