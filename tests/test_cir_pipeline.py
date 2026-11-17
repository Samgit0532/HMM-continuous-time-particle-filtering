"""Integration smoke test for the CIR Bootstrap pipeline."""
import numpy as np
import pandas as pd
from scripts.models.financial_diffusion import generate_trajectory
from scripts.experiments.cir_filtering import filter_experiment

def test_filter_on_cir_observations():
    sample = generate_trajectory(T=1.0, dt=0.01, observation_dt=0.2, seed=42)
    frame = pd.DataFrame({'time': sample.observation_times, 'true_state': sample.observation_states, 'observation': sample.observations})
    for k,v in sample.parameters.items():
        frame[k] = v
    observed, result, error = filter_experiment(frame, N=100, filter_seed=42)
    assert len(observed) == len(sample.observations)
    assert np.isfinite(error)
    assert np.all(np.isfinite(result.means))
