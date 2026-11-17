"""Generate and load saved CIR trajectories."""
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.models.financial_diffusion import generate_trajectory

DATA_FILE = Path("data/cir_experiments.csv")

def make_dataset(noise_variances=(0.01, 0.1, 0.5), seeds=(42, 43, 44),
                 output=DATA_FILE, **cir_kwargs):
    """One CSV: fine latent grid + discrete observations for each experiment."""
    frames = []
    for seed in seeds:
        for R in noise_variances:
            sample = generate_trajectory(seed=seed, noise_variance=R, **cir_kwargs)
            p = sample.parameters
            frame = pd.DataFrame({'time': sample.times, 'true_state': sample.true_states})
            frame['observation'] = np.nan
            frame['observation_noise'] = np.nan
            stride = round(p['observation_dt'] / p['dt'])
            idx = np.arange(len(sample.observations)) * stride
            frame.loc[idx, 'observation'] = sample.observations
            frame.loc[idx, 'observation_noise'] = sample.observation_noise
            for name, val in p.items():
                frame[name] = val
            frame['experiment_id'] = f"seed_{seed}_R_{R:g}"
            frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    return out


def load_experiment(experiment_id, data_file=DATA_FILE):
    """Load one existing simulated trajectory without generating new data."""
    dataset = pd.read_csv(data_file)
    frame = dataset.loc[dataset['experiment_id'] == experiment_id].copy()
    if frame.empty:
        available = dataset['experiment_id'].drop_duplicates().tolist()
        raise ValueError(f'Unknown experiment_id {experiment_id!r}. Available: {available}')
    return frame.sort_values('time').reset_index(drop=True)


if __name__ == "__main__":
    data = make_dataset()
    print(f"Saved {len(data)} rows to {DATA_FILE}")
