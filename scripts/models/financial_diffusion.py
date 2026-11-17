"""CIR financial diffusion with Gaussian discrete-time observations.

Simulation uses the exact CIR transition (noncentral chi-square), not Euler.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class DiffusionSample:
    times: np.ndarray
    true_states: np.ndarray
    observation_times: np.ndarray
    observation_states: np.ndarray
    observations: np.ndarray
    observation_noise: np.ndarray
    parameters: dict


def generate_trajectory(
    alpha: float = 0.5,
    beta: float = 0.2,
    sigma: float = np.sqrt(0.05),
    y0: float = 1.0,
    T: float = 20.0,
    dt: float = 0.01,
    observation_dt: float = 0.2,
    noise_variance: float = 0.1,
    seed: int = 42,
) -> DiffusionSample:
    """Simulate dY=(alpha-beta*Y)dt+sigma*sqrt(Y)dW, X_k=Y(t_k)+eps_k.

    Requires T/dt and observation_dt/dt to be (approximately) integers.
    Noise variance is R, not standard deviation. Separate random streams make
    the latent path invariant when only noise_variance changes for a fixed seed.
    """
    if alpha <= 0 or beta <= 0 or sigma <= 0 or y0 < 0 or T <= 0 or dt <= 0 or observation_dt <= 0 or noise_variance < 0:
        raise ValueError('Invalid CIR, time, or observation-noise parameters')
    n = round(T / dt)
    stride = round(observation_dt / dt)
    if n < 1 or stride < 1 or not np.isclose(n * dt, T) or not np.isclose(stride * dt, observation_dt):
        raise ValueError('T and observation_dt must be integer multiples of dt')
    if n % stride:
        raise ValueError('T must be an integer multiple of observation_dt')

    latent_rng, noise_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    times = np.arange(n + 1) * dt
    states = np.empty(n + 1)
    states[0] = y0
    e = np.exp(-beta * dt)
    c = sigma**2 * (1 - e) / (4 * beta)
    dof = 4 * alpha / sigma**2
    for i in range(n):
        noncentrality = 4 * beta * e * states[i] / (sigma**2 * (1 - e))
        states[i + 1] = c * latent_rng.noncentral_chisquare(dof, noncentrality)
    idx = np.arange(0, n + 1, stride)
    eps = noise_rng.normal(0, np.sqrt(noise_variance), size=len(idx))
    return DiffusionSample(
        times=times,
        true_states=states,
        observation_times=times[idx],
        observation_states=states[idx],
        observations=states[idx] + eps,
        observation_noise=eps,
        parameters=dict(alpha=alpha, beta=beta, sigma=sigma, y0=y0, T=T, dt=dt,
                        observation_dt=observation_dt, noise_variance=noise_variance, seed=seed),
    )


def run(noise_variances=(0.01, 0.1, 0.5), seeds=(42,), **model_parameters):
    """Return {(seed, noise_variance): DiffusionSample} for all combinations."""
    return {(seed, float(R)): generate_trajectory(noise_variance=float(R), seed=seed, **model_parameters)
            for seed in seeds for R in noise_variances}


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    samples = run()
    fig, axes = plt.subplots(len(samples), 1, figsize=(10, 3 * len(samples)), sharex=True)
    for ax, ((seed, R), sample) in zip(np.atleast_1d(axes), samples.items()):
        ax.plot(sample.times, sample.true_states, label='True latent CIR state', lw=1.7)
        ax.scatter(sample.observation_times, sample.observations, label='Noisy observations', s=9, alpha=.65)
        ax.set_title(f'Seed={seed} | Observation variance R={R}')
        ax.set_ylabel('State / observation')
        ax.legend(loc='upper right')
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Time')
    fig.tight_layout()
    plt.show()
