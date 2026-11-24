"""Structured CDT training batches: independent CIR-based state and observation marginals."""
import numpy as np


def cir_transition(rng, x, horizon, alpha=0.5, beta=0.2, sigma=np.sqrt(0.05)):
    x = np.asarray(x, dtype=float)
    e = np.exp(-beta * horizon)
    scale = sigma**2 * (-np.expm1(-beta * horizon)) / (4 * beta)
    dof = 4 * alpha / sigma**2
    nc = e * x / scale
    return scale * rng.noncentral_chisquare(dof, nc)


def structured_batch(rng, n_observations=10, paths_per_observation=100,
                     R=0.01, horizon=0.2, n_time_steps=20,
                     alpha=0.5, beta=0.2, sigma=np.sqrt(0.05),
                     extreme_fraction=0.0, extreme_sigma=3.0):
    """Each target observation is repeated across independent initial states/paths.

    Both marginals are CIR-based, but x0 and observation are independent,
    as in the paper's training distribution design. This is not paired data.
    """
    if (n_observations < 1 or paths_per_observation < 1 or R <= 0
            or not 0 <= extreme_fraction <= 1 or extreme_sigma <= 0):
        raise ValueError('Invalid batch configuration')
    size = n_observations * paths_per_observation
    # Starting states around the CIR regime, including some lower-tail values.
    x0 = cir_transition(rng, np.ones(size), 2.0, alpha, beta, sigma)
    # Observation marginal independent of x0, based on a CIR state plus noise.
    obs_state = cir_transition(rng, np.ones(n_observations), 2.0 + horizon, alpha, beta, sigma)
    obs_unique = obs_state + rng.normal(0, np.sqrt(R), n_observations)
    # Shift a fixed fraction of distinct observation targets away from the
    # typical CIR region. States and observations remain independently drawn.
    # This changes the training distribution, not the observation model R.
    n_extreme = int(round(n_observations * extreme_fraction))
    if n_extreme:
        chosen = rng.choice(n_observations, size=n_extreme, replace=False)
        # Approximate marginal CIR std after 2+horizon starting from y0=1.
        t = 2.0 + horizon
        decay = np.exp(-beta * t)
        cir_var = (1.0 * sigma**2 * decay * (1 - decay) / beta
                   + alpha * sigma**2 * (1 - decay)**2 / (2 * beta**2))
        scale = np.sqrt(cir_var + R)
        signs = rng.choice([-1.0, 1.0], size=n_extreme)
        obs_unique[chosen] += signs * extreme_sigma * scale
    obs = np.repeat(obs_unique, paths_per_observation)
    dw = rng.normal(0, np.sqrt(horizon / n_time_steps), (n_time_steps, size))
    return x0.astype('float32'), obs.astype('float32'), dw.astype('float32')
