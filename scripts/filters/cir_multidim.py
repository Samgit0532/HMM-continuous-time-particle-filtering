"""Independent CIR coordinates, joint particle weights and joint resampling.

This is a deliberately factorized benchmark, not a coupled multivariate CIR.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.special import logsumexp
from scipy.stats import ncx2, norm
from scripts.filters.guided import (_cir_logpdf, _step_lamperti,
                                    _step_lognormal, _systematic_resample)


@dataclass
class MultiResult:
    means: np.ndarray
    ess: np.ndarray
    log_likelihood: float
    runtime: float


def exact_transition(y, model, dt, rng):
    e = np.exp(-model.beta * dt)
    c = model.sigma**2 * (-np.expm1(-model.beta * dt)) / (4 * model.beta)
    df = 4 * model.alpha / model.sigma**2
    return c * rng.noncentral_chisquare(df, e * y / c)


def run_multidim(model, observations, *, guidance=None, method='bootstrap',
                 N=500, seed=1000, substeps=20, ess_threshold=0.5):
    """Joint filter for d independent identically parametrized CIR coordinates.

    guidance is a trained 1D adapter with grad_log_h(t, y, observation, T).
    Input observations shape (K,d), including the t=0 observation.
    """
    obs = np.asarray(observations, dtype=float)
    if obs.ndim != 2 or not obs.size or not np.isfinite(obs).all():
        raise ValueError('observations must have shape (K,d) and be finite')
    if method not in ('bootstrap', 'lamperti', 'lognormal'):
        raise ValueError('unknown method')
    if method != 'bootstrap' and guidance is None:
        raise ValueError('guided methods require a 1D guidance adapter')
    if N < 2 or substeps < 1 or not 0 < ess_threshold <= 1:
        raise ValueError('invalid N, substeps, or ESS threshold')
    if model.y0 <= 0 or model.noise_variance <= 0:
        raise ValueError('requires positive y0 and R')
    if method == 'lamperti' and 2 * model.alpha <= model.sigma**2:
        raise ValueError('Lamperti requires strict Feller condition')
    K, d = obs.shape
    rng = np.random.default_rng(seed)
    y = np.full((N, d), model.y0, dtype=float)
    logw = np.full(N, -np.log(N))
    means, esses, increments = [], [], []
    dt = model.observation_dt / substeps
    start = perf_counter()
    for k, x in enumerate(obs):
        if k:
            if method == 'bootstrap':
                y = exact_transition(y, model, model.observation_dt, rng)
            else:
                T = k * model.observation_dt
                for j in range(substeps):
                    t = (k-1) * model.observation_dt + j * dt
                    # Call 1D adapter separately by coordinate: compatible with
                    # both scalar-observation and vector-state 1D APIs.
                    grad = np.column_stack([
                        np.asarray(guidance.grad_log_h(t, y[:, i], float(x[i]), T))
                        for i in range(d)
                    ])
                    if grad.shape != y.shape or not np.isfinite(grad).all():
                        raise ValueError('invalid guidance gradients')
                    drift = model.alpha - model.beta * y + model.sigma**2 * y * grad
                    if method == 'lamperti':
                        yn, logq = _step_lamperti(y.reshape(-1), drift.reshape(-1),
                            model.alpha, model.beta, model.sigma, dt, rng)
                    else:
                        yn, logq = _step_lognormal(y.reshape(-1), drift.reshape(-1),
                                                  model.sigma, dt, rng)
                    yn = yn.reshape(N, d)
                    logq = logq.reshape(N, d)
                    logw += np.sum(_cir_logpdf(yn, y, model.alpha, model.beta,
                                               model.sigma, dt) - logq, axis=1)
                    y = yn
        logw += np.sum(norm.logpdf(x[None, :], loc=y,
                                        scale=np.sqrt(model.noise_variance)), axis=1)
        if not np.isfinite(logw).any():
            raise FloatingPointError('all weights non-finite')
        inc = logsumexp(logw)
        increments.append(float(inc))
        w = np.exp(logw - inc)
        logw -= inc
        means.append(w @ y)
        ess = 1 / np.sum(w*w)
        esses.append(ess)
        if ess < ess_threshold * N:
            y = y[_systematic_resample(w, rng)]
            logw = np.full(N, -np.log(N))
    return MultiResult(np.asarray(means), np.asarray(esses),
                       float(sum(increments)), perf_counter()-start)


def simulate_multidim(model, *, dimension, n_observations, seed):
    if dimension < 1 or n_observations < 2:
        raise ValueError('dimension >=1 and n_observations >=2 required')
    rng = np.random.default_rng(seed)
    y = np.full(dimension, model.y0, dtype=float)
    states = [y.copy()]
    for _ in range(n_observations-1):
        y = exact_transition(y, model, model.observation_dt, rng)
        states.append(y.copy())
    states = np.asarray(states)
    observations = states + rng.normal(0, np.sqrt(model.noise_variance), states.shape)
    return states, observations
