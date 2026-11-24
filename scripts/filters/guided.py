"""Two positive CIR guided proposals with exact CIR importance corrections.

Methods:
  lognormal: positive moment-matched local Gaussian proposal in Y (no Lamperti).
  lamperti: drift-implicit positive proposal in Z=2 sqrt(Y)/sigma.

Both use an exact CIR transition as the TARGET over each substep and compute
log p_CIR(y_next|y) - log q(y_next|y, observation). Thus both are valid
importance samplers for the CIR *grid-time* model, even though the proposal
itself is a discretization of the guided SDE. They are NOT exact continuous-
time Doob diffusions. Resampling occurs at observation times only.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.special import logsumexp
from scipy.stats import ncx2, norm

@dataclass
class GuidedResult:
    means: np.ndarray
    ess: np.ndarray
    runtime: float
    log_likelihood: float
    log_likelihood_increments: np.ndarray


def _cir_logpdf(next_y, y, alpha, beta, sigma, dt):
    e = np.exp(-beta*dt)
    c = sigma**2 * (-np.expm1(-beta*dt))/(4*beta)
    dof = 4*alpha/sigma**2
    nc = e*y/c
    return ncx2.logpdf(next_y/c, dof, nc) - np.log(c)


def _systematic_resample(w, rng):
    n = len(w)
    points = (rng.random() + np.arange(n))/n
    return np.searchsorted(np.cumsum(w), points).clip(0,n-1)


def _step_lognormal(y, drift, sigma, dt, rng):
    # Match positive mean and variance locally; not Euler with clipping.
    mean = np.maximum(y + drift*dt, 1e-12)
    var = sigma**2 * y * dt
    s2 = np.log1p(var/mean**2)
    s = np.sqrt(np.maximum(s2, 1e-16))
    mu = np.log(mean) - s2/2
    yn = rng.lognormal(mu, s)
    logq = norm.logpdf(np.log(yn), mu, s) - np.log(yn)
    return yn, logq


def _step_lamperti(y, drift, alpha, beta, sigma, dt, rng):
    # Z=2 sqrt(Y)/sigma. Drift = a/Z - b Z + guidance_Z.
    # Evaluate guidance_Z explicitly at start, implicit base CIR drift.
    z = 2*np.sqrt(y)/sigma
    a = 2*alpha/sigma**2 - 0.5
    b = beta/2
    guide_z = (drift - (alpha-beta*y)) / (sigma*np.sqrt(y))
    v = z + dt*guide_z + np.sqrt(dt)*rng.normal(size=len(y))
    d = 1 + b*dt
    zn = (v + np.sqrt(v*v + 4*d*a*dt))/(2*d)
    yn = (sigma*zn/2)**2
    # Invert implicit map: v=d*znew-a*dt/znew.
    # q_Y = normal(v; z+guide_z*dt, dt) * dv/dznew * dznew/dynew
    logq = (norm.logpdf(d*zn-a*dt/zn, loc=z+dt*guide_z,
                        scale=np.sqrt(dt))
            + np.log(d+a*dt/zn**2) - np.log(sigma**2*zn/2))
    return yn, logq


def run_guided(model, observations, guidance, *, method='lamperti', N=1000,
               seed=123, substeps=10, ess_threshold=0.5):
    """Filter with guided proposals; h is supplied via grad_log_h(t,y,obs,T).

    observations[0] is at t=0. Fixed y0 is assumed. Returns filtering means
    before resampling. Requires Feller strict condition for Lamperti implicit
    scheme (a>0), beta>0, positive y0, positive observation variance.
    """
    if method not in ('lamperti', 'lognormal'):
        raise ValueError('method must be lamperti or lognormal')
    if N < 2 or substeps < 1 or not 0 < ess_threshold <= 1:
        raise ValueError('Invalid particle count, substeps or ESS threshold')
    if 2*model.alpha <= model.sigma**2 or model.y0 <= 0:
        raise ValueError('This implementation requires 2*alpha > sigma**2 and y0>0')
    obs = np.asarray(observations, dtype=float)
    if obs.ndim != 1 or not len(obs) or not np.isfinite(obs).all():
        raise ValueError('Expected a finite nonempty 1D observation array')
    rng = np.random.default_rng(seed)
    y = np.full(N, model.y0, dtype=float)
    logw = np.full(N, -np.log(N))
    means, esses, loglik_increments = [], [], []
    dt = model.observation_dt/substeps
    start = perf_counter()
    for k, x in enumerate(obs):
        if k:
            T = k*model.observation_dt
            for j in range(substeps):
                t = (k-1)*model.observation_dt + j*dt
                grad = np.asarray(guidance.grad_log_h(t, y, x, T), dtype=float)
                if grad.shape not in ((), y.shape) or not np.isfinite(grad).all():
                    raise ValueError('Invalid guidance gradient')
                drift = model.alpha-model.beta*y + model.sigma**2*y*grad
                if method == 'lamperti':
                    yn, logq = _step_lamperti(y, drift, model.alpha,
                                             model.beta, model.sigma, dt, rng)
                else:
                    yn, logq = _step_lognormal(y, drift, model.sigma, dt, rng)
                logw += _cir_logpdf(yn, y, model.alpha, model.beta,
                                    model.sigma, dt) - logq
                y = yn
        logw += norm.logpdf(x, loc=y, scale=np.sqrt(model.noise_variance))
        if not np.isfinite(logw).any():
            raise FloatingPointError('All particle weights vanished')
        increment = logsumexp(logw)
        loglik_increments.append(float(increment))
        logw -= increment
        w = np.exp(logw)
        ess = 1/np.sum(w*w)
        means.append(np.dot(w,y))
        esses.append(ess)
        if ess < ess_threshold*N:
            y = y[_systematic_resample(w, rng)]
            logw = np.full(N, -np.log(N))
    return GuidedResult(
        means=np.asarray(means),
        ess=np.asarray(esses),
        runtime=perf_counter()-start,
        log_likelihood=float(np.sum(loglik_increments)),
        log_likelihood_increments=np.asarray(loglik_increments),
    )
