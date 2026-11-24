"""Deterministic 1D CIR filtering reference using its exact transition density.

A quadrature approximation to the discrete-time filtering recursion, NOT
numerical Doob guidance. No dependency on the particles or TensorFlow packages.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from scipy.stats import ncx2


@dataclass
class GridFilterResult:
    means: np.ndarray
    log_likelihood: float
    log_likelihood_increments: np.ndarray
    grid: np.ndarray
    posterior_mass: np.ndarray
    max_transition_mass_error: float
    predictive_mass_before_update: np.ndarray
    predictive_mass_loss: np.ndarray
    posterior_weighted_transition_mass_loss: np.ndarray


def _transition_matrix(grid, alpha, beta, sigma, dt):
    """P[i,j] = density(next grid[i] | previous grid[j])."""
    e = np.exp(-beta * dt)
    c = sigma**2 * (-np.expm1(-beta * dt)) / (4.0 * beta)
    dof = 4.0 * alpha / sigma**2
    nc = 4.0 * beta * e * grid / (sigma**2 * (-np.expm1(-beta * dt)))
    return ncx2.pdf(grid[:, None] / c, dof, nc[None, :]) / c


def filter_cir_grid(observations, *, alpha=0.5, beta=0.2,
                    sigma=np.sqrt(0.05), y0=1.0, observation_dt=0.2,
                    R=0.01, n_grid=501, upper=8.0):
    """Filter noisy CIR observations including X_0, for a fixed known Y_0.

    Grid nodes include both 0 and upper; trapezoidal quadrature weights.
    Transition columns are NOT renormalized: lost tail mass is diagnosed.
    A grid-refinement and upper-bound check are required before use as truth.
    """
    obs = np.asarray(observations, dtype=float)
    if obs.ndim != 1 or not len(obs) or not np.all(np.isfinite(obs)):
        raise ValueError('observations must be a nonempty finite 1D array')
    if not (alpha > 0 and beta > 0 and sigma > 0 and y0 >= 0 and observation_dt > 0 and R > 0):
        raise ValueError('invalid model parameters')
    if n_grid < 3 or upper <= max(y0, 0):
        raise ValueError('grid too small or upper bound below y0')
    grid = np.linspace(0., float(upper), int(n_grid))
    dx = grid[1] - grid[0]
    weights = np.full(len(grid), dx)
    weights[[0, -1]] *= 0.5
    trans = _transition_matrix(grid, alpha, beta, sigma, observation_dt)
    if not np.all(np.isfinite(trans)) or np.any(trans < 0):
        raise FloatingPointError('non-finite CIR transition matrix')
    col_mass = weights @ trans
    mass_error = float(np.max(np.abs(col_mass - 1.)))
    # Exact initial state: observation X_0 contributes a likelihood but does
    # not alter the known state. Propagate from a point mass for X_1.
    ll0 = -0.5 * (np.log(2 * np.pi * R) + (obs[0] - y0)**2 / R)
    increments = [float(ll0)]
    means = [float(y0)]
    mass = None
    predictive_masses = [np.nan]
    weighted_losses = [np.nan]
    if len(obs) > 1:
        e = np.exp(-beta * observation_dt)
        c = sigma**2 * (-np.expm1(-beta * observation_dt)) / (4. * beta)
        dof = 4. * alpha / sigma**2
        nc0 = 4. * beta * e * y0 / (sigma**2 * (-np.expm1(-beta * observation_dt)))
        initial_density = ncx2.pdf(grid / c, dof, nc0) / c
    for k in range(1, len(obs)):
        if k == 1:
            pred_density = initial_density
            weighted_losses.append(np.nan)  # First step starts at exact y0, not a grid posterior.
        else:
            # Weighted transition truncation diagnostic under the previous posterior.
            weighted_losses.append(float(np.dot(mass, 1.0 - col_mass)))
            pred_density = trans @ mass
        pred_mass = pred_density * weights
        predictive_masses.append(float(pred_mass.sum()))
        if not np.all(np.isfinite(pred_mass)) or np.any(pred_mass < 0) or pred_mass.sum() <= 0:
            raise FloatingPointError('invalid predicted grid mass')
        log_obs = -0.5 * (np.log(2 * np.pi * R) + (obs[k] - grid)**2 / R)
        log_joint = np.log(np.maximum(pred_mass, np.finfo(float).tiny)) + log_obs
        increment = float(logsumexp(log_joint))
        mass = np.exp(log_joint - increment)
        increments.append(increment)
        means.append(float(grid @ mass))
    return GridFilterResult(
        means=np.asarray(means),
        log_likelihood=float(np.sum(increments)),
        log_likelihood_increments=np.asarray(increments),
        grid=grid,
        posterior_mass=mass,
        max_transition_mass_error=mass_error,
        predictive_mass_before_update=np.asarray(predictive_masses),
        predictive_mass_loss=1.0 - np.asarray(predictive_masses),
        posterior_weighted_transition_mass_loss=np.asarray(weighted_losses),
    )


def compare_grids(observations, *, resolutions=(251, 501, 1001), upper=8., **kwargs):
    """Return refinement diagnostics; users must inspect convergence."""
    runs = [filter_cir_grid(observations, n_grid=n, upper=upper, **kwargs) for n in resolutions]
    rows = []
    for i, (n, r) in enumerate(zip(resolutions, runs)):
        rows.append(dict(n_grid=n, upper=upper, log_likelihood=r.log_likelihood,
                         max_transition_mass_error=r.max_transition_mass_error,
                         max_predictive_mass_loss=float(np.nanmax(r.predictive_mass_loss)) if len(r.means)>1 else np.nan,
                         max_mean_change_vs_previous=np.nan if i == 0 else float(np.max(np.abs(r.means-runs[i-1].means))),
                         loglik_change_vs_previous=np.nan if i == 0 else float(abs(r.log_likelihood-runs[i-1].log_likelihood))))
    return rows, runs
