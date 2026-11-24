
"""Bootstrap Particle Filter using the particles library."""

from dataclasses import dataclass

import numpy as np
import particles
from particles import state_space_models as ssm


@dataclass
class FilterResult:
    """Common output format for filtering algorithms."""

    means: np.ndarray
    ess: np.ndarray
    runtime: float
    log_likelihood: float
    log_likelihood_increments: np.ndarray


def run_bootstrap(
    model,
    observations,
    N=1000,
    seed=123,
    resampling="systematic",
    ESSrmin=1.0,
):
    """
    Run a Bootstrap Particle Filter.

    Parameters
    ----------
    model : StateSpaceModel
        Model defining PX0, PX and PY.
    observations : array-like
        Observed time series.
    N : int
        Number of particles.
    seed : int
        Random seed.
    resampling : str
        Resampling scheme.
    ESSrmin : float
        ESS threshold as a fraction of N.

    Returns
    -------
    FilterResult
        Filtering means, ESS values and runtime.
    """

    from time import perf_counter

    observations = np.asarray(observations)

    if observations.size == 0:
        raise ValueError("Observations cannot be empty.")

    if N < 1:
        raise ValueError("N must be positive.")

    fk = ssm.Bootstrap(
        ssm=model,
        data=observations,
    )

    # Preserve the caller's NumPy random state.
    old_state = np.random.get_state()

    try:
        np.random.seed(seed)

        pf = particles.SMC(
            fk=fk,
            N=N,
            resampling=resampling,
            ESSrmin=ESSrmin,
            verbose=False,
        )

        means = []
        ess = []
        loglik_increments = []
        previous_loglik = 0.0

        start = perf_counter()

        for _ in pf:
            means.append(
                np.sum(pf.W * pf.X)
            )
            ess.append(pf.wgts.ESS)
            cumulative_loglik = float(pf.logLt)
            loglik_increments.append(cumulative_loglik - previous_loglik)
            previous_loglik = cumulative_loglik

        runtime = perf_counter() - start

    finally:
        np.random.set_state(old_state)

    return FilterResult(
        means=np.asarray(means),
        ess=np.asarray(ess),
        runtime=runtime,
        log_likelihood=float(previous_loglik),
        log_likelihood_increments=np.asarray(loglik_increments),
    )
