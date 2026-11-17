"""CIR state-space model for the existing Bootstrap Particle Filter.

Exact CIR transitions; Gaussian observations with variance R.
"""
import numpy as np
from scipy.stats import ncx2
from particles import distributions as dists
from particles import state_space_models as ssm


class FixedInitial:
    """Point-mass prior Y_0=y0 (no initial uncertainty)."""
    dim=1
    def __init__(self, value):
        self.value = float(value)

    def rvs(self, size=None):
        return np.full(size, self.value) if size is not None else self.value

    def logpdf(self, x):
        return np.where(np.asarray(x) == self.value, 0.0, -np.inf)


class CIRTransition:
    """Exact non-central chi-square transition of the CIR diffusion."""

    def __init__(self, xp, alpha, beta, sigma, delta):
        e = np.exp(-beta * delta)
        self.scale = sigma**2 * (-np.expm1(-beta * delta)) / (4 * beta)
        self.df = 4 * alpha / sigma**2
        self.nc = 4 * beta * e * np.asarray(xp) / (sigma**2 * (1 - e))

    def rvs(self, size=None):
        if size is None:
            return self.scale * ncx2.rvs(self.df, self.nc)
        return self.scale * ncx2.rvs(self.df, self.nc, size=size)

    def logpdf(self, x):
        return ncx2.logpdf(np.asarray(x) / self.scale, self.df, self.nc) - np.log(self.scale)


class CIRModel(ssm.StateSpaceModel):
    """Observation k corresponds to t=k*observation_dt, including t=0."""

    def __init__(self, alpha=0.5, beta=0.2, sigma=np.sqrt(0.05),
                 y0=1.0, observation_dt=0.2, noise_variance=0.1):
        if alpha <= 0 or beta <= 0 or sigma <= 0 or y0 < 0 or observation_dt <= 0 or noise_variance <= 0:
            raise ValueError('Invalid CIR parameters or observation variance')
        super().__init__(alpha=alpha, beta=beta, sigma=sigma, y0=y0,
                         observation_dt=observation_dt, noise_variance=noise_variance)

    def PX0(self):
        return FixedInitial(self.y0)

    def PX(self, t, xp):
        return CIRTransition(xp, self.alpha, self.beta, self.sigma, self.observation_dt)

    def PY(self, t, xp, x):
        return dists.Normal(loc=x, scale=np.sqrt(self.noise_variance))
