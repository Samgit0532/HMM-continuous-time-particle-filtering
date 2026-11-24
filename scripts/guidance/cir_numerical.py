"""Numerical Doob h for a CIR diffusion with Gaussian observations.

h(t,y;obs,T) = integral Normal(obs;z,R) CIR_density(z|y,T-t) dz.
This is a reference implementation, not a fast production approximation.
"""
import numpy as np
from scipy.integrate import quad
from scipy.stats import ncx2, norm


class CIRNumericalGuidance:
    def __init__(self, alpha=0.5, beta=0.2, sigma=np.sqrt(0.05), R=0.1,
                 rtol=1e-8, gradient_step=1e-3):
        if min(alpha, beta, sigma, R, rtol, gradient_step) <= 0:
            raise ValueError('Parameters must be positive')
        self.alpha, self.beta, self.sigma, self.R = map(float, (alpha,beta,sigma,R))
        self.rtol, self.gradient_step = float(rtol), float(gradient_step)

    def _one_log_h(self, t, y, observation, T):
        if y < 0 or T < t:
            raise ValueError('Require y >= 0 and T >= t')
        tau = T-t
        if tau <= 1e-12:
            return float(norm.logpdf(observation, loc=y, scale=np.sqrt(self.R)))
        e = np.exp(-self.beta*tau)
        c = self.sigma**2*(-np.expm1(-self.beta*tau))/(4*self.beta)
        df = 4*self.alpha/self.sigma**2
        nc = e*y/c
        # Bound the integral to a high-probability CIR transition interval.
        # This avoids missing a narrow density peak when tau is small.
        lo, hi = ncx2.ppf([1e-12, 1-1e-12], df, nc)
        if not np.isfinite(hi) or hi <= lo:
            raise FloatingPointError('Could not determine CIR integration interval')
        center = float(observation / c)
        points = [center] if lo < center < hi else None
        val, err = quad(lambda u: norm.pdf(observation, loc=c*u,
                                          scale=np.sqrt(self.R)) * ncx2.pdf(u, df, nc),
                        lo, hi, points=points, epsrel=self.rtol,
                        epsabs=1e-13, limit=300)
        if not np.isfinite(val) or val <= 0:
            raise FloatingPointError('h underflow/integration failed; use a scaled integral or narrower domain')
        return float(np.log(val))

    def log_h(self, t, y, observation, T):
        arr = np.asarray(y, dtype=float)
        out = np.empty_like(arr, dtype=float)
        for idx in np.ndindex(arr.shape):
            out[idx] = self._one_log_h(float(t), float(arr[idx]), float(observation), float(T))
        return out.item() if arr.ndim == 0 else out

    def grad_log_h(self, t, y, observation, T):
        arr = np.asarray(y, dtype=float)
        out = np.empty_like(arr, dtype=float)
        for idx in np.ndindex(arr.shape):
            x = float(arr[idx])
            if x < 0:
                raise ValueError('State must be nonnegative')
            step = self.gradient_step * max(1., x)
            if x > step:
                out[idx] = (self._one_log_h(t,x+step,observation,T)
                            -self._one_log_h(t,x-step,observation,T))/(2*step)
            else:
                out[idx] = (self._one_log_h(t,x+step,observation,T)
                            -self._one_log_h(t,x,observation,T))/step
        return out.item() if arr.ndim == 0 else out
