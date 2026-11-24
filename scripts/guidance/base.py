"""Guidance interface. The filter only needs grad_log_h."""
import numpy as np

class ConstantGuidance:
    """h=1: zero guidance; useful as a consistency test."""
    def log_h(self, t, y, observation, T):
        return np.zeros_like(np.asarray(y, dtype=float))

    def grad_log_h(self, t, y, observation, T):
        return np.zeros_like(np.asarray(y, dtype=float))

class GaussianProxyGuidance:
    """Heuristic only, NOT the exact CIR Doob h-function.

    Assumes future state roughly equals current state, with variance
    R + process_variance_per_time * (T-t). Useful for smoke tests.
    """
    def __init__(self, R, process_variance_per_time=0.05):
        self.R = float(R)
        self.process_variance_per_time = float(process_variance_per_time)
        if self.R <= 0 or self.process_variance_per_time < 0:
            raise ValueError('Invalid proxy variances')

    def _var(self, t, T):
        return self.R + self.process_variance_per_time * max(T-t, 0.)

    def log_h(self, t, y, observation, T):
        v = self._var(t, T)
        return -0.5 * (np.log(2*np.pi*v) + (np.asarray(y)-observation)**2/v)

    def grad_log_h(self, t, y, observation, T):
        return (observation - np.asarray(y)) / self._var(t, T)
