"""Batched Gauss-Hermite evaluation of CIR observation guidance.

This is an optional accelerated reference. The existing CIRNumericalGuidance
remains the independent adaptive-quadrature reference and fallback.
"""
import numpy as np
from scipy.special import logsumexp, roots_hermitenorm
from scipy.stats import ncx2, norm

from scripts.guidance.cir_numerical import CIRNumericalGuidance


class CIRFastNumericalGuidance(CIRNumericalGuidance):
    """Batched observation-centred quadrature, with convergence fallback.

    Computes h=E[g_R(x|Y_T)|Y_t=y] by integrating against the observation
    Gaussian. Checks two quadrature orders and falls back to the original
    adaptive SciPy quadrature when they disagree. No interpolation or learning.
    """

    def __init__(self, *args, nodes=64, max_nodes=256, quad_tol=2e-4,
                 batch_size=128, **kwargs):
        super().__init__(*args, **kwargs)
        if nodes < 8 or max_nodes < 2 * nodes or batch_size < 1 or quad_tol <= 0:
            raise ValueError('Invalid quadrature configuration')
        self.nodes = int(nodes)
        self.max_nodes = int(max_nodes)
        self.quad_tol = float(quad_tol)
        self.batch_size = int(batch_size)
        self._rules = {}

    def _rule(self, n):
        if n not in self._rules:
            z, w = roots_hermitenorm(n)
            self._rules[n] = (z, np.log(w) - 0.5 * np.log(2 * np.pi))
        return self._rules[n]

    def _batched_log_h(self, tau, states, observation, n):
        z, logw = self._rule(n)
        targets = observation + np.sqrt(self.R) * z
        valid = targets > 0
        if not valid.any():
            return np.full(len(states), -np.inf)
        e = np.exp(-self.beta * tau)
        c = self.sigma**2 * (-np.expm1(-self.beta * tau)) / (4 * self.beta)
        df = 4 * self.alpha / self.sigma**2
        nc = e * states / c
        # log h = log sum w_j p_CIR(observation + sqrt(R) z_j | y)
        out = np.empty(len(states))
        for i in range(0, len(states), self.batch_size):
            part = nc[i:i+self.batch_size]
            lp = ncx2.logpdf(targets[valid][None, :] / c,
                             df, part[:, None]) - np.log(c)
            out[i:i+self.batch_size] = logsumexp(lp + logw[valid], axis=1)
        return out

    def log_h(self, t, y, observation, T):
        arr = np.asarray(y, dtype=float)
        if np.any(~np.isfinite(arr)) or np.any(arr < 0) or T < t:
            raise ValueError('Invalid states or times')
        states = np.atleast_1d(arr).ravel()
        tau = float(T-t)
        if tau <= 1e-12:
            result = norm.logpdf(observation, loc=states, scale=np.sqrt(self.R))
        else:
            low = self._batched_log_h(tau, states, observation, self.nodes)
            high_n = min(self.max_nodes, 2*self.nodes)
            high = self._batched_log_h(tau, states, observation, high_n)
            good = (np.isfinite(low) & np.isfinite(high)
                    & (np.abs(low-high) <= self.quad_tol))
            result = high.copy()
            for idx in np.flatnonzero(~good):
                result[idx] = self._one_log_h(float(t), float(states[idx]),
                                               float(observation), float(T))
        result = result.reshape(arr.shape)
        return result.item() if arr.ndim == 0 else result

    def grad_log_h(self, t, y, observation, T):
        arr = np.asarray(y, dtype=float)
        if np.any(arr < 0):
            raise ValueError('State must be nonnegative')
        step = self.gradient_step * np.maximum(1.0, arr)
        upper = self.log_h(t, arr+step, observation, T)
        lower_state = np.where(arr > step, arr-step, arr)
        lower = self.log_h(t, lower_state, observation, T)
        out = (np.asarray(upper)-np.asarray(lower))/(arr+step-lower_state)
        return out.item() if arr.ndim == 0 else out
