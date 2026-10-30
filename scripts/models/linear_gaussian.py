
"""Linear Gaussian state-space model for bootstrap validation."""

import numpy as np
from particles import distributions as dists
from particles import state_space_models as ssm


class LinearGaussianModel(ssm.StateSpaceModel):
    """Stationary AR(1) process with Gaussian observations."""

    def PX0(self):
        std = self.sigma_x / np.sqrt(1 - self.rho**2)
        return dists.Normal(loc=0.0, scale=std)

    def PX(self, t, xp):
        return dists.Normal(
            loc=self.rho * xp,
            scale=self.sigma_x,
        )

    def PY(self, t, xp, x):
        return dists.Normal(
            loc=x,
            scale=self.sigma_y,
        )


def simulate_data(
    T=100,
    rho=0.95,
    sigma_x=0.3,
    sigma_y=0.5,
    seed=42,
):
    """Generate hidden states and noisy observations."""

    if T < 1 or abs(rho) >= 1:
        raise ValueError("Require T >= 1 and |rho| < 1.")

    if sigma_x <= 0 or sigma_y <= 0:
        raise ValueError("Noise standard deviations must be positive.")

    rng = np.random.default_rng(seed)

    x = np.empty(T)
    y = np.empty(T)

    initial_std = sigma_x / np.sqrt(1 - rho**2)

    x[0] = rng.normal(0.0, initial_std)
    y[0] = x[0] + rng.normal(0.0, sigma_y)

    for t in range(1, T):
        x[t] = rho * x[t - 1] + rng.normal(0.0, sigma_x)
        y[t] = x[t] + rng.normal(0.0, sigma_y)

    return x, y
