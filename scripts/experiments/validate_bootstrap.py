
"""Validate the Bootstrap Particle Filter on a Gaussian model."""

import numpy as np
import matplotlib.pyplot as plt

from scripts.models.linear_gaussian import (
    LinearGaussianModel,
    simulate_data,
)
from scripts.filters.bootstrap import run_bootstrap
from scripts.utils.metrics import rmse
from scripts.utils.plotting import (
    plot_filter_validation,
    plot_ess,
)


def kalman_filter(y, rho, sigma_x, sigma_y):
    """Exact filtering means for the linear Gaussian model."""

    means = np.empty(len(y))

    mean = 0.0
    variance = sigma_x**2 / (1 - rho**2)

    for t, observation in enumerate(y):

        if t > 0:
            mean = rho * mean
            variance = rho**2 * variance + sigma_x**2

        gain = variance / (variance + sigma_y**2)

        mean += gain * (observation - mean)
        variance *= (1 - gain)

        means[t] = mean

    return means


def main():

    params = {
        "rho": 0.95,
        "sigma_x": 0.3,
        "sigma_y": 0.5,
    }

    T = 100
    N = 1000

    # Generate data
    x, y = simulate_data(
        T=T,
        seed=42,
        **params,
    )

    # Create model
    model = LinearGaussianModel(**params)

    # Run Bootstrap Particle Filter
    result = run_bootstrap(
        model=model,
        observations=y,
        N=N,
        seed=123,
    )

    # Exact Kalman filtering
    kalman_means = kalman_filter(
        y,
        **params,
    )

    # Evaluation
    print("\nBootstrap Particle Filter Validation")
    print("-" * 42)

    print(f"Particles: {N}")
    print(f"Observations: {T}")

    print(
        f"Bootstrap RMSE vs true states: "
        f"{rmse(result.means, x):.4f}"
    )

    print(
        f"Kalman RMSE vs true states:    "
        f"{rmse(kalman_means, x):.4f}"
    )

    print(
        f"Bootstrap RMSE vs Kalman:      "
        f"{rmse(result.means, kalman_means):.4f}"
    )

    print(f"Mean ESS: {np.mean(result.ess):.1f}")
    print(f"Runtime: {result.runtime:.4f} s")

    # Figures
    plot_filter_validation(
        x,
        y,
        result.means,
        kalman_means,
    )

    plot_ess(result.ess, N)

    plt.show()


if __name__ == "__main__":
    main()
