
"""Monte Carlo validation of the Bootstrap Particle Filter."""

import numpy as np
import matplotlib.pyplot as plt

from scripts.models.linear_gaussian import (
    LinearGaussianModel,
    simulate_data,
)
from scripts.filters.bootstrap import run_bootstrap
from scripts.utils.metrics import rmse
from scripts.experiments.validate_bootstrap import kalman_filter


def main():

    # Model parameters
    params = {
        "rho": 0.95,
        "sigma_x": 0.3,
        "sigma_y": 0.5,
    }

    T = 100
    particle_counts = [100, 500, 1000, 5000]
    n_runs = 10

    # Fixed dataset for all Monte Carlo runs
    x, y = simulate_data(
        T=T,
        seed=42,
        **params,
    )

    # Exact reference: Kalman filter
    kalman_means = kalman_filter(
        y,
        **params,
    )

    results = {}

    print("\nMonte Carlo Validation")
    print("=" * 65)

    for N in particle_counts:

        errors = []
        runtimes = []
        mean_ess = []

        for run in range(n_runs):

            model = LinearGaussianModel(**params)

            result = run_bootstrap(
                model=model,
                observations=y,
                N=N,
                seed=1000 + run,
            )

            errors.append(
                rmse(result.means, kalman_means)
            )

            runtimes.append(result.runtime)
            mean_ess.append(np.mean(result.ess) / N)

        results[N] = {
            "errors": np.array(errors),
            "runtimes": np.array(runtimes),
            "ess": np.array(mean_ess),
        }

        print(
            f"N={N:5d} | "
            f"RMSE={np.mean(errors):.5f} "
            f"+/- {np.std(errors, ddof=1):.5f} | "
            f"Runtime={np.mean(runtimes):.3f}s | "
            f"ESS/N={np.mean(mean_ess):.3f}"
        )

    # -------------------------------------------------
    # Plot 1: Monte Carlo approximation error
    # -------------------------------------------------

    N_values = np.array(particle_counts)

    mean_errors = np.array([
        np.mean(results[N]["errors"])
        for N in particle_counts
    ])

    std_errors = np.array([
        np.std(results[N]["errors"], ddof=1)
        for N in particle_counts
    ])

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        N_values,
        mean_errors,
        yerr=std_errors,
        fmt="o-",
        capsize=5,
        label="Bootstrap vs Kalman",
    )

    ax.set_xscale("log")

    ax.set(
        xlabel="Number of particles (N)",
        ylabel="RMSE relative to Kalman",
        title="Monte Carlo Convergence of the Bootstrap Filter",
    )

    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    # -------------------------------------------------
    # Plot 2: Computational runtime
    # -------------------------------------------------

    mean_runtimes = np.array([
        np.mean(results[N]["runtimes"])
        for N in particle_counts
    ])

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        N_values,
        mean_runtimes,
        "o-",
    )

    ax.set_xscale("log")

    ax.set(
        xlabel="Number of particles (N)",
        ylabel="Runtime (seconds)",
        title="Bootstrap Particle Filter Computational Cost",
    )

    ax.grid(alpha=0.25)
    fig.tight_layout()

    # -------------------------------------------------
    # Plot 3: Relative ESS
    # -------------------------------------------------

    mean_relative_ess = np.array([
        np.mean(results[N]["ess"])
        for N in particle_counts
    ])

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        N_values,
        mean_relative_ess,
        "o-",
    )

    ax.set_xscale("log")

    ax.set(
        xlabel="Number of particles (N)",
        ylabel="Mean ESS / N",
        title="Relative Effective Sample Size",
        ylim=(0, 1.05),
    )

    ax.grid(alpha=0.25)
    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
