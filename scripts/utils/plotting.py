
"""Visualization functions for filtering experiments."""

import matplotlib.pyplot as plt
import numpy as np


def plot_filter_validation(
    hidden_states,
    observations,
    bootstrap_means,
    kalman_means,
):
    """Compare bootstrap estimates with the exact Kalman filter."""

    t = np.arange(len(observations))

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(
        t, hidden_states,
        label="True hidden state",
        color="black",
        linewidth=2,
    )

    ax.scatter(
        t, observations,
        label="Noisy observations",
        color="gray",
        alpha=0.4,
        s=12,
    )

    ax.plot(
        t, bootstrap_means,
        label="Bootstrap Particle Filter",
        linewidth=1.8,
    )

    ax.plot(
        t, kalman_means,
        label="Kalman Filter",
        linestyle="--",
        linewidth=1.8,
    )

    ax.set(
        xlabel="Time",
        ylabel="Hidden state",
        title="Bootstrap Particle Filter Validation",
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    return fig


def plot_ess(ess, N):
    """Plot effective sample size over time."""

    fig, ax = plt.subplots(figsize=(10, 3.5))

    ax.plot(ess, label="ESS")
    ax.axhline(
        N,
        linestyle="--",
        color="gray",
        label="Number of particles",
    )

    ax.set(
        xlabel="Time",
        ylabel="ESS",
        title="Effective Sample Size",
        ylim=(0, N * 1.05),
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    return fig
