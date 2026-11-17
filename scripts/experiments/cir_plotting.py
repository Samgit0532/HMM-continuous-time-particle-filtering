"""Visualize CIR trajectories and filtering results."""
from pathlib import Path
import matplotlib.pyplot as plt

def plot_experiment(frame, observed=None, *, title=None, output=None, show=True):
    """Visualize latent path, noisy observations, optional filter mean and ESS."""
    frame = frame.sort_values('time')
    if observed is None:
        observed = frame.loc[frame['observation'].notna()].copy()
    fig, (ax, ax_ess) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True,
        gridspec_kw={'height_ratios': [3, 1]},
    )
    ax.plot(frame['time'], frame['true_state'], label='True CIR trajectory', lw=1.8)
    ax.scatter(observed['time'], observed['observation'], s=13, alpha=0.55,
               label='Noisy observations')
    if 'filtered_mean' in observed.columns:
        ax.plot(observed['time'], observed['filtered_mean'], lw=1.6,
                label='Bootstrap estimate')
    ax.set_ylabel('State')
    ax.set_title(title or str(frame['experiment_id'].iloc[0]))
    ax.grid(alpha=0.2)
    ax.legend()
    if 'ess' in observed.columns:
        ax_ess.plot(observed['time'], observed['ess'], label='ESS')
        ax_ess.legend()
    else:
        ax_ess.text(0.5, 0.5, 'Run filter to display ESS',
                    transform=ax_ess.transAxes, ha='center', va='center')
    ax_ess.set_ylabel('ESS')
    ax_ess.set_xlabel('Time')
    ax_ess.grid(alpha=0.2)
    fig.tight_layout()
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig

