"""Figures for the presentation, built from the 9,000-run campaign CSVs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ncx2

ROOT = Path(__file__).resolve().parents[1]
RUNS = pd.read_csv(ROOT / "examples/summaries/cir_multidim_final/all_runs.csv")
SUMM = pd.read_csv(ROOT / "examples/summaries/cir_multidim_final/summary.csv")
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

METHODS = ["bootstrap", "lamperti", "lognormal"]
LABEL = {"bootstrap": "Bootstrap", "lamperti": "CDT-Lamperti", "lognormal": "CDT-lognormal"}
COLOR = {"bootstrap": "#257de0", "lamperti": "#f47230", "lognormal": "#00b894"}
MARKER = {"bootstrap": "o", "lamperti": "s", "lognormal": "^"}
STYLE = {"bootstrap": "-", "lamperti": "-", "lognormal": "--"}
OFFSET = {"bootstrap": -1, "lamperti": 0, "lognormal": 1}

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def runs(**sel):
    df = RUNS
    for k, v in sel.items():
        df = df[df[k] == v]
    return df


# 1. Observations of one CIR path under three noise levels
alpha, beta, sig2, y0, dt, K = 0.5, 0.2, 0.05, 1.0, 0.2, 150
rng = np.random.default_rng(42)
c = sig2 * (1 - np.exp(-beta * dt)) / (4 * beta)
nu = 4 * alpha / sig2
y = np.empty(K + 1)
y[0] = y0
for k in range(K):
    lam = 4 * beta * np.exp(-beta * dt) * y[k] / (sig2 * (1 - np.exp(-beta * dt)))
    y[k + 1] = c * ncx2.rvs(nu, lam, random_state=rng)
t = dt * np.arange(K + 1)
fig, axes = plt.subplots(1, 3, figsize=(9, 2.6), sharey=True)
for ax, R in zip(axes, [0.01, 0.0625, 1.0]):
    x = y + rng.normal(0, np.sqrt(R), K + 1)
    ax.plot(t, x, ".", color="#999999", ms=4, label="observation $X_k$")
    ax.plot(t, y, color="#257de0", lw=1.8, label="latent $Y_t$")
    ax.set_title(f"$R={R:g}$", fontsize=10)
    ax.set_xlabel("$t$")
axes[0].set_ylabel("level")
axes[0].legend(loc="upper left", fontsize=8)
save(fig, "observations")

# 2. nESS vs R, d=1 and d=10, N=500
fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, d in zip(axes, [1, 10]):
    for m in METHODS:
        g = runs(dimension=d, N=500, method=m).groupby("R")["mean_normalized_ess"]
        mean, lo, hi = g.mean(), g.quantile(0.1), g.quantile(0.9)
        ax.fill_between(mean.index, lo, hi, color=COLOR[m], alpha=0.15, lw=0)
        ax.plot(mean.index, mean, STYLE[m], marker=MARKER[m], color=COLOR[m], label=LABEL[m])
    ax.set_xscale("log")
    ax.set_title(f"$d={d}$", fontsize=10)
    ax.set_xlabel("observation-noise variance $R$")
    ax.set_ylim(0, 1)
axes[0].set_ylabel("mean normalized ESS")
axes[1].legend(loc="lower right", fontsize=8)
save(fig, "ess_vs_R")

# 3. MC RMSE vs d at R=0.01, N=500: all 30 runs + mean
fig, ax = plt.subplots(figsize=(6, 3.1))
dims = [1, 2, 3, 5, 10]
for m in METHODS:
    means = []
    for i, d in enumerate(dims):
        v = runs(R=0.01, dimension=d, N=500, method=m)["mc_rmse"].to_numpy()
        xpos = i + 0.18 * OFFSET[m]
        jit = rng.uniform(-0.05, 0.05, len(v))
        ax.scatter(xpos + jit, v, s=9, color=COLOR[m], alpha=0.35, lw=0)
        means.append(v.mean())
    ax.plot(np.arange(len(dims)) + 0.18 * OFFSET[m], means, STYLE[m], marker=MARKER[m],
            color=COLOR[m], label=LABEL[m])
ax.set_xticks(range(len(dims)), [str(d) for d in dims])
ax.set_xlabel("dimension $d$")
ax.set_ylabel("MC RMSE vs grid reference")
ax.legend(loc="upper left", fontsize=8)
save(fig, "rmse_vs_d")

# 4. MC RMSE vs R at d=10, N=500: all runs + mean
fig, ax = plt.subplots(figsize=(6, 3.1))
Rs = sorted(RUNS["R"].unique())
for m in METHODS:
    means = []
    for i, R in enumerate(Rs):
        v = runs(R=R, dimension=10, N=500, method=m)["mc_rmse"].to_numpy()
        jit = rng.uniform(-0.05, 0.05, len(v))
        ax.scatter(i + 0.18 * OFFSET[m] + jit, v, s=9, color=COLOR[m], alpha=0.35, lw=0)
        means.append(v.mean())
    ax.plot(np.arange(len(Rs)) + 0.18 * OFFSET[m], means, STYLE[m], marker=MARKER[m],
            color=COLOR[m], label=LABEL[m])
ax.set_xticks(range(len(Rs)), ["0.01", "0.0156", "0.0625", "0.25", "1"])
ax.set_xlabel("observation-noise variance $R$")
ax.set_ylabel("MC RMSE vs grid reference")
ax.legend(loc="upper left", fontsize=8)
save(fig, "rmse_vs_R_d10")

# 5. MC RMSE vs N at R=0.01, d=1 and d=10
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, d in zip(axes, [1, 10]):
    for m in METHODS:
        g = runs(R=0.01, dimension=d, method=m).groupby("N")["mc_rmse"]
        mean, lo, hi = g.mean(), g.quantile(0.1), g.quantile(0.9)
        ax.fill_between(mean.index, lo, hi, color=COLOR[m], alpha=0.15, lw=0)
        ax.plot(mean.index, mean, STYLE[m], marker=MARKER[m], color=COLOR[m], label=LABEL[m])
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 250, 500], ["50", "100", "250", "500"])
    ax.minorticks_off()
    ax.set_title(f"$d={d}$, $R=0.01$", fontsize=10)
    ax.set_xlabel("number of particles $N$")
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("MC RMSE vs grid reference")
axes[1].legend(loc="upper right", fontsize=8)
save(fig, "rmse_vs_N")

# 6. Conditional Var log-likelihood and runtime vs d (R=0.01, N=500), two panels.
# Variance over the 10 filter seeds within each dataset, averaged over the 3 datasets
# (the summary.csv column pools datasets and so mixes in data variability).
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
s = SUMM[(SUMM.R == 0.01) & (SUMM.N == 500)]
r = runs(R=0.01, N=500)
cvar = (r.groupby(["method", "dimension", "data_seed"])["log_likelihood"].var()
        .groupby(["method", "dimension"]).mean())
for m in METHODS:
    sm = s[s.method == m].sort_values("dimension")
    axes[0].plot(cvar[m].index, cvar[m].values, STYLE[m], marker=MARKER[m],
                 color=COLOR[m], label=LABEL[m])
    axes[1].plot(sm.dimension, sm.mean_runtime_s, STYLE[m], marker=MARKER[m],
                 color=COLOR[m], label=LABEL[m])
for ax in axes:
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(dims)
    ax.set_xlabel("dimension $d$")
axes[0].set_title(r"$\mathrm{Var}(\log\widehat Z)$ over filter seeds (per dataset)", fontsize=10)
axes[1].set_title("runtime per filter run [s]", fontsize=10)
axes[0].legend(loc="upper left", fontsize=8)
save(fig, "varlogZ_runtime")
print("figures written to", OUT)
