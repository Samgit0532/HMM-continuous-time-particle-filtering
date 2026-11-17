# Continuous-Time Particle Filtering

This project studies particle filtering for nonlinear financial diffusions. The goal is to implement an observation-guided continuous-time particle filter based on Doob's h-transform (Paper 1), and compare it with a standard Bootstrap Particle Filter on the same simulated financial data (Paper 2).

In particular, we investigate how **Gaussian observation-noise variance** affects filtering accuracy, particle degeneracy and computational cost. The reference papers are in [`papers/`](papers/).

## 1. Installation

Requirements: Git and Conda (Miniconda, Anaconda or Miniforge).

```bash
git clone https://github.com/Samgit0532/HMM-continuous-time-particle-filtering.git
cd HMM-continuous-time-particle-filtering
./setup_env.sh
conda activate hmm
```

The shared environment is specified in [`environment.yml`](environment.yml) and includes `particles`, scientific Python libraries and Jupyter. Select the **Python (HMM)** kernel in notebooks.

## 2. Project progress

| Component | Description | Status |
|---|---|---|
| Environment setup | Shared Conda environment, scientific dependencies and `particles` | Completed |
| Bootstrap Particle Filter | Reusable Bootstrap PF, estimates, ESS and runtime | Completed |
| Linear Gaussian validation | Compare against Kalman; 10 Monte Carlo runs for multiple particle counts | Completed |
| Financial diffusion model | CIR diffusion, exact transition simulation, discrete Gaussian-noisy observations | Implemented |
| CIR Bootstrap experiments | Save datasets locally; filter a fixed trajectory; visualize estimates and ESS | Implemented; further numerical validation ongoing |
| Guided continuous-time filter | Study Paper 1 and implement observation-guided filtering | **Next** |
| Filter comparison | Same datasets; compare RMSE, ESS, runtime and Monte Carlo variability across observation-noise levels | **After guided filter** |

### Linear Gaussian benchmark

The Bootstrap Filter was validated against the exact Kalman filter using the same 100-observation dataset, with 10 independent filtering runs per particle count.

| Particles (N) | Mean RMSE vs Kalman | Standard deviation | Mean ESS/N |
|---:|---:|---:|---:|
| 100 | 0.04020 | 0.00514 | 0.745 |
| 500 | 0.01914 | 0.00334 | 0.744 |
| 1000 | 0.01467 | 0.00332 | 0.742 |
| 5000 | 0.00620 | 0.00123 | 0.742 |

These recorded benchmark results show decreasing approximation error with increasing particle count.

## 3. Repository structure

```text
HMM-continuous-time-particle-filtering/
├── papers/                        # Reference articles
├── report/                        # LaTeX report (main.tex, main.pdf)
├── scripts/
│   ├── models/
│   │   ├── linear_gaussian.py      # Linear Gaussian benchmark
│   │   ├── financial_diffusion.py  # CIR trajectory generation
│   │   └── cir_model.py           # CIR state-space model for particles
│   ├── filters/
│   │   └── bootstrap.py           # Reusable Bootstrap Particle Filter
│   ├── experiments/
│   │   ├── cir_data.py            # Generate/load CSV datasets
│   │   ├── cir_filtering.py       # Apply Bootstrap PF to one CIR dataset
│   │   ├── cir_plotting.py        # Latent state, observations, estimate, ESS
│   │   └── run_cir_bootstrap.py   # CLI for a selected saved experiment
│   └── utils/                     # Metrics and plotting helpers
├── tests/
│   ├── test_cir.py
│   ├── test_bootstrap.py
│   ├── test_cir_pipeline.py
│   └── validation/
│       ├── validate_bootstrap.py
│       ├── monte_carlo_validation.py
│       └── monte_carlo_cir.py
├── data/                          # Local generated CSV (ignored by Git)
├── results/                       # Local figures/results (ignored by Git)
├── environment.yml
├── setup_env.sh
└── README.md
```

## 4. Quick-start commands

Run all commands **from the repository root**, with `conda activate hmm`.

### A. Run automated tests

```bash
python -m pytest tests/
```

### B. Reproduce the linear Gaussian Bootstrap validation

```bash
python -m tests.validation.validate_bootstrap
python -m tests.validation.monte_carlo_validation
```

### C. Generate CIR trajectories and noisy observations

```bash
python -m scripts.experiments.cir_data
```

This creates **`data/cir_experiments.csv`**, containing all combinations of the default simulation seeds `(42, 43, 44)` and observation-noise variances `(0.01, 0.1, 0.5)` — **9 experiments**.

Each experiment contains the fine-grid latent CIR trajectory, discrete noisy observations, observation noise, time stamps and model parameters. Rows without an observation have a blank observation field. `experiment_id` identifies a dataset (e.g. `seed_42_R_0.01`).

**Important:** generating the dataset writes/overwrites the target CSV. Filtering an existing dataset does **not** regenerate it.

### D. Generate a larger CSV with custom parameters

The data-generation module currently exposes Python function parameters, **not command-line flags**. To generate a larger dataset, run this from the repository root:

```bash
python - <<'PY'
from scripts.experiments.cir_data import make_dataset

make_dataset(
    seeds=range(100, 110),
    noise_variances=(0.001, 0.01, 0.1, 0.5, 1.0),
    output='data/cir_experiments.csv',
    alpha=0.5,
    beta=0.2,
    sigma=0.05**0.5,
    y0=1.0,
    T=20.0,
    dt=0.01,
    observation_dt=0.2,
)
PY
```

This example produces **50 experiments** (10 seeds × 5 noise variances), with the full fine-grid trajectories in one CSV. A large number of trajectories or a very small `dt` can produce a large file.

To change the model, edit `alpha`, `beta`, `sigma`, `y0`, `T`, `dt` or `observation_dt` in this call. `noise_variances` contains **variances** (not standard deviations). The current generator requires `T/dt` and `observation_dt/dt` to be integers, and `T` to be a multiple of `observation_dt`.

The latent trajectory is identical for the same simulation seed when only the observation-noise variance changes. The observation-noise draws use a separate random stream.

### E. Run and visualize the Bootstrap Filter on one saved trajectory

```bash
python -m scripts.experiments.run_cir_bootstrap \
  --experiment-id seed_42_R_0.01 \
  --N 1000 \
  --filter-seed 123
```

The command reads the existing CSV, runs the filter and displays/saves a plot with the true CIR trajectory, noisy observations, filtered mean and ESS. The plot is saved under `results/`.

Choose any existing `experiment_id` in the CSV. Change `--N` to vary the particle count and `--filter-seed` to control the filter's randomness. To save without opening a plot window, add `--no-show`.

### F. Repeat filtering on the **same** trajectory

For a quick set of reruns with successive filter seeds:

```bash
python -m scripts.experiments.run_cir_bootstrap \
  --experiment-id seed_42_R_0.01 \
  --N 1000 \
  --filter-seed 123 \
  --repetitions 10 \
  --no-show
```

For the dedicated Monte Carlo validation, which prints individual results and RMSE mean/standard deviation:

```bash
python -m tests.validation.monte_carlo_cir \
  --experiment-id seed_42_R_0.01 \
  --N 1000 \
  --repetitions 10
```

These reruns **reuse the same saved observations**; only the filtering random seed changes. To evaluate variability from the data-generating process as well, repeat the analysis across several simulation seeds.

### G. Inspect the saved dataset from Python

```python
from scripts.experiments.cir_data import load_experiment
from scripts.experiments.cir_plotting import plot_experiment

frame = load_experiment('seed_42_R_0.01')
plot_experiment(frame)  # true latent trajectory and noisy observations
```

## 5. Mathematical model and evaluation

The simulated financial diffusion is the Cox–Ingersoll–Ross (CIR) model:

$$
dY_t = (\alpha - \beta Y_t)\,dt + \sigma\sqrt{Y_t}\,dW_t
$$

We observe it only at discrete times, with additive Gaussian noise:

$$
X_k = Y_{t_k} + \varepsilon_k,
\qquad \varepsilon_k \sim \mathcal{N}(0,R)
$$

The default initial state is known and fixed at `y0=1`. The implementation simulates the CIR transition exactly at each grid step (rather than using Euler–Maruyama). The Feller condition for strict positivity when starting from a positive state is `2*alpha >= sigma**2`; fixing `y0=1` alone is not that condition.

For each filtering run, we record the root mean squared error (RMSE) of the filtered estimates against the latent states at observation times, the effective sample size (ESS), and runtime. A larger ESS does not necessarily imply a smaller RMSE.

**Reproducibility:** the simulation seed determines the generated dataset; the filter seed controls Monte Carlo randomness inside the filter. Keep both when reporting results. Compare filters on identical observations and report variability over repeated runs.

## 6. Next steps

1. **Implement the guided continuous-time particle filter** from Paper 1 (Doob's h-transform / observation-guided proposal), including the required importance-weight correction.
2. **Validate the new filter** with targeted tests and controlled examples.
3. **Compare Bootstrap vs guided filtering** on identical saved CIR datasets. Vary observation-noise variance `R`, particle count `N` and random seeds; report RMSE, ESS, runtime, and variability (e.g. 10 independent runs). Use plots to explain the results.
4. **Extend the experiments** to additional financial models or real data from Paper 2 if time permits, clearly separating simulated-data evaluation from real-data analysis.

## 7. Report and references

The research report is in [`report/main.pdf`](report/main.pdf), with editable LaTeX source in [`report/main.tex`](report/main.tex).

- [Paper 1 — Continuous-time filtering](https://arxiv.org/abs/2206.03369)
- [Paper 2 — Elerian, Chib & Shephard (2001), *Likelihood Inference for Discretely Observed Nonlinear Diffusions*](https://ora.ox.ac.uk/objects/uuid:32366322-5b0e-4f38-b18b-89c11fd44265)
- [Nicolas Chopin's `particles` library](https://github.com/nchopin/particles)
