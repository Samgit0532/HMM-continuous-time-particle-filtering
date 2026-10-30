# Continuous-Time Particle Filtering

This project compares a continuous-time particle filtering method based on Doob's h-transform with the standard Bootstrap Particle Filter, applied to nonlinear financial diffusion models.

The objective is to study how observation noise affects filtering accuracy and computational efficiency.

The two reference papers are available in `papers/`.

## 1. Installation

Requirements: Git and Conda (Miniconda, Anaconda or Miniforge).

Clone the repository:

```bash
git clone https://github.com/Samgit0532/HMM-continuous-time-particle-filtering.git
cd HMM-continuous-time-particle-filtering
```

Create the Conda environment and register the Jupyter kernel:

```bash
./setup_env.sh
```

Activate the environment:

```bash
conda activate hmm
```

Select **Python (HMM)** as the notebook kernel.

The environment includes the scientific Python libraries, PyTorch and Nicolas Chopin's `particles` package.


## 2. Project Progress

| Component | Description | Responsible | Status |
|---|---|---|---|
| Environment setup | Set up the shared Conda environment `hmm`, install scientific Python dependencies and the `particles` library, and register the Jupyter kernel. | Samuel | Completed |
| Bootstrap Particle Filter | Implement the bootstrap algorithm using Nicolas Chopin's `particles` library, including resampling, propagation and importance weighting. Provide a reusable interface returning filtered estimates, ESS and computational runtime. | Samuel | Completed |
| Bootstrap validation | Implement a linear Gaussian state-space model and simulate noisy observations. Validate the Bootstrap Particle Filter against the exact Kalman filter. Perform 10 independent Monte Carlo runs for N = 100, 500, 1000 and 5000 particles, confirming decreasing approximation error. | Samuel | Completed |
| Advanced filtering method | Study Paper 1, understand Doob's h-transform and implement the continuous-time observation-guided particle filter. | Tobias, Andrea | To do |
| Financial diffusion model | Study Paper 2, implement the nonlinear financial diffusion, simulate latent trajectories and generate discrete observations with Gaussian noise. | Joris, Samuel | To do |
| Numerical comparison | Apply both filters to the same financial diffusion model. Compare filtering accuracy, ESS, computational cost and Monte Carlo variability across different observation noise variances. | All | To do |

### Bootstrap Validation Results

The Bootstrap Particle Filter was validated on a stationary linear Gaussian state-space model using the exact Kalman filter as a reference.

The same simulated dataset of 100 observations was used across all experiments. For each particle count, 10 independent filtering runs were performed.

| Particles (N) | Mean RMSE vs Kalman | Standard deviation | Mean ESS/N |
|---:|---:|---:|---:|
| 100 | 0.04020 | 0.00514 | 0.745 |
| 500 | 0.01914 | 0.00334 | 0.744 |
| 1000 | 0.01467 | 0.00332 | 0.742 |
| 5000 | 0.00620 | 0.00123 | 0.742 |

The approximation error decreases as the number of particles increases, consistently with the expected Monte Carlo convergence rate of O(N^(-1/2)).

The relative Effective Sample Size remains stable at approximately 74%, while the variability of the estimation error decreases.

These results validate the bootstrap implementation on the linear Gaussian benchmark. The nonlinear financial diffusion experiments remain to be conducted.

### Run the Bootstrap Validation

Single-run validation against the Kalman filter:

```bash
python -m scripts.experiments.validate_bootstrap
```

Monte Carlo validation with 10 independent runs per particle count:

```bash
python -m scripts.experiments.monte_carlo_validation
```

Both experiments use simulated data and do not require external datasets.

## 3. Research Report

The theoretical framework, filtering algorithms, financial diffusion model and numerical analysis are presented in the [Research Report](report/main.pdf).

The LaTeX source is available in [`report/main.tex`](report/main.tex) and can be edited using Overleaf.

The report is progressively updated as the methodology and numerical experiments develop.

## 3. Repository Structure

```text
HMM-continuous-time-particle-filtering/
│
├── papers/                         # Reference research papers
│
├── report/
│   ├── main.tex                    # LaTeX source of the research report
│   └── main.pdf                    # Compiled research report
│
├── scripts/
│   ├── __init__.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── linear_gaussian.py      # Gaussian state-space model and data simulation
│   │
│   ├── filters/
│   │   ├── __init__.py
│   │   └── bootstrap.py            # Bootstrap PF using the particles library
│   │
│   ├── experiments/
│   │   ├── __init__.py
│   │   ├── validate_bootstrap.py   # Single-run validation against Kalman
│   │   └── monte_carlo_validation.py # Repeated runs and convergence analysis
│   │
│   └── utils/
│       ├── __init__.py
│       ├── metrics.py              # RMSE and evaluation metrics
│       └── plotting.py             # Filtering and ESS visualizations
│
├── data/
│   ├── raw/                        # Financial datasets
│   └── simulated/                  # Generated diffusion trajectories
│
├── results/                        # Numerical results and figures
│
├── README.md
├── environment.yml                 # Shared Conda environment
├── setup_env.sh                    # Environment and Jupyter kernel setup
└── .gitignore
```

### Planned Extensions

The following modules will be added as the research progresses:

| Module | Purpose |
|---|---|
| `scripts/models/financial_diffusion.py` | Implement the nonlinear diffusion model from Paper 2 and generate noisy observations. |
| `scripts/filters/guided_filter.py` | Implement the continuous-time guided particle filter from Paper 1. |
| `scripts/experiments/compare_filters.py` | Run both filters on identical datasets and compare their numerical performance. |


## References

- [Paper 1 — Continuous-time filtering method](https://arxiv.org/abs/2206.03369)
- [Paper 2 — Elerian, Chib &amp; Shephard (2001)](https://ora.ox.ac.uk/objects/uuid:32366322-5b0e-4f38-b18b-89c11fd44265)
- [Nicolas Chopin&#39;s particles library](https://github.com/nchopin/particles)
