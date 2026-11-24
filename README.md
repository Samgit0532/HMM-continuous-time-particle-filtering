# Particle filtering for the CIR diffusion: Bootstrap and neural Doob guidance

A reproducible numerical study of observation-guided particle filtering for discretely observed Cox–Ingersoll–Ross (CIR) diffusions. We compare the Bootstrap Particle Filter with two neural guided proposals (Lamperti and lognormal), validate the learned guidance against a numerical reference, and investigate the roles of observation noise, particle count, and dimension.

**Project notebook:** [`notebooks/01_CIR_Doob_Filtering.ipynb`](notebooks/01_CIR_Doob_Filtering.ipynb) introduces the model, methods, experiments, and their interpretation. This README describes the implementation, tests, and commands for reproducing the results.

> **Scope.** This is a numerical reproduction and extension of established methods, not a new filtering theorem. The multidimensional experiment uses independent CIR coordinates and independent observations; it measures the difficulty of *joint* particle filtering, not filtering a coupled diffusion.

## 1. Research question and model

We study how the usefulness of observation-guided proposals changes when Gaussian observations become more informative, the number of particles changes, and the state dimension increases.

For one CIR coordinate,

\[
 dY_t=(\alpha-\beta Y_t)\,dt+\sigma\sqrt{Y_t}\,dW_t,
 \qquad X_k=Y_{t_k}+\varepsilon_k,\quad \varepsilon_k\sim\mathcal N(0,R).
\]

Our experiments typically use `alpha=0.5`, `beta=0.2`, `sigma=sqrt(0.05)`, `y0=1`, and observation spacing `0.2`. **R is a variance, not a standard deviation.** The CIR transition is available through a noncentral chi-squared law and is used for exact transition sampling and importance corrections.

The Bootstrap filter proposes particles from the CIR transition, without conditioning the proposal on the next observation. For informative observations (small `R`) and especially in higher dimension, the importance weights can concentrate on relatively few particles.

For a future observation `x` and remaining time `tau`, the continuous-time Doob construction uses

\[
 h(\tau,y;x)=\int g_R(x\mid z)p^{\mathrm{CIR}}_\tau(z\mid y)\,dz,
 \qquad b^h=b+\sigma^2 y\,\partial_y\log h.
\]

Numerical evaluation of this control can be expensive when repeated for many particles and time steps. Our neural approximation learns a control function for **fixed CIR parameters, observation spacing, and a fixed value of R**, with inputs depending on the state, remaining time, and observation. **Separate checkpoints are trained for each R**. We use two networks and a terminal-loss formulation; the learned control is independently compared with numerical Doob guidance. Two proposal discretizations are evaluated: Lamperti and lognormal. Their importance weights include proposal-to-target density corrections.

In dimension `d`, we use independent CIR coordinates. Because the model and observation likelihood factorize, the one-dimensional guidance can be applied coordinate-wise, while particles are **resampled as whole vectors with joint weights**. The factorization also provides independent one-dimensional grid-filtering references for the coordinates.

## 2. Main results and interpretation

The principal large experiment contains **9,000 filtering runs**: `d = 1, 2, 3, 5, 10`, `R = 0.01, 0.015625, 0.0625, 0.25, 1`, `N = 50, 100, 250, 500`, three data seeds, ten filter seeds, and three methods. Run-level data and aggregated tables are available in [`examples/summaries/cir_multidim_final/`](examples/summaries/cir_multidim_final/).

At `R=0.01`, `N=500`, mean Monte Carlo RMSE (against the numerical filtering-mean reference) was:

| Dimension | Bootstrap | CDT Lamperti | CDT lognormal |
|---:|---:|---:|---:|
| 1 | 0.004813 | 0.004315 | 0.004297 |
| 2 | 0.009717 | 0.004980 | 0.005175 |
| 3 | 0.012299 | 0.005422 | 0.005517 |
| 5 | 0.023447 | 0.007077 | 0.007229 |
| 10 | 0.066984 | 0.011455 | 0.011501 |

The gap grows substantially with dimension in this low-noise regime. At `d=10, N=500`, Lamperti reduces mean Monte Carlo RMSE by about **83%** relative to Bootstrap at equal particle count. At `R=1`, the corresponding reduction is much smaller (about **5%**). These are empirical comparisons for the specified independent-coordinate model, not universal performance guarantees.

**ESS is not filtering accuracy.** We separately report normalized ESS, RMSE against the latent trajectory, RMSE against the numerical filtering mean, variance of estimated log-likelihood, and runtime. The neural guided filters have substantial computational overhead; better accuracy per particle does **not** establish better accuracy per second. Runtime comparisons are implementation- and hardware-dependent.

## 3. Installation and first run

Requirements: Conda (or Miniforge), Git, and a Python/Jupyter-capable environment. Run commands from the repository root.

```bash
./setup_env.sh
conda activate hmm
python -m pytest tests/ -q
jupyter notebook notebooks/01_CIR_Doob_Filtering.ipynb
```

`environment.yml` is the dependency specification. The notebook reads data, pretrained networks, and experimental summaries from `examples/`.

If `ModuleNotFoundError: No module named 'scripts'` occurs, start Jupyter from the repository root and ensure the notebook's initial setup cell adds that root to `sys.path` before importing `scripts`.

## 4. Repository map

| Path | Responsibility |
|---|---|
| `scripts/models/financial_diffusion.py` | CIR trajectory simulation and financial diffusion utilities |
| `scripts/models/cir_model.py` | CIR state-space model and observation model used by particle filters |
| `scripts/models/linear_gaussian.py` | Linear-Gaussian benchmark for checking Bootstrap against Kalman filtering |
| `scripts/filters/bootstrap.py` | Bootstrap particle-filter implementation |
| `scripts/filters/guided.py` | One-dimensional observation-guided proposals and importance corrections |
| `scripts/filters/cir_multidim.py` | Joint particle filtering for independent CIR coordinates |
| `scripts/guidance/base.py` | Guidance interface |
| `scripts/guidance/cir_numerical.py` | Original numerical Doob guidance |
| `scripts/guidance/cir_numerical_fast.py` | Accelerated numerical Doob guidance |
| `scripts/guidance/cir_neural.py` | Neural models and control representation |
| `scripts/guidance/cir_neural_adapter.py` | Adapter from saved neural weights to filtering proposals |
| `scripts/training/cir_training_data.py` | Structured training batches and observation sampling |
| `scripts/training/cdt_loss.py` | Terminal-loss training objective |
| `scripts/training/train_cir_cdt.py` | Single neural training run |
| `scripts/evaluation/control_metrics.py` | Independent numerical control validation |
| `scripts/evaluation/filter_metrics.py` | Filtering comparison metrics |
| `scripts/evaluation/cir_grid_reference.py` | Deterministic one-dimensional CIR filtering reference |
| `scripts/evaluation/monte_carlo_reference_metrics.py` | Errors relative to reference filtering means |
| `scripts/evaluation/model_loading.py` | Load saved neural checkpoints |
| `scripts/experiments/` | Command-line experiments, campaigns, and aggregation |
| `tests/` | Unit, numerical, integration, and regression checks |
| `notebooks/` | Narrative research notebook; not the source of expensive computations |
| `examples/` | Small, Git-trackable demonstration data, checkpoints, and summaries |
| `data/` | Locally generated raw datasets (ignored by Git) |
| `results/` | Locally generated experimental outputs (ignored by Git) |
| `report/`, `papers/` | Report and scientific references |

## 5. What the tests check

Run the entire suite:

```bash
python -m pytest tests/ -v
```

Passing tests is evidence of implementation consistency, not a proof of mathematical correctness.

| Test file(s) | Main check |
|---|---|
| `test_bootstrap.py`, `test_cir.py`, `test_cir_pipeline.py` | Basic filtering, CIR transition/model behavior, and CIR data-to-filter integration |
| `test_cdt_loss.py`, `test_structured_cdt.py`, `test_extreme_batches.py` | Training objective, structured batches, and extreme-observation sampling |
| `test_neural_adapter.py`, `test_evaluation_refactor.py` | Loading/using learned controls and evaluation interfaces |
| `test_cir_numerical_guidance.py`, `test_cir_numerical_fast.py`, `test_numerical_backend.py`, `test_numerical_pipeline_config.py` | Numerical guidance implementations, backends, and configuration |
| `test_guided_loglik.py`, `test_guided_importance_audit.py` | Guided importance weights and likelihood-related calculations |
| `test_cir_monte_carlo.py`, `test_cir_multi_trajectory.py`, `test_multi_r_aggregation.py` | Monte Carlo orchestration and aggregation across data/R |
| `test_cir_grid_reference.py`, `test_grid_mass_diagnostic.py`, `test_grid_predictive_mass.py` | Grid filtering, transition-mass diagnostics, and predictive-mass checks |
| `test_monte_carlo_reference_metrics.py`, `test_mc_multidataset_aggregation.py` | Reference-mean error metrics and multi-dataset aggregation |
| `test_cir_multidim.py`, `test_cir_multidim_campaign.py`, `test_cir_multidim_nonregression.py` | Joint filtering, multidimensional campaign logic, and 1D guided-filter non-regression |

The scripts in `tests/validation/` provide additional numerical comparisons, including a linear-Gaussian check against Kalman filtering. These scripts can be run separately from pytest.

## 6. Running the experiments

The repository includes five pretrained network pairs in `examples/checkpoints/`, one for each observation variance. Experiments comparing different neural training seeds use 15 independently trained models stored under `results/cdt_multi_r_2000/models/`. These models can be generated with the multi-R training command below. Some single-trajectory scripts read `data/cir_experiments.csv` by default; the data-generation command creates that file.

All commands below assume `conda activate hmm` and the repository root as working directory. Training and full Monte Carlo campaigns can require substantial computation. They generate new files under `results/`; they are not required for reading the notebook. To inspect a script's current options, use `python -m <module> --help` where the script provides a CLI.

### 6.1 Generate CIR data

```bash
python -m scripts.experiments.cir_data
```

Default generation creates `data/cir_experiments.csv` with seeds 42–44 and observation variances 0.01, 0.1, and 0.5. This default dataset **does not contain every R used in later campaigns**. For a custom dataset, call `make_dataset` from Python or use the multi-R filtering script, which creates its own multi-R data file. For each experiment, check that the requested experiment ID is present in the selected data file.

### 6.2 Run the Bootstrap filter

```bash
# Prepare the default input dataset for this command:
mkdir -p data
cp examples/data/cir_experiments.csv data/cir_experiments.csv

python -m scripts.experiments.run_cir_bootstrap \
  --experiment-id seed_42_R_0.01 --N 500 --filter-seed 123 --no-show
```

This loads a saved dataset and computes state estimates and particle diagnostics. Use `--repetitions 10` to repeat the filter with different random seeds on the same observations. A different **data seed** creates a different latent/observation realization; a different **filter seed** only changes particle-filter randomness.

### 6.3 Train a single CDT model (optional; moderate cost)

```bash
python -m scripts.training.train_cir_cdt \
  --R 0.01 --steps 2000 --seed 42 \
  --batch-size 1000 --n-observations 10 \
  --extreme-fraction 0.3 \
  --output results/cdt_example
```

A checkpoint includes `config.json`, `n0.weights.h5`, and `n.weights.h5` (plus training metrics). It is specific to its training parameters, including `R`, CIR coefficients, and observation horizon. The two neural networks are trained together from a terminal-loss objective; they are **not** trained on numerical Doob-control labels. Numerical guidance is used as an independent validation reference.

### 6.4 Reproduce the multi-R training and control validation (expensive)

```bash
python -m scripts.experiments.run_multi_r_training
```

The script's configuration covers five `R` values, three independent training seeds (42, 43, 44), 2,000 steps per training, and extreme-observation fraction 0.3. It stores results under `results/cdt_multi_r_2000/`, including the **15 complete trained checkpoint pairs**. It checks compatible saved checkpoints for reuse; it does not automatically continue training weights from the preceding seed. This campaign is separate from the filter-seed Monte Carlo experiments.

`scripts.experiments.cdt_pipeline` provides additional sweeps over extreme-observation fractions and validation settings through its `CONFIG` dictionary.

### 6.5 Run neural guided filtering on one trajectory

```bash
# Uses data/cir_experiments.csv prepared in section 6.2.
python -m scripts.experiments.run_cir_neural \
  --checkpoint examples/checkpoints/R_0.01_seed_42 \
  --experiment-id seed_42_R_0.01 --N 100 \
  --filter-seed 1000 --substeps 20 --method both
```

This compares Lamperti and lognormal proposals using an already trained checkpoint. No training is performed. `run_cir_guided.py` additionally implements constant and proxy guidance for comparison.

### 6.6 Numerical Doob guidance and its cost

```bash
python -m scripts.experiments.cir_monte_carlo \
  --checkpoint examples/checkpoints/R_0.01_seed_42 \
  --data-file examples/data/cir_experiments.csv \
  --experiment-id seed_42_R_0.01 \
  --N 10 --substeps 2 --filter-seeds 1000 1001 \
  --numerical-methods lamperti --numerical-backend fast \
  --output-dir results/numerical_demo
```

The numerical backends are `original` and `fast`. Numerical Doob guidance is useful as a methodological comparison but can be dramatically slower than the neural proposals. Its computational cost makes it most practical for targeted comparisons. This command is deliberately tiny; increasing `N` and substeps can be expensive.

### 6.7 Main one-dimensional multi-R filtering campaign

```bash
python -m scripts.experiments.run_multi_r_filtering --smoke
```

The smoke mode verifies that the five-R pipeline runs. This command uses the checkpoints generated by section 6.4 in `results/cdt_multi_r_2000/models/` and generates its multi-R data. The complete default campaign is:

```bash
python -m scripts.experiments.run_multi_r_filtering
```

It uses existing `results/cdt_multi_r_2000/models/` checkpoints, three data seeds, three training seeds, and repeated filter seeds. The script avoids repeating Bootstrap unnecessarily across neural training seeds. Its outputs include raw per-job results, dataset/network summaries, and aggregate comparisons. Saved campaign summaries are also provided in `examples/summaries/multi_r_filter_intermediate/`.

### 6.8 Deterministic grid filtering reference

```bash
python -m scripts.experiments.run_cir_grid_reference \
  --data-file examples/data/cir_experiments.csv \
  --experiment-id seed_42_R_0.01 \
  --upper 12 --grids 251 501 1001 \
  --output-dir results/grid_reference_demo
```

This computes the filtering mean using one-dimensional numerical quadrature and the CIR transition density. It is **not** the expensive numerical Doob-guided particle filter. It outputs reference means and grid convergence diagnostics. The largest *columnwise* transition-mass error can be driven by grid-boundary states; also inspect predictive mass loss and stability when changing the upper bound. Grid convergence alone does not guarantee correctness if the diagnostic is calculated after normalization.

For a boundary-mass diagnostic (the transition kernel itself does not require an observation CSV):

```bash
python -m scripts.experiments.diagnose_cir_grid_mass
```

### 6.9 Monte Carlo error relative to the filtering reference

```bash
python -m scripts.experiments.run_cir_mc_reference \
  --data-file examples/data/cir_experiments.csv \
  --experiment-id seed_42_R_0.01 \
  --checkpoint examples/checkpoints/R_0.01_seed_42 \
  --reference-csv results/grid_reference_demo/reference_means.csv \
  --particle-counts 50 100 --filter-seeds 1000 1001 \
  --substeps 20 --output-dir results/mc_reference_demo
```

This distinguishes **state RMSE** against the simulated latent trajectory from **Monte Carlo RMSE** against an approximation of the filtering mean. The latter isolates numerical filtering error more directly, conditional on the quality of the grid reference.

For several datasets (ensure the data file contains the requested `R` and data seeds):

```bash
python -m scripts.experiments.run_cir_mc_multidataset \
  --R 0.01 --data-seeds 42 43 44 \
  --data-file examples/data/cir_experiments.csv \
  --checkpoint examples/checkpoints/R_0.01_seed_42 \
  --particle-counts 50 100 250 500 \
  --filter-seeds 1000 1001 1002 \
  --output-dir results/mc_reference_multidataset_demo
```

### 6.10 Training-seed robustness and likelihood audit

These analyses use the outputs of the training and filtering campaigns described above.

```bash
python -m scripts.experiments.run_training_seed_robustness \
  --output-dir results/training_seed_robustness
```

This requires the 15-model collection produced by section 6.4 and the reference results generated by the corresponding filtering experiments. This compares checkpoints from independently trained networks (seeds 42, 43, 44) on matched datasets and filtering seeds. It may run additional neural filtering if results are missing.

```bash
python -m scripts.experiments.audit_likelihood_consistency \
  --results-root results --output-dir results/likelihood_audit
```

The audit reads the complete experiment outputs under `results/`. Its published summary tables are available in `examples/summaries/likelihood_audit/`. The likelihood audit compares particle-based estimates with grid reference values. The logarithm of an average likelihood estimate is not the same as the average log-likelihood; the audit accounts for this distinction. A small number of filter seeds gives noisy likelihood comparisons.

### 6.11 Multidimensional CIR filtering (main experiment)

Integration checks and a short multidimensional campaign (requires checkpoints in `results/cdt_multi_r_2000/models/`):

```bash
python -m pytest tests/test_cir_multidim.py \
  tests/test_cir_multidim_campaign.py \
  tests/test_cir_multidim_nonregression.py -q
python -m scripts.experiments.run_cir_multidim_campaign --smoke
```

Intermediate design:

```bash
python -m scripts.experiments.run_cir_multidim_campaign --intermediate
```

**Complete design (9,000 filter runs):**

```bash
python -m scripts.experiments.run_cir_multidim_campaign \
  --full --output-dir results/cir_multidim_final
```

The `--full` mode uses `d=1,2,3,5,10`, five `R` values, `N=50,100,250,500`, data seeds 42–44, and filter seeds 1000–1009. The network training seed is 42, with a separate checkpoint for each `R`. The campaign runner loads its checkpoints from `results/cdt_multi_r_2000/models/`; this directory is populated by the multi-R training script in section 6.4.

The runner saves one JSON record per job under `jobs/`, references under `references/`, and finally `all_runs.csv`, `summary.csv`, and `config.json`. It resumes individual completed jobs if their JSON files remain. **Deleting `jobs/` removes that resumability**, even when the aggregate CSVs have been retained.

To customize all five experimental axes:

```bash
python -m scripts.experiments.run_cir_multidim_campaign \
  --custom --dimensions 1 2 5 --R-values 0.01 0.0625 \
  --particle-counts 100 --data-seeds 42 \
  --filter-seeds 1000 1001 \
  --output-dir results/cir_multidim_custom
```

The notebook uses `examples/summaries/cir_multidim_final/summary.csv` and `all_runs.csv` to reproduce figures and compare aggregations.

## 7. Understanding the output metrics

| Metric | Meaning | Important limitation |
|---|---|---|
| `mean_state_rmse` | Error against simulated latent states | Includes uncertainty from imperfect observations |
| `mean_mc_rmse` | Error against numerical filtering-mean reference | Depends on reference quality and grid conventions |
| `mean_normalized_ess` | Average effective sample size divided by `N` | Not a direct measure of filtering-mean accuracy |
| `variance_log_likelihood` | Variability of estimated log-likelihood across runs | Must distinguish conditional variance at fixed data from pooled variance across different datasets |
| `mean_runtime_s` | Measured per-filter runtime | Hardware, library, and implementation dependent; neural overhead is significant |

When comparing filters, keep the **same observations**, the same `N`, and paired filtering seeds where appropriate. Do not interpret 30 filtering runs (three datasets times ten filter seeds) as 30 independent datasets. For uncertainty over the data-generating process, aggregate first by dataset and then across datasets.

## 8. Data, pretrained models, and outputs

The project separates versioned inputs for reproducing the notebook from files generated by experiment runs.

| Directory | Contents |
|---|---|
| `examples/data/` | CIR data used in notebook demonstrations |
| `examples/checkpoints/` | Five pretrained neural network pairs (training seed 42, one per `R`), their configurations, and training metrics |
| `examples/summaries/` | Aggregated results and selected run-level tables used in figures |
| `examples/manifest.json` | File inventory and provenance of the provided examples |
| `data/` | Datasets generated by local simulation commands |
| `results/` | Training checkpoints, grid references, and new experimental outputs |

The five checkpoint pairs in `examples/checkpoints/` allow the notebook to evaluate trained controls without retraining. The complete multi-R training experiment produces 15 model pairs (three training seeds for each of five values of `R`) under `results/cdt_multi_r_2000/models/`.

A filtering campaign typically writes a configuration file, run-level records, and aggregated summaries. For multidimensional runs, the `jobs/` directory also allows an interrupted campaign to resume. The `results/` and `data/` directories are excluded from version control except for `.gitkeep` placeholders; the notebook inputs in `examples/` are versioned.

## 9. Reproducibility notes

Experiments distinguish three sources of randomness: **data seeds** generate independent latent paths and observations; **training seeds** initialize and train independent neural networks; and **filter seeds** repeat particle filtering on fixed observations. When comparing methods, use the same dataset and particle count, and aggregate repeated filter runs by dataset before drawing conclusions across datasets.

The saved summaries reproduce the reported figures. Running the complete experiments additionally requires the specified input datasets, pretrained networks or a training run, and computational resources. All CLI scripts can be inspected using `python -m scripts.experiments.<module> --help` when supported.

## 10. Limitations

This study demonstrates substantial per-particle statistical benefits of neural Doob guidance for informative observations in the factorized multidimensional CIR experiment. It does **not** establish computational superiority at fixed wall-clock time, nor guarantee the same behavior for correlated or coupled state-space models. Grid-based reference filtering is numerical, and likelihood estimators require careful conventions and adequate Monte Carlo replication. A coupled diffusion with a genuinely multivariate guidance function would require a separate investigation.

**References:** see the articles stored in `papers/`, especially Chopin, Fulop, Heng and Thiery, *Computational Doob's h-transforms for Online Filtering of Discretely Observed Diffusions* (arXiv:2206.03369), and Elerian, Chib and Shephard (2001), *Likelihood Inference for Discretely Observed Nonlinear Diffusions*.