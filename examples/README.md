# Notebook assets — Phase B

These are **copies** of selected files from HMM(8).zip. Nothing in the original project was deleted or modified.

## Install
Extract this ZIP at the root of your HMM repository. It creates `examples/` only.

## Contents
- `examples/checkpoints/`: five pre-trained neural CDT models (training seed 42), one per R, each with both weight files, config, and training metrics.
- `examples/data/cir_experiments.csv`: original 1D experimental dataset for notebook examples.
- `examples/summaries/`: saved campaign summaries and run-level tables for reproducible plotting; the 9000 individual job JSONs are deliberately omitted.
- `examples/manifest.json`: source paths, sizes, and SHA-256 hashes.

## Scientific scope
These assets support fast notebook demonstrations and **plots of previously computed results**. They do not include all training seeds, all multidimensional reference arrays, or all 9000 job JSONs. Keep the full `results/` tree archived separately for audit and reruns.

The multidimensional summary uses 30 filter runs per configuration, but only 3 independent data seeds. Do not treat all 30 as independent simulated datasets.

## Next step
Build the notebook from scratch using existing `scripts/` modules; use these examples for expensive training/filtering results. Validate imports and checkpoints in the actual project environment before publishing.

## Git
Before adding checkpoints to Git, inspect repository policy and file sizes. You may commit only the CSV summaries and store checkpoint weights in Git LFS or a release artifact if desired.
