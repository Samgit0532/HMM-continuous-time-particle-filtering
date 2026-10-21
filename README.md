# Continuous-Time Particle Filtering

## Project Goal

The objective is to understand and implement the particle filtering method introduced in **Paper 1**, apply it to a nonlinear diffusion model in finance from **Paper 2**, and compare its performance against a standard **bootstrap particle filter**.

### Main Steps

1. Understand the methodology proposed in Paper 1.
2. Study the financial diffusion model presented in Paper 2.
3. Adapt the model to assume **discrete observations with Gaussian noise**.
4. Implement the proposed method and a bootstrap particle filter as a baseline.
5. Compare their performance for different **observation noise variances**.
6. Evaluate Monte Carlo variability by repeating experiments (e.g., 10 independent runs).

**Main question:** How does the relative performance of the two filtering methods change depending on the observation noise variance?

## Papers

### Paper 1 — Filtering Method

[arXiv:2206.03369](https://arxiv.org/abs/2206.03369)

Introduces the filtering method we need to understand and implement. This is the main methodological reference for the project.

### Paper 2 — Financial Diffusion Model

**Likelihood Inference for Discretely Observed Nonlinear Diffusions**  
Ola Elerian, Siddhartha Chib, Neil Shephard (*Econometrica*).

[Paper link](https://ora.ox.ac.uk/objects/uuid:32366322-5b0e-4f38-b18b-89c11fd44265/download_file?file_format=pdf&safe_filename=elerian-chib-shephard.pdf&type_of_work=Journal+article)

Studies likelihood-based inference for nonlinear diffusion processes observed at discrete times, with applications to financial data.

We will use its diffusion model and potentially its real dataset, modifying the observation model to include Gaussian measurement noise.

## Additional Resource

[Nicolas Chopin's `particles` library](https://github.com/nchopin/particles) — Python package for Sequential Monte Carlo methods, useful as an implementation reference.