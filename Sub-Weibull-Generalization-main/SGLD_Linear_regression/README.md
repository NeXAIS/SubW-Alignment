# SGLD Linear Regression Experiments

This directory contains a synthetic linear regression experiment for studying
generalization behavior under stochastic gradient Langevin dynamics (SGLD).

The experiment generates heavy-tailed responses through a monotone power
transformation, runs SGLD on the squared-loss linear regression objective, and
measures the absolute generalization gap between training and test risks.

## Experiment Setup

The data-generating process is

```text
X_i ~ Uniform([0, 1]^2)
Y_tilde_i | X_i ~ N(X_i^T beta_0, 1)
Y_i = sign(Y_tilde_i) * |Y_tilde_i|^lambda
```

where

```text
beta_0 = [1, -1]
lambda in {1, 2, ..., 10}
theta = 1 / lambda
eta_t = 1 / t^theta
```

The parameter `lambda` controls the tail behavior of the observed response
variable. Larger `lambda` values produce heavier-tailed responses. The step-size
decay exponent is coupled to the tail parameter through `theta = 1/lambda`.

The SGLD update is

```text
W_{t+1} = W_t - eta_t * g(W_t, B_t) + epsilon_t
epsilon_t ~ N(0, I_d)
```

where `g(W_t, B_t)` is the mini-batch gradient of the empirical squared loss.

## Files

```text
Linear_regression_main.py
  Runs the full simulation. It sweeps over sample sizes n and lambda values,
  repeats each setting multiple times, records generalization gaps, and saves
  all outputs to saved_results/<timestamp>/.

plot_from_saved.py
  Loads saved pickle files from a previous run and recreates publication-style
  plots. It can use either a specified run directory or the latest directory
  under saved_results/.
```

## Requirements

The experiment uses only standard scientific Python packages:

```bash
pip install numpy matplotlib
```

The code uses Python's standard library for multiprocessing and pickle-based
serialization.

## Running the Simulation

From this directory, run:

```bash
python Linear_regression_main.py
```

Default settings:

```text
lambda_values = 1, 2, ..., 10
n_values = 40 values from 50 to 3000
beta_0 = [1, -1]
K = 100
batch_size = 1
n_test = 10000
n_repeats = 30
seed = 2026
parallel_over_lambda = True
```

The total number of SGLD iterations for each sample size is

```text
T = K * n
```

The script saves results to:

```text
saved_results/<timestamp>/
```

When `parallel_over_lambda = True`, each lambda value is written into its own
subdirectory:

```text
saved_results/<timestamp>/
  config.pkl
  lambda_1/
    config.pkl
    results.pkl
    summary.txt
    gen_gap_vs_iteration.pkl
    gen_gap_vs_iteration_detailed.pkl
  lambda_2/
  ...
  lambda_10/
```

## Saved Metrics

For each `(n, lambda)` setting, the script stores:

```text
gen_gap_mean
gen_gap_std
train_risk_mean
test_risk_mean
param_error_mean
all_gen_gaps
all_train_risks
all_test_risks
```

The generalization gap is computed as

```text
|test_risk - train_risk|
```

where both risks are mean squared errors evaluated at the final SGLD iterate.

The script also records generalization-gap trajectories along the SGLD path for
representative sample sizes, so the plotting script can visualize how the gap
changes with iteration number.

## Plotting Saved Results

To plot the latest saved run:

```bash
python plot_from_saved.py
```

To plot a specific run directory:

```bash
python plot_from_saved.py --run_dir saved_results/20260307_124115
```

To show figures without saving them:

```bash
python plot_from_saved.py --no-save
```

The plotting script creates:

```text
paper_gen_gap_vs_iteration.pdf
paper_gen_vs_inv_sqrt_n_and_theta.pdf
paper_gen_gap_vs_iteration_caption.txt
paper_gen_vs_inv_sqrt_n_and_theta_caption.txt
```

The figures include:

- Generalization gap versus SGLD iteration.
- Generalization gap versus `1/sqrt(n)`.
- Generalization gap versus the curve parameter, interpreted as `lambda` or
  `theta` depending on the saved result format.

## Notes for GitHub

- `saved_results/` can become large and should normally be excluded from version
  control.
- The simulation is deterministic for a fixed seed, but multiprocessing can make
  runtime and completion order vary across machines.
- The code intentionally stores pickle files to preserve full arrays for later
  plotting. If sharing results publicly, consider exporting summary CSV files as
  well.
