# Sub-Weibull Generalization Bounds

This directory contains code for computing and comparing information-theoretic
generalization bounds under a Sub-Weibull/heavy-tailed setting.

## File

- `sub_weibull_generalization_bounds.py`: computes LaTeX-ready table rows for a
  Weibull-tailed example with survival function
  `P(Z > t) = exp(-t^theta)`.

## What the Script Does

The script compares four quantities for several values of `epsilon`:

- `MI`: the mutual information bound, reported as infinite in this example.
- `CM`: a chaining mutual information bound computed using a Dudley-type
  covering integral.
- `R'enyi CMI`: a Renyi conditional mutual information chaining bound.
- `E[X_W]`: a Monte Carlo estimate of the positive reference value
  `epsilon * E||(Z1, Z2)||_2`.

The default configuration uses:

- `theta = 0.5`
- `D_theta = 1.0`
- `epsilon` values: `1/20, 1/30, 1/40, 1/50, 1/100, 1/200, 1/400`
- `400000` Monte Carlo samples for estimating `E||(Z1, Z2)||_2`

## Requirements

The script only uses the Python standard library:

- `math`
- `random`

No external packages are required.

## Usage

Run from this directory:

```bash
python sub_weibull_generalization_bounds.py
```

The output is printed to the terminal as LaTeX-style table rows, followed by
diagnostic values for the computed constants.

## Notes

The constants and formulas follow the derivation used in the accompanying
generalization-bound experiment. If different theorem constants are used, update
the corresponding parameters in the script, especially `D_theta` and `C2theta`.
