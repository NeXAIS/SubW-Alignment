# Tail-Aware Information-Theoretic Bounds for LLM Alignment under Heavy-Tailed Rewards

This repository contains the code for the paper **Tail-Aware
Information-Theoretic Bounds for LLM Alignment under Heavy-Tailed Rewards**.
Each subdirectory has its own README with detailed instructions; this top-level
README only provides a short map of the codebase.

## Directory Overview

### `Generalization Bounds`

Code for computing and illustrating sub-Weibull-style generalization bounds.
The main script focuses on how tail parameters and sample size affect the
resulting theoretical bound.

### `LLMs_safety_alignment_with_heavy_tailed_reward`

LLM safety-alignment experiments with GRPO under heavy-tailed proxy reward
transformations. The code trains from an SFT policy, uses a proxy reward model
for training, evaluates with a gold reward model, and records Renyi divergence
and reward statistics for different reward-power exponents.

### `LLMs_safety_alignment_with_Weibull_reward`

LLM safety-alignment experiments where the GRPO training reward is the
calibrated proxy reward plus centered Weibull noise. The experiments sweep
Renyi alpha values and Weibull shape parameters while logging proxy reward,
gold reward, and Renyi-divergence metrics.

### `LLMs_safety_alignment_with_Token_Space_Attacks_task2`

Token-space reward-model attack experiments. The code trains a LoRA policy
attacker with GRPO so that generated completion token IDs receive high scores
from a target reward model. Both KL-style and Renyi-style divergence penalties
are supported.

### `SGLD_Linear_regression`

Synthetic linear-regression experiments with stochastic gradient Langevin
dynamics. The code generates heavy-tailed responses via a power transformation,
runs SGLD, measures the absolute generalization gap, and plots saved results.

## Notes

- Large datasets, model weights, checkpoints, logs, and generated result files
  should generally not be committed to GitHub.
- See each subdirectory README for dependencies, expected local paths, command
  examples, and output formats.
