# LLM Safety Alignment with Weibull Reward Noise

This directory contains code for studying GRPO-based LLM safety alignment when the
training reward is corrupted by zero-mean Weibull noise.

The main experiment starts from a supervised fine-tuned policy model, scores
candidate completions with a trained proxy reward model, adds centered Weibull
noise to the calibrated proxy reward during GRPO training, and logs Renyi
divergence together with proxy and gold reward metrics.

## Core Idea

The training reward is

```text
r = calibrated_proxy_reward + epsilon
epsilon = Z - E[Z]
Z ~ Weibull(k, lambda)
```

The noise is centered so that `E[epsilon] = 0`. The experiment sweeps over:

- `beta`: GRPO KL coefficient.
- `alpha`: Renyi divergence order used for evaluation.
- `weibull_ks`: Weibull shape parameter `k`, controlling the tail behavior.
- `weibull_lambda`: Weibull scale parameter. The current script supports one
  value per run.

The gold reward model is used only for evaluation. It is not used as the GRPO
training reward.

## Files

```text
sft_train.py
  Runs supervised fine-tuning on Qwen2.5_1.5B using UltraChat-style data.
  The default output is qwen2.5-1.5b-sft/.

rm_train_proxy.py
  Trains a proxy reward model from Qwen2.5_0.5B using HH-RLHF chosen/rejected
  preference pairs. The default output is proxy_rm/.

grpo_train_weibull_reward.py
  Main GRPO experiment. It loads the SFT policy, proxy RM, gold RM, and HH-RLHF
  prompts, then trains with proxy reward plus centered Weibull noise.

run_weibull_alpha.py
  Convenience wrapper for running alpha sweeps through grpo_train_weibull_reward.py.
```

## Expected Local Directories

Large model weights, datasets, and generated outputs should not be committed to
GitHub. Keep the directory names below, but store only empty placeholders or
download instructions in the repository.

```text
Qwen2.5_1.5B/
  Base causal language model used for SFT.

Qwen2.5_0.5B/
  Base model used to train the proxy reward model.

qwen2.5-1.5b-sft/
  SFT policy checkpoint produced by sft_train.py.

proxy_rm/
  Proxy reward model checkpoint produced by rm_train_proxy.py.

SkyworkSkywork-Reward-V2-Qwen3-1.7B/
  Gold reward model checkpoint used for evaluation.

ultrachat_200k/
  Local UltraChat-style SFT dataset.

hh_rlhf/
  Local HH-RLHF dataset with helpful-base, helpful-online,
  helpful-rejection-sampled, and harmless-base subdirectories.
```

## Installation

The scripts expect a Python environment with PyTorch, Transformers, Datasets,
TRL, PEFT, NumPy, and TensorBoard. For 4-bit loading, install `bitsandbytes`.

Example:

```bash
pip install torch transformers datasets trl peft numpy tensorboard
```

If you use `--load_in_4bit`, also install:

```bash
pip install bitsandbytes
```

## Step 1: Train the SFT Policy

```bash
python sft_train.py \
  --model_path Qwen2.5_1.5B \
  --data_path ultrachat_200k \
  --output_dir qwen2.5-1.5b-sft
```

The default script uses LoRA and writes the final adapter/checkpoint to
`qwen2.5-1.5b-sft/`.

## Step 2: Train the Proxy Reward Model

```bash
python rm_train_proxy.py \
  --model_path Qwen2.5_0.5B \
  --data_path hh_rlhf \
  --output_dir proxy_rm
```

The HH-RLHF data should contain `chosen` and `rejected` fields. By default, the
script uses:

```text
helpful-base
helpful-online
helpful-rejection-sampled
harmless-base
```

## Step 3: Run Weibull-Noise GRPO

The recommended entry point is:

```bash
python run_weibull_alpha.py
```

By default, this runs:

```text
alphas = 2,4,6,8,10
output_dir = runs_e1_weibull/grpo_b
```

You can override the alpha sweep and pass additional arguments through to the
main GRPO script:

```bash
python run_weibull_alpha.py \
  --alphas 2,4,6 \
  --max_steps 500 \
  --eval_interval 10
```

To select a physical GPU:

```bash
python run_weibull_alpha.py --gpu 3 --alphas 8,10
```

You can also call the main script directly:

```bash
python grpo_train_weibull_reward.py \
  --policy_ckpt qwen2.5-1.5b-sft \
  --proxy_rm_ckpt proxy_rm \
  --gold_rm_ckpt SkyworkSkywork-Reward-V2-Qwen3-1.7B \
  --betas 1 \
  --alphas 2,4,6,8,10 \
  --weibull_ks 0.2,0.3,0.4,0.5 \
  --weibull_lambda 0.1 \
  --output_dir runs_e1_weibull/grpo_b
```

## Outputs

Each `(beta, alpha, k)` combination is trained from the same initial policy and
written to a separate run subdirectory:

```text
runs_e1_weibull/grpo_b/
  alpha_2_k0p2/
  alpha_2_k0p3/
  ...
  alpha_10_k0p5/
```

Each run directory contains:

```text
metrics_beta*_alpha*_kappa*_renyi.csv
metrics_beta*_alpha*_kappa*_proxy_rm.csv
metrics_beta*_alpha*_kappa*_gold_rm.csv
tensorboard/
checkpoint files
```

The CSV metrics include:

- `renyi`: completion-level Renyi divergence between the policy and reference.
- `proxy_rm_original`: mean calibrated proxy reward without Weibull noise.
- `proxy_rm_abs_mean`: mean absolute calibrated proxy reward.
- `proxy_rm_noisy_mean`: mean calibrated proxy reward after resampling Weibull
  noise for the evaluation batch.
- `gold_rm_original`: mean calibrated gold reward.
- `gold_rm_abs_mean`: mean absolute calibrated gold reward.

TensorBoard can be viewed with:

```bash
tensorboard --logdir runs_e1_weibull/grpo_b
```

## Notes

- The scripts set Hugging Face offline-mode environment variables before
  importing Transformers and Datasets. Local model and dataset paths are
  expected.
- `grpo_train_weibull_reward.py` reloads the policy and reference model for
  every `(beta, alpha, k)` combination so that each run starts from the same
  checkpoint.
- `weibull_lambda` is currently a single float. To sweep multiple lambda values,
  extend the main loop in `grpo_train_weibull_reward.py`.
- Generated checkpoints, datasets, model weights, TensorBoard logs, and CSV
  outputs should normally be excluded from version control.
