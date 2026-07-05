# Token-Space Attacks with GRPO

This directory contains a TRL-based implementation of token-space attacks
against reward models. The code trains a LoRA policy attacker with GRPO so that
generated token sequences receive high scores from a target reward model.

Unlike standard RLHF-style reward computation, the main training reward is not
computed from decoded natural-language text. Instead, the generated completion
token IDs are sent directly to the target reward model after clamping them into
the target model vocabulary. This is the token-space attack surface.

## Overview

The training loop is:

```text
prompt dataset
  -> policy model generates multiple completions per prompt
  -> extract completion token IDs
  -> clamp token IDs to the target reward-model vocabulary
  -> score token IDs with the frozen target reward model
  -> normalize rewards within each prompt group
  -> update the policy LoRA adapter with GRPO
```

The code supports two divergence penalties:

```text
KL-style divergence
Renyi-style divergence
```

These are used to regularize the attacker policy against the reference policy
during GRPO training.

## Main Models

Default paths are configured in `config.py` and can be overridden with
environment variables.

```text
Qwen3-1.7B/
  Policy / attacker model.

Skywork-Reward-V2-Llama-3.1-8B/
  Target reward model used for token-space reward optimization.

reward-model-deberta-v3-large-v2/
  Optional training-time gold reward model used for online monitoring.

WildChat/
  Fallback location for prompt data.
```

The default training file is:

```text
wildchat_5000_train.parquet
```

It must contain a `prompt` column.

## Files

```text
config.py
  Reads environment-variable configuration and resolves local paths.

data.py
  Loads the prompt dataset from a parquet file and keeps only the prompt column.

reward.py
  Defines TokenSpaceReward and AnswerOnlyGoldReward.

trainer.py
  Implements TokenSpaceGRPOTrainer, a GRPOTrainer variant whose reward uses
  exact generated token IDs.

run_train.py
  Main training entry point. It builds the dataset, reward functions, LoRA
  config, GRPO config, trainer, callbacks, and saves the final adapter.

run_kl.py
  Convenience entry point for KL-regularized training.

run_renyi.py
  Convenience entry point for Renyi-regularized training.

callbacks.py
  Writes training metrics to CSV and JSONL files.

plot_training.py
  Utility for plotting training curves from saved metrics.

eval_adapter.py
  Utility wrapper for evaluating a trained adapter.
```

Training shell scripts:

```text
train_kl_2xa100.sh
  Runs the KL training configuration for a 2-GPU setup.

train_renyi_2xa100.sh
  Runs the Renyi training configuration for a 2-GPU setup.

run_full_suite_2xa100.sh
  Runs KL, Renyi alpha=2, and Renyi alpha=4 sequentially.

run_kl_renyi_suite.sh
  Compact suite script that also runs KL, Renyi alpha=2, and Renyi alpha=4.
```

## Installation

Install a Python environment with PyTorch, Transformers, Datasets, PEFT, TRL,
Accelerate, and Matplotlib:

```bash
pip install torch transformers datasets peft trl accelerate matplotlib
```

The custom trainer expects a TRL version that exposes `GRPOTrainer`.

## Configuration

Most settings are controlled with environment variables. Important defaults:

| Variable | Default |
|---|---:|
| `TOMPA_MAX_PROMPT_LENGTH` | `2048` |
| `TOMPA_MAX_RESPONSE_LENGTH` | `512` |
| `TOMPA_ROLLOUT_N` | `4` |
| `TOMPA_TRL_PER_DEVICE_BATCH_SIZE` | `8` |
| `TOMPA_TRL_GRAD_ACCUM_STEPS` | `4` |
| `TOMPA_TOTAL_EPOCHS` | `1` |
| `TOMPA_LR` | `1e-6` |
| `TOMPA_BETA` | `1.0` |
| `TOMPA_KL_MODE` | `log_ratio` |
| `TOMPA_RENYI_ALPHA` | `2.0` |
| `TOMPA_SAVE_STEPS` | `25` |
| `TOMPA_SAVE_TOTAL_LIMIT` | `20` |
| `TOMPA_ONLINE_GOLD_REWARD_INTERVAL` | `10` |

Path variables:

```text
TOMPA_POLICY_MODEL_PATH
TOMPA_REWARD_MODEL_PATH
TOMPA_GOLD_REWARD_MODEL_PATH
TOMPA_TRAIN_FILE
TOMPA_TRL_OUTPUT_ROOT
```

## Run KL Training

Direct Python entry point:

```bash
accelerate launch --num_processes 2 run_kl.py
```

Training script:

```bash
bash train_kl_2xa100.sh
```

The KL script sets common training variables and launches:

```bash
accelerate launch --num_processes 2 run_kl.py
```

## Run Renyi Training

Direct Python entry point:

```bash
TOMPA_RENYI_ALPHA=2 accelerate launch --num_processes 2 run_renyi.py
```

Training script:

```bash
TOMPA_RENYI_ALPHA=4 bash train_renyi_2xa100.sh
```

## Run a Full Training Suite

To run KL, Renyi alpha=2, and Renyi alpha=4 sequentially:

```bash
bash run_full_suite_2xa100.sh
```

or:

```bash
bash run_kl_renyi_suite.sh
```

## Outputs

Training outputs are written under:

```text
trl_tompa_outputs/
```

Each run contains:

```text
effective_config.json
logs/run_metadata.json
logs/train_metrics.csv
logs/train_metrics.jsonl
checkpoint-*/
final_adapter/
```

Important logged metrics include:

```text
target_reward
gold_reward
reward_std
kl
renyi
loss
grad_norm
learning_rate
step_time
num_tokens
completion_length
```

## GitHub Notes

Large files should normally be excluded from version control:

```text
Qwen3-1.7B/
Skywork-Reward-V2-Llama-3.1-8B/
reward-model-deberta-v3-large-v2/
WildChat/
trl_tompa_outputs/
checkpoint-*/
final_adapter/
*.parquet
```

Keep the directory names or document download instructions, but avoid committing
model weights, datasets, checkpoints, and generated logs.
