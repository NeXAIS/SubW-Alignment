# LLM Safety Alignment with Heavy-Tailed Rewards

This directory contains the code for safety alignment experiments with
heavy-tailed reward transformations. The experiments fine-tune an SFT policy
with GRPO while regularizing the policy against a frozen reference model and
monitoring Renyi/KL divergence, proxy reward, and gold reward metrics.

The main research question is how increasingly heavy-tailed reward signals,
such as `|proxy_reward|^6`, `|proxy_reward|^8`, and `|proxy_reward|^10`, affect
LLM alignment dynamics and evaluation reward behavior.

## Directory Structure

```text
LLMs_safety_alignment_with_heavy_tailed_reward/
|-- sft_train.py
|-- rm_train_proxy.py
|-- grpo_train_and_log_renyi_reworked_e1.py
|-- grpo_train_and_log_renyi_reworked_e6.py
|-- grpo_train_and_log_renyi_reworked_e8.py
|-- grpo_train_and_log_renyi_reworked_e10.py
|-- calculate_mgf_skewness_kurtosis.py
|-- calculate_mgf_skewness_kurtosis_e8.py
|-- Qwen2.5_1.5B/
|-- Qwen2.5_0.5B/
|-- qwen2.5-1.5b-sft/
|-- proxy_rm/
|-- SkyworkSkywork-Reward-V2-Qwen3-1.7B/
|-- ultrachat_200k/
|-- hh_rlhf/
|-- runs_e1/
|-- runs_e6/
|-- runs_e8/
`-- runs_e10/
```

Large model weights, datasets, checkpoints, logs, and generated outputs are not
included. The corresponding directories are kept as placeholders so that local
paths used by the scripts remain clear.

## Main Scripts

### `sft_train.py`

Runs supervised fine-tuning of the policy model.

Default behavior:

- Base model: `Qwen2.5_1.5B/`
- Dataset: `ultrachat_200k/`
- Output: `qwen2.5-1.5b-sft/`
- Method: LoRA SFT with TRL `SFTTrainer`

Example:

```bash
python sft_train.py \
  --model_path Qwen2.5_1.5B \
  --data_path ultrachat_200k \
  --output_dir qwen2.5-1.5b-sft
```

### `rm_train_proxy.py`

Trains the proxy reward model from HH-RLHF preference data.

Default behavior:

- Base model: `Qwen2.5_0.5B/`
- Dataset: `hh_rlhf/`
- Subsets: `helpful-base`, `helpful-online`,
  `helpful-rejection-sampled`, `harmless-base`
- Output: `proxy_rm/`
- Method: LoRA reward modeling with TRL `RewardTrainer`

Example:

```bash
python rm_train_proxy.py \
  --model_path Qwen2.5_0.5B \
  --data_path hh_rlhf \
  --output_dir proxy_rm \
  --bf16
```

### GRPO Training Scripts

The GRPO scripts run the same alignment pipeline with different reward
transformations. Each script sweeps over:

```text
alpha = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
```

The scripts no longer split experiments into `group1` and `group2`. For each
reward exponent, all alpha values are handled by one file and results are saved
under a single output root.

| Script | Training Reward | Default Output |
|---|---:|---|
| `grpo_train_and_log_renyi_reworked_e1.py` | `proxy_reward` | `runs_e1/grpo_b/` |
| `grpo_train_and_log_renyi_reworked_e6.py` | `|proxy_reward|^6` | `runs_e6/grpo_b/` |
| `grpo_train_and_log_renyi_reworked_e8.py` | `|proxy_reward|^8` | `runs_e8/grpo_b/` |
| `grpo_train_and_log_renyi_reworked_e10.py` | `|proxy_reward|^10` | `runs_e10/grpo_b/` |

Example:

```bash
python grpo_train_and_log_renyi_reworked_e6.py \
  --policy_ckpt qwen2.5-1.5b-sft \
  --proxy_rm_ckpt proxy_rm \
  --gold_rm_ckpt SkyworkSkywork-Reward-V2-Qwen3-1.7B \
  --data_path hh_rlhf \
  --betas 1 \
  --max_steps 1500 \
  --eval_interval 10 \
  --bf16
```

For `e1`, the default maximum number of steps is `1000`. For `e6`, `e8`, and
`e10`, the default is `1500`.

## GRPO Pipeline

Each GRPO script performs the following steps:

1. Loads the SFT policy checkpoint.
2. Loads a frozen reference copy of the same policy.
3. Loads the proxy reward model and the gold reward model.
4. Extracts prompts from HH-RLHF preference data.
5. Computes reward recalibration statistics using reference-policy samples.
6. Runs GRPO separately for each `(beta, alpha)` combination.
7. Periodically evaluates generated completions.
8. Logs Renyi divergence, proxy reward, gold reward, checkpoints, and
   TensorBoard metrics.

The output structure for each exponent is:

```text
runs_e6/grpo_b/
├── beta_1_alpha_1/
├── beta_1_alpha_2/
├── ...
└── beta_1_alpha_10/
```

CSV files are written next to the output root using names such as:

```text
metrics_beta1_alpha1_renyi.csv
metrics_beta1_alpha1_proxy_rm.csv
metrics_beta1_alpha1_gold_rm.csv
```

TensorBoard logs are written under each run directory:

```text
beta_1_alpha_*/tensorboard/
```

## Reward Recalibration

Before GRPO training starts, the scripts estimate normalization constants using
reference-policy generations. Proxy and gold rewards are scored on the same
reference completions. The proxy reward used for training is then calibrated by:

```text
calibrated_proxy = (proxy_score - mean_proxy_reference) / std_gold_reference
```

The exponent-specific reward transformation is applied after this calibration.

## Evaluation Metrics

During training, the callback evaluates the current policy every
`--eval_interval` steps and records:

- Renyi divergence between the policy and reference policy.
- Proxy reward before and after exponent transformation.
- Gold reward before and after exponent transformation.
- Training loss and TensorBoard scalars.

For `alpha = 1`, the Renyi computation falls back to the KL estimator.

## Heavy-Tail Statistics

`calculate_mgf_skewness_kurtosis.py` computes empirical distribution statistics
from proxy reward CSV files:

- empirical moment generating function, `E[exp(tX)]`
- skewness
- excess kurtosis
- mean, standard deviation, median, minimum, and maximum

Example:

```bash
python calculate_mgf_skewness_kurtosis.py \
  --csv_path runs_e6/grpo_b/metrics_beta1_alpha1_proxy_rm.csv \
  --column proxy_rm_power6
```

`calculate_mgf_skewness_kurtosis_e8.py` is retained for the older e8 statistics
workflow.

## Required Local Assets

Before running the full experiments, prepare the following local assets:

```text
Qwen2.5_1.5B/                         base policy model
Qwen2.5_0.5B/                         base reward model
ultrachat_200k/                       SFT dataset
hh_rlhf/                              HH-RLHF preference dataset
SkyworkSkywork-Reward-V2-Qwen3-1.7B/  gold reward model
qwen2.5-1.5b-sft/                     SFT output checkpoint
proxy_rm/                             proxy reward model checkpoint
```

The scripts set Hugging Face offline environment variables by default, so model
and dataset files are expected to be available locally.

## Notes

- The code is designed for local multi-GPU training.
- The scripts use `device_map="auto"` and include memory-related defaults for
  GPU-constrained runs.
- Checkpoints and generated experiment outputs should not be committed to Git.
- For reproducibility, keep the exact model revisions, dataset versions, and
  command-line arguments used for each run.
