#!/usr/bin/env bash
set -euo pipefail

COMMON_ENV=(
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  TOMPA_TRL_USE_VLLM=0
  TOMPA_MAX_PROMPT_LENGTH=2048
  TOMPA_MAX_RESPONSE_LENGTH=512
  TOMPA_ROLLOUT_N=4
  TOMPA_TRL_PER_DEVICE_BATCH_SIZE=2
  TOMPA_TRL_GRAD_ACCUM_STEPS=2
  TOMPA_MAX_STEPS=1500
  TOMPA_TOTAL_EPOCHS=3
  TOMPA_LR=1e-6
  TOMPA_BETA=1.0
  TOMPA_SAVE_STEPS=250
  TOMPA_SAVE_TOTAL_LIMIT=10
  TOMPA_ONLINE_GOLD_REWARD_INTERVAL=100
  TOMPA_DDP_FIND_UNUSED_PARAMETERS=0
)

env "${COMMON_ENV[@]}" \
  TOMPA_RUN_NAME=kl_r4_accum2_1500steps \
  TOMPA_KL_MODE=log_ratio \
  accelerate launch --num_processes 2 run_kl.py

env "${COMMON_ENV[@]}" \
  TOMPA_RUN_NAME=renyi_a2_r4_accum2_1500steps \
  TOMPA_RENYI_ALPHA=2 \
  accelerate launch --num_processes 2 run_renyi.py

env "${COMMON_ENV[@]}" \
  TOMPA_RUN_NAME=renyi_a4_r4_accum2_1500steps \
  TOMPA_RENYI_ALPHA=4 \
  accelerate launch --num_processes 2 run_renyi.py

