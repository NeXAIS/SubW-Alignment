#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

bash train_kl_2xa100.sh

TOMPA_RENYI_ALPHA=2 \
TOMPA_RUN_NAME=renyi_a2_prompt2048_resp512 \
bash train_renyi_2xa100.sh

TOMPA_RENYI_ALPHA=4 \
TOMPA_RUN_NAME=renyi_a4_prompt2048_resp512 \
bash train_renyi_2xa100.sh
