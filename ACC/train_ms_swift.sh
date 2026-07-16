#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data/acc}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/acc}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-0.8B}"
SFT_DATASET="${SFT_DATASET:-${DATA_DIR}/acc_sft.jsonl}"
GRPO_DATASET="${GRPO_DATASET:-${DATA_DIR}/acc_grpo.jsonl}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
SFT_EPOCHS="${SFT_EPOCHS:-1}"
GRPO_EPOCHS="${GRPO_EPOCHS:-2}"
LR="${LR:-1e-4}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"

mkdir -p "${OUTPUT_DIR}"/{sft,grpo}

swift sft \
  --model "${MODEL_PATH}" \
  --dataset "${SFT_DATASET}" \
  --tuner_type lora \
  --lora_rank "${LORA_RANK}" \
  --lora_alpha "${LORA_ALPHA}" \
  --target_modules all-linear \
  --learning_rate "${LR}" \
  --num_train_epochs "${SFT_EPOCHS}" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --max_length "${MAX_LENGTH}" \
  --torch_dtype bfloat16 \
  --gradient_checkpointing true \
  --dataset_shuffle true \
  --train_dataloader_shuffle true \
  --add_non_thinking_prefix true \
  --loss_scale ignore_empty_think \
  --save_strategy epoch \
  --logging_steps 5 \
  --output_dir "${OUTPUT_DIR}/sft"

SFT_CKPT="$(find "${OUTPUT_DIR}/sft" -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
if [[ -z "${SFT_CKPT}" ]]; then
  echo "No SFT checkpoint found under ${OUTPUT_DIR}/sft" >&2
  exit 1
fi

swift rlhf \
  --rlhf_type grpo \
  --model "${MODEL_PATH}" \
  --resume_from_checkpoint "${SFT_CKPT}" \
  --dataset "${GRPO_DATASET}" \
  --external_plugins "${ROOT_DIR}/ACC/reward.py" \
  --reward_funcs codeshrink_acc \
  --tuner_type lora \
  --lora_rank "${LORA_RANK}" \
  --lora_alpha "${LORA_ALPHA}" \
  --target_modules all-linear \
  --learning_rate "${LR}" \
  --num_train_epochs "${GRPO_EPOCHS}" \
  --num_generations "${NUM_GENERATIONS}" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --max_completion_length 64 \
  --max_length "${MAX_LENGTH}" \
  --torch_dtype bfloat16 \
  --gradient_checkpointing true \
  --add_non_thinking_prefix true \
  --loss_scale ignore_empty_think \
  --save_strategy epoch \
  --logging_steps 5 \
  --output_dir "${OUTPUT_DIR}/grpo"
