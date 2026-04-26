#!/usr/bin/env bash
set -euo pipefail

SUBJECT="generic"
METHOD="lcm"
STEPS=10000

ROOT="/N/slate/mnanuva/Personalization/models"
DIFFUSERS_EX="/N/slate/mnanuva/Personalization/diffusers/examples/consistency_distillation"

TEACHER_MODEL="stable-diffusion-v1-5/stable-diffusion-v1-5"
TRAIN_SHARDS='pipe:curl -L -s https://huggingface.co/datasets/laion/conceptual-captions-12m-webdataset/resolve/main/data/{00000..01099}.tar?download=true'

LOSS_TYPE="huber"
HUBER_C="0.001"
W_MIN="3.0"
W_MAX="15.0"
NUM_DDIM_TIMESTEPS="50"

LR="1e-6"
EMA_DECAY="0.95"
ADAM_WEIGHT_DECAY="0.0"
BATCH=8
GRAD_ACC=1
MAX_TRAIN_SAMPLES=4000000
RES=512
PRECISION="bf16"
NUM_WORKERS=1
SEED=453645634
VALIDATION_STEPS=200
CHECKPOINT_STEPS=100
CHECKPOINT_LIMIT=10

RUN_ID="${METHOD}_sd15_${STEPS}steps_${LOSS_TYPE}"
OUT_DIR="${ROOT}/outputs/lcm_distilled_models/${RUN_ID}"
TRAIN_LOG="${OUT_DIR}/train.log"

mkdir -p "$OUT_DIR"

echo "=== LCM Huber Resume (${RUN_ID}) START $(date) ==="
nvidia-smi || true

cd "$DIFFUSERS_EX"
export WDS_IGNORE_MISSING=1

set +e
time accelerate launch train_lcm_distill_sd_wds.py \
  --pretrained_teacher_model="$TEACHER_MODEL" \
  --output_dir="$OUT_DIR" \
  --mixed_precision="$PRECISION" \
  --resolution="$RES" \
  --learning_rate="$LR" \
  --loss_type="$LOSS_TYPE" \
  --huber_c="$HUBER_C" \
  --ema_decay="$EMA_DECAY" \
  --adam_weight_decay="$ADAM_WEIGHT_DECAY" \
  --max_train_steps="$STEPS" \
  --max_train_samples="$MAX_TRAIN_SAMPLES" \
  --dataloader_num_workers="$NUM_WORKERS" \
  --train_shards_path_or_url="$TRAIN_SHARDS" \
  --validation_steps="$VALIDATION_STEPS" \
  --checkpointing_steps="$CHECKPOINT_STEPS" \
  --resume_from_checkpoint=latest \
  --checkpoints_total_limit="$CHECKPOINT_LIMIT" \
  --train_batch_size="$BATCH" \
  --gradient_checkpointing \
  --gradient_accumulation_steps="$GRAD_ACC" \
  --seed="$SEED" \
  --w_min="$W_MIN" \
  --w_max="$W_MAX" \
  --num_ddim_timesteps="$NUM_DDIM_TIMESTEPS" \
  2>&1 | tee "$TRAIN_LOG"

TRAIN_EXIT=${PIPESTATUS[0]}
set -e

if [[ "$TRAIN_EXIT" -ne 0 ]]; then
  echo "=== LCM HUBER RESUME FAILED ==="
  exit "$TRAIN_EXIT"
fi

echo "=== LCM HUBER RESUME DONE ==="
echo "Saved at: $OUT_DIR"