#!/usr/bin/env bash
set -euo pipefail

# ========= DEFAULT CONFIG =========
SUBJECT="naruto"
STEPS=15000
METHOD="lora"
RANK=16

ROOT="/N/slate/mnanuva/Personalization/models"
BASE_MODEL="stable-diffusion-v1-5/stable-diffusion-v1-5"

RUN_ID="${METHOD}_${SUBJECT}_${STEPS}steps"

MODEL_DIR="${ROOT}/outputs/lora_finetuned_models/${SUBJECT}/${RUN_ID}/r${RANK}"
LORA_WEIGHTS="${MODEL_DIR}/pytorch_lora_weights.safetensors"

PROMPT_FILE="${ROOT}/inputs/prompts/prompts_${SUBJECT}.txt"
REF_DIR=""   # optional; leave empty for style eval without subject-reference metrics

GUIDANCE=7.5
EVAL_STEPS=30
PRECISION="bf16"
SEEDS="42"
DINO_MODEL="vit_small_patch14_dinov2"

# ========= OUTPUT PATHS =========
TS=$(date +%F-%H%M%S)
EVAL_OUT_DIR="${ROOT}/eval/${METHOD}/${SUBJECT}/${RUN_ID}/r${RANK}"
mkdir -p "$EVAL_OUT_DIR"

# ========= CHECKS =========
if [[ ! -f "$LORA_WEIGHTS" ]]; then
  echo "ERROR: LoRA weights not found:"
  echo "  $LORA_WEIGHTS"
  exit 1
fi

if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "ERROR: Prompt file not found:"
  echo "  $PROMPT_FILE"
  exit 1
fi

# ========= RUN EVAL =========
python "${ROOT}/evaluation.py" \
  --run_id "$RUN_ID" \
  --method "$METHOD" \
  --model_or_repo "$BASE_MODEL" \
  --lora_weights "$LORA_WEIGHTS" \
  --out_dir "$EVAL_OUT_DIR" \
  --prompt_file "$PROMPT_FILE" \
  --steps "$EVAL_STEPS" \
  --guidance "$GUIDANCE" \
  --seeds $SEEDS \
  --precision "$PRECISION" \
  --dino_model_name "$DINO_MODEL"