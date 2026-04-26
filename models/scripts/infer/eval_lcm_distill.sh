#!/usr/bin/env bash
set -euo pipefail

# ========= DEFAULT CONFIG =========
METHOD="${METHOD:-lcm}"
STEPS="${STEPS:-10000}"
LOSS_TYPE="${LOSS_TYPE:-l2}"
UNET_SUBDIR="${UNET_SUBDIR:-auto}"

ROOT="${ROOT:-/N/slate/mnanuva/Personalization/models}"
BASE_MODEL="${BASE_MODEL:-stable-diffusion-v1-5/stable-diffusion-v1-5}"

RUN_ID="${RUN_ID:-${METHOD}_sd15_${STEPS}steps_${LOSS_TYPE}}"
MODEL_DIR="${MODEL_DIR:-${ROOT}/outputs/lcm_distilled_models/${RUN_ID}}"
PROMPT_FILE="${PROMPT_FILE:-${ROOT}/inputs/prompts/prompts_lcm.txt}"

GUIDANCE="${GUIDANCE:-8.0}"
EVAL_STEPS="${EVAL_STEPS:-4}"
PRECISION="${PRECISION:-fp16}"
SEEDS="${SEEDS:-42}"

EVAL_OUT_DIR="${EVAL_OUT_DIR:-${ROOT}/eval/${METHOD}/${RUN_ID}}"
rm -rf "$EVAL_OUT_DIR"
mkdir -p "$EVAL_OUT_DIR"

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "ERROR: Model dir not found:"
  echo "  $MODEL_DIR"
  exit 1
fi

if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "ERROR: Prompt file not found:"
  echo "  $PROMPT_FILE"
  exit 1
fi

python "${ROOT}/evaluation_lcm.py" \
  --run_id "$RUN_ID" \
  --base_model "$BASE_MODEL" \
  --unet_dir "$MODEL_DIR" \
  --unet_subdir "$UNET_SUBDIR" \
  --out_dir "$EVAL_OUT_DIR" \
  --prompt_file "$PROMPT_FILE" \
  --steps "$EVAL_STEPS" \
  --guidance "$GUIDANCE" \
  --seeds $SEEDS \
  --precision "$PRECISION" \
  --compute_clip_t
