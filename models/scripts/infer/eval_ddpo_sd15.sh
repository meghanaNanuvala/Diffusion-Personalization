#!/usr/bin/env bash
set -euo pipefail

METHOD="ddpo"
SUBJECT="aesthetic"
EPOCHS=200

ROOT="/N/slate/mnanuva/Personalization/models"
BASE_MODEL="runwayml/stable-diffusion-v1-5"

RUN_ID="${METHOD}_${SUBJECT}_${EPOCHS}epochs_fullft"
MODEL_DIR="${ROOT}/outputs/ddpo_models/${RUN_ID}"
PROMPT_FILE="${ROOT}/inputs/prompts/prompts_ddpo.txt"

GUIDANCE=7.5
EVAL_STEPS=50
PRECISION="fp16"
SEEDS="42"

EVAL_OUT_DIR="${ROOT}/eval/${METHOD}/${RUN_ID}"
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

python "${ROOT}/evaluation_ddpo.py" \
  --run_id "$RUN_ID" \
  --model_dir "$MODEL_DIR" \
  --base_model "$BASE_MODEL" \
  --out_dir "$EVAL_OUT_DIR" \
  --prompt_file "$PROMPT_FILE" \
  --steps "$EVAL_STEPS" \
  --guidance "$GUIDANCE" \
  --seeds $SEEDS \
  --precision "$PRECISION" \
  --compute_clip_t