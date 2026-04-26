#!/usr/bin/env bash
set -euo pipefail

# ========= DEFAULT CONFIG =========
SUBJECT="dog"
NIMG=3
STEPS=400
METHOD="db"

ROOT="/N/slate/mnanuva/Personalization/models"

RUN_ID="${METHOD}_${SUBJECT}_${NIMG}img_${STEPS}steps"

MODEL_DIR="${ROOT}/outputs/db_finetuned_models/${SUBJECT}/${RUN_ID}/2026-03-30-222231"
PROMPT_FILE="${ROOT}/inputs/prompts/prompts_${SUBJECT}.txt"
REF_DIR="${ROOT}/inputs/subjects/${SUBJECT}_${NIMG}"


GUIDANCE=6
EVAL_STEPS=30
PRECISION="bf16"
SEEDS="42"
DINO_MODEL="vit_small_patch14_dinov2"

# ========= OUTPUT PATHS =========
TS=$(date +%F-%H%M%S)
EVAL_OUT_DIR="${ROOT}/eval/${METHOD}/${SUBJECT}/${RUN_ID}/${TS}"
mkdir -p "$EVAL_OUT_DIR"


# ========= RUN EVAL =========
python "${ROOT}/eval_infer.py" \
  --run_id "$RUN_ID" \
  --model_or_repo "$MODEL_DIR" \
  --out_dir "$EVAL_OUT_DIR" \
  --prompt_file "$PROMPT_FILE" \
  --steps "$EVAL_STEPS" \
  --guidance "$GUIDANCE" \
  --seeds $SEEDS \
  --ref_dir "$REF_DIR" \
  --precision "$PRECISION" \
  --dino_model_name "$DINO_MODEL"

