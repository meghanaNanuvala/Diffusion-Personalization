#!/usr/bin/env bash
set -euo pipefail

# ========= CONFIG =========
SUBJECT="dog"
NIMG=5
STEPS=250
METHOD="cd"
FREEZE_MODEL="crossattn"

ROOT="/N/slate/mnanuva/Personalization/models"
BASE_MODEL="CompVis/stable-diffusion-v1-4"

RUN_ID="${METHOD}_${SUBJECT}_${NIMG}img_${STEPS}steps"

MODEL_DIR="${ROOT}/outputs/custom_diffusion_finetuned_models/${SUBJECT}/${RUN_ID}/${FREEZE_MODEL}"
PROMPT_FILE="${ROOT}/inputs/prompts/prompts_${SUBJECT}_CD.txt"
REF_DIR="${ROOT}/inputs/subjects/${SUBJECT}_${NIMG}"
MODIFIER_TOKEN="<new1>"

GUIDANCE=6
EVAL_STEPS=30
PRECISION="bf16"
SEEDS="42"

# ========= OUTPUT =========
EVAL_OUT_DIR="${ROOT}/eval/${METHOD}/${FREEZE_MODEL}"
rm -rf "$EVAL_OUT_DIR"
mkdir -p "$EVAL_OUT_DIR"

# ========= CHECKS =========
echo "MODEL_DIR   : $MODEL_DIR"
echo "PROMPT_FILE : $PROMPT_FILE"
echo "REF_DIR     : $REF_DIR"

[[ -d "$MODEL_DIR" ]] || { echo "ERROR: Model dir missing"; exit 1; }
[[ -f "$PROMPT_FILE" ]] || { echo "ERROR: Prompt file missing"; exit 1; }
[[ -d "$REF_DIR" ]] || { echo "ERROR: Ref dir missing"; exit 1; }

# ========= RUN =========
python "${ROOT}/evaluation.py" \
  --run_id "$RUN_ID" \
  --base_model "$BASE_MODEL" \
  --cd_dir "$MODEL_DIR" \
  --modifier_token "$MODIFIER_TOKEN" \
  --prompt_file "$PROMPT_FILE" \
  --out_dir "$EVAL_OUT_DIR" \
  --ref_dir "$REF_DIR" \
  --steps "$EVAL_STEPS" \
  --guidance "$GUIDANCE" \
  --seeds $SEEDS \
  --precision "$PRECISION"