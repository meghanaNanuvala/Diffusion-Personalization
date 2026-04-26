#!/usr/bin/env bash
set -euo pipefail
MODEL_PATH=${1:? "Path or HF repo required"}
OUT_DIR=${2:? "Output dir required"}
PROMPTS=${3:? "Prompt file required"}
STEPS=${4:-30}
GUIDE=${5:-7.5}
SEEDS="${6:-42 43 44 45}"
LORA_FLAG=${7:-0}   # 1 if LoRA folder

mkdir -p "$OUT_DIR"
if [[ "$LORA_FLAG" == "1" ]]; then
  python /N/slate/mnanuva/Personalization/dreambooth/eval_infer.py \
    --model_or_repo "$MODEL_PATH" --lora True \
    --out_dir "$OUT_DIR" --prompt_file "$PROMPTS" \
    --steps "$STEPS" --guidance "$GUIDE" --seeds $SEEDS
else
  python /N/slate/mnanuva/Personalization/dreambooth/eval_infer.py \
    --model_or_repo "$MODEL_PATH" \
    --out_dir "$OUT_DIR" --prompt_file "$PROMPTS" \
    --steps "$STEPS" --guidance "$GUIDE" --seeds $SEEDS
fi

