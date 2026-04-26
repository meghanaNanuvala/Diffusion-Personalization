#!/usr/bin/env bash
set -euo pipefail

# ========= Defaults (override via flags) =========
SUBJECT="dog"                    # logical subject name
SUBJECT_TAG="sks dog"            # token used in prompts
BASE="sd15"                      # sd15 (you can later add sdxl)
NIMG=3                           # number of training images (3 or 5)
STEPS=400                        # max_train_steps
LR="5e-6"                        # DB typical
RES=512
BATCH=1
GRAD_ACC=1
PRIOR_LOSS_WEIGHT="0.75"
NUM_CLASS_IMAGES=100             # generator will make up to this many
CLASS_PROMPT="a photo of a dog"
PUSH_TO_HUB=1                    # 1=push, 0=local only
PRECISION="bf16"                 # <<< define it
# PROMPT_FILE will be derived from ROOT unless overridden by a flag

# ========= Roots =========
ROOT="/N/slate/mnanuva/Personalization/models"
DIFFUSERS_EX="/N/slate/mnanuva/Personalization/diffusers/examples/dreambooth"
MODEL_ID="stable-diffusion-v1-5/stable-diffusion-v1-5"   # BASE=sd15

# ========= Flags =========
# usage() {
#   echo "Usage: $0 [-n NIMG] [-s STEPS] [-l LR] [-t SUBJECT_TAG] [-w PRIOR_LOSS_WEIGHT] [-g GUIDANCE] [-e EVAL_STEPS] [-p 0|1] [-f PROMPT_FILE]"
#   echo "Example: $0 -n 3 -s 400 -l 5e-6 -t 'sks dog'"
#   exit 1
# }
PROMPT_FILE=""  # allow override via -f
while getopts ":n:s:l:t:w:g:e:p:f:" opt; do
  case $opt in
    n) NIMG="$OPTARG" ;;
    s) STEPS="$OPTARG" ;;
    l) LR="$OPTARG" ;;
    t) SUBJECT_TAG="$OPTARG" ;;
    w) PRIOR_LOSS_WEIGHT="$OPTARG" ;;
    p) PUSH_TO_HUB="$OPTARG" ;;
    f) PROMPT_FILE="$OPTARG" ;;
    *) usage ;;
  esac
done 2>/dev/null || true

# ========= Derived =========
# Input layout consistent with your “inputs/” folders
INST_DIR="${ROOT}/inputs/subjects/${SUBJECT}_${NIMG}"         # e.g., .../inputs/subjects/dog_3
CLASS_DIR="${ROOT}/inputs/class_data/${SUBJECT}_${NUM_CLASS_IMAGES}"               # e.g., .../inputs/class_data/dog
# Default prompt file if not passed via -f
PROMPT_FILE="${PROMPT_FILE:-${ROOT}/inputs/prompts/prompts_${SUBJECT}.txt}"

TS=$(date +%F-%H%M%S)
METHOD="db"
RUN_ID="${METHOD}_${SUBJECT}_${NIMG}img_${STEPS}steps"

OUT_DIR="${ROOT}/outputs/db_finetuned_models/${SUBJECT}/${RUN_ID}/${TS}"
EVAL_DIR="${ROOT}/eval/${METHOD}/${SUBJECT}/${RUN_ID}"
LOG_DIR="${ROOT}/logs/${METHOD}/${SUBJECT}/${RUN_ID}"

mkdir -p "$OUT_DIR" "$EVAL_DIR" "$LOG_DIR"

LOG_OUT="$LOG_DIR/train_${NIMG}imgs_${STEPS}steps_${TS}.out"
LOG_ERR="$LOG_DIR/train_${NIMG}imgs_${STEPS}steps_${TS}.err"
GPU_CSV="$LOG_DIR/gpu_${NIMG}imgs_${STEPS}steps_${TS}.csv"
REQS_TXT="$LOG_DIR/requirements_${METHOD}_${TS}.txt"

export PYTHONUNBUFFERED=1
exec > >(stdbuf -oL tee -a "$LOG_OUT") 2> >(stdbuf -oL tee -a "$LOG_ERR" >&2)

echo "=== DREAMBOOTH ($RUN_ID) START $(date) on $(hostname) ==="
nvidia-smi || true
accelerate env || true
pip freeze > "$REQS_TXT" || true

# GPU metrics in background
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw \
  --format=csv -l 5 > "$GPU_CSV" &
GPU_MON_PID=$!
trap 'status=$?; echo "=== END $(date) (exit $status) ==="; kill $GPU_MON_PID 2>/dev/null || true; exit $status' EXIT

# Sanity checks to avoid silent failures
if [[ ! -d "$INST_DIR" ]]; then
  echo "ERROR: instance dir not found: $INST_DIR" >&2; exit 2
fi
if [[ ! -d "$CLASS_DIR" ]]; then
  echo "ERROR: class dir not found: $CLASS_DIR" >&2; exit 2
fi
if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "ERROR: prompt file not found: $PROMPT_FILE" >&2; exit 2
fi

# === run_meta.json ===
python - <<PY
import json, torch, platform, datetime, os
meta = {
    "run_id": "${RUN_ID}",
    "timestamp": datetime.datetime.now().isoformat(),
    "method": "${METHOD}",
    "base": "${BASE}",
    "model_name": "${MODEL_ID}",
    "instance_prompt": "a photo of ${SUBJECT_TAG}",
    "paths": {
        "output_dir": "${OUT_DIR}",
        "instance_dir": "${INST_DIR}",
        "class_dir": "${CLASS_DIR}",
        "prompt_file": "${PROMPT_FILE}"
    },
    "hyperparameters": {
        "learning_rate": "${LR}",
        "train_batch_size": ${BATCH},
        "gradient_accumulation_steps": ${GRAD_ACC},
        "max_train_steps": ${STEPS},
        "lr_scheduler": "constant",
        "lr_warmup_steps": 0,
        "checkpointing_steps": 200,
        "train_text_encoder": False,
        "resolution": ${RES},
        "precision": "${PRECISION}",
        "prior_preservation": True,
        "prior_loss_weight": "${PRIOR_LOSS_WEIGHT}",
        "num_class_images": ${NUM_CLASS_IMAGES},
        "class_prompt": "${CLASS_PROMPT}"
    },
    "hardware": {
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "hostname": platform.node()
    }
}
os.makedirs("${OUT_DIR}", exist_ok=True)
with open("${OUT_DIR}/run_meta.json","w") as f:
    json.dump(meta, f, indent=2)
print("Wrote run_meta.json to ${OUT_DIR}")
PY

# ===== HF ID =======
HF_ID="MeghanaNanuvala/${RUN_ID}"

# ========= TRAIN =========
cd "$DIFFUSERS_EX"

PUSH_FLAGS=()
if [[ "$PUSH_TO_HUB" == "1" ]]; then
  PUSH_FLAGS+=(--push_to_hub --hub_model_id "$HF_ID")
fi

time accelerate launch train_dreambooth.py \
  --pretrained_model_name_or_path="$MODEL_ID" \
  --instance_data_dir="$INST_DIR" \
  --class_prompt="$CLASS_PROMPT" \
  --class_data_dir="$CLASS_DIR" \
  --num_class_images="$NUM_CLASS_IMAGES" \
  --with_prior_preservation \
  --prior_loss_weight="$PRIOR_LOSS_WEIGHT" \
  --output_dir="$OUT_DIR" \
  --instance_prompt="a photo of ${SUBJECT_TAG}" \
  --resolution="$RES" \
  --train_batch_size="$BATCH" \
  --gradient_accumulation_steps="$GRAD_ACC" \
  --learning_rate="$LR" \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps="$STEPS" \
  --checkpointing_steps=200 \
  "${PUSH_FLAGS[@]}"
