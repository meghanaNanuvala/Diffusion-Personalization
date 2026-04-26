#!/usr/bin/env bash
set -euo pipefail

# ========= DEFAULT CONFIG =========
SUBJECT="cat"
NIMG=3
STEPS=800
METHOD="ti"
BASE="sd15"
NUM_VECTORS=8                     # ← tweak this: 1, 2, 4, 8
LR="5e-4"
RES=512
BATCH=1
GRAD_ACC=4
PRECISION="bf16"
PLACEHOLDER="<sks-cat>"
INITIALIZER="cat"

ROOT="/N/slate/mnanuva/Personalization/models"
MODEL_ID="stable-diffusion-v1-5/stable-diffusion-v1-5"

# ========= DERIVED =========
TS=$(date +%F-%H%M%S)
RUN_ID="${METHOD}_${SUBJECT}_${NIMG}img_${STEPS}steps"
VECTOR_FOLDER="${NUM_VECTORS}vector"    # e.g. 1vector, 2vector, 4vector

OUT_DIR="${ROOT}/outputs/ti_finetuned_models/${SUBJECT}/${RUN_ID}/${VECTOR_FOLDER}/"
LOG_DIR="${ROOT}/logs/${METHOD}/${SUBJECT}/${RUN_ID}/${VECTOR_FOLDER}"
INST_DIR="${ROOT}/inputs/subjects/${SUBJECT}_${NIMG}"
PROMPT_FILE="${ROOT}/inputs/prompts/prompts_${SUBJECT}_ti.txt"

mkdir -p "$OUT_DIR" "$LOG_DIR"

LOG_OUT="$LOG_DIR/train_${TS}.out"
LOG_ERR="$LOG_DIR/train_${TS}.err"

export PYTHONUNBUFFERED=1
exec > >(stdbuf -oL tee -a "$LOG_OUT") 2> >(stdbuf -oL tee -a "$LOG_ERR" >&2)

echo "=== TI ($RUN_ID / $VECTOR_FOLDER) START $(date) on $(hostname) ==="

# ========= run_meta.json =========
python - <<PY
import json, torch, platform, datetime, os

meta = {
    "run_id": "${RUN_ID}",
    "timestamp": datetime.datetime.now().isoformat(),
    "method": "${METHOD}",
    "base": "${BASE}",
    "model_name": "${MODEL_ID}",
    "instance_prompt": "a photo of ${PLACEHOLDER}",
    "paths": {
        "output_dir": "${OUT_DIR}",
        "instance_dir": "${INST_DIR}",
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
        "resolution": ${RES},
        "precision": "${PRECISION}",
        "placeholder_token": "${PLACEHOLDER}",
        "initializer_token": "${INITIALIZER}",
        "num_vectors": ${NUM_VECTORS},        
        "learnable_property": "object",
        "scale_lr": True
    },
    "hardware": {
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "hostname": platform.node()
    }
}

os.makedirs("${OUT_DIR}", exist_ok=True)
with open("${OUT_DIR}/run_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("Wrote run_meta.json to ${OUT_DIR}")
PY

# ========= TRAIN =========
accelerate launch \
  /N/slate/mnanuva/Personalization/diffusers/examples/textual_inversion/textual_inversion.py \
  --pretrained_model_name_or_path="$MODEL_ID" \
  --train_data_dir="$INST_DIR" \
  --learnable_property="object" \
  --placeholder_token="$PLACEHOLDER" \
  --initializer_token="$INITIALIZER" \
  --resolution="$RES" \
  --train_batch_size="$BATCH" \
  --gradient_accumulation_steps="$GRAD_ACC" \
  --max_train_steps="$STEPS" \
  --learning_rate="$LR" \
  --scale_lr \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --checkpointing_steps=200 \
  --num_vectors="$NUM_VECTORS" \
  --output_dir="$OUT_DIR" \
  --logging_dir="$LOG_DIR/tensorboard" \
  --report_to="tensorboard"

echo "=== TI TRAINING DONE $(date) ==="

# ========= SAVE FINAL LOSS TO run_meta.json =========
python - <<PY
import json, glob, re

# parse loss from log file
log_file = "${LOG_DIR}/train_${TS}.out"
final_loss = None
with open(log_file, "r") as f:
    for line in f:
        match = re.search(r"loss=([\d.]+)", line)
        if match:
            final_loss = float(match.group(1))   # keeps updating = final value

# update run_meta.json
meta_path = "${OUT_DIR}/run_meta.json"
with open(meta_path, "r") as f:
    meta = json.load(f)

meta["training_result"] = {
    "final_loss": final_loss,
}

with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)

print(f"Final loss: {final_loss}")
PY