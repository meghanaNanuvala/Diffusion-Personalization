#!/usr/bin/env bash
set -euo pipefail

# =========================================================
# Custom Diffusion training script
# Hugging Face-style parameters, adapted for dog concept
# Auto-saves checkpoints and resumes from latest
# =========================================================

# ========= CONFIG =========
SUBJECT="dog"
METHOD="cd"
NIMG=5
STEPS=250

ROOT="/N/slate/mnanuva/Personalization/models"
DIFFUSERS_EX="/N/slate/mnanuva/Personalization/diffusers/examples/custom_diffusion"

# Hugging Face docs use SD v1-4
BASE_MODEL="CompVis/stable-diffusion-v1-4"

# Data
INSTANCE_DIR="${ROOT}/inputs/subjects/${SUBJECT}_${NIMG}"
CLASS_DIR="${ROOT}/inputs/class_data/dog_200"

# Concept token
MODIFIER_TOKEN="<new1>"
INITIALIZER_TOKEN="dog"

INSTANCE_PROMPT="photo of a ${MODIFIER_TOKEN} dog"
CLASS_PROMPT="dog"
VALIDATION_PROMPT="${MODIFIER_TOKEN} dog sitting in a bucket"

# Main Custom Diffusion experiment knob
FREEZE_MODEL="crossattn_kv"   # later try: crossattn

# Prior preservation / regularization
WITH_PRIOR=1
REAL_PRIOR=1
PRIOR_LOSS_WEIGHT="1.0"
NUM_CLASS_IMAGES=200

# Optimization (HF-style)
LR="1e-5"
BATCH=2
GRAD_ACC=1
LR_SCHEDULER="constant"
LR_WARMUP_STEPS=0
CHECKPOINT_STEPS=20
CHECKPOINT_LIMIT=10
RES=512
PRECISION="no"
NUM_WORKERS=0
SEED=42
PUSH_TO_HUB=0

# ========= IDS / PATHS =========
RUN_ID="${METHOD}_${SUBJECT}_${NIMG}img_${STEPS}steps"
OUT_DIR="${ROOT}/outputs/custom_diffusion_finetuned_models/${SUBJECT}/${RUN_ID}/${FREEZE_MODEL}"
HF_ID="MeghanaNanuvala/${RUN_ID}"

RUN_META="${OUT_DIR}/run_meta.json"
TRAIN_LOG="${OUT_DIR}/train.log"

mkdir -p "$OUT_DIR"

echo "=== CUSTOM DIFFUSION (${RUN_ID}) START $(date) on $(hostname) ==="
nvidia-smi || true

# ========= STABILITY =========
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

# ========= CHECKS =========
if [[ ! -d "$INSTANCE_DIR" ]]; then
  echo "ERROR: Instance dir not found:"
  echo "  $INSTANCE_DIR"
  exit 1
fi

if [[ "$WITH_PRIOR" == "1" ]]; then
  if [[ ! -d "$CLASS_DIR/images" ]]; then
    echo "ERROR: Missing ${CLASS_DIR}/images"
    exit 1
  fi
  if [[ ! -f "$CLASS_DIR/caption.txt" ]]; then
    echo "ERROR: Missing ${CLASS_DIR}/caption.txt"
    exit 1
  fi
  if [[ ! -f "$CLASS_DIR/images.txt" ]]; then
    echo "ERROR: Missing ${CLASS_DIR}/images.txt"
    exit 1
  fi

  ACTUAL_CLASS_COUNT=$(find "${CLASS_DIR}/images" -maxdepth 1 -type f | wc -l | tr -d ' ')
  if [[ "$ACTUAL_CLASS_COUNT" != "$NUM_CLASS_IMAGES" ]]; then
    echo "ERROR: class image count mismatch"
    echo "  expected: $NUM_CLASS_IMAGES"
    echo "  found   : $ACTUAL_CLASS_COUNT"
    exit 1
  fi
fi

# ========= ENV INFO =========
python - <<PY
import torch, platform, os
print("Torch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Host:", platform.node())
print("PYTORCH_CUDA_ALLOC_CONF:", os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
PY

# ========= INITIAL run_meta.json =========
python - <<PY
import json, torch, platform, datetime, os

meta = {
    "run_id": "${RUN_ID}",
    "timestamp": datetime.datetime.now().isoformat(),
    "method": "${METHOD}",
    "subject": "${SUBJECT}",
    "base_model": "${BASE_MODEL}",
    "paths": {
        "output_dir": "${OUT_DIR}",
        "instance_dir": "${INSTANCE_DIR}",
        "class_dir": "${CLASS_DIR}",
        "diffusers_example_dir": "${DIFFUSERS_EX}",
        "train_log": "${TRAIN_LOG}"
    },
    "concept": {
        "modifier_token": "${MODIFIER_TOKEN}",
        "initializer_token": "${INITIALIZER_TOKEN}",
        "instance_prompt": "${INSTANCE_PROMPT}",
        "class_prompt": "${CLASS_PROMPT}"
    },
    "hyperparameters": {
        "learning_rate": "${LR}",
        "train_batch_size": ${BATCH},
        "gradient_accumulation_steps": ${GRAD_ACC},
        "max_train_steps": ${STEPS},
        "lr_scheduler": "${LR_SCHEDULER}",
        "lr_warmup_steps": ${LR_WARMUP_STEPS},
        "checkpointing_steps": ${CHECKPOINT_STEPS},
        "checkpoints_total_limit": ${CHECKPOINT_LIMIT},
        "resolution": ${RES},
        "precision": "${PRECISION}",
        "freeze_model": "${FREEZE_MODEL}",
        "with_prior_preservation": bool(int("${WITH_PRIOR}")),
        "real_prior": bool(int("${REAL_PRIOR}")),
        "prior_loss_weight": "${PRIOR_LOSS_WEIGHT}",
        "num_class_images": ${NUM_CLASS_IMAGES},
        "dataloader_num_workers": ${NUM_WORKERS},
        "scale_lr": True,
        "hflip": True,
        "seed": ${SEED}
    },
    "validation": {
        "validation_prompt": "${VALIDATION_PROMPT}"
    },
    "hub": {
        "push_to_hub": bool(int("${PUSH_TO_HUB}")),
        "hub_model_id": "${HF_ID}"
    },
    "hardware": {
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "hostname": platform.node()
    },
    "status": "initialized",
    "final_step_loss": None,
    "final_train_loss": None
}

os.makedirs("${OUT_DIR}", exist_ok=True)
with open("${RUN_META}", "w") as f:
    json.dump(meta, f, indent=2)

print("Wrote run_meta.json to ${RUN_META}")
PY

# ========= TRAIN =========
cd "$DIFFUSERS_EX"

PUSH_FLAGS=()
if [[ "$PUSH_TO_HUB" == "1" ]]; then
  PUSH_FLAGS+=(--push_to_hub --hub_model_id "$HF_ID")
fi

PRIOR_FLAGS=()
if [[ "$WITH_PRIOR" == "1" ]]; then
  PRIOR_FLAGS+=(
    --with_prior_preservation
    --prior_loss_weight="$PRIOR_LOSS_WEIGHT"
    --class_data_dir="$CLASS_DIR"
    --class_prompt="$CLASS_PROMPT"
    --num_class_images="$NUM_CLASS_IMAGES"
  )
  if [[ "$REAL_PRIOR" == "1" ]]; then
    PRIOR_FLAGS+=(--real_prior)
  fi
fi

LOGGING_FLAGS=(--report_to tensorboard --logging_dir "${OUT_DIR}/logs" --mixed_precision "$PRECISION")

set +e
time accelerate launch train_custom_diffusion.py \
  --pretrained_model_name_or_path="$BASE_MODEL" \
  --instance_data_dir="$INSTANCE_DIR" \
  --output_dir="$OUT_DIR" \
  --instance_prompt="$INSTANCE_PROMPT" \
  --modifier_token="$MODIFIER_TOKEN" \
  --initializer_token="$INITIALIZER_TOKEN" \
  --freeze_model="$FREEZE_MODEL" \
  --resolution="$RES" \
  --train_batch_size="$BATCH" \
  --gradient_accumulation_steps="$GRAD_ACC" \
  --learning_rate="$LR" \
  --lr_scheduler="$LR_SCHEDULER" \
  --lr_warmup_steps="$LR_WARMUP_STEPS" \
  --max_train_steps="$STEPS" \
  --checkpointing_steps="$CHECKPOINT_STEPS" \
  --checkpoints_total_limit="$CHECKPOINT_LIMIT" \
  --resume_from_checkpoint="latest" \
  --dataloader_num_workers="$NUM_WORKERS" \
  --seed="$SEED" \
  --scale_lr \
  --hflip \
  --validation_prompt="$VALIDATION_PROMPT" \
  "${PRIOR_FLAGS[@]}" \
  "${LOGGING_FLAGS[@]}" \
  "${PUSH_FLAGS[@]}" 2>&1 | tee "$TRAIN_LOG"

TRAIN_EXIT=${PIPESTATUS[0]}
set -e

python - <<PY
import json, os, re, datetime

run_meta_path = "${RUN_META}"
train_log_path = "${TRAIN_LOG}"
train_exit = ${TRAIN_EXIT}

final_step_loss = None
final_train_loss = None

if os.path.exists(train_log_path):
    with open(train_log_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    step_matches = re.findall(r"step_loss['\":= ]+([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", text)
    if step_matches:
        final_step_loss = float(step_matches[-1])

    train_matches = re.findall(r"train_loss['\":= ]+([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", text)
    if train_matches:
        final_train_loss = float(train_matches[-1])

with open(run_meta_path, "r") as f:
    meta = json.load(f)

meta["status"] = "finished" if train_exit == 0 else "failed"
meta["finished_at"] = datetime.datetime.now().isoformat()
meta["final_step_loss"] = final_step_loss
meta["final_train_loss"] = final_train_loss
meta["train_exit_code"] = train_exit

with open(run_meta_path, "w") as f:
    json.dump(meta, f, indent=2)

print(f"Updated {run_meta_path}")
print(f"final_step_loss = {final_step_loss}")
print(f"final_train_loss = {final_train_loss}")
print(f"train_exit_code = {train_exit}")
PY

if [[ "$TRAIN_EXIT" -ne 0 ]]; then
  echo "=== CUSTOM DIFFUSION (${RUN_ID}) FAILED $(date) ==="
  echo "Check log: $TRAIN_LOG"
  exit "$TRAIN_EXIT"
fi

echo "=== CUSTOM DIFFUSION (${RUN_ID}) END $(date) ==="
echo "Outputs saved to: $OUT_DIR"
echo "Train log: $TRAIN_LOG"
echo "Run meta: $RUN_META"