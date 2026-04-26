#!/usr/bin/env bash
set -euo pipefail

# =========================================================
# LoRA training script for SD1.5 on Naruto BLIP captions
# Saves run metadata + final loss
# =========================================================

# ========= CONFIG =========
SUBJECT="naruto"
METHOD="lora"
RANK=16
STEPS=15000

ROOT="/N/slate/mnanuva/Personalization/models"
DIFFUSERS_EX="/N/slate/mnanuva/Personalization/diffusers/examples/text_to_image"

BASE_MODEL="stable-diffusion-v1-5/stable-diffusion-v1-5"
DATASET_NAME="lambdalabs/naruto-blip-captions"

LR="1e-4"
BATCH=1
GRAD_ACC=4
LR_SCHEDULER="cosine"
LR_WARMUP_STEPS=0
CHECKPOINT_STEPS=500
RES=512
PRECISION="bf16"
CAPTION_COLUMN="text"
NUM_WORKERS=8
SEED=42
VALIDATION_PROMPT="A naruto character with blue eyes"
PUSH_TO_HUB=0

# ========= IDS / PATHS =========
RUN_ID="${METHOD}_${SUBJECT}_${STEPS}steps"
RANK_TAG="r${RANK}"
OUT_DIR="${ROOT}/outputs/lora_finetuned_models/${SUBJECT}/${RUN_ID}/${RANK_TAG}"

# HF repo id can only have one namespace slash, so do not use .../${RUN_ID}/${RANK}
HF_ID="MeghanaNanuvala/${RUN_ID}-${RANK_TAG}"

RUN_META="${OUT_DIR}/run_meta.json"
TRAIN_LOG="${OUT_DIR}/train.log"

mkdir -p "$OUT_DIR"

echo "=== LORA (${RUN_ID}/${RANK_TAG}) START $(date) on $(hostname) ==="
nvidia-smi || true

# ========= ENV INFO =========
python - <<PY
import torch, platform
print("Torch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Host:", platform.node())
PY

# ========= INITIAL run_meta.json =========
python - <<PY
import json, torch, platform, datetime, os

meta = {
    "run_id": "${RUN_ID}",
    "rank_tag": "${RANK_TAG}",
    "timestamp": datetime.datetime.now().isoformat(),
    "method": "${METHOD}",
    "subject": "${SUBJECT}",
    "base_model": "${BASE_MODEL}",
    "dataset_name": "${DATASET_NAME}",
    "paths": {
        "output_dir": "${OUT_DIR}",
        "diffusers_example_dir": "${DIFFUSERS_EX}",
        "train_log": "${TRAIN_LOG}"
    },
    "hyperparameters": {
        "learning_rate": "${LR}",
        "train_batch_size": ${BATCH},
        "gradient_accumulation_steps": ${GRAD_ACC},
        "max_train_steps": ${STEPS},
        "lr_scheduler": "${LR_SCHEDULER}",
        "lr_warmup_steps": ${LR_WARMUP_STEPS},
        "checkpointing_steps": ${CHECKPOINT_STEPS},
        "resolution": ${RES},
        "precision": "${PRECISION}",
        "rank": ${RANK},
        "caption_column": "${CAPTION_COLUMN}",
        "dataloader_num_workers": ${NUM_WORKERS},
        "center_crop": True,
        "random_flip": True,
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

# Optional but useful: make tensorboard logs land under OUT_DIR/logs
LOGGING_FLAGS=(--report_to tensorboard --logging_dir "${OUT_DIR}/logs" --mixed_precision "$PRECISION")

set +e
time accelerate launch train_text_to_image_lora.py \
  --pretrained_model_name_or_path="$BASE_MODEL" \
  --dataset_name="$DATASET_NAME" \
  --caption_column="$CAPTION_COLUMN" \
  --resolution="$RES" \
  --center_crop \
  --random_flip \
  --train_batch_size="$BATCH" \
  --gradient_accumulation_steps="$GRAD_ACC" \
  --learning_rate="$LR" \
  --max_grad_norm=1 \
  --lr_scheduler="$LR_SCHEDULER" \
  --lr_warmup_steps="$LR_WARMUP_STEPS" \
  --max_train_steps="$STEPS" \
  --checkpointing_steps="$CHECKPOINT_STEPS" \
  --dataloader_num_workers="$NUM_WORKERS" \
  --output_dir="$OUT_DIR" \
  --rank="$RANK" \
  --validation_prompt="$VALIDATION_PROMPT" \
  --seed="$SEED" \
  "${LOGGING_FLAGS[@]}" \
  "${PUSH_FLAGS[@]}" 2>&1 | tee "$TRAIN_LOG"

TRAIN_EXIT=${PIPESTATUS[0]}
set -e

# ========= PARSE FINAL LOSS AND UPDATE run_meta.json =========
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

    # Capture the last printed step_loss from tqdm/postfix logs
    step_matches = re.findall(r"step_loss['\":= ]+([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", text)
    if step_matches:
        final_step_loss = float(step_matches[-1])

    # Capture the last train_loss if it appears in logs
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
  echo "=== LORA (${RUN_ID}/${RANK_TAG}) FAILED $(date) ==="
  echo "Check log: $TRAIN_LOG"
  exit "$TRAIN_EXIT"
fi

echo "=== LORA (${RUN_ID}/${RANK_TAG}) END $(date) ==="
echo "Outputs saved to: $OUT_DIR"
echo "Train log: $TRAIN_LOG"
echo "Run meta: $RUN_META"