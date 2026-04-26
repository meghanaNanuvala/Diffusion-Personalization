#!/usr/bin/env bash
set -euo pipefail

# =========================================================
# DDPO training script
# Uses older TRL version with examples/scripts/ddpo.py
# Token is optional:
# - uses HF_USER_ACCESS_TOKEN if set
# - otherwise falls back to `hf auth login`
# Resume is optional:
# - leave RESUME_FROM="" for first run
# - set RESUME_FROM to a real checkpoint path for restart
# =========================================================

# ========= CONFIG =========
METHOD="ddpo"
SUBJECT="aesthetic"
EPOCHS=200

ROOT="/N/slate/mnanuva/Personalization/models"
TRL_DDPO_DIR="/N/slate/mnanuva/Personalization/trl/examples/scripts"

# Optional:
# export HF_USER_ACCESS_TOKEN="hf_xxx"
HF_USER_ACCESS_TOKEN="${HF_USER_ACCESS_TOKEN:-}"

LOG_WITH="tensorboard"

# DDPO settings
MIXED_PRECISION="bf16"
TRAIN_BATCH_SIZE=3
SAMPLE_BATCH_SIZE=6
GRAD_ACC=1
SAMPLE_NUM_STEPS=50
SAMPLE_NUM_BATCHES_PER_EPOCH=4
PER_PROMPT_STAT_TRACKING=true
PER_PROMPT_STAT_TRACKING_BUFFER_SIZE=32
TRAIN_LR="3e-4"

USE_LORA=true

# Checkpoint / resume
SAVE_FREQ=1
NUM_CHECKPOINT_LIMIT=5
RESUME_FROM=""   # first run: keep empty
# RESUME_FROM="/N/slate/mnanuva/Personalization/models/outputs/ddpo_models/ddpo_aesthetic_200epochs_fullft/checkpoints/checkpoint_97"
# Example later:
# RESUME_FROM="/N/slate/mnanuva/Personalization/models/outputs/ddpo_models/ddpo_aesthetic_200epochs/checkpoint_10"

# ========= IDS / PATHS =========
RUN_ID="${METHOD}_${SUBJECT}_${EPOCHS}epochs_fullft_v2"
OUT_DIR="${ROOT}/outputs/ddpo_models/${RUN_ID}"
TRAIN_LOG="${OUT_DIR}/train.log"
RUN_META="${OUT_DIR}/run_meta.json"

mkdir -p "$OUT_DIR"

echo "=== DDPO (${RUN_ID}) START $(date) on $(hostname) ==="
nvidia-smi || true

# ========= CHECKS =========
if [[ ! -f "${TRL_DDPO_DIR}/ddpo.py" ]]; then
  echo "ERROR: ddpo.py not found at ${TRL_DDPO_DIR}"
  exit 1
fi

if [[ -z "${HF_USER_ACCESS_TOKEN}" ]]; then
  echo "HF_USER_ACCESS_TOKEN not set -> using hf CLI login credentials"
else
  echo "HF_USER_ACCESS_TOKEN detected"
fi

if [[ -n "${RESUME_FROM}" && ! -d "${RESUME_FROM}" ]]; then
  echo "ERROR: RESUME_FROM path does not exist:"
  echo "  ${RESUME_FROM}"
  exit 1
fi

# ========= ENV INFO =========
python - <<PY
import json, os, datetime, platform, torch

meta = {
    "run_id": "${RUN_ID}",
    "timestamp": datetime.datetime.now().isoformat(),
    "method": "${METHOD}",
    "subject": "${SUBJECT}",
    "paths": {
        "output_dir": "${OUT_DIR}",
        "trl_ddpo_dir": "${TRL_DDPO_DIR}",
        "train_log": "${TRAIN_LOG}"
    },
    "hyperparameters": {
        "num_epochs": ${EPOCHS},
        "train_batch_size": ${TRAIN_BATCH_SIZE},
        "sample_batch_size": ${SAMPLE_BATCH_SIZE},
        "train_gradient_accumulation_steps": ${GRAD_ACC},
        "sample_num_steps": ${SAMPLE_NUM_STEPS},
        "sample_num_batches_per_epoch": ${SAMPLE_NUM_BATCHES_PER_EPOCH},
        "per_prompt_stat_tracking": ${PER_PROMPT_STAT_TRACKING^},
        "per_prompt_stat_tracking_buffer_size": ${PER_PROMPT_STAT_TRACKING_BUFFER_SIZE},
        "mixed_precision": "${MIXED_PRECISION}",
        "train_learning_rate": "${TRAIN_LR}",
        "use_lora": ${USE_LORA^},
        "save_freq": ${SAVE_FREQ},
        "num_checkpoint_limit": ${NUM_CHECKPOINT_LIMIT},
        "resume_from": "${RESUME_FROM}",
        "log_with": "${LOG_WITH}"
    },
    "hardware": {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "hostname": platform.node()
    },
    "status": "initialized"
}

print("Torch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Host:", platform.node())

os.makedirs("${OUT_DIR}", exist_ok=True)
with open("${RUN_META}", "w") as f:
    json.dump(meta, f, indent=2)

print("Wrote run_meta.json to ${RUN_META}")
PY

# ========= TRAIN =========
cd "$TRL_DDPO_DIR"

LORA_FLAG=()
if [[ "$USE_LORA" == "true" ]]; then
  LORA_FLAG+=(--use_lora)
fi

DDPO_TOKEN_ARG=()
if [[ -n "${HF_USER_ACCESS_TOKEN}" ]]; then
  DDPO_TOKEN_ARG+=(--hf_user_access_token "$HF_USER_ACCESS_TOKEN")
fi

RESUME_ARG=()
if [[ -n "${RESUME_FROM}" ]]; then
  RESUME_ARG+=(--resume_from "$RESUME_FROM")
fi

set +e
time python ddpo.py \
  "${DDPO_TOKEN_ARG[@]}" \
  --log_with "$LOG_WITH" \
  --mixed_precision "$MIXED_PRECISION" \
  --num_epochs "$EPOCHS" \
  --train_batch_size "$TRAIN_BATCH_SIZE" \
  --sample_batch_size "$SAMPLE_BATCH_SIZE" \
  --train_gradient_accumulation_steps "$GRAD_ACC" \
  --sample_num_steps "$SAMPLE_NUM_STEPS" \
  --sample_num_batches_per_epoch "$SAMPLE_NUM_BATCHES_PER_EPOCH" \
  --per_prompt_stat_tracking "$PER_PROMPT_STAT_TRACKING" \
  --per_prompt_stat_tracking_buffer_size "$PER_PROMPT_STAT_TRACKING_BUFFER_SIZE" \
  --train_learning_rate "$TRAIN_LR" \
  --save_freq "$SAVE_FREQ" \
  --num_checkpoint_limit "$NUM_CHECKPOINT_LIMIT" \
  --logdir "$OUT_DIR" \
  "${RESUME_ARG[@]}" \
  "${LORA_FLAG[@]}" 2>&1 | tee "$TRAIN_LOG"

TRAIN_EXIT=${PIPESTATUS[0]}
set -e

# ========= UPDATE META =========
python - <<PY
import json, datetime

run_meta_path = "${RUN_META}"
train_exit = ${TRAIN_EXIT}

with open(run_meta_path, "r") as f:
    meta = json.load(f)

meta["status"] = "finished" if train_exit == 0 else "failed"
meta["finished_at"] = datetime.datetime.now().isoformat()
meta["train_exit_code"] = train_exit

with open(run_meta_path, "w") as f:
    json.dump(meta, f, indent=2)

print(f"Updated {run_meta_path}")
print(f"train_exit_code = {train_exit}")
PY

if [[ "$TRAIN_EXIT" -ne 0 ]]; then
  echo "=== DDPO (${RUN_ID}) FAILED $(date) ==="
  echo "Check log: $TRAIN_LOG"
  exit "$TRAIN_EXIT"
fi

echo "=== DDPO (${RUN_ID}) END $(date) ==="
echo "Outputs saved to: $OUT_DIR"
echo "Train log: $TRAIN_LOG"
echo "Run meta: $RUN_META"