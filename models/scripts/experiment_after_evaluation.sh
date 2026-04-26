REGISTRY="/N/slate/mnanuva/Personalization/models/experiment_tracker/db/record.csv"
EVAL_META="/N/slate/mnanuva/Personalization/models/eval/cd/crossattn/eval_meta.json"
python /N/slate/mnanuva/Personalization/models/scripts/experiment.py \
  --registry_csv "$REGISTRY" \
  --stage eval \
  --eval_meta "$EVAL_META" \
  --note "Custom Diffusion (crossattn), dog_5 images, 30 steps, guidance=6, seed=42"
