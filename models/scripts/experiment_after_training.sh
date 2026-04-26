REGISTRY="/N/slate/mnanuva/Personalization/models/experiment_tracker/db/record.csv"
RUN_META="/N/slate/mnanuva/Personalization/models/outputs/custom_diffusion_finetuned_models/dog/cd_dog_5img_250steps/crossattn/run_meta.json"

python /N/slate/mnanuva/Personalization/models/scripts/experiment.py \
  --registry_csv "$REGISTRY" \
  --stage train \
  --run_meta "$RUN_META" \
  --note "Custom diffusion dog sd15, steps=250, cross-attention"
