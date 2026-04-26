#!/bin/bash
#SBATCH -J cd_dog
#SBATCH -p hopper
#SBATCH -q hopper
#SBATCH -A r00497
#SBATCH -o logs/cd_%j.out
#SBATCH -e logs/cd_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=h100:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --mail-user=mnanuva@iu.edu
#SBATCH --mail-type=ALL

mkdir -p logs

module load conda
conda activate /N/slate/mnanuva/ddpo_env

cd /N/slate/mnanuva/Personalization/models/scripts/infer

bash /N/slate/mnanuva/Personalization/models/scripts/infer/eval_ddpo_sd15.sh