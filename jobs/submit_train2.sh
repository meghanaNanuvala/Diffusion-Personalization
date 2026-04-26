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
#SBATCH --mem=120G
#SBATCH --time=3:00:00
#SBATCH --mail-user=mnanuva@iu.edu
#SBATCH --mail-type=ALL

mkdir -p logs

module load conda
conda activate /N/slate/mnanuva/ddpo_env

cd /N/slate/mnanuva/Personalization/models/scripts/train

bash /N/slate/mnanuva/Personalization/models/scripts/train/train_RL_DDPO_sd152.sh