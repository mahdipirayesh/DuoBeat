#!/bin/bash
# Trains the 15 folds of one repeat as an array job, one GPU per fold. Adapt account and partition to your cluster.
#   mkdir -p logs; sbatch --account=ACCOUNT --partition=PARTITION scripts/train_slurm.sh NAME [SEED] [more options of scripts/train.py]
#SBATCH --job-name=duobeat
#SBATCH --array=0-14
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%A_%a.out
cd "$SLURM_SUBMIT_DIR"
python scripts/train.py --name "$1" --seed "${2:-0}" --fold "$SLURM_ARRAY_TASK_ID" "${@:3}"
