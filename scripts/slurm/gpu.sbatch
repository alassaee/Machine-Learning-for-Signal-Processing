#!/bin/bash
#SBATCH --job-name=cosynth-gpu
#SBATCH --partition=gpu_inter
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
source scripts/slurm/env.sh
nvidia-smi
"$@"
