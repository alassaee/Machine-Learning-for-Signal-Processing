#!/bin/bash
#SBATCH --job-name=cosynth-cpu
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
source scripts/slurm/env.sh
"$@"
