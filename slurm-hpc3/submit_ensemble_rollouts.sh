#!/bin/bash
#SBATCH -A amowli_lab
#SBATCH -p free
#SBATCH --job-name=ensemble-rollouts
# home is at quota, so logs go to the shared log dir
#SBATCH -o /share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/out_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00

# usage: sbatch slurm-hpc3/submit_ensemble_rollouts.sh [run name] [seeds...]
# e.g.   sbatch slurm-hpc3/submit_ensemble_rollouts.sh glorious-oath-87 0 1 2 3 4
RUN_NAME=${1:-glorious-oath-87}
shift || true
SEEDS=${@:-0 1 2 3 4}

set -e

module load python/3.10.2
source ~/envs/sciml/bin/activate
export PYTHONNOUSERSITE=1

python scripts/ensemble_rollouts.py \
  /share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/${RUN_NAME}/checkpoints \
  --seeds ${SEEDS}
