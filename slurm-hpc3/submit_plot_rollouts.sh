#!/bin/bash
#SBATCH -A amowli_lab
#SBATCH -p free
#SBATCH --job-name=plot-rollouts
# home is at quota, so logs go to the shared log dir
#SBATCH -o /share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/out_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
# plot_rollout draws frames with 4 joblib workers
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00

# usage: sbatch slurm-hpc3/submit_plot_rollouts.sh [run name] [plot every]
# plots every rollouts_* folder of the run into each case's plots/ subfolder
RUN_NAME=${1:-glorious-oath-87}
PLOT_EVERY=${2:-10}

set -e

module load python/3.10.2
source ~/envs/sciml/bin/activate
export PYTHONPATH=/data/homezvol3/srachaba/Projects/NUCLEUS/src:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1
export MPLBACKEND=Agg

python scripts/plot_saved_rollouts.py \
  /share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/${RUN_NAME}/checkpoints/rollouts_* \
  --plot-every ${PLOT_EVERY}
