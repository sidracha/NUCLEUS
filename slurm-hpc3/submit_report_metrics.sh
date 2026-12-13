#!/bin/bash
#SBATCH -A amowli_lab
#SBATCH -p standard
#SBATCH --job-name=report-metrics
# home is at quota, so logs go to the shared log dir
#SBATCH -o /share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/out_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# the metrics hold every BubbleML run's 500-frame rollout of a case at once, more than an interactive session allows
#SBATCH --mem=32G
#SBATCH --time=3:00:00

# usage: sbatch slurm-hpc3/submit_report_metrics.sh
# recomputes the report's BubbleML metrics, figures and table, then the CRPS of both datasets over all seeds
set -e
module load python/3.10.2
source ~/envs/sciml/bin/activate
export PYTHONPATH=/data/homezvol3/srachaba/Projects/NUCLEUS/src:/data/homezvol3/srachaba/Projects/NUCLEUS/scripts:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1
cd ml4sci-proj

python compute_metrics.py --output cache/metrics.npz
python make_figures.py --metrics cache/metrics.npz --output-dir figures
python compute_crps.py --output cache/crps.json
