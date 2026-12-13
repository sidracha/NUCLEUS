#!/bin/bash
#SBATCH -A eecs195221_class_gpu
#SBATCH -p gpu
#SBATCH --job-name=train-kf
# home is at quota, so logs go to the shared log dir
#SBATCH -o /share/crsp/lab/amowli/srachaba/kf_logs/out_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# the training Re are held in memory as float32 (Re500 ~8 GB, Re40 ~1.6 GB)
#SBATCH --mem=40G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
# this node's GPU fails CUDA initialization
#SBATCH --exclude=hpc3-gpu-n54-02

# usage: sbatch slurm-hpc3/submit_kf_train.sh <formulation> [extra train_kf.py args]
#   formulation: deterministic | velocity | residual | corrector
#   trains on KF_dataset Re 40 + 500 and tests on the held-out Re 100 (change with --train-reynolds / --test-reynolds)
#   corrector:   pass --prior-checkpoint /share/crsp/lab/amowli/srachaba/kf_logs/kf_<tag_>deterministic/best.pt
#   variants:    TAG=big sbatch ... writes to kf_logs/kf_big_<formulation>
FORMULATION=${1:?formulation}
# optional TAG=<name> in the environment keeps variants apart, e.g. kf_big_velocity
RUN_NAME=kf_${TAG:+${TAG}_}${FORMULATION}
OUTPUT_DIR=/share/crsp/lab/amowli/srachaba/kf_logs/${RUN_NAME}

set -e

export WANDB_API_KEY=$(cat config/wandb_api_key.txt)

module load python/3.10.2
source ~/envs/sciml/bin/activate
module load cuda/13.0.1
export PYTHONPATH=/data/homezvol3/srachaba/Projects/NUCLEUS/src:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1

# the flow keeps settling from its random initial vorticity for ~60 frames, so the first 100 are skipped
python scripts/train_kf.py \
  --formulation ${FORMULATION} \
  --output-dir ${OUTPUT_DIR} \
  --run-name ${RUN_NAME} \
  --data-dir /share/crsp/lab/amowli/share/pde_datasets/KF_dataset \
  --train-reynolds 40 500 \
  --test-reynolds 100 \
  --skip-frames 100 \
  "${@:2}"
