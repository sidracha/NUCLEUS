#!/bin/bash
# the class GPU account has run out of billing minutes; the free partitions cost nothing but can preempt jobs,
# and listing both starts the job on whichever has a free GPU first
#SBATCH -A amowli_lab
#SBATCH -p free-gpu,free-gpu32
#SBATCH --job-name=train-kf-llpt
# home is at quota, so logs go to the shared log dir
#SBATCH -o /share/crsp/lab/amowli/srachaba/kf_logs/out_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# the 64^2 dataset is only ~600 MB as float32
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
# rollout training (unrolling up to 6 blocks per step) makes each step several times slower
#SBATCH --time=2:00:00
# this node's GPU fails CUDA initialization
#SBATCH --exclude=hpc3-gpu-n54-02

# usage: sbatch slurm-hpc3/submit_kf_llpt_train.sh <formulation> [extra train_kf_llpt.py args]
#   formulation: deterministic | velocity | residual | corrector
#   KF_llpt at Re 1000, downsampled to 64^2: trajectories 0-93 train, 94-106 val, 107-119 test
#   corrector:   pass --prior-checkpoint /share/crsp/lab/amowli/srachaba/kf_logs/kf_llpt_<tag_>deterministic/best.pt
#   variants:    TAG=big sbatch ... writes to kf_logs/kf_llpt_big_<formulation>
FORMULATION=${1:?formulation}
RUN_NAME=kf_llpt_${TAG:+${TAG}_}${FORMULATION}
OUTPUT_DIR=/share/crsp/lab/amowli/srachaba/kf_logs/${RUN_NAME}

set -e

export WANDB_API_KEY=$(cat config/wandb_api_key.txt)

module load python/3.10.2
source ~/envs/sciml/bin/activate
module load cuda/13.0.1
export PYTHONPATH=/data/homezvol3/srachaba/Projects/NUCLEUS/src:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1

# spin-up was already removed when KF_llpt was generated, so no frames are skipped
python scripts/train_kf_llpt.py \
  --formulation ${FORMULATION} \
  --output-dir ${OUTPUT_DIR} \
  --run-name ${RUN_NAME} \
  --data /share/crsp/lab/amowli/srachaba/kf_llpt64/KFvorticity_Re1000_N120_T320.npy \
  --val-trajectories 13 \
  --test-trajectories 13 \
  "${@:2}"
