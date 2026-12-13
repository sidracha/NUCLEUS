#!/bin/bash
#SBATCH -A amowli_lab
#SBATCH -p free-gpu32
#SBATCH --job-name=inf-nucleus2-fm-prior
# home is at quota, so logs go to the shared log dir
#SBATCH -o /share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/out_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00

# usage: sbatch slurm-hpc3/submit_nucleus2_fm_prior_inf.sh [run name] [model_cfg] [seed] [extra hydra overrides...]
# e.g.   sbatch slurm-hpc3/submit_nucleus2_fm_prior_inf.sh northern-resonance-85 flow_matching/nucleus2_moe_fm_prior_medium 0
RUN_NAME=${1:-glorious-oath-87}
MODEL_CFG=${2:-flow_matching/nucleus2_moe_fm_prior_small_denim}
SEED=${3:-0}

set -e

export WANDB_API_KEY=$(cat config/wandb_api_key.txt)

module load python/3.10.2
source ~/envs/sciml/bin/activate
module load cuda/13.0.1
export PYTHONPATH=/data/homezvol3/srachaba/Projects/NUCLEUS/src:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1

python -c "import torch; print(torch.cuda.device_count()); print(torch.cuda.get_device_name(0)); x=torch.zeros(1, device='cuda'); print(x)"

# the prior is loaded from model_cfg.prior_ckpt_path, so this config must name the same prior the corrector trained with
PYTHONNOUSERSITE=1 python scripts/inf_fm_prior.py \
  checkpoint_path=/share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/${RUN_NAME}/checkpoints/last.ckpt \
  model_cfg=${MODEL_CFG} \
  data_dir=/share/crsp/lab/amowli/share/BubbleML_2_downsampled128_bicubic \
  data_cfg=poolboiling128 \
  normalizer_cfg=standard \
  history_time_window=4 \
  future_time_window=4 \
  start_time=300 \
  trajectory_steps=500 \
  seed=${SEED} \
  plot=true \
  "${@:4}"
