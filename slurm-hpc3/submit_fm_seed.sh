#!/bin/bash
# the class GPU account is out of budget, so these run on the free partitions (no cost, but jobs can be preempted)
#SBATCH -A amowli_lab
#SBATCH -p free-gpu,free-gpu32
#SBATCH --job-name=inf-fm-seed
# home is at quota, so logs go to the shared log dir
#SBATCH -o /share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/out_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
# this node's GPU fails CUDA initialization
#SBATCH --exclude=hpc3-gpu-n54-02

# usage: sbatch [--time=...] slurm-hpc3/submit_fm_seed.sh <velocity|residual> <seed> [rk4 steps]
#   with rk4 steps given, the rollouts go to <run>/steps<N>/rollouts_fm_<mode>_seed<seed> instead, so they don't
#   overwrite the rollouts made with the model's usual number of steps
# rolls out the BubbleML FM velocity (good-eon-82) or residual (fluent-dust-79) model for 500 frames from frame 300
# with another sampling seed, into rollouts_fm_<full|residual>_seed<seed>; the settings reproduce each model's
# seed 0 rollout. Cases that already have a prediction are skipped, so a job cut off by its time limit can simply
# be resubmitted. Per seed: velocity takes about 13 min on an A30 and 45 on a V100, residual about 43 and 150
FORMULATION=${1:?formulation}
SEED=${2:?seed}
FLOW_STEPS=${3:-}
LOGS=/share/crsp/lab/amowli/srachaba/nucleus2_fm_logs
case ${FORMULATION} in
  velocity) RUN=good-eon-82; DEFAULT_STEPS=3; OVERRIDES=() ;;
  residual) RUN=fluent-dust-79; DEFAULT_STEPS=10
            OVERRIDES=(model_cfg.residual=true 'model_cfg.noise_std=[0.053,0.171,0.51,0.394]') ;;
  *) echo "unknown formulation ${FORMULATION}"; exit 1 ;;
esac
MODE=$([ ${FORMULATION} = velocity ] && echo full || echo residual)
CHECKPOINT_DIR=${LOGS}/${RUN}/checkpoints
OVERRIDES+=(num_flow_steps=${FLOW_STEPS:-${DEFAULT_STEPS}})
if [ -n "${FLOW_STEPS}" ]; then
  # inf_fm.py writes next to the checkpoint it loads, so a symlinked checkpoint gives each setting its own folder
  CHECKPOINT_DIR=${LOGS}/${RUN}/steps${FLOW_STEPS}
  mkdir -p ${CHECKPOINT_DIR}
  ln -sfn ../checkpoints/last.ckpt ${CHECKPOINT_DIR}/last.ckpt
fi
SAVE_ROOT=${CHECKPOINT_DIR}/rollouts_fm_${MODE}_seed${SEED}
DATA_DIR=/share/crsp/lab/amowli/share/BubbleML_2_downsampled128_bicubic
set -e

# saved case folders are named <setup>_<liquid>_<wall temperature>, e.g. subcooled_fc72_97.0, and come from
# <data_dir>/PoolBoiling-Subcooled-FC72-2D/Twall_97.hdf5
case_file() {
  local setup=${1%%_*} rest=${1#*_}
  local liquid=${rest%%_*} temperature=${rest#*_}
  echo "${DATA_DIR}/PoolBoiling-${setup^}-${liquid^^}-2D/Twall_${temperature%.0}.hdf5"
}
MISSING=()
for case_dir in ${LOGS}/${RUN}/checkpoints/rollouts_fm_${MODE}_seed0/*/; do
  name=$(basename ${case_dir})
  [ -f ${SAVE_ROOT}/${name}/pred_trajectory.hdf5 ] || MISSING+=("'$(case_file ${name})'")
done
if [ ${#MISSING[@]} = 0 ]; then echo "all cases already rolled out"; exit 0; fi
echo "rolling out ${#MISSING[@]} case(s): ${MISSING[*]}"
TEST_PATHS="data_cfg.test_paths=[$(IFS=,; echo "${MISSING[*]}")]"

module load python/3.10.2
source ~/envs/sciml/bin/activate
module load cuda/13.0.1
# the working tree's FM model has since gained a skip_gate parameter that these checkpoints lack, so the rollout
# runs from a copy of commit 7afa9f3, whose model and inference code match the original rollouts
SNAPSHOT=/share/crsp/lab/amowli/srachaba/code_snapshots/nucleus_7afa9f3
if [ ! -d ${SNAPSHOT} ]; then
  mkdir -p ${SNAPSHOT}
  git archive 7afa9f3 src scripts config | tar -x -C ${SNAPSHOT}
fi
cd ${SNAPSHOT}
export PYTHONPATH=${SNAPSHOT}/src:${PYTHONPATH:-}
export PYTHONNOUSERSITE=1

python scripts/inf_fm.py \
  checkpoint_path=${CHECKPOINT_DIR}/last.ckpt \
  model_cfg=flow_matching/nucleus2_moe_fm_concat_experiment \
  "${OVERRIDES[@]}" \
  data_dir=${DATA_DIR} \
  data_cfg=poolboiling128 \
  "${TEST_PATHS}" \
  normalizer_cfg=standard \
  history_time_window=4 \
  future_time_window=4 \
  start_time=300 \
  trajectory_steps=500 \
  seed=${SEED} \
  plot=false
