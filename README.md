# Evaluating Flow Matching Formulations for Rollouts of Physical Systems

Siddhartha Rachabathuni, University of California, Irvine

Built on the [NUCLEUS](https://github.com/therml-ai/NUCLEUS) pool boiling surrogate.

## Code

- Models: `src/nucleus/models/nucleus2_moe_fm.py` (velocity, residual), `nucleus2_moe_fm_prior.py` (corrector), `kolmogorov_moe.py` (KF).
- Training: `scripts/train.py` (BubbleML), `scripts/train_kf_llpt.py` (KF).
- Rollouts: `scripts/inf_fm.py`, `scripts/inf_fm_prior.py`.
- Analysis and plots: `scripts/plot_rollout_metrics.py`, `scripts/analyze_kf_rollouts.py`.

## Data and checkpoints

- BubbleML (128×128): [BubbleML](https://github.com/HPCForge/BubbleML); on HPC3 at `/share/crsp/lab/amowli/share/BubbleML_2_downsampled128_bicubic`.
- Kolmogorov flow (Re 1000): `/share/crsp/lab/amowli/srachaba/kf_llpt64/KFvorticity_Re1000_N120_T320.npy`.
- Checkpoints (HPC3):

| Model | BubbleML | Kolmogorov flow |
|---|---|---|
| Deterministic | `/pub/srachaba/nucleus2_fm_logs/denim-capybara-59/checkpoints/last.ckpt` | `/share/crsp/lab/amowli/srachaba/kf_logs/kf_llpt_deterministic/best.pt` |
| FM velocity | `/share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/good-eon-82/checkpoints/last.ckpt` | `.../kf_logs/kf_llpt_velocity/best.pt` |
| FM residual | `/share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/fluent-dust-79/checkpoints/last.ckpt` | `.../kf_logs/kf_llpt_residual/best.pt` |
| FM corrector | `/share/crsp/lab/amowli/srachaba/nucleus2_fm_logs/glorious-oath-87/checkpoints/last.ckpt` | `.../kf_logs/kf_llpt_half_corrector/best.pt` (prior: `kf_llpt_half_deterministic`) |

## Running the main experiments

Setup: `uv venv && source .venv/bin/activate && uv sync --extra cu130`.

```bash
# BubbleML training (velocity; for residual, add model_cfg.residual=true
# 'model_cfg.noise_std=[0.053,0.171,0.51,0.394]' to the train.py call in the script)
sbatch slurm-hpc3/submit_nucleus2_fm_train.sh
# BubbleML corrector on the frozen deterministic prior
sbatch slurm-hpc3/submit_nucleus2_fm_prior_train.sh flow_matching/nucleus2_moe_fm_prior_small_denim

# BubbleML rollouts, frames 300-799, 3 RK4 steps, one sampling seed
sbatch slurm-hpc3/submit_fm_seed.sh <velocity|residual> <seed> 3
sbatch slurm-hpc3/submit_nucleus2_fm_prior_inf.sh glorious-oath-87 flow_matching/nucleus2_moe_fm_prior_small_denim <seed> num_flow_steps=3   # corrector

# Kolmogorov flow (as in the report: no context noise, no rollout training); trains and rolls out 300 frames
KF="--no-context-noise --ar-rollout-schedule 1 --ar-rollout-milestones"
sbatch slurm-hpc3/submit_kf_llpt_train.sh <deterministic|velocity|residual> $KF
TAG=half sbatch slurm-hpc3/submit_kf_llpt_train.sh deterministic $KF --blocks 2 --steps 30000   # corrector prior
TAG=half sbatch slurm-hpc3/submit_kf_llpt_train.sh corrector $KF --blocks 2 --steps 30000 \
  --prior-checkpoint /share/crsp/lab/amowli/srachaba/kf_logs/kf_llpt_half_deterministic/best.pt
# extra sampling seeds for a trained KF flow model
sbatch slurm-hpc3/submit_kf_llpt_train.sh <formulation> $KF --rollout-only --ensemble-seeds 1 2 3 4
```

## Abstract

Learned simulators are rolled out autoregressively for hundreds of steps, and
small per-step errors compound into unstable trajectories and violations of
physical constraints. Flow matching turns a forecaster into a generative model,
but how its formulation affects long-horizon physical fidelity is poorly
understood. We compare a deterministic NUCLEUS-MoE baseline against three flow
matching formulations on the same backbone: velocity prediction of the full
next state, velocity prediction of the residual from the last context frame,
and a corrector that refines a frozen deterministic forecast. On 12 held-out
pool boiling simulations from BubbleML, rolled out for 500 frames, we measure
pointwise error, the continuous ranked probability score (CRPS) over five
samples, and physical metrics: vapor distribution, liquid temperature, liquid
divergence, and the Eikonal error of the level set. The deterministic model has
the lowest single-sample error over 200 frames and the best physical
consistency, while the corrector has the best CRPS, matches the baseline early,
and its per-frame error drops below the baseline's after about 130 predicted
frames (simulation frame 433). Its CRPS advantage is partly structural, since a
single deterministic forecast is scored by its MAE. The two models trained from
noise produce rough interfaces and divergent velocity fields; the residual model
is the weakest and degrades steadily. Repeating the study on 2D Kolmogorov flow,
which has no interface, shows the same roughness, so it is caused by flow
matching rather than by the level set. There the residual model is the best
flow model, so the best formulation depends on the system. On both datasets the
deterministic model wins early but drifts, while the flow models keep stable
flow statistics.
