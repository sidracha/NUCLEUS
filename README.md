# Evaluating Flow Matching Formulations for Rollouts of Physical Systems

Siddhartha Rachabathuni, University of California, Irvine

Built on the [NUCLEUS](https://github.com/therml-ai/NUCLEUS) pool boiling surrogate.

## Code overview

- **Flow matching models:** `src/nucleus/models/nucleus2_moe_fm.py` (velocity and
  residual), `nucleus2_moe_fm_prior.py` (corrector), and their Lightning modules
  `flow_matching_module.py` and `prior_flow_matching_module.py`.
- **BubbleML training:** `scripts/train.py` with the configs in
  `config/model_cfg/flow_matching/`; Slurm jobs in `slurm-hpc3/submit_nucleus2_fm_*`.
- **BubbleML rollouts:** `scripts/inf_fm.py` (velocity and residual) and
  `scripts/inf_fm_prior.py` (corrector); `scripts/ensemble_rollouts.py` and
  `slurm-hpc3/submit_fm_seed.sh` for the multi-seed rollouts.
- **Kolmogorov flow:** `src/nucleus/data/kolmogorov.py` (dataset),
  `src/nucleus/models/kolmogorov_moe.py` (model), and `scripts/train_kf_llpt.py`
  (training, all four formulations, and test rollouts).
- **Visualization and analysis:** `scripts/plot_rollout_metrics.py`,
  `scripts/plot_saved_rollouts.py`, and `scripts/analyze_kf_rollouts.py`.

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
