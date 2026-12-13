# Evaluating Flow Matching Formulations for Rollouts of Physical Systems

Siddhartha Rachabathuni, University of California, Irvine

Built on the [NUCLEUS](https://github.com/therml-ai/NUCLEUS) pool boiling surrogate.

<p align="center">
  <img src="media/report/bubbleml_rollout.gif" alt="BubbleML rollout of subcooled FC-72 at 97 °C for the ground truth, deterministic, and three flow matching models">
  <br>
  <em>Predicted level set (SDF) for subcooled FC-72 at 97 °C, frames 304–799.</em>
</p>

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

## Results

**Pool boiling (BubbleML).** Normalized error over the rollout: the deterministic model is best early, and the corrector and velocity models overtake it later.

![Normalized MAE over the rollout](media/report/mae_vs_time.png)

Physical consistency: the deterministic model keeps the liquid divergence and Eikonal error near the ground truth, while the flow models do not.

![Physical metrics over the rollout](media/report/physics_vs_time.png)

![Predicted SDF snapshots](media/report/sdf_snapshots.png)

**Kolmogorov flow.** The flow models are noisy even without a level set, but they keep stable flow statistics, while the deterministic model loses enstrophy and its spectrum error keeps growing.

![Kolmogorov flow vorticity, MAE and enstrophy](media/report/kf_summary.png)

<p align="center">
  <img src="media/report/kf_spectrum_error_vs_time.png" alt="Kolmogorov flow energy spectrum error over the rollout" width="60%">
</p>
