# E7 — Does zero-noise inference collapse multimodality?

**VERDICT: Yes — zero-noise inference provably collapses a bimodal flow policy to a
single deterministic mode (toy: 5/5 training seeds; which mode is an arbitrary
artifact of training noise), and the same signature appears on a real task
(Kitchen-Complete: the fine-tuned policy completes *exactly the same 3 of 4 tasks in
all 120 perturbed-init episodes* — reward 3.000 ± 0.000). However, on every
RL-fine-tuned task we evaluated, zero-noise matched or beat stochastic inference on
performance (Kitchen 3.00 vs 2.73; Walker2d 4521±13 vs 3978±1140; Square 57.3% vs
47.3% success) while always producing 1.2-2.9× lower trajectory diversity. The honest
conclusion is exactly App. E.2's word: zero-noise is a *deployment heuristic* — a
diversity-for-performance trade that wins when the fine-tuned objective has
effectively one optimum near the prior mode, and silently discards behavioral modes
otherwise. The main text should be aligned to the appendix (demote from contribution
to characterized heuristic), which also resolves R2's "overstated" objection.**

## (a) Toy diagnostic — the mechanism, isolated

2D one-step task; expert actions = symmetric two-Gaussian mixture ("go left/right
around an obstacle" at the midpoint (0,1)). Rectified flow trained on 20k expert
samples; 5 training seeds. Data/figure: `claude_results/e7_mode_collapse/toy/`
(`toy_results.json`, `toy_fig.png`).

| Inference | mode coverage | success | note |
|---|---|---|---|
| a⁰ ~ N(0,I), K=20 | both modes, 49/51 ± 1% split | 0.99 | matches expert distribution |
| a⁰ = 0 (zero-noise) | **one mode, deterministically** | 1.00* | seeds 0-2 → left, seeds 3-4 → right |

*The single action lands inside a mode (pulled ~25% toward the mixture mean, not
onto the obstacle) — so per-sample "success" is fine, but coverage drops 2 → 1 and
the surviving mode is arbitrary. Any task where mode *choice* matters (partial
observability, adversaries, tie-breaking that must vary) inherits this failure.

## (b) Real tasks — TrustFlow fine-tuned checkpoints, both inference modes

Same policy, same episodes count, only the inference mode changes (zero-noise:
x⁰=0 + no per-step noise, i.e. the paper's deployment mode; stochastic: x⁰~N(0,I) +
the policy's learned per-step noise). Initial-state perturbation = each episode uses
a different env reset seed (kitchen has built-in robot-pose noise; robomimic
randomizes object poses). Diversity = mean pairwise L2 between executed action
sequences, normalized per step-dim. Data: `claude_results/e7_mode_collapse/*.json`.

| Task (ckpt) | Mode | Reward | Success | Diversity |
|---|---|---|---|---|
| Kitchen-Complete (spo ε=0.01, itr 300) | zero-noise | **3.000 ± 0.000** | 0/120 reach 4 | 0.195 |
| | stochastic | 2.733 ± 0.478 | 0/120 | 0.564 |
| Walker2d (spo, seed4, itr 1000) | zero-noise | **4521 ± 13** | — | 0.202 |
| | stochastic | 3978 ± 1140 | — | 0.435 |
| Square img, K=1 (spo, itr 300) | zero-noise | — | **0.573** (150 eps) | 0.445 |
| | stochastic | — | 0.473 (150 eps) | 0.525 |

Readings:
- **Kitchen is the mode-collapse smoking gun**: zero variance over 120 episodes —
  the policy has committed to one task-order/strategy and *cannot* recover the 4th
  task by resampling, while the stochastic policy varies (diversity 2.9×) but is
  worse on average. Neither mode reaches 4/4 with these checkpoints.
- **Walker2d shows why the paper deploys zero-noise**: the stochastic policy's own
  exploration noise occasionally kills the gait (std 1140 vs 13). Fully-observed,
  effectively unimodal → determinism is a pure win.
- **Square agrees** (+10pp success for zero-noise) at K=1 with image obs.

## (c) Decision rule (deliverable for the rebuttal / revised paper)

Use **zero-noise** when: the task is fully observed, the fine-tuned return landscape
is effectively unimodal near the prior mode (locomotion; single-strategy
manipulation), and per-episode behavioral variety has no value. Use **stochastic
sampling** when: mode choice must vary across episodes or opponents (multimodal
optima, adversarial/multi-agent settings), under partial observability, or whenever
residual exploration at deployment matters (e.g., retry-on-failure loops — the
kitchen policy above can never recover task 4 by resampling under zero-noise).
Accordingly: demote zero-noise in the main text from a contribution to a
*characterized deployment heuristic* (App. E.2 already uses that word); state the
diversity cost explicitly with the kitchen zero-variance number.

## Caveats

- One checkpoint per task (all TrustFlow/spo fine-tuned; kitchen ε=0.01 itr-300 used
  because the config-default ε=0.1 run's last checkpoint stops at itr 148). Single
  policy per task, 120-150 episodes per mode; no seed-level CIs on the mode gap.
- **Flag for E0 (numbers audit): no kitchen-complete checkpoint on disk reproduces
  Table 3's ≈3.99.** The on-disk sweep runs' own training logs peak at 3.70 (eval),
  and their final policies give 3.00 (zero-noise) here. Either the paper's kitchen
  runs are not on this machine, or the table number needs re-verification.
- "Success" for gym locomotion uses the repo's placeholder threshold and is not
  meaningful; returns are the metric there.
- Square ran with CPU (OSMesa) rendering: this machine's current driver crashes EGL
  in forked env workers (EGL_BAD_ALLOC; parent-process EGL works). Added a guarded
  override `REINFLOW_IMG_GL=osmesa` in `env/gym_utils/__init__.py` (default behavior
  unchanged). Rendering backend does not affect policy inputs beyond pixels.
- Kitchen-Partial was specified but has no fine-tuned ReFlow checkpoint on disk
  (only shortcut/diffusion) — Kitchen-Complete substituted, disclosed.

## Rebuttal pointers

- R1 Q4 / R3 W5: concede with data — "zero-noise deterministically selects one mode
  (new toy experiment, Fig. E7a; kitchen zero-variance result). We have demoted it
  to a deployment heuristic with an explicit decision rule; main text now matches
  App. E.2."
- R2 "overstated": the alignment of main text with App. E.2 removes the
  inconsistency at zero experimental cost.
