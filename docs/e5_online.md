# E5 — Pure online RL (no offline pretraining)

**VERDICT (final, three envs, two-sided ε sweep): (1) Pure online RL from a randomly
initialized flow policy WORKS — both methods learn Hopper (≈2700-3900 range across
envs) from scratch at the paper's full budget, answering R3 W2's feasibility
concern. (2) Tuned-vs-tuned (same 4-point ε grid for both methods, best cell
re-run at 3 seeds): Ant is a tie (TrustFlow 1277±115 vs ReinFlow 1296±186), Hopper
slightly favors TrustFlow (2792±136 vs 2689±254, n.s.), and Walker2d clearly favors
ReinFlow (3281±284 vs 3863±183, non-overlapping seed ranges). Net: TrustFlow does
NOT beat ReinFlow from scratch, and on Walker2d it loses even after tuning — scope
any from-scratch claim accordingly. (3) The ε-robustness finding survives in
weakened form: on Ant/Hopper the penalty never diverges while the clip collapses at
loose ε (Ant: 10 / −194; Hopper: 1061); on Walker2d BOTH collapse at ε=0.05
(TF 1643, RF 1406) but the penalty recovers at ε=0.1 (2698) while the clip stays
broken (1090). "Degrades less and recovers" is defensible; "never fails" is not.**

An honest mechanism note: from random init, early training ratios are far more
dispersed. On Hopper (ε=0.1) the quadratic penalty tolerates much larger drift than
the ε=0.01 clip (saturated P(|r−1|>0.01): TrustFlow 0.18 vs ReinFlow 0.053, KL 3.5×
higher) — the penalty is only as conservative as its ε, and the fine-tuning ε values
were used unchanged (no re-sweep for either method; equal treatment, disclosed).
On Ant (ε=0.01) the penalty is tighter than the clip (oob 0.000 vs 0.049) and still
does not win. Both methods show a from-scratch instability dip on Ant
(~1.5-3e7 steps) and recover.

## Results

Hopper-v2 + Ant-v2, `base_policy_path=null` (random init; noise net also fresh),
1001 iters ≈ 7.2e7 env steps (paper's full fine-tuning budget — no reduced-budget
caveat), 3 seeds {0,1,2}, configs identical between methods except
`train.trust_region_mode` (ppo ↔ spo). Zero-noise final eval (mean of last 3 eval
iters). Data: `claude_results/e5_online/summary.json` (git-sha stamped), figures in
`claude_results/e5_online/analysis/`, wandb project `claude-e5-online`. 12/12 runs,
0 failures.

| Env | ReinFlow (clip) | TrustFlow (penalty) | per-seed (ReinFlow / TrustFlow) |
|---|---|---|---|
| Hopper | 2762.9 ± 263.0 | 2503.3 ± 267.8 | 2508,3125,2655 / 2125,2695,2690 |
| Ant | 1393.7 ± 238.6 | 1108.4 ± 178.2 | 1065,1625,1491 / 1036,936,1354 |

For scale: the offline→online fine-tuned policies reach ≈3000+ (Hopper) and
≈4000-4500 (Ant). From-scratch reaches a meaningful but much lower level at the same
budget — offline pretraining still buys a large head start, which is worth stating
in the response as the honest justification for the paper's offline→online focus.

## ε sweep (equal budget both methods; user-requested follow-up)

Grid {0.005, 0.01, 0.05, 0.1} for BOTH TrustFlow's `spo_clip_coef` and ReinFlow's
`clip_ploss_coef` (flat, unscheduled in PPOFlow), seed 0, full budget; best cell per
(env, method) then re-run at seeds {1,2}. Data:
`claude_results/e5_online/eps_sweep/` + `eps_sweep/tuned_summary.json`.

Seed-0 grid (final eval return):

| ε | 0.005 | 0.01 | 0.05 | 0.1 |
|---|---|---|---|---|
| Ant TrustFlow | 906 | 1036 | **1141** | 851 |
| Ant ReinFlow | **1419** | 1065 | 10 | −194 |
| Hopper TrustFlow | 2399 | **2719** | 2117 | 2125 |
| Hopper ReinFlow | **2770** | 2508 | 1061 | 1763 |
| Walker2d TrustFlow | 2762 | **3559** | 1643 | 2698 |
| Walker2d ReinFlow | 3250 | **3929** | 1406 | 1090 |

Tuned-vs-tuned, 3 seeds {0,1,2}:

| Env | TrustFlow (best ε) | ReinFlow (best ε) | Δ |
|---|---|---|---|
| Ant | 1277.0 ± 114.6 (ε=0.05) | 1296.2 ± 185.5 (ε=0.005) | −19 (tie) |
| Hopper | 2792.4 ± 135.5 (ε=0.01) | 2688.7 ± 254.0 (ε=0.005) | +104 (n.s.) |
| Walker2d | 3281.1 ± 283.8 (ε=0.01) | 3863.0 ± 183.0 (ε=0.01) | **−582 (RF wins; ranges disjoint)** |

Notes: on Ant/Hopper the two objectives prefer opposite ε (clip tighter 0.005,
penalty moderate); on Walker2d both prefer 0.01 and both collapse at 0.05, with
only the penalty recovering at 0.1. 32 total runs in this follow-up, 0 failures.

## TrustFlow hyperparameter ceiling (user-requested; TRUSTFLOW-ONLY tuning — see asterisk)

Question: how high can from-scratch TrustFlow go with its other hyperparameters
tuned? One-factor screen (seed 0, full budget, around each env's tuned ε), then
best-knob combos at 3 seeds. Data: `claude_results/e5_online/hp_sweep/`.

Screen (seed 0, Δ vs tuned-ε base): walker — noise band 0.15/0.36 **+375**, critic
warmup 20 **+319**, lr ≈0, ent 0.1 −800, K=2 −819; ant — ent_coef 0.1 **+593**,
noise-hold-longer +340, actor_lr 1e-4 **+244** (2e-4 diverges), noise band −168,
K=2 −228. The two envs want opposite medicine (walker: exploration noise; ant:
entropy + bigger optimizer steps), and K=2 hurts both from scratch.

Best configs, 3 seeds:

| Env | TrustFlow-max config | Return | vs ε-only TF | vs tuned RF |
|---|---|---|---|---|
| Ant | ε=0.05, ent_coef=0.1, actor_lr=1e-4 | **2128.4 ± 21.4** | 1277 ± 115 (+67%) | 1296 ± 186 |
| Walker2d | ε=0.01, min/max_std=0.15/0.36 | **3674.8 ± 257.1** | 3281 ± 284 (+12%) | 3863 ± 183 |

(Walker's noiseup+warmup combo underperformed noiseup alone: 3530 ± 246 — the
screen's seed-0 warmup gain did not survive seeds.)

**Asterisk (CLAUDE.md rule 3): these numbers came from a ~19-run tuning budget spent
on TrustFlow only.** They measure TrustFlow's from-scratch ceiling, NOT a fair
head-to-head; ReinFlow's row is its ε-only tuning. Since the winning knobs
(ent_coef, actor_lr, noise band) are objective-agnostic, ReinFlow would plausibly
also improve given the same screen. Do not put the 2128-vs-1296 comparison in a
rebuttal table unless ReinFlow receives the identical budget. The legitimate uses:
(i) from-scratch TrustFlow is not capped at ~1300 on Ant — the fine-tuning-tuned
defaults (actor_lr 4.5e-5, ent 0.03) were the bottleneck, not the objective;
(ii) the ant combo's seed-consistency (std 21 over 3 seeds) suggests a stable recipe
(entropy pressure + larger steps) for from-scratch flow RL.

- Affirmative: "We ran pure online RL (random init, no offline data) on Hopper and
  Ant at the paper's full budget (new Fig. RX): both the clipped baseline and our
  objective train stably from scratch, confirming the framework does not depend on a
  pretrained initialization."
- Concede scope: "In this regime our objective performs on par with (not better
  than) the clipped baseline; the compounding-ratio regime that motivates our
  penalty is characteristic of fine-tuning near a pretrained flow, and we have
  scoped the claims accordingly. Full online evaluation across all benchmarks is
  left to the camera-ready."
- 2 envs only (scoped down per compute; disclosed), 3 seeds, no ε re-sweep for the
  online regime for either method.
