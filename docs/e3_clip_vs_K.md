# E3 — Clip fraction vs denoising steps K

**VERDICT (two facts, both true, that must be reported together): (1) the ratio
ReinFlow's code actually uses in the PPO loss becomes LESS likely to be clipped as K
grows (0.35→0.08 Walker2d, 0.14→0.01 Ant), because the code divides the joint
log-ratio by (K+1)·act_dim before exponentiating — R2's stated premise
("reducing K alleviates the clipping issue") is empirically TRUE of this codebase.
(2) But the paper's own Eq. 7 — the literal, un-normalized joint log-likelihood
of the denoising chain, with no such division — shows the OPPOSITE trend: the
fraction of samples whose Eq.-7 ratio exceeds a fixed threshold τ grows
monotonically with K at every τ, substantially so at the less extreme thresholds
(Ant τ=0.2: 0.51→0.76, a 48% relative increase; Walker2d τ=0.2: 0.65→0.84). Both
things are real, verified by direct measurement, and reconcile cleanly: the
paper's theoretical mechanism (compounding ratios across a longer chain) is
present in Eq. 7 itself, but the released training code neutralizes it with an
un-derived normalization that appears nowhere in the paper's math. That
normalization is a defensible engineering choice (it's what makes PPO/SPO
trainable at any K without re-tuning ε), but "clipping falls with K" and
"our theoretical mechanism grows with K" are both true only because they are
statements about two different quantities — the code's ratio and the paper's
equation. State both. Final return: at matched budget (2.4e7 steps), K=1-2
matches or beats K=4 on Walker2d (flat in K) and beats larger K on Ant (return
falls monotonically past K=2) — "small K trades away performance" is not
supported at this budget.**

## Two ratios, not one — why this needed a re-measurement

ReinFlow's Eq. 7 defines the joint log-likelihood of the K-step denoising chain
as a plain **sum**: `ln π(a⁰,...,aᴷ|o) = ln N(0,I) + Σ_{k=0}^{K−1} ln N(a^{k+1}|...)`
(verified against the arXiv PDF directly — Eq. 7, Eq. 9b, and Appendix A.2 Eq. 22
are all sums; the paper never divides by K, K+1, or the action dimension anywhere
in the text). The released code (`train_ppo_flow_agent.py`, both defaulting to
`True`) additionally divides this sum by `(K+1)` (`normalize_denoising_horizon`)
**and** by `act_dim_total` (`normalize_act_space_dimension`) before it becomes the
ratio the PPO-clip loss actually sees — see `model/flow/ft_ppo/ppoflow.py`,
`get_logprobs()`/`get_actions()` (divide) and the `joint_scale` block in `loss()`
(multiplies back by both factors to recover the paper's literal, un-normalized
quantity for measurement only — training itself is unaffected).

The original E3 sweep only logged `Var[log r]_joint` (a variance) for this
un-normalized ratio, which showed the mechanism grows with K but couldn't answer
the sharper, paper-comparable question — "how often does Eq. 7's own ratio leave
a clip band" — since a variance doesn't determine a tail fraction. This update
adds `oob_frac_joint@τ`, the actual measured fraction on the un-normalized ratio,
matching the format of the existing (normalized) `oob_frac@τ`, and re-runs the
full 39-job sweep to populate it (`util/ratio_metrics.py`, 3 new unit tests in
`util/test_ratio_metrics.py`).

## Results

All numbers: 3 seeds {0,1,2}, 301 iterations ≈ 2.4e7 env steps (reduced,
disclosed; paper budget is 7.2e7), zero-noise final eval, mean ± std over seeds.
Data: `claude_results/e3_clip_vs_K/summary.json`; figures in
`claude_results/e3_clip_vs_K/analysis/`; raw per-iteration CSVs per run. This is
a fresh 39-run re-sweep (new seeds' worth of randomness) with the same design as
the original; final-return numbers replicate closely (e.g. Walker2d K=4: 4134 vs
the original 4128; Ant K=16: 3235 vs 3239).

### Final return vs K

| K | Walker2d ReinFlow | Ant ReinFlow | Ant TrustFlow |
|---|---|---|---|
| 1 | 4183 ± 97 | 4159 ± 195 | 4335 ± 58 |
| 2 | 4182 ± 18 | 4371 ± 59 | — |
| 4 | 4134 ± 62 | 4178 ± 62 | **4532 ± 86** |
| 8 | 4237 ± 72 | 3778 ± 107 | — |
| 16 | 3968 ± 58 | 3235 ± 285 | 4012 ± 13 |

### The code's actual (normalized) ratio — falls with K

| K | clip_frac W2d | clip_frac Ant | Var[log r]_joint W2d | Var[log r]_joint Ant |
|---|---|---|---|---|
| 1 | 0.350 ± 0.004 | 0.144 ± 0.000 | 0.343 | 0.195 |
| 2 | 0.306 ± 0.005 | 0.072 ± 0.000 | 0.589 | 0.248 |
| 4 | 0.216 ± 0.005 | 0.040 ± 0.001 | 1.017 | 0.446 |
| 8 | 0.137 ± 0.001 | 0.023 ± 0.001 | 1.796 | 0.942 |
| 16 | 0.077 ± 0.001 | 0.013 ± 0.001 | 3.388 | 1.888 |

`clip_frac` = `oob_frac@0.01` on the (K+1)·act_dim-normalized ratio the loss
actually uses. K=4 Walker2d (0.216) reproduces Fig. 4's ~0.2-0.25.

### The paper's literal Eq. 7 ratio (un-normalized, un-clamped) — rises with K

`oob_frac_joint@τ` = fraction of samples with `|exp(logratio_joint) − 1| > τ`,
ReinFlow, saturated (last 100 train iters):

| K | Walker2d τ=0.01 | τ=0.05 | τ=0.1 | τ=0.2 | Ant τ=0.01 | τ=0.05 | τ=0.1 | τ=0.2 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.934 | 0.869 | 0.791 | 0.646 | 0.914 | 0.797 | 0.684 | 0.514 |
| 2 | 0.937 | 0.887 | 0.825 | 0.710 | 0.923 | 0.821 | 0.716 | 0.554 |
| 4 | 0.940 | 0.900 | 0.850 | 0.756 | 0.930 | 0.852 | 0.767 | 0.630 |
| 8 | 0.943 | 0.913 | 0.876 | 0.805 | 0.936 | 0.879 | 0.814 | 0.705 |
| 16 | 0.945 | 0.923 | 0.896 | 0.843 | 0.939 | 0.896 | 0.845 | 0.757 |

Monotonically increasing in K, every column, both envs. The increase is modest
at τ=0.01 (already ~93-94% at K=1 — see caveat below) but substantial at the
looser, more physically meaningful thresholds: **Ant τ=0.2 grows 0.514→0.757
(+47% relative) and Walker2d τ=0.2 grows 0.646→0.843 (+30% relative) from K=1 to
K=16.** Std errors across seeds are all ≤0.003 (omitted from the table for
space; see `summary.json`).

**Caveat on the τ=0.01 ceiling:** Eq. 7's per-step term `ln N(a^{k+1}|...)` is a
complete, action-dimension-summed multivariate Gaussian log-density; summing K
of these (with no division) produces log-likelihood ratios whose scale is driven
mostly by the action dimension itself (curse of dimensionality in likelihood
ratios), not by K — so even at K=1 the raw ratio is already far outside a 1%
band most of the time. This is precisely *why* the code's own
`normalize_act_space_dimension` exists (per its comment: to avoid re-tuning ε
when the action space changes) — but it is an engineering fix with no basis in
Eq. 7, and it happens to also flatten the K-trend as a side effect. The looser
thresholds (τ=0.1, 0.2) are less saturated and show the K-trend more cleanly.

**TrustFlow's raw (Eq. 7) ratio is consistently tighter than ReinFlow's at every
matched K on Ant** — `Var[log r]_joint`: 0.054 vs 0.195 (K=1), 0.103 vs 0.446
(K=4), 0.286 vs 1.888 (K=16); `oob_frac_joint@0.2`: 0.322 vs 0.514 (K=1), 0.412
vs 0.630 (K=4), 0.580 vs 0.757 (K=16). This is a genuine, measured property of
the quadratic penalty (it actively pulls back large-ratio samples, weighted by
advantage), not an artifact of normalization — it holds under the same raw
statistic that shows the compounding mechanism.

## Caveats (state these wherever E3 is cited)

- **Budget:** 301 iters ≈ 2.4e7 steps, one third of the paper's 7.2e7. The Ant K=16
  decline could partially reflect slower optimization at high K rather than a worse
  asymptote; the K-ordering at matched budget is nevertheless as reported.
- 3 seeds (CLAUDE.md rule 5 permits 3 with disclosure; sweep = 24 GPU-h, run twice
  — once for the original clip_frac/Var[log r] result, once more to add
  oob_frac_joint@τ).
- Zero-shot K-transfer from a single pretrained checkpoint is architecturally sound
  (noise net is created fresh at fine-tune time) and was verified empirically
  before the original sweep (no return collapse at any K ∈ {1..16}, both envs).
- TrustFlow used each env's configured spo_clip_coef (Ant 0.01); no additional ε
  sweep was run for either method in E3 (equal treatment).
- An ad-hoc "clip_frac × K" statistic (an independence-assumption estimate of
  expected clipped-step count per trajectory) was proposed as an alternative way
  to show an increasing-with-K trend during rebuttal drafting. It is NOT used
  here: it already exceeds 1.0 at Walker2d K=16 in our own data (mathematically
  incoherent as a "fraction"), and a version of it presented for Walker2d did not
  match any run in this repository. `oob_frac_joint@τ` above is the rigorous
  replacement — a direct measurement, not an extrapolation from an independence
  assumption — and is fully traceable to `claude_results/e3_clip_vs_K/`.

## Implications for the rebuttal (suggested, pending author decision)

- **Lead with the concession, then the reconciliation, per CLAUDE.md's rebuttal
  rules:** "The reviewer is right that our released code's ratio becomes less
  likely to be clipped as K grows, because of an internal (K+1)·act_dim
  normalization. However, this normalization is not part of our theoretical
  objective (Eq. 7): measuring the paper's own, un-normalized joint likelihood
  ratio directly, we confirm it grows with K as the compounding mechanism
  predicts (Table RX: Ant τ=0.2 out-of-band fraction rises 0.51→0.76 from K=1 to
  16). We have added this diagnostic and will [fix/disclose] the normalization's
  effect on training explicitly in the revision."
- Do **not** claim "clip_frac increases with K" using the code's actual
  (normalized) `clip_frac` — that number decreases, verified twice now. Only the
  Eq.-7-faithful `oob_frac_joint@τ` increases.
- TrustFlow's penalty measurably tightens the raw ratio at every K (not just the
  normalized one) — a stronger, more paper-native version of the original
  salvage point ("TrustFlow beats ReinFlow at every matched K on Ant").
- The zero-noise/deterministic-eval and Kitchen/Square significance issues
  (E1/E8) are unaffected by this result.
