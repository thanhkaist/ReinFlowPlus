# E4 — TrustFlow penalty on DPPO

**VERDICT (null result on performance): swapping DPPO's clipped surrogate for the
TrustFlow quadratic penalty changes final return on none of the three tasks — Ant
4001.8±41.1 vs 3979.1±33.8, Walker2d 3650.0±58.9 vs 3632.5±80.9, Kitchen-Complete
4.00±0.00 vs 4.00±0.00 (3 seeds; every Δ within one seed-std; kitchen is at its 4.0
ceiling for both). E4 therefore does NOT support upgrading the claim from "improves
ReinFlow" to "improves multi-step generative policies in general". If anything, the
penalty slightly slows early learning on Kitchen and Ant (same endpoint, see fig1).
Do not cite E4 as a win in the rebuttal.**

What E4 *does* establish, honestly stated:

1. **The penalty is a drop-in replacement for DPPO's clip with equivalent performance
   and much stronger trust-region adherence.** At the same ε (=DPPO's own 0.01, no
   extra tuning for either side), the penalty drives the out-of-band fraction
   P(|r−1|>0.01) to ≈0 (Ant 0.047→0.000, Walker2d 0.028→0.000, Kitchen 0.171→0.014)
   and shrinks approx-KL by 7-10×, at no return cost. That answers R1 Q2 / R2 Q2's
   literal question — the objective is not ReinFlow-specific, it functions unchanged
   on a diffusion policy — but as a *compatibility* result, not a superiority result.
2. **Why the null is mechanistically consistent with E3, not contradictory:** DPPO's
   per-sample ratio covers ONE denoising step (subsampled), averaged over the action
   chunk — there is no K-fold ratio compounding inside DPPO's objective, and its
   measured ratio dispersion is small (locomotion oob 3-5%). TrustFlow's Ant gains in
   E3 appeared where joint-ratio dispersion was largest. Where clipping barely binds,
   replacing it changes little. Kitchen is the one env deep in the clipped regime
   (oob 0.17, early-training 0.60) — but it saturates at 4.0 under both objectives,
   so the ceiling masks any objective effect (consistent with E8's ceiling framing).

## Results

3 seeds {0,1,2}, 301 iterations (Ant/Walker2d ≈ 2.4e7 env steps — reduced from the
1001-iter default, matched across methods and disclosed; Kitchen 301 iters ≈ 9.6e6 is
its config default). ε identical for both objectives (DPPO's clip_ploss_coef = 0.01,
flat schedule); no ε sweep for either method (equal treatment). Final eval =
mean of last 3 eval iterations. Data: `claude_results/e4_dppo_penalty/summary.json`
(git-sha stamped); figures in `claude_results/e4_dppo_penalty/analysis/`; per-run
`train_log.csv` + resolved configs per `claude_results/e4_dppo_penalty/<env>/<method>/seed<k>/`.

### Final eval return (mean ± std over seeds)

| Env | DPPO (clip) | DPPO + TrustFlow penalty | Δ |
|---|---|---|---|
| Ant | 4001.8 ± 41.1 | 3979.1 ± 33.8 | −22.6 (n.s.) |
| Walker2d | 3650.0 ± 58.9 | 3632.5 ± 80.9 | −17.5 (n.s.) |
| Kitchen-Complete (0-4 tasks) | 4.00 ± 0.00 | 4.00 ± 0.00 | 0.00 (ceiling) |

### Saturated ratio statistics (last 100 train iters)

| Env | oob@0.01 clip | oob@0.01 penalty | KL clip | KL penalty |
|---|---|---|---|---|
| Ant | 0.047 | 0.000 | 1.8e-05 | 2.5e-06 |
| Walker2d | 0.028 | 0.000 | 1.4e-05 | 2.1e-06 |
| Kitchen-Complete | 0.171 | 0.014 | 1.1e-04 | 1.9e-05 |

oob@0.01 = P(|r−1| > 0.01) measured against the same fixed threshold (DPPO's ε) for
both methods — the honest replacement for "zero clip fraction" per E0.

## Implementation notes (for reproducibility)

- One-interface swap: `model/diffusion/diffusion_ppo.py`, constructor arg
  `trust_region_mode: "ppo" | "spo"` (`+model.trust_region_mode=spo`), penalty
  `Â·r − |Â|/(2ε)·(r−1)²` applied at exactly the granularity DPPO clips at
  (per subsampled denoising step, ratio averaged over the action chunk), ε = DPPO's
  per-denoising-index scheduled clip coef (flat 0.01 in these configs).
- Written from the objective definition, not by editing TrustFlow's flow-policy code.
  Unit tests `util/test_dppo_spo_loss.py`: identical loss/gradient at r=1; PPO
  gradient exactly 0 outside the band vs restoring gradient for the penalty.
- Pretrained DDPM checkpoints were absent on this machine; fetched via the repo's own
  `script/download_url.py` Drive links to the exact config paths.
- One run (walker2d/dppo_spo/seed0) hung at process exit after writing all 301
  iterations and its final eval; it was killed manually. Its data are complete and
  included; `status.log` shows a spurious FAILED line from the kill.

## Caveats

- 3 seeds; no significance test can rescue Δ's of ~20 against std's of ~40-80 — treat
  all locomotion deltas as noise.
- 301-iter budget for locomotion (⅓ of default). Early-training differences (penalty
  slower on Kitchen/Ant in iters ~20-100) are visible at this budget; endpoint
  equality might or might not persist at 1001 iters, but both methods got identical
  budgets.
- Kitchen uses the reinflow trainer copy (`_target_` override) so all runs share one
  instrumented code path; ant/walker configs already pointed there.

## Implications for the rebuttal (suggested, pending author decision)

- Answer R1 Q2 / R2 Q2 as: "the objective is not ReinFlow-specific — it drops into
  DPPO unchanged, matches its performance on Ant/Walker2d/Kitchen at matched ε and
  budget, and enforces the trust region far more tightly (oob ≈ 0, KL ÷ 7-10) — but we
  do not claim it improves DPPO: DPPO's per-step ratios rarely leave the clip band, so
  the failure mode TrustFlow targets is mild there."
- This pairs with E3's salvage: the penalty's advantage on ReinFlow tracks joint-ratio
  dispersion, which is large for flow chains and small for DPPO's per-step ratios.
  That is a coherent, honest mechanism story across both experiments.
