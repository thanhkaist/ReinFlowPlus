# E2 (step 4) — Uniform-penalty ablation: is the |Â| weighting load-bearing?

**VERDICT (positive — this is the ablation that defends Eq. 11): removing the
per-sample |Â| scaling from the TrustFlow penalty (replacing |Â|/(2ε) with
λ/(2ε), λ = batch-mean |Â|, so average penalty strength is preserved) costs
−259 on Ant (4517±32 → 4259±98) and −1540 on Walker2d (3850±160 → 2310±299);
seed ranges do not overlap on either env. Moreover the uniform penalty is WORSE
than ReinFlow's clip on Walker2d (2310 vs 4128 from E3) — i.e. a plain quadratic
ratio penalty is not by itself a good objective for flow fine-tuning; the
advantage-adaptive weighting is what buys the gains. If E2 step 1 concludes that
Eq. 11 is identical to SPO's published loss, this ablation is the empirical
content of the contribution on flow policies; if it differs in the |Â| scaling,
this shows that difference matters.**

## Setup

- New mode `trust_region_mode: spo_uniform` in `PPOFlow.loss()`
  (`model/flow/ft_ppo/ppoflow.py`, branch next to "spo"): objective
  `Â·r − λ/(2ε)·(r−1)²` with λ = `advantages.abs().mean().detach()` per minibatch.
  λ = batch-mean |Â| makes the *average* penalty magnitude identical to full
  TrustFlow; only the per-sample adaptivity is removed. Property-checked: gradients
  identical to full TrustFlow when |Â| is constant across the batch, different when
  it varies.
- Envs/budget: Ant + Walker2d, K=4, 301 iters (≈2.4e7 steps, E3's disclosed reduced
  budget), 3 seeds {0,1,2}, ε = each env's config default (ant 0.01, walker 0.1) —
  identical for both arms. The full-TrustFlow Ant arm reuses E3's `trustflow_K4`
  runs (identical config/seeds/budget); Walker2d got both arms fresh.
- Data: `claude_results/e2_uniform_ablation/` + E3's `ant/trustflow_K4`; wandb
  project `claude-e2-uniform-ablation`. 9 new runs, 0 failures.

## Results (final eval return, zero-noise, mean ± std over 3 seeds)

| Env | full TrustFlow (|Â|-weighted) | uniform penalty (λ=E|Â|) | Δ(uniform−full) | ReinFlow clip (E3, ref) |
|---|---|---|---|---|
| Ant | 4517.3 ± 32.4 (4472-4543) | 4258.5 ± 98.0 (4150-4387) | **−258.8** | 4131 ± 87 |
| Walker2d | 3850.0 ± 159.5 (3646-4035) | 2310.3 ± 298.6 (1910-2627) | **−1539.7** | 4128 ± 101 |

Saturated KL (ant): full 4.4e-06 vs uniform 6.9e-06 — the uniform penalty holds the
trust region slightly less tightly at equal average strength.

## Reading

1. Advantage-adaptive weighting is necessary, not cosmetic: with it removed the
   penalty loses to the clipped surrogate on Walker2d outright.
2. Mechanism intuition (for the rebuttal text): |Â| scaling lets low-advantage
   samples move freely while pinning the ratio precisely where the policy-gradient
   signal is largest — a per-sample trust region. A uniform penalty either
   over-constrains informative samples or under-constrains noisy ones; on Walker2d
   (ε=0.1) it under-constrains and collapses.
3. Caveats: 2 envs, 3 seeds, reduced budget (disclosed); λ choice is batch-mean |Â|
   (the natural strength-matched ablation) — a swept-constant-λ variant was not run
   (equal treatment: neither arm got extra tuning).

## Rebuttal use (R2 W1 / R3 W1, with E2 step 1's diff)

"Ablating the advantage-adaptive weight (new Table RX: λ/(2ε)(r−1)² with λ=E|Â|,
matched average strength) costs −259 on Ant and −1540 on Walker2d — below the
clipped baseline on the latter. The per-sample |Â| trust region is the operative
component of Eq. 11 on flow policies."
