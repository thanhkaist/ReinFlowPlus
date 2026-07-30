# E3 — Clip fraction vs denoising steps K

**VERDICT (negative for the paper's motivation): at matched budget (2.4e7 steps), K=1-2
matches or beats our default K=4 on final return — Walker2d is flat in K, and on Ant
return *decreases* monotonically with K (K=2: 4299 vs K=16: 3239 for ReinFlow). Moreover,
the training-time clip fraction *falls* with K rather than growing (0.35→0.08 Walker2d,
0.15→0.01 Ant), because ReinFlow normalizes log-ratios by the denoising horizon. R2's
premise ("reducing K alleviates clipping") is empirically TRUE in this codebase, and
"small K trades away performance" is NOT supported at this budget. The paper's
clipping-compounds-with-K narrative does not survive this experiment as stated.**

What *does* survive, and what the rebuttal can honestly say:

1. **The compounding mechanism is real at the chain level and cleanly quantitative:**
   the un-normalized joint-chain Var[log r] grows ≈ linearly in K — ≈0.28·K on Walker2d
   (0.34, 0.63, 1.00, 2.08, 4.47 at K=1,2,4,8,16) and ≈0.12·K on Ant. This is the one-line
   mechanism statement the paper currently only asserts. But ReinFlow's trainer divides
   log-ratios by (K+1)·act_dim and clamps logprobs to [-1,1], which *neutralizes* the
   compounding at the loss level — so the mechanism does not translate into more clipping
   at larger K.
2. **TrustFlow beats ReinFlow at every matched K on Ant, including K=1** (4371 vs 4224 at
   K=1; 4517 vs 4131 at K=4; 4040 vs 3239 at K=16). The advantage of the quadratic penalty
   is therefore *not* explained by "clipping grows with K" — it helps even where clipping
   is mildest. This decouples the method's empirical value from the broken motivation, and
   is the honest way to answer R2: concede the premise, keep the method, fix the mechanism
   story (largest gain at K=16: +801, where joint-ratio dispersion is largest).

## Results

All numbers: 3 seeds {0,1,2}, 301 iterations ≈ 2.4e7 env steps (reduced, disclosed;
paper budget is 7.2e7), zero-noise final eval, mean ± std over seeds.
Data: `claude_results/e3_clip_vs_K/summary.json`; figures in
`claude_results/e3_clip_vs_K/analysis/`; raw per-iteration CSVs per run.

### Final return vs K

| K | Walker2d ReinFlow | Ant ReinFlow | Ant TrustFlow |
|---|---|---|---|
| 1 | 4041 ± 44 | 4224 ± 43 | 4371 ± 37 |
| 2 | 4197 ± 205 | 4299 ± 112 | — |
| 4 | 4128 ± 101 | 4131 ± 87 | **4517 ± 32** |
| 8 | 4067 ± 29 | 3916 ± 68 | — |
| 16 | 4050 ± 114 | 3239 ± 57 | 4040 ± 84 |

### Ratio statistics vs K (ReinFlow, saturated = last 100 iters)

| K | clip_frac W2d | clip_frac Ant | Var[log r]_joint W2d | Var[log r]_joint Ant |
|---|---|---|---|---|
| 1 | 0.349 ± 0.004 | 0.145 ± 0.001 | 0.34 | 0.20 |
| 2 | 0.308 ± 0.003 | 0.074 ± 0.001 | 0.63 | 0.25 |
| 4 | 0.214 ± 0.002 | 0.042 ± 0.000 | 1.00 | 0.46 |
| 8 | 0.142 ± 0.007 | 0.024 ± 0.001 | 2.08 | 0.94 |
| 16 | 0.080 ± 0.001 | 0.013 ± 0.001 | 4.47 | 1.90 |

clip_frac = P(|r−1| > ε), ε=0.01, on the horizon-normalized ratio the loss actually uses
(identical to oob_frac@0.01; oob at 0.05/0.1/0.2 is ≈0 everywhere for the normalized
ratio). K=4 Walker2d (0.214) reproduces Figure 4's ~0.2-0.25 — but the *trend* across K
is the opposite of what the paper's narrative implies.

## Caveats (state these wherever E3 is cited)

- **Budget:** 301 iters ≈ 2.4e7 steps, one third of the paper's 7.2e7. The Ant K=16
  decline could partially reflect slower optimization at high K rather than a worse
  asymptote; the K-ordering at matched budget is nevertheless as reported. If a reviewer
  runs this, they will see the same thing.
- 3 seeds (CLAUDE.md rule 5 permits 3 with disclosure; sweep = 24 GPU-h).
- Zero-shot K-transfer from a single pretrained checkpoint is architecturally sound (noise
  net is created fresh at fine-tune time) and was verified empirically before the sweep
  (no return collapse at any K ∈ {1..16}, both envs).
- TrustFlow used each env's configured spo_clip_coef (Ant 0.01); no additional ε sweep was
  run for either method in E3 (equal treatment).

## Implications for the rebuttal (suggested, pending author decision)

- Concede R2 Q1 directly: "The reviewer is right: at matched budget, reducing K both
  reduces clipping and does not hurt (Walker2d) or improves (Ant) ReinFlow's return."
- Reframe the contribution: TrustFlow's penalty outperforms clipping at *every* K on Ant
  (+147 to +801), i.e., its value does not rest on the high-K clipping story; and the
  Var[log r] ∝ K measurement gives the compounding claim a precise, honest form.
- The zero-noise/deterministic-eval and Kitchen/Square significance issues (E1/E8) are
  unaffected by this result.
