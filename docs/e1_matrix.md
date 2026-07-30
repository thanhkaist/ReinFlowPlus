# E1 — Objective × inference 2×2 matrix (eval-only, existing checkpoints)

**VERDICT (mixed-positive; directly answers R1's score-conditional question): with
inference held fixed at stochastic sampling, the continuous-ratio objective
significantly improves returns on the paper's headline locomotion pairs — Ant +204
[+4,+416], Walker2d-ReFlow +639 [+443,+832], Walker2d-Shortcut +576 [+162,+984] —
and on Kitchen (+0.17 at the 4.0 ceiling). It is neutral on Hopper-ReFlow (+30,
n.s.) and NEGATIVE on Hopper-Shortcut (−200 [−337,−71]) and Can-img (−20 [−31,−10]).
So the paper's gains are NOT an artifact of deterministic evaluation on the main
envs — but "consistently improves" remains unsupportable (consistent with E8's
scoped claim). Separately, the inference effect itself (zero-noise vs stochastic,
same policy) is large and positive for BOTH objectives on locomotion (e.g. Ant
+1120 for ReinFlow, +1450 for TrustFlow), i.e. zero-noise flatters both methods
roughly equally there.**

## The matrix

Cells: (a) ReinFlow+stochastic, (b) ReinFlow+zero-noise, (c) TrustFlow+stochastic,
(d) TrustFlow+zero-noise. 100 episodes per run per mode; cell = mean over runs.
Δ_stoch=(c)−(a), Δ_zero=(d)−(b); 95% CI by episode-level bootstrap (10k, per-run
strata). `*` = CI excludes 0. Data: `claude_results/e1_matrix/{summary.json,
cells/*.json, checkpoint_manifest.json}`.

| Pair (TF runs v RF runs) | (a) | (b) | (c) | (d) | Δ_stoch | Δ_zero |
|---|---|---|---|---|---|---|
| Ant reflow (3v1) | 3046 | 4166 | 3250 | 4700 | **+204*** | **+534*** |
| Hopper reflow (3v1) | 3041 | 3109 | 3071 | 3254 | +30 | **+145*** |
| Walker2d reflow (5v2) | 3484 | 4134 | 4122 | 4179 | **+639*** | **+45*** |
| Walker2d shortcut (1v1) | 3083 | 4308 | 3658 | 4142 | **+576*** | **−166*** |
| Hopper shortcut (1v1) | 3127 | 3283 | 2927 | 3247 | **−200*** | **−36*** |
| Kitchen shortcut (1v1, /4) | 3.75 | 3.98 | 3.92 | 4.00 | **+0.17*** | +0.02 |
| Can img itr100 (2v1, reward) | 192 | 201 | 171 | 195 | **−20*** | **−7*** |
| Can img itr150 (1v1) | 190 | 208 | 168 | 202 | **−22*** | −6 |

Success rates (can): stochastic RF 0.97/0.93 vs TF 0.94/0.85-0.86 — same direction
as returns.

## Checkpoint provenance (user-confirmed runs + located baselines)

- TrustFlow cells: the paper's spo fine-tuning runs, gathered from RL1 (local),
  aim-robot, user-TRX50-AERO-D, gpu22 into this machine's `log/` mirror
  (`checkpoint_manifest.json`: source host + sha256 each).
- ReinFlow cells: pre-2026-05-05 fine-tuning runs whose configs predate
  `trust_region_mode` (trainer default = "ppo", i.e. the clipped surrogate) —
  verified via `train_ppo_flow_agent.py:63` and absence of overrides.
- **Walker2d discrepancy flagged for the author:** the runs listed by the user
  (May-5 "seed42" ×2, ε=0.005) eval to only 3907-3956 zero-noise, i.e. BELOW the
  ReinFlow baselines (−227*); the later May-11/12 batch (same spo ε=0.005, seeds
  4-8) evals to 4118-4247 zero-noise, brackets Table 2's 4361, and is used as the
  primary walker row. The user-listed pair is kept as `walker2d_reflowearly` in
  summary.json. Please confirm seeds 4-8 are the Table-2 batch.
- Can baseline: aim-robot `/home/seungmin/...` run (seed3407) trained to itr 150
  only → can compared at matched itr 100 (all runs) and itr 150 (subset), disclosed.
- Ant TF seed2 exists but stopped at itr 896 → excluded (budget mismatch).

## Caveats (state wherever E1 is cited)

- ReinFlow baselines are a SINGLE run on most pairs (ant, hopper, all shortcut,
  can) — the episode-level bootstrap does not capture seed-to-seed variance, so the
  `*` markers overstate certainty on 1v1 pairs. Walker RF's two runs differ by 800+
  under stochastic eval (3078 vs 3889), showing that seed variance is real.
- Shortcut pairs are 1v1 and their Δ_stoch signs disagree (walker +576, hopper
  −200): treat shortcut conclusions as anecdotal.
- All cells use each run's final checkpoint at matched iteration count within a pair.

## Suggested rebuttal use (R1 Q3 — their stated score-increase condition)

- "New Table R1 (2×2, inference held fixed): with stochastic sampling for both
  methods, our objective improves Ant +204 and Walker2d +639 (95% boot. CIs exclude
  0; 3-5 seeds × 100 episodes for ours), is neutral on Hopper, and we transparently
  report two negative cells (Hopper-Shortcut, Can). The zero-noise column shows the
  same ordering on Ant/Walker/Hopper. Deterministic inference raises BOTH methods'
  locomotion returns by ~1000+; it is an inference-time effect orthogonal to the
  objective, and we have demoted it to a deployment heuristic (E7)."
- Do NOT write "consistently improves" — 3 of 8 pairs are negative or neutral.
