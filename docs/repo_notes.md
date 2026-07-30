# Repo notes (recorded during E3 Phase 0 recon, 2026-07-25)

## Entrypoints

- **Train (fine-tune)**: `script/run.py --config-path=<abs path to cfg dir> --config-name=ft_ppo_reflow_mlp <overrides>`.
  Hydra resolves `--config-path` relative to `script/`, so pass absolute paths.
  Agent class: `agent/finetune/reinflow/train_ppo_flow_agent.py` (`TrainPPOFlowAgent`,
  subclass of `TrainPPOAgent` in `agent/finetune/reinflow/train_ppo_agent.py`).
- **Eval from checkpoint**: `agent/eval/eval_reflow_agent.py` (`EvalReFlowAgent`) via
  `cfg/gym/eval/<env>/eval_reflow_mlp.yaml`. Supports `denoising_step_list=[...]` to sweep K
  in one run; writes `eval_statistics.npz` per run. `load_ema=True` for pretrained checkpoints.
- Device selection: pass `device=cuda:N` (and `sim_device=null` to force osmesa / no EGL GPU).

## Loss / objective

- All objective variants live in one interface: `PPOFlow.loss()` in
  `model/flow/ft_ppo/ppoflow.py` (`trust_region_mode: "ppo" | "spo" | "aspo"`,
  selected via `cfg.train.trust_region_mode`).
  - `ppo` (= ReinFlow): clipped surrogate at `ppoflow.py` (search `trust_region_mode == "ppo"`).
  - `spo` (= TrustFlow penalty): `Â·r − |Â|/(2ε)·(r−1)²` with `ε = cfg.train.spo_clip_coef`.
  - `aspo`: PPO for Â>0, quadratic penalty for Â<0.
- Log importance ratios are **normalized** by denoising horizon (K, +1 with initial
  stochasticity) and by `act_dim_total` (`normalize_denoising_horizon` /
  `normalize_act_space_dim`, both True in `TrainPPOFlowAgent`), and logprobs are clamped to
  `[logprob_min, logprob_max] = [-1, 1]`. Any cross-K comparison of ratio statistics must
  undo this — see `var_log_r_joint` in `util/ratio_metrics.py`.

## K (denoising steps)

- `denoising_steps` in finetune configs → `model.inference_steps`; `ft_denoising_steps`
  controls from which step exploration noise is learned. Defaults: K=4 for both
  `walker2d-v2` and `ant-v2` finetune configs.
- The pretrained ReFlow checkpoint stores only the continuous-time velocity field
  (`FlowMLP`, sinusoidal time embedding). The exploration noise net (`NoisyFlowMLP`) is
  created fresh at fine-tune time (`PPOFlow.init_actor_ft`). **K can therefore be varied
  freely at fine-tune time from one pretrained checkpoint** (verified empirically zero-shot,
  K ∈ {1,2,4,8,16}: no collapse on Walker2d or Ant; see docs/e3_clip_vs_K.md).

## Checkpoints (pretrained ReFlow)

- Walker2d: `log/gym/pretrain/walker2d-v2/ReFlow/2025-02-06_01-39-14_D4RL/checkpoint/state_80.pt`
- Ant: `log/gym/pretrain/ant-v2/ReFlow/2025-03-29_19-23-57_D4RL_42/checkpoint/state_50.pt`
  (env `ant-medium-expert-v2`). The `cfg/gym/finetune/ant-v0` config points to a checkpoint
  that does not exist on disk — use `ant-v2`.

## Logging

- Trainer writes `result.pkl` (list of per-itr dicts) + wandb. As of E3 Phase 1 it also
  writes `train_log.csv` per iteration (return, clip_frac, oob_frac@{0.01,0.05,0.1,0.2},
  var_log_r, mean_abs_log_r, var_log_r_joint, kl, entropy, ...). Metrics implemented in
  `util/ratio_metrics.py`, unit tests in `util/test_ratio_metrics.py`.
- Every 10th iteration (`val_freq`) is an eval iteration (`is_eval=1` in the CSV, no ratio
  metrics that row).

## DPPO (recorded during E4, 2026-07-25)

- DPPO's clipped surrogate: `model/diffusion/diffusion_ppo.py` — surrogate now factored
  into `ppo_clip_pg_loss()` / `spo_penalty_pg_loss()` (E4 swap), selected by constructor
  arg `trust_region_mode: "ppo" | "spo"` (override `+model.trust_region_mode=spo`).
  Ratios are per (sample, subsampled denoising step), logprobs clamped to [-5, 2] then
  averaged over (reward_horizon=4, act_dim) — so DPPO's ratio is also normalized, by
  chunk dims (not by K: each sample is ONE denoising step). Clip coef is scheduled per
  denoising index (`clip_ploss_coef_base` → `clip_ploss_coef`, exp rate 3) but flat 0.01
  in our gym configs since base == coef. `spo_clip_coef=None` → penalty ε = the same
  scheduled clip coef (fully matched, no extra tuning).
- Trainers: two copies of `TrainPPODiffusionAgent` — `agent/finetune/reinflow/` (used by
  ant-v2/walker2d-v2 configs, instrumented with train_log.csv in E4) and
  `agent/finetune/dppo/` (used by kitchen configs; for E4 we override `_target_` to the
  reinflow one). Unit tests: `util/test_dppo_spo_loss.py`.
- DDPM pretrained checkpoints were missing on disk; downloaded via the Google Drive links
  in `script/download_url.py` (walker2d state_60.pt, ant state_20.pt D4RL,
  kitchen-complete state_8000.pt) to the exact paths the finetune configs reference.
- Throughput (RTX 5090): walker ~29.5 s/iter solo, kitchen ~25; ant ~43-47 s/iter at
  3 jobs/GPU. VRAM ~1.7 GB/job. K=20, ft_denoising_steps=10.

## Performance gotcha (found during E3 sweep launch)

`script/set_path.sh` appends `CUDA_LAUNCH_BLOCKING=1` and `TORCH_USE_CUDA_DSA=1` to
`~/.bashrc` ("verbose debugging"). These serialize every CUDA kernel launch: with 2
training jobs sharing a GPU we measured ~85-90 s/iter vs ~17 s/iter without them (Ant,
K=16). Any training script must `unset CUDA_LAUNCH_BLOCKING TORCH_USE_CUDA_DSA` first —
`claude_results/e3_clip_vs_K/worker.sh` does. Single-job timings taken with the flag set
(early calibration) are pessimistic.
