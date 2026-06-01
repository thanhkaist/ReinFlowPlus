# Inference Sampling Ablation

This directory contains utilities for evaluating how PPO ReFlow test-time
sampling strategies affect average episode reward.

The ablation compares:

- `standard`: sample one random initial latent and integrate the flow.
- `zero_latent`: start from a zero initial latent.
- `candidate_mean`: sample `N` candidates and average actions.
- `candidate_vote`: sample `N` candidates and choose the most central action.
- `candidate_logprob`: sample `N` candidates and choose the highest-logprob action.

The sweep runs 47 settings: 2 baselines plus 3 candidate-selection methods over
`N = 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024`.

## Checkpoints

Download the four ablation checkpoints from Google Drive:

https://drive.google.com/drive/folders/1pYfp5OFjOa3IymRWvj2dO15n2loXAkGH?usp=sharing

Place them into:

```text
checkpoint/inference_ablation/
  ant/best.pt
  hopper/best.pt
  walker2d/best.pt
  robomimic-can/best.pt
```

You can use a different location by passing `--checkpoint-dir` to the runner or
by setting `REINFLOW_ABLATION_CKPT_DIR`.

## Run

From the repository root:

```bash
bash script/inference/ablation/run_ablation.sh --env hopper --gpu 0
bash script/inference/ablation/run_ablation.sh --env ant --gpu 0
bash script/inference/ablation/run_ablation.sh --env walker2d --gpu 0
bash script/inference/ablation/run_ablation.sh --env robomimic-can --gpu 0
```

The runner sets `REINFLOW_DIR`, `REINFLOW_DATA_DIR`, `REINFLOW_LOG_DIR`,
`REINFLOW_ABLATION_CKPT_DIR`, and EGL-related GPU environment variables. Use
`--data-dir`, `--log-dir`, or `--checkpoint-dir` to override defaults.

Each run writes a resumable CSV inside the Hydra logdir:

```text
ablation_results_ant.csv
ablation_results_hopper.csv
ablation_results_walker2d.csv
ablation_results_robomimic_can.csv
```

## Plot

Plot explicit CSVs:

```bash
python script/inference/ablation/plot_ablation.py \
  --result-csv hopper=/path/to/ablation_results_hopper.csv \
  --result-csv walker2d=/path/to/ablation_results_walker2d.csv \
  --output-dir log/inference_ablation_plots
```

Or discover the newest `ablation_results_*.csv` files under a log root:

```bash
python script/inference/ablation/plot_ablation.py \
  --results-root log \
  --output-dir log/inference_ablation_plots
```

Use `--ylim LABEL:ymin:ymax` to adjust one plot without changing the data:

```bash
python script/inference/ablation/plot_ablation.py \
  --result-csv walker2d=/path/to/ablation_results_walker2d.csv \
  --ylim walker2d:4200:4600 \
  --output-suffix _midrange
```
