#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash script/inference/ablation/run_ablation.sh --env ENV [options]

ENV:
  ant | hopper | walker2d | robomimic-can

Options:
  --gpu N                 CUDA GPU index to use. Default: 0
  --checkpoint-dir PATH   Root containing ant/best.pt, hopper/best.pt,
                          walker2d/best.pt, robomimic-can/best.pt.
                          Default: ${REINFLOW_DIR}/checkpoint/inference_ablation
  --log-dir PATH          Root log directory. Default: ${REINFLOW_DIR}/log
  --data-dir PATH         Dataset / normalization root. Default: ${REINFLOW_DIR}/data
  --resume-log-dir PATH   Reuse a previous Hydra logdir and append missing CSV rows.
  --wandb-entity NAME     W&B entity. Default: ${REINFLOW_WANDB_ENTITY:-}
  --python PATH           Python executable. Default: python
  --dry-run               Print the command without executing it.
  -h, --help              Show this message.
EOF
}

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." >/dev/null 2>&1 && pwd)"
ENV_NAME=""
GPU="0"
PYTHON_BIN="${PYTHON:-python}"
CHECKPOINT_DIR="${REINFLOW_ABLATION_CKPT_DIR:-${REPO_DIR}/checkpoint/inference_ablation}"
LOG_DIR="${REINFLOW_LOG_DIR:-${REPO_DIR}/log}"
DATA_DIR="${REINFLOW_DATA_DIR:-${REPO_DIR}/data}"
WANDB_ENTITY="${REINFLOW_WANDB_ENTITY:-}"
RESUME_LOG_DIR=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env)
            ENV_NAME="$2"
            shift 2
            ;;
        --gpu)
            GPU="$2"
            shift 2
            ;;
        --checkpoint-dir)
            CHECKPOINT_DIR="$2"
            shift 2
            ;;
        --log-dir)
            LOG_DIR="$2"
            shift 2
            ;;
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --resume-log-dir)
            RESUME_LOG_DIR="$2"
            shift 2
            ;;
        --wandb-entity)
            WANDB_ENTITY="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${ENV_NAME}" ]]; then
    echo "--env is required." >&2
    usage >&2
    exit 2
fi

case "${ENV_NAME}" in
    ant)
        CONFIG_DIR="cfg/gym/finetune/ant-v2"
        CONFIG_NAME="ft_ppo_reflow_inference_mlp"
        CKPT_PATH="${CHECKPOINT_DIR}/ant/best.pt"
        ;;
    hopper)
        CONFIG_DIR="cfg/gym/finetune/hopper-v2"
        CONFIG_NAME="ft_ppo_reflow_inference_mlp"
        CKPT_PATH="${CHECKPOINT_DIR}/hopper/best.pt"
        ;;
    walker2d)
        CONFIG_DIR="cfg/gym/finetune/walker2d-v2"
        CONFIG_NAME="ft_ppo_reflow_inference_mlp"
        CKPT_PATH="${CHECKPOINT_DIR}/walker2d/best.pt"
        ;;
    robomimic-can)
        CONFIG_DIR="cfg/robomimic/finetune/can"
        CONFIG_NAME="ft_ppo_reflow_inference_mlp_img"
        CKPT_PATH="${CHECKPOINT_DIR}/robomimic-can/best.pt"
        ;;
    *)
        echo "Unsupported --env '${ENV_NAME}'." >&2
        usage >&2
        exit 2
        ;;
esac

if [[ -z "${WANDB_ENTITY}" ]]; then
    WANDB_ENTITY="aimrl"
fi

if [[ ${DRY_RUN} -eq 0 && ! -f "${CKPT_PATH}" ]]; then
    echo "Checkpoint not found: ${CKPT_PATH}" >&2
    echo "Download checkpoints and place them under ${CHECKPOINT_DIR} before running." >&2
    exit 1
fi

export REINFLOW_DIR="${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export REINFLOW_ABLATION_CKPT_DIR="${CHECKPOINT_DIR}"
export REINFLOW_DATA_DIR="${DATA_DIR}"
export REINFLOW_LOG_DIR="${LOG_DIR}"
export REINFLOW_WANDB_ENTITY="${WANDB_ENTITY}"
export D4RL_SUPPRESS_IMPORT_ERROR="${D4RL_SUPPRESS_IMPORT_ERROR:-1}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export EGL_DEVICE_ID="${GPU}"
export MUJOCO_EGL_DEVICE_ID="${GPU}"

cd "${REPO_DIR}"

CMD=(
    "${PYTHON_BIN}" "script/run.py"
    "--config-dir=${CONFIG_DIR}"
    "--config-name=${CONFIG_NAME}"
    "base_policy_path=${CKPT_PATH}"
    "device=cuda:${GPU}"
    "sim_device=cuda:${GPU}"
)

if [[ -n "${RESUME_LOG_DIR}" ]]; then
    CMD+=("logdir=${RESUME_LOG_DIR}")
fi

echo "Running ${ENV_NAME} inference ablation on GPU ${GPU}"
echo "Checkpoint: ${CKPT_PATH}"
if [[ ${DRY_RUN} -eq 1 ]]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

"${CMD[@]}"
