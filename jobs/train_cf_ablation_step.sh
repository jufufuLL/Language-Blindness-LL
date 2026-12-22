#!/bin/bash
# 通用单卡训练 step（供消融/多 seed 队列调用）。
# 环境变量：CONFIG（必填）、EXP_NAME（必填）、SEED（可选，覆盖 config.seed）。
set -euo pipefail

REPO=/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
cd "$REPO"
mkdir -p logs checkpoints

export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:${LD_LIBRARY_PATH:-}
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONUNBUFFERED=1

CONFIG=${CONFIG:?CONFIG is required}
EXP_NAME=${EXP_NAME:?EXP_NAME is required}
SEED=${SEED:-}

SRC=assets/pi05_llbot_multitask_lora/bag_multi/norm_stats.json
DST=assets/${CONFIG}/bag_multi/norm_stats.json
if [ ! -f "$DST" ]; then
  echo "[step] copying norm stats: $SRC -> $DST"
  mkdir -p "$(dirname "$DST")"
  cp "$SRC" "$DST"
fi

echo "[step] $(date '+%F %T') config=${CONFIG} exp=${EXP_NAME} seed=${SEED:-default} host=$(hostname) job=${SLURM_JOB_ID:-none}"
nvidia-smi

ARGS=(scripts/train.py "$CONFIG" "--exp-name=${EXP_NAME}" --overwrite --no-wandb-enabled)
if [ -n "$SEED" ]; then
  ARGS+=("--seed=${SEED}")
fi
echo "[step] .venv/bin/python ${ARGS[*]}"
.venv/bin/python "${ARGS[@]}"
