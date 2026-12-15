#!/bin/bash
# LLbot π0.5 全量微调 checkpoint 的 WebSocket 推理服务（常驻）
# 用法：在仓库根目录执行   sbatch jobs/serve_llbot.slurm
# 想换 checkpoint：改下面的 CKPT_DIR（例如 6000/8000/9999）
# 停止服务：scancel <作业号>

#SBATCH --job-name=pi05_llbot_serve
#SBATCH --partition=a800p
#SBATCH --gres=gpu:1                # 推理单卡即可（约 10GB 显存）
#SBATCH --cpus-per-task=10           # 账户上限
#SBATCH --mem=100G                   # 账户上限
#SBATCH --time=24:00:00              # 到点会被 Slurm 杀掉，需要重新提交
#SBATCH --output=logs/serve_%j.out
#SBATCH --error=logs/serve_%j.err

set -euo pipefail

# 默认服务本次多任务 LoRA（bag1029_47 + bag1124）。换模型时可用环境变量覆盖，例如：
#   CKPT_DIR=checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/7500 \
#   sbatch jobs/serve_llbot.slurm
REPO_DIR=${REPO_DIR:-/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL}
CKPT_DIR=${CKPT_DIR:-checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999}
CONFIG_NAME=${CONFIG_NAME:-pi05_llbot_multitask_lora}
PORT=${PORT:-5927}

cd "$REPO_DIR"
mkdir -p logs

export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:${LD_LIBRARY_PATH:-}
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
export PYTHONUNBUFFERED=1

echo "Job: $SLURM_JOB_ID  Host: $(hostname)  IP: $(hostname -I)"
echo "Checkpoint: $CKPT_DIR"
nvidia-smi

# 注意：tyro 的参数归属是"作用于其前面紧跟的子命令"，所以顶层参数 --port 必须写在
# 子命令 policy:checkpoint 之前，否则会报 "Unrecognized options: --port"。
.venv/bin/python scripts/serve_policy.py \
    --port "$PORT" \
    policy:checkpoint \
    --policy.config="$CONFIG_NAME" \
    --policy.dir="$CKPT_DIR"
