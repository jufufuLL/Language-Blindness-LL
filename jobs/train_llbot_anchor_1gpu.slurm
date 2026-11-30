#!/bin/bash
# pi05_llbot_anchor：stage-2 语言锚定训练（冻结主干，只训练 instruction anchor）
# 用法：在仓库根目录执行  sbatch jobs/train_llbot_anchor_1gpu.slurm
# 前置条件：
#   1) stage-1 全量微调 checkpoint 已存在（见 config 里的 weight_loader 路径）
#   2) 已把 norm stats 复制到 assets/pi05_llbot_anchor/bag1029
# 与 stage-1 的差异：配置名 pi05_llbot_anchor、exp-name llbot_anchor_bag1029、
# 学习率更高（只训约 3.4 万参数）、步数更少。

#SBATCH --job-name=pi05_llbot_anchor
#SBATCH --partition=a800p
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail

# 改成你自己的仓库绝对路径
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
mkdir -p logs checkpoints

export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:${LD_LIBRARY_PATH:-}
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONUNBUFFERED=1

echo "Job: $SLURM_JOB_ID  Host: $(hostname)"
nvidia-smi

.venv/bin/python scripts/train.py pi05_llbot_anchor \
    --exp-name=llbot_anchor_bag1029 \
    --overwrite \
    --no-wandb-enabled
