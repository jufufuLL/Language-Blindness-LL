#!/bin/bash
# pi05_llbot 全量微调（单卡 A800）
# 用法：在仓库根目录执行  sbatch jobs/train_llbot_1gpu.slurm
# 提交前先建好日志目录：mkdir -p logs

#SBATCH --job-name=pi05_llbot_ft
#SBATCH --partition=a800p
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                # 必须与 config 里 fsdp_devices=1 一致
#SBATCH --cpus-per-task=10           # 账户上限 cpu=10（超了会一直 PENDING: AssocGrpCpuLimit）
#SBATCH --mem=100G               # 账户上限 100G；checkpoint 存盘需要把 ~37G 数组搬到主机内存
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail

# data_loader 用 Path.cwd() 找 datasets/<repo_id>，必须 cd 到仓库根目录
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
mkdir -p logs checkpoints

# torchcodec 需要 FFmpeg 共享库（集群没有 ffmpeg 模块）
export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:${LD_LIBRARY_PATH:-}
# 单卡独占，尽量吃满显存
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONUNBUFFERED=1

echo "Job: $SLURM_JOB_ID  Host: $(hostname)"
nvidia-smi

.venv/bin/python scripts/train.py pi05_llbot \
    --exp-name=llbot_ft_bag1029 \
    --overwrite \
    --no-wandb-enabled
