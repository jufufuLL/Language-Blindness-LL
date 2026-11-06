#!/bin/bash
# pi05_llbot_lora 低显存 LoRA 微调（单卡 A800），复用 pi05_llbot 的数据与归一化统计量
# 用法：在仓库根目录执行  sbatch jobs/train_llbot_lora_1gpu.slurm
# 提交前先建好日志目录：mkdir -p logs
# 与全量版差异仅两处：训练配置名 pi05_llbot_lora、exp-name llbot_lora_bag1029

#SBATCH --job-name=pi05_llbot_lora
#SBATCH --partition=a800p
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                # 必须与 config 里 fsdp_devices=1 一致
#SBATCH --cpus-per-task=10          # 账户上限 cpu=10（超了会一直 PENDING: AssocGrpCpuLimit）
#SBATCH --mem=100G                  # 账户上限 100G；LoRA 每份 ckpt≈15G，存盘余量充足
#SBATCH --time=12:00:00             # 8000 步，按 batch=32 约 3s/step 估算 ≈7h，留足余量
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail

# data_loader 用 Path.cwd() 找 datasets/<repo_id>，必须 cd 到仓库根目录
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
mkdir -p logs checkpoints

# torchcodec 需要 FFmpeg 共享库（集群没有 ffmpeg 模块）
export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:${LD_LIBRARY_PATH:-}
# 单卡独占，尽量吃满显存（LoRA 实际占用约 24–35GB）
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export PYTHONUNBUFFERED=1

echo "Job: $SLURM_JOB_ID  Host: $(hostname)"
nvidia-smi

.venv/bin/python scripts/train.py pi05_llbot_lora \
    --exp-name=llbot_lora_bag1029_47 \
    --resume \
    --no-wandb-enabled
    #--overwrite \
    #--num-train-steps=20001 \
    