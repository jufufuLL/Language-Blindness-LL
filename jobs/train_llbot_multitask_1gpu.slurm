#!/bin/bash
# pi05_llbot_multitask_lora：bag1029_47（笔→笔筒，已剔除坏数据）+ bag1124（杯子→盘子）多任务 LoRA
# 目的：让语言指令真正区分两种行为，验证微调后语言通路是否还能用。
# 用法：在仓库根目录执行  sbatch jobs/train_llbot_multitask_1gpu.slurm
# 前置：仓库根目录下有 datasets/bag1029_47 与 datasets/bag1124（当前已软链到 LL_openpi_1014/datasets）。

#SBATCH --job-name=pi05_llbot_multitask
#SBATCH --partition=a800p
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail

# 多任务代码在这个仓库；data_loader 按 Path.cwd()/datasets 查找数据
cd /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
mkdir -p logs checkpoints

export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:${LD_LIBRARY_PATH:-}
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONUNBUFFERED=1

echo "Job: $SLURM_JOB_ID  Host: $(hostname)"
nvidia-smi

# 0) 先确认两个数据集能正确拼接，并打印各自长度
.venv/bin/python - <<'PY'
import openpi.training.config as c
from openpi.training import data_loader

cfg = c.get_config("pi05_llbot_multitask_lora")
dc = cfg.data.create(cfg.assets_dirs, cfg.model)
print("repo_id:", dc.repo_id, "asset_id:", dc.asset_id, "multi:", tuple(dc.multi_repo_ids))
ds = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
print("dataset length:", len(ds))
print("sub lengths:", [len(d) for d in ds.datasets])
PY

# 1) 合并两个任务后重新计算归一化统计量（只需算一次）
STATS=assets/pi05_llbot_multitask_lora/bag_multi/norm_stats.json
if [ ! -f "$STATS" ]; then
  echo "[1/2] computing norm stats for bag1029 + bag1124"
  .venv/bin/python scripts/compute_norm_stats.py --config-name=pi05_llbot_multitask_lora
else
  echo "[1/2] norm stats already exist: $STATS"
fi

# 2) 多任务 LoRA 训练
echo "[2/2] training pi05_llbot_multitask_lora"
.venv/bin/python scripts/train.py pi05_llbot_multitask_lora \
    --exp-name=llbot_multitask_lora_bag1029_1124 \
    --overwrite \
    --no-wandb-enabled
