#!/bin/bash
# pi05_llbot_anchor_multi：多任务 Anchor 公平对照。
# 从多任务 LoRA 9999 初始化，数据与 9999 相同（bag1029_47 + bag1124），
# 冻结主干与 LoRA，只训练约 3.4 万参数的 instruction_anchor。
# 用法：在仓库根目录执行  sbatch jobs/train_llbot_anchor_multi_1gpu.slurm

#SBATCH --job-name=pi05_llbot_anchor_multi
#SBATCH --partition=a800p
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail

cd /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
mkdir -p logs checkpoints

export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:${LD_LIBRARY_PATH:-}
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONUNBUFFERED=1

echo "Job: ${SLURM_JOB_ID:-none}  Host: $(hostname)"
nvidia-smi

SRC=assets/pi05_llbot_multitask_lora/bag_multi
DST=assets/pi05_llbot_anchor_multi/bag_multi
if [ ! -f "$DST/norm_stats.json" ]; then
  echo "[1/2] copying norm stats: $SRC -> $DST"
  mkdir -p "$DST"
  cp "$SRC/norm_stats.json" "$DST/norm_stats.json"
else
  echo "[1/2] norm stats already exist: $DST/norm_stats.json"
fi

.venv/bin/python - <<'PY'
import openpi.training.config as c

cfg = c.get_config("pi05_llbot_anchor_multi")
print("anchor:", cfg.model.anchor)
print("weight_loader:", cfg.weight_loader.params_path)
print("multi_repo_ids:", tuple(cfg.data.multi_repo_ids))
PY

echo "[2/2] training pi05_llbot_anchor_multi"
.venv/bin/python scripts/train.py pi05_llbot_anchor_multi \
    --exp-name=llbot_anchor_multi_bag_multi \
    --overwrite \
    --no-wandb-enabled
