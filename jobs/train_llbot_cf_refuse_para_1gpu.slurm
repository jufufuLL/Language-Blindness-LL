#!/bin/bash
# pi05_llbot_cf_refuse_para：在 refusal 5999 之上加入训练期改写（paraphrase）增强，
# 让模型对同一任务的不同中文表述都能正确执行/拒绝。仍然只训练 DIM。
# 用法：在仓库根目录执行  sbatch jobs/train_llbot_cf_refuse_para_1gpu.slurm

#SBATCH --job-name=pi05_llbot_cf_refuse_para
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
DST=assets/pi05_llbot_cf_refuse_para/bag_multi
if [ ! -f "$DST/norm_stats.json" ]; then
  echo "[1/2] copying norm stats: $SRC -> $DST"
  mkdir -p "$DST"
  cp "$SRC/norm_stats.json" "$DST/norm_stats.json"
else
  echo "[1/2] norm stats already exist: $DST/norm_stats.json"
fi

.venv/bin/python - <<'PY'
import openpi.training.config as c

cfg = c.get_config("pi05_llbot_cf_refuse_para")
print("paraphrases:", {k: len(v) for k, v in cfg.data.paraphrases.items()})
print("counterfactual:", cfg.counterfactual)
print("weight_loader:", cfg.weight_loader.params_path)
PY

echo "[2/2] training pi05_llbot_cf_refuse_para"
.venv/bin/python scripts/train.py pi05_llbot_cf_refuse_para \
    --exp-name=llbot_cf_refuse_para_bag_multi \
    --overwrite \
    --no-wandb-enabled
