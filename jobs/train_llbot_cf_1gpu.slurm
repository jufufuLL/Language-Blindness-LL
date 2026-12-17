#!/bin/bash
# pi05_llbot_cf：从双任务 LoRA checkpoint 出发，冻结主干与 LoRA，只训练
#   - DIM（Direct Instruction Modulation，直接指令调制）
#   - CIR（Counterfactual Instruction Ranking，换指令排序损失）
#   - prompt dropout（为推理期 CFG 准备无条件分支）
# 目的：不采新数据，先验证“直接语言通道”能否把语言通路重新激活。
# 用法：在仓库根目录执行  sbatch jobs/train_llbot_cf_1gpu.slurm

#SBATCH --job-name=pi05_llbot_cf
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

echo "Job: $SLURM_JOB_ID  Host: $(hostname)"
nvidia-smi

# 1) 复用多任务训练的归一化统计量，避免重复计算
SRC=assets/pi05_llbot_multitask_lora/bag_multi
DST=assets/pi05_llbot_cf/bag_multi
if [ ! -f "$DST/norm_stats.json" ]; then
  echo "[1/2] copying norm stats: $SRC -> $DST"
  mkdir -p "$DST"
  cp "$SRC/norm_stats.json" "$DST/norm_stats.json"
else
  echo "[1/2] norm stats already exist: $DST/norm_stats.json"
fi

# 0) 确认双数据集、反事实映射和 DIM 配置都能正确加载
.venv/bin/python - <<'PY'
import openpi.training.config as c
from openpi.training import data_loader

cfg = c.get_config("pi05_llbot_cf")
dc = cfg.data.create(cfg.assets_dirs, cfg.model)
print("repo_id:", dc.repo_id, "asset_id:", dc.asset_id, "multi:", tuple(dc.multi_repo_ids))
print("negative_prompt_mapping:", cfg.data.negative_prompt_mapping)
print("counterfactual:", cfg.counterfactual)
print("lang_cond:", cfg.model.lang_cond)
ds = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
print("dataset length:", len(ds))
print("sub lengths:", [len(d) for d in ds.datasets])
PY

# 2) 训练（首次跑用 --overwrite；要续训改成 --resume）
echo "[2/2] training pi05_llbot_cf (trust-region)"
.venv/bin/python scripts/train.py pi05_llbot_cf \
    --exp-name=llbot_cf_reg_bag_multi \
    --overwrite \
    --no-wandb-enabled
