#!/bin/bash
# pi05_llbot_cf_refuse：在 trust-region DIM checkpoint 之上，加入 refusal（拒绝/弃权）
# 监督——当指令指向当前场景中不存在的任务时，目标动作是保持当前姿态（delta=0、
# 夹爪保持当前开合）。仍然只训练 DIM，trust-region 继续钉住正确指令行为。
# 用法：在仓库根目录执行  sbatch jobs/train_llbot_cf_refuse_1gpu.slurm
#       或在交互式分配里：bash jobs/run_cf_refuse.sh

#SBATCH --job-name=pi05_llbot_cf_refuse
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

# 1) 复用多任务训练的归一化统计量
SRC=assets/pi05_llbot_multitask_lora/bag_multi
DST=assets/pi05_llbot_cf_refuse/bag_multi
if [ ! -f "$DST/norm_stats.json" ]; then
  echo "[1/2] copying norm stats: $SRC -> $DST"
  mkdir -p "$DST"
  cp "$SRC/norm_stats.json" "$DST/norm_stats.json"
else
  echo "[1/2] norm stats already exist: $DST/norm_stats.json"
fi

# 0) 配置自检
.venv/bin/python - <<'PY'
import openpi.training.config as c

cfg = c.get_config("pi05_llbot_cf_refuse")
dc = cfg.data.create(cfg.assets_dirs, cfg.model)
print("repo_id:", dc.repo_id, "multi:", tuple(dc.multi_repo_ids))
print("negative_prompt_mapping:", cfg.data.negative_prompt_mapping)
print("counterfactual:", cfg.counterfactual)
print("weight_loader:", cfg.weight_loader.params_path)
PY

# 2) 训练
echo "[2/2] training pi05_llbot_cf_refuse"
.venv/bin/python scripts/train.py pi05_llbot_cf_refuse \
    --exp-name=llbot_cf_refuse_bag_multi \
    --overwrite \
    --no-wandb-enabled
