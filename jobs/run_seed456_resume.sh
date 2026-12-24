#!/bin/bash
# 恢复 seed456 剩余训练：
#   1) F（pi05_llbot_cf_refuse_seed456）从 2000 checkpoint 续训到 5999；
#   2) G（pi05_llbot_cf_refuse_para_seed456）从 F 5999 跑 4000 步。
#
# 启动：
#   tmux new-session -d -s seed456 \
#     "JOBID=7442 bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_seed456_resume.sh"
# 查看：
#   ls -t logs/seed456_resume_*.log | head -1 | xargs tail -f

set -uo pipefail

REPO=/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
JOBID=${JOBID:-7442}
cd "$REPO"
mkdir -p logs

LOG="logs/seed456_resume_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

run_srun () {
  local tag="$1" cmd="$2"
  echo "=============================================================="
  echo "[seed456] $(date '+%F %T') START $tag"
  srun --jobid="${JOBID}" --overlap --ntasks=1 --cpus-per-task=10 --mem=100G --time=12:00:00 \
    bash -c "cd '$REPO' && export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:\${LD_LIBRARY_PATH:-} && export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 && export PYTHONUNBUFFERED=1 && $cmd"
  local rc=$?
  echo "[seed456] $(date '+%F %T') END $tag rc=$rc"
  return $rc
}

run_srun "f_resume_2000_to_5999" \
  ".venv/bin/python scripts/train.py pi05_llbot_cf_refuse_seed456 --exp-name=llbot_cf_refuse_bag_multi_seed456 --resume --no-wandb-enabled --seed=456"

run_srun "g_para_4000" \
  ".venv/bin/python scripts/train.py pi05_llbot_cf_refuse_para_seed456 --exp-name=llbot_cf_refuse_para_bag_multi_seed456 --overwrite --no-wandb-enabled --seed=456"

echo "[seed456] $(date '+%F %T') ALL DONE"
