#!/bin/bash
# 在已有交互式分配（默认 job 7354）里启动 refusal 版 DIM 训练。
#
# 启动：
#   tmux new-session -d -s cf_refuse \
#     "bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_cf_refuse.sh"
#
# 查看：
#   tmux attach -t cf_refuse
#   ls -t logs/cf_refuse_*.log | head -1 | xargs tail -f
#   squeue -s -j 7354
#
# 取消：
#   tmux kill-session -t cf_refuse
#   训练 step 已启动时，squeue -s -j 7354 找到 step id 后 scancel 7354.<step_id>

set -euo pipefail

REPO=/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
JOBID=${JOBID:-7354}
cd "$REPO"
mkdir -p logs

LOG="logs/cf_refuse_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "[cf-refuse] $(date '+%F %T') starting refusal DIM training in job ${JOBID}"
srun --jobid="${JOBID}" --overlap --ntasks=1 --cpus-per-task=10 --mem=100G --time=24:00:00 \
  bash jobs/train_llbot_cf_refuse_1gpu.slurm
echo "[cf-refuse] $(date '+%F %T') finished"
