#!/bin/bash
# 在已有交互式分配（默认 job 7441）里启动多任务 Anchor 训练。
#
# 启动：
#   tmux new-session -d -s anchor_multi \
#     "bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_anchor_multi.sh"
#
# 查看：
#   tmux attach -t anchor_multi
#   ls -t logs/anchor_multi_*.log | head -1 | xargs tail -f
#   squeue -s -j 7441

set -euo pipefail

REPO=/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
JOBID=${JOBID:-7441}
cd "$REPO"
mkdir -p logs

LOG="logs/anchor_multi_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "[anchor-multi] $(date '+%F %T') starting multi-task anchor training in job ${JOBID}"
srun --jobid="${JOBID}" --overlap --ntasks=1 --cpus-per-task=10 --mem=100G --time=24:00:00 \
  bash jobs/train_llbot_anchor_multi_1gpu.slurm
echo "[anchor-multi] $(date '+%F %T') finished"
