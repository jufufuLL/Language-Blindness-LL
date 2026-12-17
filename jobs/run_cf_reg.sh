#!/bin/bash
# 在已有交互式分配（这里用 job 7251）里启动 trust-region 版 DIM 训练。
# 不等待其他训练；GPU 空闲时直接开始。
#
# 启动：
#   tmux new-session -d -s cf_reg \
#     "bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_cf_reg.sh"
#
# 查看：
#   tmux attach -t cf_reg
#   ls -t logs/cf_reg_*.log | head -1 | xargs tail -f
#   squeue -s -j 7251
#
# 取消：
#   tmux kill-session -t cf_reg
#   训练 step 已启动时，squeue -s -j 7251 找到 step id 后 scancel 7251.<step_id>

set -euo pipefail

REPO=/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
JOBID=${JOBID:-7251}
cd "$REPO"
mkdir -p logs

LOG="logs/cf_reg_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "[cf-reg] $(date '+%F %T') starting trust-region DIM training in job ${JOBID}"
srun --jobid="${JOBID}" --overlap --ntasks=1 --cpus-per-task=10 --mem=100G --time=24:00:00 \
  bash jobs/train_llbot_cf_1gpu.slurm
echo "[cf-reg] $(date '+%F %T') finished"
