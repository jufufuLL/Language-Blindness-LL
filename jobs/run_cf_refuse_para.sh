#!/bin/bash
# 在已有交互式分配（默认 job 7369）里启动 paraphrase 版 refusal 训练。
#
# 启动：
#   tmux new-session -d -s cf_refuse_para \
#     "bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_cf_refuse_para.sh"
#
# 查看：
#   tmux attach -t cf_refuse_para
#   ls -t logs/cf_refuse_para_*.log | head -1 | xargs tail -f
#   squeue -s -j 7369
#
# 取消：
#   tmux kill-session -t cf_refuse_para
#   训练 step 已启动时，squeue -s -j 7369 找到 step id 后 scancel 7369.<step_id>

set -euo pipefail

REPO=/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
JOBID=${JOBID:-7369}
cd "$REPO"
mkdir -p logs

LOG="logs/cf_refuse_para_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "[cf-refuse-para] $(date '+%F %T') starting paraphrase refusal training in job ${JOBID}"
srun --jobid="${JOBID}" --overlap --ntasks=1 --cpus-per-task=10 --mem=100G --time=24:00:00 \
  bash jobs/train_llbot_cf_refuse_para_1gpu.slurm
echo "[cf-refuse-para] $(date '+%F %T') finished"
