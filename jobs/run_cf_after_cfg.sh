#!/bin/bash
# 在已有的交互式分配（job 6957）里，等当前训练释放 GPU 后，接着跑
# pi05_llbot_cf（DIM-only Phase 1）。本脚本由登录节点的 tmux 会话持有，
# 不依赖 Trae 会话是否在线。
#
# 启动方式：
#   tmux new-session -d -s cf_phase1 \
#     "bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_cf_after_cfg.sh"
#
# 查看：
#   tmux attach -t cf_phase1        # 或 tmux capture-pane -pt cf_phase1 | tail
#   ls -t logs/cf_phase1_chain_*.log
#
# 取消：
#   tmux kill-session -t cf_phase1
#   如果训练已经作为 job step 启动，再 scancel 6957.<step_id>

set -euo pipefail

REPO=/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
JOBID=6957
cd "$REPO"
mkdir -p logs

LOG="logs/cf_phase1_chain_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "[chain] $(date '+%F %T') waiting for GPU in job ${JOBID} to be free"
# 单 CPU/1G 的等待步：只轮询分配内的 GPU，不占训练资源。
# 当前 RLinf CFG 训练是一个 srun --overlap step，它退出后 GPU compute apps 为空。
srun --jobid="${JOBID}" --overlap --ntasks=1 --cpus-per-task=1 --mem=1G --time=12:00:00 \
  bash -lc '
    while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do
      sleep 60
    done
    echo "[chain] GPU is free at $(date "+%F %T")"
  '

echo "[chain] $(date '+%F %T') starting pi05_llbot_cf"
# 当前训练释放后，用满 10 CPU / 100G 启动正式 DIM 训练。
srun --jobid="${JOBID}" --overlap --ntasks=1 --cpus-per-task=10 --mem=100G --time=4-00:00:00 \
  bash jobs/train_llbot_cf_1gpu.slurm

echo "[chain] $(date '+%F %T') finished"
