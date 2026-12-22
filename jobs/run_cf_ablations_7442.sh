#!/bin/bash
# 在交互式分配（默认 job 7442）里顺序跑论文消融：
#   1. refusal-only（从 9999 直接训 DIM + refusal，跳过 E 的 CIR 预热）
#   2. λ_reg=5（与 F 同设置，只降 λ_reg）
#   3. seed 123 的 E → F → G 全流程
#   4. seed 456 的 E → F → G 全流程
# 单个 step 失败不会中断后续 step，最后打印汇总。
#
# 启动：
#   tmux new-session -d -s cf_ablations \
#     "JOBID=7442 bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_cf_ablations_7442.sh"
# 查看：
#   tmux attach -t cf_ablations
#   ls -t logs/ablations_*.log | head -1 | xargs tail -f

set -uo pipefail

REPO=/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL
JOBID=${JOBID:-7442}
cd "$REPO"
mkdir -p logs

LOG="logs/ablations_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

declare -a SUMMARY=()

run_step () {
  local tag="$1" config="$2" exp="$3" seed="$4"
  echo "=============================================================="
  echo "[ablations] $(date '+%F %T') START $tag (config=$config exp=$exp seed=$seed)"
  srun --jobid="${JOBID}" --overlap --ntasks=1 --cpus-per-task=10 --mem=100G --time=12:00:00 \
    bash -c "export CONFIG='${config}' EXP_NAME='${exp}' SEED='${seed}'; bash jobs/train_cf_ablation_step.sh"
  local rc=$?
  echo "[ablations] $(date '+%F %T') END $tag rc=$rc"
  SUMMARY+=("$tag config=$config exp=$exp seed=$seed rc=$rc")
  return 0
}

run_step refusal_only pi05_llbot_cf_refuse_only llbot_cf_refuse_only_bag_multi 42
run_step reg5 pi05_llbot_cf_refuse_reg5 llbot_cf_refuse_reg5_bag_multi 42

for SEED in 123 456; do
  run_step "e_seed${SEED}" pi05_llbot_cf "llbot_cf_reg_bag_multi_seed${SEED}" "$SEED"
  run_step "f_seed${SEED}" "pi05_llbot_cf_refuse_seed${SEED}" "llbot_cf_refuse_bag_multi_seed${SEED}" "$SEED"
  run_step "g_seed${SEED}" "pi05_llbot_cf_refuse_para_seed${SEED}" "llbot_cf_refuse_para_bag_multi_seed${SEED}" "$SEED"
done

echo "=============================================================="
echo "[ablations] $(date '+%F %T') ALL DONE"
printf '[ablations] %s\n' "${SUMMARY[@]}"
