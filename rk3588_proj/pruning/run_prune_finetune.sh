#!/usr/bin/env bash
# 批量剪枝 + 单卡微调实验：target ∈ {linear, conv, both} × ratio ∈ {0.5, 0.3, 0.2}
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."   # 仓库根目录

PYTHON="${PYTHON:-python}"
GPU="${CUDA_VISIBLE_DEVICES:-1}"

ORIG_PRESET="${ORIG_PRESET:-gmrdetr_M3FD_hgnetv2_b0}"
FT_PRESET="${FT_PRESET:-gmrdetr_M3FD_hgnetv2_b0_after_pruning}"
ORIG_CHECKPOINT="${ORIG_CHECKPOINT:-outputs/gmrdetr_hgnetv2_b0_m3fd/best_stg2.pth}"
EXP_ROOT="${EXP_ROOT:-outputs/gmrdetr_hgnetv2_b0_m3fd/prune_finetune}"

TARGETS=(linear conv both)
RATIOS=(0.5 0.3 0.2)

for target in "${TARGETS[@]}"; do
  for ratio in "${RATIOS[@]}"; do
    name="${target}_r${ratio}"
    exp_dir="${EXP_ROOT}/${name}"
    pruned="${exp_dir}/pruned.pth"
    ft_dir="${exp_dir}/finetune"
    mkdir -p "${exp_dir}"

    echo "=================================================================="
    echo "[experiment] target=${target} ratio=${ratio}"
    echo "[output]     ${exp_dir}"
    echo "=================================================================="

    echo "[1/2] structured pruning ..."
    "${PYTHON}" rk3588_proj/pruning/structured_prune.py \
      --preset "${ORIG_PRESET}" \
      --checkpoint "${ORIG_CHECKPOINT}" \
      --output "${pruned}" \
      --target "${target}" \
      --ratio "${ratio}" \
      2>&1 | tee "${exp_dir}/prune.log"

    echo "[2/2] fine-tuning ..."
    CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" train_after_pruning.py \
      --preset "${FT_PRESET}" \
      --checkpoint "${pruned}" \
      --output-dir "${ft_dir}" \
      2>&1 | tee "${exp_dir}/finetune.log"

    echo "[done] target=${target} ratio=${ratio} -> ${ft_dir}"
  done
done

echo "All experiments finished. Results under: ${EXP_ROOT}"
