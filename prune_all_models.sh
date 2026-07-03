#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# IQFormer 项目 — 批量剪枝+ONNX导出 (在训练完成后运行)
# ═══════════════════════════════════════════════════════════════════════════
# 用法:
#   chmod +x prune_all_models.sh
#   ./prune_all_models.sh
#   ./prune_all_models.sh 2016.10b 0.30    # 指定数据集和剪枝率
# ═══════════════════════════════════════════════════════════════════════════

set -e

DATASET="${1:-2016.10a}"
PRUNE_RATIO="${2:-0.30}"

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  IQFormer 项目 — 批量剪枝 + ONNX导出                          ║"
echo "║  Dataset: ${DATASET}  |  Prune Ratio: ${PRUNE_RATIO}"
echo "╚══════════════════════════════════════════════════════════════╝"

MODELS=("MCLDNN" "PETCGDNN" "MCFormer" "FEA_T" "AMCNET")
TOTAL=${#MODELS[@]}
CURRENT=0

for MODEL in "${MODELS[@]}"; do
    CURRENT=$((CURRENT + 1))
    WEIGHT="save_models/model_${DATASET}_60_256_0.001_${MODEL}/weight.pt"

    # FEA_T 使用不同的epochs/lr
    if [ "${MODEL}" = "FEA_T" ]; then
        WEIGHT="save_models/model_${DATASET}_100_256_0.0005_${MODEL}/weight.pt"
    fi

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "[${CURRENT}/${TOTAL}] Pruning ${MODEL} (${PRUNE_RATIO})..."
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    if [ -f "${WEIGHT}" ]; then
        python prune_and_export.py \
            --model "${MODEL}" \
            --weight "${WEIGHT}" \
            --prune_ratio "${PRUNE_RATIO}" \
            --dataset "${DATASET}"
        echo "✓ ${MODEL} 剪枝+ONNX导出完成"
    else
        echo "✗ 权重文件不存在: ${WEIGHT}"
        echo "  请先训练模型: python train_single.py --model ${MODEL} --dataset ${DATASET}"
    fi
done

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  全部剪枝+ONNX导出完成!                                      ║"
echo "╚══════════════════════════════════════════════════════════════╝"

echo ""
echo "产出文件:"
for MODEL in "MCLDNN" "PETCGDNN" "MCFormer" "FEA_T" "AMCNET"; do
    DIR="save_models/model_${DATASET}_60_256_0.001_${MODEL}"
    if [ "${MODEL}" = "FEA_T" ]; then
        DIR="save_models/model_${DATASET}_100_256_0.0005_${MODEL}"
    fi
    echo "  ${DIR}/weight_pruned_u_${PRUNE_RATIO}.pt"
    echo "  ${DIR}/model_pruned_u_${PRUNE_RATIO}.onnx"
done
