#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# IQFormer 项目 — 批量训练5个单输入模型 (GPU服务器用)
# ═══════════════════════════════════════════════════════════════════════════
# 用法:
#   chmod +x train_all_models.sh
#   ./train_all_models.sh
#   ./train_all_models.sh 2016.10b    # 指定数据集
#
# 产出:
#   save_models/model_<dataset>_60_256_0.001_<MODEL>/weight.pt
#   logs/model_<dataset>_60_256_0.001_<MODEL>/Test_ACC.csv
# ═══════════════════════════════════════════════════════════════════════════

set -e  # 遇到错误立即退出 (注释掉可忽略错误继续)

DATASET="${1:-2016.10a}"
NUM_EPOCHS=60
BATCH_SIZE=256
LR=0.001

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  IQFormer 项目 — 批量训练单输入模型                           ║"
echo "║  Dataset: ${DATASET}  |  Epochs: ${NUM_EPOCHS}  |  Batch: ${BATCH_SIZE}  |  LR: ${LR}"
echo "╚══════════════════════════════════════════════════════════════╝"

MODELS=("MCLDNN" "PETCGDNN" "MCFormer" "AMCNET")
FEA_T_ARGS="--num_epochs 100 --lr 0.0005"

TOTAL=${#MODELS[@]}
TOTAL=$((TOTAL + 1))  # +1 for FEA_T
CURRENT=0

for MODEL in "${MODELS[@]}"; do
    CURRENT=$((CURRENT + 1))
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "[${CURRENT}/${TOTAL}] Training ${MODEL}..."
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    python train_single.py \
        --model "${MODEL}" \
        --dataset "${DATASET}" \
        --num_epochs ${NUM_EPOCHS} \
        --batch_size ${BATCH_SIZE} \
        --lr ${LR}
    echo "✓ ${MODEL} 训练完成"
done

# FEA_T 特殊处理: 更多epochs + 更低学习率
CURRENT=$((CURRENT + 1))
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "[${CURRENT}/${TOTAL}] Training FEA_T (100 epochs, lr=0.0005)..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python train_single.py \
    --model FEA_T \
    --dataset "${DATASET}" \
    --num_epochs 100 \
    --batch_size ${BATCH_SIZE} \
    --lr 0.0005
echo "✓ FEA_T 训练完成"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  全部训练完成! (${TOTAL}/${TOTAL})                            ║"
echo "╚══════════════════════════════════════════════════════════════╝"

echo ""
echo "模型保存位置:"
for MODEL in "MCLDNN" "PETCGDNN" "MCFormer" "FEA_T" "AMCNET"; do
    echo "  save_models/model_${DATASET}_60_256_0.001_${MODEL}/weight.pt"
done
