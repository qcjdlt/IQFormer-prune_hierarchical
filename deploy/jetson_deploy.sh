#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# IQFormer Jetson AGX Orin — 一键部署脚本
# ═══════════════════════════════════════════════════════════════════════════
#
# 使用方法:
#   1. 将整个 IQFormer-main 目录拷贝到 Jetson AGX Orin
#   2. chmod +x deploy/jetson_deploy.sh
#   3. ./deploy/jetson_deploy.sh
#
# 此脚本会自动:
#   - 检查 JetPack + TensorRT 环境
#   - 安装 Python 依赖
#   - 验证 ONNX 模型
#   - 构建 FP16 TensorRT Engine
#   - 构建 INT8 TensorRT Engine (可选, 需校准数据)
#   - 运行 Benchmark
# ═══════════════════════════════════════════════════════════════════════════

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
ONNX_MODEL="$PROJECT_DIR/save_models/model_2016.10a_60_256_0.001_IQFormer/model.onnx"
WEIGHT_FILE="$PROJECT_DIR/save_models/model_2016.10a_60_256_0.001_IQFormer/weight.pt"

echo "=============================================="
echo "  IQFormer Jetson AGX Orin Deployment Setup"
echo "=============================================="
echo ""

# ── 1. Environment check ──────────────────────────────────────────
echo "[1/6] Checking JetPack / TensorRT environment..."

if [ -f /etc/nv_tegra_release ]; then
    echo "  JetPack: $(head -1 /etc/nv_tegra_release)"
else
    echo "  WARNING: Not running on Jetson platform!"
    echo "  This script is designed for Jetson AGX Orin."
    echo "  On x86, use individual deploy/*.py scripts instead."
fi

python3 -c "import tensorrt; print(f'  TensorRT: {tensorrt.__version__}')" 2>/dev/null || {
    echo "  ERROR: TensorRT not found. Install with:"
    echo "    sudo apt install nvidia-tensorrt"
    exit 1
}

python3 -c "import onnx; print(f'  ONNX: {onnx.__version__}')" 2>/dev/null || {
    echo "  Installing onnx..."
    pip3 install onnx onnxruntime
}

python3 -c "import onnxruntime; print(f'  ONNX Runtime: {onnxruntime.__version__}')"
python3 -c "import pycuda; print(f'  PyCUDA: OK')" 2>/dev/null || {
    echo "  Installing pycuda..."
    pip3 install pycuda
}

echo ""

# ── 2. Install project dependencies ───────────────────────────────
echo "[2/6] Installing project dependencies..."
cd "$PROJECT_DIR"
pip3 install -r requirements.txt 2>/dev/null || {
    echo "  requirements.txt not found, installing core deps..."
    pip3 install numpy torch torchvision scipy pandas seaborn matplotlib \
                 scikit-learn h5py tqdm tensorboardX einops timm
}
echo ""

# ── 3. Verify ONNX model ──────────────────────────────────────────
echo "[3/6] Verifying ONNX model..."
if [ -f "$ONNX_MODEL" ]; then
    python3 deploy/verify_onnx.py \
        --onnx "$ONNX_MODEL" \
        --weight "$WEIGHT_FILE" \
        --num_tests 10 \
        --tol 1e-4
else
    echo "  ONNX model not found at: $ONNX_MODEL"
    echo "  Export ONNX first on your training machine:"
    echo "    python main.py --model_path weight.pt --skip_train --export_onnx"
    exit 1
fi

# ── 4. Build FP16 TensorRT Engine ─────────────────────────────────
echo "[4/6] Building FP16 TensorRT Engine..."
FP16_ENGINE="$PROJECT_DIR/deploy/iqformer_fp16.trt"

python3 deploy/build_trt.py \
    --onnx "$ONNX_MODEL" \
    --output "$FP16_ENGINE" \
    --precision fp16 \
    --max_batch_size 64

if [ -f "$FP16_ENGINE" ]; then
    ENGINE_SIZE=$(du -h "$FP16_ENGINE" | cut -f1)
    echo "  FP16 Engine: $FP16_ENGINE ($ENGINE_SIZE)"
fi
echo ""

# ── 5. Build INT8 TensorRT Engine (optional) ──────────────────────
echo "[5/6] Building INT8 TensorRT Engine..."
INT8_ENGINE="$PROJECT_DIR/deploy/iqformer_int8.trt"

if [ -f "$PROJECT_DIR/calib_data.npz" ]; then
    python3 deploy/build_trt.py \
        --onnx "$ONNX_MODEL" \
        --output "$INT8_ENGINE" \
        --precision int8 \
        --calib_data "$PROJECT_DIR/calib_data.npz" \
        --max_batch_size 64
    echo "  INT8 Engine: $INT8_ENGINE"
else
    echo "  Skipping INT8 — no calib_data.npz found."
    echo "  Build calibration data on PC:"
    echo "    python deploy/calibrate_int8.py --data dataset/RML2016.10a_dict.pkl --with_stft"
    echo "    scp calib_data.npz jetson:~/IQFormer-main/"
fi
echo ""

# ── 6. Run Benchmark ──────────────────────────────────────────────
echo "[6/6] Running benchmarks..."
echo ""

echo "  --- FP16 TensorRT Benchmark ---"
python3 deploy/benchmark.py \
    --trt "$FP16_ENGINE" \
    --num_runs 2000

echo ""
echo "  --- ONNX Runtime Benchmark ---"
python3 deploy/benchmark.py \
    --onnx "$ONNX_MODEL" \
    --num_runs 500

echo ""
echo "=============================================="
echo "  IQFormer Jetson Deployment — COMPLETE"
echo "=============================================="
echo ""
echo "  Files produced:"
echo "    deploy/iqformer_fp16.trt   — FP16 TensorRT engine"
if [ -f "$INT8_ENGINE" ]; then
    echo "    deploy/iqformer_int8.trt   — INT8 TensorRT engine"
fi
echo ""
echo "  To run inference:"
echo "    python deploy/trt_inference.py --engine deploy/iqformer_fp16.trt"
echo ""
echo "  To benchmark:"
echo "    python deploy/benchmark.py --trt deploy/iqformer_fp16.trt --num_runs 5000"
echo ""
