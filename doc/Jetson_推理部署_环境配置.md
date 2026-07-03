# Jetson AGX Orin 推理部署 — 环境配置指南

> 硬件：NVIDIA Jetson AGX Orin Developer Kit (64GB)
> 系统：JetPack 6.1 (L4T R36.5) / Ubuntu 22.04
> 目标：在 Jetson 上完成 TensorRT 推理部署，不涉及训练
> 日期：2026-06-02

---

## 核心思路：只装推理必需的

TensorRT Engine 是**自包含**的 — 它包含了完整的模型计算图，不需要 PyTorch、timm、einops 等模型定义库。Jetson 端只需做三件事：

```
读取 IQ 数据 → scipy 计算 STFT → TensorRT 推理 → 输出分类结果
    ↑              ↑                  ↑
  numpy          scipy          tensorrt + pycuda
```

**不需要的**（这些都是训练/画图/对比用的，纯推理不碰）：
torch, torchvision, timm, einops, pandas, matplotlib, seaborn, scikit-learn, tqdm, tensorboardX, h5py

---

## 一、系统环境确认（刷机后先跑一遍）

```bash
# 1. 确认是 Jetson 平台
cat /etc/nv_tegra_release
# 预期: R36 (release), REVISION: 5.0 或更高

# 2. 确认 GPU 可见
nvidia-smi
# 预期: Orin (nvgpu), CUDA Version: 12.6

# 3. 确认 CUDA
nvcc --version
# 预期: release 12.6 或更高

# 4. 确认 TensorRT（系统预装，只需验证 Python 可导入）
python3 -c "import tensorrt as trt; print('TensorRT', trt.__version__)"
# 预期: TensorRT 10.3.0 或更高

# 5. 确认 Python 版本
python3 --version
# 预期: Python 3.10.x
```

---

## 二、安装 pip3（系统初始状态未装）

```bash
sudo apt update
sudo apt install -y python3-pip

# 升级 pip
pip3 install --upgrade pip setuptools wheel --break-system-packages

# 验证
pip3 --version
```

> **关于 `--break-system-packages`**：Jetson 系统 Python 受保护。加此标志允许 pip 安装到系统 Python。如果想隔离环境，可以创建 venv（见附录）。

---

## 三、安装推理必需依赖（仅 3 个包）

### 3.1 pycuda 编译前置

```bash
sudo apt install -y build-essential python3-dev
```

### 3.2 安装

```bash
pip3 install numpy scipy pycuda --break-system-packages
```

### 3.3 验证

```bash
python3 -c "import numpy; print('numpy', numpy.__version__)"
python3 -c "from scipy.signal import stft; print('scipy STFT OK')"
python3 -c "import pycuda; print('pycuda OK')"
```

---

## 四、（可选但不装也行）ONNX Runtime 用于构建前验证

```bash
pip3 install onnx onnxruntime --break-system-packages

# 验证
python3 -c "import onnx; print('onnx', onnx.__version__)"
python3 -c "import onnxruntime; print('onnxruntime', onnxruntime.__version__)"
```

> ONNX Runtime 在 aarch64 上可能只有 CPU 后端，推理速度很慢（~几十ms）。
> **它只用于验证 ONNX 模型输入输出的正确性**，不是生产推理路径。生产推理只走 TensorRT。

---

## 五、（可选）监控工具

```bash
# jtop — 实时 GPU/CPU/内存/温度/功耗
sudo pip3 install -U jetson-stats --break-system-packages

# 系统自带命令行监控
tegrastats --interval 500
```

---

## 六、确认 trtexec 可用（命令行构建 TRT Engine）

```bash
# 查找 trtexec
which trtexec || find /usr -name "trtexec" 2>/dev/null

# 如果找不到，安装
sudo apt install -y trtexec
```

> `trtexec` 是 TensorRT 自带的命令行工具，一行命令就能把 ONNX 转成 TRT Engine：
> ```bash
> trtexec --onnx=model.onnx --saveEngine=iqformer_fp16.trt --fp16
> ```

---

## 七、推理依赖总清单

| 序号 | 组件 | 类别 | 用途 |
|------|------|------|------|
| 1 | CUDA 12.6 | 系统预装 | GPU 计算基础 |
| 2 | cuDNN 9.3 | 系统预装 | 深度神经网络加速 |
| 3 | TensorRT 10.3 | 系统预装 | Engine 加载 + 推理执行 |
| 4 | numpy | pip 安装 | 数组操作 |
| 5 | scipy | pip 安装 | **STFT 预处理**（最关键，参数必须与训练一致） |
| 6 | pycuda | pip 安装 | GPU 显存管理，TensorRT Python API 后端 |
| 7 | onnx + onnxruntime | 可选 | ONNX 模型验证（仅用于构建前检查） |
| 8 | jetson-stats (jtop) | 可选 | GPU/CPU/功耗监控 |

**总共必须安装的：numpy + scipy + pycuda = 3 个包。**

---

## 八、一键安装命令（复制全部执行）

```bash
#!/bin/bash
# Jetson 推理部署环境一键安装

set -e

echo "=== IQFormer 推理部署环境安装 ==="

# 1. 系统包
echo "[1/4] 安装系统基础工具..."
sudo apt update
sudo apt install -y python3-pip build-essential python3-dev trtexec

# 2. 升级 pip
echo "[2/4] 升级 pip..."
pip3 install --upgrade pip setuptools wheel --break-system-packages

# 3. 推理核心依赖（就这3个）
echo "[3/4] 安装推理依赖..."
pip3 install numpy scipy pycuda --break-system-packages

# 4. 验证
echo "[4/4] 验证安装..."
python3 -c "
import numpy; import scipy; import pycuda; import tensorrt as trt
print('='*50)
print('所有依赖就绪')
print(f'numpy:      {numpy.__version__}')
print(f'scipy:      {scipy.__version__}')
print(f'pycuda:     OK')
print(f'TensorRT:   {trt.__version__}')
print('='*50)
print('环境准备完成，可以开始部署！')
"

echo ""
echo "=== 安装完成 ==="
```

---

## 九、从零到推理的完整步骤

```
① 刷 JetPack 6.x                  → NVIDIA SDK Manager
② 执行一键安装命令                  → 本文档第八节
③ 传输项目文件到 Jetson              → scp / rsync
④ 检查 ONNX 模型                    → python3 deploy/verify_onnx.py ...
⑤ 构建 FP16 TensorRT Engine        → trtexec --onnx=model.onnx --saveEngine=iqformer_fp16.trt --fp16
⑥ 推理测试                          → python3 deploy/trt_inference.py --engine iqformer_fp16.trt
⑦ 性能 Benchmark                   → trtexec --loadEngine=iqformer_fp16.trt --iterations=5000
```

---

## 附录 A：虚拟环境（如果想隔离环境）

```bash
python3 -m venv ~/iqformer_venv
source ~/iqformer_venv/bin/activate

# venv 内需要手动链接 tensorrt（系统包不在 venv 内）
TRT_PATH=$(python3 -c "import tensorrt; print(tensorrt.__path__[0])" 2>/dev/null)
if [ -n "$TRT_PATH" ]; then
    SITE_PKGS=$(python3 -c "import site; print(site.getsitepackages()[0])")
    ln -s "$TRT_PATH" "$SITE_PKGS/tensorrt" 2>/dev/null
    echo "tensorrt 已链接到 venv"
fi

# 然后在 venv 内正常 pip install（不需要 --break-system-packages）
pip install numpy scipy pycuda
```

---

## 附录 B：STFT 预处理参数（必须与训练一致）

推理时 STFT 计算必须使用与 `dataset/dataset.py:75` 完全相同的参数：

```python
from scipy.signal import stft

# IQ 信号 shape: (2, 128) float32
# 取第一个通道做 STFT
iq_ch0 = iq_signal[0, :]
_, _, stft_result = stft(iq_ch0, 1.0, 'blackman', 31, 30, 128)

# 取前 32 个频率 bin，扩展维度
stft_input = stft_result[:32, :]          # (32, 128)
stft_input = stft_input[np.newaxis, :, :]  # (1, 32, 128)

# 最终输入: IQ (1, 2, 128) + STFT (1, 1, 32, 128)
```

**参数速查**：`fs=1.0`, `window='blackman'`, `nperseg=31`, `noverlap=30`, `nfft=128`
