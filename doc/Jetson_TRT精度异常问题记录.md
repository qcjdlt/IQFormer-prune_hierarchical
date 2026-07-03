# Jetson TRT 精度异常下降 — 完整诊断记录

**日期**: 2026-06-30  
**平台**: Jetson AGX Orin (JetPack 6.1, TensorRT 10.3.0)  
**状态**: 调查中

---

## 一、问题表现

IQFormer ONNX 模型在 Jetson 上构建为 FP32 TRT Engine 后，推理精度系统性低于 ONNX Runtime：

| 模型 | ONNX RT 精度 | TRT 精度 | 降幅 | 单样本 max diff |
|------|-------------|---------|------|----------------|
| tiny 层级剪枝 (32-dim, 44K) | 59.80% | 51.36% | -8.44pp | 11.37 |
| 标准剪枝 30% (64-dim, 250K) | 62.40% | 59.60% | -2.80pp | 6.65 |
| 全新 2-epoch 未剪枝 (64-dim, 355K) | — | — | — | 6.53 (QPSK→8PSK) |

**关键发现：连全新未剪枝、未蒸馏的标准 IQFormer 在 TRT 10.3 上 logit 输出也完全错误。问题与剪枝、蒸馏、训练无关。**

---

## 二、已排除的原因

| 嫌疑 | 验证方法 | 结论 |
|------|---------|------|
| TF32 精度 | `--noTF32` 构建 engine | ❌ 无效，logit diff 不变 |
| TRT 优化层 fusion | `--builderOptimizationLevel=0` | ❌ 无效 |
| cuDNN 后端 | `--tacticSources=-CUDNN` | ❌ 无效 |
| STFT 预处理差异 | 同一 npz 数据 ONNX RT 正确 TRT 错误 | ❌ 排除 |
| 数据集测试差异 | 同一样本对比 logits（非精度统计） | ❌ 排除 |
| ONNX 导出正确性 | `verify_onnx.py` max_diff=8.58e-06 | ❌ 排除（ONNX 本身正确） |
| TRT Engine 结构 | tensor 名称/形状/数量验证 | ❌ 排除（3 tensors, 形状正确, 324 layers） |
| 剪枝通道数异常 | 未剪枝全新模型同样出错 | ❌ 排除 |
| 蒸馏/变体 | 未蒸馏标准模型同样出错 | ❌ 排除 |
| ONNX .data 文件缺失 | 文件完整性检查 | ❌ 排除 |

---

## 三、测试数据

### A100 端 ONNX RT 参考 logits（QPSK@18dB 同一样本）

| 模型 | 预测 | 最高 logit | QPSK logit |
|------|------|-----------|------------|
| tiny 层级剪枝 ONNX RT | QPSK | 8.708 | 8.708 |
| tiny 层级剪枝 TRT | QAM16 | 8.187 | -2.658 |
| 标准剪枝 30% ONNX RT | QPSK | 8.382 | 8.382 |
| 标准剪枝 30% TRT | 8PSK | 8.247 | 2.575 |
| 全新 2-epoch ONNX RT | QPSK | 7.175 | 7.175 |
| 全新 2-epoch TRT | 8PSK | 3.922 | 0.646 |

### 测试方法

1. PC 端选取 QPSK@18dB 单样本 → 计算 ONNX RT logits → 保存为 `debug_*.npz`
2. 传输 `.npz` 到 Jetson
3. Jetson 端用相同 IQ 数据实时计算 STFT → 喂入 TRT Engine → 对比 logits
4. **同一数据、同一 STFT 参数、不同推理引擎 → 结果系统性不同**

---

## 四、当前假设

**IQFormer ONNX 图结构在 TRT 10.3 上有系统性兼容性问题。**

最可能出错的算子：
1. **BiLSTM** (opset 18 的 LSTM 表示) — TRT 10.3 的 ONNX→TRT LSTM 转换可能有 bug
2. **Depthwise Conv1d** (groups=in_channels) — 特殊卷积在 TRT 中的实现差异
3. **EfficientAdditiveAttention** (F.normalize + 自定义 attention) — 非标准注意力机制

---

## 五、后续排查思路

### 5.1 opset 版本测试 (进行中)
- 导出 opset=13 ONNX → Jetson TRT 构建 → 对比 logits
- opset 13 使用旧版 ONNX LSTM 表示，可能避免 TRT 10.3 的新版 LSTM 解析 bug

### 5.2 逐层对比 (如果 opset=13 无效)
- PC 端用 polygraphy 逐层对比 ONNX RT vs TRT 中间输出
- 定位第一个出现偏差的算子

### 5.3 算子替换 (定位后)
- 如果是 LSTM: 用分解版 LSTMCell 循环替代（修改 `utils/quantize.py` 的 `lstm_decompose` 功能）
- 如果是 Conv1d: 替换 groups=dim 为 groups=1 + reshape
- 如果是 Attention: 简化 attention 结构

### 5.4 回退方案
- 对受影响的模型在 Jetson 上用 ONNX Runtime CPU 推理
- 仅对 TRT 兼容的模型/配置使用 TRT

---

## 六、诊断脚本与命令

### 6.1 PC 端：生成调试参考数据 (A100)

为待测模型生成包含 ONNX RT 参考 logits 的 `.npz` 文件。**每次换模型或 ONNX 时需重新生成**。

```bash
cd ~/IQ && python -c "
import numpy as np; from scipy.signal import stft; import onnxruntime as ort; import pickle

# ═══ 加载数据 ═══
with open('dataset/RML2016.10a_dict.pkl', 'rb') as f:
    data = pickle.load(f, encoding='latin1')
CLASSES = ['8PSK','BPSK','CPFSK','GFSK','PAM4','QAM16','QAM64','QPSK','AM-DSB','AM-SSB','WBFM']

# 选取 QPSK@18dB 样本
for (mod, snr), samples in data.items():
    if snr == 18 and mod == 'QPSK': break
iq = samples[0].astype(np.float32)

# ═══ STFT 金标准 ═══
_, _, si = stft(iq[0,:], 1.0, 'blackman', 31, 30, 128)
_, _, sq = stft(iq[1,:], 1.0, 'blackman', 31, 30, 128)
stft_input = np.expand_dims(np.expand_dims(np.abs(si[:32,:] + 1j*sq[:32,:]), 0), 0).astype(np.float32)
iq_input = np.expand_dims(iq, 0).astype(np.float32)

# ═══ ONNX RT 推理 ═══
# ★ 修改: ONNX 路径
ONNX_PATH = 'save_models/model_2016.10a_2_256_0.001_IQFormer/model.onnx'
sess = ort.InferenceSession(ONNX_PATH, providers=['CPUExecutionProvider'])
ort_logits = sess.run(None, {'input_iq': iq_input, 'input_stft': stft_input})[0][0]
print(f'ONNX RT ref: {CLASSES[np.argmax(ort_logits)]} logits={np.array2string(ort_logits, precision=3, max_line_width=120)}')

# ★ 修改: 输出文件名
np.savez('debug_fresh.npz', iq=iq, ort_logits=ort_logits, class_name=mod)
print('debug_fresh.npz saved — transfer to Jetson')
"
```

### 6.2 Jetson 端：TRT vs ONNX RT logit 对比

将 `.npz` 传到 Jetson 后执行。**每次换 engine 时修改 `ENGINE_PATH`，换 `.npz` 时修改 `np.load(...)`**。

```bash
cd ~/IQFormer-main && python3 -c "
import numpy as np; import tensorrt as trt; import pycuda.driver as cuda; import pycuda.autoinit; from scipy.signal import stft

# ★ 修改: engine 路径
ENGINE_PATH = 'save_models/model_2016.10a_2_256_0.001_IQFormer/model_fp32_bs1.engine'
# ★ 修改: npz 路径 (对应 PC 端生成的文件)
NPZ_PATH = 'debug_fresh.npz'

d = np.load(NPZ_PATH); iq = d['iq']; ort_ref = d['ort_logits']
CLASSES = ['8PSK','BPSK','CPFSK','GFSK','PAM4','QAM16','QAM64','QPSK','AM-DSB','AM-SSB','WBFM']

# STFT 金标准
_, _, si = stft(iq[0,:], 1.0, 'blackman', 31, 30, 128)
_, _, sq = stft(iq[1,:], 1.0, 'blackman', 31, 30, 128)
stft_batch = np.expand_dims(np.expand_dims(np.abs(si[:32,:] + 1j*sq[:32,:]), 0), 0).astype(np.float32)
iq_batch = np.expand_dims(iq, 0).astype(np.float32)

# TRT 推理 (TRT 10.x API)
logger = trt.Logger(trt.Logger.WARNING); runtime = trt.Runtime(logger)
with open(ENGINE_PATH, 'rb') as f:
    engine = runtime.deserialize_cuda_engine(f.read())
ctx = engine.create_execution_context(); stream = cuda.Stream()
h = cuda.pagelocked_empty(11, dtype=np.float32); do = cuda.mem_alloc(44); di = cuda.mem_alloc(1024); ds = cuda.mem_alloc(16384)
ctx.set_tensor_address('input_iq', int(di)); ctx.set_input_shape('input_iq', (1, 2, 128))
ctx.set_tensor_address('input_stft', int(ds)); ctx.set_input_shape('input_stft', (1, 1, 32, 128))
ctx.set_tensor_address('output_class', int(do))
cuda.memcpy_htod_async(di, iq_batch, stream); cuda.memcpy_htod_async(ds, stft_batch, stream)
ctx.execute_async_v3(stream.handle); stream.synchronize()
cuda.memcpy_dtoh_async(h, do, stream); stream.synchronize()
trt_logits = h[:11]

diff = np.abs(ort_ref - trt_logits)
print(f'ONNX RT: {CLASSES[np.argmax(ort_ref)]} logits={np.array2string(ort_ref, precision=3, max_line_width=120)}')
print(f'TRT:     {CLASSES[np.argmax(trt_logits)]} logits={np.array2string(trt_logits, precision=3, max_line_width=120)}')
print(f'|diff| max={diff.max():.4f} mean={diff.mean():.4f} pred_match={np.argmax(ort_ref)==np.argmax(trt_logits)}')
"
```

**成功率判据**: `pred_match=True` 且 `max diff < 0.5` → TRT 推理正常。否则有问题。

### 6.3 Jetson 端：trtexec 构建命令汇总

```bash
# 基础 FP32 构建（推荐）
trtexec --onnx=<ONNX_PATH> --saveEngine=<ENGINE_PATH> --noTF32

# 禁用 TF32 + 最低优化（排查用）
trtexec --onnx=<ONNX_PATH> --saveEngine=<ENGINE_PATH> --noTF32 --builderOptimizationLevel=0

# 禁用 cuDNN 后端（排查用）
trtexec --onnx=<ONNX_PATH> --saveEngine=<ENGINE_PATH> --noTF32 --tacticSources=-CUDNN

# 动态 batch 构建（如果 ONNX 支持 dynamic_axes）
trtexec --onnx=<ONNX_PATH> --saveEngine=<ENGINE_PATH> --noTF32 --minShapes=input_iq:1x2x128,input_stft:1x1x32x128 --optShapes=input_iq:16x2x128,input_stft:16x1x32x128 --maxShapes=input_iq:64x2x128,input_stft:64x1x32x128
```

> ★ 将 `<ONNX_PATH>` 和 `<ENGINE_PATH>` 替换为实际路径。

### 6.4 PC 端：opset 版本测试导出

```bash
cd ~/IQ && python -c "
import torch, sys; sys.path.insert(0, '.')
from utils.model_loader import load_model_smart

# ★ 修改: 权重路径 + 输出文件名
WEIGHT_PATH = 'save_models/model_2016.10a_2_256_0.001_IQFormer/weight.pt'
OUTPUT_ONNX = 'save_models/model_2016.10a_2_256_0.001_IQFormer/model_opset13.onnx'

model, _, _ = load_model_smart('2016.10a', WEIGHT_PATH, 'cpu')
model.eval(); model.zero_grad(set_to_none=True)
torch.onnx.export(model, (torch.randn(1,2,128), torch.randn(1,1,32,128)),
    OUTPUT_ONNX, export_params=True, opset_version=13,
    input_names=['input_iq','input_stft'], output_names=['output_class'])
print(f'opset=13 exported: {OUTPUT_ONNX}')
"
```

> ★ 修改 `WEIGHT_PATH` (权重文件) 和 `OUTPUT_ONNX` (输出路径)。

### 6.5 Jetson 端：批量精度测试

```bash
# ★ 修改: --engine 和 --data 路径, --per-bin 控制每 bin 采样数
python3 deploy/jetson_accuracy.py \
    --engine save_models/model_2016.10a_80_256_0.0005_IQFormer_tiny_KD_hierarchical_d0.1_e0.45/model_fp16_bs1.engine \
    --data dataset/RML2016.10a_dict.pkl \
    --dataset 2016.10a \
    --per-bin 5
```

### 6.6 PC 端：ONNX 导出 (main.py 通用)

```bash
# 从已有权重导出 ONNX (自动处理剪枝/变体)
# ★ 修改: --model_path (权重路径)
python main.py --model_path <WEIGHT_PATH> --skip_train --export_onnx --static_batch

# 从头训练 + 导出
# ★ 修改: --database_choose, --num_epochs, --comment
python main.py --database_choose 2016.10a --num_epochs 60 --batch_size 256 --lr 0.001 --export_onnx --static_batch
```

### 6.7 Engine 结构检查

```bash
cd ~/IQFormer-main && python3 -c "
import tensorrt as trt
# ★ 修改: engine 路径
ENGINE_PATH = 'save_models/model_2016.10a_2_256_0.001_IQFormer/model_fp32_bs1.engine'
logger = trt.Logger(trt.Logger.WARNING); runtime = trt.Runtime(logger)
with open(ENGINE_PATH, 'rb') as f:
    engine = runtime.deserialize_cuda_engine(f.read())
print('Engine tensors:')
for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)
    shape = engine.get_tensor_shape(name)
    mode = 'INPUT' if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else 'OUTPUT'
    print(f'  [{i}] {mode} {name}: shape={shape} dtype={engine.get_tensor_dtype(name)}')
print(f'Total layers: {engine.num_layers}')
"
```

**正常输出**: 2 个 INPUT (input_iq, input_stft) + 1 个 OUTPUT (output_class)，形状 (1,2,128) / (1,1,32,128) / (1,11)。

---

## 七、相关文件

| 文件 | 内容 |
|------|------|
| `doc/ONNX导出问题.txt` | ONNX 导出时的 load_state_dict 报错 |
| `deploy/jetson_infer.py` | TRT 10.x 推理脚本 (已验证) |
| `deploy/jetson_accuracy.py` | TRT per-SNR 精度测试 |
| `utils/quantize.py` | ONNX 导出模块 |
| `utils/model_loader.py` | load_model_smart() 统一加载入口 |
