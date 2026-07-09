# 中期答辩 PPT 内容大纲

## 题目：IQFormer 自动调制识别模型的轻量化与边缘部署 — 从训练到 Jetson 实测验证

---

## 第一部分：研究背景与问题 (2-3 页)

### 1.1 研究背景
- 自动调制识别 (AMR) 在频谱监测、电子对抗中的应用
- 深度学习 AMR 模型的边缘部署需求（低延迟、低功耗、小体积）
- Jetson AGX Orin 作为边缘 AI 平台的选型理由

### 1.2 核心挑战
- **多模型对比**：不同架构（CNN/LSTM/Transformer）在 AMR 任务上的性能差异
- **模型压缩**：如何在参数压缩 30-70% 的同时保持精度 ≥90%
- **边缘部署**：PyTorch → ONNX → TensorRT 全链路兼容性 (TRT 10.x)
- **实测验证**：仿真数据 → 真实 USRP 射频信号的域适应

### 1.3 工作概览
```
模型训练 (6 models) → 剪枝 (3 methods) → 蒸馏 (精度恢复)
    → ONNX 导出 → Jetson TRT 部署 → USRP 录制验证
```
- 代码产出: 25+ Python 文件, 10+ Shell/部署脚本, 20+ 文档
- 实验覆盖: 3 数据集 (RML2016.10a/10b/HisarMod2019), 4 种实测调制类型

---

## 第二部分：多模型训练框架 (2-3 页)

### 2.1 6 模型统一训练入口
- `train_single.py`: MODEL_REGISTRY 动态注册, 一行命令切换模型
- `train_all_models.sh`: 批量训练 (MCLDNN / PETCGDNN / MCFormer / FEA_T / AMCNET)
- IQFormer 训练独立入口 `main.py` (双输入: IQ + STFT)

### 2.2 模型架构对比表

| 模型 | Backbone | 特殊结构 | 输入 | 参数量 |
|------|---------|---------|------|--------|
| IQFormer | Conv+BiLSTM+Transformer | EfficientAdditiveAttention | IQ+STFT | 355K |
| MCLDNN | Multi-branch CNN+LSTM | I/Q 分离三支路 | IQ | ~150K |
| PETCGDNN | PET+CNN+GRU | 可学习相位旋转 | IQ | ~80K |
| MCFormer | Conv+Transformer(BERT) | Pre-LN Self-Attention | IQ | ~95K |
| FEA_T | Pure Transformer | Frame Embedding + DB-GLU | IQ | ~120K |
| AMC_Net | CNN+Adaptive+Freq | 频域自适应相关 | IQ | ~180K |

### 2.3 STFT 金标准修复 (创新点)
- **问题**: STFT 仅计算 I 通道，AM-DSB 高 SNR 仅 28%
- **修复**: I/Q 分别实数 STFT → 复数合成 `|STFT(I)+j*STFT(Q)|[:32,:]`
- **效果**: AM-DSB 28% → 100% (+72pp), 零架构改动
- **影响**: 所有旧权重/ONNX 需重新训练

---

## 第三部分：模型轻量化 — 剪枝与蒸馏 (3-4 页)

### 3.1 三阶段层级剪枝 (创新点)
- `utils/prune_hierarchical.py` (790 行)
- Phase 1: Stage-dim 主通道剪枝 (per-Stage 独立剪枝率)
- Phase 2: Block-expansion 膨胀维剪枝 (委托 structured_prune_hidden_dim)
- Phase 3: Attention token_dim 剪枝
- **最大压缩**: 355K → 194K (-45.5%), dim+expansion+attention 三管齐下

### 3.2 ALPHA-Prune 自适应参数生成 (创新点)
- `utils/alpha_prune.py` (~550 行)
- 基于 9 篇文献 (ATP/RDP/OWL/HCPrune/AutoPrune等) 的理论驱动方法
- 流程: 校准集 → 失真曲线 (L2重要性) → OWL离群值修正 → ATP等差基线 → 三维DP求解
- **核心贡献**: 将一维 ATP 等差递增扩展为三维预算约束分配
- 可视化: dim/expansion/attention 失真曲线 + 热力图矩阵

### 3.3 剪枝→蒸馏精度恢复策略 (创新点)
- **旧策略**: 剪枝 Teacher → tiny Student (44K 固定), 剪枝无意义
- **新策略**: 标准 Teacher → 剪枝 Student (可变尺寸), 蒸馏恢复精度
- 修改 `distill.py`: 新增 `--student_weight`, `build_student()` 支持加载剪枝权重
- **效果**: 剪枝决定输出尺寸, 蒸馏补偿精度损失, 参数量由剪枝率灵活控制

### 3.4 剪枝精度崩溃三重 Bug 修复
- Bug 1: 微调在 test_loader 上训练 (数据泄漏)
- Bug 2: 追踪 best_acc 但从不保存最佳权重 (存末轮发散)
- Bug 3: AdamW weight_decay=0.01 (剪枝后不应加 L2 正则)
- 修复后 2016.10b 剪枝精度从 10% (随机) 恢复正常

---

## 第四部分：Jetson AGX Orin 边缘部署 (3-4 页)

### 4.1 部署管线
```
PC (A100): 训练 → 剪枝 → 蒸馏 → ONNX 导出 (opset 18)
                ↓ scp
Jetson (Orin): trtexec → TRT Engine → Python 推理 → Benchmark
```
- 板端环境: JetPack 6.1, CUDA 12.6, TensorRT 10.3.0
- 最小依赖: numpy + scipy + pycuda (仅 3 包, 无需 PyTorch)

### 4.2 TRT 10.x API 适配
- `deploy/trt_inference.py`: execute_async_v2→v3 + set_tensor_address (TRT 8.x→10.x 重写)
- `deploy/jetson_infer.py` / `jetson_accuracy.py`: 原生 TRT 10.x CLI 工具
- 报错记录: 25 条 Jetson 相关 (TRT API / 路径 / 编码 / 符号链接)
- IQFormer ONNX 动态 batch 不兼容 → 按 batch 分别构建静态 engine

### 4.3 TRT 10.3 精度异常诊断 (核心技术难点)
- **现象**: 所有 IQFormer ONNX→TRT 10.3 后 logit 系统性错误 (max diff 6-11)
- **排除项** (12 项): TF32 / 优化级 / cuDNN / STFT / 数据 / ONNX 导出 / 剪枝 / 蒸馏 / opset 版本 / 动态batch / .data缺失 / 类别映射
- **根因假设**: BiLSTM + depthwise Conv1d + EfficientAdditiveAttention 在极小模型上 TRT 算子不兼容
- **回退方案**: Jetson 端用 ONNX Runtime CPU 推理 (12ms/frame, 211 FPS — tiny 模型够用)
- 标准剪枝模型 TRT 精度下降仅 ~2.8pp (可接受)

### 4.4 Benchmark 数据

| 指标 | FP32 TRT | FP16 TRT | ONNX RT (CPU) |
|------|---------|---------|---------------|
| GPU Compute | 7.80 ms | 7.77 ms | — |
| Throughput | 127.7 qps | 128.2 qps | 79-211 qps |
| Engine 大小 | 2.10 MB | 2.08 MB | — |
| 标准剪枝精度下降 | ~2.8pp | — | 0pp (参考) |

---

## 第五部分：USRP 实测信号验证 (3-4 页)

### 5.1 硬件架构
```
PC (GNU Radio) → USRP-2944 TX → 空口/线缆 → USRP-2944 RX → Jetson (推理)
```
- NI USRP-2944 ×1 (单台双通道复用, 或 ×2 双机)
- GNU Radio 生成 4 类调制 (QPSK/BPSK/8PSK/QAM16), SNR -20~18dB
- 80 个 .iq 文件, 每文件 15M 采样 (120MB)

### 5.2 数据管线
- `utils/convert_iq_to_pkl.py`: .iq → pickle 格式
  - **Per-frame DC 去除**: I/Q 通道独立减均值 (消除 LO 泄漏直流分量)
  - **Per-frame RMS 归一化**: 缩放到 RML2016.10a 训练集 RMS (0.00615)
- 输出: `IQdata.pkl`, 格式与 `RML2016.10a_dict.pkl` 完全一致

### 5.3 域适应微调 (创新点)
- `utils/finetune_recorded.py`: 录制数据微调脚本
  - **RML2016 重放** (30%): 混合原始训练数据, 防止灾难性遗忘
  - **仅微调深层** (Stage 2 + head): 浅层特征提取保持不变
  - **低学习率** (5e-5): 避免剧烈更新抹掉旧知识
- `utils/test_recorded.py`: 录制数据精度测试

### 5.4 实测结果

| 调制类型 | 微调前 | 微调后 (标准模型) | 微调后 (tiny层级剪枝) |
|---------|--------|-----------------|---------------------|
| BPSK | 0.7% | 83.2% | 86.0% |
| QAM16 | 40.4% | 58.4% | 50.1% |
| 8PSK | 22.9% | 0% (遗忘) | 61.0% |
| QPSK | 0.5% | 0% (遗忘) | 58.7% |
| **Avg** | **16.2%** | **35.5%** | **63.9%** |

- SNR 走势: 低 SNR ~27%, 高 SNR ~94% (正常 S 曲线)
- 域差异根因: 仿真 vs USRP 硬件失真 (PA非线性/LO泄漏/IQ imbalance)

---

## 第六部分：创新点总结 (1-2 页)

1. **STFT I/Q 双通道复数合成方法**: AM-DSB 28%→100%, 零架构改动
2. **三阶段层级剪枝 + ALPHA-Prune 自适应参数生成**: 理论驱动 (9文献) + 工程落地 (1-cli)
3. **剪枝→蒸馏精度恢复策略**: 重构思, 剪枝定尺寸, 蒸馏补精度
4. **TRT 10.3 全链路适配 + 精度异常系统诊断**: 12 项排除, 逐层对比方法论
5. **USRP 实测域适应**: DC去除+RMS归一化+RML2016重放防遗忘, 4 类 63.9%

---

## 第七部分：工作量与产出 (1-2 页)

### 代码统计
| 类别 | 数量 | 关键文件 |
|------|------|---------|
| 模型定义 | 6 | IQFormer, MCLDNN, PETCGDNN, MCFormer, FEA_T, AMCNET |
| 训练/测试脚本 | 8 | main.py, train_single.py, distill.py, test_model.py, prune_and_export.py |
| 剪枝工具 | 4 | prune.py, prune_hierarchical.py, alpha_prune.py, diagnose_pruned_weights.py |
| 部署工具 | 7 | jetson_infer.py, jetson_accuracy.py, benchmark.py, verify_onnx.py, build_trt.py, trt_inference.py, calibrate_int8.py |
| 录制数据管线 | 3 | convert_iq_to_pkl.py, finetune_recorded.py, test_recorded.py |
| 工具/可视化 | 10+ | model_loader.py, traintest.py, plot.py, loss.py, masking.py 等 |
| 文档 | 20+ | 项目介绍, 主机端手册, 部署指南, 报错记录×5, 诊断记录×2, 答辩报告 |

### 报错与解决
- 总计 ~31 条报错记录, 28 条已解决
- 5 份报错记录文件: 板端 / 多剪枝率 / 模型蒸馏 / 层级异构剪枝 / ONNX导出 / ALPHA-Prune

---

## 第八部分：后续计划 (1 页)

### 短期 (1-2 月)
- [ ] ALPHA-Prune budget-aware 选择逻辑完善
- [ ] INT8 量化 (TRT calibration)
- [ ] Multi-model Jetson benchmark (5 模型 × 3 精度横向对比)
- [ ] TRT 10.3 算子问题根因定位 (polygraphy 逐层对比 → ONNX 图手术)

### 长期 (3-6 月)
- [ ] CUDA Graph / DLA 加速
- [ ] 更多调制类型实测 (CPFSK/GFSK/PAM4/QAM64 等)
- [ ] 在线自适应剪枝 (SNR-adaptive, AutoPrune 互信息扩展)
- [ ] 论文撰写与投稿

---

## 附录：关键命令速查

```
# 训练
python train_single.py --model MCLDNN --dataset 2016.10a

# 剪枝
python utils/prune_hierarchical.py --weight weight.pt --stage-dims 0.1,0.1,0.1 --expansion 0.4 --attention 0.35

# ALPHA-Prune
python utils/alpha_prune.py --weight weight.pt --target 0.5 --plot-dir plots/

# 蒸馏 (剪枝→蒸馏恢复)
python distill.py --teacher IQFormer --teacher_weight weight.pt --student IQFormer --student_weight weight_pruned.pt --dataset 2016.10a

# ONNX 导出
python main.py --model_path weight.pt --skip_train --export_onnx --static_batch

# Jetson TRT 构建
trtexec --onnx=model.onnx --saveEngine=model_fp32_bs1.engine --noTF32

# USRP 数据转换
python utils/convert_iq_to_pkl.py --input IQdata/ --output IQdata.pkl

# 录制数据微调
python utils/finetune_recorded.py --weight weight.pt --recorded IQdata.pkl

# 录制数据测试
python utils/test_recorded.py --weight weight_ft_recorded.pt --data IQdata.pkl --per-bin 100
```
