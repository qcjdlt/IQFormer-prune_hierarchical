# 项目/任务
IQFormer 自动调制识别项目：将剪枝后模型部署到 NVIDIA Jetson AGX Orin Developer Kit，走 ONNX → TensorRT 推理路线。

# 当前目标
1. ~~在真实 Jetson AGX Orin 硬件上完成 TensorRT 构建与推理验证~~ → ✅ FP32/FP16 Engine 构建完成
2. ~~Python 推理脚本验证 (TRT 10.x API 适配)~~ → ✅ 已完成（含 venv tensorrt 链接修复）
3. ~~FP16 TensorRT 精度一致性验证 (per-SNR)~~ → ✅ 已完成
4. ~~完整性能 Benchmark (延迟/吞吐/GPU占用)~~ → ✅ 已完成
5. **多模型对比部署**：训练 MCLDNN/PETCGDNN/MCFormer/FEA_T/AMCNET → 剪枝 → ONNX → TRT → Benchmark
6. **深度优化**：多剪枝率对比、INT8量化、CUDA Graph加速
7. 整理最终部署文档与脚本

# 已完成

## 上次会话 (PC端)
- 完整阅读了项目代码，产出了项目认知报告
- 新增 `utils/model_loader.py`：共享模型加载工具，自动适配剪枝后通道数变化
- 新增 `compare_models.py`：通用模型精度对比脚本
- 修复 `deploy/verify_onnx.py` 和 `deploy/benchmark.py` 改用 `load_model_robust()`
- ONNX 验证 PASS：PyTorch vs ONNX RT max diff = 2.65e-05
- 原始 vs 剪枝精度对比完成：Avg 63.70% → 60.55% (-3.16%)
- 新增部署方案文档

## 本次会话 (PC端, 2026-06-04) — 代码规范化 & 文档完善

### 代码修改
- ✅ `main.py`: 剪枝权重命名 → `weight_pruned_{s|u}_{ratio}.pt` (区分结构化/非结构化)
- ✅ `main.py`: ONNX命名从权重名派生 → `model_pruned_s_0.30.onnx`
- ✅ `main.py`: 新增 `--skip_plot` 参数 (跳过t-SNE, 避免服务器卡死)
- ✅ `main.py` + `compare_models.py`: `matplotlib.use('Agg')` 无头服务器兼容
- ✅ `utils/quantize.py:1`: 修复脏字符 `zheg`
- ✅ `compare_models.py`: 重构为N模型对比 (`--models` + `--labels`)

### 文档产出
1. **新增 `doc/项目完整介绍.md`** — 项目目标/6模型架构详解/3数据集/剪枝/部署/7种产出解读
2. **新增 `doc/主机端操作手册.md`** — 全操作命令行(训练→剪枝→ONNX→对比→Benchmark→Jetson)

### 文档同步原则 (所有代码变更同步到相关文档)
- `doc/多模型训练与部署调用示例.md` `doc/Jetson_部署步骤指南.txt` `doc/主机端操作手册.md` 全部同步

### Jetson踩坑记录
- TRT 10.x: `--explicitBatch` 已移除, `--workspace` → `--memPoolSize`
- IQFormer ONNX 动态batch不兼容 → 按batch分别构建静态engine
- Jetson终端 `\` 续行符不可靠 → 统一单行命令

## 本次会话 (PC端, 2026-06-04 #2) — 基础设施完善 & Bug修复

### 代码修改
- ✅ **修复 `train_single.py`**: AMCNET dataset从 `'stft'` 改为 `'cp'` (AMCNET forward 期望 IQ (B,2,128) 输入，非STFT；`datasetstft.py` 返回 (B,1,32,128) 会导致 `unsqueeze(1)` 后5D tensor崩溃)
- ✅ **新增 `prune_and_export.py`**: 单输入模型剪枝+ONNX导出CLI工具 (替代手改源码模式)。`--model` `--weight` `--prune_ratio` `--dataset` 参数化
- ✅ **新增 `train_all_models.sh`**: GPU服务器批量训练5模型脚本
- ✅ **新增 `prune_all_models.sh`**: GPU服务器批量剪枝+ONNX导出脚本

### 文档同步
- `doc/多模型训练与部署调用示例.md`: 更新 §6(AMCNET修正)/§7(CLI化)/§8(新增批量脚本)/§9(新命名)
- `doc/主机端操作手册.md`: 更新 §3(CLI化)/§3.4(AMCNET input_shape修正)
- `doc/claude.md`: 新增本节 + 关键文件表更新

- ✅ **新增 `utils/diagnose_pruned_weights.py`**: 剪枝权重诊断工具 (检查reparam固化/通道数/值范围/head匹配)

### 本次会话 (PC端, 2026-06-30~07-06) — TRT 10.x 修复 & ALPHA-Prune & 蒸馏策略重构 & USRP 录制数据管线

**TRT 10.x API 适配:**
- ✅ **重写 `deploy/trt_inference.py`**: execute_async_v2→v3 + set_tensor_address
- ✅ **增强 `deploy/build_trt.py`**: config.clear_flag(TF32) + 单行命令格式
- ❌ **FP32 TRT 精度系统性下降 — 未解决**: 所有 IQFormer ONNX 在 TRT 10.3 上 logit 错误 (max diff 6-11), 已排除 TF32/优化级/cuDNN/STFT/数据/ONNX/剪枝, 根因在算子层

**ALPHA-Prune 自适应层级剪枝参数生成器:**
- ✅ **新增 `utils/alpha_prune.py`** (~550行): 校准集→失真曲线→OWL修正→ATP基线→DP求解→HierarchicalPruneConfig
- ✅ 约束: dim≤0.20, exp≤0.90, attn≤0.40; 可行性检查 `check_feasibility()`; 真实压缩率执行 `hierarchical_prune()` 获取
- ✅ 可视化: `plot_distortion_curves()` (曲线图) + `plot_distortion_heatmap()` (Stage×维度柱状对比图, 0.1步进)
- ⚠ 已知局限: DP 选最小失真非最接近 target; C_target 约束路径已完整分析, budget-aware 选择待后续实现
- ✅ 新增 `doc/ALPHA-Prune问题.txt` (4条: 压缩率估算/目标不可行/级联效应/budget-aware)

**层级剪枝修复:**
- ✅ **修复 #6**: `_prune_attention_token_dim()` 中 attn.final 输出维度从 new_token→current_dim, 解决 residual 不匹配

**蒸馏策略重构:**
- ✅ **distill.py 重构**: 新增 `--student_weight` → 标准 Teacher + 剪枝 Student + 蒸馏恢复精度 (替代旧剪枝Teacher→tiny策略)
- ✅ `build_student()` 支持从剪枝权重加载; `--teacher_is_pruned` 标记废弃

**USRP 录制数据管线:**
- ✅ **新增 `utils/convert_iq_to_pkl.py`**: .iq→pickle, per-frame DC去除 + RMS归一化 (target=0.00615)
- ✅ **新增 `utils/finetune_recorded.py`**: 录制数据微调, RML2016重放防遗忘, 仅微调深层
- ✅ **新增 `utils/test_recorded.py`**: 录制数据精度测试, per-mod+per-SNR输出
- ✅ **修复 `deploy/benchmark.py`**: benchmark_accuracy 随机采样替代顺序取前5帧
- ✅ tiny 层级剪枝模型 微调后录制数据精度: 63.92% (8PSK=61%, BPSK=86%, QAM16=50%, QPSK=59%)
- ✅ **定位 AM-DSB 高 SNR 精度崩溃根因**: STFT 仅对 I 通道计算 `stft(iq[0,:],...)`，丢弃 Q 路相位信息 → 模型无法区分幅度调制(AM-DSB)和频率调制(WBFM)，高 SNR 下 AM-DSB 仅 28%
- ✅ **金标准 STFT 参数升级**: `dataset/dataset.py:75` 从 `stft(iq[0,:], 1.0, 'blackman', 31, 30, 128)` → `stft(iq[0,:]+1j*iq[1,:], 1.0, 'blackman', 31, 30, 128)` → `np.abs(Zxx[:32,:])`。复数 IQ 输入保留完整 I/Q 相位信息，WBFM 的频率调制特征进入 STFT 幅度谱
- ✅ **同步更新 8 个文件**: `dataset/dataset.py`, `dataset/datasetstft.py`, `doc/claude.md`, `doc/单USRP闭环信号识别部署方案.md`(3处内嵌脚本+1处表格), `doc/Jetson_部署步骤指南.txt`, `doc/项目完整介绍.md`, `doc/DEPLOY_JETSON_AGX_ORIN.md`
- ⚠ **后果**: 新 STFT 特征与旧权重不兼容 → 需要**重新训练** IQFormer (旧 `weight.pt` / `weight_pruned_*.pt` / ONNX 均基于仅 I 通道 STFT)
- ⚠ **v1 修正缺陷 (2026-06-22)**: 复数输入 `stft(I+jQ)` 返回全谱 128bin → `[:32]` 仅取正频率 → WBFM 负频偏特征丢失 → 高 SNR 精度反降。**v2 修正**: I/Q 分别 STFT (real 输入→单边 65bin) → 复数合成 `|STFT(I)+j*STFT(Q)|[:32,:]`; 频率覆盖不变 (0→fs/2), I/Q 信息完整
- ✅ **WBFM 50% 天花板分析**: 定位 WBFM 在 128 点帧下的识别率物理上限（数据集调制指数随机性 + STFT 幅度丢失瞬时频率信息 + Attention 单一全局 query）

### 本次会话 (PC端, 2026-06-22 #2) — 剪枝+蒸馏协同 & 比对框架增强
- ✅ **distill.py 支持剪枝 Teacher**: 新增 `--teacher_is_pruned` 参数，调用 `load_model_robust()` 自动适配剪枝通道数变化
- ✅ **剪枝+蒸馏协同路线**: 正则提取 Teacher 文件名中的剪枝信息 → 目录命名规范 `_KD_pruned_{s|u}_{ratio}`; 文档新增 §3A.6 组合方案
- ✅ **compare_models.py 支持 IQFormer 变体**: 新增 `_load_model_smart()` 自动检测 tiny/small/medium 变体; 新增 `IQFORMER_STUDENT_CONFIGS`; 修复 depthwise conv groups 参数互斥 (#22) 和变体架构不匹配 (#23)
- ✅ **产出中期答辩报告**: `doc/中期答辩报告.md` (三部分工作: 模型优化/轻量化/边缘部署 + 5 创新点)
- ✅ **产出代码全解析**: `doc/代码全解析.md` (25 .py + shell + deploy 逐文件行级分析)
- ✅ **新增报错记录文件**: `doc/模型蒸馏模块报错.txt` (4 条蒸馏相关报错: groups冲突/state_dict架构不匹配/STFT退化/main.py蒸馏模型ONNX导出)

### 本次会话 (PC端, 2026-06-23) — main.py 职责精简 & test_model.py 独立测试脚本
- ✅ **main.py 测试阶段完全移除** (~75行): 精度计算/CSV保存/混淆矩阵/t-SNE全部删除; 测试职责移交 `test_model.py`
- ✅ **`--skip_test` 参数移除**: 测试阶段已不存在，不再需要此 flag
- ✅ **清理无用 import**: `test_epoch` / `plot_tsne` / `time` — 仅测试阶段使用的依赖全部移除
- ✅ **`test_loader` 不再创建**: 仅释放 test_dataset 内存
- ✅ **main.py 新增 IQFormer 变体自动检测**: `_IQFORMER_VARIANT_CONFIGS` + `_detect_model_variant()`
- ✅ **main.py ONNX 导出路径修复**: `--model_path` 存在时 ONNX 保存到权重文件所在目录
- ✅ **main.py log_tag 覆盖修复**: `model_save_path` 与 `log_tag` 分离 — 训练日志按操作独立
- ✅ **新增 `test_model.py`**: 独立测试脚本 — 仅加载 test 数据, 自动检测变体+适配剪枝, 结果保存到 `test_results/`
- ✅ **新增报错 #4**: `doc/模型蒸馏模块报错.txt`

### Bug 修复
- ✅ **剪枝后精度崩溃 (2016.10b)**: 根因是 `RML2016.10b.dat` 文件损坏 (pickle data truncated, ~3.3GB文件截断)。微调参数修正: lr保持 lr×0.1 (低lr精调, 避免破坏剪枝保留的优质权重), epochs从5→20(结构化)/12(非结构化), 新增 ReduceLROnPlateau+早停。重新下载数据集后验证。2016.10a基准: 63.70%→60.55% (−3.16pp) @ 30%结构化剪枝+5epoch微调

## 本次会话 (PC端, 2026-06-10) — SDR部署方案重做 & 2016.10b剪枝崩溃定位

### 分析产出 (未改代码)
- **定位 2016.10b 剪枝精度崩溃根因**: 见 `compare_results/2016.10b_*`。原始65.24%, 剪枝后全SNR拉平到~10%(随机线), 15%/30%/45%/60%结构化+非结构化30%**全崩**且与剪枝力度无关 → 凶手是共用的**微调阶段**, 非剪枝本身。代码层根因: `main.py:353-384` 微调**只追踪best_ft_acc却从不在最优轮保存**, 存的是末轮(发散)权重; 且微调在`test_loader`上进行(数据泄漏); AdamW默认weight_decay=0.01。2016.10a同代码未崩纯属那次未发散(脆弱非鲁棒)。两次对比run同文件给出0.24/0.10不同值, 佐证发散+不可复现。修复方向: 最优轮checkpoint + 训练集微调 + 关weight_decay (待用户确认是否实施)
→ ✅ **已修复 (2026-06-15)**：三Bug全部修复: (1) train_loader替换test_loader (2) 最优轮保存+加载 (3) AdamW weight_decay=0.0。详见 `doc/多剪枝率模块报错.txt` 完整记录。

### 文档产出
- **新增 `doc/单USRP闭环信号识别部署方案.md`**: 针对**单USRP+PC+Jetson**重做(旧方案需2台USRP, 单设备跑不通)。核心结论: 单USRP=单host独占, 无法PC-TX+Jetson-RX双主机; 改用**PC自发自收loopback录制→Jetson离线TRT推理**解耦架构。含 Phase0(数字回环锚定基线B≈A)/Phase1(线缆+数字AWGN, 主流程)/Phase2(空口)/Phase3(Jetson实时, 选), 全文 `jetson_infer_npz.py`(TRT10.x execute_async_v3) + `pc_rf_capture.py`, 三曲线(仿真A/数字回环B/线缆C)验证判据, 安全(TX→RX必加30dB衰减器), 幅度归一化到数据集RMS

## 本次会话 (Jetson板端) — 之前已完成

### Jetson 环境搭建
- ✅ Jetson AGX Orin 硬件到手，系统环境确认：
  - JetPack 6.1 (L4T R36.5), Ubuntu 22.04.5, Linux 5.15.185-tegra
  - CUDA 12.6, cuDNN 9.3.0.75, TensorRT 10.3.0
  - 12核 Cortex-A78AE, 61GB RAM, 57GB 存储
  - GPU: Orin (nvgpu), Compute Capability 8.7, 8 SMs, 62828 MiB
- ✅ pip3 安装 (初始缺失: `sudo apt install python3-pip`)
- ✅ 创建 iqformer_venv 虚拟环境
- ✅ 安装推理最小依赖：numpy + scipy + pycuda (仅3个包)
- ✅ trtexec 定位: `/usr/src/tensorrt/bin/trtexec`，已加入 PATH

### 文档产出
1. **新增 `Jetson_推理部署_环境配置.md`**：聚焦纯推理的最小依赖安装指南
2. **新增 `Jetson_部署步骤指南.txt`**：从传输到 Benchmark 的完整操作步骤，含 TRT 10.x 兼容推理脚本，已全部改用 `.engine` 后缀
3. **新增 `工作进度与规划.txt`**：当前进度总结与下一步计划
4. **新增 `后续工作与创新方向.md`**：5个方向12项任务的创新规划（多剪枝率/INT8/多模型/CUDA Graph/DLA/知识蒸馏等）
5. **新增 `多模型训练与部署调用示例.md`**：6个模型的训练→剪枝→ONNX导出完整调用示例
6. **新增 `utils/traintest_single.py`**：单输入模型的 train/val/test epoch 函数
7. **新增 `utils/quantize_single.py`**：单输入模型 ONNX 导出函数
8. **新增 `train_single.py`**：5个模型统一训练入口脚本（`--model MCLDNN|PETCGDNN|MCFormer|FEA_T|AMCNET`）

### Bug 修复
- ✅ TensorRT venv 导入问题：venv 默认不继承系统 site-packages，tensorrt 在 `/usr/lib/python3.10/dist-packages/`，需创建符号链接
- ✅ `inference_test.py` ENGINE_PATH 指向 `.engine` 而非 `.trt`，与 trtexec 产出一致
- ✅ 部署指南中所有文件引用从 `iqformer_fp16.trt` 统一改为 `model_fp16.engine` 实际路径
- ✅ `utils/quantize.py:1` 脏字符 `zheg` 导致 SyntaxError → 已删除
- ✅ `main.py` 剪枝权重命名改为 `weight_pruned_{ratio:.2f}.pt` (如 `weight_pruned_0.30.pt`)
- ✅ `main.py` ONNX导出命名从权重文件名派生: `weight_pruned_0.30.pt` → `model_pruned_0.30.onnx`
- ✅ `compare_models.py` 重构为支持 N 个模型同时对比 (`--models` + `--labels` 替代 `--model_a`/`--model_b`)

### 新增报错与解决
| 8 | `ModuleNotFoundError: No module named 'tensorrt'` (venv 内) | venv 默认隔离系统 site-packages | 创建符号链接: `ln -sf /usr/lib/python3.10/dist-packages/tensorrt ~/iqformer_venv/lib/python3.10/site-packages/` |
| 9 | `ln: failed to create symbolic link: File exists` | venv site-packages 目录不存在 | `mkdir -p ~/iqformer_venv/lib/python3.10/site-packages` |
| 10 | `SyntaxError` at `utils/quantize.py:1` — `zheg """` | docstring前有脏字符 | 删除 `zheg ` |
| 11 | 程序打印test_acc后不返回shell | per-SNR循环中t-SNE耗时20-60分钟 | 加 `--skip_plot` 参数跳过可视化 |
| 12 | trtexec报 `Unknown option: --explicitBatch` / `--workspace` | TRT 10.x 已移除这两个参数 | 删 `--explicitBatch`; `--workspace=N` → `--memPoolSize=workspace:N` |
| 13 | 动态batch构建报 `reshape would change volume 131072 to 8192` | ONNX trace时硬编码了batch=1 | 按batch分别构建静态engine(min=opt=max=同一值)，或用onnx-simplifier |
| 14 | trtexec报 `Could not open file model.onnx` | 用了缩写路径 | 用完整路径 `save_models/.../model.onnx` |
| 15 | `\` 续行符在Jetson终端断裂, 命令被截断 | copy-paste时换行符丢失 | **Jetson端全部使用单行命令, 不用 `\` 续行** |

### 项目理解深化
- 根目录 Excel/CSV 文件含义：`main.py` 第350-410行输出的测试结果，`Test_modA_SNR.csv`=RML2016.10a per-class精度，`Test_modB_SNR.csv`=2016.10b，`Test_2019_ACC.csv`+`Test_mod2019_SNR.csv`=HisarMod2019.1
- 三个 dataset 模块差异：`dataset.py`(IQ+STFT双输出→IQFormer)、`datasetcp.py`(IQ单输出→MCLDNN等)、`datasetstft.py`(STFT单输出→AMCNET)
- 剪枝能力：`structured_prune_hidden_dim()` 仅 IQFormer 可用 (膨胀维), `unstructured_prune()` 对所有模型通用, `hierarchical_prune()` **新增** 三阶段层级剪枝 (主通道dim + 膨胀维 + Attention)

### 关键决策
- **依赖最小化**：Jetson端只需 numpy + scipy + pycuda 三个pip包，不需要 PyTorch/timm/einops/pandas/matplotlib 等 (TRT Engine自包含)
- **trtexec 优先**：用 trtexec 命令行构建 Engine 而非 Python 脚本，规避 TRT 10.x API 兼容问题
- **文件精简传输**：只传 ONNX 模型 + 测试数据，共约200MB
- **FP16 选用**：虽然 batch=1 下加速不明显，但权重内存减半，对大batch或并发场景有利

### ONNX 验证 (板端)
- onnx.checker.check_model() 通过
- 双输入确认: input_iq [B,2,128] + input_stft [B,1,32,128]
- 输出: output_class [B,11]
- 剪枝确认: 5个 ConvEncoder_IQ 的 pwconv1 均为 [180,64,1]，3个 LocalRepresentation 保持 [64,64,1]

### TensorRT Engine 构建

| 项目 | FP32 | FP16 |
|------|------|------|
| 构建时间 | 21.5 秒 | 63.3 秒 |
| Engine 大小 | 2.10 MB | 2.08 MB |
| GPU Compute | 7.80 ms | 7.77 ms |
| Throughput | 127.7 qps | 128.2 qps |
| 构建结果 | &&&& PASSED | &&&& PASSED |
| 保存路径 | /tmp/iqformer.engine | save_models/.../model_fp16.engine |

- ⚠ FP16 构建出现 `clamp_min` 精度转换告警 (不影响正确性)
- ~~⚠ 当前 Engine 为静态 batch=1~~ → ✅ 已修复：重建时加 `--minShapes`/`--optShapes`/`--maxShapes` 启用动态batch
- ⚠ **IQFormer ONNX 动态batch构建失败** — `Reshape would change volume` 错误，ONNX trace 时 hardcode 了 batch=1。解决方案：按 batch 分别构建静态 engine（min=opt=max=同一值），或用 onnx-simplifier 清理后重试
- ⚠ trtexec 提示 "Throughput bound by Enqueue Time" — CPU kernel launch 开销占主导

### 性能数据 (trtexec 初步测试, batch=1)
- GPU Compute Time: 7.77-7.80 ms (FP16/FP32)
- H2D Latency: ~0.017 ms
- D2H Latency: ~0.008 ms
- Host Latency: ~7.80 ms (含 CPU enqueue)
- 加上 scipy STFT 预处理 (~0.5ms) 后，端到端预计 ~8-9ms

## 本次会话 (PC端, 2026-06-26) — 层级剪枝模块 & 部署脚本修复

### 代码修改
- ✅ **新增 `utils/prune_hierarchical.py`** (790行): 层级结构化剪枝模块，支持三阶段独立剪枝:
  - Phase 1 — Stage-dim 主通道剪枝: 同一 Stage 内所有 block 共享 keep_idx，动态 per-stage 剪枝率
  - Phase 2 — Block-expansion 膨胀维剪枝: 委托 `structured_prune_hidden_dim()`（已有逻辑）
  - Phase 3 — Attention token_dim 剪枝: 独立控制 `token_dim` 缩减
  - 配置类 `HierarchicalPruneConfig` 支持 `.uniform()` / `.dim_only()` / `.expansion_only()` 快捷构造
  - 全部导入 `utils/prune.py` 公开函数，保持向后兼容
  - 全功能层级剪枝 (dim+expansion+attention) 可达 **-45.5%** 参数压缩
- ✅ **修复 `deploy/benchmark.py`**: benchmark_accuracy() STFT 与 dataset/dataset.py:78-80 金标准对齐 (I/Q分别STFT→复数合成→np.abs[:32,:])，消除 ComplexWarning
- ✅ **修复 `deploy/benchmark.py`**: 两处 `load_model_robust` → `load_model_smart` (报错 #5)
- ✅ **修复 `deploy/verify_onnx.py`**: 一处 `load_model_robust` → `load_model_smart` (报错 #5)
- ✅ **增强 `utils/model_loader.py`**: 新增 `load_model_smart()` 共享入口 (+70行) — 自动检测 IQFormer 变体(tiny/small/medium)+委托 `load_model_robust` 处理剪枝
- ✅ **增强 `deploy/benchmark.py`**: benchmark_accuracy() 添加 [1/5]~[5/5] 分阶段进度+per-bin 实时报告，解决长时间静默运行问题
- ✅ **扩展 `utils/model_loader.py` 的 `load_model_robust()`**: 新增 Conv2d/BN1d/BN2d/Linear/LSTM 六种模块类型处理 + 独立 Parameter fixup，支持层级剪枝权重加载
- ✅ **完善 `utils/prune_hierarchical.py`**: 
  - 自动 BiLSTM 同步 (Stage 0 dim 变→重建 LSTM hidden_size)
  - 统一 dim (无 Embedding 层时强制所有 Stage 同 dim)
  - 偶数取整 (BiLSTM 输出 = 2*hidden)
  - LSTM 权重切片 (从旧权重按维度 min 保留重要 units)
  - **新增 `--finetune` 微调 CLI** (剪枝后自动微调恢复精度: AdamW weight_decay=0, ReduceLROnPlateau, 早停, best checkpoint)
  - 微调后保存至原模型同目录 `weight_hierarchical_{d,}_{e,}_{a,}_{ft}.pt` (文件名编码剪枝参数)
- ✅ **修复 `test_model.py`**: 模型加载段统一为 `load_model_smart()` (覆盖标准/剪枝/变体/层级剪枝, 报错 #4)
- ✅ **修复 `distill.py`**: `build_teacher()` IQFormer 分支统一用 `load_model_smart()` (覆盖标准/剪枝/变体/层级剪枝 Teacher); `--teacher_is_pruned` 仍可用但仅影响目录命名（层级剪枝权重支持 `_hierarchical_` 后缀）
- ✅ **新增 `deploy/jetson_infer.py`** (155行): Jetson TRT 10.x 推理验证 CLI (`--engine` `--dataset`)，自动识别双输入/单输入模型，金标准 STFT
- ✅ **新增 `deploy/jetson_accuracy.py`** (115行): Jetson TRT 10.x 精度验证 CLI (`--engine` `--data` `--max-samples`)，per-SNR 汇总 + 进度条
- ✅ **增强 `utils/quantize.py`**: 新增 `static_batch` 参数 (导出静态batch ONNX, 无 dynamic_axes); `main.py` 新增 `--static_batch` flag
- ✅ **修复 `utils/quantize.py`**: opset 13→18 (消除 PyTorch 2.x version_converter 警告) + export 前 `zero_grad` (消除 LSTM _flat_weights 警告)
- ✅ **修复 `deploy/jetson_infer.py`**: `outputs[0]`→`outputs_info[0]` 参数名拼写错误

### 文档同步
- `doc/claude.md`: 新增本节 + 关键文件表更新
- `doc/代码全解析.md`: 新增 §prune_hierarchical.py 章节
- `doc/项目完整介绍.md`: 更新剪枝系统章节
- `doc/主机端操作手册.md`: 新增层级剪枝命令示例
- `doc/多模型训练与部署调用示例.md`: 新增层级剪枝调用示例
- `doc/模型蒸馏模块报错.txt`: 追加报错 #5 (benchmark.py/verify_onnx.py load_model_robust + tiny 变体)
- `doc/层级异构剪枝报错.txt`: **新增** 层级剪枝相关报错记录 (#1 compare加载失败, #2 Stage间dim不匹配, #3 LSTM维度不一致)

### Bug 修复
- ✅ **STFT ComplexWarning**: `benchmark.py:156` 旧代码 `stft(iq[0,:]...) → .astype(np.float32)` 丢弃复数虚部 → 改为 I/Q 分别 STFT+复数合成+np.abs 金标准
- ✅ **benchmark_accuracy 卡死假象**: 旧版循环无任何输出 → 新增 per-bin 进度报告 ([1/5]~[5/5] 阶段 + per-bin acc 打印)

### 报错新增
| 25 | `ComplexWarning: Casting complex values to real` @ benchmark.py | 旧 STFT 仅处理 I 通道，复数→float32 丢弃虚部 | 同步 dataset/dataset.py:78-80 金标准 STFT |
| 5 | `RuntimeError: state_dict mismatch` @ benchmark.py/verify_onnx.py | `load_model_robust()` 无法处理 tiny 变体架构差异 | 新增 `load_model_smart()` → benchmark.py/verify_onnx.py 统一调用 |


# 未完成 / 待办

**P0（当前推进）**
- [ ] 训练 MCLDNN/PETCGDNN/MCFormer/FEA_T/AMCNET 五个模型
- [ ] 各模型非结构化剪枝 (30%) + ONNX导出
- [ ] 各模型 Jetson TRT 部署 + Benchmark → 横向对比报告

**P1（后续深度优化）**
- [ ] INT8 量化 (需校准数据)
- [x] ALPHA-Prune 自适应剪枝参数生成 ✅
- [x] 层级剪枝蒸馏策略重构 ✅
- [ ] 多剪枝率对比 (15%/30%/45%/60%) → Pareto曲线

**P2（创新方向）**
- [x] ALPHA-Prune → `utils/alpha_prune.py` ✅
- [x] 剪枝→蒸馏精度恢复 (`distill.py --student_weight`) ✅
- [x] 自采/OTA 真实信号验证 (4类63.92%) ✅
- [ ] DLA 卸载实验
- [ ] 多流并发推理

# 关键决策 (更新)

| 决策 | 结论 | 理由 |
|------|------|------|
| 部署目标 | Jetson AGX Orin，放弃 FPGA/Vitis AI | IQFormer 含 BiLSTM+自定义 Attention，TensorRT 原生支持 |
| 部署模型 | 剪枝后模型 `weight_pruned.pt` | 参数减少 19%，180ch |
| 推理精度 | **FP16** (已确认可用) | batch=1 加速有限但权重减半，大batch更有利 |
| TRT 构建工具 | **trtexec 命令行** | 绕过 TRT 10.x Python API 变更问题 |
| Jetson 依赖 | **仅 numpy+scipy+pycuda** | TRT Engine 自包含，不需要 PyTorch/timm/einops |
| STFT 预处理 | 模型外 `scipy.signal.stft` 在线计算 | 参数: `stft(iq[0,:]+1j*iq[1,:], 1.0, 'blackman', 31, 30, 128)` → `np.abs(Zxx[:32,:])` |
| 文件传输 | 仅传 ONNX + 测试数据 (~200MB) | 不传 model/utils/deploy 等 Python 源码 |

# 板端环境速查

```
硬件: Jetson AGX Orin (64GB) | GPU: Orin | CC: 8.7 | SMs: 8
系统: JetPack 6.1 / L4T R36.5 / Ubuntu 22.04.5
CUDA: 12.6 | cuDNN: 9.3 | TensorRT: 10.3
Python: 3.10.12 (venv: ~/iqformer_venv)
trtexec: /usr/src/tensorrt/bin/trtexec
用户: zwx | IP: 192.168.137.2
```

# 关键文件 (更新)

| 文件 | 与当前任务的关系 |
|------|----------------|
| `main.py` | IQFormer 训练/剪枝/ONNX导出总入口 (PC端) |
| `test_model.py` | **新增** IQFormer 独立测试脚本 (仅加载test数据, 自动检测变体+适配剪枝) |
| `train_single.py` | **新增** 其余5个模型统一训练入口 |
| `prune_and_export.py` | **新增** 单输入模型剪枝+ONNX导出CLI工具 (--model/--weight/--prune_ratio) |
| `train_all_models.sh` | **新增** GPU服务器批量训练5模型脚本 |
| `prune_all_models.sh` | **新增** GPU服务器批量剪枝+ONNX导出脚本 |
| `compare_models.py` | N模型精度对比; **新增 `_load_model_smart()` 自动检测IQFormer变体(tiny/small/medium)** |
| `distill.py` | 知识蒸馏脚本 (Teacher→Student, 同架构/跨架构, 6模型全支持; **新增剪枝Teacher支持 via --teacher_is_pruned**) |
| `model/IQFormer.py` | IQFormer 模型定义 |
| `model/MCLDNN.py` | MCLDNN 模型定义 |
| `model/PETCGDNN.py` | PETCGDNN 模型定义 |
| `model/MCFormer.py` | MCFormer 模型定义 |
| `model/FEA_T128.py` | FEA_T 模型定义 |
| `model/AMCNET.py` | AMC_Net 模型定义 |
| `dataset/dataset.py:75` | **STFT参数金标准** (IQFormer用) |
| `dataset/datasetcp.py` | 单输入数据集 (MCLDNN/PETCGDNN/MCFormer/FEA_T用) |
| `dataset/datasetstft.py` | STFT数据集 (AMCNET用) |
| `utils/model_loader.py` | 共享模型加载工具; **新增 `load_model_smart()` 自动检测变体(tiny/small/medium)+剪枝适配** |
| `utils/prune.py` | 剪枝逻辑 (`structured_prune_hidden_dim`仅IQFormer, `unstructured_prune`通用) |
| `utils/prune_hierarchical.py` | **新增** 层级结构化剪枝: Stage-dim主通道 + Expansion膨胀维 + Attention 三阶段独立剪枝, 支持动态 per-stage 剪枝率 (全功能可达 -45.5%) |
| `utils/quantize.py` | 双输入ONNX导出 (IQFormer) |
| `utils/quantize_single.py` | **新增** 单输入ONNX导出 (其余5模型) |
| `utils/traintest_single.py` | **新增** 单输入模型训练/测试函数 |
| `save_models/.../model.onnx` | 部署用 ONNX (IQFormer, 剪枝后180ch) |
| `save_models/.../model_fp16.engine` | **FP16 TRT Engine** (2.08 MB) |
| `doc/Jetson_推理部署_环境配置.md` | 板端最小依赖安装指南 |
| `doc/Jetson_部署步骤指南.txt` | 完整部署操作步骤 + TRT 10.x 推理脚本 |
| `doc/工作进度与规划.txt` | 当前进度总结 |
| `doc/后续工作与创新方向.md` | 5方向12任务创新规划 |
| `doc/多模型训练与部署调用示例.md` | 6模型训练到部署调用示例 |
| `doc/项目完整介绍.md` | 完整项目介绍：目标/6模型架构/3数据集/剪枝/部署管线/7种产出解读 |
| `doc/主机端操作手册.md` | PC端全操作命令行代码 (训练→剪枝→ONNX→对比→Benchmark→Jetson) |
| `doc/板端报错记录.txt` | Jetson端所有报错及解决方案 (含TRT 10.x API变更) |
| `doc/多剪枝率模块报错.txt` | 多剪枝率实验报错记录 |
| `doc/实时信号识别部署方案.md` | **新增** PC-TX→USRP2944→Jetson-RX 闭环部署框架 (双USRP双主机实时方案, IQ生成+发射+接收+推理+验证) |
| `doc/单USRP闭环信号识别部署方案.md` | **新增** 单USRP实测路线: PC自发自收录制→Jetson离线TRT推理 (解耦, 单设备可跑通; 含 jetson_infer_npz.py / pc_rf_capture.py 全文 + Phase0/1/2 + 三曲线验证判据) |
| `doc/USRP部署相关报错.txt` | **新增** USRP/SDR部署相关报错与解决方案 (Phase0数据集导出/STFT/射频等) |
| `doc/代码全解析.md` | **新增** 所有代码文件详解 (结构/逻辑/行号, 覆盖25个.py + shell + deploy) |
| `doc/中期答辩报告.md` | **新增** 中期答辩报告 (三部分工作: 模型优化/轻量化/边缘部署, 创新点+工作量汇总) |
| `doc/模型蒸馏模块报错.txt` | **新增** 蒸馏+剪枝协同相关报错记录 (groups冲突/state_dict架构不匹配/STFT退化) |

# 报错与排查 (更新)

| # | 报错 | 原因 | 解决 |
|---|------|------|------|
| 1 | `pip3: command not found` | Jetson 刷机后未预装 pip3 | `sudo apt install -y python3-pip` |
| 2 | `trtexec: command not found` | trtexec 不在默认 PATH | 找到 `/usr/src/tensorrt/bin/trtexec`, 追加到 `~/.bashrc` PATH |
| 3 | `externally-managed-environment` | 系统 Python 受保护 | 创建 venv 或加 `--break-system-packages` |
| 4 | `cannot access libcublas*` | JetPack 6.1 库路径变化 | 不影响功能，TensorRT 通过 LD_LIBRARY_PATH 自动找到 |
| 5 | FP16 构建 `clamp_min` warning | FP32→FP16 精度转换 | 不影响正确性，正常现象 |
| 6 | 首次 trtexec 报 "Model missing or format not recognized" | 使用了 `~` 路径简写 | 改用 `$HOME` 或绝对路径 |
| 7 | TRT 10.x `deploy/trt_inference.py` 不兼容 | 该脚本使用 `execute_async_v2` (TRT 8.x)，TRT 10.x 已移除 | ✅ 已重写为 `execute_async_v3` + `set_tensor_address` (参照 jetson_infer.py) |
| 16 | `IndentationError: unexpected indent` @ `python -c` 多行代码 | 多行命令含前导空格, Python解析为缩进块 | 用 heredoc 写入临时.py文件执行, 避免-c缩进问题 |
| 17 | `SyntaxError: Non-UTF-8 code '\xb6'` @ jetson_infer_npz.py:4 | 文件编码损坏, 中文字节被截断 | 删除后 heredoc 重建文件 (纯UTF-8); 或添加 `# -*- coding: latin-1 -*-` |
| 18 | `Too many levels of symbolic links` @ model_fp16.engine | engine 路径是损坏的符号链接 (循环/过深) | `rm` 后重新 `trtexec --saveEngine` 构建 |
| 19 | bash 将 Python 参数当独立命令执行 | 命令被换行拆成多行, Jetson不支持 `\` 续行 | 严格单行: `python3 script.py arg1 arg2` |
| 20 | `OSError [Errno 40] Too many levels of symbolic links` @ model_fp16.engine | engine 路径是损坏的符号链接 (ELOOP) | `rm` 坏链接后 `trtexec --saveEngine` 重建, 确认为常规文件 |
| 21 | AM-DSB 高 SNR 仅 28%, 大量误判为 WBFM | STFT 仅取 I 通道 `stft(iq[0,:],...)`, 丢弃 Q 路相位信息 → FM/AM 不可区分 | 改为复数IQ输入: `stft(iq[0,:]+1j*iq[1,:],...)`→`np.abs(Zxx[:32,:])`; 需重新训练 |
| 22 | `ValueError: in_channels must be divisible by groups` @ compare蒸馏tiny模型 | `load_model_robust()` groups=old_conv.groups 硬编码; 标准depthwise groups=64 vs tiny in_ch=32 | 检测 depthwise conv → groups=new_in_ch; 同步更新 `dataset.py` 到服务器 |
| 23 | `RuntimeError: Missing/Unexpected key(s)` @ tiny 模型 load_state_dict | tiny 模型架构(32dim/1layer)与标准(64dim/2-3layer)完全不同; `load_model_robust` 仅处理Conv1d → 架构级差异需重构建 | `compare_models.py` 新增 `_load_model_smart()`: 路径检测变体类型(tiny/small/medium)→构建正确架构+直接load |
| 24 | 新STFT后 WBFM 高SNR精度反而下降 | v1修正 `stft(I+jQ,..)`→全谱128bin→`[:32]`仅取正频率低32bin, 丢弃负频率(128bin中bin64-127) → FM的负频偏特征丢失 | v2修正: I/Q分别STFT(real输入→单边谱65bin)→复数合成 `|STFT(I)+j*STFT(Q)|[:32,:]`; shape保持(32,T), 频率覆盖不变, I/Q信息完整 |
| 25 | IQFormer ONNX→TRT 10.3 精度系统性下降 (tiny -8.44pp / 标准剪枝 -2.80pp / 全新未剪枝 logit diff=6.53) | IQFormer ONNX 图结构 (BiLSTM/depthwise Conv/EfficientAdditiveAttention) 在 TRT 10.3 上系统性不兼容。已排除: TF32/优化级别/cuDNN/STFT/数据/ONNX导出/剪枝/蒸馏 | 调查中 → opset=13 测试 → 逐层对比 → 算子替换。详细: `doc/Jetson_TRT精度异常问题记录.md` |

# 风险与注意事项

1. **`dataset/dataset.py:75` 是 STFT 参数的金标准**：I/Q分别STFT(real输入→单边谱65bin)后复数合成 `|STFT(I) + j*STFT(Q)|[:32,:]`，部署时任何不一致都导致精度漂移
2. ~~**当前 Engine 是静态 batch=1**~~：→ ✅ 已解决。重建 TRT Engine 时必须带 `--minShapes`/`--optShapes`/`--maxShapes`，否则 trtexec 回退到 ONNX dummy_input 的固定 batch=1
3. **FP16 batch=1 加速有限 (~0.4%)**：模型太小，瓶颈在 CPU enqueue 而非 GPU
4. **trtexec 报告 "Throughput bound by Enqueue Time"**：考虑用 `--useCudaGraph` 优化
5. **`/tmp/iqformer.engine` 重启丢失**：FP32 engine 需 mv 到项目目录
6. **TensorRT 10.x API 与项目 deploy/ 脚本不兼容**：推理必须用指南内嵌的新脚本

# 关键命令 (板端)

```bash
# 激活环境
source ~/iqformer_venv/bin/activate
cd ~/IQFormer-main

# 构建 FP16 Engine (Jetson端, 单行命令 — 不要用 \ 续行!)
# ⚠ --explicitBatch 已移除(10.x); --workspace → --memPoolSize=workspace:N
# ⚠ IQFormer ONNX 动态batch不兼容, 按batch分别构建静态engine(min=opt=max=同一值)

# batch=1 engine
trtexec --onnx=save_models/model_2016.10a_60_256_0.001_IQFormer/model.onnx --saveEngine=save_models/model_2016.10a_60_256_0.001_IQFormer/model_bs1.engine --fp16

# batch=16 engine
trtexec --onnx=save_models/model_2016.10a_60_256_0.001_IQFormer/model.onnx --saveEngine=save_models/model_2016.10a_60_256_0.001_IQFormer/model_bs16.engine --fp16 --minShapes=input_iq:16x2x128,input_stft:16x1x32x128 --optShapes=input_iq:16x2x128,input_stft:16x1x32x128 --maxShapes=input_iq:16x2x128,input_stft:16x1x32x128

# 延迟 Benchmark
trtexec --loadEngine=save_models/.../model_bs1.engine --iterations=5000 --warmUp=500

# 监控 GPU
tegrastats --interval 500
```

# 下次启动提示词

> 请先不要改动任何代码，对项目文件进行一个全面细致的理解，对每块代码文件和每份文档都进行阅读，我正在继续 IQFormer 项目在 Jetson AGX Orin 上的部署工作。请先读 doc/claude.md 了解上下文。
> 当前进度：
>
> - IQFormer FP32/FP16 TRT Engine 已构建完成，推理+精度+Benchmark验证全部通过
> - 多模型训练框架已搭建：`train_single.py` 支持 MCLDNN/PETCGDNN/MCFormer/FEA_T/AMCNET
> - `prune_and_export.py` CLI 工具已完成 (替代手改源码)
> - `train_all_models.sh` / `prune_all_models.sh` 批量脚本已完成
> - 已修复：AMCNET dataset 从 stft→cp (forward 期望 IQ 输入，非 STFT)
> - Jetson踩坑记录：TRT 10.x API变更、动态batch限制、路径/续行符问题
> - SDR硬件: NI USRP-2944 ×1 (TX连接PC/10GbE, RX连接Jetson/GigE, 或单台双通道复用)
- 部署架构: PC生成IQ波形 → USRP-2944 TX上变频发射 → 空口 → USRP-2944 RX下变频 → Jetson TRT推理 → 闭环精度验证
- 参考文档：`doc/项目完整介绍.md` `doc/主机端操作手册.md` `doc/Jetson_部署步骤指南.txt` `doc/实时信号识别部署方案.md`
>
> ⚠ 工作方式要求（请保持）：
> - 修改代码后，同步更新所有相关文档中的命令/路径/文件名引用
> - 报错信息追加到对应报错记录文件，包含原因+解决+状态
> - 板端命令使用单行格式（Jetson终端 \ 续行符不稳定）
