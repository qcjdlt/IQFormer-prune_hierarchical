# 单 USRP-2944 闭环信号识别部署方案（实测路线）

> **适用硬件**：1 台 NI USRP-2944（X310 架构，2 路 UBX 子板）+ 1 台主机 PC（Windows/Linux 均可，**支持以太网直连，无需 PCIe 转接头**）+ 1 台 Jetson AGX Orin
> **目标**：验证"经过真实射频链路（DAC→上变频→线缆/空口→下变频→ADC）的信号，能否被 Jetson 上的 TensorRT 引擎正确识别"
> **日期**：2026-06-16（更新：新增 Windows + GNU Radio + 以太网直连方案）
> **与旧方案的区别**：`doc/实时信号识别部署方案.md` 假设 **2 台 USRP**（PC-TX + Jetson-RX 双主机实时流）。本方案针对 **单台 USRP** 重新设计，采用"PC 自发自收录制 → Jetson 离线 TRT 推理"的解耦架构，**单设备即可跑通**。
> **前提**：IQFormer 已完成训练/剪枝/ONNX 导出（见 `doc/主机端操作手册.md`），Jetson 端环境已就绪（venv + TensorRT 10.3，见 `doc/Jetson_推理部署_环境配置.md`）。
> **平台选择**：本方案同时覆盖 **Linux（Python UHD 脚本）** 和 **Windows（GNU Radio GRC 流图）** 两条路线。Windows 用户推荐使用 GNU Radio 替代 Python UHD API，避免在 Windows 上折腾 pip install uhd 的兼容性问题。

---

## 目录

1. [可行性分析与架构选型](#一可行性分析与架构选型)
2. [硬件清单与连线](#二硬件清单与连线)
3. [软件环境准备](#三软件环境准备)
4. [前置：模型与 TRT Engine 准备](#四前置模型与-trt-engine-准备)
5. [Phase 0：数字回环 — 先验证推理链路本身](#五phase-0数字回环--先验证推理链路本身)
6. [Phase 1：线缆回环 + 数字 AWGN（主流程）](#六phase-1线缆回环--数字-awgn主流程)
7. [Phase 2：空口测试（可选）](#七phase-2空口测试可选)
8. [Phase 3：Jetson 实时版（可选，进阶）](#八phase-3jetson-实时版可选进阶)
9. [信号识别验证方法与判据](#九信号识别验证方法与判据)
10. [常见问题与排查](#十常见问题与排查)
11. [文件清单与一键流程](#十一文件清单与一键流程)
12. [附录A：Python UHD 脚本 (Linux)](#十二附录a-python-uhd-脚本-linux)
13. [附录B：GNU Radio 流图方案 (Windows 推荐)](#十三附录b-gnu-radio-流图方案-windows-推荐)
14. [附录C：硬件连接 — 以太网直连 USRP (无需 PCIe)](#十四附录c-硬件连接--以太网直连-usrp-无需-pcie)

---

## 一、可行性分析与架构选型

### 1.1 核心约束：一台 USRP 只能被一个主机独占

USRP-2944 基于 Ettus **X310**，通过 **PCIe(MXIe) 或 10GbE/1GbE** 连接到**一台**主机，UHD 进程**独占整台设备**。它虽有 2 路收发通道（2 块 UBX-160 子板），但两路由**同一个 host 进程**统一控制。

因此旧方案"PC 控制 TX 通道 + Jetson 控制 RX 通道"在单台 USRP 上**物理不可能** —— 设备不能同时被 PC 和 Jetson 占用。

### 1.2 单台 USRP 唯一可行的闭环：单主机自发自收（loopback）

一个 UHD 进程同时开 **TX streamer（通道 0 / 子板 A）** 和 **RX streamer（通道 1 / 子板 B）**，子板 A 的 `TX/RX` 口经 **SMA 线 + 衰减器** 接到子板 B 的 `RX2` 口（或两根天线空口）。一发一收，全在一台机器完成。这是 UHD 的标准用法。

### 1.3 架构选型：PC 录制 + Jetson 推理（解耦，推荐）

NI 通常随 2944 配 **PCIe 板卡**插在 PC 上，所以 **USRP 物理上挂在 PC**（且 x86 装 UHD 远比 ARM 容易）。验证的核心命题是"Jetson 的 TRT 引擎能否识别真实射频信号"，**不要求实时**——只要 Jetson 推理的是真实采集的、带硬件损伤的 IQ 帧即可。于是把"射频采集"与"模型推理"解耦：

```
┌─────────────── 主机 PC (x86) ───────────────┐         ┌──────── Jetson AGX Orin ────────┐
│  USRP-2944 (PCIe / 10GbE)                    │         │                                 │
│  ① 生成已知调制 IQ 波形 (数字AWGN控制SNR)     │         │  ④ 加载 FP16 TRT Engine          │
│  ② 通道0 TX ─SMA线+30dB衰减器→ 通道1 RX      │  scp    │  ⑤ 对真实采集帧逐帧 TRT 推理      │
│  ③ 录制接收IQ帧 + 标签 → captured_full.npz ──┼────────→│  ⑥ 预测 vs 标签 → 精度/混淆矩阵   │
└──────────────────────────────────────────────┘         └─────────────────────────────────┘
            "真实射频环境" 在这里引入                       "Jetson 端识别能力" 在这里验证
```

> Jetson 实时版（USRP 改挂 Jetson、单进程 TX+RX+推理）见 [Phase 3](#八phase-3jetson-实时版可选进阶)，复杂度高，建议解耦版跑通后再做。

### 1.4 带宽与安全核算（必须确认）

| 项 | 取值 / 要求 | 理由 |
|----|------------|------|
| 采样率 | **建议 5 MS/s**（≤ 25 MS/s 即可） | 模型只看 128 点/帧，采样率仅决定符号定时；低速率让 1GbE 也能全双工 |
| 同时 TX+RX 带宽 | 5 MS/s × 2 流 × 4 B × 8 = **320 Mbps** < 1 Gbps | 1GbE 即可承载；若用 10GbE 可放宽到 20 MS/s |
| SNR 控制 | **发射前在基带数字加 AWGN** | 线缆近无噪，数字 AWGN 精确复现数据集 per-SNR，可直接对标仿真曲线 |
| ⚠ TX→RX 连接 | **必须串接 30 dB 固定衰减器** | USRP TX 可达 0~+10 dBm，RX 最大输入约 −15 dBm，**直连会烧毁接收前端** |
| 中心频率 | 线缆回环任选，如 915 MHz / 2.4 GHz | 两子板 LO 独立但共用同一 10 MHz 参考，残余频偏极小（数据集本就含频偏） |

> **结论：方案可行。** 单 USRP + PC + Jetson，采用解耦录制-推理路线即可完成"真实射频信号 → Jetson 识别"的闭环验证。

---

## 二、硬件清单与连线

### 2.1 清单

| 设备 | 数量 | 说明 |
|------|:---:|------|
| NI USRP-2944 | 1 | X310 架构，2 块 UBX-160 子板（标记为 A:0 / B:0） |
| 主机 PC (Windows/Linux) | 1 | 带千兆 RJ45 网口即可，**无需 PCIe 转接头** |
| Jetson AGX Orin | 1 | JetPack 6.1 / TRT 10.3，已建 `~/iqformer_venv` |
| **SFP+ 转 RJ45 模块 (1000BASE-T)** | 1 | **关键**：插入 USRP 的 SFP+ 口 0，转出 RJ45 网口 |
| 网线 (Cat5e 以上) | 2 | PC ↔ USRP（直连），PC ↔ Jetson（传文件或通过路由器） |
| SMA 线缆 | 2 | TX/RX ↔ 衰减器 ↔ RX2 |
| **30 dB SMA 固定衰减器** | 1 | **必须**，保护 RX 前端 |
| SMA 天线 | 2 | 仅 Phase 2 空口测试用 |

> ⚠️ **无 PCIe 转接头时的连接方式**：USRP-2944 背面有 2 个 SFP+ 口（标注 0 和 1）。插入 **SFP+ 转 RJ45 模块（1000BASE-T SFP）** 后，即可用普通网线连接 PC 的 RJ45 网口。SFP 模块选择见 [附录C](#十四附录c-硬件连接--以太网直连-usrp-无需-pcie)。

### 2.2 连线（务必断电操作，先接衰减器再上电）

**射频连线**（线缆回环）：
```
USRP 子板 A 的 [TX/RX] 口 ──SMA线── [30dB 衰减器] ──SMA线── USRP 子板 B 的 [RX2] 口
```

**数据连线**（无 PCIe，以太网直连）：
```
PC 千兆 RJ45 网口 ──网线── [SFP+转RJ45模块] → USRP SFP+ 口 0
```

**控制/传输连线**：
```
PC ── 网线/路由器 ── Jetson  (用于 scp 传文件；或用 U 盘)
```

> **PC↔USRP 网络配置**见 [附录C](#十四附录c-硬件连接--以太网直连-usrp-无需-pcie)。PC↔Jetson 仅用于传文件（`scp` 走任意网段即可，无需高速链路）。

---

## 三、软件环境准备

### 3.1 主机 PC — Linux (Python UHD 路线)

```bash
# UHD 驱动 + Python 绑定
sudo apt install -y uhd-host libuhd-dev python3-uhd
sudo uhd_images_downloader            # 下载 X310 FPGA 镜像

# 仿真/波形生成依赖
pip install numpy scipy

# 确认设备可见
uhd_find_devices                      # 应出现 type=x300 的设备
uhd_usrp_probe --args "type=x300"     # 确认 2 块子板 + 可用增益范围
```

### 3.1-B 主机 PC — Windows (GNU Radio 路线，推荐)

> **为什么推荐 GNU Radio？** (1) Windows 上 `pip install uhd` 需要 MSVC 编译工具链，容易出错；(2) GNU Radio Windows 安装包自带 UHD 驱动，开箱即用；(3) GRC 流图可视化搭建 TX/RX，实时频谱监控，调试效率远高于纯脚本。

```powershell
# 1. 下载 GNU Radio Windows 安装包
#    https://github.com/radioconda/radioconda/releases
#    下载 radioconda-*-Windows-x86_64.exe 并安装
#    这会同时安装: GNU Radio + UHD + gr-uhd + Python + NumPy/SciPy

# 2. 打开 Radioconda Prompt (开始菜单搜索)
#    确认 UHD 设备工具可用:
uhd_find_devices
uhd_usrp_probe --args "type=x300"

# 3. 如未自动安装 gr-uhd (GNU Radio 的 UHD 模块):
conda install -c conda-forge gnuradio-uhd

# 4. 确认 GNU Radio Companion 可用:
#    开始菜单 → GNU Radio Companion (或命令行: gnuradio-companion)
```

> **关键提示**：USRP-2944 需要 FPGA 镜像才能工作。首次使用时，USRP 上电后会自动从主机加载 FPGA 镜像。在 Windows 上，UHD 会自动查找镜像文件（由 `uhd_images_downloader` 预下载到 `C:\Program Files\UHD\share\uhd\images\`）。如果用 radioconda 安装，路径为 `<conda_env>\share\uhd\images\`。

**Python 环境确认** (radioconda 自带，无需额外安装)：
```powershell
python -c "import numpy; print('numpy', numpy.__version__)"
python -c "from scipy.signal import stft; print('scipy STFT OK')"
python -c "import uhd; print('UHD', uhd.__version__)"
```

### 3.2 Jetson（推理端，已有环境只需确认）

```bash
source ~/iqformer_venv/bin/activate
python3 -c "import tensorrt, pycuda, numpy, scipy; print('TRT', tensorrt.__version__, 'OK')"
```

> Jetson 端推理只需 `numpy + scipy + pycuda + tensorrt`，**不需要 PyTorch/UHD**（解耦版 Jetson 不接 USRP）。

---

## 四、前置：模型与 TRT Engine 准备

### 4.1 PC 端：导出剪枝后 ONNX（若尚未导出）

```bash
# IQFormer 结构化剪枝模型导出 ONNX（已有 weight 时跳过训练）
python main.py --database_choose 2016.10a \
    --model_path save_models/model_2016.10a_60_256_0.001_IQFormer/weight_pruned_s_0.30.pt \
    --skip_train --export_onnx --skip_plot
# 产出: save_models/model_2016.10a_60_256_0.001_IQFormer/model_pruned_s_0.30.onnx
#       （原始权重导出则为 model.onnx）
```

### 4.2 传输 ONNX 到 Jetson

```bash
ONNX_DIR="save_models/model_2016.10a_60_256_0.001_IQFormer"
scp ${ONNX_DIR}/model.onnx        zwx@192.168.137.2:~/IQFormer-main/${ONNX_DIR}/
scp ${ONNX_DIR}/model.onnx.data   zwx@192.168.137.2:~/IQFormer-main/${ONNX_DIR}/   # 若存在外部权重文件
```

### 4.3 Jetson 端：构建 FP16 Engine（单行命令，batch=1 静态即可，逐帧推理）

```bash
trtexec --onnx=save_models/model_2016.10a_60_256_0.001_IQFormer/model.onnx --saveEngine=save_models/model_2016.10a_60_256_0.001_IQFormer/model_fp16.engine --fp16
```

> ⚠ TRT 10.x：不要加 `--explicitBatch`（已移除）；`--workspace=N` → `--memPoolSize=workspace:N`。
> ⚠ 逐帧识别用 batch=1 静态 engine 即可，**无需动态 batch**（IQFormer ONNX 动态 batch 有 `Reshape volume` 问题，见 `doc/板端报错记录.txt`）。

---

## 五、Phase 0：数字回环 — 先验证推理链路本身

**目的**：在引入任何射频不确定性前，确认"Jetson TRT 引擎 + STFT 预处理"在**数据集样本**上能复现 PC 端精度。若此步对不上，后续 RF 阶段的任何偏差都无法归因。**这是整个流程的"基准锚点"，务必先做。**

### 5.1 PC 端：导出数据集样本 + 金标准 STFT

```bash
python -c "
import pickle, numpy as np
from scipy.signal import stft
data = pickle.load(open('dataset/RML2016.10a_dict.pkl','rb'), encoding='latin1')
classes=['8PSK','BPSK','CPFSK','GFSK','PAM4','QAM16','QAM64','QPSK','AM-DSB','AM-SSB','WBFM']
iqs,sps,labs,snrs=[],[],[],[]
for (m,snr),s in data.items():
    if m not in classes: continue
    for x in s[:20]:                                     # 每个(调制,SNR)取20帧
        x=x.astype('float32')
        z=np.abs(stft(x[0,:]+1j*x[1,:],1.0,'blackman',31,30,128)[2])[:32,:]  # ← 复数IQ STFT幅度
        iqs.append(x); sps.append(np.expand_dims(z,0).astype('float32'))
        labs.append(classes.index(m)); snrs.append(int(snr))
np.savez('phase0_dataset.npz', iq=np.array(iqs), stft=np.array(sps),
         label=np.array(labs), snr=np.array(snrs))
print('saved', len(iqs), 'frames')
"
scp phase0_dataset.npz zwx@192.168.137.2:~/IQFormer-main/
```

### 5.2 Jetson 端：推理（脚本见[附录 12.1](#121-jetson_infer_npzpy)）

```bash
source ~/iqformer_venv/bin/activate && cd ~/IQFormer-main && python3 jetson_infer_npz.py save_models/model_2016.10a_60_256_0.001_IQFormer/model_fp16.engine phase0_dataset.npz
```

### 5.3 通过判据

- Jetson 输出 `Overall acc` 与 PC 端剪枝模型基线（2016.10a ≈ **60.55%**）相差 **< 1%**；
- per-SNR 呈正常 S 曲线（低 SNR 接近随机、高 SNR 饱和到 ~90%）。

✅ 满足 → 部署链路（ONNX/Engine/STFT/类别顺序/IQ 格式）全部正确，进入 Phase 1。
❌ 不满足 → 先排查 [§10](#十常见问题与排查) 的 STFT 参数 / 类别顺序 / TRT API，不要进 RF 阶段。

---

## 六、Phase 1：线缆回环 + 数字 AWGN（主流程）

USRP 挂 PC，PC 发已知信号、同步收回、录制 IQ 文件，传 Jetson 推理。这是**验证可行性的主战场**。

本 Phase 提供 **两条路线**，根据 PC 操作系统选择：

| 路线 | 适用 OS | 采集工具 | 难度 |
|------|--------|---------|------|
| **路线 A: GNU Radio** | **Windows（推荐）** | GRC 流图 + Python 后处理 | ⭐⭐ |
| 路线 B: Python UHD | Linux | `pc_rf_capture.py` | ⭐⭐⭐ |

> **Windows 用户必读路线 A。** GNU Radio 通过 GRC 流图可视化搭建 TX/RX，自带 UHD 驱动，无需在 Windows 上折腾 `pip install uhd`。

### 6.1 标注策略（两条路线通用，关键！）

**一次只发一种 `(调制, SNR)`，持续发一段时间，把这段时间内收到的所有帧都打上该标签。** 这样**无需逐帧时间戳对齐**——"发什么就标什么"，是单机自发自收最稳的标注法。

---

### 6.A 路线 A：GNU Radio 流图采集（Windows 推荐）

> 完整 GRC 流图文件见 [附录B](#十三附录b-gnu-radio-流图方案-windows-推荐)。

#### 6.A.1 前置准备：获取数据集 RMS 基准值

```powershell
# 在 Radioconda Prompt 或 Python 环境中运行:
python -c "
import pickle, numpy as np
data = pickle.load(open('dataset/RML2016.10a_dict.pkl', 'rb'), encoding='latin1')
rms_vals = [np.sqrt(np.mean(x.astype('float32')**2)) for (m,s),v in data.items() for x in v[:5]]
print('DATASET_RMS =', float(np.median(rms_vals)))
"
# 记下输出的值 (典型值约 0.0179), 后续归一化步骤要用
DATASET_RMS = 0.006151652429252863
```

#### 6.A.2 GNU Radio TX 流图：调制信号生成 + USRP 发射

**GRC 流图结构**（逐模块搭建）：

```
┌─────────────────┐    ┌──────────────────┐    ┌───────────────────┐
│ Random Source   │───→│ Constellation    │───→│ Multiply Const    │
│ (Byte, 0-255)   │    │ Modulator        │    │ (幅度控制)         │
└─────────────────┘    │ (QPSK/8PSK/...)  │    └────────┬──────────┘
                       └──────────────────┘             │
                                                        ↓
┌─────────────────┐    ┌──────────────────┐    ┌───────────────────┐
│ Noise Source    │───→│ Multiply Const   │───→│ Add               │
│ (Gaussian)      │    │ (SNR功率控制)     │    │ (Signal + Noise)  │
└─────────────────┘    └──────────────────┘    └────────┬──────────┘
                                                        │
                                                        ↓
                                             ┌───────────────────┐
                                             │ Throttle          │
                                             │ (Sample Rate 限制) │
                                             └────────┬──────────┘
                                                      │
                                                      ↓
                                             ┌───────────────────┐
                                             │ UHD: USRP Sink    │
                                             │ (TX 通道, 参数如下) │
                                             └───────────────────┘
```

**关键模块参数设置**：

| 模块 | 参数 | 值 | 说明 |
|------|------|----|------|
| `Random Source` | Output Type / Min / Max | Byte / 0 / (M-1) | M=4(QPSK), 8(8PSK) 等 |
| `Constellation Modulator` | Constellation | 选 QPSK / 8PSK / 16QAM 等 | 数字调制类型 |
| `Noise Source` | Amplitude | 动态调整 | **控制 SNR**（见 SNR 对照表） |
| `Throttle` | Sample Rate | 5e6 | 限制基带采样率 5 MS/s |
| `UHD: USRP Sink` | Center Freq / Gain / Rate | 915e6 / 10 / 5e6 | TX 发射参数 |
| `UHD: USRP Sink` | Mb0: Clock Source | `internal` 或 `gpsdo` | 无 GPS 天线时选 internal |

> **⚠️ 模拟调制 (AM-DSB/AM-SSB/WBFM/CPFSK/GFSK) 的处理**：GNU Radio 不自带这些调制模块。推荐策略：先用 Python 预生成这些调制的 IQ 波形 `.npy` 文件，然后用 `File Source → UHD Sink` 播放。见 [附录B §B.3](#b3-模拟调制预生成iq文件方案)。

**SNR 控制方法**（数字 AWGN）：

在 GNU Radio 中通过调整 `Noise Source` 的 Amplitude 来控制 SNR。公式：
```
signal_power = mean(|constellation_points|^2)
noise_amplitude = sqrt(signal_power / (10^(SNR_dB/10) * 2))
```

实际操作中，先发无噪声信号看 RX 端接收功率 P_sig，再按目标 SNR 计算噪声幅度。

#### 6.A.3 GNU Radio RX 流图：USRP 接收 + 文件存储

```
┌───────────────────┐    ┌───────────────────┐    ┌───────────────────┐
│ UHD: USRP Source  │───→│ Head              │───→│ File Sink         │
│ (RX 通道)          │    │ (限制采样数)       │    │ (captured.iq)      │
└───────────────────┘    └───────────────────┘    └───────────────────┘
                                │
                                ↓
                         ┌───────────────────┐
                         │ QT GUI Sink       │ (可选，实时监控)
                         │ (FFT/Waterfall)    │
                         └───────────────────┘
```

**关键模块参数**：

| 模块 | 参数 | 值 | 说明 |
|------|------|----|------|
| `UHD: USRP Source` | Center Freq / Gain / Rate | 915e6 / 30 / 5e6 | **频点必须与TX一致** |
| `UHD: USRP Source` | Mb0: Clock Source | `internal` | |
| `Head` | Num Items | 5e6 × 采集秒数 | 控制每次采集的样本数 |
| `File Sink` | File | `E:\iq_data\captured_<调制>_<SNR>dB.iq` | **每个(调制,SNR)一个文件** |
| `File Sink` | Output Type | `complex` | |
| `File Sink` | Unbuffered | `On` | 防止突然中断时文件损坏 |

> **文件名策略**：用调制名+SNR命名文件，因为一次只发一种 `(调制,SNR)`。例如：`captured_QPSK_10dB.iq`、`captured_8PSK_-4dB.iq`。这是"发什么标什么"标注法的关键——文件名本身就是标签！

#### 6.A.4 操作步骤：逐对采集

```powershell
# 在 GNU Radio Companion 中:
# 1. 打开 TX 流图 (tx_flowgraph.grc)
# 2. 设置 Constellation Modulator 为目标调制 (如 QPSK)
# 3. 设置 Noise Source Amplitude 为目标 SNR
# 4. 点击 "Execute" 启动 TX 流图 → 开始持续发射

# 5. 打开 RX 流图 (rx_flowgraph.grc)  
# 6. 设置 File Sink 文件名为 captured_QPSK_10dB.iq
# 7. 点击 "Execute" 启动 RX 流图 → 录制 2-3 秒后停止

# 8. TX 保持运行，修改 RX: 改 File Sink 文件名 → 换下一组 SNR
# 9. 遍历完所有 SNR 后，改 TX 调制类型 → 重复

# 10. 所有 (调制, SNR) 组合录完后，得到一批 .iq 文件:
#     captured_QPSK_-20dB.iq
#     captured_QPSK_-18dB.iq
#     ...
#     captured_QPSK_18dB.iq
#     captured_8PSK_-20dB.iq
#     ...
```

**采集建议**：
- 每次录制 2-3 秒（5 MS/s × 3s = 15M 样本 → 可切出 ~117K 帧）
- 先让 TX 运行 0.5 秒稳定后再启动 RX（避免采集到瞬态）
- TX 和 RX **可以同在一台 PC 上同时运行**（开两个 GRC 窗口），互不影响

> **⚠️ 如果只有一台显示器的 Windows PC**：GNU Radio 的 UHD Sink/Source 在同一个 USRP 上同时 TX+RX 是完全可行的（利用 UBX 子板的双通道），但要确保两个流图的 Center Freq 相同，Device Address 指向同一台 USRP。

---

### 6.B 路线 B：Python UHD 脚本采集（Linux）

#### 6.B.1 采集脚本（`pc_rf_capture.py`，全文见[附录 A.2](#a2-pc_rf_capturepy)）

依赖波形生成器 `iq_waveform_generator.py`（11 种调制 + 数字 AWGN）。若尚未创建，复用 `doc/实时信号识别部署方案.md §3.2` 的实现，关键接口：

```python
gen = IQWaveformGenerator(samples_per_frame=128, sample_rate=5e6)
iq, meta = gen.generate_frame('QPSK', snr_db=10)   # iq: (2,128) float32, 已含AWGN
```

运行采集（遍历 11 调制 × 20 SNR，每组 50 帧）：

```bash
python pc_rf_capture.py --fs 5e6 --fc 915e6 --tx_gain 10 --rx_gain 30 --frames 50 --out captured.npz
```

---

### 6.C PC 端后处理（两条路线在此汇合）：补金标准 STFT + 幅度归一化 → 传 Jetson

采集帧的幅度尺度与数据集不同，**必须归一化到训练分布**，否则即使识别链路正确也会掉点。

**路线 A (GNU Radio) 后处理** — 从 `.iq` 文件生成 `captured_full.npz`：

```powershell
# 对每个 .iq 文件运行 (或批量脚本)
python gr_postprocess.py captured_QPSK_10dB.iq --label 7 --snr 10 --output captured_QPSK_10dB.npz
```

> `gr_postprocess.py` 完整代码见 [附录B §B.4](#b4-iq-后处理脚本-gr_postprocesspy)。

**路线 B (Python UHD) 后处理** — 从 `captured.npz` 生成 `captured_full.npz`：

```bash
# 先算一次数据集的典型帧 RMS（作为归一化目标尺度）
python -c "
import pickle, numpy as np
data=pickle.load(open('dataset/RML2016.10a_dict.pkl','rb'),encoding='latin1')
r=[np.sqrt(np.mean(x.astype('float32')**2)) for (m,s),v in data.items() for x in v[:5]]
print('DATASET_RMS =', float(np.median(r)))
"
# 把上一步打印的值填入 TARGET_RMS，做归一化 + 金标准STFT
python -c "
import numpy as np; from scipy.signal import stft
TARGET_RMS = 0.0179        # ← 用上面打印的 DATASET_RMS 替换
d=np.load('captured.npz'); iqs,sps=[],[]
for x in d['iq'].astype('float32'):
    rms=np.sqrt(np.mean(x**2)); x=x/rms*TARGET_RMS if rms>1e-9 else x   # 幅度对齐
    z=np.abs(stft(x[0,:]+1j*x[1,:],1.0,'blackman',31,30,128)[2])[:32,:] # 复数IQ STFT幅度
    iqs.append(x); sps.append(np.expand_dims(z,0).astype('float32'))
np.savez('captured_full.npz', iq=np.array(iqs), stft=np.array(sps), label=d['label'], snr=d['snr'])
print('saved', len(iqs))
"
scp captured_full.npz zwx@192.168.137.2:~/IQFormer-main/
```

### 6.4 Jetson 端：推理（复用 Phase 0 脚本）

```bash
source ~/iqformer_venv/bin/activate && cd ~/IQFormer-main && python3 jetson_infer_npz.py save_models/model_2016.10a_60_256_0.001_IQFormer/model_fp16.engine captured_full.npz
```

产出：**真实射频信号上的 per-SNR 精度 + 11×11 混淆矩阵**（`cm_<npz名>.csv`）。

---

## 七、Phase 2：空口测试（可选）

将"SMA 线 + 衰减器"替换为两根天线（子板 A `TX/RX` 接发射天线，子板 B `RX2` 接接收天线，间距 > 1 m），并去掉数字 AWGN（靠距离 + 增益控 SNR）。其余流程与 Phase 1 完全相同。此时精度进一步下降（多径、干扰、频偏），用于展示真实无线环境鲁棒性 / Demo。

```bash
# 去掉数字AWGN: 生成时用高SNR(如 snr_db=30)近似无噪基带，靠空口引入真实噪声
python pc_rf_capture.py --fs 5e6 --fc 915e6 --tx_gain 20 --rx_gain 40 --frames 50 --air --out captured_air.npz
```

---

## 八、Phase 3：Jetson 实时版（可选，进阶）

若需"实时端到端 Demo"（采集→推理在 Jetson 上连续运行），需要：

1. **把 USRP 改挂 Jetson**：USRP SFP+ 口插 1000BASE-T SFP 模块，用网线接 Jetson RJ45（1GbE）；或用 10GBASE-T SFP+ 模块接 Jetson 10GbE 口。
2. **Jetson 装 UHD**：`sudo apt install -y uhd-host libuhd-dev python3-uhd && sudo uhd_images_downloader`（单行）。
3. **单进程 TX+RX+推理**：Jetson 同时开 tx_streamer（ch0 自发已知信号）+ rx_streamer（ch1）+ TRT 推理，逐帧识别并与已知发射标签实时比对。
4. 采样率保持 ≤ 5 MS/s 以适配 1GbE 全双工。

> 实时版的同步与流控（overrun/underrun）调试成本高，**建议在解耦版（Phase 0/1）已验证精度后**再实现，作为加分演示。逐帧推理逻辑与附录 12.1 一致，只是输入来自 USRP 实时流而非 `.npz`。

---

## 九、信号识别验证方法与判据

### 9.1 三条精度曲线对照（核心产出）

| 曲线 | 来源 | 含义 | 预期 |
|------|------|------|------|
| **A 仿真基线** | PC `compare_models.py` | 剪枝模型在数据集上的精度 | 2016.10a ≈ 60.55% |
| **B 数字回环** | Jetson + `phase0_dataset.npz` | TRT 引擎在数据集样本上 | ≈ A（差 < 1%）→ 部署正确 |
| **C 线缆回环** | Jetson + `captured_full.npz` | TRT 引擎在真实采集帧上 | 比 B 低 **3~8 pp**（DAC/ADC 量化、LO 泄漏、成型失配） |

**判据**：
- **B ≈ A** → 证明"部署链路无误"（这是把 C 的偏差归因到射频而非 bug 的前提）。
- **C 保留 S 曲线形状、高 SNR(≥0dB) 仍 ≥ 80%** → 证明"方案可行、真实信号可被 Jetson 正确识别"。
- 若 C 在高 SNR 也塌到随机线（~9%），说明存在系统性错误，查 [§10](#十常见问题与排查)（首查 STFT 与幅度归一化）。

### 9.2 必看图表
- **per-SNR 精度曲线**：A / B / C 三条叠放（横轴 −20~18 dB）。
- **11×11 混淆矩阵**（`cm_*.csv`）：观察真实信道下易混调制（如 QAM16↔QAM64、AM-DSB↔WBFM）。
- **per-调制 识别率柱状图**：定位哪些调制对射频损伤最敏感。

### 9.3 量化指标
- 总体 Avg acc、各 SNR acc、各调制 acc；
- C 相对 B 的"射频代价"（Δpp）；
- 端到端单帧延迟（STFT + TRT，Jetson 实测，见 `doc/Jetson_部署步骤指南.txt`）。

---

## 十、常见问题与排查

按出问题概率排序：

| # | 现象 | 根因 | 解决 |
|---|------|------|------|
| 1 | B 阶段就对不上 / 全 SNR 随机 | **STFT 参数不一致** | I/Q分别STFT: `stft(iq[0,:],1.0,'blackman',31,30,128)` + `stft(iq[1,:],1.0,'blackman',31,30,128)` → `np.abs(z_i[:32,:]+1j*z_q[:32,:])`；金标准见 `dataset/dataset.py:75` |
| 2 | C 比 B 掉点严重（>15 pp） | **幅度尺度不匹配** | 采集帧归一化到数据集 RMS（见 §6.3）；IQFormer 输入虽有 BN 但 batch=1 用 running stats，尺度仍影响 |
| 3 | 上电瞬间 RX 无信号 / 设备异常 | **TX→RX 未加衰减器**（可能已损坏前端） | 立即断电检查；务必串 30 dB 衰减器后再测 |
| 4 | `AttributeError: execute_async_v2` | TRT 10.x 已移除 v2 API | ✅ `deploy/trt_inference.py` 已升级到 TRT 10.x (`execute_async_v3` + `set_tensor_address`)，可直接使用 |
| 5 | 混淆矩阵整体"错位"（系统性误判） | **I/Q 顺序或符号** 与数据集不一致 | 尝试交换 I/Q（`np.stack([imag,real])`）或对 Q 取共轭 |
| 6 | `uhd_find_devices` 找不到设备 | FPGA 镜像未刷 / PCIe 驱动未装 | `sudo uhd_images_downloader`；确认 NI PCIe(MXIe) 驱动；`uhd_usrp_probe` |
| 7 | RX 报 overrun（`O`） | 采样率过高 / 主机处理慢 | 降到 5 MS/s；增大 recv 缓冲；见附录脚本的分块 recv |
| 8 | `trtexec` 报 `Could not open file` | 用了缩写/相对路径 | 用完整路径 `save_models/.../model.onnx` |

---

## 十一、文件清单与一键流程

### 11.1 本方案涉及文件

```
IQFormer-main/
├── iq_waveform_generator.py     ← PC: 11种调制IQ波形生成器（复用旧方案 §3.2）
├── pc_rf_capture.py             ← PC(Linux): Python UHD自发自收 + 录制（附录A.2）
├── gr_postprocess.py            ← PC(Windows): GNU Radio .iq后处理 → .npz（附录B.4）
│
├── tx_flowgraph.grc             ← PC: GNU Radio TX流图 (调制生成+USRP发射, 附录B.1)
├── rx_flowgraph.grc             ← PC: GNU Radio RX流图 (USRP接收+文件存储, 附录B.2)
│
├── captured_<调制>_<SNR>dB.iq   ← Phase1 GNU Radio 采集原始IQ文件 (每条路线各有)
├── captured.npz                 ← Phase1 Python UHD 采集 (含iq/label/snr, 无stft)
├── captured_full.npz            ← Phase1 后处理完成 (含iq/stft/label/snr, 直接喂Jetson)
│
├── phase0_dataset.npz           ← Phase0 数据集样本（PC生成→传Jetson）
├── jetson_infer_npz.py          ← Jetson: TRT 10.x 逐帧推理 + 精度统计（附录A.1）
├── cm_*.csv                     ← Jetson 输出的混淆矩阵
└── save_models/model_2016.10a_60_256_0.001_IQFormer/
    ├── model.onnx               ← 部署用 ONNX
    └── model_fp16.engine        ← FP16 TRT Engine (batch=1)
```

### 11.2 一句话清单

**路线 A — Windows + GNU Radio**：
```
PC(Win) ① 装GNU Radio: 下载 radioconda 安装包 → 确认 uhd_find_devices 可见USRP
PC      ② 接线: SFP+转RJ45模块插入USRP口0 → 网线到PC → 子板A TX/RX─30dB衰减器─子板B RX2
PC      ③ Phase0: 导出 phase0_dataset.npz → scp/U盘 给 Jetson
Jetson  ④ python3 jetson_infer_npz.py <engine> phase0_dataset.npz → 确认 ≈60.55% (B≈A)
PC      ⑤ Phase1: GNU Radio TX+RX流图 → 每(调制,SNR)录制.iq → gr_postprocess.py → captured_full.npz → scp/U盘
Jetson  ⑥ python3 jetson_infer_npz.py <engine> captured_full.npz → 真实射频精度+混淆矩阵 (C)
两端    ⑦ A/B/C 三曲线对照 + 混淆矩阵 → 出结论
```

**路线 B — Linux + Python UHD**：
```
PC(Linux)① 装UHD: sudo apt install -y uhd-host libuhd-dev python3-uhd && sudo uhd_images_downloader
PC      ② 接线: SFP+转RJ45模块插入USRP口0 → 网线到PC → 子板A TX/RX─30dB衰减器─子板B RX2
PC      ③ Phase0: 导出 phase0_dataset.npz → scp 给 Jetson
Jetson  ④ python3 jetson_infer_npz.py <engine> phase0_dataset.npz → 确认 ≈60.55% (B≈A)
PC      ⑤ Phase1: python pc_rf_capture.py ... → 补STFT+归一化 → captured_full.npz → scp
Jetson  ⑥ python3 jetson_infer_npz.py <engine> captured_full.npz → 真实射频精度+混淆矩阵 (C)
两端    ⑦ A/B/C 三曲线对照 + 混淆矩阵 → 出结论
```

---

## 十二、附录A：Python UHD 脚本 (Linux)

> 以下脚本适用于 Linux 主机，使用 Python UHD API 直接控制 USRP。

### A.1 `jetson_infer_npz.py`

> Jetson 端通用推理脚本：加载 FP16 Engine，对 `.npz`（含 `iq/stft/label/snr`）逐帧推理，输出总体/per-SNR 精度与混淆矩阵。**TRT 10.x API**（`execute_async_v3` + `set_tensor_address`）。

```python
#!/usr/bin/env python3
"""
IQFormer Jetson 端 TRT 推理 + 精度统计 (TensorRT 10.x)
用法: python3 jetson_infer_npz.py <engine_path> <npz_path>
  npz 需含: iq (N,2,128) float32, stft (N,1,32,128) float32, label (N,), snr (N,)
"""
import sys
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401  初始化 CUDA 上下文

CLASSES = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
           'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']  # 2016.10a, 11类
NUM_CLASSES = len(CLASSES)

if len(sys.argv) != 3:
    sys.exit('用法: python3 jetson_infer_npz.py <engine> <npz>')
ENGINE_PATH, NPZ_PATH = sys.argv[1], sys.argv[2]

# ── 加载 Engine ───────────────────────────────────────────────────────────
logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)
with open(ENGINE_PATH, 'rb') as f:
    engine = runtime.deserialize_cuda_engine(f.read())
ctx = engine.create_execution_context()

# ── 识别 I/O 张量名 ───────────────────────────────────────────────────────
in_names, out_name = [], None
for i in range(engine.num_io_tensors):
    n = engine.get_tensor_name(i)
    if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
        in_names.append(n)
    else:
        out_name = n
assert 'input_iq' in in_names and 'input_stft' in in_names, f'输入名异常: {in_names}'

# ── 固定 batch=1，设输入 shape ────────────────────────────────────────────
ctx.set_input_shape('input_iq', (1, 2, 128))
ctx.set_input_shape('input_stft', (1, 1, 32, 128))

# ── 分配 host/device 缓冲（一次性，循环内复用）─────────────────────────────
h_iq = cuda.pagelocked_empty((1, 2, 128), np.float32)
h_st = cuda.pagelocked_empty((1, 1, 32, 128), np.float32)
h_out = cuda.pagelocked_empty((1, NUM_CLASSES), np.float32)
d_iq = cuda.mem_alloc(h_iq.nbytes)
d_st = cuda.mem_alloc(h_st.nbytes)
d_out = cuda.mem_alloc(h_out.nbytes)
ctx.set_tensor_address('input_iq', int(d_iq))
ctx.set_tensor_address('input_stft', int(d_st))
ctx.set_tensor_address(out_name, int(d_out))
stream = cuda.Stream()

# ── 推理 ──────────────────────────────────────────────────────────────────
d = np.load(NPZ_PATH)
iq_all, st_all = d['iq'].astype(np.float32), d['stft'].astype(np.float32)
lab_all, snr_all = d['label'].astype(int), d['snr'].astype(int)
N = len(iq_all)

correct = 0
per = {}                                   # snr -> [correct, total]
cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

for i in range(N):
    h_iq[0] = iq_all[i]
    h_st[0] = st_all[i]
    cuda.memcpy_htod_async(d_iq, h_iq, stream)
    cuda.memcpy_htod_async(d_st, h_st, stream)
    ctx.execute_async_v3(stream.handle)
    cuda.memcpy_dtoh_async(h_out, d_out, stream)
    stream.synchronize()

    pred = int(h_out[0].argmax())
    lab, snr = int(lab_all[i]), int(snr_all[i])
    cm[lab, pred] += 1
    per.setdefault(snr, [0, 0])
    per[snr][1] += 1
    if pred == lab:
        correct += 1
        per[snr][0] += 1

# ── 输出 ──────────────────────────────────────────────────────────────────
print(f'\nOverall acc = {correct/N:.4f}  ({correct}/{N})')
print('per-SNR:')
for s in sorted(per):
    c, t = per[s]
    print(f'  {s:>4d} dB : {c/t:.3f}  ({c}/{t})')

import os
cm_path = f'cm_{os.path.splitext(os.path.basename(NPZ_PATH))[0]}.csv'
np.savetxt(cm_path, cm, fmt='%d', delimiter=',',
           header=','.join(CLASSES), comments='')
print(f'\n混淆矩阵已保存: {cm_path}')
```

### A.2 `pc_rf_capture.py`

> PC 端：USRP 自发自收。TX 线程持续发送"当前调制"的波形，主线程接收并按"当前标签"切帧存储；遍历完所有 `(调制, SNR)` 后存盘。

```python
#!/usr/bin/env python3
"""
USRP-2944 单机自发自收采集 (PC 端)
连线: 子板A TX/RX --SMA线+30dB衰减器--> 子板B RX2
用法: python pc_rf_capture.py --fs 5e6 --fc 915e6 --tx_gain 10 --rx_gain 30 --frames 50 --out captured.npz
"""
import argparse
import threading
import time
import numpy as np
import uhd

from iq_waveform_generator import IQWaveformGenerator  # 复用旧方案 §3.2

CLASSES = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
           'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--args', default='type=x300')
    ap.add_argument('--fs', type=float, default=5e6)
    ap.add_argument('--fc', type=float, default=915e6)
    ap.add_argument('--tx_gain', type=float, default=10)
    ap.add_argument('--rx_gain', type=float, default=30)
    ap.add_argument('--frames', type=int, default=50, help='每个(调制,SNR)采集帧数')
    ap.add_argument('--tx_chan', type=int, default=0)
    ap.add_argument('--rx_chan', type=int, default=1)
    ap.add_argument('--air', action='store_true', help='空口模式: 不加数字AWGN(用高SNR近似)')
    ap.add_argument('--out', default='captured.npz')
    args = ap.parse_args()

    # ── 配置 USRP ──────────────────────────────────────────────────────
    u = uhd.usrp.MultiUSRP(args.args)
    u.set_tx_rate(args.fs, args.tx_chan)
    u.set_rx_rate(args.fs, args.rx_chan)
    u.set_tx_freq(uhd.types.TuneRequest(args.fc), args.tx_chan)
    u.set_rx_freq(uhd.types.TuneRequest(args.fc), args.rx_chan)
    u.set_tx_gain(args.tx_gain, args.tx_chan)
    u.set_rx_gain(args.rx_gain, args.rx_chan)

    tx_sa = uhd.usrp.StreamArgs('fc32', 'sc16'); tx_sa.channels = [args.tx_chan]
    rx_sa = uhd.usrp.StreamArgs('fc32', 'sc16'); rx_sa.channels = [args.rx_chan]
    tx_st = u.get_tx_stream(tx_sa)
    rx_st = u.get_rx_stream(rx_sa)

    gen = IQWaveformGenerator(samples_per_frame=128, sample_rate=args.fs)

    # ── TX 后台线程: 持续发送 shared['buf'] ────────────────────────────
    shared = {'buf': None}
    lock = threading.Lock()
    stop = threading.Event()

    def tx_worker():
        md = uhd.types.TXMetadata(); md.has_time_spec = False
        while not stop.is_set():
            with lock:
                buf = shared['buf']
            if buf is not None:
                tx_st.send(buf, md)
            else:
                time.sleep(0.001)

    t = threading.Thread(target=tx_worker, daemon=True); t.start()

    # ── 主循环: 遍历 (调制, SNR), 切换TX波形并采集 ─────────────────────
    cap_iq, cap_lab, cap_snr = [], [], []
    rxmd = uhd.types.RXMetadata()
    recv_buf = np.zeros((1, 4096), dtype=np.complex64)

    try:
        for m in CLASSES:
            for snr in range(-20, 19, 2):
                # 构造一段较长的TX缓冲(多帧拼接), 提高发送连续性
                snr_tx = 30 if args.air else snr
                big = []
                for _ in range(64):
                    iq, _ = gen.generate_frame(m, snr_db=snr_tx)   # (2,128)
                    big.append(iq[0] + 1j * iq[1])
                tx_buf = np.concatenate(big).astype(np.complex64)[None, :]
                with lock:
                    shared['buf'] = tx_buf

                # 启动接收, 丢弃前若干样本(瞬态), 再收满 frames 帧
                rx_st.issue_stream_cmd(
                    uhd.types.StreamCMD(uhd.types.StreamMode.start_cont))
                time.sleep(0.05)  # 让TX先稳定

                got = 0
                while got < args.frames:
                    n = rx_st.recv(recv_buf, rxmd, timeout=1.0)
                    if rxmd.error_code != uhd.types.RXMetadataErrorCode.none:
                        continue
                    k = 0
                    while k + 128 <= n and got < args.frames:
                        seg = recv_buf[0, k:k + 128]
                        cap_iq.append(np.stack([seg.real, seg.imag]).astype('float32'))
                        cap_lab.append(CLASSES.index(m))
                        cap_snr.append(snr)
                        got += 1; k += 128

                rx_st.issue_stream_cmd(
                    uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
                print(f'{m:>8s} @ {snr:>4d} dB : {got} frames')
    finally:
        stop.set(); t.join(timeout=2)

    np.savez(args.out,
             iq=np.array(cap_iq), label=np.array(cap_lab), snr=np.array(cap_snr))
    print(f'\n采集完成: {len(cap_iq)} 帧 → {args.out}')
    print('下一步: 在PC上补金标准STFT+幅度归一化(见 §6.3), 再 scp 给 Jetson')


if __name__ == '__main__':
    main()
```

> **注意**：`pc_rf_capture.py` 输出的 `captured.npz` 只含 `iq/label/snr`，**还需经 §6.3 补 `stft` 并幅度归一化**得到 `captured_full.npz`，才能喂给 `jetson_infer_npz.py`。

---

> **相关文档**
> - `doc/项目完整介绍.md` — 6 模型架构 / 数据集 / 部署管线
> - `doc/主机端操作手册.md` — 训练 / 剪枝 / ONNX 导出
> - `doc/Jetson_部署步骤指南.txt` — TRT 构建 / Benchmark / 推理脚本
> - `doc/实时信号识别部署方案.md` — 旧版（双 USRP 双主机实时方案，本方案的对照）
> - `dataset/dataset.py:74` — STFT 金标准参数（部署一致性关键）

---

## 十三、附录B：GNU Radio 流图方案 (Windows 推荐)

> 此附录提供 Windows 上使用 GNU Radio Companion (GRC) 替代 Python UHD 脚本的完整方案。

### B.1 TX 流图：调制生成 + USRP 发射 (`tx_flowgraph.grc`)

**搭建步骤** (打开 GNU Radio Companion → 新建流图)：

1. **Random Source**
   - Output Type: `Byte`
   - Minimum: `0`
   - Maximum: `3` (QPSK=4个星座点, 最大值=星座点数-1)
   - Num Samples: `1000000`

2. **Constellation Modulator** (需先创建 Constellation Object)
   - Constellation: 右键 → New Constellation Object → QPSK / 8PSK / 16QAM 等
   - Differential Encoding: `No`
   - Samples/Symbol: `4` (sps, 与 5MS/s ÷ 符号率 匹配)
   - Excess BW: `0.35` (RRC 滚降因子)

3. **Noise Source** (数字 AWGN 加噪)
   - Noise Type: `Gaussian`
   - Amplitude: 根据目标 SNR 动态调整 (见下方 SNR 表)
   - Seed: `0`

4. **Add** (Signal + Noise)
   - Num Inputs: `2`
   - (连接 Constellation Modulator → Add[0], Noise Source → Add[1])

5. **Throttle**
   - Sample Rate: `5e6`
   - (限制 CPU 端处理速率, 防止无限循环)

6. **Multiply Const** (幅度缩放)
   - Constant: `0.5` (将信号幅值缩放到 [-0.5, 0.5], 防止 USRP DAC 削波)

7. **UHD: USRP Sink**
   - Mb0: Clock Source: `Internal` (无 GPSDO) 或 `GPSDO`
   - Mb0: IP Addr: `192.168.10.2` (USRP SFP+口0 的 IP, 见 [附录C](#十四附录c-硬件连接--以太网直连-usrp-无需-pcie))
   - Center Freq (Hz): `915e6`
   - Gain (dB): `10`
   - Sample Rate (SPS): `5e6`
   - Tx: Channel: `0`
   - Tx: Antenna: `TX/RX`

> **切换调制类型**：停止流图 → 双击 Constellation Modulator → 换 Constellation Object → 重启流图。
>
> **切换 SNR**：停止流图 → 修改 Noise Source Amplitude → 重启流图。

**SNR ↔ Noise Amplitude 经验对照表** (基于 QPSK @ sps=4, signal_amplitude=0.5):

| 目标 SNR (dB) | Noise Amplitude | 说明 |
|-------------|----------------|------|
| -20 | 5.0 | 极低 SNR, 噪声主导 |
| -10 | 1.58 | 过渡区 |
| 0 | 0.5 | |
| 10 | 0.158 | |
| 18 | 0.063 | 高 SNR, 信号清晰 |

> ⚠️ 上表为经验值。精确控制需要：发无噪声信号 → RX 端测量接收功率 → 反向推算噪声系数。或采用**预生成 IQ 文件法**（Python 精确控 SNR → 存文件 → GNU Radio File Source 播放）。

### B.2 RX 流图：USRP 接收 + 文件存储 (`rx_flowgraph.grc`)

1. **UHD: USRP Source**
   - Mb0: Clock Source: `Intev rnal`
   - Mb0: IP Addr: `192.168.10.2` (**必须与 TX 相同**)
   - Center Freq (Hz): `915e6` (**必须与 TX 相同**)
   - Gain (dB): `30`
   - Sample Rate (SPS): `5e6`
   - Rx: Channel: `1` (用子板 B 的 RX2 口)
   - Rx: Antenna: `RX2`

2. **Head** (限制采集样本数)
   - Num Items: `15000000` (5 MS/s × 3 秒 = 15M 样本)
   - (每次启动 RX 流图采集 3 秒数据)

3. **File Sink** (保存 IQ 数据)
   - File: `E:\iq_data\captured_<调制>_<SNR>dB.iq`
   - Input Type: `complex`
   - Unbuffered: `On`
   - Append File: `Off`

4. **QT GUI Frequency Sink** (可选：实时频谱监控)
   - FFT Size: `1024`
   - Center Frequency: `915e6`
   - Bandwidth: `5e6`

5. **QT GUI Waterfall Sink** (可选：瀑布图)
   - FFT Size: `1024`

### B.3 模拟调制预生成 IQ 文件方案

GNU Radio 不自带 AM-DSB / AM-SSB / WBFM / CPFSK / GFSK 模块。**解决方案**：用 Python (复用 `doc/实时信号识别部署方案.md §3.2` 的 `IQWaveformGenerator`) 预生成这些调制的 IQ 波形 → 存为 `.iq` 二进制文件 → GNU Radio `File Source → UHD Sink` 播放。

```python
# gen_analog_iq.py — 预生成模拟调制 IQ 文件 (在PC上运行一次即可)
import numpy as np
# 复用 IQWaveformGenerator (从 实时信号识别部署方案.md §3.2 复制到本地)
from iq_waveform_generator import IQWaveformGenerator

gen = IQWaveformGenerator(samples_per_frame=128, sample_rate=5e6)

for mod in ['AM-DSB', 'AM-SSB', 'WBFM', 'CPFSK', 'GFSK']:
    for snr in range(-20, 19, 2):
        iq_frames = []
        for _ in range(500):  # 每(调制,SNR) 500帧
            iq, _ = gen.generate_frame(mod, snr_db=snr)
            iq_c = (iq[0] + 1j * iq[1]).astype(np.complex64)
            iq_frames.append(iq_c)
        all_iq = np.concatenate(iq_frames)
        fname = f'pregen_{mod}_{snr}dB.iq'
        all_iq.tofile(fname)
        print(f'Saved: {fname} ({len(iq_frames)} frames)')
```

然后在 GNU Radio 中用 **File Source → UHD Sink** 流图轮流播放这些预生成的 `.iq` 文件。

### B.4 IQ 后处理脚本 (`gr_postprocess.py`)

```python
#!/usr/bin/env python3
"""
GNU Radio .iq 文件 → captured_full.npz 转换器
用法: python gr_postprocess.py captured_QPSK_10dB.iq --label 7 --snr 10
      python gr_postprocess.py --batch E:\iq_data\ --labels labels.csv
"""
import argparse, os, sys
import numpy as np
from scipy.signal import stft

# ═══ 配置 ═══
TARGET_RMS = 0.0179      # ★ 用 §6.A.1 方法获取你的实际值!
FRAME_LEN = 128
CLASSES = ['8PSK','BPSK','CPFSK','GFSK','PAM4','QAM16','QAM64','QPSK','AM-DSB','AM-SSB','WBFM']


def process_single(iq_file, mod_label, snr_db, output_path):
    """处理单个 .iq 文件 → .npz"""
    raw = np.fromfile(iq_file, dtype=np.complex64)
    n_frames = len(raw) // FRAME_LEN
    raw = raw[:n_frames * FRAME_LEN]
    frames = raw.reshape(n_frames, FRAME_LEN)

    if n_frames == 0:
        print(f'⚠ {iq_file}: 样本数不足 {FRAME_LEN}, 跳过')
        return 0

    iq_out, stft_out = [], []
    for iq_c in frames:
        iq = np.stack([iq_c.real, iq_c.imag]).astype(np.float32)
        rms = np.sqrt(np.mean(iq ** 2))
        if rms > 1e-9:
            iq = iq / rms * TARGET_RMS          # ★ 幅度归一化到数据集尺度
        stp = np.abs(stft(iq[0,:]+1j*iq[1,:], 1.0, 'blackman', 31, 30, 128)[2])[:32,:]  # ★ 复数IQ STFT幅度
        stft_spec = np.expand_dims(stp, 0).astype(np.float32)
        iq_out.append(iq)
        stft_out.append(stft_spec)

    labels = np.full(n_frames, CLASSES.index(mod_label) if isinstance(mod_label, str) else mod_label)
    snrs = np.full(n_frames, snr_db)

    np.savez(output_path, iq=np.array(iq_out), stft=np.array(stft_out),
             label=labels, snr=snrs)
    print(f'  {iq_file}: {n_frames} frames → {output_path}')
    return n_frames


def process_batch(iq_dir, labels_csv):
    """批量处理目录下所有 .iq 文件
    labels_csv 格式: filename,modulation,snr_dB
    """
    import csv
    with open(labels_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            iq_path = os.path.join(iq_dir, row['filename'])
            if not os.path.exists(iq_path):
                print(f'⚠ 文件不存在: {iq_path}')
                continue
            out_name = os.path.splitext(row['filename'])[0] + '.npz'
            out_path = os.path.join(iq_dir, out_name)
            process_single(iq_path, row['modulation'], int(row['snr_dB']), out_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('GNU Radio IQ → npz 后处理')
    parser.add_argument('iq_file', nargs='?', help='单个 .iq 文件路径')
    parser.add_argument('--label', help='调制名 (如 QPSK) 或类别ID')
    parser.add_argument('--snr', type=int, help='SNR (dB)')
    parser.add_argument('--output', default=None, help='输出路径 (默认 同名.npz)')
    parser.add_argument('--batch', help='批量模式: .iq 文件所在目录')
    parser.add_argument('--labels_csv', help='批量模式: 标签CSV (filename,modulation,snr_dB)')
    args = parser.parse_args()

    if args.batch:
        if not args.labels_csv:
            sys.exit('批量模式需要 --labels_csv')
        process_batch(args.batch, args.labels_csv)
    else:
        if not args.iq_file or args.label is None or args.snr is None:
            sys.exit('单文件模式: python gr_postprocess.py <file.iq> --label QPSK --snr 10')
        out = args.output or os.path.splitext(args.iq_file)[0] + '.npz'
        process_single(args.iq_file, args.label, args.snr, out)
```

### B.5 GNU Radio 常见问题

| 问题 | 解决 |
|------|------|
| `uhd_find_devices` 找不到 USRP | 检查网线连接 + IP 配置 (见[附录C](#十四附录c-硬件连接--以太网直连-usrp-无需-pcie)) |
| GRC 中 UHD 模块缺失 | `conda install -c conda-forge gnuradio-uhd` |
| TX/RX 同时运行时 RX 报 overrun (`O`) | 降低 Sample Rate 到 2 MS/s |
| 流图运行后无输出 | 检查 `Throttle` 是否被绕过(WX GUI 流图会自动限速, 无 GUI 的 Headless 流图必须用 Throttle) |
| 噪声幅度不对导致 SNR 不准 | 建议使用 Python 预生成 IQ + AWGN 文件, GNU Radio 仅负责发射/接收 |

---

## 十四、附录C：硬件连接 — 以太网直连 USRP (无需 PCIe)

### C.1 为什么可以不用 PCIe

USRP-2944 (X310) 通过 **SFP+ 以太网口** 与主机通信。在没有 PCIe (MXIe) 转接头的情况下, 只需：

1. 一个 **SFP+ 转 RJ45 模块**（插入 USRP 的 SFP+ 口 0）
2. 一根 **网线**（连接模块的 RJ45 口到 PC 的千兆网口）

即可建立 USRP ↔ PC 的数据链路。

### C.2 SFP 模块选择

| 模块类型 | 速率 | 价格 | 推荐 |
|---------|------|------|------|
| **1000BASE-T SFP** | 1 Gbps | ~¥50-100 | ✅ **推荐**，PC 千兆口直连 |
| 10GBASE-T SFP+ | 10 Gbps | ~¥200-400 | 需要 PC 有 10GbE 网口 |
| SFP+ DAC 铜缆 | 10 Gbps | ~¥80-150 | 需要 PC 有 SFP+ 网卡 |

> **推荐 1000BASE-T SFP 模块**（如 Finisar FCLF-8521-3 或兼容品牌）。USRP-2944 支持的 1GbE 带宽（~320 Mbps @ 5MS/s 全双工）足够本次实验使用。

**模块插入方向**：SFP 模块的金手指面朝上, 推入 USRP 背面标注 **"SFP 0"** 的口, 听到"咔嗒"一声锁住。

### C.3 网络配置 (PC ↔ USRP 直连)

**Windows PC 端**：

```powershell
# 1. 打开 控制面板 → 网络和共享中心 → 更改适配器设置
# 2. 找到连接 USRP 的那个网卡 (如 "以太网 2")
# 3. 右键 → 属性 → Internet 协议版本 4 (TCP/IPv4)
# 4. 使用以下 IP 地址:
#    IP 地址:      192.168.10.1
#    子网掩码:      255.255.255.0
#    默认网关:      (留空)
# 5. 确定

# 验证 (在 Radioconda Prompt 或 cmd 中):
ping 192.168.10.2
# 应收到 USRP 的回复 (默认 USRP 端口0 IP 为 192.168.10.2)
```

**Linux PC 端**：

```bash
# 配置静态 IP
sudo ip addr add 192.168.10.1/24 dev eth0   # eth0 替换为实际网口
sudo ip link set eth0 up

# 验证
ping 192.168.10.2
```

### C.4 USRP 上电顺序

```
1. 确认 SFP 模块已插入 USRP SFP 口 0
2. 确认 USRP 电源线已接
3. 确认 30dB 衰减器已串联在 TX/RX ↔ RX2 之间
4. USRP 上电 (按前面板电源按钮)
5. 等待约 30 秒 (USRP 启动 + FPGA 加载)
6. PC 端 ping 192.168.10.2 → 应连通
7. uhd_find_devices → 应显示 type=x300 设备
8. uhd_usrp_probe --args "type=x300,addr=192.168.10.2" → 确认子板信息
```

### C.5 带宽核算

```
5 MS/s 采样率 × 32 bits/complex × 2 流(TX+RX) = 320 Mbps
320 Mbps < 1 Gbps (千兆网单向上限) → 无压力
320 Mbps × 2 (全双工) = 640 Mbps < 1 Gbps (千兆网全双工上限) → OK

如果需要更高采样率 (> 25 MS/s), 需要 10GbE 模块 + 10GbE 网卡。
当前 5 MS/s 完全足够 (模型只需要 128 点/帧, 采样率仅决定符号定时)。
```

### C.6 USRP 未连接或断连排查

| 现象 | 检查 | 解决 |
|------|------|------|
| `ping 192.168.10.2` 不通 | 网线是否插紧？SFP模块是否完全推入？| 重插模块, 听到锁扣声 |
| ping 通但 `uhd_find_devices` 空 | FPGA 镜像是否已加载？| 等待 30 秒后重试; 检查 `uhd_images_downloader` |
| 设备出现但 `uhd_usrp_probe` 报错 | 子板连接？电源？| 检查 USRP 前面板 LED, 重新上电 |
| TX 正常但 RX 无信号 | 衰减器是否接好？子板B是否选 RX2？| 检查 SMA 连线; 检查 GRC 中 Rx Antenna 设置 |

---

> **更新日志**
> - 2026-06-16: 新增附录B (GNU Radio 流图方案), 附录C (以太网直连硬件), 更新 §2 §3 §6 §11 覆盖 Windows 平台
