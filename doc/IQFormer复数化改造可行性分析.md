# IQFormer → Complex-Valued Transformer 可行性分析

> 日期: 2026-06-23 | 状态: 仅分析，不实施

---

## 当前架构与复数改造对应

```
当前 IQFormer                         复数改造目标
─────────────────────────────────────────────────────────────
stemIQ: Conv1d(2→32, groups=2)   →  Complex Patch Embedding
EfficientAdditiveAttention       →  Complex Q/K/V + Self-Attn
FCN: Conv1d + GELU + Dropout     →  Complex FFN
BatchNorm1d                      →  Complex LayerNorm
head: GAP → Linear(64→11)        →  Amplitude-Phase Decoupled Head
```

---

## 逐项可行性

### 1. Complex Patch Embedding ✅✅ 高可行

当前 `stemIQ` 把 I/Q 当两个独立实通道做 `Conv1d(2→32, groups=2)`。复数卷积极其自然：

- 输入 `z = I+jQ`
- 权重 `W = A+jB`  
- 输出 `W*z = (A*I-B*Q) + j(B*I+A*Q)`

用两个共享权重的实卷积即可实现，TRT 原生支持（分解为实运算）。

```
当前:  Conv1d(I cat Q)  → 32ch 实特征
改造:  ComplexConv1d(I+jQ) → 16ch 复特征 (实部16+虚部16=32维)
```

**收益**: 保留 I/Q 正交结构，相位旋转等变性自然引入。

### 2. Complex Q/K/V Projection ⚠️ 中可行，但需换 Attention

核心问题：当前用的是 `EfficientAdditiveAttention`（加性注意力），不是标准的 `Q @ K^T` 点积注意力。加性注意力在复数域缺乏成熟理论。

如果要做复数 Q/K/V，必须**先换成标准 Self-Attention**，再做复数化。这意味着要用 `MultiheadAttention` 替换整个 `EfficientAdditiveAttnetion` + `LocalRepresentation` + `FCN` 三件套 → 架构级大改。

### 3. Complex Self-Attention ⚠️ 取决于选型

三条路线：

| 路线 | 原理 | 难度 | TRT兼容 |
|------|------|:---:|:---:|
| 复数内积注意力 | `softmax(\|Q·K^H\|)` 用复数内积替代实内积 | ⭐⭐ | ✅ 可分解为实运算 |
| 幅相分解注意力 | 幅度分支和相位分支各自做 Attention，融合 | ⭐⭐⭐ | ✅ |
| 实部-虚部分支协同 | 实部/虚部各自一路 Transformer，交叉门控 | ⭐⭐⭐⭐ | ⚠️ 复杂 |

**推荐幅相分解**: 调制识别的物理本质就是幅度调制和相位调制的组合，幅相分解有明确的信号处理解释。

### 4. Complex FFN / Complex LayerNorm ⚠️

- **Complex FFN** ✅: `Conv1d` 换复数 conv，与 Patch Embedding 同理，可行。
- **Complex LayerNorm** ❌: 复数归一化没有公认标准。对 (实部, 虚部) 分别归一化 → 破坏相位关系；对幅度+相位归一化 → 非线性。**建议保留实 BatchNorm**。

### 5. Amplitude-Phase Decoupled Head ✅✅✅ 最高可行，最低风险

不改动骨干，只换分类头：

```
当前:  GAP(feat) → Linear(64 → 11)

改造:
       feat → GAP → [feat_real, feat_imag]
         ├── Amplitude Branch: |feat| → Linear(64→64) → Linear(64→11)
         ├── Phase Branch:      angle(feat) → Linear(64→64) → Linear(64→11)
         └── Fusion: α * logit_amp + (1-α) * logit_phase → 最终分类
```

物理意义：QAM16/QAM64 靠幅度区分，QPSK/8PSK 靠相位区分，AM-DSB/WBFM 靠幅度/频率特性。幅相解耦头让网络显式学会这个分解。

与现有剪枝/蒸馏/TRT 部署完全兼容。

---

## 综合结论

```
改造项                 可行  风险  TRT兼容  建议优先级
─────────────────────────────────────────────────
Amplitude-Phase Head    ✅✅   低     ✅        P0 (立即做)
Complex Patch Embed     ✅✅   低     ✅        P1
Complex FFN             ✅    中     ✅        P1
Complex Self-Attn       ⚠️    高     ⚠️        P2 (需验证)
Complex Q/K/V Project   ⚠️    高     ⚠️        P2 (依赖上一条)
Complex LayerNorm       ❌    高     ❌        不建议
```

---

## 推荐落地路线

```
Phase 1 (本轮): Amplitude-Phase Decoupled Head
  └── 不改骨干, 只换分类头 → 快速验证收益
  └── 与现有剪枝/蒸馏/TRT部署完全兼容

Phase 2: Complex Patch Embedding + Complex FFN
  └── stemIQ → ComplexConv1d; FCN → ComplexFCN
  └── 保持 EfficientAdditiveAttention 不变

Phase 3 (谨慎): 幅相分解 Self-Attention
  └── 需先做 ablation: 复数attention vs 原始attention 精度增量
  └── 确认 TRT 支持后再合入主分支
```
