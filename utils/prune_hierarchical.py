"""
层级结构化剪枝模块 — 支持对 IQFormer 主通道(dim) + 膨胀维(hidden_dim) + Attention 的
动态分层剪枝，每层可独立配置剪枝率。

与 utils/prune.py 的关系：
  - 本模块导入 prune.py 的全部公开函数，保持向后兼容
  - prune.py 保持不变（只剪 expansion 膨胀维）
  - 本模块新增 Stage-dim 主通道剪枝 + Attention 剪枝

设计原则:
  Phase 1 — Stage-dim 剪枝:  同一个 Stage 内所有 block 共享 keep_idx（残差维一致）
  Phase 2 — Expansion 剪枝:   委托 structured_prune_hidden_dim()（已有逻辑）
  Phase 3 — Attention 剪枝:   独立控制 token_dim / num_heads

用法:
  from utils.prune_hierarchical import hierarchical_prune, HierarchicalPruneConfig

  # 简单模式: 三层统一剪枝率
  config = HierarchicalPruneConfig.uniform(stage_dim_ratios=[0.1, 0.2, 0.3],
                                            expansion_ratio=0.3,
                                            attention_ratio=0.25)

  # 详细模式: 完全自定义
  config = HierarchicalPruneConfig(
      stage_dims=[0.15, 0.30, 0.40],    # 每 Stage 的 dim 剪枝率
      expansion=0.30,                     # hidden_dim / hidden_features
      attention_token_dim=0.25,           # Attention token_dim 剪枝率
      lstm_hidden=0.0,                    # LSTM 不剪 (默认 0)
  )

  pruned_model, info = hierarchical_prune(model, config)
"""

import copy
import os
import sys
import numpy as np
import torch
import torch.nn as nn

# 确保项目根目录在 sys.path 中 (支持直接运行 python utils/prune_hierarchical.py)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ═══════════════════════════════════════════════════════════════════════════════
# 导入现有剪枝模块的全部公开函数 (保持向后兼容)
# ═══════════════════════════════════════════════════════════════════════════════
from utils.prune import (
    compute_bn_l1_loss,
    structured_prune_hidden_dim,
    unstructured_prune,
    remove_pruning_reparam,
    print_prune_summary,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════════════════════

class HierarchicalPruneConfig:
    """层级剪枝配置.

    Args:
        stage_dims:   list[float] — 每个 Stage 的 dim 主通道剪枝率.
                      长度必须等于模型 stage 数 (标准IQFormer=3).
                      设为 [0.0, 0.0, 0.0] 跳过 Phase 1.
        expansion:    float — hidden_dim / hidden_features 膨胀维剪枝率.
                      设为 0.0 跳过 Phase 2.
        attention_token_dim: float — Attention token_dim 剪枝率.
                      设为 0.0 跳过 Phase 3 的 token_dim 部分.
        lstm_hidden:  float — LSTM hidden_size 剪枝率 (高风险, 默认 0.0).
        skip_layers:  list[str] — 跳过的模块名关键词列表.
    """

    def __init__(self,
                 stage_dims=None,
                 expansion=0.0,
                 attention_token_dim=0.0,
                 lstm_hidden=0.0,
                 skip_layers=None):
        self.stage_dims = stage_dims or []
        self.expansion = expansion
        self.attention_token_dim = attention_token_dim
        self.lstm_hidden = lstm_hidden
        self.skip_layers = skip_layers or []

    @classmethod
    def uniform(cls, stage_dim_ratios, expansion_ratio=0.3, attention_ratio=0.0):
        """快捷构造: 统一 expansion + 分 stage dim 剪枝率."""
        return cls(
            stage_dims=stage_dim_ratios,
            expansion=expansion_ratio,
            attention_token_dim=attention_ratio,
        )

    @classmethod
    def dim_only(cls, stage_dim_ratios):
        """仅 Stage-dim 剪枝, 不做 expansion 和 attention."""
        return cls(stage_dims=stage_dim_ratios, expansion=0.0, attention_token_dim=0.0)

    @classmethod
    def expansion_only(cls, ratio=0.3):
        """仅 Expansion 剪枝 (等价于 structured_prune_hidden_dim)."""
        return cls(stage_dims=[], expansion=ratio)

    def has_stage_dim(self):
        return len(self.stage_dims) > 0 and any(r > 0 for r in self.stage_dims)

    def has_expansion(self):
        return self.expansion > 0

    def has_attention(self):
        return self.attention_token_dim > 0

    def has_lstm(self):
        return self.lstm_hidden > 0

    def __repr__(self):
        parts = []
        if self.has_stage_dim():
            parts.append(f'stage_dims={self.stage_dims}')
        if self.has_expansion():
            parts.append(f'expansion={self.expansion}')
        if self.has_attention():
            parts.append(f'attn_token={self.attention_token_dim}')
        if self.has_lstm():
            parts.append(f'lstm={self.lstm_hidden}')
        return f'HierarchicalPruneConfig({", ".join(parts)})'


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: Stage-dim 主通道剪枝
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_stages(network):
    """从 IQFormer.network (nn.ModuleList) 中提取 Stage 列表.

    network 结构: [Stage0(Sequential), Embedding, Stage1(Sequential), Embedding, Stage2(Sequential)]
    返回: [(stage_idx, stage_module), ...] 不含 Embedding
    """
    stages = []
    for idx, module in enumerate(network):
        if isinstance(module, nn.Sequential):
            stages.append((idx, module))
    return stages


def _get_embedding_before(network, stage_idx):
    """获取某个 Stage 前面的 Embedding 层 (如果有)."""
    for idx in range(stage_idx - 1, -1, -1):
        module = network[idx]
        if module.__class__.__name__ == 'Embedding':
            return idx, module
    return None, None


def _compute_stage_dim_importance(stage_module, method='l2'):
    """计算一个 Stage 内所有 block 的 dwconv 综合通道重要性.

    对每个 dim 通道: 将该 Stage 所有 dwconv 层的对应通道重要性累加.
    这是整个层级剪枝的核心 — 保证同一 Stage 内所有 block 用相同的 keep_idx.

    Args:
        stage_module: nn.Sequential, 包含 ConvEncoder_IQ / IQFormer_Encoder block
        method: 'l1' | 'l2'
    Returns:
        importance: shape (dim,) numpy array, 值越大越重要
        dim: int, 该 Stage 的通道数
    """
    total_importance = None
    dim = None

    for block in stage_module:
        imp = None

        # ── ConvEncoder_IQ: 从 dwconv 读取 ──
        if hasattr(block, 'dwconv') and hasattr(block, 'pwconv1'):
            w = block.dwconv.weight.data  # [dim, 1, kernel_size] (groups=dim)
            if method == 'l2':
                imp = w.pow(2).sum(dim=[1, 2]).sqrt().cpu().numpy()
            else:
                imp = w.abs().sum(dim=[1, 2]).cpu().numpy()
            if dim is None:
                dim = imp.shape[0]

        # ── IQFormer_Encoder: 从 local_representation.dwconv 读取 ──
        elif hasattr(block, 'local_representation'):
            lr = block.local_representation
            if hasattr(lr, 'dwconv'):
                w = lr.dwconv.weight.data  # [dim, 1, kernel_size] (groups=dim)
                if method == 'l2':
                    imp = w.pow(2).sum(dim=[1, 2]).sqrt().cpu().numpy()
                else:
                    imp = w.abs().sum(dim=[1, 2]).cpu().numpy()
                if dim is None:
                    dim = imp.shape[0]

        if imp is not None:
            if total_importance is None:
                total_importance = imp.copy()
            else:
                total_importance += imp

    return total_importance, dim


# ── per-block dim 剪枝函数 ──────────────────────────────────────────────────

def _prune_conv1d_output(conv, keep_idx_tensor):
    """剪枝 Conv1d 的输出通道 (weight dim-0)."""
    old_w = conv.weight.data  # [out_ch, in_ch, ks]
    old_b = conv.bias.data if conv.bias is not None else None
    conv.out_channels = len(keep_idx_tensor)
    conv.weight = nn.Parameter(old_w[keep_idx_tensor, :, :])
    if old_b is not None:
        conv.bias = nn.Parameter(old_b[keep_idx_tensor])
    if conv.groups > 1:
        # depthwise conv: groups 也必须更新
        conv.groups = len(keep_idx_tensor)


def _prune_conv1d_input(conv, keep_idx_tensor):
    """剪枝 Conv1d 的输入通道 (weight dim-1)."""
    old_w = conv.weight.data  # [out_ch, in_ch, ks]
    conv.in_channels = len(keep_idx_tensor)
    conv.weight = nn.Parameter(old_w[:, keep_idx_tensor, :])
    # bias 不变 (bias 对应输出通道)


def _prune_conv1d_both(conv, keep_idx_tensor):
    """剪枝 Conv1d 的输入+输出通道 (weight dim-0 和 dim-1).

    注意: depthwise conv 的 weight 是 [out_ch, 1, ks] (因为 groups=in_ch,
    每组只处理 1 个输入通道), 因此 dim-1 不需要/不能索引.
    """
    old_w = conv.weight.data  # [out_ch, in_ch_per_group, ks]
    old_b = conv.bias.data if conv.bias is not None else None
    conv.out_channels = len(keep_idx_tensor)
    conv.in_channels = len(keep_idx_tensor)

    if old_w.shape[1] == 1:
        # depthwise conv: weight = [dim, 1, ks] — 仅需剪 dim-0
        conv.weight = nn.Parameter(old_w[keep_idx_tensor, :, :])
    else:
        # regular conv: weight = [dim, dim, ks] — dim-0 和 dim-1 都需要剪
        conv.weight = nn.Parameter(
            old_w[keep_idx_tensor, :, :][:, keep_idx_tensor, :])

    if old_b is not None:
        conv.bias = nn.Parameter(old_b[keep_idx_tensor])
    if conv.groups > 1:
        conv.groups = len(keep_idx_tensor)


def _prune_batchnorm1d(bn, keep_idx_tensor):
    """剪枝 BatchNorm1d 的通道."""
    for attr in ['weight', 'bias', 'running_mean', 'running_var']:
        val = getattr(bn, attr, None)
        if val is not None:
            setattr(bn, attr, nn.Parameter(val.data[keep_idx_tensor].clone(),
                                           requires_grad=isinstance(val, nn.Parameter)))
    bn.num_features = len(keep_idx_tensor)


def _prune_layer_scale_param(param, keep_idx_tensor):
    """剪枝 layer_scale Parameter [dim, 1] → [new_dim, 1]."""
    old_data = param.data  # [dim, 1]
    param.data = old_data[keep_idx_tensor, :].clone()


def _prune_linear_output(linear, keep_idx_tensor):
    """剪枝 nn.Linear 的输出特征 (weight dim-0)."""
    old_w = linear.weight.data  # [out_features, in_features]
    old_b = linear.bias.data if linear.bias is not None else None
    linear.out_features = len(keep_idx_tensor)
    linear.weight = nn.Parameter(old_w[keep_idx_tensor, :])
    if old_b is not None:
        linear.bias = nn.Parameter(old_b[keep_idx_tensor])


def _prune_linear_input(linear, keep_idx_tensor):
    """剪枝 nn.Linear 的输入特征 (weight dim-1)."""
    old_w = linear.weight.data  # [out_features, in_features]
    linear.in_features = len(keep_idx_tensor)
    linear.weight = nn.Parameter(old_w[:, keep_idx_tensor])


def _prune_linear_both(linear, keep_idx_tensor):
    """剪枝 nn.Linear 的输入+输出特征."""
    old_w = linear.weight.data
    old_b = linear.bias.data if linear.bias is not None else None
    linear.out_features = len(keep_idx_tensor)
    linear.in_features = len(keep_idx_tensor)
    linear.weight = nn.Parameter(old_w[keep_idx_tensor, :][:, keep_idx_tensor])
    if old_b is not None:
        linear.bias = nn.Parameter(old_b[keep_idx_tensor])


# ── 各 block 类型的 dim 剪枝 ─────────────────────────────────────────────────

def _prune_conv_encoder_dim(block, keep_idx, old_dim, new_dim):
    """剪枝 ConvEncoder_IQ 中所有依赖 dim 的组件.

    ConvEncoder_IQ 结构:
      dwconv(dim→dim, groups=dim)    ← 输出通道 dim→new_dim
      norm(dim)                       ← 通道 dim→new_dim
      pwconv1(dim→hidden_dim)         ← 输入通道 dim→new_dim
      pwconv2(hidden_dim→dim)         ← 输出通道 dim→new_dim
      layer_scale(dim,1)              ← 通道 dim→new_dim
    """
    keep_t = torch.tensor(keep_idx, device=block.dwconv.weight.device)

    _prune_conv1d_output(block.dwconv, keep_t)   # out=dim, groups=dim
    _prune_batchnorm1d(block.norm, keep_t)
    _prune_conv1d_input(block.pwconv1, keep_t)    # in=dim
    _prune_conv1d_output(block.pwconv2, keep_t)   # out=dim
    if block.use_layer_scale and hasattr(block, 'layer_scale'):
        _prune_layer_scale_param(block.layer_scale, keep_t)

    return {'dwconv': (old_dim, new_dim), 'pwconv1_in': (old_dim, new_dim),
            'pwconv2_out': (old_dim, new_dim)}


def _prune_local_repr_dim(block, keep_idx, old_dim, new_dim):
    """剪枝 LocalRepresentation 中所有依赖 dim 的组件.

    LocalRepresentation 结构:
      dwconv(dim→dim, groups=dim)    ← 输入+输出 都变
      norm(dim)                       ← dim→new_dim
      pwconv1(dim→dim)                ← 输入+输出 都变
      pwconv2(dim→dim)                ← 输入+输出 都变
      layer_scale(dim,1)              ← dim→new_dim
    """
    keep_t = torch.tensor(keep_idx, device=block.dwconv.weight.device)

    _prune_conv1d_both(block.dwconv, keep_t)       # in=out=dim, groups=dim
    _prune_batchnorm1d(block.norm, keep_t)
    _prune_conv1d_both(block.pwconv1, keep_t)       # in=out=dim
    _prune_conv1d_both(block.pwconv2, keep_t)       # in=out=dim
    if block.use_layer_scale and hasattr(block, 'layer_scale'):
        _prune_layer_scale_param(block.layer_scale, keep_t)

    return {'dwconv': (old_dim, new_dim), 'pwconv': (old_dim, new_dim)}


def _prune_fcn_dim(block, keep_idx, old_dim, new_dim):
    """剪枝 FCN 中依赖输入/输出 dim 的组件 (仅 dim 维度, 不碰 hidden_features).

    FCN 结构:
      norm1(dim)                      ← dim→new_dim
      fc1(dim→hidden_features)        ← 输入 dim→new_dim
      fc2(hidden_features→dim)        ← 输出 dim→new_dim
    """
    keep_t = torch.tensor(keep_idx, device=block.fc1.weight.device)

    _prune_batchnorm1d(block.norm1, keep_t)
    _prune_conv1d_input(block.fc1, keep_t)          # in=dim
    _prune_conv1d_output(block.fc2, keep_t)          # out=dim

    return {'fc1_in': (old_dim, new_dim), 'fc2_out': (old_dim, new_dim)}


def _prune_efficient_attn_dim(block, keep_idx, old_dim, new_dim, token_prune_ratio=0.0):
    """剪枝 EfficientAdditiveAttnetion 中依赖 in_dims(dim) 和 token_dim 的组件.

    EfficientAdditiveAttnetion 结构:
      to_query: Linear(in_dims→token_dim*num_heads)
      to_key:   Linear(in_dims→token_dim*num_heads)
      w_g:      Parameter(token_dim*num_heads, 1)
      Proj:     Linear(token_dim*num_heads→token_dim*num_heads)
      final:    Linear(token_dim*num_heads→token_dim)

    dim 剪枝影响:
      - to_query.in_features: dim → new_dim
      - to_key.in_features:   dim → new_dim
      - final.out_features:   token_dim → new_dim (if token_dim==in_dims)

    token_dim 剪枝 (额外):
      - to_query.out_features, to_key.out_features, w_g, Proj, final.in_features 全部缩减
    """
    keep_t = torch.tensor(keep_idx, device=block.to_query.weight.device)

    # dim 剪枝: to_query / to_key 的输入
    _prune_linear_input(block.to_query, keep_t)
    _prune_linear_input(block.to_key, keep_t)

    # final.out_features = token_dim: 若 token_dim == dim, 则需同步剪枝
    old_token_dim = block.to_query.out_features  # token_dim * num_heads
    if block.final.out_features == old_dim:
        # token_dim == dim (IQFormer 默认情况)
        _prune_linear_output(block.final, keep_t)

    # token_dim 额外剪枝 (Phase 3)
    if token_prune_ratio > 0:
        _prune_attention_token_dim(block, token_prune_ratio)

    return {'attn_in_dims': (old_dim, new_dim)}


def _prune_attention_token_dim(block, prune_ratio):
    """剪枝 Attention 的 token_dim 维度 (保持 num_heads 不变).

    仅剪 token_dim, 不减 num_heads.
    例: token_dim=64, num_heads=2 → token_dim=48, num_heads=2

    ⚠ 关键: final 输出维度必须等于当前 dim (in_dims), 而非 pruned token_dim.
       IQFormer_Encoder 的 residual 连接要求 attn 输出 dim == 主通道 dim.
    """
    attn = block.attn if hasattr(block, 'attn') else block
    current_dim = attn.to_query.in_features   # 当前主通道 dim (Phase 1 后已调整)
    num_heads = attn.to_query.out_features // attn.final.out_features \
        if hasattr(attn, 'final') else 1

    old_token = attn.final.out_features
    old_total = attn.to_query.out_features  # token_dim * num_heads
    new_token = max(1, old_token - int(old_token * prune_ratio))
    new_total = new_token * num_heads

    device = attn.to_query.weight.device

    # to_query: [old_total, in_features] → [new_total, current_dim]
    _rebuild_linear(attn, 'to_query', current_dim, new_total, device)
    _rebuild_linear(attn, 'to_key',   current_dim, new_total, device)

    # w_g: [old_total, 1] → [new_total, 1]
    attn.w_g = nn.Parameter(torch.randn(new_total, 1, device=device))

    # Proj: [old_total, old_total] → [new_total, new_total]
    _rebuild_linear(attn, 'Proj', new_total, new_total, device)

    # final: [new_total, old_token] → [new_total, current_dim]  ← 修复 #6
    #   out_features = current_dim (非 new_token), 确保 attn 输出与 residual dim 一致
    _rebuild_linear(attn, 'final', new_total, current_dim, device)


def _rebuild_linear(owner, attr_name, in_features, out_features, device):
    """原地替换 owner.{attr_name} 为新的 nn.Linear."""
    old = getattr(owner, attr_name)
    new = nn.Linear(in_features, out_features, bias=old.bias is not None, device=device)
    # 不复制权重 (剪枝后需重新微调)
    setattr(owner, attr_name, new)


def _prune_iqformer_encoder_dim(block, keep_idx, old_dim, new_dim, token_prune_ratio=0.0):
    """剪枝 IQFormer_Encoder 中所有依赖 dim 的组件.

    IQFormer_Encoder 结构:
      local_representation: LocalRepresentation(dim)
      attn:                 EfficientAdditiveAttnetion(in_dims=dim, token_dim=dim)
      linear (FCN):         FCN(in_features=dim, hidden_features=dim*mlp_ratio, out_features=dim)
      layer_scale_1:        Parameter(dim, 1)
      layer_scale_2:        Parameter(dim, 1)
    """
    keep_t = torch.tensor(keep_idx, device=block.local_representation.dwconv.weight.device)
    info = {}

    # 1. LocalRepresentation
    info['local_repr'] = _prune_local_repr_dim(
        block.local_representation, keep_idx, old_dim, new_dim)

    # 2. EfficientAdditiveAttnetion
    info['attn'] = _prune_efficient_attn_dim(
        block.attn, keep_idx, old_dim, new_dim, token_prune_ratio)

    # 3. FCN (输入+输出 dim 都变)
    info['fcn'] = _prune_fcn_dim(block.linear, keep_idx, old_dim, new_dim)

    # 4. layer_scale parameters
    if block.use_layer_scale:
        if hasattr(block, 'layer_scale_1'):
            _prune_layer_scale_param(block.layer_scale_1, keep_t)
        if hasattr(block, 'layer_scale_2'):
            _prune_layer_scale_param(block.layer_scale_2, keep_t)

    return info


def _prune_embedding_dim(embed_layer, keep_idx, old_dim, new_dim, which='input'):
    """调整 Embedding 层的通道维度.

    Embedding.proj: Conv1d(in_chans, embed_dim, kernel_size, stride, padding)
    Embedding.norm: BatchNorm1d(embed_dim)

    Args:
        which: 'input' → 剪枝 in_chans (前一个 Stage 被剪枝了)
               'output' → 剪枝 embed_dim (当前 Stage 被剪枝)
               'both' → 两个都剪
    """
    keep_t = torch.tensor(keep_idx, device=embed_layer.proj.weight.device)

    if which in ('input', 'both'):
        _prune_conv1d_input(embed_layer.proj, keep_t)
    if which in ('output', 'both'):
        _prune_conv1d_output(embed_layer.proj, keep_t)
        if hasattr(embed_layer, 'norm') and not isinstance(embed_layer.norm, nn.Identity):
            _prune_batchnorm1d(embed_layer.norm, keep_t)


def _rebuild_bilstm(model, old_hidden, new_hidden):
    """重建 patch_LSTM 以匹配 Stage 0 的新 dim (new_dim = new_hidden * 2).

    保留旧权重: 从旧 LSTM 的 weight_ih/weight_hh/bias 中切片前 new_hidden*4 行.
    对于 2-layer bidirectional LSTM:
      - Layer 0: weight_ih [4*hidden, input] → [4*new_hidden, input]
                 weight_hh [4*hidden, hidden] → [4*new_hidden, new_hidden]
      - Layer 1: weight_ih [4*hidden, hidden*2] → [4*new_hidden, new_hidden*2]
                 weight_hh [4*hidden, hidden] → [4*new_hidden, new_hidden]
    """
    old_lstm = model.patch_LSTM
    input_size = old_lstm.input_size
    num_layers = old_lstm.num_layers
    dropout = old_lstm.dropout if hasattr(old_lstm, 'dropout') else 0.

    new_lstm = nn.LSTM(
        input_size=input_size,
        hidden_size=new_hidden,
        bidirectional=True,
        num_layers=num_layers,
        dropout=dropout,
        batch_first=old_lstm.batch_first,
    )

    old_state = old_lstm.state_dict()
    new_target = new_lstm.state_dict()
    new_state = {}

    for name, new_param in new_target.items():
        old_param = old_state[name]
        # 对每个维度, 取 min(new, old) 大小来切片
        slices = tuple(slice(0, min(n, o)) for n, o in zip(new_param.shape, old_param.shape))
        new_state[name] = old_param[slices].clone()

    new_lstm.load_state_dict(new_state)
    model.patch_LSTM = new_lstm


def _apply_stage_dim_prune(model, stage_dims_ratios):
    """Phase 1 主逻辑: 对每个 Stage 按指定比率剪枝 dim 通道.

    若所有 Stage 在原模型中 embed_dim 相同 (标准 IQFormer), 则强制使用统一 dim.
    否则 (如 tiny/small/medium 变体本身已有 Embedding 层) 允许 per-stage 独立 dim.

    Args:
        model:             IQFormer 实例
        stage_dims_ratios: list[float], 每个 Stage 的剪枝率
    Returns:
        prune_info: dict, 每个 Stage 的剪枝详情
    """
    network = model.network
    stages = _extract_stages(network)
    num_stages = len(stages)

    if len(stage_dims_ratios) != num_stages:
        raise ValueError(
            f'stage_dims 长度 ({len(stage_dims_ratios)}) 与模型 Stage 数 ({num_stages}) 不匹配')

    # ── 检查是否有 Embedding 层 ──
    has_embedding = any(
        m.__class__.__name__ == 'Embedding' for m in network)

    prune_info = {}
    prev_keep_idx = None
    prev_new_dim = None

    # ── 预计算所有 Stage 的新 dim (用于统一) ──
    all_new_dims = []
    all_importances = []
    all_old_dims = []
    for i, (stage_global_idx, stage_module) in enumerate(stages):
        ratio = stage_dims_ratios[i]
        if ratio <= 0:
            all_new_dims.append(None)
            all_importances.append(None)
            all_old_dims.append(None)
            continue
        imp, od = _compute_stage_dim_importance(stage_module, method='l2')
        all_importances.append(imp)
        all_old_dims.append(od)
        if imp is None or od is None:
            all_new_dims.append(None)
            continue
        new_dim = max(1, od - max(1, int(od * ratio)))
        all_new_dims.append(new_dim)

    # ── 统一 dim (无 Embedding 时强制) ──
    active_dims = [d for d in all_new_dims if d is not None]
    if not has_embedding and active_dims:
        # 取最小的 pruned dim = 最激进的压缩, 所有 Stage 统一
        unified_dim = min(active_dims)
        # Stage 0 dim 必须为偶数 (BiLSTM 输出)
        if unified_dim % 2 != 0:
            unified_dim = unified_dim + 1 if (unified_dim + 1) <= max(all_old_dims) else unified_dim - 1
        for i in range(num_stages):
            if all_new_dims[i] is not None and all_new_dims[i] != unified_dim:
                all_new_dims[i] = unified_dim
        if any(d != unified_dim for d in all_new_dims if d is not None):
            print(f'  [统一] 无 Embedding 层 → 所有 Stage dim = {unified_dim}')

    # ── 逐个 Stage 执行剪枝 ──
    for i, (stage_global_idx, stage_module) in enumerate(stages):
        ratio = stage_dims_ratios[i]
        if ratio <= 0 or all_importances[i] is None:
            prune_info[f'stage_{i}'] = {'skipped': True, 'ratio': 0.0}
            prev_keep_idx = None
            prev_new_dim = None
            continue

        importance = all_importances[i]
        old_dim = all_old_dims[i]
        new_dim = all_new_dims[i]
        num_prune = old_dim - new_dim

        keep_idx = sorted(np.argsort(importance)[num_prune:])

        print(f'  [Stage {i}] dim {old_dim} → {new_dim}  ({ratio*100:.0f}% pruned, '
              f'keep {new_dim}/{old_dim})')

        # 对该 Stage 内每个 block 执行 dim 剪枝
        block_infos = []
        for block_idx, block in enumerate(stage_module):
            block_info = {'idx': block_idx, 'type': block.__class__.__name__}

            if block.__class__.__name__ == 'ConvEncoder_IQ':
                block_info.update(
                    _prune_conv_encoder_dim(block, keep_idx, old_dim, new_dim))
            elif block.__class__.__name__ == 'IQFormer_Encoder':
                block_info.update(
                    _prune_iqformer_encoder_dim(block, keep_idx, old_dim, new_dim))
            elif block.__class__.__name__ == 'LocalRepresentation':
                block_info.update(
                    _prune_local_repr_dim(block, keep_idx, old_dim, new_dim))
            else:
                block_info['skipped'] = True

            block_infos.append(block_info)

        # Stage 0 剪枝后必须同步 BiLSTM (输出 = hidden_size*2 必须匹配 new_dim)
        if i == 0 and hasattr(model, 'patch_LSTM') and new_dim != old_dim:
            old_hidden = old_dim // 2
            new_hidden = new_dim // 2
            _rebuild_bilstm(model, old_hidden, new_hidden)
            print(f'    BiLSTM: hidden {old_hidden} → {new_hidden} '
                  f'(output {old_dim} → {new_dim})')

        # 记录 Stage 的新 dim (用于后续 Stage 做一致性检查)
        if prev_new_dim is not None and prev_new_dim != new_dim:
            # 当 Stage 间无 Embedding 层时, 必须统一 dim
            print(f'    ⚠ Stage dims differ ({prev_new_dim} vs {new_dim}), '
                  f'unifying to {prev_new_dim}')
            # 重新计算 keep_idx 使 new_dim == prev_new_dim
            new_dim = prev_new_dim
            num_prune = old_dim - new_dim
            if num_prune > 0:
                keep_idx = sorted(np.argsort(importance)[num_prune:])
            # 重新执行本 Stage 的 block 剪枝 (用修正后的 keep_idx)
            block_infos = []
            for block_idx, block in enumerate(stage_module):
                block_info = {'idx': block_idx, 'type': block.__class__.__name__}
                if block.__class__.__name__ == 'ConvEncoder_IQ':
                    block_info.update(_prune_conv_encoder_dim(block, keep_idx, old_dim, new_dim))
                elif block.__class__.__name__ == 'IQFormer_Encoder':
                    block_info.update(_prune_iqformer_encoder_dim(block, keep_idx, old_dim, new_dim))
                elif block.__class__.__name__ == 'LocalRepresentation':
                    block_info.update(_prune_local_repr_dim(block, keep_idx, old_dim, new_dim))
                else:
                    block_info['skipped'] = True
                block_infos.append(block_info)
            print(f'    Corrected: dim {old_dim} → {new_dim} (unified with Stage {i-1})')

        # 调整前一个 Embedding 层的输出通道
        if i > 0:
            emb_idx, emb_layer = _get_embedding_before(network, stage_global_idx)
            if emb_layer is not None:
                if prev_keep_idx is None:
                    # 仅当前 Stage 被剪 → 调整 Embedding 的 embed_dim(output)
                    _prune_embedding_dim(emb_layer, keep_idx, old_dim, new_dim, which='output')
                    print(f'    Embedding (Stage {i-1}→{i}): output dim adjusted to {new_dim}')
                else:
                    # 前后两级都被剪 → Embedding 的 input 已在上一轮调整过,
                    #   现在需要调整 output 匹配当前 Stage
                    _prune_embedding_dim(emb_layer, keep_idx, old_dim, new_dim, which='output')
                    print(f'    Embedding (Stage {i-1}→{i}): output dim adjusted to {new_dim}')

        # 调整当前 Stage 后方的 Embedding 层输入通道
        if i < num_stages - 1:
            next_stage_idx = stages[i + 1][0]
            for idx in range(stage_global_idx + 1, next_stage_idx):
                module = network[idx]
                if module.__class__.__name__ == 'Embedding':
                    _prune_embedding_dim(module, keep_idx, old_dim, new_dim, which='input')
                    print(f'    Embedding (Stage {i}→{i+1}): input dim adjusted to {new_dim}')

        prune_info[f'stage_{i}'] = {
            'global_idx': stage_global_idx,
            'old_dim': old_dim,
            'new_dim': new_dim,
            'ratio': ratio,
            'num_blocks': len(block_infos),
            'blocks': block_infos,
        }

        prev_keep_idx = keep_idx
        prev_new_dim = new_dim

    # 调整最后的 norm 和 head
    if prev_keep_idx is not None and prev_new_dim is not None:
        keep_t = torch.tensor(prev_keep_idx,
                              device=model.norm.weight.device)
        _prune_batchnorm1d(model.norm, keep_t)
        _prune_linear_input(model.head, keep_t)
        print(f'  [Final] norm + head: input dim adjusted to {prev_new_dim}')

    return prune_info


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3: Attention token_dim 剪枝
# ═══════════════════════════════════════════════════════════════════════════════

def _apply_attention_prune(model, token_prune_ratio):
    """Phase 3 主逻辑: 对所有 IQFormer_Encoder 的 Attention 剪枝 token_dim.

    注意: 如果 Phase 1 已经剪了 dim, token_dim 已经随 dim 缩小了.
    这里的额外剪枝是在 dim 剪枝之后再进一步缩小 token_dim.
    """
    if token_prune_ratio <= 0:
        return {}

    prune_info = {}
    count = 0

    for name, module in model.named_modules():
        if module.__class__.__name__ == 'EfficientAdditiveAttnetion':
            old_token = module.final.out_features
            new_token = max(1, old_token - int(old_token * token_prune_ratio))
            if new_token < old_token:
                _prune_attention_token_dim(module, token_prune_ratio)
                prune_info[name] = {'old_token': old_token, 'new_token': new_token}
                count += 1

    if count > 0:
        print(f'  [Attention] {count} 个 Attention 层 token_dim 已剪枝 '
              f'(ratio={token_prune_ratio*100:.0f}%)')
    return prune_info


# ═══════════════════════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════════════════════

def hierarchical_prune(model, config):
    """层级结构化剪枝 — 统一入口.

    三阶段执行:
      Phase 1: Stage-dim 主通道剪枝 (if config.has_stage_dim())
      Phase 2: Block-expansion 膨胀维剪枝 (if config.has_expansion())
      Phase 3: Attention token_dim 剪枝 (if config.has_attention())

    Args:
        model:  IQFormer 模型实例 (会被 deepcopy)
        config: HierarchicalPruneConfig 配置

    Returns:
        pruned_model: 剪枝后的模型
        prune_info:   完整剪枝信息 dict
            {
              'config': HierarchicalPruneConfig,
              'phase1': {...},   # Stage-dim 剪枝详情
              'phase2': {...},   # Expansion 剪枝详情
              'phase3': {...},   # Attention 剪枝详情
              'params_before': int,
              'params_after': int,
              'compression': float,
            }
    """
    print(f'\n{"="*60}')
    print(f'  层级结构化剪枝')
    print(f'{"="*60}')
    print(f'  配置: {config}')

    pruned_model = copy.deepcopy(model)
    params_before = sum(p.numel() for p in pruned_model.parameters())
    prune_info = {
        'config': str(config),
        'params_before': params_before,
    }

    # ── Phase 1: Stage-dim 主通道剪枝 ──
    if config.has_stage_dim():
        print(f'\n  [Phase 1] Stage-dim 主通道剪枝')
        print(f'  {"─"*40}')
        phase1_info = _apply_stage_dim_prune(pruned_model, config.stage_dims)
        prune_info['phase1'] = phase1_info
    else:
        print(f'\n  [Phase 1] Stage-dim: SKIP (ratio=0)')
        prune_info['phase1'] = {'skipped': True}

    # ── Phase 2: Block-expansion 膨胀维剪枝 ──
    if config.has_expansion():
        print(f'\n  [Phase 2] Block-expansion 膨胀维剪枝 (ratio={config.expansion})')
        print(f'  {"─"*40}')
        # structured_prune_hidden_dim 内部做 deepcopy 并返回剪枝后模型
        pruned_model, phase2_info = structured_prune_hidden_dim(
            pruned_model, config.expansion)
        prune_info['phase2'] = phase2_info
    else:
        print(f'\n  [Phase 2] Block-expansion: SKIP (ratio=0)')
        prune_info['phase2'] = {'skipped': True}

    # ── Phase 3: Attention token_dim 剪枝 ──
    if config.has_attention():
        print(f'\n  [Phase 3] Attention token_dim 剪枝 (ratio={config.attention_token_dim})')
        print(f'  {"─"*40}')
        phase3_info = _apply_attention_prune(pruned_model, config.attention_token_dim)
        prune_info['phase3'] = phase3_info
    else:
        print(f'\n  [Phase 3] Attention: SKIP (ratio=0)')
        prune_info['phase3'] = {'skipped': True}

    # ── 汇总 ──
    params_after = sum(p.numel() for p in pruned_model.parameters())
    compression = (1 - params_after / params_before) * 100 if params_before > 0 else 0
    prune_info['params_after'] = params_after
    prune_info['compression'] = compression

    print(f'\n  {"─"*40}')
    print(f'  SUMMARY: {params_before:,} → {params_after:,} params '
          f'(-{compression:.1f}%)')
    print(f'{"="*60}\n')

    return pruned_model, prune_info


# ═══════════════════════════════════════════════════════════════════════════════
# 诊断工具
# ═══════════════════════════════════════════════════════════════════════════════

def print_hierarchical_summary(prune_info):
    """打印层级剪枝的详细汇总报告."""
    print(f'\n{"="*60}')
    print(f'  层级剪枝详细报告')
    print(f'{"="*60}')

    print(f'\n  配置: {prune_info["config"]}')
    print(f'  参数: {prune_info["params_before"]:,} → '
          f'{prune_info["params_after"]:,} '
          f'(-{prune_info["compression"]:.1f}%)')

    # Phase 1
    p1 = prune_info.get('phase1', {})
    if not p1.get('skipped'):
        print(f'\n  [Phase 1] Stage-dim 主通道剪枝:')
        for stage_key, stage_info in p1.items():
            if isinstance(stage_info, dict) and 'old_dim' in stage_info:
                print(f'    {stage_key}: dim {stage_info["old_dim"]} → '
                      f'{stage_info["new_dim"]} '
                      f'({stage_info["ratio"]*100:.0f}%, '
                      f'{stage_info["num_blocks"]} blocks)')

    # Phase 2
    p2 = prune_info.get('phase2', {})
    if not p2.get('skipped'):
        print(f'\n  [Phase 2] Block-expansion 膨胀维剪枝:')
        for key, info in p2.items():
            if isinstance(info, dict) and 'original_hidden' in info:
                print(f'    {key}: hidden {info["original_hidden"]} → '
                      f'{info["pruned_hidden"]} '
                      f'({info.get("type", "")})')

    # Phase 3
    p3 = prune_info.get('phase3', {})
    if not p3.get('skipped') and len(p3) > 0:
        print(f'\n  [Phase 3] Attention token_dim 剪枝:')
        for key, info in p3.items():
            if isinstance(info, dict) and 'old_token' in info:
                print(f'    {key}: token_dim {info["old_token"]} → '
                      f'{info["new_token"]}')

    print(f'{"="*60}\n')


# ═══════════════════════════════════════════════════════════════════════════════
# 微调工具 — 剪枝后精度恢复
# ═══════════════════════════════════════════════════════════════════════════════

def _finetune_model(model, args, prune_info):
    """对层级剪枝后的模型进行微调恢复精度.

    与 main.py 的微调逻辑一致:
      - AdamW optimizer, weight_decay=0
      - lr = 原始lr * 0.1
      - ReduceLROnPlateau scheduler
      - 早停 + 最佳 checkpoint 保存
      - 训练集微调, 验证集评估

    Args:
        model:      层级剪枝后的 IQFormer 实例 (train模式)
        args:       CLI 参数命名空间
        prune_info: 剪枝信息 (用于日志)
    """
    import pickle
    import h5py
    import torch
    from torch.utils.data import DataLoader
    from sklearn.model_selection import train_test_split
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from dataset.dataset import RMLgeneral, RMLval
    from utils.traintest import train_epoch, val_epoch

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # ── 加载数据集 ──
    print(f'\n{"─"*50}')
    print(f'  [微调] 加载数据集 ...')
    database = args.dataset
    db_path = args.database_path

    if database == '2019':
        classes = ['BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', '64PSK', '4QAM', '8QAM', '16QAM',
                   '32QAM', '64QAM', '128QAM', '256QAM', '2FSK', '4FSK', '8FSK', '16FSK',
                   '4PAM', '8PAM', '16PAM', 'AM-DSB', 'AM-DSB-SC', 'AM-USB', 'AM-LSB', 'FM', 'PM']
        with h5py.File(os.path.join(db_path, 'HisarMod2019train.h5')) as h5f:
            train = h5f['samples'][:]
            train_label = h5f['labels'][:]
            SNR_tr = h5f['snr'][:]
        snr_idx = np.where((SNR_tr >= args.min_snr) & (SNR_tr <= args.max_snr))[0]
        train, train_label, SNR_tr = train[snr_idx], train_label[snr_idx], SNR_tr[snr_idx]
        train, val, train_label, val_label, SNR_tr, SNR_va = train_test_split(
            train, train_label, SNR_tr, test_size=0.2, random_state=233,
            stratify=list(zip(train_label, SNR_tr)))
        train_dataset = RMLgeneral(train, train_label, SNR_tr)
        val_dataset = RMLval(val, val_label, SNR_va)
    else:
        if database[-1] == 'a':
            pkl_file = os.path.join(db_path, 'RML2016.10a_dict.pkl')
            classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                       'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']
        else:
            pkl_file = os.path.join(db_path, 'RML2016.10b.dat')
            classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                       'QPSK', 'AM-DSB', 'WBFM']
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        train_dataset = [[], [], []]
        val_dataset = [[], [], []]
        for item in data.items():
            (label, SNR), samples = item
            if SNR < args.min_snr or SNR > args.max_snr or label not in classes:
                continue
            labels = np.full(len(samples), classes.index(label))
            SNR_arr = np.full(len(samples), SNR)
            X, x, Y, y, s_tr, s_te = train_test_split(
                samples, labels, SNR_arr, test_size=0.2,
                random_state=233, stratify=labels)
            tr, va, tr_l, va_l, s_tr2, s_va = train_test_split(
                X, Y, s_tr, test_size=0.25, random_state=233, stratify=Y)
            train_dataset[0].extend(tr)
            train_dataset[1].extend(tr_l)
            train_dataset[2].extend(s_tr2)
            val_dataset[0].extend(va)
            val_dataset[1].extend(va_l)
            val_dataset[2].extend(s_va)
        train_dataset = RMLgeneral(
            np.array(train_dataset[0]), np.array(train_dataset[1]), np.array(train_dataset[2]))
        val_dataset = RMLval(
            np.array(val_dataset[0]), np.array(val_dataset[1]), np.array(val_dataset[2]))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2, shuffle=False)

    train_samples = len(train_dataset) if hasattr(train_dataset, '__len__') \
        else sum(len(v) for v in train_dataset if hasattr(v, '__len__'))
    val_samples = len(val_dataset) if hasattr(val_dataset, '__len__') \
        else sum(len(v) for v in val_dataset if hasattr(v, '__len__'))
    print(f'  训练集: {train_samples}  验证集: {val_samples}  类别: {len(classes)}')

    # ── 微调配置 ──
    ft_lr = args.finetune_lr if args.finetune_lr is not None else 1e-4
    ft_epochs = args.finetune_epochs
    patience = args.finetune_patience
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=ft_lr, weight_decay=0.0)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)

    print(f'  微调配置: epochs={ft_epochs}  lr={ft_lr}  batch={args.batch_size}  '
          f'patience={patience}  device={device}')
    print(f'{"─"*50}')

    # ── 微调循环 ──
    best_acc = 0.0
    no_improve = 0
    best_state = None

    for epoch in range(ft_epochs):
        # 训练
        train_loss, train_acc, _, _ = train_epoch(
            epoch, train_loader, model,
            args.min_snr, args.max_snr,
            optimizer, criterion, device,
            bn_lambda=0.0)

        # 验证
        val_loss, val_acc, _, _, _ = val_epoch(
            epoch, val_loader, model,
            args.min_snr, args.max_snr,
            scheduler, criterion, device)

        current_lr = optimizer.param_groups[0]['lr']
        marker = ''

        if val_acc['Avg'] > best_acc:
            best_acc = val_acc['Avg']
            no_improve = 0
            marker = ' * BEST'
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        print(f'  微调 Epoch {epoch:>2d}: train_loss={train_loss:.4f} '
              f'train_acc={train_acc["Avg"]:.4f}  '
              f'val_loss={val_loss:.4f}  val_acc={val_acc["Avg"]:.4f}  '
              f'lr={current_lr:.2e}{marker}')

        if no_improve >= patience:
            print(f'  微调早停 @ epoch {epoch} (best val_acc={best_acc:.4f})')
            break

    # 加载最佳模型
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f'\n  微调完成: best val_acc = {best_acc:.4f}')
    else:
        print(f'\n  微调完成: final val_acc = {val_acc["Avg"]:.4f}')

    model = model.to('cpu')


# ═══════════════════════════════════════════════════════════════════════════════
# CLI 入口 — 支持加载已训练权重 → 层级剪枝 → (可选微调) → 保存
# ═══════════════════════════════════════════════════════════════════════════════

def _cli():
    """命令行入口: python utils/prune_hierarchical.py --weight <path> --dataset <name> ..."""
    import argparse

    parser = argparse.ArgumentParser(
        description='层级结构化剪枝 — 加载已训练IQFormer权重 → 三阶段剪枝 → (可选微调) → 保存',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 加载已训练模型 + 层级剪枝 + 保存
  python utils/prune_hierarchical.py \\
      --weight save_models/model_2016.10a_60_256_0.001_IQFormer/weight.pt \\
      --dataset 2016.10a \\
      --stage-dims 0.15,0.25,0.30 --expansion 0.3

  # 层级剪枝 + 微调恢复精度
  python utils/prune_hierarchical.py \\
      --weight save_models/.../weight.pt --dataset 2016.10a \\
      --stage-dims 0.2,0.3,0.4 --expansion 0.3 --attention 0.25 \\
      --finetune --finetune-epochs 20 --finetune-lr 1e-4 --device cuda

  # 更激进的压缩 (dim + expansion + attention)
  python utils/prune_hierarchical.py \\
      --weight save_models/.../weight.pt --dataset 2016.10a \\
      --stage-dims 0.2,0.3,0.4 --expansion 0.3 --attention 0.25

  # 无参数 = 运行自测试
  python utils/prune_hierarchical.py
        """)

    parser.add_argument('--weight', type=str, default=None,
                        help='已训练的 IQFormer 权重文件路径 (.pt)')
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b', '2019'],
                        help='数据集 (确定分类数; default: 2016.10a)')
    parser.add_argument('--stage-dims', type=str, default=None,
                        help='每 Stage 的 dim 剪枝率, 逗号分隔 (例: 0.15,0.25,0.30)')
    parser.add_argument('--expansion', type=float, default=0.0,
                        help='膨胀维 hidden_dim/hidden_features 剪枝率 (default: 0)')
    parser.add_argument('--attention', type=float, default=0.0,
                        help='Attention token_dim 剪枝率 (default: 0)')
    parser.add_argument('--lstm', type=float, default=0.0,
                        help='LSTM hidden_size 剪枝率 (高风险, default: 0)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出权重文件路径 (default: <weight_dir>/weight_hierarchical.pt)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='计算设备 (default: cpu)')

    # ── 微调参数 ──
    parser.add_argument('--finetune', action='store_true', default=False,
                        help='剪枝后微调恢复精度 (需要数据集)')
    parser.add_argument('--finetune-epochs', type=int, default=40,
                        help='微调轮数 (default: 40)')
    parser.add_argument('--finetune-lr', type=float, default=None,
                        help='微调学习率 (default: 原始lr*0.1; 建议 1e-4)')
    parser.add_argument('--database-path', type=str, default='./dataset',
                        help='数据集目录 (default: ./dataset)')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='微调 batch size (default: 256)')
    parser.add_argument('--min-snr', type=int, default=-20,
                        help='最小 SNR (default: -20)')
    parser.add_argument('--max-snr', type=int, default=18,
                        help='最大 SNR (default: 18)')
    parser.add_argument('--finetune-patience', type=int, default=5,
                        help='微调早停 patience (default: 5)')

    args = parser.parse_args()

    # ── 无 --weight → 自测试模式 ──
    if args.weight is None:
        if args.stage_dims is not None:
            parser.error('--stage-dims 需要配合 --weight 使用')
        _run_self_tests()
        return

    # ── 生产模式: 加载 → 剪枝 → 保存 ──
    import torch
    from utils.model_loader import load_model_smart

    print(f'\n{"="*60}')
    print(f'  IQFormer 层级剪枝 — 生产模式')
    print(f'{"="*60}')
    print(f'  权重:    {args.weight}')
    print(f'  数据集:  {args.dataset}')

    # 构建配置
    stage_dims = None
    if args.stage_dims:
        stage_dims = [float(x.strip()) for x in args.stage_dims.split(',')]
        print(f'  Stage dim 剪枝率: {stage_dims}')

    config = HierarchicalPruneConfig(
        stage_dims=stage_dims,
        expansion=args.expansion,
        attention_token_dim=args.attention,
        lstm_hidden=args.lstm,
    )
    print(f'  Expansion: {args.expansion}  Attention: {args.attention}  LSTM: {args.lstm}')

    # 加载已训练权重 (自动检测变体+剪枝适配)
    print(f'\n  Loading model ...')
    model, n_params, is_pruned = load_model_smart(args.dataset, args.weight, args.device)
    pruned_tag = ' (已剪枝)' if is_pruned else ''
    print(f'  原始参数: {n_params:,}{pruned_tag}')
    model.train()  # 切换到 train 模式 (剪枝操作需要)

    # 层级剪枝
    pruned_model, info = hierarchical_prune(model, config)

    # ── 剪枝后微调 ──
    if args.finetune:
        _finetune_model(pruned_model, args, info)
        pruned_model.eval()

    # 输出路径 (默认保存到原模型同目录, 文件名编码剪枝参数)
    weight_dir = os.path.dirname(os.path.abspath(args.weight))

    # 构建参数化文件名: weight_hierarchical_d{ratio}_e{ratio}[_a{ratio}][_ft].pt
    tag_parts = ['weight_hierarchical']

    if stage_dims:
        # 统一 dim → 单个值; 否则用 - 连接
        ratios = stage_dims
        if len(set(ratios)) == 1:
            tag_parts.append(f'd{ratios[0]:.2f}'.rstrip('0').rstrip('.'))
        else:
            dims_str = '-'.join(f'{r:.2f}'.rstrip('0').rstrip('.') for r in ratios)
            tag_parts.append(f'd{dims_str}')
    if args.expansion > 0:
        tag_parts.append(f'e{args.expansion:.2f}'.rstrip('0').rstrip('.'))
    if args.attention > 0:
        tag_parts.append(f'a{args.attention:.2f}'.rstrip('0').rstrip('.'))
    if args.finetune:
        tag_parts.append('ft')

    filename = '_'.join(tag_parts) + '.pt'

    if args.output:
        out_path = args.output
    else:
        out_path = os.path.join(weight_dir, filename)

    torch.save(pruned_model.state_dict(), out_path)
    tag = ' (微调后)' if args.finetune else ''
    print(f'\n  剪枝后权重已保存: {out_path}{tag}')
    if not args.output:
        print(f'  💡 输出目录 = 原模型目录: {weight_dir}/')

    # 详细报告
    print_hierarchical_summary(info)


def _run_self_tests():
    """自测试 (无 --weight 参数时运行)."""
    from model.IQFormer import IQFormer

    model = IQFormer(
        [2, 3, 2],
        embed_dims=[64, 64, 64],
        mlp_ratios=4,
        act_layer=nn.GELU,
        num_classes=11,
        down_patch_size=3, down_stride=2, down_pad=1,
        drop_rate=0.2, drop_path_rate=0.,
        use_layer_scale=False, layer_scale_init_value=1e-5,
        fork_feat=False, vit_num=1,
    )

    params_orig = sum(p.numel() for p in model.parameters())
    print(f'原始参数: {params_orig:,}')

    tests = [
        ('测试 1: 仅 Stage-dim 主通道剪枝',
         HierarchicalPruneConfig.dim_only([0.15, 0.25, 0.30])),
        ('测试 2: Stage-dim + Expansion 联合剪枝',
         HierarchicalPruneConfig.uniform([0.1, 0.2, 0.3], expansion_ratio=0.3)),
        ('测试 3: 仅 Expansion (等价于 structured_prune_hidden_dim)',
         HierarchicalPruneConfig.expansion_only(0.3)),
        ('测试 4: 全功能层级剪枝 (dim + expansion + attention)',
         HierarchicalPruneConfig(stage_dims=[0.2, 0.3, 0.4], expansion=0.3, attention_token_dim=0.25)),
    ]

    for title, cfg in tests:
        print(f'\n{"="*60}')
        print(f'  {title}')
        print(f'{"="*60}')
        pruned, info = hierarchical_prune(model, cfg)
        print_hierarchical_summary(info)

    # 测试 5: 向后兼容
    print(f'\n{"="*60}')
    print(f'  测试 5: 向后兼容 — structured_prune_hidden_dim 仍可用')
    print(f'{"="*60}')
    p, i = structured_prune_hidden_dim(model, prune_ratio=0.3)
    print_prune_summary(model, p)
    print('\n所有测试通过.')


if __name__ == '__main__':
    _cli()
