#!/usr/bin/env python3
"""
ALPHA-Prune: Adaptive Layer-wise Heterogeneous Pruning Allocation for IQFormer.

基于重建误差理论与聚类分层的自适应层级异构剪枝参数生成方法。

核心流程:
  Step 1: 各 Stage 在 dim/expansion/attention 三个维度上的失真-剪枝率曲线
  Step 2: OWL 离群值比例修正
  Step 3: ATP 等差递增基线分配 + β 网格搜索
  Step 4: 三维动态规划求解最优参数组合
  Step 5: 生成 HierarchicalPruneConfig

用法:
  python utils/alpha_prune.py --weight <path> --target 0.5 --output config.json

参考文献:
  ATP (arXiv 2025), RDP/RDHP (TPAMI 2025), OWL, HCPrune
"""

import argparse
import copy
import json
import os
import sys
import time
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from scipy.signal import stft

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils.model_loader import load_model_smart
from utils.prune_hierarchical import HierarchicalPruneConfig, hierarchical_prune


# ═══════════════════════════════════════════════════════════════════════════════
# Step 0: 校准集构建
# ═══════════════════════════════════════════════════════════════════════════════

def build_calibration_set(data_path, dataset_name='2016.10a',
                           n_samples=512, min_snr=-20, max_snr=18,
                           seed=42):
    """从训练集分层采样校准集, 覆盖所有调制类型和 SNR 级别.

    Args:
        data_path:   数据集 pickle 路径
        dataset_name: '2016.10a' | '2016.10b' | '2019'
        n_samples:   目标采样数 (实际可能略少, 受数据限制)
        min_snr, max_snr: SNR 范围
        seed:        随机种子

    Returns:
        list of (iq_tensor, stft_tensor, label_idx) — 每个元素为 CPU tensor
    """
    rng = np.random.RandomState(seed)

    if dataset_name == '2016.10a':
        classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
                   'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']
    elif dataset_name == '2016.10b':
        classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
                   'QAM64', 'QPSK', 'AM-DSB', 'WBFM']
    else:
        classes = ['BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', '64PSK',
                   '4QAM', '8QAM', '16QAM', '32QAM', '64QAM', '128QAM',
                   '256QAM', '2FSK', '4FSK', '8FSK', '16FSK', '4PAM',
                   '8PAM', '16PAM', 'AM-DSB', 'AM-DSB-SC', 'AM-USB',
                   'AM-LSB', 'FM', 'PM']

    with open(data_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    snr_range = range(min_snr, max_snr + 1, 2)

    # 收集所有有效 (modulation, snr) bin
    bins = [(mod, s) for (mod, s) in data.keys()
            if mod in classes and s in snr_range]
    n_bins = len(bins)
    per_bin = max(1, n_samples // n_bins)

    samples = []
    for (mod, s) in bins:
        arr = data[(mod, s)]
        n_available = len(arr)
        n_take = min(per_bin, n_available)
        if n_take > 0:
            indices = rng.choice(n_available, size=n_take, replace=False)
            for idx in indices:
                iq = arr[idx].astype(np.float32)
                # STFT 金标准: I/Q 分别 STFT + 复数合成
                _, _, stp_i = stft(iq[0, :], 1.0, 'blackman', 31, 30, 128)
                _, _, stp_q = stft(iq[1, :], 1.0, 'blackman', 31, 30, 128)
                stft_mag = np.abs(stp_i[:32, :] + 1j * stp_q[:32, :])
                stft_spec = np.expand_dims(stft_mag, 0).astype(np.float32)

                samples.append((
                    torch.from_numpy(iq),
                    torch.from_numpy(stft_spec),
                    classes.index(mod)
                ))

    print(f'[校准集] {len(samples)} 样本 ({n_bins} bins × ~{per_bin}/bin)')
    return samples


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: Stage 级失真-剪枝率曲线评估
# ═══════════════════════════════════════════════════════════════════════════════

def _get_stage_blocks(model):
    """从 IQFormer 模型中提取各 Stage 的 block 列表.

    Returns:
        list of list: stages[i] = [block_0, block_1, ...] for stage i
    """
    stages = []
    current_stage = []
    for child in model.network:
        if isinstance(child, nn.Sequential):
            # 这是一个 Stage (ModuleList 中的 Sequential)
            if current_stage:
                stages.append(current_stage)
            current_stage = list(child)
        elif hasattr(child, 'proj'):
            # Embedding 层 (下采样), 分隔 Stage
            if current_stage:
                stages.append(current_stage)
            current_stage = []
    if current_stage:
        stages.append(current_stage)
    return stages


def _compute_dim_importance(stage_blocks):
    """计算 Stage-dim 主通道的每通道重要性 (基于 dwconv 权重 L2 范数).

    Returns:
        importance: 1D tensor, 每个 dim 通道的重要性
    """
    all_importance = []
    for block in stage_blocks:
        # ConvEncoder_IQ 和 LocalRepresentation 都有 dwconv
        if hasattr(block, 'dwconv'):
            w = block.dwconv.weight  # (C, 1, kernel)
            imp = torch.norm(w.reshape(w.shape[0], -1), dim=1)  # per-output-channel
            all_importance.append(imp)
        # IQFormer_Encoder 包含 local_representation (有 dwconv)
        if hasattr(block, 'local_representation') and hasattr(block.local_representation, 'dwconv'):
            w = block.local_representation.dwconv.weight
            imp = torch.norm(w.reshape(w.shape[0], -1), dim=1)
            all_importance.append(imp)
    if not all_importance:
        return None
    # 取各 block 的 per-channel 重要性均值
    stacked = torch.stack([i / i.sum() for i in all_importance])  # 归一化后平均
    return stacked.mean(dim=0)


def _compute_expansion_importance(stage_blocks):
    """计算 expansion (pwconv1) 的每通道重要性.

    Returns:
        importance: 1D tensor, 每个 expansion 通道的重要性
    """
    all_importance = []
    for block in stage_blocks:
        if hasattr(block, 'pwconv1'):
            w = block.pwconv1.weight  # (hidden_dim, dim, 1)
            imp = torch.norm(w.reshape(w.shape[0], -1), dim=1)
            all_importance.append(imp)
        if hasattr(block, 'linear') and hasattr(block.linear, 'fc1'):
            w = block.linear.fc1.weight  # FCN hidden_features
            imp = torch.norm(w.reshape(w.shape[0], -1), dim=1)
            all_importance.append(imp)
    if not all_importance:
        return None
    stacked = torch.stack([i / i.sum() for i in all_importance])
    return stacked.mean(dim=0)


def _compute_attention_importance(stage_blocks):
    """计算 Attention token_dim 的每维度重要性.

    EfficientAdditiveAttnetion: to_query, to_key, Proj, final 都使用 token_dim.
    取 to_query.weight 的 L2 范数作为 token_dim 重要性。
    """
    all_importance = []
    for block in stage_blocks:
        if hasattr(block, 'attn') and hasattr(block.attn, 'to_query'):
            w = block.attn.to_query.weight  # (token_dim*num_heads, in_dims)
            # 每 token_dim 的重要性：reshape 后按 token_dim 聚合
            token_dim = block.attn.final.out_features  # final 输出 = token_dim
            w_reshaped = w.reshape(-1, token_dim, w.shape[1])  # (heads?, token_dim, in)
            imp = torch.norm(w_reshaped, dim=-1).mean(dim=0)  # 跨 head 平均
            all_importance.append(imp)
    if not all_importance:
        return None
    stacked = torch.stack([i / i.sum() for i in all_importance])
    return stacked.mean(dim=0)


def compute_distortion_curves(model, calib_samples, ratios=None):
    """计算各 Stage × 维度 的失真-剪枝率曲线.

    对每个 (stage, dim_type, ratio):
      - 基于 L2 重要性排序
      - 估算剪掉 ratio 比例的通道后的相对重要性损失

    Args:
        model:         IQFormer 模型 (eval mode)
        calib_samples: build_calibration_set() 的输出
        ratios:        候选剪枝率列表 (默认 0.05 到 0.50, 步长 0.05)

    Returns:
        dict with keys 'dim', 'exp', 'attn', each a list of lists:
          distortion[dim_type][stage_idx][ratio_idx] = float (0~1 之间的相对失真)
    """
    if ratios is None:
        ratios = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                  0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

    stages = _get_stage_blocks(model)
    n_stages = len(stages)
    print(f'[失真评估] 模型有 {n_stages} 个 Stage')

    result = {'dim': [], 'exp': [], 'attn': []}

    for stage_idx, stage_blocks in enumerate(stages):
        # --- dim 维度 ---
        imp_dim = _compute_dim_importance(stage_blocks)
        dim_curve = []
        if imp_dim is not None:
            imp_sorted, _ = torch.sort(imp_dim)
            total = imp_sorted.sum()
            for r in ratios:
                k = max(1, int(len(imp_sorted) * r))
                lost = imp_sorted[:k].sum() / total
                dim_curve.append(float(lost))
        else:
            dim_curve = [0.0] * len(ratios)
        result['dim'].append(dim_curve)

        # --- expansion 维度 ---
        imp_exp = _compute_expansion_importance(stage_blocks)
        exp_curve = []
        if imp_exp is not None:
            imp_sorted, _ = torch.sort(imp_exp)
            total = imp_sorted.sum()
            for r in ratios:
                k = max(1, int(len(imp_sorted) * r))
                lost = imp_sorted[:k].sum() / total
                exp_curve.append(float(lost))
        else:
            exp_curve = [0.0] * len(ratios)
        result['exp'].append(exp_curve)

        # --- attention 维度 ---
        imp_attn = _compute_attention_importance(stage_blocks)
        attn_curve = []
        if imp_attn is not None:
            imp_sorted, _ = torch.sort(imp_attn)
            total = imp_sorted.sum()
            for r in ratios:
                k = max(1, int(len(imp_sorted) * r))
                lost = imp_sorted[:k].sum() / total
                attn_curve.append(float(lost))
        else:
            attn_curve = [0.0] * len(ratios)
        result['attn'].append(attn_curve)

        print(f'  Stage {stage_idx}: dim_imp={len(imp_dim) if imp_dim is not None else "N/A"}ch, '
              f'exp_imp={len(imp_exp) if imp_exp is not None else "N/A"}ch, '
              f'attn_imp={len(imp_attn) if imp_attn is not None else "N/A"}d')

    result['ratios'] = ratios
    result['n_stages'] = n_stages
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 可视化: 失真-剪枝率曲线
# ═══════════════════════════════════════════════════════════════════════════════

def plot_distortion_curves(distortion, save_dir, rho=None,
                            atp_baseline=None, dp_result=None):
    """生成失真-剪枝率曲线图 (dim / expansion / attention 各一张).

    每张图含:
      - 各 Stage 的失真曲线 (不同颜色)
      - OWL 修正标记 (rho 值)
      - ATP 基线参考线
      - DP 最优解标记

    Args:
        distortion:   compute_distortion_curves() 输出
        save_dir:     图片保存目录
        rho:          OWL 修正因子 (可选)
        atp_baseline: ATP 基线值 (可选)
        dp_result:    DP 求解结果 (可选, 用于标记最优解)
    """
    os.makedirs(save_dir, exist_ok=True)
    ratios = distortion['ratios']
    n_stages = distortion['n_stages']
    dim_types = ['dim', 'exp', 'attn']
    titles = {
        'dim': 'Stage-Dim Main Channel Distortion',
        'exp': 'Expansion (hidden_dim) Distortion',
        'attn': 'Attention Token-Dim Distortion',
    }
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Stage 0/1/2

    for dim_type in dim_types:
        fig, ax = plt.subplots(figsize=(10, 6))

        for stage_idx in range(n_stages):
            curve = distortion[dim_type][stage_idx]
            label = f'Stage {stage_idx}'
            if rho is not None and stage_idx < len(rho):
                label += f' (ρ={rho[stage_idx]:.2f})'
            ax.plot(ratios, curve, 'o-', color=colors[stage_idx],
                    label=label, markersize=8, linewidth=2)

        # ATP 基线参考
        if atp_baseline is not None and dim_type == 'dim':
            for i, val in enumerate(atp_baseline):
                ax.axvline(x=val, color=colors[i], linestyle='--', alpha=0.4,
                           label=f'ATP Stage {i}={val:.3f}')

        # DP 最优解标记
        if dp_result is not None:
            if dim_type == 'dim':
                dims = dp_result['stage_dims']
                for i, r in enumerate(dims):
                    curve = distortion['dim'][i]
                    d_val = _interpolate_distortion(curve, r, ratios)
                    ax.plot(r, d_val, '*', color=colors[i], markersize=15,
                            markeredgecolor='black', markeredgewidth=1.5,
                            label=f'DP* Stage {i}={r:.3f}')
            elif dim_type == 'exp':
                r = dp_result['expansion']
                y_val = sum(_interpolate_distortion(distortion['exp'][s], r, ratios)
                            for s in range(n_stages)) / n_stages
                ax.plot(r, y_val, 'D', color='red', markersize=12,
                        markeredgecolor='black', markeredgewidth=1.5,
                        label=f'DP* exp={r:.3f}')
            elif dim_type == 'attn':
                r = dp_result['attention_token_dim']
                y_val = sum(_interpolate_distortion(distortion['attn'][s], r, ratios)
                            for s in range(n_stages)) / n_stages
                ax.plot(r, y_val, 'D', color='red', markersize=12,
                        markeredgecolor='black', markeredgewidth=1.5,
                        label=f'DP* attn={r:.3f}')

        ax.set_xlabel('Pruning Ratio', fontsize=12)
        ax.set_ylabel('Relative Importance Lost', fontsize=12)
        ax.set_title(titles[dim_type], fontsize=14)
        ax.legend(fontsize=14, loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, max(ratios) + 0.02)

        path = os.path.join(save_dir, f'distortion_{dim_type}.pdf')
        fig.savefig(path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f'  [可视化] {path}')


def plot_distortion_heatmap(distortion, save_dir, correction_applied=False):
    """生成失真矩阵对比柱状图 — 每个 Stage 一张, dim/exp/attn 三柱并排.

    x 轴: 剪枝率 (仅 0.1 步进: 0.10, 0.20, ...)
    y 轴: 相对失真值
    每组三柱: dim / expansion / attention
    """
    os.makedirs(save_dir, exist_ok=True)
    ratios_all = distortion['ratios']
    n_stages = distortion['n_stages']

    # 只取 0.1 步进的 ratio: 0.10, 0.20, ..., 0.90
    step_indices = [i for i, r in enumerate(ratios_all)
                    if abs(round(r * 10) / 10 - r) < 0.001]
    if not step_indices:
        step_indices = list(range(0, len(ratios_all), 2))  # fallback

    ratios_step = [ratios_all[i] for i in step_indices]
    x_labels = [f'{r:.0%}' for r in ratios_step]
    n_groups = len(ratios_step)
    bar_width = 0.25

    dim_colors = {'dim': '#1f77b4', 'exp': '#ff7f0e', 'attn': '#2ca02c'}
    dim_labels = {'dim': 'Dim', 'exp': 'Expansion', 'attn': 'Attention'}

    for stage_idx in range(n_stages):
        fig, ax = plt.subplots(figsize=(14, 6))
        x_pos = np.arange(n_groups)

        for dim_i, dim_type in enumerate(['dim', 'exp', 'attn']):
            curve = distortion[dim_type][stage_idx]
            vals = [curve[i] for i in step_indices]
            offset = (dim_i - 1) * bar_width
            bars = ax.bar(x_pos + offset, vals, bar_width,
                          color=dim_colors[dim_type],
                          edgecolor='white', linewidth=0.5,
                          label=dim_labels[dim_type])
            # 在柱顶标注数值
            for bar, val in zip(bars, vals):
                if val > 0.01:
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.005,
                            f'{val:.2f}', ha='center', va='bottom',
                            fontsize=7, rotation=90)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=10)
        ax.set_xlabel('Pruning Ratio', fontsize=13)
        ax.set_ylabel('Relative Importance Lost', fontsize=13)

        subtitle = ' (OWL corrected)' if correction_applied else ''
        ax.set_title(f'Stage {stage_idx} — Distortion by Dimension{subtitle}',
                     fontsize=15)
        ax.legend(fontsize=24, loc='upper left')
        ax.grid(True, alpha=0.2, axis='y')
        ax.set_ylim(0, max(
            max(distortion[d][stage_idx][i] for d in ['dim', 'exp', 'attn']
                for i in step_indices) * 1.15, 0.1))

        path = os.path.join(save_dir, f'distortion_bars_stage{stage_idx}.pdf')
        fig.savefig(path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f'  [可视化] {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2: OWL 离群值比例修正
# ═══════════════════════════════════════════════════════════════════════════════

def compute_outlier_correction(model, sigma_threshold=3.0):
    """计算每 Stage 的 OWL 离群值修正因子.

    outlier_ratio = mean(|w| > μ + σ_threshold * σ) for all weight tensors in stage
    ρ_i = outlier_ratio_i / mean(outlier_ratio)  (归一化, >1 表示敏感)
    """
    stages = _get_stage_blocks(model)
    outlier_ratios = []

    for stage_blocks in stages:
        ratios = []
        for block in stage_blocks:
            for name, param in block.named_parameters():
                if 'weight' in name and param.dim() >= 2:
                    w = param.detach().float()
                    mu, std = w.mean(), w.std()
                    threshold = mu + sigma_threshold * std
                    ratio = (w.abs() > threshold).float().mean().item()
                    ratios.append(ratio)
        if ratios:
            outlier_ratios.append(np.mean(ratios))
        else:
            outlier_ratios.append(0.0)

    outlier_ratios = np.array(outlier_ratios)
    mean_ratio = outlier_ratios.mean()
    if mean_ratio > 0:
        rho = outlier_ratios / mean_ratio
    else:
        rho = np.ones_like(outlier_ratios)

    rho = np.clip(rho, 0.5, 2.0)  # 限制修正范围
    print(f'[OWL] outlier_ratios={outlier_ratios}, ρ={rho}')
    return rho


def apply_owl_correction(distortion, rho):
    """将 OWL 修正因子应用到失真矩阵. 敏感层 (ρ>1) 的失真被放大, DP 会自动分配更低剪枝率."""
    corrected = copy.deepcopy(distortion)
    n_stages = distortion['n_stages']

    for dim_type in ['dim', 'exp', 'attn']:
        for stage_idx in range(n_stages):
            for k in range(len(corrected[dim_type][stage_idx])):
                corrected[dim_type][stage_idx][k] *= float(rho[stage_idx])

    corrected['rho'] = rho.tolist()
    print(f'[OWL修正] 已应用 ρ={rho.tolist()}')
    return corrected


def _has_embedding_layers(model):
    """检测 IQFormer 是否有 Embedding 下采样层 (Stage 间 dim 不同时存在).

    Returns: True 如果有 Embedding 层 (per-stage dim 可不同)
             False 如果无 Embedding 层 (所有 Stage dim 必须统一)
    """
    for child in model.network:
        if hasattr(child, 'proj'):
            return True  # 有 Embedding 层
    return False


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3: ATP 等差递增基线
# ═══════════════════════════════════════════════════════════════════════════════

def atp_baseline(C_target, n_stages=3, beta_step=0.01, max_val=0.5):
    """ATP 等差递增基线分配 + β 网格搜索.

    分配公式: s_i = C_target - β*(L-1)/2 + β*i  (i = 0..L-1)
    约束: s_0 ≥ 0, s_{L-1} ≤ max_val

    Args:
        C_target: 目标总压缩率 (0~1)
        n_stages: Stage 数量
        beta_step: β 搜索步长
        max_val:  最大剪枝率上限 (默认 0.5)

    Returns:
        baseline: list[float] per-stage dim 剪枝率 (单调递增)
        beta:     float 最优 β
    """
    L = n_stages
    best_beta = 0.0
    best_baseline = None
    best_penalty = float('inf')

    # β 范围: 使 s_0 ≥ 0 且 s_{L-1} ≤ 0.5
    max_beta = min(C_target * 2 / (L - 1), 1.0) if L > 1 else 0.0
    for beta in np.arange(0, max_beta + beta_step, beta_step):
        baseline = []
        for i in range(L):
            s_i = C_target - beta * (L - 1) / 2 + beta * i
            s_i = max(0.0, min(max_val, s_i))  # 裁剪到 [0, max_val]
            baseline.append(round(s_i, 4))

        # 检查单调性
        monotonic = all(baseline[i] <= baseline[i + 1] for i in range(L - 1))

        # 目标: 最小化 avg(s_i) 与 C_target 的偏差 + 单调性惩罚
        avg = np.mean(baseline)
        penalty = abs(avg - C_target) + (0.0 if monotonic else 10.0)

        if penalty < best_penalty:
            best_penalty = penalty
            best_beta = beta
            best_baseline = baseline

    print(f'[ATP] C_target={C_target:.2f}, β*={best_beta:.3f}, '
          f'baseline={best_baseline}')
    return best_baseline, best_beta


# ═══════════════════════════════════════════════════════════════════════════════
# Step 4: 三维动态规划求解
# ═══════════════════════════════════════════════════════════════════════════════

def _interpolate_distortion(curve, ratio, ratios_list):
    """从离散失真曲线中线性插值任意 ratio 的失真值."""
    if ratio <= ratios_list[0]:
        return curve[0]
    if ratio >= ratios_list[-1]:
        return curve[-1]
    for i in range(len(ratios_list) - 1):
        if ratios_list[i] <= ratio <= ratios_list[i + 1]:
            t = (ratio - ratios_list[i]) / (ratios_list[i + 1] - ratios_list[i])
            return curve[i] + t * (curve[i + 1] - curve[i])
    return curve[-1]


def dp_solve_3d(distortion, C_target, monotonic=True,
                 atp_baseline_vals=None, search_radius=0.1,
                 max_dim_prune=0.20, max_exp_prune=0.90, max_attn_prune=0.40,
                 unified_dim=True):
    """三维动态规划求解最优 (dim, expansion, attention) 剪枝率组合.

    约束: ATP 单调递增, 预算上限, 维度假定独立可加

    Args:
        distortion:        compute_distortion_curves() 的输出
        C_target:          目标参数压缩率
        monotonic:         是否强制 dim 单调递增 (unified_dim=True 时忽略)
        atp_baseline_vals: ATP 基线分配 (搜索中心)
        search_radius:     围绕基线的搜索半径
        max_dim_prune:     dim 维度最大剪枝率 (文档值: 0.50)
        max_exp_prune:     expansion 维度最大剪枝率 (默认: 0.90)
        max_attn_prune:    attention 维度最大剪枝率 (文档值: 0.40)
        unified_dim:       True = 无 Embedding 层时所有 Stage dim 必须相同

    Returns:
        dict: {'stage_dims', 'expansion', 'attention_token_dim', 'total_distortion'}
    """
    ratios_list = distortion['ratios']
    n_stages = distortion['n_stages']

    # 候选 ratio 范围
    if atp_baseline_vals is not None:
        dim_center = atp_baseline_vals
    else:
        dim_center = [C_target] * n_stages

    # dim 候选 (ATP 基线附近 ± search_radius)
    dim_lo = max(0.0, min(dim_center) - search_radius)
    dim_hi = min(max_dim_prune, max(dim_center) + search_radius)
    dim_candidates = [r for r in ratios_list if dim_lo <= r <= dim_hi]
    if not dim_candidates:
        # fallback: 选在 [0, max_dim_prune] 内最接近中心的 ratio
        valid = [r for r in ratios_list if r <= max_dim_prune]
        dim_candidates = [min(valid, key=lambda r: abs(r - np.mean(dim_center)))] if valid else [0.0]
    dim_candidates = sorted(dim_candidates)

    exp_lo = max(0.0, C_target - search_radius)
    exp_hi = min(max_exp_prune, C_target + search_radius)
    exp_candidates = [r for r in ratios_list if exp_lo <= r <= exp_hi]
    if not exp_candidates:
        valid = [r for r in ratios_list if r <= max_exp_prune]
        exp_candidates = [min(valid, key=lambda r: abs(r - C_target))] if valid else [0.0]
    exp_candidates = sorted(exp_candidates)

    attn_lo = max(0.0, min(C_target * 0.7, C_target - search_radius))
    attn_hi = min(max_attn_prune, C_target + search_radius)
    attn_candidates = [r for r in ratios_list if attn_lo <= r <= attn_hi]
    if not attn_candidates:
        valid = [r for r in ratios_list if r <= max_attn_prune]
        attn_candidates = [min(valid, key=lambda r: abs(r - C_target * 0.7))] if valid else [0.0]
    attn_candidates = sorted(attn_candidates)

    # --- dim 选择 ---
    if unified_dim:
        # 所有 Stage 共享同一 dim 比例: 选择使总失真最小的单一 ratio
        best_dim_r = None
        best_dim_d = float('inf')
        for r in dim_candidates:
            d = sum(_interpolate_distortion(distortion['dim'][s], r, ratios_list)
                    for s in range(n_stages))
            if d < best_dim_d:
                best_dim_d = d
                best_dim_r = r
        best_dim = [best_dim_r] * n_stages
    else:
        # 各 Stage 独立选择 dim (含单调性约束)
        best_dim = []
        for stage_idx in range(n_stages):
            best_r = None
            best_d = float('inf')
            for r in dim_candidates:
                d = _interpolate_distortion(distortion['dim'][stage_idx], r, ratios_list)
                penalty = 0.0
                if monotonic and stage_idx > 0 and r < best_dim[-1]:
                    penalty = 100.0 * (best_dim[-1] - r)
                if d + penalty < best_d:
                    best_d = d + penalty
                    best_r = r
            best_dim.append(best_r if best_r is not None else dim_center[stage_idx])

    # 对 expansion: 最小化所有 Stage 的总失真 (使用统一剪枝率)
    best_exp = None
    best_exp_d = float('inf')
    for r in exp_candidates:
        d = sum(_interpolate_distortion(distortion['exp'][s], r, ratios_list)
                for s in range(n_stages))
        if d < best_exp_d:
            best_exp_d = d
            best_exp = r

    # 对 attention: 同上
    best_attn = None
    best_attn_d = float('inf')
    for r in attn_candidates:
        d = sum(_interpolate_distortion(distortion['attn'][s], r, ratios_list)
                for s in range(n_stages))
        if d < best_attn_d:
            best_attn_d = d
            best_attn = r

    # 计算 dim 总失真 (unified 使用 best_dim_d, per-stage 使用各 stage 失真之和)
    dim_total_d = best_dim_d if unified_dim else sum(
        _interpolate_distortion(distortion['dim'][s], best_dim[s], ratios_list)
        for s in range(n_stages))
    total_distortion = dim_total_d + best_exp_d + best_attn_d

    result = {
        'stage_dims': best_dim,
        'expansion': best_exp if best_exp is not None else C_target,
        'attention_token_dim': best_attn if best_attn is not None else C_target * 0.7,
        'total_distortion': total_distortion,
    }

    tag = 'unified' if unified_dim else 'per-stage'
    print(f'[DP:{tag}] dims={best_dim}, exp={result["expansion"]:.2f}, '
          f'attn={result["attention_token_dim"]:.2f}, '
          f'distortion={total_distortion:.4f}')
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 参数分布计算 (用于精确压缩率估算)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_param_distribution(model):
    """计算模型中各维度的实际参数占比.

    遍历 IQFormer 的所有剪枝相关参数，按维度分类统计。

    Returns:
        dict: {
            'dim':          float (dim 主通道相关参数占比),
            'expansion':    float (expansion 相关参数占比),
            'attention':    float (attention token_dim 相关参数占比),
            'lstm':         float (LSTM 参数占比),
            'other':        float (不可剪参数占比),
            'total':        int   (总参数量),
        }
    """
    stages = _get_stage_blocks(model)
    total_params = 0
    counts = {'dim': 0, 'expansion': 0, 'attention': 0, 'lstm': 0, 'other': 0}

    for stage_idx, stage_blocks in enumerate(stages):
        for block in stage_blocks:
            for param_name, param in block.named_parameters():
                n = param.numel()
                total_params += n

                if 'dwconv' in param_name and 'local_representation' not in str(block):
                    counts['dim'] += n  # ConvEncoder_IQ 的 dwconv → dim 维度
                elif hasattr(block, 'local_representation') and block == getattr(block, 'local_representation', None):
                    pass  # 已在上面处理
                elif 'pwconv1' in param_name or 'pwconv2' in param_name:
                    counts['expansion'] += n  # expansion convs
                elif 'fc1' in param_name or 'fc2' in param_name:
                    counts['expansion'] += n  # FCN expansion
                elif 'to_query' in param_name or 'to_key' in param_name or \
                     'Proj' in param_name or 'final' in param_name or \
                     'w_g' in param_name:
                    counts['attention'] += n
                elif 'layer_scale' in param_name:
                    counts['dim'] += n  # layer_scale 随 dim 变化
                elif 'dwconv' in param_name:
                    counts['dim'] += n  # LocalRepresentation dwconv → dim
                else:
                    counts['other'] += n
            # 检查 block 内的子模块
            for child_name, child in block.named_children():
                for param_name, param in child.named_parameters():
                    n = param.numel()
                    if any(k in param_name for k in ['pwconv1', 'pwconv2', 'fc1', 'fc2']):
                        if n not in [total_params]:  # 去重
                            counts['expansion'] += n
                    elif any(k in param_name for k in ['to_query', 'to_key', 'Proj', 'final', 'w_g']):
                        counts['attention'] += n
                    elif 'dwconv' in param_name:
                        counts['dim'] += n

    # LSTM 参数
    if hasattr(model, 'patch_LSTM'):
        for p in model.patch_LSTM.parameters():
            n = p.numel()
            counts['lstm'] += n
            total_params += n

    # Stem + Fusion + Head (不可剪)
    for name, p in model.named_parameters():
        if any(k in name for k in ['patch_embedIQ', 'patch_embedSTFT', 'fusion', 'BN', 'norm', 'head']):
            if name.split('.')[0] in ['patch_embedIQ', 'patch_embedSTFT', 'fusion'] or \
               name.startswith('BN') or name.startswith('norm') or name.startswith('head'):
                counts['other'] += p.numel()
                total_params += p.numel() if not any(bl in name for bl in ['0', '1', '2']) else 0

    # 重新精确统计: 遍历所有参数
    dim_params = 0; exp_params = 0; attn_params = 0; lstm_params = 0; fixed_params = 0
    for name, p in model.named_parameters():
        n = p.numel()
        # LSTM
        if 'patch_LSTM' in name:
            lstm_params += n
        # Attention (EfficientAdditiveAttnetion)
        elif any(k in name for k in ['to_query', 'to_key', 'w_g', 'Proj', 'attn.final']):
            attn_params += n
        # FCN expansion layers
        elif any(k in name for k in ['linear.fc1', 'linear.fc2']):
            exp_params += n
        # ConvEncoder expansion (pwconv1/pwconv2)
        elif any(k in name for k in ['pwconv1', 'pwconv2']):
            exp_params += n
        # dwconv (dim 相关)
        elif 'dwconv' in name:
            dim_params += n
        # layer_scale (dim 相关)
        elif 'layer_scale' in name:
            dim_params += n
        # Embedding 投影层 (dim 相关)
        elif 'proj' in name:
            dim_params += n
        # Other (stem, fusion convs, bn, classifier head)
        else:
            fixed_params += n

    total = dim_params + exp_params + attn_params + lstm_params + fixed_params
    result = {
        'dim': dim_params / total if total > 0 else 0,
        'expansion': exp_params / total if total > 0 else 0,
        'attention': attn_params / total if total > 0 else 0,
        'lstm': lstm_params / total if total > 0 else 0,
        'fixed': fixed_params / total if total > 0 else 0,
        'total': total,
    }
    print(f'[参数分布] dim={result["dim"]:.1%} exp={result["expansion"]:.1%} '
          f'attn={result["attention"]:.1%} lstm={result["lstm"]:.1%} '
          f'fixed={result["fixed"]:.1%} (total={total:,})')
    return result


def estimate_actual_compression(dp_result, param_dist):
    """基于实际参数分布和 DP 结果, 估算真实压缩率.

    压缩率 = dim_ratio × pct_dim + exp_ratio × pct_exp + attn_ratio × pct_attn
    dim 取 stage_dims 均值.
    """
    dim_ratio = np.mean(dp_result['stage_dims'])
    exp_ratio = dp_result['expansion']
    attn_ratio = dp_result['attention_token_dim']

    compression = (dim_ratio * param_dist['dim'] +
                   exp_ratio * param_dist['expansion'] +
                   attn_ratio * param_dist['attention'])
    return compression


def check_feasibility(C_target, param_dist,
                       max_dim=0.20, max_exp=0.90, max_attn=0.40):
    """检查目标压缩率在维度约束下是否可达.

    Returns:
        (feasible: bool, max_possible: float, message: str)
    """
    max_possible = (max_dim * param_dist['dim'] +
                    max_exp * param_dist['expansion'] +
                    max_attn * param_dist['attention'])
    feasible = C_target <= max_possible

    msg = (f'目标压缩率 {C_target:.1%}, 最大可达 {max_possible:.1%} '
           f'(dim≤{max_dim:.0%} exp≤{max_exp:.0%} attn≤{max_attn:.0%})')
    if feasible:
        msg += ' → 可行'
    else:
        msg += (f' → 不可行! 需放宽 max 约束或结合量化/蒸馏')
    return feasible, max_possible, msg


# ═══════════════════════════════════════════════════════════════════════════════
# Step 5: 生成 HierarchicalPruneConfig
# ═══════════════════════════════════════════════════════════════════════════════

def build_config(dp_result, model=None):
    """将 DP 求解结果转换为 HierarchicalPruneConfig.

    Args:
        dp_result: dp_solve_3d() 的输出
        model:     可选, IQFormer 模型 (用于检查是否有 Embedding 层)

    Returns:
        HierarchicalPruneConfig
    """
    stage_dims = dp_result['stage_dims']
    expansion = dp_result['expansion']
    attention = dp_result['attention_token_dim']

    # BiLSTM 偶数约束: Stage 0 剪枝后 dim 必须为偶数
    if model is not None:
        # 获取 Stage 0 原始 dim
        stages = _get_stage_blocks(model)
        if stages:
            first_block = stages[0][0]
            if hasattr(first_block, 'dwconv'):
                original_dim = first_block.dwconv.weight.shape[0]
            elif hasattr(first_block, 'local_representation'):
                original_dim = first_block.local_representation.dwconv.weight.shape[0]
            else:
                original_dim = 64  # 默认

            new_dim_0 = int(original_dim * (1 - stage_dims[0]))
            if new_dim_0 % 2 != 0:
                # 调整 Stage 0 剪枝率使 dim 为偶数
                adjusted_new_dim = new_dim_0 + 1 if new_dim_0 % 2 != 0 else new_dim_0
                adjusted_ratio = 1 - adjusted_new_dim / original_dim
                print(f'[偶数约束] Stage 0 dim {original_dim}→{new_dim_0} => '
                      f'调整为 {adjusted_new_dim} (ratio {stage_dims[0]:.3f}→{adjusted_ratio:.3f})')
                stage_dims[0] = round(adjusted_ratio, 4)

    config = HierarchicalPruneConfig(
        stage_dims=stage_dims,
        expansion=expansion,
        attention_token_dim=attention,
        lstm_hidden=0.0,  # LSTM 不剪 (高风险)
    )

    print(f'[Config] {config}')
    return config


# ═══════════════════════════════════════════════════════════════════════════════
# 顶层 API
# ═══════════════════════════════════════════════════════════════════════════════

def alpha_prune(weight_path, dataset_name, data_path,
                C_target=0.5, calib_size=512, device='cpu',
                monotonic=True, search_radius=0.1,
                plot_dir=None, verbose=True):
    """ALPHA-Prune 主流程: 输入模型 + 数据 → 输出 HierarchicalPruneConfig.

    Args:
        weight_path:   IQFormer 权重 .pt 路径
        dataset_name:  '2016.10a' | '2016.10b' | '2019'
        plot_dir:      可视化输出目录 (None=不输出图表)
        data_path:     数据集 pickle 路径
        C_target:      目标参数压缩率 (0~1)
        calib_size:    校准集样本数
        device:        'cpu' | 'cuda'
        monotonic:     是否强制 dim 单调递增 (ATP 约束)
        search_radius: DP 搜索半径

    Returns:
        (config, info_dict)
        config: HierarchicalPruneConfig
        info:   包含失真矩阵、ρ、ATP baseline、DP 结果的完整信息
    """
    t0 = time.time()

    # Step 0: 加载模型 + 校准集
    print(f'\n{"="*60}')
    print(f'  ALPHA-Prune: C_target={C_target:.0%}')
    print(f'{"="*60}')

    print(f'\n[Step 0] 加载模型: {weight_path}')
    model, n_params, is_pruned = load_model_smart(dataset_name, weight_path, device)
    model.eval()
    print(f'  参数量: {n_params:,}')

    # 计算实际参数分布
    param_dist = compute_param_distribution(model)

    # 可行性检查
    feasible, max_possible, feas_msg = check_feasibility(C_target, param_dist)
    print(f'\n[可行性] {feas_msg}')
    if not feasible:
        print(f'[建议] 降低 --target 到 ≤{max_possible:.1%}, 或结合 INT8 量化/知识蒸馏')
        raise ValueError(f'目标压缩率 {C_target:.1%} 不可达 (最大 {max_possible:.1%})')

    print(f'\n[Step 0] 构建校准集 (target={calib_size} samples)')
    calib = build_calibration_set(data_path, dataset_name, n_samples=calib_size)

    # Step 1: 失真曲线
    print(f'\n[Step 1] 评估失真-剪枝率曲线')
    distortion_raw = compute_distortion_curves(model, calib)

    if plot_dir:
        plot_distortion_curves(distortion_raw,
                                os.path.join(plot_dir, 'step1_raw'),
                                rho=None)
        plot_distortion_heatmap(distortion_raw,
                                 os.path.join(plot_dir, 'step1_raw'))

    # Step 2: OWL 修正
    print(f'\n[Step 2] OWL 离群值修正')
    rho = compute_outlier_correction(model)
    distortion = apply_owl_correction(distortion_raw, rho)

    if plot_dir:
        plot_distortion_curves(distortion,
                                os.path.join(plot_dir, 'step2_owl'),
                                rho=distortion.get('rho', None))
        plot_distortion_heatmap(distortion,
                                 os.path.join(plot_dir, 'step2_owl'),
                                 correction_applied=True)

    # Step 3: ATP 基线
    print(f'\n[Step 3] ATP 等差基线')
    # ATP baseline 目标应限制在可行范围内
    safe_target = min(C_target, max_possible * 0.95)
    # ATP baseline 为 dim 分配使用, max_val 对应 dim 维度上限
    baseline, beta = atp_baseline(safe_target, max_val=0.20)

    # 检测是否有 Embedding 层 (决定 dim 是否需要统一)
    has_embed = _has_embedding_layers(model)
    unified_dim = not has_embed  # 无 Embedding 时 dim 必须统一
    if unified_dim:
        print(f'\n[约束] 无 Embedding 层 → 所有 Stage dim 统一')
    else:
        print(f'\n[约束] 有 Embedding 层 → per-Stage dim 可不同')

    # Step 4: DP 求解
    print(f'\n[Step 4] 三维 DP 求解')
    dp_result = dp_solve_3d(
        distortion, safe_target,
        monotonic=monotonic and not unified_dim,  # unified时单调性自动满足
        atp_baseline_vals=baseline,
        search_radius=search_radius,
        unified_dim=unified_dim,
    )

    if plot_dir:
        # 最终曲线: OWL 修正后的失真 + ATP 基线 + DP 最优解
        plot_distortion_curves(distortion,
                                os.path.join(plot_dir, 'step4_dp_result'),
                                rho=distortion.get('rho', None),
                                atp_baseline=baseline,
                                dp_result=dp_result)
        # 失真正式矩阵热力图 (最终版)
        plot_distortion_heatmap(distortion,
                                 os.path.join(plot_dir, 'final'),
                                 correction_applied=True)

    # Step 5: 生成配置
    print(f'\n[Step 5] 生成 HierarchicalPruneConfig')
    config = build_config(dp_result, model)

    # Step 5b: 执行剪枝获取真实压缩率 (公式估算不可靠, dim 剪枝有级联效应)
    print(f'\n[验证] 执行 hierarchical_prune() 获取真实压缩率...')
    pruned_model, prune_info = hierarchical_prune(model, config)
    actual_params = sum(p.numel() for p in pruned_model.parameters())
    actual_comp = 1.0 - actual_params / n_params
    dp_result['estimated_compression'] = actual_comp
    print(f'  剪枝前: {n_params:,} → 剪枝后: {actual_params:,}')
    print(f'  真实压缩率: {actual_comp:.2%}')
    del pruned_model  # 释放内存

    elapsed = time.time() - t0
    print(f'\n[完成] 耗时 {elapsed:.0f}s')

    info = {
        'param_distribution': param_dist,
        'feasibility': {'target': C_target, 'max_possible': max_possible, 'feasible': feasible},
        'distortion': {k: v for k, v in distortion.items()
                       if k not in ['dim', 'exp', 'attn']},
        'distortion_dim': distortion['dim'],
        'distortion_exp': distortion['exp'],
        'distortion_attn': distortion['attn'],
        'ratios': distortion['ratios'],
        'rho': rho.tolist() if 'rho' in distortion else distortion.get('rho', []),
        'atp_baseline': baseline,
        'atp_beta': beta,
        'dp_result': dp_result,
        'config': {
            'stage_dims': config.stage_dims,
            'expansion': config.expansion if hasattr(config, 'expansion') else None,
            'attention_token_dim': config.attention_token_dim if hasattr(config, 'attention_token_dim') else None,
            'lstm_hidden': config.lstm_hidden if hasattr(config, 'lstm_hidden') else 0.0,
        },
        'elapsed_sec': elapsed,
        'n_params': n_params,
    }

    return config, info


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        'ALPHA-Prune — 自适应层级异构剪枝参数生成器',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python utils/alpha_prune.py --weight weight.pt --target 0.5
  python utils/alpha_prune.py --weight weight.pt --target 0.6 --calib_size 1024 --output config.json
        """
    )
    parser.add_argument('--weight', type=str, required=True,
                        help='IQFormer 权重 .pt 路径')
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b', '2019'],
                        help='数据集标识')
    parser.add_argument('--data', type=str, default=None,
                        help='数据集 pickle 路径 (默认: dataset/RML2016.10a_dict.pkl)')
    parser.add_argument('--target', type=float, default=0.5,
                        help='目标参数压缩率 (default: 0.5)')
    parser.add_argument('--calib-size', type=int, default=512,
                        help='校准集样本数 (default: 512)')
    parser.add_argument('--search-radius', type=float, default=0.1,
                        help='DP 搜索半径 (default: 0.1)')
    parser.add_argument('--no-monotonic', action='store_true',
                        help='取消 ATP 单调递增约束')
    parser.add_argument('--device', type=str, default='cpu',
                        help='计算设备 (default: cpu)')
    parser.add_argument('--plot-dir', type=str, default=None,
                        help='可视化输出目录 (生成 distortion curves + heatmap)')
    parser.add_argument('--output', type=str, default=None,
                        help='保存结果 JSON 路径 (可选)')
    parser.add_argument('--run-prune', action='store_true',
                        help='生成配置后立即执行剪枝 (需 GPU 内存)')
    parser.add_argument('--prune-save-dir', type=str, default=None,
                        help='剪枝后权重保存目录')
    args = parser.parse_args()

    # 默认数据路径
    if args.data is None:
        data_map = {
            '2016.10a': 'dataset/RML2016.10a_dict.pkl',
            '2016.10b': 'dataset/RML2016.10b.dat',
            '2019': 'dataset/HisarMod2019train.h5',
        }
        args.data = data_map[args.dataset]

    if not os.path.exists(args.weight):
        print(f'[ERROR] 权重文件不存在: {args.weight}')
        sys.exit(1)
    if not os.path.exists(args.data):
        print(f'[ERROR] 数据文件不存在: {args.data}')
        sys.exit(1)

    config, info = alpha_prune(
        weight_path=args.weight,
        dataset_name=args.dataset,
        data_path=args.data,
        C_target=args.target,
        calib_size=args.calib_size,
        device=args.device,
        monotonic=not args.no_monotonic,
        search_radius=args.search_radius,
        plot_dir=args.plot_dir,
    )

    # 输出结果
    print(f'\n{"="*60}')
    print(f'  最终剪枝参数')
    print(f'{"="*60}')
    print(f'  stage_dims:          {config.stage_dims}')
    print(f'  expansion:           {config.expansion}')
    print(f'  attention_token_dim: {config.attention_token_dim}')
    print(f'  lstm_hidden:         0.0 (不剪)')
    print(f'  估算压缩率:          {info["dp_result"]["estimated_compression"]:.2%}')
    print(f'  总耗时:              {info["elapsed_sec"]:.0f}s')

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(info['config'], f, indent=2)
        print(f'  配置已保存: {args.output}')

    # 可选: 立即执行剪枝
    if args.run_prune:
        print(f'\n[执行剪枝] 调用 hierarchical_prune() ...')
        model, n_params, _ = load_model_smart(
            args.dataset, args.weight, args.device)
        model.eval()
        pruned, prune_info = hierarchical_prune(model, config)
        n_after = sum(p.numel() for p in pruned.parameters())
        actual_comp = 1 - n_after / n_params
        print(f'  剪枝前参数: {n_params:,}')
        print(f'  剪枝后参数: {n_after:,}')
        print(f'  实际压缩率: {actual_comp:.2%}')

        if args.prune_save_dir:
            os.makedirs(args.prune_save_dir, exist_ok=True)
            save_path = os.path.join(args.prune_save_dir,
                                     f'weight_alpha_pruned_{args.target:.2f}.pt')
            torch.save(pruned.state_dict(), save_path)
            print(f'  权重已保存: {save_path}')


if __name__ == '__main__':
    main()
