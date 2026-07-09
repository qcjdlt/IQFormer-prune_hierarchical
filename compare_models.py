"""
通用模型对比脚本 — 在相同测试集上对比 2~N 个 IQFormer 模型的 per-SNR 精度.

自动适配剪枝后通道数变化的模型权重: 先检测 state_dict 中 Conv1d 的 shape,
再动态替换模型中对应 layer, 然后加载权重。

用法:
    # 对比 2 个模型 (原用法兼容)
    python compare_models.py \
        --models save_models/.../weight.pt save_models/.../weight_pruned_s_0.30.pt \
        --labels "Original" "Pruned_30%" \
        --dataset 2016.10a

    # 对比 N 个模型 (多剪枝率, 结构化剪枝)
    python compare_models.py \
        --models save_models/.../weight_pruned_s_0.15.pt \
                 save_models/.../weight_pruned_s_0.30.pt \
                 save_models/.../weight_pruned_s_0.45.pt \
        --labels "Pruned 15%" "Pruned 30%" "Pruned 45%" \
        --dataset 2016.10a

    # 不指定 labels 时自动从文件名推断
    python compare_models.py \
        --models weight.pt weight_pruned_u_0.30.pt \
        --dataset 2016.10b

    # 指定输出目录 (默认自动生成 compare_results/<dataset>_<timestamp>/)
    python compare_models.py \
        --models a.pt b.pt c.pt \
        --dataset 2019 \
        --output my_comparison

输出:
    - 终端:  per-SNR 精度对比表格 + 参数量对比
    - <output_dir>/comparison_table.csv   — per-SNR 原始数据 (N列)
    - <output_dir>/comparison_curve.pdf   — SNR-Acc 对比曲线 (N条)
"""

import os
import sys
import pickle
import argparse
from datetime import datetime

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')  # 无头服务器后端，必须在 import pyplot 之前
import matplotlib.pyplot as plt
import pandas as pd

from model.IQFormer import IQFormer
from dataset.dataset import RMLtest
from utils.traintest import test_epoch
from utils.model_loader import load_model_robust

# ═══════════════════════════════════════════════════════════════════════════════
# IQFormer 学生模型预设 (与 distill.py 保持一致)
# ═══════════════════════════════════════════════════════════════════════════════
IQFORMER_STUDENT_CONFIGS = {
    'tiny':    {'embed_dims': [32, 32, 32], 'model_layers': [1, 1, 1], 'mlp_ratios': 2, 'drop_path_rate': 0.},
    'small':   {'embed_dims': [48, 48, 48], 'model_layers': [1, 2, 1], 'mlp_ratios': 3, 'drop_path_rate': 0.},
    'medium':  {'embed_dims': [64, 64, 64], 'model_layers': [2, 2, 1], 'mlp_ratios': 3, 'drop_path_rate': 0.},
}


def _detect_model_variant(weight_path):
    """从权重路径自动检测 IQFormer 变体 (标准/tiny/small/medium).
    返回 config dict 或 None (标准模型).
    """
    import re
    path_lower = weight_path.lower()
    for variant in ['tiny', 'small', 'medium']:
        if f'iqformer_{variant}' in path_lower:
            return IQFORMER_STUDENT_CONFIGS[variant]
    return None


def _build_iqformer_variant(config, num_classes):
    """构造 IQFormer 变体 (tiny/small/medium)."""
    return IQFormer(
        layers=config['model_layers'],
        embed_dims=config['embed_dims'],
        mlp_ratios=config['mlp_ratios'],
        act_layer=nn.GELU,
        num_classes=num_classes,
        down_patch_size=3, down_stride=2, down_pad=1,
        drop_rate=0.2,
        drop_path_rate=config.get('drop_path_rate', 0.),
        use_layer_scale=False,
        layer_scale_init_value=1e-5,
        fork_feat=False,
        vit_num=1,
    )


def _load_model_smart(dataset_name, weight_path, device):
    """智能加载 IQFormer 模型: 自动检测标准/剪枝/变体(tiny/small/medium).
    返回 (model, n_params, is_pruned).
    """
    variant_cfg = _detect_model_variant(weight_path)
    if variant_cfg is None:
        # 标准或剪枝模型 → load_model_robust (自动适配Conv1d通道)
        return load_model_robust(dataset_name, weight_path, device)

    # 变体模型 (tiny/small/medium) → 直接构建正确架构 + 加载权重
    num_classes = {
        '2016.10a': 11, '2016.10b': 10, '2019': 26
    }[dataset_name]

    model = _build_iqformer_variant(variant_cfg, num_classes)
    state_dict = torch.load(weight_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  [自动检测] IQFormer 变体 (dims={variant_cfg["embed_dims"]}, layers={variant_cfg["model_layers"]})')
    return model, n_params, False


# ═══════════════════════════════════════════════════════════════════════════════
# 数据集元信息
# ═══════════════════════════════════════════════════════════════════════════════

DATASET_CONFIG = {
    '2016.10a': {
        'file': 'RML2016.10a_dict.pkl',
        'classes': ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                    'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM'],
        'model_layers': [2, 3, 2],
        'model_drop_path': 0.,
        'default_min_snr': -20,
        'default_max_snr': 18,
        'fmt': 'pkl',
    },
    '2016.10b': {
        'file': 'RML2016.10b.dat',
        'classes': ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                    'QPSK', 'AM-DSB', 'WBFM'],
        'model_layers': [2, 3, 2],
        'model_drop_path': 0.,
        'default_min_snr': -20,
        'default_max_snr': 18,
        'fmt': 'pkl',
    },
    '2019': {
        'file_train': 'HisarMod2019train.h5',
        'file_test': 'HisarMod2019test.h5',
        'classes': ['BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', '64PSK', '4QAM',
                    '8QAM', '16QAM', '32QAM', '64QAM', '128QAM', '256QAM',
                    '2FSK', '4FSK', '8FSK', '16FSK', '4PAM', '8PAM', '16PAM',
                    'AM-DSB', 'AM-DSB-SC', 'AM-USB', 'AM-LSB', 'FM', 'PM'],
        'model_layers': [3, 3, 3],
        'model_drop_path': 0.2,
        'default_min_snr': -20,
        'default_max_snr': 18,
        'fmt': 'h5',
    },
}

# 多曲线配色表
CURVE_COLORS = [
    '#2c7bb6', '#d7191c', '#2ca02c', '#ff7f0e', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
]
LINE_STYLES = ['o-', 's--', '^-.', 'd:', 'v-', '<--', '>-.', 'p:', '*-', 'h--']


# ═══════════════════════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════════════════════

def load_test_data_pkl(database_path, cfg, min_snr, max_snr, test_size, seed):
    """加载 RML2016.10a / 2016.10b 测试集 (与 main.py 逻辑一致)."""
    data_path = os.path.join(database_path, cfg['file'])
    if not os.path.exists(data_path):
        sys.exit(f'数据集文件不存在: {data_path}')

    with open(data_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    classes = cfg['classes']
    test_samples, test_labels, test_snrs = [], [], []

    for (label, snr), samples in data.items():
        if snr < min_snr or snr > max_snr or label not in classes:
            continue
        lbl_arr = np.full(len(samples), classes.index(label))
        snr_arr = np.full(len(samples), snr)
        _, x, _, y, _, snr_te = train_test_split(
            samples, lbl_arr, snr_arr,
            test_size=test_size, random_state=seed, stratify=lbl_arr
        )
        test_samples.extend(x)
        test_labels.extend(y)
        test_snrs.extend(snr_te)

    dataset = RMLtest(
        np.array(test_samples), np.array(test_labels), np.array(test_snrs))
    return dataset


def load_test_data_h5(database_path, cfg, min_snr, max_snr, test_size, seed):
    """加载 HisarMod2019.1 测试集 (与 main.py 逻辑一致)."""
    test_path = os.path.join(database_path, cfg['file_test'])
    if not os.path.exists(test_path):
        sys.exit(f'数据集文件不存在: {test_path}')

    with h5py.File(test_path) as h5file:
        test = h5file['samples'][:]
        test_label = h5file['labels'][:]
        snr_te = h5file['snr'][:]
        h5file.close()
    snr_idx = np.where((snr_te >= min_snr) & (snr_te <= max_snr))[0]
    test = test[snr_idx]
    test_label = test_label[snr_idx]
    snr_te = snr_te[snr_idx]

    dataset = RMLtest(test, test_label, snr_te)
    return dataset


def load_test_data(database_path, dataset_name, min_snr, max_snr,
                   test_size=0.2, seed=233):
    """统一入口: 按数据集名称加载测试集."""
    cfg = DATASET_CONFIG[dataset_name]
    if cfg['fmt'] == 'h5':
        return load_test_data_h5(database_path, cfg, min_snr, max_snr,
                                 test_size, seed)
    else:
        return load_test_data_pkl(database_path, cfg, min_snr, max_snr,
                                  test_size, seed)


# ═══════════════════════════════════════════════════════════════════════════════
# 精度计算
# ═══════════════════════════════════════════════════════════════════════════════

def _snr_to_int(val):
    """将各种可能的 SNR 值类型统一转为 int (兼容 PyTorch tensor / numpy / list / 纯数值)."""
    if isinstance(val, torch.Tensor):
        return int(val.item())
    if isinstance(val, np.ndarray):
        return int(val.item() if val.ndim == 0 else val[0])
    if hasattr(val, '__iter__') and not isinstance(val, (str, bytes)):
        return int(val[0])
    return int(val)


def compute_per_snr_accuracy(y_true_list, y_pred_list, snr_list, snr_bins):
    """与 main.py 完全一致的 per-SNR 准确率计算."""
    pred = torch.stack(y_pred_list).cpu().data.numpy().argmax(1).tolist()
    true = torch.stack(y_true_list).cpu().data.numpy().tolist()
    snr_vals = [_snr_to_int(i) for i in snr_list]

    snr_total = {k: 0 for k in snr_bins}
    snr_correct = {k: 0 for k in snr_bins}

    for i in range(len(pred)):
        s = snr_vals[i]
        if pred[i] == true[i]:
            snr_correct[s] += 1
            snr_total[s] += 1
        else:
            snr_total[s] += 1

    result = {}
    total_correct = 0
    total_all = 0
    for k in snr_bins:
        total_all += snr_total[k]
        total_correct += snr_correct[k]
        result[k] = snr_correct[k] / snr_total[k] if snr_total[k] > 0 else 0.0
    result['Avg'] = total_correct / total_all if total_all > 0 else 0.0
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 可视化
# ═══════════════════════════════════════════════════════════════════════════════

def plot_comparison(all_acc, labels, snr_bins, save_path):
    """画 N 条 SNR-Acc 对比曲线."""
    snr_labels = [str(s) for s in snr_bins]

    _, ax = plt.subplots(figsize=(14, 7))
    x = range(len(snr_bins))

    for i, (acc, label) in enumerate(zip(all_acc, labels)):
        vals = [acc[s] for s in snr_bins]
        color = CURVE_COLORS[i % len(CURVE_COLORS)]
        style = LINE_STYLES[i % len(LINE_STYLES)]
        ax.plot(x, vals, style, color=color, linewidth=2, markersize=5,
                label=f'{label} (Avg={acc["Avg"]:.4f})')
        # 淡色平均线
        ax.axhline(y=acc['Avg'], color=color, linestyle=':', alpha=0.3, linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(snr_labels, fontsize=9)
    ax.set_xlabel('SNR (dB)', fontsize=16)
    ax.set_ylabel('Accuracy', fontsize=16)
    ax.set_title(f'Model Comparison ({len(labels)} models)', fontsize=17)
    ax.legend(fontsize=16, loc='lower right')
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'曲线图已保存: {save_path}')


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='IQFormer 通用模型对比 — 在相同测试集上对比 2~N 个模型')
    parser.add_argument('--models', type=str, nargs='+', required=True,
                        help='模型权重路径列表 (.pt), 空格分隔, 至少2个')
    parser.add_argument('--labels', type=str, nargs='*', default=None,
                        help='模型显示标签列表 (与 --models 一一对应, 默认取文件名)')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['2016.10a', '2016.10b', '2019'],
                        help='数据集选择')
    parser.add_argument('--database_path', type=str, default='./dataset',
                        help='数据集目录 (默认 ./dataset)')
    parser.add_argument('--min_snr', type=int, default=None,
                        help='最小SNR (dB), 默认按数据集自动选择)')
    parser.add_argument('--max_snr', type=int, default=None,
                        help='最大SNR (dB), 默认按数据集自动选择)')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='测试集比例 (仅2016.10a/b, 默认0.2)')
    parser.add_argument('--batch_size', type=int, default=400,
                        help='测试批次大小 (默认400)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出目录 (默认 compare_results/<dataset>_<时间戳>/)')
    parser.add_argument('--device', type=str,
                        default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    # ── 参数校验 ──────────────────────────────────────────────────
    if len(args.models) < 2:
        sys.exit('错误: --models 至少需要2个模型路径')

    for p in args.models:
        if not os.path.exists(p):
            sys.exit(f'权重文件不存在: {p}')

    # 处理 labels
    if args.labels and len(args.labels) > 0:
        if len(args.labels) != len(args.models):
            sys.exit(f'错误: --labels 数量 ({len(args.labels)}) 与 --models 数量 ({len(args.models)}) 不匹配')
        labels = args.labels
    else:
        labels = [os.path.splitext(os.path.basename(p))[0] for p in args.models]

    cfg = DATASET_CONFIG[args.dataset]
    min_snr = args.min_snr if args.min_snr is not None else cfg['default_min_snr']
    max_snr = args.max_snr if args.max_snr is not None else cfg['default_max_snr']
    snr_bins = list(range(min_snr, max_snr + 1, 2))

    if args.output is None:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.output = os.path.join('compare_results',
                                   f'{args.dataset}_{ts}')
    os.makedirs(args.output, exist_ok=True)

    # ── 打印运行信息 ──────────────────────────────────────────────
    print(f'设备:       {args.device}')
    print(f'数据集:     {args.dataset} ({len(cfg["classes"])} 类), '
          f'SNR [{min_snr}, {max_snr}]')
    print(f'模型数量:   {len(args.models)}')
    for i, (mp, lb) in enumerate(zip(args.models, labels)):
        print(f'  [{i}] {mp}  ->  "{lb}"')
    print(f'输出目录:   {args.output}')

    # ── 1. 加载测试数据 ──────────────────────────────────────────
    print('\n[1/3] 加载测试数据...')
    test_dataset = load_test_data(args.database_path, args.dataset,
                                  min_snr, max_snr, args.test_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, drop_last=False)
    print(f'  测试样本数: {len(test_dataset)}')

    # ── 2. 依次测试所有模型 ──────────────────────────────────────
    print(f'\n[2/3] 测试 {len(args.models)} 个模型...')
    all_acc = []
    all_params = []
    all_is_pruned = []

    for idx, (model_path, label) in enumerate(zip(args.models, labels)):
        print(f'\n  [{idx+1}/{len(args.models)}] {label} ...')
        model, n_params, is_pruned = _load_model_smart(
            args.dataset, model_path, args.device)
        model.eval()

        y_true, y_pred, y_snr = test_epoch(0, test_loader, model, args.device)
        acc = compute_per_snr_accuracy(y_true, y_pred, y_snr, snr_bins)
        all_acc.append(acc)
        all_params.append(n_params)
        all_is_pruned.append(is_pruned)

        pruned_tag = ' [剪枝]' if is_pruned else ''
        print(f'    Avg Accuracy: {acc["Avg"]:.4f}  |  参数量: {n_params:,}{pruned_tag}')

    # ── 3. 输出对比表格 ──────────────────────────────────────────
    # 表头
    col_width = 22
    header = f'  {"SNR":>6s}  '
    for lb in labels:
        header += f'|  {lb:>{col_width}s}  '
    print(f'\n{"="* (8 + (col_width+4) * len(labels))}')
    print(header)
    print(f'{"="* (8 + (col_width+4) * len(labels))}')

    for snr in snr_bins:
        row = f'  {snr:>4d} dB  '
        for acc in all_acc:
            row += f'|  {acc[snr]:>{col_width}.6f}  '
        print(row)

    avg_row = f'  {"Avg":>6s}  '
    for acc in all_acc:
        avg_row += f'|  {acc["Avg"]:>{col_width}.6f}  '
    print(f'  {"─"* (6 + (col_width+4) * len(labels))}')
    print(avg_row)
    print(f'{"="* (8 + (col_width+4) * len(labels))}')

    # ── 参数量对比 ────────────────────────────────────────────────
    print(f'\n参数量对比:')
    for lb, p, pruned in zip(labels, all_params, all_is_pruned):
        tag = ' [剪枝]' if pruned else ''
        print(f'  {lb:30s}: {p:>12,}{tag}')
    if len(all_params) >= 2:
        ref = all_params[0]
        print(f'  {"─"*45}')
        for lb, p in zip(labels[1:], all_params[1:]):
            diff = p - ref
            pct = diff / ref * 100
            print(f'  {lb:30s}: {p:>12,}  (vs {labels[0]}: {diff:+,} / {pct:+.1f}%)')

    # ── 保存 CSV ─────────────────────────────────────────────────
    rows = []
    for snr in snr_bins:
        row_data = {'SNR': snr}
        for lb, acc in zip(labels, all_acc):
            row_data[lb] = acc[snr]
        rows.append(row_data)
    # Avg行
    avg_data = {'SNR': 'Avg'}
    for lb, acc in zip(labels, all_acc):
        avg_data[lb] = acc['Avg']
    rows.append(avg_data)

    csv_path = os.path.join(args.output, 'comparison_table.csv')
    pd.DataFrame(rows).to_csv(csv_path, index=False, float_format='%.6f')
    print(f'\n对比数据已保存: {csv_path}')

    # ── 保存参数信息 ─────────────────────────────────────────────
    info_path = os.path.join(args.output, 'comparison_info.txt')
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write(f'数据集:     {args.dataset}\n')
        f.write(f'SNR范围:    [{min_snr}, {max_snr}]\n')
        f.write(f'测试样本:   {len(test_dataset)}\n')
        f.write(f'模型数量:   {len(args.models)}\n\n')
        for i, (mp, lb, acc, p, pruned) in enumerate(
            zip(args.models, labels, all_acc, all_params, all_is_pruned)):
            tag = ' [剪枝]' if pruned else ''
            f.write(f'模型[{i}]:  {mp}  ({lb})\n')
            f.write(f'  参数量:   {p:,}{tag}\n')
            f.write(f'  Avg Acc:  {acc["Avg"]:.6f}\n\n')
    print(f'运行信息已保存: {info_path}')

    # ── 画曲线图 ────────────────────────────────────────────────
    pdf_path = os.path.join(args.output, 'comparison_curve.pdf')
    plot_comparison(all_acc, labels, snr_bins, pdf_path)

    print(f'\n全部输出已保存至: {args.output}/')


if __name__ == '__main__':
    main()
