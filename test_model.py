"""
独立模型测试脚本 — 加载已有 IQFormer 权重，在测试集上评估 per-SNR 精度.

用法:
    # 测试原始权重
    python test_model.py --weight save_models/model_2016.10a_60_256_0.001_IQFormer/weight.pt --dataset 2016.10a

    # 测试剪枝后权重
    python test_model.py --weight save_models/.../weight_pruned_s_0.30.pt --dataset 2016.10a

    # 测试蒸馏后 tiny 模型 (自动检测变体架构)
    python test_model.py --weight save_models/...IQFormer_tiny_KD_pruned_s_0.90/weight.pt --dataset 2016.10a

    # 跳过可视化 (服务器无头模式)
    python test_model.py --weight .../weight.pt --dataset 2016.10a --skip_plot

    # 指定 batch_size 和计算设备
    python test_model.py --weight .../weight.pt --dataset 2016.10b --batch_size 256 --device cuda:1

与 main.py 的关系:
  - main.py 负责训练/剪枝/ONNX导出 → 附带测试
  - test_model.py 独立测试已有权重 → 不依赖训练参数, 不加载冗余数据

输出:
  - test_results/<dir_name>/<weight_basename>/Test_ACC.csv     ← per-SNR 精度
  - test_results/<dir_name>/<weight_basename>/Test_mod_SNR.csv ← per-class per-SNR
  - test_results/<dir_name>/<weight_basename>/*.pdf            ← 混淆矩阵 + t-SNE
"""

import argparse
import os
import pickle
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from model.IQFormer import IQFormer
from dataset.dataset import RMLtest
from utils.traintest import test_epoch
from utils.model_loader import load_model_robust, load_model_smart

# ═══════════════════════════════════════════════════════════════════════════════
# 配置区 (与 main.py / compare_models.py / distill.py 保持一致)
# ═══════════════════════════════════════════════════════════════════════════════

_IQFORMER_VARIANT_CONFIGS = {
    'tiny':    {'embed_dims': [32, 32, 32], 'layers': [1, 1, 1], 'mlp_ratios': 2, 'drop_path_rate': 0.},
    'small':   {'embed_dims': [48, 48, 48], 'layers': [1, 2, 1], 'mlp_ratios': 3, 'drop_path_rate': 0.},
    'medium':  {'embed_dims': [64, 64, 64], 'layers': [2, 2, 1], 'mlp_ratios': 3, 'drop_path_rate': 0.},
}

DATASET_CONFIG = {
    '2016.10a': {
        'file': 'RML2016.10a_dict.pkl',
        'classes': ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                    'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM'],
        'num_classes': 11,
        'default_min_snr': -20,
        'default_max_snr': 18,
        'fmt': 'pkl',
    },
    '2016.10b': {
        'file': 'RML2016.10b.dat',
        'classes': ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                    'QPSK', 'AM-DSB', 'WBFM'],
        'num_classes': 10,
        'default_min_snr': -20,
        'default_max_snr': 18,
        'fmt': 'pkl',
    },
    '2019': {
        'file_test': 'HisarMod2019test.h5',
        'classes': ['BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', '64PSK', '4QAM',
                    '8QAM', '16QAM', '32QAM', '64QAM', '128QAM', '256QAM',
                    '2FSK', '4FSK', '8FSK', '16FSK', '4PAM', '8PAM', '16PAM',
                    'AM-DSB', 'AM-DSB-SC', 'AM-USB', 'AM-LSB', 'FM', 'PM'],
        'num_classes': 26,
        'default_min_snr': -20,
        'default_max_snr': 18,
        'fmt': 'h5',
    },
}

# 多曲线配色 (与 compare_models.py 保持一致)
COLOR_MAP_10A = ['#008955', '#5E78B7', '#3A84B7', '#68C3E7', '#00CFFF',
                 '#D15D70', '#FFCA99', '#F39530', '#84F9BD', '#B1EA15', '#AC4978']
COLOR_MAP_10B = ['#008955', '#5E78B7', '#3A84B7', '#68C3E7', '#00CFFF',
                 '#D15D70', '#FFCA99', '#F39530', '#84F9BD', '#AC4978']


# ═══════════════════════════════════════════════════════════════════════════════
# 变体检测 (与 main.py 保持一致)
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_model_variant(weight_path):
    """从权重路径检测 IQFormer 变体 (tiny/small/medium). 返回 config dict 或 None."""
    import re
    if not weight_path:
        return None
    path_lower = weight_path.lower()
    for variant in ['tiny', 'small', 'medium']:
        if re.search(rf'iqformer[_\-.]+{variant}', path_lower):
            return _IQFORMER_VARIANT_CONFIGS[variant]
    return None


def _build_iqformer(config, num_classes):
    """构造 IQFormer 模型 (支持标准或变体配置)."""
    return IQFormer(
        layers=config['layers'],
        embed_dims=config['embed_dims'],
        mlp_ratios=config['mlp_ratios'],
        act_layer=nn.GELU,
        num_classes=num_classes,
        down_patch_size=3, down_stride=2, down_pad=1,
        drop_rate=0.2,
        drop_path_rate=config.get('drop_path_rate', 0.),
        use_layer_scale=False, layer_scale_init_value=1e-5,
        fork_feat=False,
        vit_num=1,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 数据加载 — 仅加载测试集 (不碰 train/val)
# ═══════════════════════════════════════════════════════════════════════════════

def load_test_data_only(database_path, dataset_name, min_snr, max_snr, test_size=0.2):
    """仅加载测试集数据 — 不构建 train/val.

    与 main.py 的测试集划分逻辑完全一致 (random_state=233, stratify).
    """
    cfg = DATASET_CONFIG[dataset_name]
    classes = cfg['classes']

    if cfg['fmt'] == 'h5':
        # ── HisarMod2019.1: 已有独立 test 文件 ──────────────────────
        test_path = os.path.join(database_path, cfg['file_test'])
        if not os.path.exists(test_path):
            sys.exit(f'数据集文件不存在: {test_path}')
        with h5py.File(test_path) as h5file:
            samples = h5file['samples'][:]
            labels = h5file['labels'][:]
            snrs = h5file['snr'][:]
            h5file.close()
        snr_idx = np.where((snrs >= min_snr) & (snrs <= max_snr))[0]
        return RMLtest(samples[snr_idx], labels[snr_idx], snrs[snr_idx])

    else:
        # ── RML2016.10a / 2016.10b ──────────────────────────────────
        data_path = os.path.join(database_path, cfg['file'])
        if not os.path.exists(data_path):
            sys.exit(f'数据集文件不存在: {data_path}')
        with open(data_path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')

        test_samples, test_labels, test_snrs = [], [], []

        for (label, snr), samples in data.items():
            if snr < min_snr or snr > max_snr or label not in classes:
                continue
            lbl_arr = np.full(len(samples), classes.index(label))
            snr_arr = np.full(len(samples), snr)

            # 与 main.py 完全一致的 train_test_split: test_size=0.2, random_state=233
            _, x, _, y, _, snr_te = train_test_split(
                samples, lbl_arr, snr_arr,
                test_size=test_size, random_state=233, stratify=lbl_arr)

            test_samples.extend(x)
            test_labels.extend(y)
            test_snrs.extend(snr_te)

        return RMLtest(
            np.array(test_samples), np.array(test_labels), np.array(test_snrs))


# ═══════════════════════════════════════════════════════════════════════════════
# 可视化 (与 main.py 保持一致)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, database, SNR, labels, save_dir):
    """绘制单个 SNR 的混淆矩阵热力图."""
    plt.figure(figsize=(10, 10))
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='.2f',
                xticklabels=labels, yticklabels=labels,
                cbar=False, square=True, annot_kws={"fontsize": 20})
    plt.title(f'{database} SNR={SNR}dB')
    plt.xticks(fontsize=20, rotation=45)
    plt.yticks(fontsize=20, rotation=0)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'{database}_{SNR}.pdf'), bbox_inches='tight', dpi=450)
    plt.close()


def plot_tsne(features, labels, dataset, snr, classes, save_dir):
    """t-SNE 降维可视化."""
    from sklearn.manifold import TSNE
    sns.set(style="white")
    X_tsne = TSNE(n_components=2, random_state=33).fit_transform(features)

    color_map = COLOR_MAP_10B if dataset == '2016.10b' else COLOR_MAP_10A
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot()

    df = pd.DataFrame()
    df["y"] = labels
    df["comp1"] = X_tsne[:, 0]
    df["comp2"] = X_tsne[:, 1]

    sns.scatterplot(x=df.comp1.tolist(), y=df.comp2.tolist(),
                    hue=df.y.tolist(),
                    palette=sns.color_palette(color_map, len(color_map)),
                    edgecolor="none", data=df)
    handles, labels_ax = ax.get_legend_handles_labels()
    ax.legend(handles, classes, fontsize=12)
    plt.title(f'Visualization of t-SNE method at SNR = {snr}dB', fontsize=25)
    ax.set_xticks([])
    ax.set_yticks([])
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'tsne_{dataset}_{snr}.pdf'), dpi=450)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='IQFormer 独立模型测试 — 加载权重, 在测试集上评估精度',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  python test_model.py --weight save_models/model_2016.10a_60_256_0.001_IQFormer/weight.pt --dataset 2016.10a
  python test_model.py --weight save_models/.../weight_pruned_s_0.30.pt --dataset 2016.10a
  python test_model.py --weight save_models/...IQFormer_tiny_KD.../weight.pt --dataset 2016.10a --skip_plot
        ''')

    # 必需参数
    parser.add_argument('--weight', type=str, required=True,
                        help='模型权重文件路径 (.pt)')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['2016.10a', '2016.10b', '2019'],
                        help='数据集选择')

    # 可选参数
    parser.add_argument('--database_path', type=str, default='./dataset',
                        help='数据集目录 (默认 ./dataset)')
    parser.add_argument('--batch_size', type=int, default=400,
                        help='测试批次大小 (默认 400)')
    parser.add_argument('--min_snr', type=int, default=None,
                        help='最小 SNR (dB), 默认按数据集自动选择')
    parser.add_argument('--max_snr', type=int, default=None,
                        help='最大 SNR (dB), 默认按数据集自动选择')
    parser.add_argument('--skip_plot', action='store_true', default=False,
                        help='跳过混淆矩阵和 t-SNE 可视化 (服务器无头模式)')
    parser.add_argument('--device', type=str,
                        default='cuda:0' if torch.cuda.is_available() else 'cpu',
                        help='计算设备 (默认 cuda:0 或 cpu)')

    args = parser.parse_args()

    # ── 参数校验 ────────────────────────────────────────────────────────
    if not os.path.exists(args.weight):
        sys.exit(f'权重文件不存在: {args.weight}')

    cfg = DATASET_CONFIG[args.dataset]
    min_snr = args.min_snr if args.min_snr is not None else cfg['default_min_snr']
    max_snr = args.max_snr if args.max_snr is not None else cfg['default_max_snr']
    classes = cfg['classes']
    num_classes = cfg['num_classes']
    snr_bins = list(range(min_snr, max_snr + 1, 2))

    # ── 输出目录: test_results/<目录名>/<权重文件名(去.pt)>/ ─────────────
    #   同目录下不同权重各占独立子目录, CSV+PDF 全部保存在一起
    weight_dir = os.path.dirname(os.path.abspath(args.weight))
    weight_dir_name = os.path.basename(weight_dir)
    weight_basename = os.path.splitext(os.path.basename(args.weight))[0]
    output_dir = os.path.join('test_results', weight_dir_name, weight_basename)
    os.makedirs(output_dir, exist_ok=True)

    print(f'{"="*55}')
    print(f'  IQFormer 独立模型测试')
    print(f'{"="*55}')
    print(f'  权重:      {args.weight}')
    print(f'  数据集:    {args.dataset} ({num_classes} 类), SNR [{min_snr}, {max_snr}]')
    print(f'  设备:      {args.device}')
    print(f'  输出目录:  {output_dir}')
    print(f'{"="*55}')

    # ═══════════════════════════════════════════════════════════════════════
    # 1. 加载数据 — 仅测试集
    # ═══════════════════════════════════════════════════════════════════════
    print('\n[1/4] 加载测试数据 (仅 test split)...')
    t0 = time.time()
    test_dataset = load_test_data_only(
        args.database_path, args.dataset, min_snr, max_snr)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, drop_last=False)
    print(f'  测试样本: {len(test_dataset)}  (加载耗时 {time.time()-t0:.1f}s)')

    # ═══════════════════════════════════════════════════════════════════════
    # 2. 构建模型 — load_model_smart 自动处理标准/剪枝/变体/层级剪枝
    # ═══════════════════════════════════════════════════════════════════════
    print('\n[2/4] 构建模型...')

    model, n_params, is_pruned = load_model_smart(args.dataset, args.weight, args.device)

    model.eval()
    print(f'  参数量: {n_params:,}')

    # ═══════════════════════════════════════════════════════════════════════
    # 3. 推理测试
    # ═══════════════════════════════════════════════════════════════════════
    print(f'\n[3/4] 推理测试中...')
    start = time.time()
    test_true, test_pred, test_SNR = test_epoch(0, test_loader, model, args.device)
    elapsed = time.time() - start
    print(f'  推理耗时: {elapsed:.1f}s  (均 {elapsed/len(test_pred)*1000:.2f} ms/样本)')

    # ═══════════════════════════════════════════════════════════════════════
    # 4. 精度计算 + 结果保存
    # ═══════════════════════════════════════════════════════════════════════
    print(f'\n[4/4] 计算精度 + 保存结果...')

    pred = torch.stack(test_pred).cpu().data.numpy().argmax(1).tolist()
    true = torch.stack(test_true).cpu().data.numpy().tolist()
    test_SNR_vals = [int(s.item() if hasattr(s, 'item') else s) for s in test_SNR]

    # ── per-SNR 精度 ────────────────────────────────────────────────────
    SNR_total = {k: 0 for k in snr_bins}
    SNR_correct = {k: 0 for k in snr_bins}
    for i in range(len(pred)):
        s = test_SNR_vals[i]
        if pred[i] == true[i]:
            SNR_correct[s] += 1
            SNR_total[s] += 1
        else:
            SNR_total[s] += 1

    SNR_acc = {}
    total_correct, total_all = 0, 0
    for k in snr_bins:
        total_all += SNR_total[k]
        total_correct += SNR_correct[k]
        SNR_acc[k] = SNR_correct[k] / SNR_total[k] if SNR_total[k] > 0 else 0.0
    SNR_acc['Avg'] = total_correct / total_all if total_all > 0 else 0.0

    # ── 终端输出 ────────────────────────────────────────────────────────
    print(f'\n  {"SNR":>6s}  |  {"Accuracy":>10s}')
    print(f'  {"─"*22}')
    for snr in snr_bins:
        print(f'  {snr:>4d} dB  |  {SNR_acc[snr]:>10.4f}  ({SNR_correct[snr]}/{SNR_total[snr]})')
    print(f'  {"─"*22}')
    print(f'  {"Avg":>6s}  |  {SNR_acc["Avg"]:>10.4f}  ({total_correct}/{total_all})')

    # ── 保存 Test_ACC.csv ───────────────────────────────────────────────
    testacc = pd.DataFrame.from_dict(SNR_acc, orient='index', columns=['0']).reset_index(names='SNR')
    testacc.to_csv(os.path.join(output_dir, 'Test_ACC.csv'), index=False)

    # ── per-class per-SNR (Test_mod_SNR.csv) ────────────────────────────
    mod_dic = {}
    for snr in snr_bins:
        idx = [i for i, s in enumerate(test_SNR_vals) if s == snr]
        class_correct = np.zeros(num_classes)
        class_total = np.zeros(num_classes)
        for i in idx:
            class_total[true[i]] += 1
            if pred[i] == true[i]:
                class_correct[pred[i]] += 1
        mod_dic[snr] = [(class_correct[c] / class_total[c]) if class_total[c] > 0 else 0.0
                        for c in range(num_classes)]

    modacc = pd.DataFrame.from_dict(mod_dic, orient='index', columns=classes).reset_index(names='SNR')
    modacc.to_csv(os.path.join(output_dir, 'Test_mod_SNR.csv'), index=False)

    # ── 混淆矩阵 + t-SNE ────────────────────────────────────────────────
    if not args.skip_plot:
        print(f'\n  生成混淆矩阵...')
        for snr in snr_bins:
            snr_idx = [i for i, s in enumerate(test_SNR_vals) if s == snr]
            if not snr_idx:
                continue
            true_cm = [true[i] for i in snr_idx]
            pred_cm = [pred[i] for i in snr_idx]
            cm = np.zeros((num_classes, num_classes), dtype=float)
            for t, p in zip(true_cm, pred_cm):
                cm[t, p] += 1
            cm_norm = cm / cm.sum(axis=1, keepdims=True)
            cm_norm = np.nan_to_num(cm_norm, nan=0.0)
            cm_norm = np.around(cm_norm, decimals=2)
            plot_confusion_matrix(cm_norm, args.dataset, snr, classes, output_dir)

        print(f'  生成 t-SNE 可视化 (耗时较长)...')
        from utils.plot_tSNE import plot_tsne as _plot_tsne
        for snr in snr_bins:
            snr_idx = [i for i, s in enumerate(test_SNR_vals) if s == snr]
            if not snr_idx:
                continue
            pred_feat = torch.stack(test_pred)[snr_idx].cpu().data.numpy()
            true_feat = torch.stack(test_true)[snr_idx].cpu().data.numpy()
            # 获取真实标签作为 t-SNE 的颜色
            true_labels = [true[i] for i in snr_idx]
            _plot_tsne(pred_feat, true_labels, args.dataset, snr, classes, output_dir)

    # ── 完成 ────────────────────────────────────────────────────────────
    print(f'\n{"="*55}')
    print(f'  测试完成!')
    print(f'  总体精度: {SNR_acc["Avg"]:.4f} ({total_correct}/{total_all})')
    print(f'  结果保存: {output_dir}/')
    print(f'    - Test_ACC.csv       (per-SNR 精度)')
    print(f'    - Test_mod_SNR.csv   (per-class per-SNR)')
    if not args.skip_plot:
        print(f'    - *.pdf              (混淆矩阵 + t-SNE)')
    print(f'{"="*55}')


if __name__ == '__main__':
    main()
