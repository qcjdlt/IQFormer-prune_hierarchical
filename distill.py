
"""
知识蒸馏脚本 — 支持两种策略:

【推荐】剪枝→蒸馏 (精度恢复):
  标准 Teacher + 剪枝 Student → 蒸馏恢复剪枝损失的精度
  python distill.py --teacher IQFormer --teacher_weight weight.pt \
      --student IQFormer --student_weight weight_pruned_s_0.30.pt \
      --dataset 2016.10a

【旧】标准→变体 (架构压缩):
  Teacher → tiny/small/medium Student (固定预设)
  python distill.py --teacher IQFormer --teacher_weight weight.pt \
      --student IQFormer --student_config tiny --dataset 2016.10a

蒸馏损失: L = α·CE(student, y) + (1-α)·T²·KL(softmax(teacher/T), softmax(student/T))
"""
# (旧用法已省略, 见 --help)
_ = """
产出:
  save_models/model_{dataset}_{epochs}_{batch}_{lr}_{student_tag}_KD[_distilled]/
    ├── weight.pt              ← 蒸馏后的 Student 权重
    └── logs/...               ← 训练日志 (Train_Epoch.csv, Val_Epoch.csv, Test_ACC.csv)

命名规范 (与项目保持一致):
  - Student 为 IQFormer 变体: student_tag = IQFormer_{config}  (如 IQFormer_small)
  - Student 为其他模型:       student_tag = MCLDNN / PETCGDNN / ...
  - 权重文件统一命名为 weight.pt (项目惯例)
  - 目录后缀 _KD 标识蒸馏产出
  - 传统剪枝Teacher: 追加 _pruned_{s|u}_{ratio} (如 _pruned_s_0.90)
  - 层级剪枝Teacher: 追加 _hierarchical_{params} (如 _hierarchical_d0.2_e0.3_a0.25)
    例: model_2016.10a_80_256_0.0005_IQFormer_tiny_KD_hierarchical_d0.2_e0.3
"""

import argparse
import os
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from utils.model_loader import load_model_smart  # 支持加载标准/剪枝/变体/层级剪枝 Teacher

# ═══════════════════════════════════════════════════════════════════════════════
# 配置区
# ═══════════════════════════════════════════════════════════════════════════════

# ── IQFormer Student 小型化预设 ─────────────────────────────────────────────
# 通过减少 embed_dims / layers / mlp_ratios 控制模型大小
IQFORMER_STUDENT_CONFIGS = {
    'tiny': {
        'embed_dims': [32, 32, 32],
        'model_layers': [1, 1, 1],
        'mlp_ratios': 2,
        'drop_path_rate': 0.,
    },
    'small': {
        'embed_dims': [48, 48, 48],
        'model_layers': [1, 2, 1],
        'mlp_ratios': 3,
        'drop_path_rate': 0.,
    },
    'medium': {
        'embed_dims': [64, 64, 64],
        'model_layers': [2, 2, 1],
        'mlp_ratios': 3,
        'drop_path_rate': 0.,
    },
}

# ── 单输入模型注册表 (与 prune_and_export.py / train_single.py 保持一致) ──────
SINGLE_INPUT_REGISTRY = {
    'MCLDNN': {
        'module': 'model.MCLDNN',
        'class': 'MCLDNN',
        'constructor': lambda nc: {'frame_length': 128, 'num_classes': nc},
        'input_shape': (1, 2, 128),
    },
    'PETCGDNN': {
        'module': 'model.PETCGDNN',
        'class': 'PETCGDNN',
        'constructor': lambda nc: {'num_classes': nc, 'frame_length': 128},
        'input_shape': (1, 2, 128),
    },
    'MCFormer': {
        'module': 'model.MCFormer',
        'class': 'MCformer',
        'constructor': lambda nc: {
            'hidden_size': 32, 'kernel_size': 65, 'num_heads': 4,
            'num_classes': nc,
        },
        'input_shape': (1, 2, 128),
    },
    'FEA_T': {
        'module': 'model.FEA_T128',
        'class': 'FEA_T',
        'constructor': lambda nc: {
            'num_class': nc, 'seq_length': 128,
            'patch_size': 16, 'layer_num': 8, 'dropout': 0.1,
        },
        'input_shape': (1, 2, 128),
    },
    'AMCNET': {
        'module': 'model.AMCNET',
        'class': 'AMC_Net',
        'constructor': lambda nc: {
            'num_classes': nc, 'sig_len': 128,
            'extend_channel': 36, 'latent_dim': 512, 'num_heads': 2,
        },
        'input_shape': (1, 2, 128),
    },
}

# ── 数据集类别数 ───────────────────────────────────────────────────────────
DATASET_CLASSES = {
    '2016.10a': ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM'],
    '2016.10b': ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                 'QPSK', 'AM-DSB', 'WBFM'],
}


# ═══════════════════════════════════════════════════════════════════════════════
# 模型构建
# ═══════════════════════════════════════════════════════════════════════════════

def build_iqformer(config, num_classes):
    """构造 IQFormer 模型 (支持标准或小型化配置).

    Args:
        config:   dict with embed_dims, model_layers, mlp_ratios, drop_path_rate
                  或 'standard' 字符串 (使用标准配置)
        num_classes: 类别数
    Returns:
        IQFormer 实例
    """
    from model.IQFormer import IQFormer

    if config == 'standard':
        cfg = {
            'embed_dims': [64, 64, 64],
            'model_layers': [2, 3, 2],
            'mlp_ratios': 4,
            'drop_path_rate': 0.,
        }
    else:
        cfg = config

    return IQFormer(
        layers=cfg['model_layers'],
        embed_dims=cfg['embed_dims'],
        mlp_ratios=cfg['mlp_ratios'],
        act_layer=nn.GELU,
        num_classes=num_classes,
        down_patch_size=3, down_stride=2, down_pad=1,
        drop_rate=0.2,
        drop_path_rate=cfg.get('drop_path_rate', 0.),
        use_layer_scale=False,
        layer_scale_init_value=1e-5,
        fork_feat=False,
        vit_num=1,
    )


def build_single_input_model(model_name, num_classes):
    """构造单输入模型."""
    info = SINGLE_INPUT_REGISTRY[model_name]
    mod = __import__(info['module'], fromlist=[info['class']])
    model_cls = getattr(mod, info['class'])
    kwargs = info['constructor'](num_classes)
    return model_cls(**kwargs)


def build_student(model_name, num_classes, student_config=None,
                   student_weight=None, dataset_name=None, device='cpu'):
    """构造 Student 模型.

    Args:
        model_name:     'IQFormer' | 'MCLDNN' | 'PETCGDNN' | ...
        num_classes:    类别数
        student_config: IQFormer 小型化预设名 ('tiny'|'small'|'medium') 或 None
        student_weight: 剪枝后权重路径 (设置后自动加载, student_config 失效)
        dataset_name:   数据集名 (student_weight 时需要)
        device:         目标设备
    Returns:
        student model 实例
    """
    # ── 新策略: 剪枝后 Student (权重直接加载) ──
    if student_weight is not None:
        if not dataset_name:
            raise ValueError('--student_weight 需要 --dataset 参数')
        if not os.path.exists(student_weight):
            raise FileNotFoundError(f'Student 权重不存在: {student_weight}')
        print(f'  [剪枝→蒸馏] 加载剪枝 Student: {student_weight}')
        model, n_params, is_pruned = load_model_smart(
            dataset_name, student_weight, device)
        tag = ' (剪枝)' if is_pruned else ''
        print(f'  Student 参数: {n_params:,}{tag}')
        return model

    # ── 旧策略: 从预设构建全新 Student ──
    if model_name == 'IQFormer':
        if student_config is None or student_config == 'standard':
            return build_iqformer('standard', num_classes)
        if student_config not in IQFORMER_STUDENT_CONFIGS:
            raise ValueError(
                f'未知的 IQFormer student 配置: {student_config!r}. '
                f'可选: {list(IQFORMER_STUDENT_CONFIGS.keys())}')
        return build_iqformer(IQFORMER_STUDENT_CONFIGS[student_config], num_classes)
    else:
        if student_config is not None:
            print(f'  [提示] --student_config 仅对 IQFormer 有效, '
                  f'{model_name} 使用标准架构 (已忽略)')
        return build_single_input_model(model_name, num_classes)


def build_teacher(model_name, weight_path, num_classes, device, dataset_name=None, is_pruned=False):
    """构造并加载 Teacher 模型 (冻结参数).

    Args:
        model_name:   'IQFormer' | 单输入模型名
        weight_path:  .pt 权重文件路径
        num_classes:  类别数
        device:       目标设备
        dataset_name: 数据集名 ('2016.10a'/'2016.10b'/'2019'), IQFormer剪枝权重自动适配时需要
        is_pruned:    权重是否来自剪枝模型 (True → 自动适配通道数变化)

    Returns:
        teacher: 已加载权重并设为 eval 模式的模型
    """
    if model_name == 'IQFormer':
        if not dataset_name:
            raise ValueError('IQFormer Teacher 权重需要 --dataset 参数')
        # load_model_smart 自动处理: 标准/剪枝(Conv1d)/层级剪枝(全部模块)/变体(tiny/small/medium)
        print(f'  [自动检测] 加载 IQFormer Teacher (自动适配标准/剪枝/变体/层级剪枝)...')
        model, n_params, _ = load_model_smart(dataset_name, weight_path, device)
    else:
        model = build_single_input_model(model_name, num_classes)
        state_dict = torch.load(weight_path, map_location='cpu')
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()

    # 冻结所有参数
    for param in model.parameters():
        param.requires_grad = False

    return model


def model_forward(model, model_name, batch_iq, batch_stft):
    """统一的模型前向传播 — 根据模型类型选择输入.

    Args:
        model:       模型实例
        model_name:  'IQFormer' | 单输入模型名
        batch_iq:    IQ tensor [B, 2, 128]
        batch_stft:  STFT tensor [B, 1, 32, 128] (仅 IQFormer 使用)
    Returns:
        logits: [B, num_classes]
    """
    if model_name == 'IQFormer':
        return model(batch_iq, batch_stft)
    else:
        return model(batch_iq)


# ═══════════════════════════════════════════════════════════════════════════════
# 蒸馏损失
# ═══════════════════════════════════════════════════════════════════════════════

def distillation_loss(student_logits, teacher_logits, labels,
                      temperature=4.0, alpha=0.7):
    """知识蒸馏联合损失.

    L = α * CE(student, y) + (1-α) * T² * KL(softmax(teacher/T), softmax(student/T))

    Args:
        student_logits:  Student 原始 logits [B, C]
        teacher_logits:  Teacher 原始 logits [B, C]
        labels:          真实标签 [B]
        temperature:     蒸馏温度 T (默认 4.0)
        alpha:           CE loss 权重 (默认 0.7, 即 70% hard + 30% soft)
    Returns:
        total_loss, ce_loss, kd_loss (均为标量)
    """
    # Hard label loss (standard cross-entropy)
    ce_loss = F.cross_entropy(student_logits, labels)

    # Soft label loss (KL divergence between softened distributions)
    soft_teacher = F.log_softmax(teacher_logits / temperature, dim=1)
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    kd_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean',
                       log_target=True)
    # Scale by T² to compensate for temperature scaling of gradients
    kd_loss = kd_loss * (temperature ** 2)

    total_loss = alpha * ce_loss + (1.0 - alpha) * kd_loss
    return total_loss, ce_loss, kd_loss


# ═══════════════════════════════════════════════════════════════════════════════
# 训练/验证/测试 Epoch
# ═══════════════════════════════════════════════════════════════════════════════

def train_epoch_distill(epoch, data_loader, student, teacher,
                         teacher_name, student_name,
                         optimizer, temperature, alpha, min_snr, max_snr, device):
    """单轮蒸馏训练.

    Teacher 冻结 → 仅更新 Student 参数.
    使用 dataset.py 格式数据: (IQ, STFT, SNR, label).
    """
    running_ce = 0.0
    running_kd = 0.0
    running_total = 0.0
    num_total = 0.0

    snr_total = {k: 0 for k in range(min_snr, max_snr + 1, 2)}
    snr_correct = {k: 0 for k in range(min_snr, max_snr + 1, 2)}
    y_true_all, y_pred_all = [], []

    student.train()
    teacher.eval()

    for _, data in enumerate(data_loader):
        batch_iq, batch_stft, batch_snr, batch_y = data
        batch_size = batch_iq.size(0)
        num_total += batch_size

        batch_iq = batch_iq.to(device)
        batch_stft = batch_stft.to(device)
        batch_y = batch_y.to(device)

        # ── Teacher 前向 (无梯度) ──
        with torch.no_grad():
            teacher_logits = model_forward(teacher, teacher_name,
                                           batch_iq, batch_stft)

        # ── Student 前向 ──
        student_logits = model_forward(student, student_name,
                                       batch_iq, batch_stft)

        # ── 蒸馏损失 ──
        total_loss, ce_loss, kd_loss = distillation_loss(
            student_logits, teacher_logits, batch_y,
            temperature=temperature, alpha=alpha)

        # ── 反向传播 ──
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # ── 统计 ──
        running_ce += ce_loss.item() * batch_size
        running_kd += kd_loss.item() * batch_size
        running_total += total_loss.item() * batch_size

        preds = student_logits.argmax(1).cpu().tolist()
        trues = batch_y.cpu().tolist()
        y_true_all.extend(trues)
        y_pred_all.extend(preds)

        snr_vals = batch_snr.numpy().tolist()
        for i in range(batch_size):
            s = int(snr_vals[i][0]) if hasattr(snr_vals[i], '__iter__') and not isinstance(snr_vals[i], (str, bytes)) else int(snr_vals[i])
            snr_total[s] = snr_total.get(s, 0) + 1
            if preds[i] == trues[i]:
                snr_correct[s] = snr_correct.get(s, 0) + 1

    # ── 汇总 ──
    running_ce /= num_total
    running_kd /= num_total
    running_total /= num_total

    acc = {}
    for k in range(min_snr, max_snr + 1, 2):
        acc[k] = snr_correct.get(k, 0) / snr_total[k] if snr_total[k] > 0 else 0.0
    total_correct = sum(snr_correct.values())
    total_all = sum(snr_total.values())
    acc['Avg'] = total_correct / total_all if total_all > 0 else 0.0

    print(f'  Epoch {epoch:>3d}: total_loss={running_total:.4f}  '
          f'ce={running_ce:.4f}  kd={running_kd:.4f}  '
          f'acc={acc["Avg"]:.4f}')

    return running_total, acc, y_true_all, y_pred_all


@torch.no_grad()
def evaluate(data_loader, model, model_name, min_snr, max_snr, device):
    """验证/测试: 计算 per-SNR 精度."""
    snr_total = {k: 0 for k in range(min_snr, max_snr + 1, 2)}
    snr_correct = {k: 0 for k in range(min_snr, max_snr + 1, 2)}

    model.eval()
    for _, data in enumerate(data_loader):
        batch_iq, batch_stft, batch_snr, batch_y = data
        batch_iq = batch_iq.to(device)
        batch_stft = batch_stft.to(device)
        batch_y = batch_y.to(device)

        logits = model_forward(model, model_name, batch_iq, batch_stft)
        preds = logits.argmax(1).cpu().tolist()
        trues = batch_y.cpu().tolist()

        snr_vals = batch_snr.numpy().tolist()
        for i in range(len(preds)):
            s = int(snr_vals[i][0]) if hasattr(snr_vals[i], '__iter__') and not isinstance(snr_vals[i], (str, bytes)) else int(snr_vals[i])
            snr_total[s] = snr_total.get(s, 0) + 1
            if preds[i] == trues[i]:
                snr_correct[s] = snr_correct.get(s, 0) + 1

    acc = {}
    for k in range(min_snr, max_snr + 1, 2):
        acc[k] = snr_correct.get(k, 0) / snr_total[k] if snr_total[k] > 0 else 0.0
    total_correct = sum(snr_correct.values())
    total_all = sum(snr_total.values())
    acc['Avg'] = total_correct / total_all if total_all > 0 else 0.0
    return acc


# ═══════════════════════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════════════════════

def load_data(database_path, dataset_name, min_snr, max_snr, test_size=0.2):
    """加载数据集 (统一使用 dataset.py 格式: IQ + STFT + SNR + label).

    蒸馏场景始终使用 IQ+STFT 双输出 dataset, 确保 Teacher (如 IQFormer)
    能获取 STFT。单输入 Student 在 forward 时忽略 STFT 即可。
    """
    from dataset.dataset import RMLgeneral, RMLval, RMLtest

    classes = DATASET_CLASSES[dataset_name]
    if dataset_name[-1] == 'a':
        data_file = 'RML2016.10a_dict.pkl'
    else:
        data_file = 'RML2016.10b.dat'

    with open(os.path.join(database_path, data_file), 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    train_samples, train_labels, train_snrs = [], [], []
    val_samples, val_labels, val_snrs = [], [], []
    test_samples, test_labels, test_snrs = [], [], []

    for (label, snr), samples in data.items():
        if snr < min_snr or snr > max_snr or label not in classes:
            continue
        lbl_arr = np.full(len(samples), classes.index(label))
        snr_arr = np.full(len(samples), snr)

        X, x, Y, y, SNR_tr, SNR_te = train_test_split(
            samples, lbl_arr, snr_arr, test_size=test_size,
            random_state=233, stratify=lbl_arr)

        train, val, train_label, val_label, SNR_tr, SNR_va = train_test_split(
            X, Y, SNR_tr, test_size=0.25, random_state=233, stratify=Y)

        train_samples.extend(train)
        train_labels.extend(train_label)
        train_snrs.extend(SNR_tr)
        val_samples.extend(val)
        val_labels.extend(val_label)
        val_snrs.extend(SNR_va)
        test_samples.extend(x)
        test_labels.extend(y)
        test_snrs.extend(SNR_te)

    train_set = RMLgeneral(np.array(train_samples), np.array(train_labels),
                           np.array(train_snrs))
    val_set = RMLval(np.array(val_samples), np.array(val_labels),
                     np.array(val_snrs))
    test_set = RMLtest(np.array(test_samples), np.array(test_labels),
                       np.array(test_snrs))

    return train_set, val_set, test_set


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='知识蒸馏 — Teacher → Student',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # IQFormer → IQFormer-small (同架构蒸馏)
  python distill.py --teacher IQFormer --teacher_weight save_models/.../weight.pt \\
      --student IQFormer --student_config small --dataset 2016.10a

  # IQFormer → MCLDNN (跨架构蒸馏)
  python distill.py --teacher IQFormer --teacher_weight save_models/.../weight.pt \\
      --student MCLDNN --dataset 2016.10a

  # 剪枝后 IQFormer → IQFormer-tiny (剪枝蒸馏组合, 突破147K剪枝地板)
  python distill.py --teacher IQFormer --teacher_weight save_models/model_2016.10a_60_256_0.001_IQFormer/weight_pruned_s_0.90.pt \\
      --student IQFormer --student_config tiny --dataset 2016.10a --teacher_is_pruned

  # 自定义温度/权重
  python distill.py --teacher IQFormer --teacher_weight save_models/.../weight.pt \\
      --student IQFormer --student_config tiny --dataset 2016.10a \\
      --temperature 3.0 --alpha 0.5 --num_epochs 80
        ''')

    # ── Teacher ────────────────────────────────────────────────────────
    parser.add_argument('--teacher', type=str, required=True,
                        choices=['IQFormer', 'MCLDNN', 'PETCGDNN', 'MCFormer',
                                 'FEA_T', 'AMCNET'],
                        help='Teacher 模型类型')
    parser.add_argument('--teacher_weight', type=str, required=True,
                        help='Teacher 权重文件路径 (.pt)')
    parser.add_argument('--teacher_is_pruned', action='store_true', default=False,
                        help='[已废弃] Teacher 来自剪枝模型. '
                             '新策略推荐标准 Teacher + 剪枝 Student, '
                             '用 --student_weight 指定剪枝后 Student 权重')

    # ── Student ────────────────────────────────────────────────────────
    parser.add_argument('--student', type=str, required=True,
                        choices=['IQFormer', 'MCLDNN', 'PETCGDNN', 'MCFormer',
                                 'FEA_T', 'AMCNET'],
                        help='Student 模型类型')
    parser.add_argument('--student_config', type=str, default=None,
                        choices=[None, 'standard', 'tiny', 'small', 'medium'],
                        help='IQFormer Student 小型化预设 '
                             '(tiny/small/medium). '
                             '与 --student_weight 互斥')
    parser.add_argument('--student_weight', type=str, default=None,
                        help='Student 权重文件路径 (.pt). '
                             '用于剪枝→蒸馏策略: 标准 Teacher + 剪枝 Student, '
                             '蒸馏恢复剪枝损失的精度. '
                             '设置后 --student_config 失效')

    # ── 数据集 ─────────────────────────────────────────────────────────
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b'],
                        help='数据集选择')
    parser.add_argument('--database_path', type=str, default='./dataset')
    parser.add_argument('--min_snr', type=int, default=-20)
    parser.add_argument('--max_snr', type=int, default=18)
    parser.add_argument('--test_size', type=float, default=0.2)

    # ── 蒸馏超参数 ─────────────────────────────────────────────────────
    parser.add_argument('--temperature', type=float, default=4.0,
                        help='蒸馏温度 T (default: 4.0)')
    parser.add_argument('--alpha', type=float, default=0.7,
                        help='Hard-label CE loss 权重 (default: 0.7). '
                             'KD loss 权重 = 1-alpha.')

    # ── 训练超参数 ─────────────────────────────────────────────────────
    parser.add_argument('--num_epochs', type=int, default=60,
                        help='蒸馏训练轮数 (default: 60)')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='AdamW weight_decay (default: 0.0, '
                             '蒸馏推荐不加权重衰减)')
    parser.add_argument('--eval_batch_size', type=int, default=400)

    # ── 其他 ───────────────────────────────────────────────────────────
    parser.add_argument('--comment', type=str, default=None,
                        help='模型保存目录附加注释')
    parser.add_argument('--device', type=str,
                        default='cuda:0' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args()

    # ── 参数校验 ───────────────────────────────────────────────────────
    if not os.path.exists(args.teacher_weight):
        sys.exit(f'Teacher 权重文件不存在: {args.teacher_weight}')

    if args.student_weight and not os.path.exists(args.student_weight):
        sys.exit(f'Student 权重文件不存在: {args.student_weight}')

    if args.student_weight and args.student_config:
        print('  [提示] --student_weight 已设置, --student_config 被忽略')
        args.student_config = None

    if args.teacher == args.student and args.student == 'IQFormer':
        if not args.student_weight and (args.student_config is None or args.student_config == 'standard'):
            print('  ⚠ Teacher 和 Student 都是标准 IQFormer — 蒸馏无意义.')
            print('  新策略: --student_weight <pruned.pt>   (标准 Teacher → 剪枝 Student)')
            print('  旧策略: --student_config tiny/small/medium')
            sys.exit(1)

    # ── 类别数 ─────────────────────────────────────────────────────────
    classes = DATASET_CLASSES[args.dataset]
    num_classes = len(classes)

    # ── Student Tag & 保存路径 ────────────────────────────────────────
    if args.student_weight:
        # 新策略: 从剪枝权重文件名派生标识
        student_bn = os.path.basename(args.student_weight)
        student_tag = student_bn.replace('.pt', '').replace('weight_', 'IQFormer_')
    elif args.student == 'IQFormer':
        cfg_label = args.student_config if args.student_config else 'standard'
        student_tag = f'IQFormer_{cfg_label}'
    else:
        student_tag = args.student

    # 目录命名: 标注蒸馏策略
    #   新策略 (剪枝→蒸馏): ..._KD_distilled
    #   旧策略 (标准→变体): ..._KD
    if args.student_weight:
        teacher_label = '_distilled'  # 剪枝 Student 通过蒸馏恢复精度
    elif args.teacher_is_pruned:
        teacher_bn = os.path.basename(args.teacher_weight)
        m = re.search(r'(pruned_[us]_\d+\.\d+)', teacher_bn)
        if m:
            teacher_label = f'_{m.group(1)}'
        else:
            m = re.search(r'hierarchical_([\w.\-]+)\.pt$', teacher_bn)
            if m:
                params = m.group(1).replace('_ft', '')
                teacher_label = f'_hierarchical_{params}'
            else:
                teacher_label = '_pruned_unknown'
    else:
        teacher_label = ''

    model_tag = f'model_{args.dataset}_{args.num_epochs}_{args.batch_size}_{args.lr}_{student_tag}_KD{teacher_label}'
    if args.comment:
        model_tag = model_tag + f'_{args.comment}'
    model_save_path = os.path.join('save_models', model_tag)
    log_dir = os.path.join('logs', model_tag)
    os.makedirs(model_save_path, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # ── 打印配置 ───────────────────────────────────────────────────────
    print(f'{"="*60}')
    print(f'  知识蒸馏 — Teacher → Student')
    print(f'{"="*60}')
    print(f'  Teacher:  {args.teacher}  ({args.teacher_weight})')
    if args.teacher_is_pruned:
        print(f'    📎 目录后缀将标记剪枝信息')
    print(f'  Student:  {student_tag}')
    if args.student_weight:
        print(f'    策略: 标准 Teacher → 剪枝 Student (蒸馏恢复精度)')
        print(f'    权重: {args.student_weight}')
    elif args.student == 'IQFormer':
        cfg = IQFORMER_STUDENT_CONFIGS.get(args.student_config, {})
        print(f'    embed_dims={cfg.get("embed_dims", [64,64,64])}  '
              f'layers={cfg.get("model_layers", [2,3,2])}  '
              f'mlp_ratios={cfg.get("mlp_ratios", 4)}')
    print(f'  数据集:   {args.dataset} ({num_classes} 类)')
    print(f'  蒸馏参数: T={args.temperature}  α={args.alpha}')
    print(f'  训练参数: epochs={args.num_epochs}  batch={args.batch_size}  '
          f'lr={args.lr}  weight_decay={args.weight_decay}')
    print(f'  设备:     {args.device}')
    print(f'  保存路径: {model_save_path}')
    print(f'{"="*60}')

    # ═══════════════════════════════════════════════════════════════════════
    # 1. 加载数据
    # ═══════════════════════════════════════════════════════════════════════
    print('\n[1/5] 加载数据集...')
    train_set, val_set, test_set = load_data(
        args.database_path, args.dataset, args.min_snr, args.max_snr,
        args.test_size)
    print(f'  Train: {len(train_set)}  Val: {len(val_set)}  Test: {len(test_set)}')

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.eval_batch_size,
                            shuffle=False, drop_last=False)
    test_loader = DataLoader(test_set, batch_size=args.eval_batch_size,
                             shuffle=False, drop_last=False)

    # ═══════════════════════════════════════════════════════════════════════
    # 2. 构建 Teacher (冻结)
    # ═══════════════════════════════════════════════════════════════════════
    print('\n[2/5] 加载 Teacher 模型...')
    teacher = build_teacher(args.teacher, args.teacher_weight,
                            num_classes, args.device,
                            dataset_name=args.dataset,
                            is_pruned=args.teacher_is_pruned)
    teacher_params = sum(p.numel() for p in teacher.parameters())
    print(f'  Teacher 参数: {teacher_params:,}')
    print(f'  Teacher 已冻结 (requires_grad=False)')

    # ═══════════════════════════════════════════════════════════════════════
    # 3. 构建 Student
    # ═══════════════════════════════════════════════════════════════════════
    print('\n[3/5] 构建 Student 模型...')
    student = build_student(
        args.student, num_classes, args.student_config,
        student_weight=args.student_weight,
        dataset_name=args.dataset if args.student_weight else None,
        device=args.device)
    student = student.to(args.device)
    student_params = sum(p.numel() for p in student.parameters())
    if teacher_params > student_params:
        print(f'  压缩比:       {teacher_params/student_params:.2f}x '
              f'({(1-student_params/teacher_params)*100:.1f}% 减少)')
    else:
        print(f'  注: Student 参数 ≥ Teacher — 蒸馏用于精度恢复')

    # ═══════════════════════════════════════════════════════════════════════
    # 4. 蒸馏训练
    # ═══════════════════════════════════════════════════════════════════════
    print(f'\n[4/5] 开始蒸馏训练...')

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5,
                                  patience=5, min_lr=1e-6)
    writer = SummaryWriter(log_dir)

    best_val_acc = 0.0
    no_improve = 0
    patience = 12

    # CSV 日志初始化
    train_acc_df = None
    val_acc_df = None
    snr_keys = list(range(args.min_snr, args.max_snr + 1, 2)) + ['Avg']

    for epoch in range(args.num_epochs):
        # ── 训练 ──
        train_loss, train_acc, _, _ = train_epoch_distill(
            epoch, train_loader, student, teacher,
            args.teacher, args.student,
            optimizer, args.temperature, args.alpha,
            args.min_snr, args.max_snr, args.device)

        writer.add_scalar('KD/train_loss', train_loss, epoch)
        writer.add_scalar('KD/train_acc', train_acc['Avg'], epoch)

        # ── 验证 ──
        val_acc = evaluate(val_loader, student, args.student,
                           args.min_snr, args.max_snr, args.device)
        scheduler.step(1.0 - val_acc['Avg'])  # minimize error
        writer.add_scalar('KD/val_acc', val_acc['Avg'], epoch)
        writer.add_scalar('KD/lr', optimizer.param_groups[0]['lr'], epoch)

        # ── 保存最佳 ──
        marker = ''
        if val_acc['Avg'] > best_val_acc:
            best_val_acc = val_acc['Avg']
            torch.save(student.state_dict(),
                       os.path.join(model_save_path, 'weight.pt'))
            no_improve = 0
            marker = ' * BEST'
        else:
            no_improve += 1

        print(f'  Val acc={val_acc["Avg"]:.4f}  '
              f'best={best_val_acc:.4f}  '
              f'lr={optimizer.param_groups[0]["lr"]:.2e}'
              f'{marker} '
              f'no_improve={no_improve}')

        # ── 写入 CSV ──
        tr_row = {k: train_acc[k] for k in snr_keys}
        va_row = {k: val_acc[k] for k in snr_keys}
        if train_acc_df is None:
            train_acc_df = pd.DataFrame([tr_row])
            val_acc_df = pd.DataFrame([va_row])
        else:
            train_acc_df = pd.concat([train_acc_df, pd.DataFrame([tr_row])],
                                     ignore_index=True)
            val_acc_df = pd.concat([val_acc_df, pd.DataFrame([va_row])],
                                   ignore_index=True)

        # ── 早停 ──
        if no_improve >= patience:
            print(f'  早停 @ epoch {epoch} (best={best_val_acc:.4f})')
            break

    # ── 保存日志 ──
    train_acc_df.index.name = 'Epoch'
    val_acc_df.index.name = 'Epoch'
    train_acc_df.to_csv(os.path.join(log_dir, 'Train_Epoch.csv'))
    val_acc_df.to_csv(os.path.join(log_dir, 'Val_Epoch.csv'))

    # ═══════════════════════════════════════════════════════════════════════
    # 5. 最终测试
    # ═══════════════════════════════════════════════════════════════════════
    print(f'\n[5/5] 最终测试 (加载最佳 Student 权重)...')

    # 加载最佳 Student (剪枝→蒸馏策略时需用权重加载, 非预设构建)
    best_student = build_student(
        args.student, num_classes, args.student_config,
        student_weight=args.student_weight,
        dataset_name=args.dataset if args.student_weight else None,
        device='cpu')
    best_student.load_state_dict(
        torch.load(os.path.join(model_save_path, 'weight.pt'),
                   map_location='cpu'))
    best_student = best_student.to(args.device)
    best_student.eval()

    # Teacher 测试 (基线)
    print('  评估 Teacher...')
    teacher_acc = evaluate(test_loader, teacher, args.teacher,
                           args.min_snr, args.max_snr, args.device)
    print(f'  Teacher Acc: {teacher_acc["Avg"]:.4f}')

    # Student 测试
    print('  评估 Student...')
    student_acc = evaluate(test_loader, best_student, args.student,
                           args.min_snr, args.max_snr, args.device)
    print(f'  Student Acc: {student_acc["Avg"]:.4f}')

    # ── 保存测试结果 ──
    test_rows = []
    for snr in range(args.min_snr, args.max_snr + 1, 2):
        test_rows.append({
            'SNR': snr,
            'Teacher': teacher_acc.get(snr, 0.0),
            'Student': student_acc.get(snr, 0.0),
        })
    test_rows.append({
        'SNR': 'Avg',
        'Teacher': teacher_acc['Avg'],
        'Student': student_acc['Avg'],
    })
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(os.path.join(log_dir, 'Test_ACC.csv'), index=False,
                   float_format='%.6f')

    # ── 保存蒸馏参数信息 ──
    with open(os.path.join(log_dir, 'distill_info.txt'), 'w', encoding='utf-8') as f:
        f.write(f'蒸馏参数:\n')
        f.write(f'  Teacher:      {args.teacher} ({teacher_params:,} params)\n')
        f.write(f'  Teacher Wt:   {args.teacher_weight}\n')
        f.write(f'  Student:      {student_tag} ({student_params:,} params)\n')
        f.write(f'  Compression:  {teacher_params/student_params:.2f}x\n')
        f.write(f'  Dataset:      {args.dataset} ({num_classes} classes)\n')
        f.write(f'  Temperature:  {args.temperature}\n')
        f.write(f'  Alpha:        {args.alpha}\n')
        f.write(f'  Epochs:       {args.num_epochs}\n')
        f.write(f'  Batch Size:   {args.batch_size}\n')
        f.write(f'  LR:           {args.lr}\n')
        f.write(f'  Weight Decay: {args.weight_decay}\n')
        f.write(f'\n')
        f.write(f'结果:\n')
        f.write(f'  Teacher Acc:  {teacher_acc["Avg"]:.6f}\n')
        f.write(f'  Student Acc:  {student_acc["Avg"]:.6f}\n')
        f.write(f'  Delta:        {student_acc["Avg"] - teacher_acc["Avg"]:+.6f}\n')

    # ── 终端输出汇总 ──
    print(f'\n{"="*60}')
    print(f'  蒸馏完成!')
    print(f'{"="*60}')
    print(f'  Teacher:  {args.teacher:>10s}  Acc = {teacher_acc["Avg"]:.4f}  '
          f'({teacher_params:,} params)')
    print(f'  Student:  {student_tag:>10s}  Acc = {student_acc["Avg"]:.4f}  '
          f'({student_params:,} params)')
    print(f'  Delta:             {student_acc["Avg"] - teacher_acc["Avg"]:+.4f}')
    print(f'  Compression:       {teacher_params/student_params:.2f}x')
    print(f'')
    print(f'  模型权重: {model_save_path}/weight.pt')
    print(f'  测试日志: {log_dir}/Test_ACC.csv')
    print(f'  蒸馏信息: {log_dir}/distill_info.txt')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
