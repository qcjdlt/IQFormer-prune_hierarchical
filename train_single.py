"""
单输入模型统一训练脚本 — 支持 MCLDNN / PETCGDNN / MCFormer / FEA_T / AMC_Net.

用法:
    python train_single.py --model MCLDNN --dataset 2016.10a
    python train_single.py --model PETCGDNN --dataset 2016.10b --num_epochs 80
    python train_single.py --model AMCNET --dataset 2019 --batch_size 128
    python train_single.py --model MCFormer --dataset 2016.10a --lr 0.0005
    python train_single.py --model FEA_T --dataset 2016.10a --num_epochs 100

与 main.py 的关系:
  - 本脚本不修改 main.py，独立运行
  - main.py → IQFormer (双输入 IQ+STFT)
  - 本脚本 → MCLDNN/PETCGDNN/MCFormer/FEA_T/AMCNET (单输入)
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
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

# ═══════════════════════════════════════════════════════════════════════════
# 模型注册表 — 每增加一个新模型只需在此添加一行
# ═══════════════════════════════════════════════════════════════════════════
MODEL_REGISTRY = {
    'MCLDNN': {
        'module': 'model.MCLDNN',
        'class': 'MCLDNN',
        'dataset': 'cp',       # datasetcp.py — 返回 (IQ, SNR, label)
        'constructor': lambda num_classes: {
            'frame_length': 128, 'num_classes': num_classes
        },
    },
    'PETCGDNN': {
        'module': 'model.PETCGDNN',
        'class': 'PETCGDNN',
        'dataset': 'cp',
        'constructor': lambda num_classes: {
            'num_classes': num_classes, 'frame_length': 128
        },
    },
    'MCFormer': {
        'module': 'model.MCFormer',
        'class': 'MCformer',
        'dataset': 'cp',
        'constructor': lambda num_classes: {
            'hidden_size': 32, 'kernel_size': 65, 'num_heads': 4,
            'num_classes': num_classes
        },
    },
    'FEA_T': {
        'module': 'model.FEA_T128',
        'class': 'FEA_T',
        'dataset': 'cp',
        'constructor': lambda num_classes: {
            'num_class': num_classes, 'seq_length': 128,
            'patch_size': 16, 'layer_num': 8, 'dropout': 0.1
        },
    },
    'AMCNET': {
        'module': 'model.AMCNET',
        'class': 'AMC_Net',
        'dataset': 'cp',       # datasetcp.py — 返回 (IQ, SNR, label), AMCNET forward 期望 (B,2,128) IQ输入
        'constructor': lambda num_classes: {
            'num_classes': num_classes, 'sig_len': 128,
            'extend_channel': 36, 'latent_dim': 512, 'num_heads': 2
        },
    },
}

# 数据集类别定义
DATASET_CLASSES = {
    '2016.10a': ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM'],
    '2016.10b': ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
                 'QPSK', 'AM-DSB', 'WBFM'],
    '2019': ['BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', '64PSK', '4QAM',
             '8QAM', '16QAM', '32QAM', '64QAM', '128QAM', '256QAM',
             '2FSK', '4FSK', '8FSK', '16FSK', '4PAM', '8PAM', '16PAM',
             'AM-DSB', 'AM-DSB-SC', 'AM-USB', 'AM-LSB', 'FM', 'PM'],
}


def build_model(model_name, num_classes):
    """根据注册表动态构造模型."""
    info = MODEL_REGISTRY[model_name]
    mod = __import__(info['module'], fromlist=[info['class']])
    model_cls = getattr(mod, info['class'])
    kwargs = info['constructor'](num_classes)
    return model_cls(**kwargs)


def get_dataset_module(model_name):
    """返回对应数据集模块."""
    info = MODEL_REGISTRY[model_name]
    if info['dataset'] == 'stft':
        from dataset.datasetstft import RMLgeneral, RMLval, RMLtest
    else:
        from dataset.datasetcp import RMLgeneral, RMLval, RMLtest
    return RMLgeneral, RMLval, RMLtest


def load_data_2016(database_path, dataset_name, min_snr, max_snr, test_size, classes):
    """加载 RML2016.10a / 2016.10b 数据集 (与 main.py 逻辑一致)."""
    if dataset_name[-1] == 'a':
        data_file = 'RML2016.10a_dict.pkl'
    else:
        data_file = 'RML2016.10b.dat'

    with open(os.path.join(database_path, data_file), 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    train_data = [[], [], []]
    val_data = [[], [], []]
    test_data = [[], [], []]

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

        train_data[0].extend(train)
        train_data[1].extend(train_label)
        train_data[2].extend(SNR_tr)
        val_data[0].extend(val)
        val_data[1].extend(val_label)
        val_data[2].extend(SNR_va)
        test_data[0].extend(x)
        test_data[1].extend(y)
        test_data[2].extend(SNR_te)

    RMLgeneral, RMLval, RMLtest = get_dataset_module(args.model)
    return (
        RMLgeneral(np.array(train_data[0]), np.array(train_data[1]), np.array(train_data[2])),
        RMLtest(np.array(val_data[0]), np.array(val_data[1]), np.array(val_data[2])),
        RMLtest(np.array(test_data[0]), np.array(test_data[1]), np.array(test_data[2])),
    )


def load_data_2019(database_path, min_snr, max_snr, test_size, classes):
    """加载 HisarMod2019.1 数据集."""
    with h5py.File(os.path.join(database_path, 'HisarMod2019train.h5')) as h5file:
        train = h5file['samples'][:]
        train_label = h5file['labels'][:]
        SNR_tr = h5file['snr'][:]
        h5file.close()

    snr_idx = np.where((SNR_tr >= min_snr) & (SNR_tr <= max_snr))[0]
    train = train[snr_idx]
    train_label = train_label[snr_idx]
    SNR_tr = SNR_tr[snr_idx]

    train, val, train_label, val_label, SNR_tr, SNR_va = train_test_split(
        train, train_label, SNR_tr, test_size=test_size,
        random_state=233, stratify=list(zip(train_label, SNR_tr)))

    with h5py.File(os.path.join(database_path, 'HisarMod2019test.h5')) as h5file:
        test = h5file['samples'][:]
        test_label = h5file['labels'][:]
        SNR_te = h5file['snr'][:]
        h5file.close()

    snr_idx = np.where((SNR_te >= min_snr) & (SNR_te <= max_snr))[0]
    test = test[snr_idx]
    test_label = test_label[snr_idx]
    SNR_te = SNR_te[snr_idx]

    RMLgeneral, RMLval, RMLtest = get_dataset_module(args.model)
    return (
        RMLgeneral(train, train_label, SNR_tr),
        RMLval(val, val_label, SNR_va),
        RMLtest(test, test_label, SNR_te),
    )


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    parser = argparse.ArgumentParser('IQFormer 项目 — 单输入模型训练')

    # 模型选择
    parser.add_argument('--model', type=str, required=True,
                        choices=list(MODEL_REGISTRY.keys()),
                        help=f'模型名称: {list(MODEL_REGISTRY.keys())}')

    # 数据集
    parser.add_argument('--database_path', type=str, default='./dataset')
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b', '2019'])

    # 超参数
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--minSNR', type=int, default=-20)
    parser.add_argument('--maxSNR', type=int, default=18)
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--eval_batch_size', type=int, default=400)
    parser.add_argument('--num_epochs', type=int, default=60)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--comment', type=str, default=None,
                        help='模型保存目录后缀')

    args = parser.parse_args()

    # ── 目录准备 ──────────────────────────────────────────────────────
    os.makedirs('save_models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    model_tag = 'model_{}_{}_{}_{}_{}'.format(
        args.dataset, args.num_epochs, args.batch_size, args.lr, args.model)
    if args.comment:
        model_tag = model_tag + '_{}'.format(args.comment)
    model_save_path = os.path.join('save_models', model_tag)
    os.makedirs(model_save_path, exist_ok=True)

    # ── 设备 ──────────────────────────────────────────────────────────
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    print(f'Model:  {args.model}')
    print(f'Dataset: {args.dataset}')

    # ── 数据集加载 ────────────────────────────────────────────────────
    classes = DATASET_CLASSES[args.dataset]
    num_classes = len(classes)

    if args.dataset == '2019':
        train_dataset, val_dataset, test_dataset = load_data_2019(
            args.database_path, args.minSNR, args.maxSNR,
            args.test_size, classes)
    else:
        train_dataset, val_dataset, test_dataset = load_data_2016(
            args.database_path, args.dataset,
            args.minSNR, args.maxSNR, args.test_size, classes)

    print(f'Train: {len(train_dataset)}  Val: {len(val_dataset)}  Test: {len(test_dataset)}')

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.eval_batch_size,
                            shuffle=False, drop_last=False)
    del train_dataset, val_dataset
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size,
                             shuffle=False, drop_last=False)

    # ── 模型构造 ──────────────────────────────────────────────────────
    model = build_model(args.model, num_classes)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total params: {total_params:,}  Trainable: {trainable_params:,}')

    # ── 训练组件 ──────────────────────────────────────────────────────
    from utils.traintest_single import train_epoch_single, val_epoch_single, test_epoch_single

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3, min_lr=5e-5)

    # ── 训练循环 ──────────────────────────────────────────────────────
    writer = SummaryWriter('logs/{}'.format(model_tag))
    epochs_without_improvement = 0
    patience = 10
    max_acc = 0.0

    for epoch in range(args.num_epochs):
        train_loss, train_acc, train_true, train_pred = train_epoch_single(
            epoch, train_loader, model, args.minSNR, args.maxSNR,
            optimizer, criterion, device)

        writer.add_scalar('train_loss', train_loss, epoch)
        val_loss, val_acc, val_true, val_pred, model_v = val_epoch_single(
            epoch, val_loader, model, args.minSNR, args.maxSNR,
            scheduler, criterion, device)
        writer.add_scalar('val_loss', val_loss, epoch)

        # 保存最佳模型
        if val_acc['Avg'] > max_acc:
            torch.save(model.state_dict(), os.path.join(model_save_path, 'weight.pt'))
            print(f'  Best model saved: acc {max_acc:.4f} -> {val_acc["Avg"]:.4f}')
            max_acc = val_acc['Avg']
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement % 3 == 0:
                print(f'  No improvement: {epochs_without_improvement}/{patience}')

        # 记录 per-epoch 精度
        tracc = pd.DataFrame.from_dict(train_acc, orient='index', columns=['0']).reset_index(names='SNR')
        vaacc = pd.DataFrame.from_dict(val_acc, orient='index', columns=['0']).reset_index(names='SNR')
        if epoch == 0:
            tracc.to_csv(f'logs/{model_tag}/Train_Epoch.csv', index=False)
            vaacc.to_csv(f'logs/{model_tag}/Val_Epoch.csv', index=False)
        else:
            tr = pd.read_csv(f'logs/{model_tag}/Train_Epoch.csv')
            tr.insert(tr.shape[1], f'{epoch}', pd.Series(tracc['0']))
            va = pd.read_csv(f'logs/{model_tag}/Val_Epoch.csv')
            va.insert(va.shape[1], f'{epoch}', pd.Series(vaacc['0']))
            tr.to_csv(f'logs/{model_tag}/Train_Epoch.csv', index=False)
            va.to_csv(f'logs/{model_tag}/Val_Epoch.csv', index=False)

        if epochs_without_improvement == patience:
            print(f'Early stopping at epoch {epoch}')
            break

    # ── 加载最佳权重测试 ──────────────────────────────────────────────
    del train_loader, val_loader
    model.load_state_dict(torch.load(os.path.join(model_save_path, 'weight.pt')))

    start = time.time()
    test_true, test_pred, test_SNR = test_epoch_single(0, test_loader, model, device)
    end = time.time()
    print(f'Avg test time: {(end - start) / len(test_pred) * 1000:.2f} ms/sample')

    # ── per-SNR 精度计算 ─────────────────────────────────────────────
    pred = torch.stack(test_pred).cpu().data.numpy().argmax(1).tolist()
    true = torch.stack(test_true).cpu().data.numpy().tolist()
    test_SNR_vals = []
    for s in test_SNR:
        if hasattr(s, 'item'):
            test_SNR_vals.append(int(s.item() if s.dim() == 0 else s[0]))
        elif hasattr(s, '__iter__') and not isinstance(s, (str, bytes)):
            test_SNR_vals.append(int(s[0]))
        else:
            test_SNR_vals.append(int(s))

    SNR = dict([(key, 0) for key in range(args.minSNR, args.maxSNR + 1, 2)])
    SNR_true = dict([(key, 0) for key in range(args.minSNR, args.maxSNR + 1, 2)])
    for i in range(len(pred)):
        s = test_SNR_vals[i]
        if pred[i] == true[i]:
            SNR_true[s] += 1
            SNR[s] += 1
        else:
            SNR[s] += 1

    avg_true, avg_all = 0, 0
    for key in range(args.minSNR, args.maxSNR + 1, 2):
        avg_all += SNR[key]
        avg_true += SNR_true[key]
        SNR[key] = SNR_true[key] / float(SNR[key]) if SNR[key] > 0 else 0.0
    SNR['Avg'] = avg_true / float(avg_all) if avg_all > 0 else 0.0

    print(f'\nResults: Avg Accuracy = {SNR["Avg"]:.4f}')
    print(f'  Per-SNR: ' + ', '.join(
        [f'{k}dB={SNR[k]:.3f}' for k in range(args.minSNR, args.maxSNR + 1, 2)
         if k % 4 == 0 or k >= args.maxSNR - 2]))

    # 保存测试结果
    os.makedirs(f'logs/{model_tag}', exist_ok=True)
    testacc = pd.DataFrame.from_dict(SNR, orient='index', columns=['0']).reset_index(names='SNR')
    testacc.to_csv(f'logs/{model_tag}/Test_ACC.csv', index=False)

    # per-class per-SNR
    mod_dic = {}
    for snr in range(args.minSNR, args.maxSNR + 1, 2):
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
    modacc.to_csv(f'logs/{model_tag}/Test_mod_SNR.csv', index=False)

    print(f'\nResults saved to: logs/{model_tag}/')
    print(f'Model saved to:    {model_save_path}/weight.pt')
