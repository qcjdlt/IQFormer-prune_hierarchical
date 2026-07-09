#!/usr/bin/env python3
"""
用录制数据微调 IQFormer — 含 RML2016 重放防止灾难性遗忘.

用法:
  python utils/finetune_recorded.py \
      --weight save_models/model_2016.10a_60_256_0.001_IQFormer/weight.pt \
      --recorded IQdata.pkl \
      --output save_models/model_2016.10a_60_256_0.001_IQFormer/weight_ft_recorded.pt

关键设计:
  - 混合 30% RML2016 重放样本, 防止遗忘 QPSK/8PSK
  - 仅微调深层 (Stage 2 + head), 浅层特征提取不变
  - 低学习率 (5e-5), 避免剧烈更新
"""

import argparse
import os
import pickle
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from scipy.signal import stft

from utils.model_loader import load_model_smart

CLASSES_10A = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
               'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']


class MixedDataset(Dataset):
    """录制数据 + RML2016 重放 混合数据集."""

    def __init__(self, recorded, rml2016, target_mods, rml_ratio=0.3):
        self.samples = []
        # 录制数据
        for (mod, snr), frames in recorded.items():
            if mod not in target_mods:
                continue
            for iq in frames[:500]:
                self.samples.append((iq.astype(np.float32), mod))

        # RML2016 重放样本 (保持旧知识)
        rng = np.random.RandomState(42)
        for (mod, snr), frames in rml2016.items():
            if mod not in target_mods:
                continue
            n = max(1, int(len(frames) * rml_ratio))
            idx = rng.choice(len(frames), min(n, len(frames)), replace=False)
            for i in idx:
                self.samples.append((frames[i].astype(np.float32), mod))

        rng.shuffle(self.samples)
        print(f'[Dataset] {len(self.samples)} samples '
              f'(recorded + {rml_ratio:.0%} RML2016 replay)')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        iq, mod = self.samples[idx]
        _, _, sp_i = stft(iq[0, :], 1.0, 'blackman', 31, 30, 128)
        _, _, sp_q = stft(iq[1, :], 1.0, 'blackman', 31, 30, 128)
        stft_mag = np.abs(sp_i[:32, :] + 1j * sp_q[:32, :])
        return (torch.from_numpy(iq).float(),
                torch.from_numpy(np.expand_dims(stft_mag, 0)).float(),
                CLASSES_10A.index(mod))


def finetune(model, train_loader, val_loader, device, epochs=20,
             lr=5e-5, patience=5):
    """微调循环."""
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=lr, weight_decay=0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, 'min', factor=0.5, patience=3)
    criterion = nn.CrossEntropyLoss()
    best_acc, no_imp = 0, 0

    for epoch in range(epochs):
        model.train()
        for iq, stft_in, labels in train_loader:
            opt.zero_grad()
            loss = criterion(model(iq.to(device), stft_in.to(device)),
                             labels.to(device))
            loss.backward()
            opt.step()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for iq, stft_in, labels in val_loader:
                logits = model(iq.to(device), stft_in.to(device))
                val_correct += (logits.argmax(1).cpu() == labels).sum().item()
                val_total += len(labels)
        acc = val_correct / val_total
        sched.step(1 - acc)

        mark = ' *BEST' if acc > best_acc else ''
        if acc > best_acc:
            best_acc, no_imp = acc, 0
        else:
            no_imp += 1

        print(f'  Epoch {epoch:2d}: val_acc={acc:.4f}{mark}')
        if no_imp >= patience:
            print(f'  早停 @ epoch {epoch}')
            break

    print(f'  最佳验证精度: {best_acc:.4f}')
    return best_acc


def main():
    parser = argparse.ArgumentParser('IQFormer 录制数据微调')
    parser.add_argument('--weight', type=str, required=True,
                        help='预训练权重 .pt 路径')
    parser.add_argument('--recorded', type=str, required=True,
                        help='录制数据 pickle 路径 (convert_iq_to_pkl.py 输出)')
    parser.add_argument('--rml2016', type=str,
                        default='dataset/RML2016.10a_dict.pkl',
                        help='RML2016 参考数据 (重放防止遗忘)')
    parser.add_argument('--output', type=str, default=None,
                        help='微调后权重保存路径')
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b'])
    parser.add_argument('--mods', type=str,
                        default='QPSK,BPSK,8PSK,QAM16',
                        help='要微调的调制类型, 逗号分隔')
    parser.add_argument('--rml-ratio', type=float, default=0.3,
                        help='RML2016 重放比例 (default: 0.3)')
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='学习率 (default: 5e-5)')
    parser.add_argument('--epochs', type=int, default=20,
                        help='最大微调轮数')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f'设备: {device}')

    # 加载模型
    print(f'\n[1/4] 加载模型: {args.weight}')
    model, n_params, _ = load_model_smart(args.dataset, args.weight, device)
    print(f'  参数量: {n_params:,}')

    # 冻结浅层, 只微调深层 + head
    for name, p in model.named_parameters():
        if any(k in name for k in ['network.2', 'norm.', 'head.']):
            p.requires_grad = True
        else:
            p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  可训练参数: {trainable:,} / {n_params:,} '
          f'({trainable / n_params * 100:.1f}%)')

    # 加载数据
    print(f'\n[2/4] 加载录制数据: {args.recorded}')
    with open(args.recorded, 'rb') as f:
        recorded = pickle.load(f)
    print(f'  录制 bins: {len(recorded)}')

    print(f'  加载 RML2016 参考数据: {args.rml2016}')
    with open(args.rml2016, 'rb') as f:
        rml2016 = pickle.load(f, encoding='latin1')

    target_mods = [m.strip() for m in args.mods.split(',')]
    print(f'  目标调制类型: {target_mods}')

    # 构建数据集
    print(f'\n[3/4] 构建混合数据集 (RML2016 重放 {args.rml_ratio:.0%})')
    ds = MixedDataset(recorded, rml2016, target_mods,
                      rml_ratio=args.rml_ratio)
    n_train = int(len(ds) * 0.8)
    ds_train = torch.utils.data.Subset(ds, range(n_train))
    ds_val = torch.utils.data.Subset(ds, range(n_train, len(ds)))
    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ds_val, batch_size=400, shuffle=False)
    print(f'  训练: {len(ds_train)}, 验证: {len(ds_val)}')

    # 微调
    print(f'\n[4/4] 微调 (lr={args.lr}, epochs={args.epochs})')
    finetune(model, train_loader, val_loader, device,
             epochs=args.epochs, lr=args.lr)

    # 保存
    if args.output is None:
        weight_dir = os.path.dirname(os.path.abspath(args.weight))
        args.output = os.path.join(weight_dir, 'weight_ft_recorded.pt')
    torch.save(model.state_dict(), args.output)
    print(f'\n已保存: {args.output}')


if __name__ == '__main__':
    main()
