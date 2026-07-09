#!/usr/bin/env python3
"""
用录制数据测试 IQFormer 模型精度 — 输出 per-modulation + per-SNR 准确率.

用法:
  python utils/test_recorded.py \
      --weight save_models/model_2016.10a_60_256_0.001_IQFormer/weight_ft_recorded.pt \
      --data IQdata.pkl

  也可指定用 ONNX Runtime 测试 (需 onnxruntime):
  python utils/test_recorded.py --onnx model.onnx --data IQdata.pkl
"""

import argparse
import os
import pickle
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from scipy.signal import stft

from utils.model_loader import load_model_smart

CLASSES_10A = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
               'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']


def compute_stft(iq):
    """STFT 金标准: I/Q 分别 STFT 后复数合成."""
    _, _, sp_i = stft(iq[0, :], 1.0, 'blackman', 31, 30, 128)
    _, _, sp_q = stft(iq[1, :], 1.0, 'blackman', 31, 30, 128)
    return np.expand_dims(np.abs(sp_i[:32, :] + 1j * sp_q[:32, :]), 0)


def test_pytorch(model, data, classes, per_bin, device):
    """PyTorch 推理测试."""
    model.eval()
    total, correct = 0, 0
    mod_correct, mod_total = {}, {}
    snr_correct, snr_total = {}, {}
    rng = np.random.RandomState(42)

    for (mod, snr), frames in data.items():
        if mod not in classes:
            continue
        idx = rng.choice(len(frames), min(per_bin, len(frames)),
                         replace=False)
        for i in idx:
            iq = frames[i].astype(np.float32)
            stft_in = compute_stft(iq)
            iq_t = torch.from_numpy(np.expand_dims(iq, 0)).to(device)
            stft_t = torch.from_numpy(np.expand_dims(stft_in, 0)).to(device)
            with torch.no_grad():
                logits = model(iq_t, stft_t).cpu().numpy()[0]
            pred = int(np.argmax(logits))
            true_id = classes.index(mod)
            correct += (pred == true_id)
            total += 1
            mod_correct[mod] = mod_correct.get(mod, 0) + (pred == true_id)
            mod_total[mod] = mod_total.get(mod, 0) + 1
            snr_correct[snr] = snr_correct.get(snr, 0) + (pred == true_id)
            snr_total[snr] = snr_total.get(snr, 0) + 1
        print(f'  {mod} SNR={snr:>4d}dB ... done')

    return total, correct, mod_correct, mod_total, snr_correct, snr_total


def test_onnxruntime(onnx_path, data, classes, per_bin):
    """ONNX Runtime 推理测试."""
    import onnxruntime as ort
    session = ort.InferenceSession(onnx_path,
                                    providers=['CPUExecutionProvider'])
    total, correct = 0, 0
    mod_correct, mod_total = {}, {}
    snr_correct, snr_total = {}, {}
    rng = np.random.RandomState(42)

    for (mod, snr), frames in data.items():
        if mod not in classes:
            continue
        idx = rng.choice(len(frames), min(per_bin, len(frames)),
                         replace=False)
        for i in idx:
            iq = frames[i].astype(np.float32)
            stft_in = compute_stft(iq)
            logits = session.run(None, {
                'input_iq': np.expand_dims(iq, 0),
                'input_stft': np.expand_dims(stft_in, 0),
            })[0][0]
            pred = int(np.argmax(logits))
            true_id = classes.index(mod)
            correct += (pred == true_id)
            total += 1
            mod_correct[mod] = mod_correct.get(mod, 0) + (pred == true_id)
            mod_total[mod] = mod_total.get(mod, 0) + 1
            snr_correct[snr] = snr_correct.get(snr, 0) + (pred == true_id)
            snr_total[snr] = snr_total.get(snr, 0) + 1
        print(f'  {mod} SNR={snr:>4d}dB ... done')

    return total, correct, mod_correct, mod_total, snr_correct, snr_total


def print_results(total, correct, mod_correct, mod_total,
                   snr_correct, snr_total):
    """打印结果表格."""
    print(f'\nOverall: {correct}/{total} = {correct / total * 100:.2f}%')

    print(f'\n{"─"*40}')
    print(f'  {"Modulation":>8s}  |  {"Accuracy":>10s}')
    print(f'  {"─"*30}')
    for m in sorted(mod_total):
        acc = mod_correct.get(m, 0) / mod_total[m]
        bar = '█' * int(acc * 30)
        print(f'  {m:>8s}  |  {acc:>10.4f}  {bar}  '
              f'({mod_correct.get(m, 0)}/{mod_total[m]})')

    print(f'\n  {"SNR":>6s}  |  {"Accuracy":>10s}')
    print(f'  {"─"*22}')
    for s in sorted(snr_total):
        acc = snr_correct.get(s, 0) / snr_total[s]
        bar = '█' * int(acc * 20)
        print(f'  {s:>4d} dB  |  {acc:>10.4f}  {bar}  '
              f'({snr_correct.get(s, 0)}/{snr_total[s]})')
    avg = correct / total if total > 0 else 0
    print(f'  {"─"*22}')
    print(f'  {"Avg":>6s}  |  {avg:>10.4f}  ({correct}/{total})')


def main():
    parser = argparse.ArgumentParser('IQFormer 录制数据精度测试')
    parser.add_argument('--weight', type=str, default=None,
                        help='PyTorch 权重 .pt 路径')
    parser.add_argument('--onnx', type=str, default=None,
                        help='ONNX 模型 .onnx 路径 (使用 ONNX Runtime)')
    parser.add_argument('--data', type=str, required=True,
                        help='录制数据 pickle 路径')
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b'])
    parser.add_argument('--per-bin', type=int, default=100,
                        help='每个 (mod, SNR) bin 采样数 (default: 100)')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    if args.weight is None and args.onnx is None:
        print('[ERROR] 需要 --weight 或 --onnx 之一')
        return

    classes = CLASSES_10A[:11] if args.dataset == '2016.10a' else CLASSES_10A[:10]

    # 加载数据
    print(f'加载数据: {args.data}')
    with open(args.data, 'rb') as f:
        raw = f.read()
    try:
        data = pickle.loads(raw, encoding='latin1')  # RML2016 格式
    except (pickle.UnpicklingError, UnicodeDecodeError):
        data = pickle.loads(raw)  # IQdata.pkl 格式
    mods_in_data = sorted(set(k[0] for k in data.keys()))
    target = [m for m in mods_in_data if m in classes]
    print(f'数据中调制类型: {target}')
    print(f'每 bin 采样: {args.per_bin}')

    # 推理
    if args.weight:
        print(f'\n使用 PyTorch 推理: {args.weight}')
        device = args.device if torch.cuda.is_available() else 'cpu'
        print(f'设备: {device}')
        model, n_params, _ = load_model_smart(args.dataset, args.weight, device)
        print(f'参数量: {n_params:,}')
        total, correct, m_c, m_t, s_c, s_t = test_pytorch(
            model, data, classes, args.per_bin, device)
    else:
        print(f'\n使用 ONNX Runtime 推理: {args.onnx}')
        total, correct, m_c, m_t, s_c, s_t = test_onnxruntime(
            args.onnx, data, classes, args.per_bin)

    print_results(total, correct, m_c, m_t, s_c, s_t)


if __name__ == '__main__':
    main()
