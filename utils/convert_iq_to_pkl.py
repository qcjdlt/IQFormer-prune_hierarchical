#!/usr/bin/env python3
"""将 GNU Radio 录制的 .iq 文件转换为 RML2016 格式的 pickle 字典, 供 Jetson 推理使用.

用法:
  python utils/convert_iq_to_pkl.py --input IQdata/ --output IQdata.pkl --frame_len 128

输出格式 (与 RML2016.10a_dict.pkl 一致):
  {(mod_label, snr): np.array(shape=(N, 2, 128), dtype=float32), ...}
"""

import argparse
import os
import re
import pickle
import numpy as np

# 调制类型名映射 (文件名 → 模型类别名)
MOD_NAME_MAP = {
    'qpsk': 'QPSK',
    'bpsk': 'BPSK',
    '8psk': '8PSK',
    '16qam': 'QAM16',
    'qam16': 'QAM16',
    'gfsk': 'GFSK',
    'cpfsk': 'CPFSK',
    'pam4': 'PAM4',
    'qam64': 'QAM64',
    'am-dsb': 'AM-DSB',
    'am-ssb': 'AM-SSB',
    'wbfm': 'WBFM',
}


def parse_filename(filename):
    """从 cal_{mod}_{snr}.iq 提取调制类型和 SNR.

    Returns: (mod_label, snr_int) 或 None
    """
    match = re.match(r'cal_(\S+)_(-?\d+)\.iq', filename)
    if not match:
        return None
    mod_str, snr_str = match.groups()
    mod_lower = mod_str.lower()
    mod_label = MOD_NAME_MAP.get(mod_lower, mod_str.upper())
    try:
        snr = int(snr_str)
    except ValueError:
        return None
    return mod_label, snr


# RML2016.10a 训练集幅度分布 (Median RMS)
_DATASET_RMS = 0.006151652429252863


def read_iq_file(filepath, frame_len=128, target_rms=_DATASET_RMS):
    """读取 GNU Radio .iq 文件, 做 DC 去除 + 幅度归一化后切帧.

    处理流程:
      1. 读取 complex64 interleaved 数据
      2. 每帧分别去除 DC 偏移 (I/Q 通道独立减均值)
      3. 每帧 RMS 归一化到 target_rms (对齐 RML2016.10a 训练分布)

    Returns: np.array (N, 2, frame_len) float32 — N 个完整的 128 帧
    """
    raw = np.fromfile(filepath, dtype=np.complex64)
    n_frames = len(raw) // frame_len
    if n_frames == 0:
        return np.array([], dtype=np.float32).reshape(0, 2, frame_len)

    # 截断到整数帧
    valid = raw[:n_frames * frame_len]

    # 拆分为帧
    frames = valid.reshape(n_frames, frame_len)  # (N, 128)

    # 提取 per-frame I/Q
    iq_i = np.real(frames).astype(np.float32)  # (N, 128)
    iq_q = np.imag(frames).astype(np.float32)  # (N, 128)

    # Per-frame DC 去除: 每帧 I/Q 独立减均值 (消除 LO 泄漏直流分量)
    dc_i = iq_i.mean(axis=1, keepdims=True)    # (N, 1)
    dc_q = iq_q.mean(axis=1, keepdims=True)    # (N, 1)
    iq_i = iq_i - dc_i
    iq_q = iq_q - dc_q

    # Per-frame RMS 归一化: 缩放到 RML2016.10a 训练集幅度分布
    rms = np.sqrt(np.mean(iq_i**2 + iq_q**2, axis=1, keepdims=True))  # (N, 1)
    rms = np.maximum(rms, 1e-8)  # 防止零除
    scale = target_rms / rms
    iq_i = iq_i * scale
    iq_q = iq_q * scale

    # 合并为 (N, 2, 128)
    iq = np.stack([iq_i, iq_q], axis=1)
    return iq


def convert(input_dir, output_path, frame_len=128, max_frames_per_bin=None,
            target_rms=_DATASET_RMS):
    """转换所有 .iq 文件为一个 pickle 字典.

    Args:
        input_dir:          IQdata/ 根目录
        output_path:        输出 pickle 路径
        frame_len:          每帧采样数 (IQFormer 默认 128)
        max_frames_per_bin: 每个 (mod, SNR) bin 最大帧数 (None=全部)
        target_rms:         归一化目标 RMS (默认: RML2016.10a 训练集值)
    """
    result = {}
    total_frames = 0
    file_count = 0

    for root, dirs, files in os.walk(input_dir):
        for fname in sorted(files):
            if not fname.endswith('.iq'):
                continue

            info = parse_filename(fname)
            if info is None:
                print(f'[SKIP] 无法解析文件名: {fname}')
                continue

            mod_label, snr = info
            filepath = os.path.join(root, fname)
            frames = read_iq_file(filepath, frame_len, target_rms)

            if len(frames) == 0:
                print(f'[SKIP] 空文件: {fname}')
                continue

            if max_frames_per_bin:
                frames = frames[:max_frames_per_bin]

            key = (mod_label, snr)
            result[key] = frames
            file_count += 1
            total_frames += len(frames)

            print(f'  [{file_count:3d}] {mod_label:8s} SNR={snr:>4d}dB  '
                  f'{len(frames):,} frames  ({fname})')

    print(f'\n总计: {file_count} 文件, {total_frames:,} 帧')
    print(f'调制类型: {sorted(set(k[0] for k in result.keys()))}')
    snrs = set(k[1] for k in result.keys())
    print(f'SNR 范围: {min(snrs)} ~ {max(snrs)} dB')

    # 保存
    with open(output_path, 'wb') as f:
        pickle.dump(result, f)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f'\n已保存: {output_path} ({size_mb:.1f} MB)')


def main():
    parser = argparse.ArgumentParser('IQ 录制文件 → RML2016 pickle 格式转换')
    parser.add_argument('--input', type=str, required=True,
                        help='IQdata/ 根目录路径')
    parser.add_argument('--output', type=str, default='IQdata.pkl',
                        help='输出 pickle 路径 (default: IQdata.pkl)')
    parser.add_argument('--frame-len', type=int, default=128,
                        help='每帧采样数 (default: 128)')
    parser.add_argument('--max-frames', type=int, default=None,
                        help='每个 (mod, SNR) 最大帧数 (default: 全部)')
    args = parser.parse_args()

    print(f'输入目录: {args.input}')
    print(f'输出文件: {args.output}')
    print(f'帧长:     {args.frame_len}')

    if not os.path.isdir(args.input):
        print(f'[ERROR] 目录不存在: {args.input}')
        return

    convert(args.input, args.output, args.frame_len, args.max_frames)


if __name__ == '__main__':
    main()
