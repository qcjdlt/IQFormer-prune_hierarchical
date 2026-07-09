"""
Jetson AGX Orin TensorRT 精度验证脚本 (TRT 10.x)
用真实 RML2016.10a/b 数据集测试 TRT 推理精度, 按 per-SNR 汇总

支持 IQFormer (双输入) 和单输入模型 (MCLDNN/PETCGDNN/MCFormer/FEA_T/AMCNET)

用法:
  python3 deploy/jetson_accuracy.py --engine model_fp16_bs1.engine --data dataset/RML2016.10a_dict.pkl
  python3 deploy/jetson_accuracy.py --engine model.engine --data dataset/RML2016.10b.dat --dataset 2016.10b --max-samples 200
"""

import argparse
import pickle
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from scipy.signal import stft

from jetson_infer import load_engine, get_io_info, infer

CLASSES_10A = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
               'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']
CLASSES_10B = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
               'QPSK', 'AM-DSB', 'WBFM']


def compute_stft(iq):
    """STFT金标准: I/Q分别STFT后复数合成 → |STFT(I)+j*STFT(Q)|[:32,:]
    与 dataset/dataset.py:78-80 完全一致"""
    _, _, stp_i = stft(iq[0, :], 1.0, 'blackman', 31, 30, 128)
    _, _, stp_q = stft(iq[1, :], 1.0, 'blackman', 31, 30, 128)
    stft_mag = np.abs(stp_i[:32, :] + 1j * stp_q[:32, :])
    return np.expand_dims(stft_mag, 0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='Jetson TRT 精度验证')
    parser.add_argument('--engine', type=str, required=True,
                        help='TRT Engine 文件路径 (.engine)')
    parser.add_argument('--data', type=str, required=True,
                        help='RML2016 数据集路径 (.pkl 或 .dat)')
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b'],
                        help='数据集标识 (default: 2016.10a)')
    parser.add_argument('--max-samples', type=int, default=0,
                        help='最大测试样本数 (0=全部; default: 0)')
    parser.add_argument('--per-bin', type=int, default=100,
                        help='每个 (调制类型, SNR) bin 采样数 (default: 100)')
    args = parser.parse_args()

    class_names = CLASSES_10B if args.dataset == '2016.10b' else CLASSES_10A

    print("=" * 55)
    print("  IQFormer TRT 精度测试 (真实数据)")
    print("=" * 55)
    print(f"  Engine:  {args.engine}")
    print(f"  数据:    {args.data}")
    print(f"  类别数:  {len(class_names)}")

    # 加载 Engine
    print("\n[1/4] 加载 TRT Engine...")
    engine, context = load_engine(args.engine)
    inputs_info, outputs_info = get_io_info(engine, len(class_names))
    is_dual_input = len(inputs_info) == 2
    model_type = 'IQFormer (双输入)' if is_dual_input else '单输入模型'
    print(f"  模型类型: {model_type}")

    # 加载数据集
    print("\n[2/4] 加载数据集...")
    with open(args.data, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    # 统计 bin 数量
    snr_range = range(-20, 19, 2)
    snr_total = {k: 0 for k in snr_range}
    snr_correct = {k: 0 for k in snr_range}

    # 计算预期样本数
    valid_bins = [(mod, s) for (mod, s) in data.keys()
                  if mod in class_names and s in snr_range]
    expected_total = sum(min(len(data[(m, s)]), args.per_bin) for (m, s) in valid_bins)
    if args.max_samples > 0:
        expected_total = min(expected_total, args.max_samples)
    print(f"  有效 bins: {len(valid_bins)}, 预期样本: {expected_total}")

    # 推理
    print("\n[3/4] 推理中...")
    tested = 0
    rng = np.random.RandomState(42)
    for (label, snr), samples in data.items():
        if label not in class_names or snr not in snr_range:
            continue
        if args.max_samples > 0 and tested >= args.max_samples:
            break

        # 随机采样 (避免顺序偏差, IQdata 前几帧可能有录制暂态)
        n_take = min(args.per_bin, len(samples))
        indices = rng.choice(len(samples), size=n_take, replace=False)
        for idx in indices:
            if args.max_samples > 0 and tested >= args.max_samples:
                break

            iq = samples[idx].astype(np.float32)
            true_label = class_names.index(label)

            if is_dual_input:
                feed = {'input_iq': iq, 'input_stft': compute_stft(iq)}
            else:
                feed = {inputs_info[0]['name']: iq}

            logits = infer(context, inputs_info, outputs_info, feed)
            pred = int(np.argmax(logits))

            snr_total[snr] += 1
            if pred == true_label:
                snr_correct[snr] += 1
            tested += 1

            # 每 50 个样本报告进度
            if tested % 50 == 0:
                acc = sum(snr_correct.values()) / tested if tested > 0 else 0
                print(f"    {tested}/{expected_total} samples, "
                      f"running acc: {acc:.3f}")

    # 输出
    print(f"\n[4/4] 结果")
    print(f"  测试样本: {tested}")
    print(f"\n  {'SNR':>6s}  |  {'Accuracy':>10s}")
    print(f"  {'-'*22}")
    total_correct, total_all = 0, 0
    for snr in snr_range:
        if snr_total[snr] > 0:
            acc = snr_correct[snr] / snr_total[snr]
            bar = '█' * int(acc * 20)
            print(f"  {snr:>4d} dB  |  {acc:>10.4f}  {bar}  ({snr_correct[snr]}/{snr_total[snr]})")
        total_correct += snr_correct[snr]
        total_all += snr_total[snr]
    avg = total_correct / total_all if total_all > 0 else 0
    print(f"  {'─'*22}")
    print(f"  {'Avg':>6s}  |  {avg:>10.4f}  ({total_correct}/{total_all})")
    print(f"\n  精度测试完成。\n")


if __name__ == '__main__':
    main()
