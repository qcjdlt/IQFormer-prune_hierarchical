"""
Full benchmark: PyTorch vs ONNX Runtime vs TensorRT

Usage (PC):
    python deploy/benchmark.py --onnx save_models/model_xxx/model_pruned_s_0.30.onnx --weight save_models/model_xxx/weight.pt

Usage (Jetson AGX Orin):
    python deploy/benchmark.py --trt save_models/.../model_pruned_s_0.30_fp16_dynamic.engine
"""

import argparse
import os
import sys
import time
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CLASSES_10A = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
               'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']


def benchmark_pytorch(weight_path, dataset='2016.10a', device='cpu',
                      num_warmup=50, num_runs=1000):
    """Benchmark PyTorch model."""
    from utils.model_loader import load_model_smart

    model, n_params, is_pruned = load_model_smart(dataset, weight_path, device)
    model.eval()
    pruned_tag = ' (pruned)' if is_pruned else ''

    dummy_iq = torch.randn(1, 2, 128, device=device)
    dummy_stft = torch.randn(1, 1, 32, 128, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_iq, dummy_stft)
        if device == 'cuda':
            torch.cuda.synchronize()

    # Benchmark
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = model(dummy_iq, dummy_stft)
            if device == 'cuda':
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    latencies = np.array(latencies)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'\n[PyTorch]  {n_params:,} params{pruned_tag}, device={device}')
    print(f'  Mean:   {np.mean(latencies):.3f} ms')
    print(f'  Median: {np.median(latencies):.3f} ms')
    print(f'  P99:    {np.percentile(latencies, 99):.3f} ms')
    print(f'  FPS:    {1000/np.mean(latencies):.0f}')
    return latencies


def benchmark_onnxruntime(onnx_path, num_warmup=50, num_runs=1000):
    """Benchmark ONNX Runtime."""
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(onnx_path, sess_opts,
                                   providers=['CPUExecutionProvider'])

    input_names = [i.name for i in session.get_inputs()]
    dummy_iq = np.random.randn(1, 2, 128).astype(np.float32)
    dummy_stft = np.random.randn(1, 1, 32, 128).astype(np.float32)
    inputs = {input_names[0]: dummy_iq, input_names[1]: dummy_stft}

    # Warmup
    for _ in range(num_warmup):
        _ = session.run(None, inputs)

    # Benchmark
    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = session.run(None, inputs)
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies = np.array(latencies)
    print(f'\n[ONNX RT] provider={session.get_providers()[0]}')
    print(f'  Mean:   {np.mean(latencies):.3f} ms')
    print(f'  Median: {np.median(latencies):.3f} ms')
    print(f'  P99:    {np.percentile(latencies, 99):.3f} ms')
    print(f'  FPS:    {1000/np.mean(latencies):.0f}')
    return latencies


def benchmark_tensorrt(engine_path, num_warmup=50, num_runs=1000):
    """Benchmark TensorRT engine."""
    from deploy.trt_inference import IQFormerTRT

    classifier = IQFormerTRT(engine_path)
    try:
        latencies = classifier.benchmark(num_warmup, num_runs)
    finally:
        classifier.close()
    return latencies


def benchmark_accuracy(onnx_path, weight_path, data_path,
                       dataset='2016.10a', max_samples=500):
    """Compare PyTorch vs ONNX Runtime accuracy on real test data."""
    import torch
    import onnxruntime as ort
    from utils.model_loader import load_model_smart

    print(f'\n{"="*60}')
    print(f'  Accuracy Comparison: PyTorch vs ONNX Runtime')
    print(f'{"="*60}')

    # Load test data
    import pickle

    classes = CLASSES_10A if dataset == '2016.10b' else CLASSES_10A[:11] if dataset == '2016.10a' else CLASSES_10A
    if dataset == '2016.10b':
        classes = CLASSES_10A[:10]

    print(f'  [1/5] Loading dataset: {os.path.basename(data_path)} ...', end=' ', flush=True)
    with open(data_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    # 统计有效 bins (仅目标调制类型)
    valid_bins = [(ml, s) for (ml, s) in data.keys()
                  if ml in classes]
    print(f'OK ({len(valid_bins)} modulation×SNR bins)')

    # Load models (use shared smart loader for pruned + variant support)
    print(f'  [2/5] Loading PyTorch model ...', end=' ', flush=True)
    model, _, _ = load_model_smart(dataset, weight_path, 'cpu')
    model.eval()
    print('OK')

    print(f'  [3/5] Loading ONNX Runtime session ...', end=' ', flush=True)
    session = ort.InferenceSession(onnx_path,
                                   providers=['CPUExecutionProvider'])
    input_names = [i.name for i in session.get_inputs()]
    print('OK')

    # Test
    print(f'  [4/5] Running accuracy comparison (max_samples={max_samples}) ...')
    from scipy.signal import stft
    pt_correct = 0
    ort_correct = 0
    total = 0
    max_abs_diff = 0.0
    bin_count = 0          # 已处理的 (mod, snr) bin 数
    total_bins = min(len(valid_bins), max_samples // 5 + 1)
    last_report_pct = -1   # 上次报告进度百分比

    for (mod_label, snr), samples in data.items():
        if mod_label not in classes:
            continue
        if total >= max_samples:
            break

        bin_count += 1
        n_samples = min(len(samples), 5)
        bin_correct_pt = 0
        bin_correct_ort = 0

        # 随机采样 (避免顺序偏差, 录制初期可能有暂态)
        indices = np.random.RandomState(42 + bin_count).choice(
            len(samples), size=n_samples, replace=False)
        for idx in indices:
            if total >= max_samples:
                break

            iq = samples[idx].astype(np.float32)
            # STFT金标准: I/Q分别STFT后复数合成 → |STFT(I)+j*STFT(Q)|[:32,:]
            # (与 dataset/dataset.py:78-80 完全一致)
            _, _, stp_i = stft(iq[0, :], 1.0, 'blackman', 31, 30, 128)
            _, _, stp_q = stft(iq[1, :], 1.0, 'blackman', 31, 30, 128)
            stft_mag = np.abs(stp_i[:32, :] + 1j * stp_q[:32, :])
            stft_spec = np.expand_dims(stft_mag, 0).astype(np.float32)

            true_label = classes.index(mod_label)

            # PyTorch
            iq_t = torch.from_numpy(iq).unsqueeze(0)
            stft_t = torch.from_numpy(stft_spec).unsqueeze(0)
            with torch.no_grad():
                pt_logits = model(iq_t, stft_t).numpy()[0]

            # ONNX RT
            ort_logits = session.run(None, {
                input_names[0]: iq_t.numpy(),
                input_names[1]: stft_t.numpy()
            })[0][0]

            diff = np.max(np.abs(pt_logits - ort_logits))
            max_abs_diff = max(max_abs_diff, diff)

            if np.argmax(pt_logits) == true_label:
                pt_correct += 1
                bin_correct_pt += 1
            if np.argmax(ort_logits) == true_label:
                ort_correct += 1
                bin_correct_ort += 1
            total += 1

        # 每个调制 bin 完成后报告 + 每完成10%报告整体进度
        pct = int(bin_count / total_bins * 100) if total_bins > 0 else 100
        if pct // 10 > last_report_pct // 10 or bin_count % 10 == 0 or bin_count == total_bins:
            print(f'    [{bin_count:3d}/{total_bins} bins] {mod_label:6s} @ SNR={snr:>4d}dB  '
                  f'acc: {bin_correct_pt}/{n_samples}={bin_correct_pt/n_samples*100:.0f}%  '
                  f'(running: {pt_correct}/{total}={pt_correct/total*100:.1f}%)')
            last_report_pct = pct

    # 最终结果
    print(f'\n  [5/5] RESULTS')
    print(f'  {"─"*56}')
    print(f'  Test samples:     {total}')
    print(f'  PyTorch acc:      {pt_correct/total*100:.2f}% ({pt_correct}/{total})')
    print(f'  ONNX RT acc:      {ort_correct/total*100:.2f}% ({ort_correct}/{total})')
    print(f'  Acc match:        {pt_correct == ort_correct} (identical predictions)')
    print(f'  Max logit diff:   {max_abs_diff:.6e}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('IQFormer Full Benchmark')
    parser.add_argument('--onnx', type=str, help='Path to ONNX model (e.g. model_pruned_s_0.30.onnx)')
    parser.add_argument('--weight', type=str, help='Path to weight.pt (PyTorch)')
    parser.add_argument('--trt', type=str, help='Path to .engine file (TensorRT)')
    parser.add_argument('--data', type=str, default='dataset/RML2016.10a_dict.pkl')
    parser.add_argument('--dataset', type=str, default='2016.10a')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--num_runs', type=int, default=1000)
    parser.add_argument('--accuracy', action='store_true',
                        help='Run accuracy comparison (not just latency)')
    args = parser.parse_args()

    print(f'{"="*60}')
    print(f'  IQFormer Deployment Benchmark')
    print(f'{"="*60}')

    # Latency benchmarks
    results = {}

    if args.weight and os.path.exists(args.weight):
        try:
            results['pytorch'] = benchmark_pytorch(
                args.weight, args.dataset, args.device,
                num_runs=args.num_runs)
        except Exception as e:
            print(f'[PyTorch]  SKIP — {e}')

    if args.onnx and os.path.exists(args.onnx):
        try:
            results['onnxruntime'] = benchmark_onnxruntime(
                args.onnx, num_runs=args.num_runs)
        except Exception as e:
            print(f'[ONNX RT]  SKIP — {e}')

    if args.trt and os.path.exists(args.trt):
        try:
            results['tensorrt'] = benchmark_tensorrt(
                args.trt, num_runs=args.num_runs)
        except Exception as e:
            print(f'[TensorRT] SKIP — {e}')

    # Accuracy comparison
    if args.accuracy and args.onnx and args.weight and args.data:
        benchmark_accuracy(args.onnx, args.weight, args.data, args.dataset)

    # Summary
    if results:
        print(f'\n{"="*60}')
        print(f'  BENCHMARK SUMMARY (batch=1, avg of {args.num_runs} runs)')
        print(f'{"="*60}')
        for name, lats in results.items():
            print(f'  {name:15s}: {np.mean(lats):.3f} ms  |  P99: {np.percentile(lats, 99):.3f} ms  |  FPS: {1000/np.mean(lats):.0f}')
