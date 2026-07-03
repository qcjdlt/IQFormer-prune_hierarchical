"""
ONNX Runtime verification: compare PyTorch model output vs ONNX Runtime output.

Usage:
    python deploy/verify_onnx.py --onnx save_models/model_xxx/model.onnx --weight save_models/model_xxx/weight.pt
"""

import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import onnx
import onnxruntime as ort

from utils.model_loader import load_model_smart


def verify_onnx_model(onnx_path, weight_path, dataset='2016.10a', device='cpu',
                      num_tests=20, tolerance=1e-4):
    print(f'{"="*60}')
    print(f'  IQFormer ONNX → TensorRT 部署管线 — 第1步: ONNX验证')
    print(f'{"="*60}\n')

    # 1. Check ONNX model structure
    print('[1/4] Checking ONNX model structure...')
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(f'  ONNX model VALID (opset={onnx_model.opset_import[0].version})')

    for inp in onnx_model.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f'  Input:  {inp.name:15s} shape={shape}')
    for out in onnx_model.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f'  Output: {out.name:15s} shape={shape}')

    # 2. Load PyTorch model (自动适配剪枝后通道数)
    print('\n[2/4] Loading PyTorch model...')
    pt_model, n_params, is_pruned = load_model_smart(dataset, weight_path, device)
    pt_model.eval()
    pruned_tag = ' (pruned)' if is_pruned else ''
    print(f'  Model: IQFormer, {n_params:,} params{pruned_tag}')

    # 3. Create ONNX Runtime session
    print('\n[3/4] Creating ONNX Runtime session...')
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(onnx_path, sess_opts,
                                   providers=['CPUExecutionProvider'])
    print(f'  Providers: {session.get_providers()}')

    # 4. Accuracy comparison
    print(f'\n[4/4] Accuracy comparison ({num_tests} random samples, tol={tolerance})...')
    max_diffs = []
    pt_times = []
    ort_times = []

    for i in range(num_tests):
        dummy_iq = torch.randn(1, 2, 128, device=device)
        dummy_stft = torch.randn(1, 1, 32, 128, device=device)

        # PyTorch inference
        with torch.no_grad():
            t0 = time.perf_counter()
            pt_out = pt_model(dummy_iq, dummy_stft)
            pt_times.append(time.perf_counter() - t0)

        # ONNX Runtime inference
        ort_inputs = {
            'input_iq': dummy_iq.cpu().numpy(),
            'input_stft': dummy_stft.cpu().numpy()
        }
        t0 = time.perf_counter()
        ort_out = session.run(None, ort_inputs)[0]
        ort_times.append(time.perf_counter() - t0)

        diff = np.max(np.abs(pt_out.cpu().numpy() - ort_out))
        max_diffs.append(diff)

        if i == 0 or diff > tolerance:
            status = 'PASS' if diff < tolerance else 'FAIL'
            print(f'  [{status}] test {i:2d}: max_diff={diff:.8f}')

    avg_diff = np.mean(max_diffs)
    max_diff = np.max(max_diffs)
    avg_pt_ms = np.mean(pt_times) * 1000
    avg_ort_ms = np.mean(ort_times) * 1000

    print(f'\n{"─"*60}')
    print(f'  RESULTS')
    print(f'{"─"*60}')
    print(f'  Average max diff:     {avg_diff:.2e}')
    print(f'  Worst max diff:       {max_diff:.2e}')
    print(f'  Tolerance:            {tolerance}')
    print(f'  PyTorch avg latency:  {avg_pt_ms:.2f} ms')
    print(f'  ONNX RT avg latency:  {avg_ort_ms:.2f} ms')

    if max_diff < tolerance:
        print(f'\n  VERDICT: PASS — ONNX model matches PyTorch within tolerance.')
        print(f'  Ready for Step 2: TensorRT Engine build.\n')
        return True
    else:
        print(f'\n  VERDICT: FAIL — ONNX output diverges from PyTorch. Do NOT proceed to TensorRT.\n')
        return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser('IQFormer ONNX Verification')
    parser.add_argument('--onnx', type=str, required=True, help='Path to ONNX model (e.g. model_pruned_s_0.30.onnx)')
    parser.add_argument('--weight', type=str, required=True, help='Path to weight.pt or weight_pruned_{s|u}_<ratio>.pt')
    parser.add_argument('--dataset', type=str, default='2016.10a')
    parser.add_argument('--num_tests', type=int, default=20)
    parser.add_argument('--tol', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    verify_onnx_model(args.onnx, args.weight, args.dataset, args.device,
                      args.num_tests, args.tol)
