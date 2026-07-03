"""
Build TensorRT Engine from IQFormer ONNX model.

Supports FP32 / FP16 / INT8 precision modes.

Usage (on Jetson AGX Orin or x86 with TensorRT installed):
    python deploy/build_trt.py \
        --onnx save_models/model_xxx/model_pruned_s_0.30.onnx \
        --output model_pruned_s_0.30_fp16_dynamic.engine \
        --precision fp16

    python deploy/build_trt.py \
        --onnx save_models/model_xxx/model_pruned_s_0.30.onnx \
        --output model_pruned_s_0.30_int8_dynamic.engine \
        --precision int8 \
        --calib_data calib_data.npz

Notes:
  - TensorRT engine is hardware-specific. Build on the same device you deploy on.
  - FP16 requires Volta+ GPU architecture (Jetson AGX Orin: Ampere, supported).
  - INT8 calibration data must be representative of real input distribution.
  - Build time: ~30-60 seconds for IQFormer on Jetson AGX Orin.
  - ⚠ TRT 10.x: --explicitBatch removed, --workspace → --memPoolSize=workspace:N
"""

import argparse
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import onnx


def check_onnx_ops(onnx_path):
    """Check ONNX ops against TensorRT support matrix."""
    model = onnx.load(onnx_path)
    ops = set()
    for node in model.graph.node:
        ops.add(node.op_type)

    # TensorRT 8.6+ supported ops (subset relevant to IQFormer)
    trt_supported = {
        'Conv', 'BatchNormalization', 'Relu', 'Add', 'Mul', 'Div',
        'MatMul', 'Gemm', 'ReduceL2', 'ReduceSum', 'ReduceMean',
        'Concat', 'Reshape', 'Transpose', 'Squeeze', 'Unsqueeze',
        'Slice', 'Shape', 'Expand', 'Clip', 'Erf', 'LSTM',
        'GlobalAveragePool', 'Flatten',
    }

    unsupported = ops - trt_supported
    print(f'[ONNX Ops] Total unique: {len(ops)}')
    print(f'[ONNX Ops] TensorRT supported: {len(ops & trt_supported)}')
    if unsupported:
        print(f'[ONNX Ops] UNSUPPORTED: {unsupported}')
        print(f'  These may require custom plugins or CPU fallback.')
    else:
        print(f'[ONNX Ops] ALL ops supported by TensorRT.')
    return unsupported


def build_trt_engine(onnx_path, output_path, precision='fp16',
                     calib_data_path=None, max_batch_size=64,
                     max_workspace_size=1 << 30,  # 1GB
                     min_timing_iterations=2,
                     avg_timing_iterations=2):
    """
    Build TensorRT engine from ONNX model.

    Args:
        onnx_path:           Path to FP32 ONNX model
        output_path:         Output .engine path
        precision:           'fp32' | 'fp16' | 'int8'
        calib_data_path:     .npz file with 'iq' and 'stft' keys (required for INT8)
        max_batch_size:      Maximum batch size for dynamic batching
        max_workspace_size:  GPU memory for tactic selection (default 1GB)
    """
    try:
        import tensorrt as trt
    except ImportError:
        print('\n[ERROR] TensorRT not installed.')
        print('  Install: pip install tensorrt')
        print('  Or on Jetson: apt install nvidia-tensorrt')
        print('\n  Running in DRY-RUN mode — generating build script only.\n')
        _print_build_script(onnx_path, output_path, precision)
        return

    print(f'{"="*60}')
    print(f'  IQFormer TensorRT Engine Builder')
    print(f'  Precision: {precision.upper()}')
    print(f'{"="*60}\n')

    # 1. Check ONNX ops
    print('[1/5] Checking ONNX operator compatibility...')
    unsupported = check_onnx_ops(onnx_path)
    if unsupported:
        print('  WARNING: Unsupported ops may cause build failure.')

    # 2. Create builder
    print('\n[2/5] Creating TensorRT builder...')
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    print(f'  TensorRT version: {trt.__version__}')
    print(f'  Max batch size:   {max_batch_size}')

    # 3. Parse ONNX
    print(f'\n[3/5] Parsing ONNX model: {onnx_path}')
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print('  ERROR: Failed to parse ONNX model!')
            for i in range(parser.num_errors):
                print(f'    {parser.get_error(i)}')
            return
    print(f'  Layers: {network.num_layers}')
    print(f'  Inputs: {network.num_inputs}')
    print(f'  Outputs: {network.num_outputs}')

    # Print network I/O info
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        print(f'  Input[{i}]:  {inp.name} shape={inp.shape} dtype={inp.dtype}')
    for i in range(network.num_outputs):
        out = network.get_output(i)
        print(f'  Output[{i}]: {out.name} shape={out.shape} dtype={out.dtype}')

    # 4. Build config
    print(f'\n[4/5] Configuring builder for {precision.upper()}...')
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, max_workspace_size)

    # Precision flags
    if precision == 'fp16':
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print('  FP16: ENABLED (hardware supported)')
        else:
            print('  FP16: NOT supported on this hardware. Falling back to FP32.')

    elif precision == 'int8':
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            print('  INT8: ENABLED (hardware supported)')
        else:
            print('  INT8: NOT supported on this hardware. Falling back to FP32.')

        if calib_data_path and os.path.exists(calib_data_path):
            _setup_int8_calibrator(config, network, calib_data_path)
            print(f'  Calibrator: loaded from {calib_data_path}')
        else:
            print('  WARNING: No calibration data. INT8 may use random calibration.')
    else:
        print('  FP32: default precision')
        # Disable TF32 for full FP32 precision (TRT 10.x enables TF32 by default on Orin)
        # TF32 uses 10-bit mantissa vs FP32 23-bit, can cause accuracy loss on tiny models
        config.clear_flag(trt.BuilderFlag.TF32)
        print('  TF32: DISABLED (full FP32 mantissa)')

    # Optimization profiles for dynamic batch
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shape = inp.shape
        min_shape = [1 if d == -1 or d == 0 else d for d in shape]
        opt_shape = [max_batch_size // 4 if d == -1 or d == 0 else d for d in shape]
        max_shape = [max_batch_size if d == -1 or d == 0 else d for d in shape]
        profile.set_shape(inp.name, min_shape, opt_shape, max_shape)
        print(f'  Profile[{inp.name}]: min={min_shape} opt={opt_shape} max={max_shape}')
    config.add_optimization_profile(profile)

    # 5. Build engine
    print(f'\n[5/5] Building TensorRT engine (this may take 1-3 minutes)...')
    t0 = time.time()

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print('  ERROR: Engine build returned None.')
        return

    build_time = time.time() - t0
    print(f'  Build completed in {build_time:.1f}s')

    # Save engine
    with open(output_path, 'wb') as f:
        f.write(serialized_engine)
    engine_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f'\n  Engine saved: {output_path}')
    print(f'  Engine size:  {engine_size:.1f} MiB')
    print(f'\n  TensorRT engine READY for inference on this device.\n')


class IQFormerCalibrator(trt.IInt8EntropyCalibrator2):
    """INT8 entropy calibrator for IQFormer dual-input model."""

    def __init__(self, calib_data, batch_size=8, cache_file='calib_cache.bin'):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.calib_data = calib_data
        self.batch_size = batch_size
        self.cache_file = cache_file
        self.current_idx = 0

        # Pre-allocate device buffers
        self.device_iq = None
        self.device_stft = None

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_idx >= len(self.calib_data['iq']):
            return None

        end_idx = min(self.current_idx + self.batch_size, len(self.calib_data['iq']))
        batch_iq = self.calib_data['iq'][self.current_idx:end_idx]
        batch_stft = self.calib_data['stft'][self.current_idx:end_idx]

        # Pad to batch_size if needed
        actual_batch = len(batch_iq)
        if actual_batch < self.batch_size:
            pad_iq = np.zeros((self.batch_size - actual_batch, *batch_iq.shape[1:]), dtype=np.float32)
            pad_stft = np.zeros((self.batch_size - actual_batch, *batch_stft.shape[1:]), dtype=np.float32)
            batch_iq = np.concatenate([batch_iq, pad_iq], axis=0)
            batch_stft = np.concatenate([batch_stft, pad_stft], axis=0)

        self.current_idx = end_idx
        return [np.ascontiguousarray(batch_iq), np.ascontiguousarray(batch_stft)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, 'rb') as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, 'wb') as f:
            f.write(cache)


def _setup_int8_calibrator(config, network, calib_data_path):
    """Set up INT8 calibrator using provided calibration data."""
    data = np.load(calib_data_path)
    calib_data = {'iq': data['iq'], 'stft': data['stft']}
    n_samples = len(calib_data['iq'])
    print(f'  Calibration samples: {n_samples}')

    calibrator = IQFormerCalibrator(calib_data, batch_size=min(8, n_samples))
    config.int8_calibrator = calibrator


def _print_build_script(onnx_path, output_path, precision):
    """Print equivalent trtexec command for manual execution (TRT 10.x syntax).
    Commands are single-line format for Jetson terminal compatibility (no \\ continuation)."""
    fp_flag = '--fp16' if precision == 'fp16' else '--int8' if precision == 'int8' else ''
    no_tf32 = '--noTF32' if precision == 'fp32' else ''
    print(f'  Equivalent trtexec commands (TRT 10.x, single-line for Jetson):\n')
    # Static batch=1 (default, no --minShapes/--optShapes/--maxShapes needed)
    shapes_flag = '--minShapes=input_iq:1x2x128,input_stft:1x1x32x128 --optShapes=input_iq:16x2x128,input_stft:16x1x32x128 --maxShapes=input_iq:64x2x128,input_stft:64x1x32x128'
    # Print commands as single lines
    flags = ' '.join(filter(None, [fp_flag, no_tf32]))
    print(f'  # Static batch=1 (recommended for IQFormer ONNX):')
    print(f'  trtexec --onnx={onnx_path} --saveEngine={output_path} {flags} --memPoolSize=workspace:1024 --verbose')
    print(f'  ')
    print(f'  # Dynamic batch (if ONNX supports dynamic axes):')
    print(f'  trtexec --onnx={onnx_path} --saveEngine={output_path} {shapes_flag} {flags} --memPoolSize=workspace:1024 --verbose')
    if precision == 'int8':
        print(f'  ')
        print(f'  # INT8 requires calibration data:')
        print(f'  trtexec --onnx={onnx_path} --saveEngine={output_path} --int8 --calib=calib_data.npz --memPoolSize=workspace:1024 --verbose')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('IQFormer TensorRT Engine Builder')
    parser.add_argument('--onnx', type=str, required=True, help='Path to FP32 ONNX model')
    parser.add_argument('--output', type=str, default='model.engine', help='Output .engine path')
    parser.add_argument('--precision', type=str, default='fp16',
                        choices=['fp32', 'fp16', 'int8'])
    parser.add_argument('--calib_data', type=str, default=None, help='Path to calib_data.npz (INT8 only)')
    parser.add_argument('--max_batch_size', type=int, default=64)
    parser.add_argument('--workspace', type=int, default=1024, help='GPU workspace in MiB')
    args = parser.parse_args()

    build_trt_engine(
        args.onnx, args.output, args.precision,
        args.calib_data, args.max_batch_size,
        args.workspace << 20
    )
