"""
TensorRT 10.x inference class for IQFormer on Jetson AGX Orin.

Provides a clean Python API for loading the TRT engine and running inference.

Usage:
    from deploy.trt_inference import IQFormerTRT

    classifier = IQFormerTRT('save_models/.../model_fp16_bs1.engine')
    result = classifier.predict(iq_signal, stft_spectrogram)
    # result: {'class_id': 3, 'class_name': 'QPSK', 'logits': [...], 'latency_ms': 0.15}

TRT 10.x Compatibility:
    - Uses execute_async_v3 + set_tensor_address (TRT 10.x tensor-name API)
    - Does NOT use execute_async_v2 / bindings (removed in TRT 10.x)
    - Verified on Jetson AGX Orin: JetPack 6.1, TensorRT 10.3.0
"""

import os
import sys
import time
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class IQFormerTRT:
    """
    IQFormer TensorRT inference wrapper (TRT 10.x).

    Works on Jetson AGX Orin with TensorRT 10.3+ and CUDA.
    """

    CLASS_NAMES_10A = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
                       'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']
    CLASS_NAMES_10B = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
                       'QAM64', 'QPSK', 'AM-DSB', 'WBFM']

    def __init__(self, engine_path, class_names=None):
        """
        Args:
            engine_path: Path to .engine TensorRT engine file
            class_names: List of class name strings (default: RML2016.10a)
        """
        self.engine_path = engine_path
        self.class_names = class_names or self.CLASS_NAMES_10A
        self.num_classes = len(self.class_names)

        self.logger = None
        self.runtime = None
        self.engine = None
        self.context = None
        self.stream = None

        self.inputs = []
        self.outputs = []

        self._load_engine()

    def _load_engine(self):
        """Load TensorRT engine and create execution context (TRT 10.x API)."""
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        with open(self.engine_path, 'rb') as f:
            engine_data = f.read()
        self.engine = self.runtime.deserialize_cuda_engine(engine_data)
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        # Gather I/O tensor info (TRT 10.x tensor-name API)
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = self.engine.get_tensor_dtype(name)
            mode = self.engine.get_tensor_mode(name)

            size = trt.volume(shape) * dtype.itemsize if -1 not in shape else 0
            dev_ptr = cuda.mem_alloc(size) if size > 0 else None

            info = {'name': name, 'shape': tuple(shape), 'dtype': dtype,
                    'device_ptr': dev_ptr}

            if mode == trt.TensorIOMode.INPUT:
                self.inputs.append(info)
            else:
                vol = trt.volume(shape) if -1 not in shape else self.num_classes
                info['host_buf'] = cuda.pagelocked_empty(vol, dtype=np.float32)
                self.outputs.append(info)

        print(f'[TRT] Engine loaded: {self.engine_path}')
        print(f'[TRT] Inputs:  {[(i["name"], i["shape"]) for i in self.inputs]}')
        print(f'[TRT] Outputs: {[(o["name"], o["shape"]) for o in self.outputs]}')

    def _set_tensor_addresses(self):
        """Set tensor addresses for all inputs and outputs (TRT 10.x required)."""
        for inp in self.inputs:
            self.context.set_tensor_address(inp['name'], int(inp['device_ptr']))
        for out in self.outputs:
            self.context.set_tensor_address(out['name'], int(out['device_ptr']))

    def _ensure_device_buffer(self, info, required_size):
        """Re-allocate device buffer if current is too small."""
        import pycuda.driver as cuda
        if info['device_ptr'] is not None:
            if info['device_ptr'].__class__.__name__ == 'DeviceAllocation':
                current_size = int(info['device_ptr'])
            else:
                current_size = 0
        else:
            current_size = 0

        # pycuda mem_alloc doesn't expose size directly; always check via shape
        # For safety, always free and re-allocate if shape may have changed
        if info['device_ptr'] is not None:
            info['device_ptr'].free()
        info['device_ptr'] = cuda.mem_alloc(required_size)

    def predict(self, iq_signal, stft_spectrogram, return_latency=True):
        """
        Run inference on a single sample.

        Args:
            iq_signal:         numpy array (2, 128) float32 — IQ signal
            stft_spectrogram:  numpy array (1, 32, T) float32 — STFT spectrogram
            return_latency:    include latency measurement in result

        Returns:
            dict with 'class_id', 'class_name', 'logits', and optionally 'latency_ms'
        """
        import pycuda.driver as cuda

        # Prepare inputs with batch dim
        iq_batch = np.expand_dims(np.ascontiguousarray(iq_signal, dtype=np.float32), 0)
        stft_batch = np.expand_dims(np.ascontiguousarray(stft_spectrogram, dtype=np.float32), 0)

        # Build feed dict for set_input_shape
        feed = {'input_iq': iq_batch, 'input_stft': stft_batch}

        # Set input shapes and allocate buffers (TRT 10.x pattern)
        for inp in self.inputs:
            name = inp['name']
            data = feed[name]
            shape = tuple(data.shape)
            size = int(np.prod(shape)) * np.dtype(np.float32).itemsize

            self._ensure_device_buffer(inp, size)
            inp['shape'] = shape
            self.context.set_tensor_address(name, int(inp['device_ptr']))
            self.context.set_input_shape(name, shape)

            cuda.memcpy_htod_async(inp['device_ptr'], data, self.stream)

        for out in self.outputs:
            name = out['name']
            shape = tuple(self.context.get_tensor_shape(name))
            out['shape'] = shape
            vol = int(np.prod(shape))
            if out['host_buf'] is None or out['host_buf'].nbytes < vol * 4:
                out['host_buf'] = cuda.pagelocked_empty(vol, dtype=np.float32)
            self._ensure_device_buffer(out, vol * 4)
            self.context.set_tensor_address(name, int(out['device_ptr']))

        # Run inference (TRT 10.x: execute_async_v3, no bindings)
        t0 = time.perf_counter()
        self.context.execute_async_v3(self.stream.handle)
        self.stream.synchronize()
        latency = time.perf_counter() - t0

        # Copy output back
        out0 = self.outputs[0]
        cuda.memcpy_dtoh_async(out0['host_buf'][:int(np.prod(out0['shape']))],
                                out0['device_ptr'], self.stream)
        self.stream.synchronize()

        logits = out0['host_buf'][:out0['shape'][1]]
        class_id = int(np.argmax(logits))

        result = {
            'class_id': class_id,
            'class_name': self.class_names[class_id],
            'logits': logits.tolist(),
            'confidence': float(np.max(logits)),
        }
        if return_latency:
            result['latency_ms'] = latency * 1000

        return result

    def predict_batch(self, iq_batch, stft_batch):
        """Run inference on a batch."""
        import pycuda.driver as cuda

        iq_batch = np.ascontiguousarray(iq_batch, dtype=np.float32)
        stft_batch = np.ascontiguousarray(stft_batch, dtype=np.float32)
        batch_size = len(iq_batch)

        feed = {'input_iq': iq_batch, 'input_stft': stft_batch}

        for inp in self.inputs:
            name = inp['name']
            data = feed[name]
            shape = tuple(data.shape)
            size = int(np.prod(shape)) * np.dtype(np.float32).itemsize

            self._ensure_device_buffer(inp, size)
            inp['shape'] = shape
            self.context.set_tensor_address(name, int(inp['device_ptr']))
            self.context.set_input_shape(name, shape)

            cuda.memcpy_htod_async(inp['device_ptr'], data, self.stream)

        for out in self.outputs:
            name = out['name']
            shape = tuple(self.context.get_tensor_shape(name))
            out['shape'] = shape
            vol = int(np.prod(shape))
            if out['host_buf'] is None or out['host_buf'].nbytes < vol * 4:
                out['host_buf'] = cuda.pagelocked_empty(vol, dtype=np.float32)
            self._ensure_device_buffer(out, vol * 4)
            self.context.set_tensor_address(name, int(out['device_ptr']))

        self.context.execute_async_v3(self.stream.handle)
        self.stream.synchronize()

        out0 = self.outputs[0]
        cuda.memcpy_dtoh_async(out0['host_buf'][:int(np.prod(out0['shape']))],
                                out0['device_ptr'], self.stream)
        self.stream.synchronize()

        logits = out0['host_buf'][:batch_size]
        class_ids = np.argmax(logits, axis=1)

        return [{'class_id': int(cid),
                 'class_name': self.class_names[cid],
                 'confidence': float(logits[i, cid])}
                for i, cid in enumerate(class_ids)]

    def benchmark(self, num_warmup=50, num_runs=1000):
        """Benchmark inference latency and throughput (TRT 10.x)."""
        import pycuda.driver as cuda

        dummy_iq = np.random.randn(1, 2, 128).astype(np.float32)
        dummy_stft = np.random.randn(1, 1, 32, 128).astype(np.float32)
        feed = {'input_iq': dummy_iq, 'input_stft': dummy_stft}

        # Set shapes and allocate buffers once
        for inp in self.inputs:
            name = inp['name']
            data = feed[name]
            shape = tuple(data.shape)
            size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
            self._ensure_device_buffer(inp, size)
            inp['shape'] = shape
            self.context.set_tensor_address(name, int(inp['device_ptr']))
            self.context.set_input_shape(name, shape)

        for out in self.outputs:
            name = out['name']
            shape = tuple(self.context.get_tensor_shape(name))
            out['shape'] = shape
            vol = int(np.prod(shape))
            if out['host_buf'] is None or out['host_buf'].nbytes < vol * 4:
                out['host_buf'] = cuda.pagelocked_empty(vol, dtype=np.float32)
            self._ensure_device_buffer(out, vol * 4)
            self.context.set_tensor_address(name, int(out['device_ptr']))

        # Warmup
        for _ in range(num_warmup):
            for inp in self.inputs:
                cuda.memcpy_htod_async(inp['device_ptr'],
                                       feed[inp['name']], self.stream)
            self.context.execute_async_v3(self.stream.handle)
        self.stream.synchronize()

        # Measure
        latencies = []
        for _ in range(num_runs):
            for inp in self.inputs:
                cuda.memcpy_htod_async(inp['device_ptr'],
                                       feed[inp['name']], self.stream)

            t0 = time.perf_counter()
            self.context.execute_async_v3(self.stream.handle)
            self.stream.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

        latencies = np.array(latencies)
        print(f'\n[Benchmark] {num_runs} inferences (batch=1):')
        print(f'  Mean:   {np.mean(latencies):.3f} ms')
        print(f'  Median: {np.median(latencies):.3f} ms')
        print(f'  P99:    {np.percentile(latencies, 99):.3f} ms')
        print(f'  Min:    {np.min(latencies):.3f} ms')
        print(f'  FPS:    {1000 / np.mean(latencies):.0f}')
        return latencies

    def close(self):
        """Release CUDA resources."""
        self.context = None
        self.engine = None
        self.runtime = None


class IQFormerORT:
    """
    ONNX Runtime inference wrapper (no GPU required).
    Use this for verification on x86 before deploying to Jetson.
    """

    def __init__(self, onnx_path, class_names=None):
        import onnxruntime as ort

        self.class_names = class_names or IQFormerTRT.CLASS_NAMES_10A
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, sess_opts,
                                            providers=['CPUExecutionProvider'])
        self.input_names = [i.name for i in self.session.get_inputs()]

    def predict(self, iq_signal, stft_spectrogram):
        iq_batch = np.expand_dims(np.ascontiguousarray(iq_signal, dtype=np.float32), 0)
        stft_batch = np.expand_dims(np.ascontiguousarray(stft_spectrogram, dtype=np.float32), 0)

        t0 = time.perf_counter()
        logits = self.session.run(None, {
            self.input_names[0]: iq_batch,
            self.input_names[1]: stft_batch
        })[0][0]
        latency = time.perf_counter() - t0

        class_id = int(np.argmax(logits))
        return {
            'class_id': class_id,
            'class_name': self.class_names[class_id],
            'logits': logits.tolist(),
            'confidence': float(np.max(logits)),
            'latency_ms': latency * 1000
        }

    def benchmark(self, num_warmup=50, num_runs=1000):
        dummy_iq = np.random.randn(1, 2, 128).astype(np.float32)
        dummy_stft = np.random.randn(1, 1, 32, 128).astype(np.float32)

        for _ in range(num_warmup):
            self.session.run(None, {
                self.input_names[0]: dummy_iq,
                self.input_names[1]: dummy_stft
            })

        latencies = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            self.session.run(None, {
                self.input_names[0]: dummy_iq,
                self.input_names[1]: dummy_stft
            })
            latencies.append((time.perf_counter() - t0) * 1000)

        latencies = np.array(latencies)
        print(f'\n[Benchmark ONNX Runtime] {num_runs} inferences:')
        print(f'  Mean:   {np.mean(latencies):.3f} ms')
        print(f'  Median: {np.median(latencies):.3f} ms')
        print(f'  P99:    {np.percentile(latencies, 99):.3f} ms')
        return latencies


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser('IQFormer TRT Inference (TRT 10.x)')
    parser.add_argument('--engine', type=str, help='Path to .engine file (TensorRT)')
    parser.add_argument('--onnx', type=str, help='Path to .onnx model (for ORT mode)')
    parser.add_argument('--benchmark', action='store_true', help='Run benchmark')
    parser.add_argument('--num_runs', type=int, default=1000)
    args = parser.parse_args()

    if args.engine:
        classifier = IQFormerTRT(args.engine)
        if args.benchmark:
            classifier.benchmark(num_runs=args.num_runs)
        else:
            dummy_iq = np.random.randn(2, 128).astype(np.float32)
            dummy_stft = np.random.randn(1, 32, 128).astype(np.float32)
            result = classifier.predict(dummy_iq, dummy_stft)
            print(f'Prediction: {result}')
        classifier.close()

    elif args.onnx:
        classifier = IQFormerORT(args.onnx)
        if args.benchmark:
            classifier.benchmark(num_runs=args.num_runs)
        else:
            dummy_iq = np.random.randn(2, 128).astype(np.float32)
            dummy_stft = np.random.randn(1, 32, 128).astype(np.float32)
            result = classifier.predict(dummy_iq, dummy_stft)
            print(f'Prediction: {result}')
    else:
        parser.print_help()
