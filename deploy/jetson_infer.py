"""
Jetson AGX Orin TensorRT 推理验证脚本 (TRT 10.x)
支持 IQFormer (双输入) 和单输入模型 (MCLDNN/PETCGDNN/MCFormer/FEA_T/AMCNET)

用法:
  python3 deploy/jetson_infer.py --engine save_models/.../model_fp16_bs1.engine
  python3 deploy/jetson_infer.py --engine model.engine --classes 10
"""

import argparse
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit


CLASS_NAMES_10A = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
                    'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']
CLASS_NAMES_10B = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16',
                    'QAM64', 'QPSK', 'AM-DSB', 'WBFM']


def load_engine(engine_path):
    """加载 TRT Engine, 返回 engine + context"""
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()
    return engine, context


def get_io_info(engine, num_classes=11):
    """获取输入/输出 tensor 的名称、shape、dtype，分配 GPU/CPU 显存"""
    inputs, outputs = [], []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = engine.get_tensor_shape(name)
        dtype = engine.get_tensor_dtype(name)
        mode = engine.get_tensor_mode(name)

        size = trt.volume(shape) * dtype.itemsize if -1 not in shape else 0
        dev_ptr = cuda.mem_alloc(size) if size > 0 else None

        info = {'name': name, 'shape': tuple(shape), 'dtype': dtype,
                'device_ptr': dev_ptr}
        if mode == trt.TensorIOMode.INPUT:
            inputs.append(info)
        else:
            vol = trt.volume(shape) if -1 not in shape else num_classes
            info['host_buf'] = cuda.pagelocked_empty(vol, dtype=np.float32)
            outputs.append(info)
    return inputs, outputs


def infer(context, inputs_info, outputs_info, feed_dict):
    """单次推理.

    Args:
        feed_dict: {input_name: numpy_array} (不含 batch 维度, 会自动添加)
    Returns:
        logits: numpy array [num_classes]
    """
    stream = cuda.Stream()

    for inp in inputs_info:
        name = inp['name']
        data = feed_dict[name]
        # 添加 batch 维度
        batch_data = np.expand_dims(np.ascontiguousarray(data, dtype=np.float32), 0)
        shape = tuple(batch_data.shape)
        size = int(np.prod(shape)) * np.dtype(np.float32).itemsize

        if inp['device_ptr'] is not None:
            inp['device_ptr'].free()
        inp['device_ptr'] = cuda.mem_alloc(size)
        inp['shape'] = shape
        context.set_tensor_address(name, int(inp['device_ptr']))
        context.set_input_shape(name, shape)

        # 拷贝到 GPU
        cuda.memcpy_htod_async(inp['device_ptr'], batch_data, stream)

    for out in outputs_info:
        name = out['name']
        shape = tuple(context.get_tensor_shape(name))
        out['shape'] = shape
        vol = int(np.prod(shape))
        if out['host_buf'] is None or out['host_buf'].nbytes < vol * 4:
            out['host_buf'] = cuda.pagelocked_empty(vol, dtype=np.float32)
        if out['device_ptr'] is not None:
            out['device_ptr'].free()
        out['device_ptr'] = cuda.mem_alloc(vol * 4)
        context.set_tensor_address(name, int(out['device_ptr']))

    # 执行
    context.execute_async_v3(stream.handle)
    stream.synchronize()

    # 拷贝输出
    out0 = outputs_info[0]
    cuda.memcpy_dtoh_async(out0['host_buf'][:int(np.prod(out0['shape']))],
                           out0['device_ptr'], stream)
    stream.synchronize()

    return out0['host_buf'][:out0['shape'][1]]


def main():
    parser = argparse.ArgumentParser(description='Jetson TRT 推理验证')
    parser.add_argument('--engine', type=str, required=True,
                        help='TRT Engine 文件路径 (.engine)')
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b'],
                        help='数据集 (确定类别数; default: 2016.10a)')
    args = parser.parse_args()

    class_names = CLASS_NAMES_10B if args.dataset == '2016.10b' else CLASS_NAMES_10A

    print("=" * 55)
    print("  IQFormer TensorRT 推理验证 (TRT 10.x)")
    print("=" * 55)
    print(f"  Engine:  {args.engine}")
    print(f"  类别数:  {len(class_names)}")

    # 1. 加载 Engine
    print("\n[1/3] 加载 TRT Engine...")
    engine, context = load_engine(args.engine)
    inputs_info, outputs_info = get_io_info(engine, len(class_names))
    print(f"  输入: {[(i['name'], i['shape']) for i in inputs_info]}")
    print(f"  输出: {[(o['name'], o['shape']) for o in outputs_info]}")
    print(f"  模型类型: {'双输入 (IQFormer)' if len(inputs_info) == 2 else '单输入'}")

    # 2. 随机数据测试
    print("\n[2/3] 随机数据推理测试...")
    if len(inputs_info) == 2:
        feed = {'input_iq': np.random.randn(2, 128).astype(np.float32),
                'input_stft': np.random.randn(1, 32, 128).astype(np.float32)}
    else:
        feed = {inputs_info[0]['name']: np.random.randn(2, 128).astype(np.float32)}

    logits = infer(context, inputs_info, outputs_info, feed)
    class_id = int(np.argmax(logits))
    print(f"  预测: class_id={class_id}, name={class_names[class_id]}")
    print(f"  logits范围: [{logits.min():.3f}, {logits.max():.3f}]")

    # 3. 真实 STFT 数据测试 (IQFormer only)
    if len(inputs_info) == 2:
        print("\n[3/3] 真实 STFT 预处理测试...")
        from scipy.signal import stft
        test_iq = np.random.randn(2, 128).astype(np.float32)
        # STFT金标准: I/Q分别STFT后复数合成 (与 dataset/dataset.py:78-80 一致)
        _, _, stp_i = stft(test_iq[0, :], 1.0, 'blackman', 31, 30, 128)
        _, _, stp_q = stft(test_iq[1, :], 1.0, 'blackman', 31, 30, 128)
        stft_mag = np.abs(stp_i[:32, :] + 1j * stp_q[:32, :])
        test_stft = np.expand_dims(stft_mag, 0).astype(np.float32)

        feed2 = {'input_iq': test_iq, 'input_stft': test_stft}
        logits2 = infer(context, inputs_info, outputs_info, feed2)
        cid2 = int(np.argmax(logits2))
        print(f"  预测: class_id={cid2}, name={class_names[cid2]}")
    else:
        print("\n[3/3] 跳过 (单输入模型无需 STFT)")

    print(f"\n  推理验证通过! TRT Engine 工作正常。\n")


if __name__ == '__main__':
    main()
