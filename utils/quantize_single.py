"""
单输入模型 ONNX 导出 — 供 MCLDNN / PETCGDNN / MCFormer / FEA_T / AMCNET 使用.

用法:
    from utils.quantize_single import export_onnx_single
    export_onnx_single(model, 'mcldnn.onnx', input_shape=(1, 2, 128), device='cpu')

与 utils/quantize.py 的区别:
  - 单输入 (IQ 或 STFT)，非 IQFormer 的双输入 (IQ + STFT)
"""

import torch


def export_onnx_single(model, save_path, input_shape=(1, 2, 128), device='cpu',
                       input_name='input', output_name='output_class',
                       opset_version=13, dynamic_batch=True):
    """
    导出单输入模型为 ONNX 格式.

    Args:
        model:          单输入 PyTorch 模型
        save_path:      ONNX 保存路径
        input_shape:    输入 shape [batch, channels, length]
        device:         导出设备
        input_name:     ONNX 输入节点名
        output_name:    ONNX 输出节点名
        opset_version:  ONNX opset 版本
        dynamic_batch:  是否启用动态 batch
    """
    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(*input_shape, device=device)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            input_name: {0: 'batch_size'},
            output_name: {0: 'batch_size'},
        }

    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=[input_name],
        output_names=[output_name],
        dynamic_axes=dynamic_axes,
    )
    print(f'[ONNX导出] 模型已导出至: {save_path}')
