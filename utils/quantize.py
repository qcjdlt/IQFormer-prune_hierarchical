"""
ONNX导出模块 — 导出FP32模型供FPGA工具链 (Vitis AI / OpenVINO) 做后续INT8编译

FPGA部署流程:
  PyTorch FP32 → ONNX → vai_q_onnx calibrate → vai_q_onnx quantize → XIR → vai_c_compiler → .xmodel

注意:
  - 此模块只做FP32 ONNX导出, 不做PyTorch端INT8量化
  - IQFormer的eager-mode静态量化与模型架构不兼容 (LSTM/Attention/残差)
  - INT8编译由Vitis AI工具链在ONNX模型上完成
"""

import torch


def export_to_onnx(model, save_path, input_shape_iq=(1, 2, 128),
                    input_shape_stft=(1, 1, 32, 128), device='cpu',
                    static_batch=False):
    """导出FP32模型为ONNX格式.

    Args:
        model:           FP32 IQFormer模型
        save_path:       ONNX保存路径
        input_shape_iq:  IQ输入shape [batch, 2, 128]
        input_shape_stft:STFT输入shape [batch, 1, 32, T]
        device:          导出设备 (默认CPU)
        static_batch:    True=静态batch, False=动态batch (默认)
    """
    model = model.to(device)
    model.eval()
    model.zero_grad(set_to_none=True)

    dummy_iq = torch.randn(*input_shape_iq, device=device)
    dummy_stft = torch.randn(*input_shape_stft, device=device)

    if static_batch:
        dynamic_axes = None
        tag = ' (静态batch)'
    else:
        dynamic_axes = {
            'input_iq': {0: 'batch_size'},
            'input_stft': {0: 'batch_size'},
            'output_class': {0: 'batch_size'}
        }
        tag = ' (动态batch)'

    torch.onnx.export(
        model,
        (dummy_iq, dummy_stft),
        save_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=['input_iq', 'input_stft'],
        output_names=['output_class'],
        dynamic_axes=dynamic_axes
    )
    print(f'[ONNX导出] FP32模型已导出至: {save_path}{tag}')


if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from model.IQFormer import IQFormer
    import torch.nn as nn

    model = IQFormer([2, 3, 2], embed_dims=[64, 64, 64],
                     mlp_ratios=4, act_layer=nn.GELU, num_classes=11,
                     down_patch_size=3, down_stride=2, down_pad=1,
                     drop_rate=0.2, drop_path_rate=0.,
                     use_layer_scale=False, layer_scale_init_value=1e-5,
                     fork_feat=False, vit_num=1)

    print(f'FP32参数: {sum(p.numel() for p in model.parameters()):,}')

    export_to_onnx(model, 'iqformer_test.onnx')
    print('ONNX导出测试完成')
