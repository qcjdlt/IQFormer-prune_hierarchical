"""
单输入模型 剪枝+ONNX导出 统一CLI脚本
支持 MCLDNN / PETCGDNN / MCFormer / FEA_T / AMCNET

用法:
    python prune_and_export.py --model MCLDNN --weight save_models/.../weight.pt --prune_ratio 0.30
    python prune_and_export.py --model PETCGDNN --weight save_models/.../weight.pt --prune_ratio 0.30 --dataset 2016.10b
    python prune_and_export.py --model MCFormer --weight save_models/.../weight.pt --prune_ratio 0.30 --prune_type unstructured

IQFormer (双输入) 请使用 main.py:
    python main.py --database_choose 2016.10a --model_path ... --skip_train --export_onnx --skip_plot

产出:
    - 剪枝权重: <weight_dir>/weight_pruned_{u|s}_<ratio>.pt
    - ONNX模型:  <weight_dir>/model_pruned_{u|s}_<ratio>.onnx
"""

import argparse
import os
import sys

import torch
import torch.nn as nn

# ═══════════════════════════════════════════════════════════════════════════
# 模型注册表 (与 train_single.py 保持一致)
# ═══════════════════════════════════════════════════════════════════════════
MODEL_REGISTRY = {
    'MCLDNN': {
        'module': 'model.MCLDNN',
        'class': 'MCLDNN',
        'constructor': lambda num_classes: {
            'frame_length': 128, 'num_classes': num_classes
        },
        'input_shape': (1, 2, 128),   # IQ输入
    },
    'PETCGDNN': {
        'module': 'model.PETCGDNN',
        'class': 'PETCGDNN',
        'constructor': lambda num_classes: {
            'num_classes': num_classes, 'frame_length': 128
        },
        'input_shape': (1, 2, 128),
    },
    'MCFormer': {
        'module': 'model.MCFormer',
        'class': 'MCformer',
        'constructor': lambda num_classes: {
            'hidden_size': 32, 'kernel_size': 65, 'num_heads': 4,
            'num_classes': num_classes
        },
        'input_shape': (1, 2, 128),
    },
    'FEA_T': {
        'module': 'model.FEA_T128',
        'class': 'FEA_T',
        'constructor': lambda num_classes: {
            'num_class': num_classes, 'seq_length': 128,
            'patch_size': 16, 'layer_num': 8, 'dropout': 0.1
        },
        'input_shape': (1, 2, 128),
    },
    'AMCNET': {
        'module': 'model.AMCNET',
        'class': 'AMC_Net',
        'constructor': lambda num_classes: {
            'num_classes': num_classes, 'sig_len': 128,
            'extend_channel': 36, 'latent_dim': 512, 'num_heads': 2
        },
        'input_shape': (1, 2, 128),   # IQ输入 (非STFT)
    },
}

# 数据集类别数 (RML2016.10a=11, 2016.10b=10, 2019=26)
DATASET_CLASSES = {
    '2016.10a': 11,
    '2016.10b': 10,
    '2019': 26,
}


def build_model(model_name, num_classes):
    """根据注册表动态构造模型."""
    info = MODEL_REGISTRY[model_name]
    mod = __import__(info['module'], fromlist=[info['class']])
    model_cls = getattr(mod, info['class'])
    kwargs = info['constructor'](num_classes)
    return model_cls(**kwargs)


def main():
    parser = argparse.ArgumentParser(
        description='单输入模型剪枝 + ONNX导出',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  python prune_and_export.py --model MCLDNN --weight save_models/...MCLDNN/weight.pt --prune_ratio 0.30
  python prune_and_export.py --model FEA_T --weight save_models/...FEA_T/weight.pt --prune_ratio 0.30 --dataset 2016.10b
  python prune_and_export.py --model MCFormer --weight save_models/...MCFormer/weight.pt --prune_ratio 0.30 --no_onnx
        ''')

    parser.add_argument('--model', type=str, required=True,
                        choices=list(MODEL_REGISTRY.keys()),
                        help=f'模型名称: {list(MODEL_REGISTRY.keys())}')
    parser.add_argument('--weight', type=str, required=True,
                        help='模型权重文件路径 (如 save_models/.../weight.pt)')
    parser.add_argument('--prune_ratio', type=float, required=True,
                        help='剪枝比例 (0.0~1.0, 如 0.30)')
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b', '2019'],
                        help='数据集名称 (仅用于确定类别数, 默认2016.10a)')
    parser.add_argument('--prune_type', type=str, default='unstructured',
                        choices=['unstructured'],
                        help='剪枝类型 (单输入模型仅支持非结构化剪枝)')
    parser.add_argument('--no_onnx', action='store_true',
                        help='跳过ONNX导出 (仅做剪枝)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='计算设备 (cpu/cuda:0)')

    args = parser.parse_args()

    num_classes = DATASET_CLASSES[args.dataset]
    info = MODEL_REGISTRY[args.model]
    weight_dir = os.path.dirname(os.path.abspath(args.weight))

    # ── 1. 加载模型 ──────────────────────────────────────────────────────
    print(f'{"="*55}')
    print(f'  模型: {args.model} | 数据集: {args.dataset} ({num_classes}类)')
    print(f'  权重: {args.weight}')
    print(f'  剪枝: 非结构化 {args.prune_ratio:.0%}')
    print(f'{"="*55}')

    model = build_model(args.model, num_classes)
    state_dict = torch.load(args.weight, map_location='cpu')
    model.load_state_dict(state_dict)
    model = model.to(args.device)
    model.eval()

    orig_params = sum(p.numel() for p in model.parameters())
    print(f'原始参数: {orig_params:,}')

    # ── 2. 非结构化剪枝 ─────────────────────────────────────────────────
    from utils.prune import unstructured_prune, remove_pruning_reparam

    model = unstructured_prune(model, prune_ratio=args.prune_ratio, method='l1')
    model = remove_pruning_reparam(model)

    pruned_params = sum(p.numel() for p in model.parameters())
    print(f'剪枝后参数: {pruned_params:,} '
          f'(减少 {(1-pruned_params/orig_params)*100:.1f}%)')

    # ── 3. 保存剪枝权重 ─────────────────────────────────────────────────
    prune_type_char = 'u'  # unstructured
    pruned_name = f'weight_pruned_{prune_type_char}_{args.prune_ratio:.2f}.pt'
    pruned_path = os.path.join(weight_dir, pruned_name)
    torch.save(model.state_dict(), pruned_path)
    print(f'剪枝权重已保存: {pruned_path}')

    # ── 4. ONNX导出 ──────────────────────────────────────────────────────
    if not args.no_onnx:
        from utils.quantize_single import export_onnx_single

        input_shape = info['input_shape']
        onnx_name = f'model_pruned_{prune_type_char}_{args.prune_ratio:.2f}.onnx'
        onnx_path = os.path.join(weight_dir, onnx_name)

        print(f'导出ONNX: input_shape={input_shape} ...')
        export_onnx_single(model, onnx_path, input_shape=input_shape,
                           device=args.device, dynamic_batch=True)

        # 验证ONNX
        try:
            import onnx
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            print(f'ONNX验证通过: {onnx_path}')
        except ImportError:
            print(f'ONNX已保存: {onnx_path} (未装onnx库, 跳过验证)')
        except Exception as e:
            print(f'⚠ ONNX验证警告: {e}')

    print(f'{"="*55}')
    print(f'完成!')
    print(f'{"="*55}')


if __name__ == '__main__':
    main()
