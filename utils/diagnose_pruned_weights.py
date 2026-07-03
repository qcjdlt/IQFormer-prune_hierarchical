"""
诊断工具 — 检查剪枝权重文件是否有效.

用法:
    python utils/diagnose_pruned_weights.py --weight save_models/.../weight_pruned_s_0.30.pt --dataset 2016.10b
    python utils/diagnose_pruned_weights.py --weight save_models/.../weight_pruned_u_0.30.pt --dataset 2016.10b

检查项:
    1. state_dict 是否包含 weight_orig / weight_mask (prune reparam 未固化)
    2. Conv1d 通道数是否与原始模型一致 (结构化剪枝后应减小)
    3. 权重值范围是否合理 (全零/全NaN 表示异常)
    4. 分类头权重 shape 是否匹配 num_classes
"""
import argparse, sys, os
import torch
import numpy as np


def diagnose(weight_path, dataset_name):
    print(f'{"="*55}')
    print(f'  剪枝权重诊断: {os.path.basename(weight_path)}')
    print(f'  数据集: {dataset_name}')
    print(f'{"="*55}\n')

    # ── 加载 state_dict ──────────────────────────────────────────────
    try:
        sd = torch.load(weight_path, map_location='cpu')
    except Exception as e:
        print(f'❌ 无法加载权重文件: {e}')
        return False

    print(f'[1] State dict keys: {len(sd)} total')

    # ── 检查 1: 是否有 weight_orig / weight_mask ─────────────────────
    orig_keys = [k for k in sd if 'weight_orig' in k]
    mask_keys = [k for k in sd if 'weight_mask' in k]
    if orig_keys:
        print(f'❌ 发现 {len(orig_keys)} 个 weight_orig 键 — prune reparam 未固化!')
        print(f'   需在保存前调用 remove_pruning_reparam(model)')
        return False
    if mask_keys:
        print(f'⚠ 发现 {len(mask_keys)} 个 weight_mask 键')
    else:
        print(f'✅ 无 weight_orig/weight_mask — prune reparam 已固化')

    # ── 检查 2: Conv1d 通道数 ───────────────────────────────────────
    expected = {
        '2016.10a': {'num_classes': 11},
        '2016.10b': {'num_classes': 10},
        '2019':     {'num_classes': 26},
    }
    cfg = expected.get(dataset_name, expected['2016.10a'])
    num_classes = cfg['num_classes']

    pwconv1_keys = [k for k in sd if 'pwconv1.weight' in k and 'local_representation' not in k]
    print(f'\n[2] ConvEncoder_IQ.pwconv1 shapes:')
    for k in sorted(pwconv1_keys):
        shape = list(sd[k].shape)
        is_pruned = shape[0] < 256
        marker = ' ← 已剪枝' if is_pruned else ''
        print(f'    {k}: {shape}{marker}')

    # ── 检查 3: 权重值范围 ──────────────────────────────────────────
    print(f'\n[3] 权重值统计:')
    all_weights = []
    for k, v in sd.items():
        if 'weight' in k and 'num_batches_tracked' not in k:
            w = v.float()
            all_weights.append(w)

    if all_weights:
        all_w = torch.cat([w.flatten() for w in all_weights])
        zeros_pct = (all_w.abs() < 1e-8).float().mean().item() * 100
        nan_count = torch.isnan(all_w).sum().item()
        print(f'    总权重数: {all_w.numel():,}')
        print(f'    范围:     [{all_w.min().item():.6f}, {all_w.max().item():.6f}]')
        print(f'    均值:     {all_w.mean().item():.6f}')
        print(f'    标准差:   {all_w.std().item():.6f}')
        print(f'    零值比例: {zeros_pct:.2f}%')
        if nan_count > 0:
            print(f'❌ NaN 数量: {nan_count}')
            return False
        if zeros_pct > 90:
            print(f'⚠ 零值比例 >90% — 权重可能未正确微调')
        elif zeros_pct > 50:
            print(f'⚠ 零值比例较高 ({zeros_pct:.1f}%) — 非结构化剪枝正常表现')
        else:
            print(f'✅ 权重分布正常')

    # ── 检查 4: head 权重 shape ─────────────────────────────────────
    head_keys = [k for k in sd if 'head.weight' in k]
    if head_keys:
        head_shape = list(sd[head_keys[0]].shape)
        expected_head = [num_classes, 64]
        if head_shape == expected_head:
            print(f'\n[4] Head weight: {head_shape} ✅ (匹配 num_classes={num_classes})')
        else:
            print(f'\n[4] Head weight: {head_shape} ❌ (期望 {expected_head})')
            print(f'   num_classes 不匹配! 模型可能是在不同数据集上训练的')
            return False

    # ── 检查 5: 结构化剪枝后的参数统计 ──────────────────────────────
    total_params = sum(v.numel() for v in sd.values())
    # 原始 IQFormer ([2,3,2], embed_dims=[64,64,64]) 参数量约 355K
    orig_params = 354984
    reduction = (1 - total_params / orig_params) * 100
    print(f'\n[5] 参数量: {total_params:,} (vs 原始 {orig_params:,}, 减少 {reduction:.1f}%)')

    if reduction < 0.5:
        print(f'   ⚠ 参数量几乎未减少 — 可能是非结构化剪枝 (零值不减少参数计数)')
    elif reduction > 50:
        print(f'   ⚠ 参数减少超过50% — 剪枝率可能过高')

    print(f'\n{"="*55}')
    print(f'  诊断通过 ✅')
    print(f'{"="*55}')
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser('IQFormer 剪枝权重诊断')
    parser.add_argument('--weight', type=str, required=True, help='权重文件路径')
    parser.add_argument('--dataset', type=str, default='2016.10a',
                        choices=['2016.10a', '2016.10b', '2019'])
    args = parser.parse_args()

    if not os.path.exists(args.weight):
        sys.exit(f'文件不存在: {args.weight}')

    ok = diagnose(args.weight, args.dataset)
    sys.exit(0 if ok else 1)
