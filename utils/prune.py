"""
剪枝工具模块 — 用于IQFormer模型的轻量化

功能：
  1. BN L1正则化 — 在训练loss中添加BN权重L1正则, 推动通道稀疏化 (Network Slimming)
  2. 结构化通道剪枝 — 对ConvEncoder_IQ的hidden_dim和FCN的hidden_features膨胀维度进行剪枝
  3. 全局非结构化剪枝 — 基于权重大小的逐权重剪枝
  4. 剪枝永久化 — 移除torch.nn.utils.prune的reparameterization, 固化剪枝结果

设计原则：
  - 只剪枝膨胀维度(hidden_dim/hidden_features), 不触碰残差连接的主通道(dim)
  - ConvEncoder_IQ.pwconv1/pwconv2 的 hidden_dim 可安全剪枝 (残差走dim通道)
  - FCN.fc1/fc2 的 hidden_features 可安全剪枝
  - LocalRepresentation 无可剪枝膨胀维度 (pwconv1 in=out=dim)

Author: 量化剪枝修改
"""

import copy
import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune
import numpy as np
from tqdm import tqdm


def compute_bn_l1_loss(model):
    """
    【修改点】计算模型中所有BatchNorm层weight的L1范数之和, 用于Network Slimming稀疏训练
    在训练循环中调用: total_loss = ce_loss + lambda_bn * compute_bn_l1_loss(model)

    Args:
        model: IQFormer模型实例
    Returns:
        l1_sum: 所有BN层weight绝对值的累加
    """
    l1_sum = 0.0
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            l1_sum += module.weight.abs().sum()
    return l1_sum


# ─── 结构化剪枝：膨胀维度通道剪枝 ─────────────────────────────────────────────

def _get_expansion_importance(module, method='l2'):
    """
    计算膨胀维度的通道重要性分数 (基于L1或L2范数)

    对于ConvEncoder_IQ: pwconv1.weight shape = [hidden_dim, dim, 1]
      重要性 = pwconv1每个输出通道的L2范数
    对于FCN: fc1.weight shape = [hidden_features, in_features, 1]
      重要性 = fc1每个输出通道的L2范数

    Args:
        module: ConvEncoder_IQ 或 FCN 模块
        method: 'l1' 或 'l2'
    Returns:
        importance: (hidden_dim,) 的重要性分数数组
    """
    if hasattr(module, 'pwconv1'):
        weight = module.pwconv1.weight.data  # [hidden_dim, dim, 1]
    elif hasattr(module, 'fc1'):
        weight = module.fc1.weight.data      # [hidden_features, in_features, 1]
    else:
        return None

    if method == 'l2':
        importance = weight.pow(2).sum(dim=[1, 2]).sqrt().cpu().numpy()
    else:
        importance = weight.abs().sum(dim=[1, 2]).cpu().numpy()
    return importance


def structured_prune_hidden_dim(model, prune_ratio=0.3):
    """
    【修改点】结构化剪枝：对ConvEncoder_IQ的hidden_dim和FCN的hidden_features进行通道剪枝

    安全分析：
      ConvEncoder_IQ: 残差连接 x = input + dropout(layer_scale * x)
                      剪枝pwconv1的输出/pwconv2的输入通道不影响残差维度(dim)
      FCN:            无残差连接, 直接剪枝hidden_features

    Args:
        model:  IQFormer模型实例
        prune_ratio: 剪枝比例 (0.0 ~ 1.0)
    Returns:
        pruned_model: 剪枝后的模型
        prune_info:   各模块剪枝信息字典
    """
    pruned_model = copy.deepcopy(model)
    prune_info = {}

    for name, module in pruned_model.named_modules():
        # ── 处理 ConvEncoder_IQ: 剪枝 pwconv1(输出) 和 pwconv2(输入) 的 hidden_dim ──
        if module.__class__.__name__ == 'ConvEncoder_IQ':
            importance = _get_expansion_importance(module, method='l2')
            if importance is None:
                continue

            hidden_dim = importance.shape[0]
            num_prune = max(1, int(hidden_dim * prune_ratio))

            # 找出重要性最低的通道索引
            keep_idx = np.argsort(importance)[num_prune:]  # 保留最重要的
            keep_idx = sorted(keep_idx)
            keep_idx_tensor = torch.tensor(keep_idx, device=module.pwconv1.weight.device)

            # 剪枝 pwconv1: Conv1d(dim, hidden_dim, 1) → Conv1d(dim, new_dim, 1)
            old_weight_1 = module.pwconv1.weight.data  # [hidden_dim, dim, 1]
            old_bias_1 = module.pwconv1.bias.data if module.pwconv1.bias is not None else None
            new_weight_1 = old_weight_1[keep_idx_tensor, :, :]
            new_bias_1 = old_bias_1[keep_idx_tensor] if old_bias_1 is not None else None

            module.pwconv1.out_channels = len(keep_idx)
            module.pwconv1.weight = nn.Parameter(new_weight_1)
            module.pwconv1.bias = nn.Parameter(new_bias_1) if new_bias_1 is not None else None

            # 剪枝 pwconv2: Conv1d(hidden_dim, dim, 1) → Conv1d(new_dim, dim, 1)
            old_weight_2 = module.pwconv2.weight.data  # [dim, hidden_dim, 1]
            old_bias_2 = module.pwconv2.bias.data if module.pwconv2.bias is not None else None
            new_weight_2 = old_weight_2[:, keep_idx_tensor, :]
            new_bias_2 = old_bias_2  # bias shape = [dim] 不变

            module.pwconv2.in_channels = len(keep_idx)
            module.pwconv2.weight = nn.Parameter(new_weight_2)
            module.pwconv2.bias = nn.Parameter(new_bias_2) if new_bias_2 is not None else None

            prune_info[name] = {
                'type': 'ConvEncoder_IQ',
                'original_hidden': hidden_dim,
                'pruned_hidden': len(keep_idx),
                'prune_ratio': prune_ratio
            }

        # ── 处理 FCN: 剪枝 fc1(输出) 和 fc2(输入) 的 hidden_features ──
        elif module.__class__.__name__ == 'FCN':
            importance = _get_expansion_importance(module, method='l2')
            if importance is None:
                continue

            hidden_features = importance.shape[0]
            num_prune = max(1, int(hidden_features * prune_ratio))

            keep_idx = np.argsort(importance)[num_prune:]
            keep_idx = sorted(keep_idx)
            keep_idx_tensor = torch.tensor(keep_idx, device=module.fc1.weight.device)

            # fc1: Conv1d(in_features, hidden_features, 1) → Conv1d(in_features, new_dim, 1)
            old_w1 = module.fc1.weight.data
            old_b1 = module.fc1.bias.data if module.fc1.bias is not None else None
            module.fc1.out_channels = len(keep_idx)
            module.fc1.weight = nn.Parameter(old_w1[keep_idx_tensor, :, :])
            module.fc1.bias = nn.Parameter(old_b1[keep_idx_tensor]) if old_b1 is not None else None

            # fc2: Conv1d(hidden_features, out_features, 1) → Conv1d(new_dim, out_features, 1)
            old_w2 = module.fc2.weight.data
            old_b2 = module.fc2.bias.data if module.fc2.bias is not None else None
            module.fc2.in_channels = len(keep_idx)
            module.fc2.weight = nn.Parameter(old_w2[:, keep_idx_tensor, :])
            module.fc2.bias = nn.Parameter(old_b2) if old_b2 is not None else None

            prune_info[name] = {
                'type': 'FCN',
                'original_hidden': hidden_features,
                'pruned_hidden': len(keep_idx),
                'prune_ratio': prune_ratio
            }

    return pruned_model, prune_info


# ─── 非结构化剪枝 ───────────────────────────────────────────────────────────

def unstructured_prune(model, prune_ratio=0.3, method='l1'):
    """
    【修改点】全局非结构化剪枝: 按权重大小移除最不重要的单个权重连接

    适用场景: 不想改变模型结构, 仅压缩权重矩阵
    注意: FPGA上非结构化稀疏无法有效加速, 主要用于模型体积压缩

    Args:
        model:      IQFormer模型实例
        prune_ratio: 剪枝比例
        method:     'l1' 或 'l2' (范数选择)
    Returns:
        pruned_model: 剪枝后模型
    """
    pruned_model = copy.deepcopy(model)

    # 收集所有可剪枝的参数
    params_to_prune = []
    for name, module in pruned_model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            # 跳过stem层(太小)和head层(分类精度敏感)
            if 'stem' in name.lower() or 'head' in name.lower():
                continue
            params_to_prune.append((module, 'weight'))

    # 全局剪枝 (按所有参数中最小的一部分统一移除)
    torch_prune.global_unstructured(
        params_to_prune,
        pruning_method=torch_prune.L1Unstructured if method == 'l1' else torch_prune.LnStructured,
        amount=prune_ratio,
    )

    # 统计稀疏度
    total = 0
    zeros = 0
    for module, _ in params_to_prune:
        mask = getattr(module, 'weight_mask', None)
        if mask is not None:
            total += mask.numel()
            zeros += (mask == 0).sum().item()

    sparsity = zeros / total if total > 0 else 0
    print(f'[非结构化剪枝] 全局稀疏度: {sparsity:.2%} ({zeros}/{total})')

    return pruned_model


def remove_pruning_reparam(model):
    """
    【修改点】固化剪枝: 移除PyTorch剪枝的mask, 将weight_orig * weight_mask永久化为weight

    在剪枝后和导出前调用, 将mask固化到权重中
    """
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            if hasattr(module, 'weight_orig'):
                torch_prune.remove(module, 'weight')
    return model


# ─── 剪枝信息汇总 ───────────────────────────────────────────────────────────

def print_prune_summary(original_model, pruned_model):
    """
    【修改点】打印剪枝前后模型的参数量对比
    """
    orig_params = sum(p.numel() for p in original_model.parameters())
    pruned_params = sum(p.numel() for p in pruned_model.parameters())

    print(f'\n{"="*55}')
    print(f'  剪枝结果汇总')
    print(f'{"="*55}')
    print(f'  原始参数:  {orig_params:>12,}')
    print(f'  剪枝后:    {pruned_params:>12,}')
    print(f'  减少:      {orig_params - pruned_params:>12,} ({(1-pruned_params/orig_params)*100:.1f}%)')
    print(f'{"="*55}\n')


if __name__ == '__main__':
    # 测试剪枝功能
    import sys
    sys.path.insert(0, '.')
    from model.IQFormer import IQFormer

    model = IQFormer([2,3,2], embed_dims=[64,64,64],
                     mlp_ratios=4, act_layer=nn.GELU, num_classes=11,
                     down_patch_size=3, down_stride=2, down_pad=1,
                     drop_rate=0.2, drop_path_rate=0.,
                     use_layer_scale=False, layer_scale_init_value=1e-5,
                     fork_feat=False, vit_num=1)

    print('原始模型参数:', sum(p.numel() for p in model.parameters()))

    # 测试结构化剪枝
    pruned, info = structured_prune_hidden_dim(model, prune_ratio=0.3)
    print_prune_summary(model, pruned)

    # 测试非结构化剪枝
    pruned_u = unstructured_prune(model, prune_ratio=0.3)
