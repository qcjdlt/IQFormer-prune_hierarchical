"""
共享模型加载工具 — 自动适配剪枝后通道数变化的 IQFormer 权重,
并自动检测 IQFormer 变体 (tiny/small/medium).

用法:
    from utils.model_loader import load_model_robust, load_model_smart
    # 剪枝模型 (仅Conv1d通道变化)
    model, n_params, is_pruned = load_model_robust('2016.10a', 'weight_pruned_s_0.30.pt', 'cuda')
    # 通用入口 (自动检测变体+剪枝)
    model, n_params, is_pruned = load_model_smart('2016.10a', 'weight_tiny.pt', 'cuda')

load_model_robust: 仅适配 Conv1d 通道变化 (剪枝场景)
load_model_smart:   先检测变体类型, 再按正确架构加载 (覆盖剪枝+变体)
"""

import re
import torch
import torch.nn as nn

from model.IQFormer import IQFormer


# ═══════════════════════════════════════════════════════════════════════════════
# IQFormer 学生模型预设 (与 distill.py / compare_models.py / main.py 保持一致)
# ═══════════════════════════════════════════════════════════════════════════════
IQFORMER_STUDENT_CONFIGS = {
    'tiny':    {'embed_dims': [32, 32, 32], 'model_layers': [1, 1, 1], 'mlp_ratios': 2, 'drop_path_rate': 0.},
    'small':   {'embed_dims': [48, 48, 48], 'model_layers': [1, 2, 1], 'mlp_ratios': 3, 'drop_path_rate': 0.},
    'medium':  {'embed_dims': [64, 64, 64], 'model_layers': [2, 2, 1], 'mlp_ratios': 3, 'drop_path_rate': 0.},
}


# 数据集 → 模型配置映射 (与 compare_models.py / main.py 保持一致)
_MODEL_CONFIG = {
    '2016.10a': {'model_layers': [2, 3, 2], 'model_drop_path': 0.,  'num_classes': 11},
    '2016.10b': {'model_layers': [2, 3, 2], 'model_drop_path': 0.,  'num_classes': 10},
    '2019':     {'model_layers': [3, 3, 3], 'model_drop_path': 0.2, 'num_classes': 26},
}


def build_model(dataset_name):
    """按数据集构造标准 IQFormer (原始通道数)."""
    cfg = _MODEL_CONFIG[dataset_name]
    return IQFormer(
        cfg['model_layers'],
        embed_dims=[64, 64, 64],
        mlp_ratios=4,
        act_layer=nn.GELU,
        num_classes=cfg['num_classes'],
        down_patch_size=3, down_stride=2, down_pad=1,
        drop_rate=0.2,
        drop_path_rate=cfg['model_drop_path'],
        use_layer_scale=False,
        layer_scale_init_value=1e-5,
        fork_feat=False,
        vit_num=1,
    )


def _get_nested_module(model, dotted_path):
    """根据点号分隔路径在模型中定位子模块."""
    obj = model
    for part in dotted_path.split('.'):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def load_model_robust(dataset_name, weight_path, device):
    """加载 IQFormer 权重, 自动检测并适配剪枝导致的通道数变化.

    支持层级剪枝和原有剪枝:
      - Conv1d / Conv2d     → 动态重建 (通道数变化)
      - BatchNorm1d / 2d     → 动态重建 (num_features 变化)
      - nn.Linear            → 动态重建 (in/out_features 变化)
      - nn.Parameter (layer_scale) → 原地替换

    Args:
        dataset_name: '2016.10a' | '2016.10b' | '2019'
        weight_path:  .pt 权重文件路径
        device:       目标设备

    Returns:
        model:     已加载权重的 IQFormer 实例
        n_params:  参数量
        is_pruned: 是否检测到剪枝
    """
    state_dict = torch.load(weight_path, map_location='cpu')
    model = build_model(dataset_name)
    fresh_state = model.state_dict()

    # ── 收集所有 shape 不匹配的 key ──
    mismatched_keys = []
    for key, param in state_dict.items():
        if key not in fresh_state:
            continue
        if param.shape != fresh_state[key].shape:
            mismatched_keys.append(key)

    if not mismatched_keys:
        model.load_state_dict(state_dict)
        model = model.to(device)
        n_params = sum(p.numel() for p in model.parameters())
        return model, n_params, False

    # ── 分类: 模块参数 vs 独立 Parameter ──
    module_paths = set()
    param_keys = []  # 独立 Parameter 如 layer_scale

    for key in mismatched_keys:
        parts = key.split('.')
        # 尝试定位 module_path 指向的对象
        # LSTM 参数如 weight_ih_l0 → module_path = "patch_LSTM" → isinstance(LSTM, Module)
        # 独立 Parameter 如 layer_scale → module_path = "network.0.0" → setattr 替换参数
        for depth in range(len(parts) - 1, 0, -1):
            candidate_path = '.'.join(parts[:depth])
            try:
                obj = _get_nested_module(model, candidate_path)
            except (AttributeError, KeyError, IndexError):
                continue
            if isinstance(obj, nn.Module):
                module_paths.add(candidate_path)
                break
        else:
            param_keys.append(key)

    # 去重: 多个参数 key 可能指向同一模块
    module_paths = set(module_paths)

    print(f'  [自动适配] 检测到剪枝模型 '
          f'({len(module_paths)} 个模块 + {len(param_keys)} 个参数形状已变)')

    # ── 处理模块级替换 (Conv1d/2d, BatchNorm1d/2d, Linear) ──
    for module_path in sorted(module_paths):
        old_module = _get_nested_module(model, module_path)
        parts = module_path.split('.')
        parent_path = '.'.join(parts[:-1])
        attr_name = parts[-1]
        # 顶层模块 (如 "norm", "head"): parent 就是 model 自身
        parent = _get_nested_module(model, parent_path) if parent_path else model

        # 获取该模块在 state_dict 中的第一个 weight-like 参数
        # LSTM 参数命名不同 (weight_ih_l0), Conv/BN/Linear 统一用 .weight
        weight_key = module_path + '.weight'
        if weight_key not in state_dict:
            # 尝试 LSTM 命名: module.weight_ih_l0
            alt_key = module_path + '.weight_ih_l0'
            if alt_key in state_dict:
                weight_key = alt_key
            else:
                # 尝试找到任意以 module_path 开头的 weight 类 key
                for sk in state_dict:
                    if sk.startswith(module_path + '.weight'):
                        weight_key = sk
                        break
                else:
                    continue
        target_shape = state_dict[weight_key].shape
        orig_info = ''

        # ── Conv1d ──
        if isinstance(old_module, nn.Conv1d):
            out_ch, in_ch, ks = target_shape
            if old_module.groups == old_module.in_channels and old_module.groups > 1:
                # depthwise conv: weight = [out_ch, 1, ks]
                # in_ch 来自 target_shape[1]=1 (每组只有1个输入通道)
                # 实际 in_channels = out_channels = groups
                groups = out_ch
                in_ch = out_ch
            else:
                groups = old_module.groups
            new_mod = nn.Conv1d(
                in_channels=in_ch, out_channels=out_ch, kernel_size=ks,
                stride=old_module.stride, padding=old_module.padding,
                dilation=old_module.dilation, groups=groups,
                bias=old_module.bias is not None,
            )
            orig_info = f'{fresh_state[weight_key].shape[0]} -> {out_ch} ch'

        # ── Conv2d ──
        elif isinstance(old_module, nn.Conv2d):
            out_ch, in_ch, kh, kw = target_shape
            new_mod = nn.Conv2d(
                in_channels=in_ch, out_channels=out_ch,
                kernel_size=(kh, kw),
                stride=old_module.stride, padding=old_module.padding,
                dilation=old_module.dilation, groups=old_module.groups,
                bias=old_module.bias is not None,
            )
            orig_info = f'{fresh_state[weight_key].shape[0]} -> {out_ch} ch'

        # ── BatchNorm1d ──
        elif isinstance(old_module, nn.BatchNorm1d):
            new_mod = nn.BatchNorm1d(
                target_shape[0],
                eps=old_module.eps, momentum=old_module.momentum,
                affine=old_module.affine,
                track_running_stats=old_module.track_running_stats,
            )
            orig_info = f'{fresh_state[weight_key].shape[0]} -> {target_shape[0]}'

        # ── BatchNorm2d ──
        elif isinstance(old_module, nn.BatchNorm2d):
            new_mod = nn.BatchNorm2d(
                target_shape[0],
                eps=old_module.eps, momentum=old_module.momentum,
                affine=old_module.affine,
                track_running_stats=old_module.track_running_stats,
            )
            orig_info = f'{fresh_state[weight_key].shape[0]} -> {target_shape[0]}'

        # ── nn.Linear ──
        elif isinstance(old_module, nn.Linear):
            out_f, in_f = target_shape
            new_mod = nn.Linear(in_f, out_f, bias=old_module.bias is not None)
            orig_info = f'[{fresh_state[weight_key].shape[0]},{fresh_state[weight_key].shape[1]}] -> [{out_f},{in_f}]'

        # ── nn.LSTM ── (层级剪枝可能改变 hidden_size)
        elif isinstance(old_module, nn.LSTM):
            # 从 state_dict 反推 hidden_size: weight_hh 形状 [4*hidden, hidden]
            hh_key = module_path + '.weight_hh_l0'
            if hh_key in state_dict:
                hh_shape = state_dict[hh_key].shape  # [4*hidden, hidden]
                new_hidden = hh_shape[1]
                new_mod = nn.LSTM(
                    input_size=old_module.input_size,
                    hidden_size=new_hidden,
                    bidirectional=old_module.bidirectional,
                    num_layers=old_module.num_layers,
                    dropout=old_module.dropout if hasattr(old_module, 'dropout') else 0.,
                    batch_first=old_module.batch_first,
                )
                orig_info = f'hidden {old_module.hidden_size} -> {new_hidden}'
            else:
                continue

        else:
            continue  # 未知模块类型, 跳过

        setattr(parent, attr_name, new_mod)
        if orig_info:
            print(f'    {module_path}: {orig_info}')

    # ── 处理独立 Parameter (layer_scale 等) ──
    for key in param_keys:
        parts = key.split('.')
        parent_path = '.'.join(parts[:-1])
        param_name = parts[-1]
        parent = _get_nested_module(model, parent_path) if parent_path else model
        target = state_dict[key]
        old_shape = tuple(fresh_state[key].shape)
        new_shape = tuple(target.shape)
        setattr(parent, param_name, nn.Parameter(target.clone()))
        print(f'    {key}: Parameter {old_shape} -> {new_shape}')

    # ── 最终修正: 模块重建后仍可能有残余 Parameter mismatch ──
    # layer_scale 等直接挂在父模块上的 nn.Parameter 不触发模块级替换,
    # 但它们的 shape 随 dim 变化而变. 在 load_state_dict 前直接原地覆盖.
    fresh_after = model.state_dict()
    for key in list(state_dict.keys()):
        if key in fresh_after and state_dict[key].shape != fresh_after[key].shape:
            parts = key.split('.')
            parent_path = '.'.join(parts[:-1])
            pname = parts[-1]
            parent = _get_nested_module(model, parent_path) if parent_path else model
            target_tensor = state_dict[key]
            if hasattr(parent, pname):
                setattr(parent, pname, nn.Parameter(target_tensor.clone()))
                print(f'    {key}: Parameter {tuple(fresh_after[key].shape)} -> {tuple(target_tensor.shape)}')

    model.load_state_dict(state_dict)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    is_pruned = len(mismatched_keys) > 0
    return model, n_params, is_pruned


# ═══════════════════════════════════════════════════════════════════════════════
# 智能加载 — 自动检测标准/剪枝/变体 (tiny/small/medium)
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_model_variant(weight_path):
    """从权重路径自动检测 IQFormer 变体 (标准/tiny/small/medium).
    返回 config dict 或 None (标准模型).
    """
    path_lower = weight_path.lower()
    for variant in ['tiny', 'small', 'medium']:
        if f'iqformer_{variant}' in path_lower:
            return IQFORMER_STUDENT_CONFIGS[variant]
    return None


def _build_iqformer_variant(config, num_classes):
    """按配置构造 IQFormer 变体 (tiny/small/medium)."""
    return IQFormer(
        layers=config['model_layers'],
        embed_dims=config['embed_dims'],
        mlp_ratios=config['mlp_ratios'],
        act_layer=nn.GELU,
        num_classes=num_classes,
        down_patch_size=3, down_stride=2, down_pad=1,
        drop_rate=0.2,
        drop_path_rate=config.get('drop_path_rate', 0.),
        use_layer_scale=False,
        layer_scale_init_value=1e-5,
        fork_feat=False,
        vit_num=1,
    )


def load_model_smart(dataset_name, weight_path, device):
    """智能加载 IQFormer 模型: 自动检测标准/剪枝/变体(tiny/small/medium).

    这是推荐的通用入口:
      - 路径含 "IQFormer_tiny/small/medium" → 按变体配置构建+直接加载
      - 路径不含变体标识 → 委托 load_model_robust (Conv1d自动适配)

    Args:
        dataset_name: '2016.10a' | '2016.10b' | '2019'
        weight_path:  .pt 权重文件路径
        device:       目标设备

    Returns:
        model:     已加载权重的 IQFormer 实例
        n_params:  参数量
        is_pruned: 是否检测到剪枝 (变体模型返回 False)
    """
    variant_cfg = _detect_model_variant(weight_path)
    if variant_cfg is None:
        # 标准或剪枝模型 → load_model_robust (自动适配Conv1d通道)
        return load_model_robust(dataset_name, weight_path, device)

    # 变体模型 (tiny/small/medium) → 直接构建正确架构 + 加载权重
    num_classes = _MODEL_CONFIG[dataset_name]['num_classes']
    model = _build_iqformer_variant(variant_cfg, num_classes)
    state_dict = torch.load(weight_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  [自动检测] IQFormer 变体 (dims={variant_cfg["embed_dims"]}, layers={variant_cfg["model_layers"]})')
    return model, n_params, False
