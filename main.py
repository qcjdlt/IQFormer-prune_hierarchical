import argparse
import os
import pickle
import h5py
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from torch.optim.lr_scheduler import ReduceLROnPlateau
from dataset.dataset import RMLgeneral, RMLval, RMLtest
import numpy as np
from torch.utils.data import DataLoader
from model.IQFormer import IQFormer
import torch
from torch import nn
from tensorboardX import SummaryWriter

# IQFormer 小型化变体预设 (与 compare_models.py / distill.py 保持一致)
# main.py 在检测到 --model_path 指向变体权重时自动使用对应架构
_IQFORMER_VARIANT_CONFIGS = {
    'tiny':    {'embed_dims': [32, 32, 32], 'layers': [1, 1, 1], 'mlp_ratios': 2, 'drop_path_rate': 0.},
    'small':   {'embed_dims': [48, 48, 48], 'layers': [1, 2, 1], 'mlp_ratios': 3, 'drop_path_rate': 0.},
    'medium':  {'embed_dims': [64, 64, 64], 'layers': [2, 2, 1], 'mlp_ratios': 3, 'drop_path_rate': 0.},
}


def _detect_model_variant(weight_path):
    """从权重路径检测 IQFormer 变体 (tiny/small/medium). 返回 config dict 或 None."""
    import re
    if not weight_path:
        return None
    path_lower = weight_path.lower()
    for variant in ['tiny', 'small', 'medium']:
        if re.search(rf'iqformer[_\-.]+{variant}', path_lower):
            return _IQFORMER_VARIANT_CONFIGS[variant]
    return None

import matplotlib
matplotlib.use('Agg')  # 无头服务器后端，必须在 import pyplot 之前
import matplotlib.pyplot as plt
from utils.traintest import train_epoch, val_epoch
# 【修改点】导入剪枝工具模块 + ONNX导出 — 轻量化部署
from utils.prune import (compute_bn_l1_loss,
                         structured_prune_hidden_dim,
                         unstructured_prune,
                         remove_pruning_reparam,
                         print_prune_summary)
from utils.quantize import export_to_onnx
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
# plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def plot_confusion_matrix(cm, database, SNR, labels=[], save_dir='.'):
    plt.figure(figsize=(10, 10))
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='.2f', xticklabels=labels, yticklabels=labels, cbar=False,
                square=True,
                annot_kws={"fontsize": 20})
    plt.title(database+' SNR='+str(SNR)+'dB')
    plt.xticks(fontsize=20, rotation=45)
    plt.yticks(fontsize=20, rotation=0)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'{database}_{SNR}.pdf'), bbox_inches='tight', dpi=450)
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser('RML SMY model')
    # Dataset
    parser.add_argument('--database_path', type=str, default="./dataset")
    parser.add_argument('--database_choose', type=str, default="2016.10a")
    # Hyperparameters
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--minSNR', type=int, default=-20) # 2016 -20-18 2018 -20-30
    parser.add_argument('--maxSNR', type=int, default=18)
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--eval_batch_size', type=int, default=400)
    parser.add_argument('--num_epochs', type=int, default=60)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--loss', type=str, default='CCE', help='Cross Entropy Loss')

    # model
    parser.add_argument('--seed', type=int, default=1234,
                        help='random seed (default: 1234)')
    parser.add_argument('--model_path', type=str,
                        default=None, help='Model checkpoint')
    parser.add_argument('--skip_train', action='store_true', default=False,
                        help='跳过完整训练循环 (加载预训练模型后直接进入剪枝/测试); '
                             '仅测试已有模型推荐用 test_model.py')
    parser.add_argument('--comment', type=str, default='IQFormer',
                        help='Comment to describe the saved model')

    # 【修改点】剪枝相关参数 — 模型轻量化步骤1
    parser.add_argument('--do_prune', action='store_true', default=False,
                        help='启用结构化通道剪枝 (减少模型参数量)')
    parser.add_argument('--prune_ratio', type=float, default=0.3,
                        help='剪枝比例 (0.0~1.0), 作用于ConvEncoder的hidden_dim和FCN的hidden_features')
    parser.add_argument('--prune_type', type=str, default='structured',
                        choices=['structured', 'unstructured'],
                        help='剪枝类型: structured=膨胀维度通道剪枝 / unstructured=全局权重剪枝')
    parser.add_argument('--bn_lambda', type=float, default=0.0001,
                        help='BN L1正则化系数 (Network Slimming稀疏训练), 仅structured模式生效')

    # ONNX导出 (FP32模型, 供Vitis AI等FPGA工具链做后续INT8编译)
    parser.add_argument('--finetune_epochs', type=int, default=None,
                        help='剪枝后微调轮数 (默认: 结构化20, 非结构化12; 之前默认5轮不足)')
    parser.add_argument('--static_batch', action='store_true', default=False,
                        help='导出静态batch ONNX (不设dynamic_axes, 固定batch=1)')
    parser.add_argument('--export_onnx', action='store_true', default=False,
                        help='导出FP32 ONNX模型到模型保存目录, 供FPGA工具链使用')

    # 可视化控制
    parser.add_argument('--skip    t', action='store_true', default=False,
                        help='跳过混淆矩阵和t-SNE可视化 (服务器无显示器或快速实验时使用)')

    if not os.path.exists('save_models'):
        os.mkdir('save_models')

    if not os.path.exists('logs'):
        os.mkdir('logs')
    args = parser.parse_args()

    # define model saving path
    # ═══════════════════════════════════════════════════════════════════════
    # 【修改点】路径派生规则:
    #   model_save_path — 权重/ONNX 保存目录 (剪枝权重与原始权重共存)
    #   log_tag          — 日志目录名 (追加剪枝后缀, 避免不同剪枝率互相覆盖)
    #
    #   (a) --model_path + --skip_train → 以权重所在目录为基准
    #   (b) --do_prune (无外部model_path) → log_tag 追加剪枝后缀, model_save_path 不变
    #   (c) 标准训练 → 由数据集+超参数+comment生成
    # ═══════════════════════════════════════════════════════════════════════
    if args.model_path and args.skip_train:
        # 外部权重模式: 以权重文件所在目录为基准
        weight_dir = os.path.dirname(os.path.abspath(args.model_path))
        model_save_path = weight_dir
        log_tag = os.path.basename(weight_dir)
        print(f'[外部权重模式] model_save_path={model_save_path}')
    else:
        # CLI参数模式: 由训练超参数生成
        model_tag = 'model_{}_{}_{}_{}'.format(args.database_choose, args.num_epochs, args.batch_size, args.lr)
        if args.comment:
            model_tag = model_tag + '_{}'.format(args.comment)
        model_save_path = os.path.join('save_models', model_tag)
        log_tag = model_tag
        # 剪枝模式下 log_tag 追加剪枝后缀, 避免不同剪枝率的测试结果互相覆盖
        # (model_save_path 不变 — 剪枝权重与原始权重放在同一目录, 文件名已区分)
        if args.do_prune and args.skip_train:
            type_tag = 's' if args.prune_type == 'structured' else 'u'
            log_tag = f'{model_tag}_pruned_{type_tag}_{args.prune_ratio:.2f}'

    # set model save directory
    os.makedirs(model_save_path, exist_ok=True)

    # GPU device
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print('Device: {}'.format(device))

    # Load dataset
    train_dataset = [[],[],[]]
    val_dataset = [[],[],[]]
    test_dataset = [[],[],[]]
    if args.database_choose == '2019':
        classes = ['BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', '64PSK', '4QAM', '8QAM', '16QAM', '32QAM', 
                   '64QAM', '128QAM', '256QAM', '2FSK', '4FSK', '8FSK', '16FSK', '4PAM', '8PAM', '16PAM', 'AM-DSB', 
                   'AM-DSB-SC', 'AM-USB', 'AM-LSB', 'FM', 'PM']
        with h5py.File(os.path.join(args.database_path, 'HisarMod2019train.h5')) as h5file:
            train = h5file['samples'][:]
            train_label = h5file['labels'][:]
            SNR_tr = h5file['snr'][:]
            h5file.close()
        snr_idx = np.where((SNR_tr>= args.minSNR) & (SNR_tr<= args.maxSNR))[0]
        print(train.shape)
        print('train_index_lenth:',len(snr_idx))
        train = train[snr_idx]
        train_label = train_label[snr_idx]
        SNR_tr = SNR_tr[snr_idx]
        train, val, train_label, val_label, SNR_tr, SNR_va = train_test_split(train, train_label, SNR_tr, test_size=args.test_size,
                                                                            random_state=233,
                                                                            stratify=list(zip(train_label,SNR_tr)))
        with h5py.File(os.path.join(args.database_path, 'HisarMod2019test.h5')) as h5file:
            test = h5file['samples'][:]
            test_label = h5file['labels'][:]
            SNR_te = h5file['snr'][:]
            h5file.close()
        snr_idx = np.where((SNR_te>= args.minSNR) & (SNR_te<= args.maxSNR))[0]
        print('test_index_lenth:',len(snr_idx))
        test = test[snr_idx]
        test_label = test_label[snr_idx]
        SNR_te = SNR_te[snr_idx]
        train_dataset = RMLgeneral(train,train_label,SNR_tr)
        val_dataset = RMLval(val,val_label,SNR_va)
        test_dataset = RMLtest(test,test_label,SNR_te)
    else: 
        if args.database_choose[-1] == 'a':
            with open(os.path.join(args.database_path, 'RML2016.10a_dict.pkl'), 'rb') as f:
                data = pickle.load(f, encoding='latin1')
            classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']
        else:
            classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'AM-DSB',
                    'WBFM']
            with open(os.path.join(args.database_path, 'RML2016.10b.dat'), 'rb') as f:
                data = pickle.load(f, encoding='latin1')
        train_dataset = [[],[],[]]
        val_dataset = [[],[],[]]
        test_dataset = [[],[],[]]
        for item in data.items():
            (label, SNR), samples = item
            if SNR < args.minSNR or SNR > args.maxSNR or label not in classes:
                continue
            labels = np.full(len(samples), classes.index(label))
            SNR = np.full(len(samples), SNR)
            X, x, Y, y, SNR_tr, SNR_te = train_test_split(samples, labels, SNR, test_size=args.test_size,
                                                        random_state=233,
                                                        stratify=labels)
            train, val, train_label, val_label, SNR_tr, SNR_va = train_test_split(X, Y, SNR_tr, test_size=0.25,
                                                                                random_state=233,
                                                                                stratify=Y)
            train_dataset[0].extend(train)
            train_dataset[1].extend(train_label)
            train_dataset[2].extend(SNR_tr)
            val_dataset[0].extend(val)
            val_dataset[1].extend(val_label)
            val_dataset[2].extend(SNR_va)
            test_dataset[0].extend(x)
            test_dataset[1].extend(y)
            test_dataset[2].extend(SNR_te)
        train_dataset = RMLgeneral(np.array(train_dataset[0]),np.array(train_dataset[1]),np.array(train_dataset[2]))
        val_dataset = RMLtest(np.array(val_dataset[0]),np.array(val_dataset[1]),np.array(val_dataset[2]))
        test_dataset = RMLtest(np.array(test_dataset[0]),np.array(test_dataset[1]),np.array(test_dataset[2]))
    print(f'train_size:{len(train_dataset)}\tval_size:{len(val_dataset)}\t')
    # Training Dataloader
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    # Testing Dataloader
    val_loader = DataLoader(
        val_dataset, batch_size=args.eval_batch_size, shuffle=False, drop_last=False)
    del train_dataset
    del val_dataset
    del test_dataset  # 测试阶段已移至 test_model.py, 此处仅释放内存
    if args.database_choose == '2016.10b':
        num_classes = 10
    elif args.database_choose == '2019':
        num_classes = 26
    else:
        num_classes = 11
    # criterion
    criterion = nn.CrossEntropyLoss()

    # ═══════════════════════════════════════════════════════════════════════════
    # 模型构建 / 加载
    #   - 有 --model_path: 使用 load_model_smart() 自动处理
    #     标准/剪枝/层级剪枝/变体(tiny/small/medium) 所有权重类型
    #   - 无 --model_path: 构建标准 IQFormer 从头训练
    # ═══════════════════════════════════════════════════════════════════════════
    if args.model_path:
        # 使用共享加载工具, 自动检测变体+适配剪枝通道数变化
        from utils.model_loader import load_model_smart
        model, total_params, is_pruned = load_model_smart(
            args.database_choose, args.model_path, device)
        model = model.to(device)
        print(f'Model loaded : {args.model_path}')
        print(f'{total_params:,} total parameters.')
        if is_pruned:
            print(f'  (pruned model detected — channel counts auto-adapted)')
    else:
        # 从头训练: 检测路径中的变体标识 (用于蒸馏后路径判断)
        _variant_cfg = _detect_model_variant(args.model_path) if args.model_path else None
        if _variant_cfg:
            print(f'[自动检测] IQFormer 变体: '
                  f'dims={_variant_cfg["embed_dims"]}  layers={_variant_cfg["layers"]}  '
                  f'mlp_ratios={_variant_cfg["mlp_ratios"]}')
            model = IQFormer(
                _variant_cfg['layers'],
                embed_dims=_variant_cfg['embed_dims'],
                mlp_ratios=_variant_cfg['mlp_ratios'],
                act_layer=nn.GELU,
                num_classes=num_classes,
                down_patch_size=3, down_stride=2, down_pad=1,
                drop_rate=0.2,
                drop_path_rate=_variant_cfg.get('drop_path_rate', 0.),
                use_layer_scale=False, layer_scale_init_value=1e-5,
                fork_feat=False,
                vit_num=1,
            )
        elif args.database_choose in ['2016.10a','2016.10b']:
            model = IQFormer([2,3,2], embed_dims=[64,64,64],
                    mlp_ratios=4,
                    act_layer=nn.GELU,
                    num_classes=num_classes,
                    down_patch_size=3, down_stride=2, down_pad=1,
                    drop_rate=0.2, drop_path_rate=0.,
                    use_layer_scale=False, layer_scale_init_value=1e-5,
                    fork_feat=False,
                    vit_num=1,)
        else:
            model = IQFormer([3,3,3], embed_dims=[64,64,64],
                mlp_ratios=4,
                act_layer=nn.GELU,
                num_classes=num_classes,
                down_patch_size=3, down_stride=2, down_pad=1,
                drop_rate=0.2, drop_path_rate=0.2,
                use_layer_scale=False, layer_scale_init_value=1e-5,
                fork_feat=False,
                vit_num=1,)
        model = model.to(device)
        total_params = sum(p.numel() for p in model.parameters())
        is_pruned = False
        print(f'{total_params:,} total parameters.')
    total_trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad)
    print(f'{total_trainable_params:,} training parameters.')
    # 【修改点】记录原始参数量, 用于剪枝后对比
    _orig_param_count = total_params
    # AdamW optimizer + scheduler
    optimizer1 = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer1, 'min', factor=0.5, patience=3, min_lr=5e-5)

    # 当用户加载预训练模型且只需做剪枝时, 提示可以跳过完整训练
    if args.model_path and args.do_prune and not args.skip_train:
        print('\n  \033[33m[提示] 检测到 --model_path 与 --do_prune 同时使用.')
        print(f'  当前将执行完整的 {args.num_epochs} 轮训练后再做剪枝.')
        print(f'  如果只想对已有模型做剪枝, 请加上 --skip_train 参数.\033[0m\n')

    # Training and testing
    if not args.skip_train:
        epochs_without_improvement = 0
        patience = 10
        num_epochs = args.num_epochs
        writer = SummaryWriter('logs/{}'.format(log_tag))
        for epoch in range(num_epochs):
            # 【修改点】传入bn_lambda: 剪枝模式下对BN权重施加L1正则化, 推动通道稀疏
            train_loss, train_ACC, train_true, train_pred = train_epoch(
                epoch, train_loader, model, args.minSNR,
                args.maxSNR, optimizer1, criterion, device,
                bn_lambda=args.bn_lambda if args.do_prune and args.prune_type == 'structured' else 0.0)

            writer.add_scalar('train_loss', train_loss, epoch)
            val_loss, val_ACC, val_true, val_pred, model_v = val_epoch(epoch, val_loader, model, args.minSNR,
                                                                       args.maxSNR,
                                                                       scheduler, criterion, device)
            writer.add_scalar('val_loss', val_loss, epoch)
            if epoch == 0:
                torch.save(model.state_dict(), os.path.join(model_save_path, 'weight.pt'))
                max_acc = val_ACC['Avg']

            else:
                if max_acc < val_ACC['Avg']:
                    torch.save(model.state_dict(), os.path.join(model_save_path, 'weight.pt'))
                    avg = val_ACC['Avg']
                    print(f'max_acc:{max_acc}=====>{avg}')
                    max_acc = val_ACC['Avg']
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    print(f'epochs_without_improvement:{epochs_without_improvement}/{patience}')
            tracc = pd.DataFrame.from_dict(train_ACC, orient='index', columns=['0']).reset_index(names='SNR')
            vaacc = pd.DataFrame.from_dict(val_ACC, orient='index', columns=['0']).reset_index(names='SNR')
            if epoch == 0:
                tracc.to_csv(f'logs/{log_tag}/Train_Epoch.csv', index=False)
                vaacc.to_csv(f'logs/{log_tag}/Val_Epoch.csv', index=False)
            else:
                tracc = pd.Series(tracc['0'])
                vaacc = pd.Series(vaacc['0'])
                tr = pd.read_csv(f'logs/{log_tag}/Train_Epoch.csv')
                tr.insert(tr.shape[1], f'{epoch}', tracc)
                va = pd.read_csv(f'logs/{log_tag}/Val_Epoch.csv')
                va.insert(va.shape[1], f'{epoch}', vaacc)
                tr.to_csv(f'logs/{log_tag}/Train_Epoch.csv', index=False)
                va.to_csv(f'logs/{log_tag}/Val_Epoch.csv', index=False)

            train_CM = confusion_matrix(train_true, train_pred)
            traincm = train_CM.astype('float') / train_CM.sum(axis=1)[:, np.newaxis]  # 归一化
            traincm = np.around(traincm, decimals=2)
            val_CM = confusion_matrix(val_true, val_pred)
            valcm = val_CM.astype('float') / val_CM.sum(axis=1)[:, np.newaxis]  # 归一化
            valcm = np.around(valcm, decimals=2)

            #   plotCM
            plot_confusion_matrix(traincm, args.database_choose,'all', labels=classes, save_dir=model_save_path)
            plot_confusion_matrix(valcm, args.database_choose,'all', labels=classes, save_dir=model_save_path)
            if epochs_without_improvement == patience:
                print(f'Early stopping at epoch {epoch}')
                break
        model.load_state_dict(torch.load(os.path.join(model_save_path, 'weight.pt')))
    else:
        print('\n[跳过训练] 使用已加载的模型权重, 直接进入后续流程.')
        if not args.do_prune and not args.export_onnx:
            print('  💡 提示: 仅测试已有模型推荐使用 test_model.py '
                  '(只加载 test 数据, 参数更少, 速度更快)\n')
        else:
            print()

    # ═══════════════════════════════════════════════════════════════════════════
    # 【修改点】轻量化步骤1: 模型剪枝
    # ═══════════════════════════════════════════════════════════════════════════
    if args.do_prune:
        print(f'\n{"="*55}')
        print(f'  开始模型剪枝 (type={args.prune_type}, ratio={args.prune_ratio})')
        print(f'{"="*55}')

        if args.prune_type == 'structured':
            # 结构化通道剪枝: 对ConvEncoder_IQ的hidden_dim和FCN的hidden_features进行剪枝
            # 残差连接的主通道(dim)不受影响, 安全可逆
            model, prune_info = structured_prune_hidden_dim(model, args.prune_ratio)
        else:
            # 全局非结构化权重剪枝: 按L1范数移除最不重要的权重连接
            model = unstructured_prune(model, args.prune_ratio, method='l1')

        # 固化剪枝 (移除weight_orig/weight_mask, 将稀疏权重永久化)
        model = remove_pruning_reparam(model)

        pruned_params = sum(p.numel() for p in model.parameters())
        print(f'  剪枝前参数: {_orig_param_count:,}')
        print(f'  剪枝后参数: {pruned_params:,}')
        print(f'  压缩比:     {_orig_param_count/pruned_params:.2f}x')
        print(f'  参数减少:   {_orig_param_count - pruned_params:,} ({(1-pruned_params/_orig_param_count)*100:.1f}%)')

        if args.prune_type == 'structured':
            for mod_name, info in prune_info.items():
                print(f'    {mod_name}: {info["original_hidden"]}→{info["pruned_hidden"]} channels')

        # 剪枝后微调: 低学习率精调 (剪枝保留的是最重要的通道, 高lr会破坏它们)
        # 结构化剪枝改变了架构 → 需要更多epochs慢慢收敛; 非结构化仅置零 → 较快恢复
        ft_epochs = args.finetune_epochs if args.finetune_epochs is not None else (
                            20 if args.prune_type == 'structured' else 12)
        ft_lr = args.lr * 0.1  # 0.001→0.0001, 保持低lr避免破坏剪枝保留的优质权重
        print(f'\n[剪枝微调] 开始微调剪枝后模型 (epochs={ft_epochs}, lr={ft_lr})...')

        # ✅ 修复3: weight_decay=0.0 — 剪枝后剩余权重已最重要, L2惩罚反而破坏它们
        optimizer_finetune = torch.optim.AdamW(model.parameters(), lr=ft_lr, weight_decay=0.0)
        scheduler_finetune = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer_finetune, mode='min', factor=0.5, patience=5, min_lr=1e-6)

        best_ft_acc = 0.0
        ft_no_improve = 0
        ft_patience = 5  # 5轮不提升则早停
        best_ft_path = os.path.join(model_save_path, 'weight_ft_best.pt')

        for ft_epoch in range(ft_epochs):
            # ✅ 修复1: 在训练集上微调 (之前错误地在 test_loader 上训练 → 数据泄漏)
            ft_loss, ft_acc, _, _ = train_epoch(
                ft_epoch, train_loader, model, args.minSNR, args.maxSNR,
                optimizer_finetune, criterion, device, bn_lambda=0.0)

            # 在验证集上评估 (用于早停判断和最佳模型选择)
            val_ft_loss, val_ft_acc, _, _, _ = val_epoch(
                ft_epoch, val_loader, model, args.minSNR, args.maxSNR,
                scheduler_finetune, criterion, device)

            current_lr = optimizer_finetune.param_groups[0]['lr']

            marker = ''
            if val_ft_acc['Avg'] > best_ft_acc:
                best_ft_acc = val_ft_acc['Avg']
                ft_no_improve = 0
                marker = ' * BEST'
                # ✅ 修复2: 保存最佳模型 (之前只追踪best_ft_acc却从不保存 → 存的是末轮发散权重)
                torch.save(model.state_dict(), best_ft_path)
            else:
                ft_no_improve += 1

            print(f'  微调 Epoch {ft_epoch:>2d}: train_loss={ft_loss:.4f}, train_acc={ft_acc["Avg"]:.4f}'
                  f'  val_loss={val_ft_loss:.4f}, val_acc={val_ft_acc["Avg"]:.4f}'
                  f'  lr={current_lr:.2e}  best={best_ft_acc:.4f}{marker}')

            if ft_no_improve >= ft_patience:
                print(f'  微调早停 @ epoch {ft_epoch} (best={best_ft_acc:.4f})')
                break

        # ✅ 修复2: 加载微调期间的最佳模型权重
        if os.path.exists(best_ft_path):
            model.load_state_dict(torch.load(best_ft_path, map_location=device))
            os.remove(best_ft_path)  # 清理临时文件
            print(f'[剪枝微调] 已加载最佳模型 (val_acc={best_ft_acc:.4f})')

        # 保存剪枝模型 (文件名带剪枝率和类型: weight_pruned_s_0.30.pt / weight_pruned_u_0.30.pt)
        type_tag = 's' if args.prune_type == 'structured' else 'u'
        prune_filename = f'weight_pruned_{type_tag}_{args.prune_ratio:.2f}.pt'
        prune_save_path = os.path.join(model_save_path, prune_filename)
        torch.save(model.state_dict(), prune_save_path)
        print(f'[剪枝] 模型已保存至: {prune_save_path}\n')

        # 释放训练/验证数据加载器 (微调已完成)
        del train_loader
        del val_loader

    # ═══════════════════════════════════════════════════════════════════════════
    # 注: 测试阶段已从 main.py 移除 — 请使用独立的 test_model.py
    #     python test_model.py --weight <path> --dataset 2016.10a
    # ═══════════════════════════════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════════════════════════════
    # 导出FP32 ONNX模型, 供FPGA工具链 (Vitis AI / OpenVINO) 做后续INT8编译
    # ═══════════════════════════════════════════════════════════════════════════
    if args.export_onnx:
        # ONNX文件名从权重文件名派生:
        #   weight.pt → model.onnx
        #   weight_pruned_s_0.30.pt → model_pruned_s_0.30.onnx
        #   weight_pruned_u_0.30.pt → model_pruned_u_0.30.onnx
        if args.model_path:
            weight_basename = os.path.basename(args.model_path)
            onnx_basename = weight_basename.replace('weight', 'model', 1).replace('.pt', '.onnx')
            # ONNX 保存到权重文件所在目录 (而非当前参数生成的 model_save_path)
            #   — 蒸馏后模型路径可能完全不同 (如 model_..._IQFormer_tiny_KD_pruned_s_0.90/)
            onnx_save_dir = os.path.dirname(os.path.abspath(args.model_path))
        else:
            onnx_basename = 'model.onnx'
            onnx_save_dir = model_save_path
        onnx_path = os.path.join(onnx_save_dir, onnx_basename)
        print(f'\n{"="*55}')
        print(f'  导出FP32 ONNX模型至: {onnx_path}')
        print(f'{"="*55}')
        model = model.cpu()
        model.eval()
        export_to_onnx(
            model,
            onnx_path,
            input_shape_iq=(1, 2, 128),
            input_shape_stft=(1, 1, 32, 128),
            device='cpu',
            static_batch=args.static_batch
        )
        print(f'\n  后续 Vitis AI FPGA部署流程:')
        print(f'    Step 1: vai_q_onnx quantize --model {onnx_path} --output iqformer_quant.onnx')
        print(f'    Step 2: vai_c_compiler --model iqformer_quant.onnx --arch <DPU_ARCH> --output iqformer.xmodel')
        print(f'    Step 3: 部署 .xmodel 到 FPGA DPU')
        print(f'  参考: https://github.com/Xilinx/Vitis-AI')
