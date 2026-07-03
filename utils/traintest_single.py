"""
单输入模型训练/验证/测试函数 (适配 datasetcp.py / datasetstft.py 的三元组格式).

与 utils/traintest.py 的区别:
  - DataLoader 返回 3 元素 (samples, SNR, label)，而非 IQFormer 的 4 元素
  - 不需要 STFT 输入
"""

from tqdm import tqdm
import numpy as np
import torch


def train_epoch_single(num_epoch, data_loader, model, min_SNR, max_SNR,
                       optimizer, criterion, device):
    """单输入模型训练 epoch"""
    running_loss = 0
    num_total = 0.0
    model.train()

    with tqdm(total=len(data_loader)) as t:
        SNR = dict([(key, 0) for key in range(min_SNR, max_SNR + 1, 2)])
        SNR_true = dict([(key, 0) for key in range(min_SNR, max_SNR + 1, 2)])
        y_true = []
        y_pred = []

        for _, data in enumerate(data_loader):
            batch_x, batch_SNR, batch_y = data
            t.set_description('Epoch %i' % num_epoch)
            batch_size = batch_x.size(0)
            num_total += batch_size

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            batch_out = model(batch_x)
            batch_loss = criterion(batch_out, batch_y)

            train_pred = batch_out.cpu().detach().numpy()
            train_pred = train_pred.argmax(1).tolist()
            train_true = batch_y.cpu().detach().numpy().tolist()
            y_true.extend(train_true)
            y_pred.extend(train_pred)

            batch_SNR = batch_SNR.numpy().tolist() if hasattr(batch_SNR, 'numpy') else batch_SNR
            for slice in range(batch_size):
                snr_val = batch_SNR[slice]
                if hasattr(snr_val, '__iter__') and not isinstance(snr_val, (str, bytes)):
                    snr_val = snr_val[0]
                snr_val = int(snr_val)
                if train_pred[slice] == train_true[slice]:
                    SNR[snr_val] = SNR.get(snr_val, 0) + 1
                    SNR_true[snr_val] = SNR_true.get(snr_val, 0) + 1
                else:
                    SNR[snr_val] = SNR.get(snr_val, 0) + 1

            running_loss += (batch_loss.item() * batch_size)
            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()
            t.set_postfix(loss=running_loss)
            t.update(1)

    running_loss /= num_total
    avg_true, avg_all = 0, 0
    for key in range(min_SNR, max_SNR + 1, 2):
        avg_all += SNR[key]
        avg_true += SNR_true[key]
        SNR[key] = SNR_true[key] / float(SNR[key]) if SNR[key] > 0 else 0.0
    SNR['Avg'] = avg_true / float(avg_all) if avg_all > 0 else 0.0
    print(f'Epoch:{num_epoch}, train_loss={running_loss:.4f}, train_acc={SNR["Avg"]:.4f}')
    return running_loss, SNR, y_true, y_pred


def val_epoch_single(num_epoch, data_loader, model, min_SNR, max_SNR,
                     scheduler, criterion, device):
    """单输入模型验证 epoch"""
    val_loss = 0.0
    num_total = 0.0
    SNR = dict([(key, 0) for key in range(min_SNR, max_SNR + 1, 2)])
    SNR_true = dict([(key, 0) for key in range(min_SNR, max_SNR + 1, 2)])
    y_pred, y_true = [], []
    model.eval()

    with torch.no_grad():
        with tqdm(total=len(data_loader)) as t:
            for _, data in enumerate(data_loader):
                batch_x, batch_SNR, batch_y = data
                t.set_description('Val Epoch %i' % num_epoch)
                batch_size = batch_x.size(0)
                num_total += batch_size
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                batch_out = model(batch_x)
                batch_loss = criterion(batch_out, batch_y)

                train_pred = batch_out.cpu().detach().numpy()
                train_pred = train_pred.argmax(1).tolist()
                train_true = batch_y.cpu().detach().numpy().tolist()
                y_true.extend(train_true)
                y_pred.extend(train_pred)

                batch_SNR = batch_SNR.numpy().tolist() if hasattr(batch_SNR, 'numpy') else batch_SNR
                for slice in range(batch_size):
                    snr_val = batch_SNR[slice]
                    if hasattr(snr_val, '__iter__') and not isinstance(snr_val, (str, bytes)):
                        snr_val = snr_val[0]
                    snr_val = int(snr_val)
                    if train_pred[slice] == train_true[slice]:
                        SNR[snr_val] = SNR.get(snr_val, 0) + 1
                        SNR_true[snr_val] = SNR_true.get(snr_val, 0) + 1
                    else:
                        SNR[snr_val] = SNR.get(snr_val, 0) + 1

                val_loss += (batch_loss.item() * batch_size)
                t.set_postfix(loss=val_loss)
                t.update(1)

    val_loss /= num_total
    scheduler.step(val_loss)

    avg_true, avg_all = 0, 0
    for key in range(min_SNR, max_SNR + 1, 2):
        avg_all += SNR[key]
        avg_true += SNR_true[key]
        SNR[key] = SNR_true[key] / float(SNR[key]) if SNR[key] > 0 else 0.0
    SNR['Avg'] = avg_true / float(avg_all) if avg_all > 0 else 0.0
    print(f'Epoch:{num_epoch}, val_loss={val_loss:.4f}, val_acc={SNR["Avg"]:.4f}')
    return val_loss, SNR, y_true, y_pred, model


def test_epoch_single(num_epoch, data_loader, model, device):
    """单输入模型测试"""
    y_pred, y_true, SNR = [], [], []
    model.eval()

    with torch.no_grad():
        for _, data in enumerate(data_loader):
            batch_x, batch_SNR, batch_y = data
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_out = model(batch_x)
            y_true.extend(batch_y)
            y_pred.extend(batch_out)
            SNR.extend(batch_SNR)
    return y_true, y_pred, SNR
