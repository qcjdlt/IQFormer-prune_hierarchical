"""
INT8 calibration data builder for TensorRT / Vitis AI.

Builds a representative calibration dataset from training data covering
all modulation classes and SNR ranges for optimal quantization accuracy.

Usage:
    python deploy/calibrate_int8.py --data dataset/RML2016.10a_dict.pkl --output calib_data.npz

Output:
    calib_data.npz containing:
        - iq:      (N, 2, 128)   float32 IQ samples
        - stft:    (N, 1, 32, 128) float32 STFT spectrograms
        - labels:  (N,)          int class labels
        - snrs:    (N,)          int SNR values
"""

import argparse
import os
import sys
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build_calibration_set(data_path, num_per_bin=2, output_path='calib_data.npz'):
    """
    Build calibration set with stratified sampling:
    For each (modulation_class × SNR) combination, take num_per_bin samples.

    RML2016.10a: 11 classes × 20 SNR levels (−20 to 18 dB, step 2) = 220 bins
    With num_per_bin=2: 440 calibration samples total
    """
    print(f'{"="*60}')
    print(f'  IQFormer INT8 Calibration Data Builder')
    print(f'{"="*60}\n')

    # Load dataset
    print(f'[1/3] Loading dataset: {data_path}')
    with open(data_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
               'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']

    iq_list = []
    stft_list = []
    label_list = []
    snr_list = []

    bins_found = 0
    bins_empty = 0

    for (mod_label, snr), samples in data.items():
        if mod_label not in classes:
            continue
        if snr < -20 or snr > 18:
            continue

        n_available = min(len(samples), num_per_bin)
        if n_available == 0:
            bins_empty += 1
            continue

        bins_found += 1

        for i in range(n_available):
            iq = samples[i].astype(np.float32)  # (2, 128)
            iq_list.append(iq)
            label_list.append(classes.index(mod_label))
            snr_list.append(snr)

            # STFT computation must happen on the deployment device.
            # Here we skip it — calib data will be completed on the target platform.
            # For TensorRT calibration, random STFT can be used as shape placeholder.
            stft_placeholder = np.zeros((1, 32, 128), dtype=np.float32)
            stft_list.append(stft_placeholder)

    iq_array = np.stack(iq_list, axis=0)
    stft_array = np.stack(stft_list, axis=0)
    label_array = np.array(label_list, dtype=np.int64)
    snr_array = np.array(snr_list, dtype=np.int32)

    print(f'  Bins covered: {bins_found}/{bins_found + bins_empty}')
    print(f'  Total samples: {len(iq_array)}')

    # Save
    print(f'\n[2/3] Saving to: {output_path}')
    np.savez(output_path,
             iq=iq_array, stft=stft_array,
             labels=label_array, snrs=snr_array)
    file_size = os.path.getsize(output_path) / 1024
    print(f'  File size: {file_size:.1f} KB')

    # Summary
    print(f'\n[3/3] Calibration set summary:')
    print(f'  IQ shape:      {iq_array.shape}')
    print(f'  STFT shape:    {stft_array.shape}')
    print(f'  Labels:        {label_array.shape}')
    print(f'  SNR range:     [{snr_array.min()}, {snr_array.max()}] dB')

    print(f'\n{"─"*60}')
    print(f'  NOTE: STFT data is placeholder (zeros).')
    print(f'  For real calibration, compute STFT on the target device or')
    print(f'  use the full pipeline with scipy.signal.stft.')
    print(f'{"─"*60}\n')

    return iq_array, stft_array, label_array


def build_calibration_with_stft(data_path, num_per_bin=2, output_path='calib_data.npz'):
    """Build calibration set WITH real STFT computation (requires scipy)."""
    from scipy.signal import stft

    print(f'{"="*60}')
    print(f'  IQFormer INT8 Calibration Data Builder (with STFT)')
    print(f'{"="*60}\n')

    print(f'[1/4] Loading dataset: {data_path}')
    with open(data_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64',
               'QPSK', 'AM-DSB', 'AM-SSB', 'WBFM']

    iq_list, stft_list, label_list, snr_list = [], [], [], []
    bins_found, bins_empty = 0, 0

    print(f'[2/4] Computing STFT for calibration samples...')
    for (mod_label, snr), samples in data.items():
        if mod_label not in classes or snr < -20 or snr > 18:
            continue

        n_available = min(len(samples), num_per_bin)
        if n_available == 0:
            bins_empty += 1
            continue
        bins_found += 1

        for i in range(n_available):
            iq = samples[i].astype(np.float32)
            _, _, stp = stft(iq[0, :], 1.0, 'blackman', 31, 30, 128)
            stft_spec = np.expand_dims(stp[:32, :], 0).astype(np.float32)

            iq_list.append(iq)
            stft_list.append(stft_spec)
            label_list.append(classes.index(mod_label))
            snr_list.append(snr)

    iq_array = np.stack(iq_list, axis=0)
    stft_array = np.stack(stft_list, axis=0)
    label_array = np.array(label_list, dtype=np.int64)
    snr_array = np.array(snr_list, dtype=np.int32)

    print(f'  Bins: {bins_found} covered / {bins_empty} empty')
    print(f'  Total: {len(iq_array)} samples')

    print(f'\n[3/4] Saving: {output_path}')
    np.savez(output_path,
             iq=iq_array, stft=stft_array,
             labels=label_array, snrs=snr_array)
    print(f'  File size: {os.path.getsize(output_path)/1024:.1f} KB')

    print(f'\n[4/4] Summary:')
    print(f'  IQ:   {iq_array.shape}  [{iq_array.min():.3f}, {iq_array.max():.3f}]')
    print(f'  STFT: {stft_array.shape}  [{stft_array.min():.3f}, {stft_array.max():.3f}]')
    print(f'  SNR:  [{snr_array.min()}, {snr_array.max()}] dB')
    print(f'\n  Calibration set READY for TensorRT INT8 / Vitis AI PTQ.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('IQFormer INT8 Calibration Builder')
    parser.add_argument('--data', type=str, default='dataset/RML2016.10a_dict.pkl')
    parser.add_argument('--output', type=str, default='calib_data.npz')
    parser.add_argument('--num_per_bin', type=int, default=2,
                        help='Samples per (class, SNR) bin')
    parser.add_argument('--with_stft', action='store_true',
                        help='Compute real STFT (requires scipy)')
    args = parser.parse_args()

    if args.with_stft:
        build_calibration_with_stft(args.data, args.num_per_bin, args.output)
    else:
        build_calibration_set(args.data, args.num_per_bin, args.output)
