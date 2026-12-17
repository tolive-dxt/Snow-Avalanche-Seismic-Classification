# Curated 2026-11-24: visualization code removed; numerical methods retained.
"""
Monte Carlo Dropout 不确定性分析（CNN-Only 模型 + npy 数据）

相对旧版（CNN-LSTM-Attention + txt）的改动：
  1) 模型：改为 CNN.py 中的 WaveCNN2D_CNN（纯 CNN，无 freq_attn / LSTM / Attention）
  2) 数据：改为读取切割脚本 Get-txt-Sample-fast.py 产出的 .npy 分片
        每个 .npy  shape = (n_windows, 256)
        采样率 100 Hz，窗口 2.56 s，无重叠
        窗口内【已经】做过 linear detrend + demean —— 这里不再做任何预处理
  3) 窗口 -> 16x16 矩阵的方式与训练时完全一致（window_size=16, step=16）
  4) MC Dropout 推理 / 不确定性计算 / CSV 保存 / 绘图逻辑保持不变
"""
import os

ARCHIVE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import sys
from glob import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from CNN import WaveCNN2D_CNN
TEST_AVALANCHE_DIR = os.path.join(DATA_ROOT, 'origin', 'test-avalanche')
TEST_NOISE_DIR = os.path.join(DATA_ROOT, 'origin', 'test-noise-selected')
WINDOW_SAMPLES = 256
MATRIX_SIZE = 16
MATRIX_STEP = 16
NOISE_RATIO = None
MAX_SAMPLES_PER_CLASS = None
SEED = 42
MODEL_PATTERN = 'ANN-CNN-Only-OAON_best_model_*.pth'
MODEL_FOLDER = os.path.join(ARCHIVE, "models", "weights", "cnn_only")
SAVE_DIR = os.path.join(DATA_ROOT, "MCDropoutResults")
N_SAMPLES_MC = 32
BATCH_SIZE = 32

def windows_to_matrix(windows, window_size=MATRIX_SIZE, step=MATRIX_STEP):
    """
    与训练时 WaveDatasetV2._convert_to_matrix 完全一致：
        matrix[:, i] = window[i*step : i*step + window_size]
    (n, 256) -> (n, 16, 16)
    """
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim == 1:
        windows = windows[None, :]
    num_cols = (windows.shape[1] - window_size) // step + 1
    if num_cols <= 0:
        raise ValueError(f'窗口长度 {windows.shape[1]} 小于 matrix 窗口 {window_size}，无法构造矩阵')
    try:
        from numpy.lib.stride_tricks import sliding_window_view
        view = sliding_window_view(windows, window_size, axis=1)[:, ::step, :]
        matrix = np.transpose(view, (0, 2, 1))
        matrix = np.array(matrix, dtype=np.float32, copy=True)
    except ImportError:
        matrix = np.zeros((windows.shape[0], window_size, num_cols), dtype=np.float32)
        for i in range(num_cols):
            matrix[:, :, i] = windows[:, i * step:i * step + window_size]
    return np.ascontiguousarray(matrix, dtype=np.float32)

def load_npy_dir(folder, window_samples=WINDOW_SAMPLES, verbose=True):
    """读取一个目录下所有 .npy 分片（含 *_part000.npy），返回 (总窗口数, window_samples)"""
    files = sorted(glob(os.path.join(folder, '*.npy')))
    if not files:
        raise FileNotFoundError(f'目录下没有 .npy 文件: {folder}')
    chunks = []
    skipped = 0
    for f in files:
        arr = np.load(f, mmap_mode='r')
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != window_samples:
            skipped += 1
            print(f'  [跳过] {os.path.basename(f)} shape={arr.shape}（期望 (*, {window_samples})）')
            continue
        chunks.append(np.asarray(arr, dtype=np.float32))
    if not chunks:
        raise ValueError(f'{folder} 中没有可用分片')
    data = np.concatenate(chunks, axis=0)
    if verbose:
        print(f'  {folder}: {len(files)} 个分片, 跳过 {skipped}, 窗口 {len(data)}')
    return data

class NpyWaveDataset(Dataset):
    """
    直接使用切割脚本产出的 npy 窗口作为样本。
    npy 中的窗口已完成 detrend + demean，此处【不再】做任何预处理。

    返回：x = [1, 16, 16], y = {0, 1}
    """

    def __init__(self, event_dir, noise_dir, noise_ratio=None, max_samples_per_class=None, seed=SEED):
        rng = np.random.default_rng(seed)
        print('[data] 读取 npy 分片 ...')
        avalanche = load_npy_dir(event_dir)
        noise = load_npy_dir(noise_dir)
        print(f'label:1 --> {len(avalanche)} windows from {event_dir}')
        print(f'label:0 --> {len(noise)} windows from {noise_dir}')
        if noise_ratio is not None:
            target_noise_num = int(len(avalanche) * noise_ratio)
            if len(noise) > target_noise_num:
                idx_keep = rng.choice(len(noise), target_noise_num, replace=False)
                noise = noise[np.sort(idx_keep)]
        if max_samples_per_class is not None:
            if len(avalanche) > max_samples_per_class:
                avalanche = avalanche[:max_samples_per_class]
            if len(noise) > max_samples_per_class:
                noise = noise[:max_samples_per_class]
        print(f'最终样本数量 --> Avalanche: {len(avalanche)}, Noise: {len(noise)}')
        data = np.concatenate([avalanche, noise], axis=0)
        labels = np.concatenate([np.ones(len(avalanche), dtype=np.int64), np.zeros(len(noise), dtype=np.int64)])
        self.data = windows_to_matrix(data)
        self.labels = labels
        print(f'输入张量 --> {self.data.shape}（每个样本 [1, {MATRIX_SIZE}, {MATRIX_SIZE}]）')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx][None, :, :]
        y = self.labels[idx]
        return (torch.from_numpy(x), torch.tensor(y, dtype=torch.long))


def enable_mc_dropout(model):
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()

def mc_dropout_predict(model, dataloader, device, n_samples=30):
    enable_mc_dropout(model)
    probs_all = []
    labels_all = []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            mc_probs = []
            for _ in range(n_samples):
                out = model(x)
                prob = F.softmax(out, dim=1)
                mc_probs.append(prob.unsqueeze(0))
            mc_probs = torch.cat(mc_probs, dim=0)
            probs_all.append(mc_probs.cpu().numpy())
            labels_all.append(y.cpu().numpy())
    probs_all = np.concatenate(probs_all, axis=1)
    labels_all = np.concatenate(labels_all)
    mean_probs = probs_all.mean(axis=0)
    return (probs_all, mean_probs, labels_all)

def predictive_entropy(probs):
    eps = 1e-12
    return -np.sum(probs * np.log(probs + eps), axis=1)

def expected_entropy(probs_all):
    eps = 1e-12
    ent = -np.sum(probs_all * np.log(probs_all + eps), axis=2)
    return ent.mean(axis=0)

def mutual_information(probs_all):
    mean_p = probs_all.mean(axis=0)
    H_mean = predictive_entropy(mean_p)
    H_expect = expected_entropy(probs_all)
    return H_mean - H_expect

def add_gaussian_noise(x, ratio):
    signal_std = np.std(x)
    noise = np.random.normal(0, ratio * signal_std, x.shape).astype(np.float32)
    return x + noise

def analyze_uncertainty_vs_noise(model, sample, device, n_samples=30, noise_levels=[0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]):
    enable_mc_dropout(model)
    x = sample.unsqueeze(0).to(device)
    results = []
    with torch.no_grad():
        for sigma in noise_levels:
            noisy_x = add_gaussian_noise(x.cpu().numpy(), ratio=sigma)
            noisy_x = torch.tensor(noisy_x, dtype=torch.float32).to(device)
            mc_probs = []
            for _ in range(n_samples):
                out = model(noisy_x)
                prob = F.softmax(out, dim=1)
                mc_probs.append(prob.unsqueeze(0))
            mc_probs = torch.cat(mc_probs, dim=0).cpu().numpy()
            pe = predictive_entropy(mc_probs.mean(axis=0))[0]
            mi = mutual_information(mc_probs)[0]
            results.append((sigma, pe, mi))
    return np.array(results)

def run_mc_dropout_batch(model_class, val_dataset, val_loader, device, model_folder='./', save_dir='./MCDropoutResults', model_pattern=MODEL_PATTERN, n_samples=30):
    os.makedirs(save_dir, exist_ok=False)
    model_paths = sorted(glob(os.path.join(model_folder, model_pattern)))
    if not model_paths:
        raise FileNotFoundError(f'{model_folder} 下没有匹配 {model_pattern} 的权重文件')
    print(f'共 {len(model_paths)} 个模型: {[os.path.basename(p) for p in model_paths]}')
    for mp in model_paths:
        model = model_class().to(device)
        model.load_state_dict(torch.load(mp, map_location=device))
        print(f'Processing {mp} ...')
        probs_all, mean_probs, labels = mc_dropout_predict(model, val_loader, device, n_samples=n_samples)
        preds = np.argmax(mean_probs, axis=1)
        mean_p_class1 = mean_probs[:, 1]
        entropy = predictive_entropy(mean_probs)
        mi = mutual_information(probs_all)
        df_main = pd.DataFrame({'model': os.path.basename(mp), 'type': 'test', 'label': labels, 'pred': preds, 'mean_p_class1': mean_p_class1, 'pred_entropy': entropy, 'mutual_info': mi, 'noise_std': np.nan})
        sample, _ = val_dataset[0]
        noise_results = analyze_uncertainty_vs_noise(model, sample, device, n_samples=n_samples)
        df_noise = pd.DataFrame({'model': os.path.basename(mp), 'type': 'noise', 'label': np.nan, 'pred': np.nan, 'mean_p_class1': np.nan, 'pred_entropy': noise_results[:, 1], 'mutual_info': noise_results[:, 2], 'noise_std': noise_results[:, 0]})
        df = pd.concat([df_main, df_noise], ignore_index=True)
        csv_path = os.path.join(save_dir, f'{os.path.basename(mp)}_mc_uncertainty.csv')
        df.to_csv(csv_path, index=False)
        print(f'✅ Saved CSV for {mp} -> {csv_path}')

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    val_dataset = NpyWaveDataset(TEST_AVALANCHE_DIR, TEST_NOISE_DIR, noise_ratio=NOISE_RATIO, max_samples_per_class=MAX_SAMPLES_PER_CLASS, seed=SEED)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f'✅ Start ✅')
    run_mc_dropout_batch(model_class=WaveCNN2D_CNN, val_dataset=val_dataset, val_loader=val_loader, device=device, model_folder=MODEL_FOLDER, save_dir=SAVE_DIR, model_pattern=MODEL_PATTERN, n_samples=N_SAMPLES_MC)
