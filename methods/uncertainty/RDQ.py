# Curated 2026-11-24: visualization code removed; numerical methods retained.
"""Rangdaqu waveform preparation, saved-model inference and numerical threshold summaries. Use --thresholds-only to analyze an existing probability workbook. Figure generation is excluded."""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sys
import string
from fractions import Fraction
from glob import glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
fontsize = 18
SR = 100
WINDOW_SECONDS = 2.56
WINDOW_SAMPLES = int(round(SR * WINDOW_SECONDS))
STEP_SAMPLES = WINDOW_SAMPLES
MATRIX_SIZE = 16
MATRIX_STEP = 16
wave_excel = './RDQ/geophone_01_cut.xlsx'
TIME_COL = 'BJT'
SIGNAL_COL = 'PRI0'
TIME_SHIFT_HOURS = -8
threshold_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
model_folder = './'
MODEL_PATTERN = 'ANN-CNN-Only-OAON_best_model_*.pth'
save_dir = './RDQ/threshold_result/'
os.makedirs(save_dir, exist_ok=True)
prediction_excel = os.path.join(save_dir, 'Prediction_probability.xlsx')
threshold_excel = os.path.join(save_dir, 'Threshold_results.xlsx')

def batch_detrend_demean(windows):
    """
    对 (n_windows, n_samples) 的每个窗口独立做：
      1. linear detrend（最小二乘）
      2. demean
    与切割脚本 batch_detrend_demean 实现逐行一致。
    """
    windows = np.asarray(windows, dtype=np.float64)
    n, m = windows.shape
    x = np.arange(m, dtype=np.float64)
    x_mean = x.mean()
    x_c = x - x_mean
    denom = (x_c ** 2).sum()
    y_mean = windows.mean(axis=1, keepdims=True)
    y_c = windows - y_mean
    a = (y_c * x_c).sum(axis=1, keepdims=True) / denom
    b = y_mean - a * x_mean
    trend = a * x + b
    out = windows - trend
    out = out - out.mean(axis=1, keepdims=True)
    return out

def convert_to_matrix_batch(windows):
    """
    与训练 _convert_to_matrix 完全一致：
        matrix[:, i] = window[i*step : i*step + window_size]
    (n, 256) -> (n, 16, 16)
    """
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim == 1:
        windows = windows[None, :]
    num_cols = (windows.shape[1] - MATRIX_SIZE) // MATRIX_STEP + 1
    if num_cols <= 0:
        return np.empty((0, MATRIX_SIZE, MATRIX_SIZE), dtype=np.float32)
    try:
        from numpy.lib.stride_tricks import sliding_window_view
        view = sliding_window_view(windows, MATRIX_SIZE, axis=1)[:, ::MATRIX_STEP, :]
        matrix = np.transpose(view, (0, 2, 1))
        matrix = np.array(matrix, dtype=np.float32, copy=True)
    except ImportError:
        matrix = np.zeros((windows.shape[0], MATRIX_SIZE, num_cols), dtype=np.float32)
        for i in range(num_cols):
            matrix[:, :, i] = windows[:, i * MATRIX_STEP:i * MATRIX_STEP + MATRIX_SIZE]
    return np.ascontiguousarray(matrix, dtype=np.float32)

def resample_to_100hz(signal, sr_in):
    """采样率不是 100 Hz 时，用多相滤波重采样到 100 Hz（含抗混叠）"""
    from scipy.signal import resample_poly
    if abs(sr_in - SR) < 1e-06:
        return signal
    ratio = Fraction(SR / sr_in).limit_denominator(1000)
    print(f'⚠ 检测到采样率 {sr_in:.4f} Hz != {SR} Hz，重采样 {ratio.numerator}/{ratio.denominator}')
    return resample_poly(signal, ratio.numerator, ratio.denominator)

def prepare_data(path):
    df = pd.read_excel(path)
    time = pd.to_datetime(df[TIME_COL])
    if TIME_SHIFT_HOURS:
        time = time + pd.Timedelta(hours=TIME_SHIFT_HOURS)
    signal = df[SIGNAL_COL].values.astype(np.float64)
    dt_med = pd.Series(time).diff().dt.total_seconds().median()
    sr_in = 1.0 / dt_med
    print(f'原始数据: {len(signal)} 点, dt={dt_med:.4f}s, 采样率={sr_in:.2f} Hz')
    if abs(sr_in - SR) > 1e-06:
        signal = resample_to_100hz(signal, sr_in)
        time = pd.Series(pd.date_range(start=time.iloc[0], periods=len(signal), freq=pd.Timedelta(seconds=1.0 / SR)))
        print(f'重采样后: {len(signal)} 点 @ {SR} Hz')
    from numpy.lib.stride_tricks import sliding_window_view
    if len(signal) < WINDOW_SAMPLES:
        raise ValueError(f'数据长度 {len(signal)} 不足一个窗口 {WINDOW_SAMPLES}')
    windows = sliding_window_view(signal, WINDOW_SAMPLES)[::STEP_SAMPLES]
    starts = np.arange(windows.shape[0]) * STEP_SAMPLES
    windows = np.array(windows, dtype=np.float64, copy=True)
    windows = batch_detrend_demean(windows)
    X = convert_to_matrix_batch(windows)
    X = torch.from_numpy(X).float().unsqueeze(1)
    seg_time = [time.iloc[s + WINDOW_SAMPLES // 2] for s in starts]
    print(f'样本数: {len(X)}, 每个样本 {tuple(X.shape[1:])}, 窗口 {WINDOW_SECONDS}s @ {SR}Hz, 步长 {STEP_SAMPLES} 点（无重叠）')
    return (X, seg_time, signal, time)

def predict_models(X, model_paths, device, batch_size=256):
    import torch
    import torch.nn.functional as F
    from CNN import WaveCNN2D_CNN
    probs = []
    for path in model_paths:
        print('Model:', path)
        model = WaveCNN2D_CNN().to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        p = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                batch = X[i:i + batch_size].to(device)
                out = model(batch)
                prob = F.softmax(out, dim=1)[:, 1].cpu().numpy()
                p.append(prob)
        probs.append(np.concatenate(p) if p else np.array([], dtype=np.float32))
    probs = np.array(probs, dtype=np.float32)
    ensemble = np.mean(probs, axis=0)
    return (probs, ensemble)

def model_columns(n_models):
    return [f'OAON-CNNonly_{i}' for i in range(n_models)] + ['Ensemble']

def save_probability(seg_time, probs, ensemble):
    df = pd.DataFrame()
    df['UTC'] = seg_time
    cols = model_columns(probs.shape[0])
    for i in range(probs.shape[0]):
        df[cols[i]] = probs[i]
    df['Ensemble'] = ensemble
    df.to_excel(prediction_excel, index=False)
    print(prediction_excel)

def threshold_analysis():
    df = pd.read_excel(prediction_excel)
    models = [c for c in df.columns if c != 'UTC']
    result = []
    for model in models:
        for th in threshold_list:
            label = (df[model] >= th).astype(int)
            result.append({'Model': model, 'Threshold': th, 'Trigger_Number': int(label.sum()), 'Trigger_Ratio(%)': label.mean() * 100})
    result = pd.DataFrame(result)
    result.to_excel(threshold_excel, index=False)
    print(threshold_excel)
if __name__ == '__main__':
    if '--thresholds-only' not in sys.argv:
        import torch
        X, seg_time, signal, time = prepare_data(wave_excel)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model_paths = sorted(glob(os.path.join(model_folder, MODEL_PATTERN)))
        if not model_paths:
            raise FileNotFoundError(f'No checkpoints match {MODEL_PATTERN} in {model_folder}')
        probs, ensemble = predict_models(X, model_paths, device)
        save_probability(seg_time, probs, ensemble)
    threshold_analysis()
