# Ensemble.py
"""
CNN 集成（Ensemble）不确定性分析
=================================
模型：CNN.py 中的 WaveCNN2D_CNN（OAON-CNN-Only：纯 CNN + mean pooling + fc1/fc2）

数据：Get-txt-Sample-fast.py 切割出的 .npy
  - 每个 .npy  shape = (n_windows, window_samples)
  - window_samples = WINDOW_SIZE(2.56 s) * 采样率 = 256 @100 Hz
  - 每个窗口在切割时已完成 linear detrend + demean，这里不再重复处理
  - 一个窗口 = 一个样本

张量构造（与训练时一致）：
  窗口 (256,) --滑窗重排--> (window_size, num_cols) = (16, 16) --> (1, 16, 16) 喂给 CNN

输出（默认写到 ./EnsembleResults-ANN-CNN-Only-OAON）：
  - ensemble_uncertainty_results.csv        每样本：label/pred/均值概率/熵/MI/方差
  - ensemble_uncertainty_results_full.xlsx  上面内容 + 每个成员模型的逐类概率
  - ensemble_metrics.txt                    OA / AUC / 混淆矩阵 / 不确定性统计
"""
import os

ARCHIVE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import sys

import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from scipy.signal import decimate
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score
from torch.utils.data import Dataset, DataLoader

# 让脚本无论在哪个工作目录启动都能 import 同目录下的 CNN.py
_THIS_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from CNN import WaveCNN2D_CNN          # 纯 CNN 模型（训练用的就是这个类）

# ==================================================================
# 配置
# ==================================================================
MODEL_DIR = os.path.join(ARCHIVE, "models", "weights", "cnn_only")
OUT_DIR = os.path.join(DATA_ROOT, "EnsembleResults")

DATA_AVALANCHE = os.path.join(DATA_ROOT, 'origin', 'test-avalanche')
DATA_NOISE = os.path.join(DATA_ROOT, 'origin', 'test-noise-selected')

MAX_LEN = 256        # 窗口采样点数（2.56 s * 100 Hz）
WINDOW_SIZE = 16     # 滑窗长度（与训练一致）
STEP_SIZE = 16       # 滑窗步长（与训练一致）→ num_cols = (256-16)/16+1 = 16
NOISE_RATIO = 1.0    # 噪声:雪崩 采样比；None = 使用全部噪声窗口
BATCH_SIZE = 32
SEED = 42


# ==================================================================
# 数据集
# ==================================================================
class AvalancheNpyDataset(Dataset):
    """
    适配 Get-txt-Sample-fast.py 的 .npy 保存格式。

    每个 npy 文件 -> (n_windows, W, C) 的 float32 批次，一个窗口一个样本。
    """

    def __init__(self, event_dir, noise_dir,
                 max_len=MAX_LEN, window_size=WINDOW_SIZE, step_size=STEP_SIZE,
                 noise_ratio=NOISE_RATIO, seed=SEED):
        self.max_len = max_len
        self.window_size = window_size
        self.step_size = step_size

        print(f"[加载] avalanche: {event_dir}")
        event_batches = self._load_dir(event_dir)
        n_event = sum(b.shape[0] for _, b in event_batches)
        print(f"  label:1 --> {n_event} windows ({len(event_batches)} npy files)")

        print(f"[加载] noise: {noise_dir}")
        noise_batches = self._load_dir(noise_dir)
        n_noise = sum(b.shape[0] for _, b in noise_batches)
        print(f"  label:0 --> {n_noise} windows ({len(noise_batches)} npy files)")

        event_recs = self._flatten(event_batches)
        noise_recs = self._flatten(noise_batches)

        # 噪声按比例下采样（None 表示全用）
        if noise_ratio is not None:
            target_noise_num = int(len(event_recs) * noise_ratio)
            if len(noise_recs) > target_noise_num:
                rng = np.random.default_rng(seed)
                idx_keep = rng.choice(len(noise_recs), target_noise_num, replace=False)
                idx_keep.sort()          # 保持文件顺序，结果可复现
                noise_recs = [noise_recs[i] for i in idx_keep]

        print(f"[最终] Avalanche: {len(event_recs)}, Noise: {len(noise_recs)}, "
              f"Total: {len(event_recs) + len(noise_recs)}")

        self.samples = event_recs + noise_recs          # [(batch, row, fname, win_idx), ...]
        self.labels = [1] * len(event_recs) + [0] * len(noise_recs)

        if self.samples:
            print(f"[张量] 单样本 shape = {self.samples[0][0][self.samples[0][1]].shape} "
                  f"-> (1, {self.samples[0][0].shape[1]}, {self.samples[0][0].shape[2]})")

    # ---------------- 内部 ----------------
    @staticmethod
    def _flatten(batches):
        """[(batch_ndarray, row, fname, row_in_file), ...]"""
        recs = []
        for fname, b in batches:
            for i in range(b.shape[0]):
                recs.append((b, i, fname, i))
        return recs

    def _load_dir(self, folder):
        """遍历目录下 .npy，每个文件转成 (n_win, W, C) float32 批次"""
        batches = []
        if not os.path.isdir(folder):
            print(f"  Warning! 目录不存在: {folder}")
            return batches

        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(".npy"):
                continue
            path = os.path.join(folder, fname)
            try:
                arr = np.load(path, mmap_mode="r")
            except Exception as e:
                print(f"  Warning! Failed to load {fname}: {e}")
                continue

            if arr.ndim == 1:                      # 单窗口文件兜底
                arr = arr[None, :]
            if arr.ndim != 2:
                print(f"  Warning! {fname} shape={arr.shape} 不是二维，已跳过")
                continue

            n_win, win_len = arr.shape
            if n_win == 0:
                continue

            if win_len > self.max_len:
                # 极少见：窗口长于 max_len，需要逐窗降采样后再重排
                mats = []
                for i in range(n_win):
                    m = self._window_to_matrix(np.asarray(arr[i], dtype=np.float32))
                    if m.shape[1] > 0:
                        mats.append(m)
                if mats:
                    batches.append((fname, np.stack(mats, axis=0)))
                continue

            if win_len < self.window_size:
                print(f"  Warning! {fname}: win_len={win_len} < window_size={self.window_size}，已跳过")
                continue

            wins = np.asarray(arr, dtype=np.float32)                 # (n_win, win_len)
            num_cols = (win_len - self.window_size) // self.step_size + 1
            idx = (np.arange(self.window_size)[:, None]
                   + (np.arange(num_cols) * self.step_size)[None, :])   # (W, C)
            batches.append((fname, np.ascontiguousarray(wins[:, idx])))  # (n_win, W, C)

        return batches

    def _window_to_matrix(self, data):
        """仅给 win_len > max_len 的罕见情况用"""
        if len(data) > self.max_len:
            factor = max(1, len(data) // self.max_len)
            if factor > 1:
                data = decimate(data, factor).astype(np.float32)
            data = data[:self.max_len]
        if len(data) < self.window_size:
            return np.zeros((self.window_size, 0), dtype=np.float32)
        num_cols = (len(data) - self.window_size) // self.step_size + 1
        idx = (np.arange(self.window_size)[:, None]
               + (np.arange(num_cols) * self.step_size)[None, :])
        return data[idx]

    # ---------------- Dataset 接口 ----------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        batch, row, _, _ = self.samples[idx]
        x = batch[row]                        # (W, C) float32
        x = np.expand_dims(x, axis=0)         # (1, W, C)
        return torch.from_numpy(x), torch.tensor(self.labels[idx], dtype=torch.long)

    def meta(self):
        """返回 [(源文件名, 该窗口在文件中的行号), ...]，与样本顺序一致"""
        return [(fname, win_idx) for _, _, fname, win_idx in self.samples]


# ==================================================================
# 集成加载与推理
# ==================================================================
def _torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:
        return torch.load(path, map_location=device, weights_only=False)


def load_ensemble(model_class, model_paths, device, verbose=True):
    """加载一组模型（ensemble），返回模型列表"""
    models = []
    for p in model_paths:
        model = model_class().to(device)
        state = _torch_load(p, device)
        if isinstance(state, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"  Warning! {os.path.basename(p)} 键不匹配 "
                  f"missing={len(missing)} unexpected={len(unexpected)}")
        model.eval()
        models.append(model)
        if verbose:
            n_param = sum(v.numel() for v in model.parameters())
            print(f"  [OK] {os.path.basename(p)}  params={n_param:,}")
    return models


@torch.no_grad()
def ensemble_predict(models, dataloader, device, num_classes=2):
    """
    对 dataloader 中所有样本做集成预测。

    返回：
      probs_all  : [M, N, C]  每个成员模型的 softmax 概率
      mean_probs : [N, C]     集成平均概率
      labels     : [N]
    """
    models = [m.to(device).eval() for m in models]
    N = len(dataloader.dataset)
    M = len(models)
    probs_all = np.zeros((M, N, 2), dtype=np.float32)
    labels = np.zeros((N,), dtype=np.int64)

    start = 0
    for x, y in dataloader:
        x = x.to(device, non_blocking=True)
        end = start + x.shape[0]
        for m_idx, model in enumerate(models):
            logits = model(x)
            probs_all[m_idx, start:end, :] = F.softmax(logits, dim=1).cpu().numpy()
        labels[start:end] = y.numpy()
        start = end

    mean_probs = probs_all.mean(axis=0)
    return probs_all, mean_probs, labels


# ==================================================================
# 不确定性度量
# ==================================================================
def predictive_entropy(probs):
    """预测熵 H[ p(y|x, D) ]，probs: [N, C]"""
    eps = 1e-12
    return -np.sum(probs * np.log(probs + eps), axis=1)


def expected_entropy(probs_all):
    """期望熵 E_m[ H[ p(y|x, w_m) ] ]，probs_all: [M, N, C]"""
    eps = 1e-12
    ent = -np.sum(probs_all * np.log(probs_all + eps), axis=2)   # [M, N]
    return ent.mean(axis=0)


def mutual_information(probs_all):
    """互信息（BALD）= H[E_m p] - E_m[H[p]]，返回 [N,]"""
    mean_p = probs_all.mean(axis=0)
    return predictive_entropy(mean_p) - expected_entropy(probs_all)


def ensemble_variance(probs_all):
    """各类别方差之和，返回 [N,]"""
    return probs_all.var(axis=0).sum(axis=1)


# ==================================================================
# 结果保存
# ==================================================================
def build_result_df(mean_probs, probs_all, labels, meta=None):
    """每样本一行的结果表"""
    preds = np.argmax(mean_probs, axis=1)
    df = pd.DataFrame({
        "label": labels,
        "pred": preds,
        "mean_p_class0": mean_probs[:, 0],
        "mean_p_class1": mean_probs[:, 1],
        "predictive_entropy": predictive_entropy(mean_probs),
        "mutual_information": mutual_information(probs_all),
        "ensemble_var_sum": ensemble_variance(probs_all),
    })
    if meta is not None:
        df.insert(0, "source_file", [m[0] for m in meta])
        df.insert(1, "window_index", [m[1] for m in meta])
    return df


def save_results(save_dir, df, probs_all, labels, metrics_text):
    os.makedirs(save_dir, exist_ok=False)

    csv_path = os.path.join(save_dir, "ensemble_uncertainty_results.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[保存] {csv_path}")

    # 附加每个成员模型的逐类概率
    M, N, C = probs_all.shape
    flattened = probs_all.transpose(1, 0, 2).reshape(N, M * C)
    cols = [f"model{m}_p_class{c}" for m in range(M) for c in range(C)]
    df2 = pd.concat([df, pd.DataFrame(flattened, columns=cols)], axis=1)

    xlsx_path = os.path.join(save_dir, "ensemble_uncertainty_results_full.xlsx")
    df2.to_excel(xlsx_path, index=False)
    print(f"[保存] {xlsx_path}")

    txt_path = os.path.join(save_dir, "ensemble_metrics.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(metrics_text)
    print(f"[保存] {txt_path}")
    return csv_path, xlsx_path, txt_path


# ==================================================================
# 主流程
# ==================================================================
def main():
    print("=" * 66)
    print("START -- Ensemble Uncertainty (CNN / WaveCNN2D_CNN, npy input)")
    print("=" * 66)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    # ---------------- 找模型 ----------------
    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(f"模型目录不存在: {MODEL_DIR}")
    model_paths = sorted(
        os.path.join(MODEL_DIR, f) for f in os.listdir(MODEL_DIR) if f.endswith(".pth")
    )
    if not model_paths:
        raise FileNotFoundError(f"未在 {MODEL_DIR} 找到 .pth 模型")
    print(f"共找到 {len(model_paths)} 个模型：")
    for p in model_paths:
        print("  " + p)

    # ---------------- 数据 ----------------
    dataset = AvalancheNpyDataset(DATA_AVALANCHE, DATA_NOISE,
                                  max_len=MAX_LEN, window_size=WINDOW_SIZE,
                                  step_size=STEP_SIZE, noise_ratio=NOISE_RATIO,
                                  seed=SEED)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    meta = dataset.meta()

    # ---------------- 集成推理 ----------------
    print("\n加载 ensemble ...")
    models = load_ensemble(WaveCNN2D_CNN, model_paths, device)

    print("\n开始预测 ...")
    probs_all, mean_probs, labels = ensemble_predict(models, loader, device, num_classes=2)
    print(f"probs_all = {probs_all.shape}, mean_probs = {mean_probs.shape}")

    # ---------------- 指标 ----------------
    preds = np.argmax(mean_probs, axis=1)
    oa = accuracy_score(labels, preds)
    try:
        auc = roc_auc_score(labels, mean_probs[:, 1])
    except Exception:
        auc = float("nan")
    cm = confusion_matrix(labels, preds, labels=[0, 1])

    pe = predictive_entropy(mean_probs)
    mi = mutual_information(probs_all)
    var = ensemble_variance(probs_all)
    correct = (preds == labels)

    lines = []
    lines.append("Ensemble uncertainty analysis (WaveCNN2D_CNN / npy)")
    lines.append("=" * 66)
    lines.append(f"model_dir        : {MODEL_DIR}")
    lines.append(f"num_models       : {len(model_paths)}")
    lines.append(f"data_avalanche   : {DATA_AVALANCHE}")
    lines.append(f"data_noise       : {DATA_NOISE}")
    lines.append(f"max_len/window/step : {MAX_LEN}/{WINDOW_SIZE}/{STEP_SIZE}")
    lines.append(f"noise_ratio      : {NOISE_RATIO}")
    lines.append(f"samples          : {len(labels)} (avalanche={int((labels == 1).sum())}, "
                 f"noise={int((labels == 0).sum())})")
    lines.append("")
    lines.append(f"Ensemble OA      : {oa:.6f}")
    lines.append(f"Ensemble AUC     : {auc:.6f}")
    lines.append("")
    lines.append("Confusion matrix (rows=true 0/1, cols=pred 0/1):")
    lines.append(f"  {cm.tolist()}")
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        tpr = tp / (tp + fn) if (tp + fn) else float("nan")
        fpr = fp / (fp + tn) if (fp + tn) else float("nan")
        lines.append(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
        lines.append(f"  TPR(recall)={tpr:.4f}  FPR={fpr:.4f}")
    lines.append("")
    lines.append("Uncertainty statistics (mean / median):")
    for name, v in (("predictive_entropy", pe), ("mutual_information", mi),
                    ("ensemble_var_sum", var)):
        lines.append(f"  {name:<20} {v.mean():.6f} / {np.median(v):.6f}")
    lines.append("")
    lines.append("Uncertainty by correctness:")
    for name, v in (("predictive_entropy", pe), ("mutual_information", mi),
                    ("ensemble_var_sum", var)):
        lines.append(f"  {name:<20} correct={v[correct].mean():.6f}  "
                     f"wrong={v[~correct].mean() if (~correct).any() else float('nan'):.6f}")
    metrics_text = "\n".join(lines) + "\n"
    print("\n" + metrics_text)

    # ---------------- 保存 ----------------
    df = build_result_df(mean_probs, probs_all, labels, meta=meta)
    save_results(OUT_DIR, df, probs_all, labels, metrics_text)
    print("DONE.")


if __name__ == "__main__":
    main()
