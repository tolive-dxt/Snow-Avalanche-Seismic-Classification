# ANN-main.py
"""
主流程：OAON-ReLSTM / OAON-ReAttention 对比实验。
【OAON 已经训练完毕，不再重跑】
- 从 ./Result-CNN-LSTM-Attention-OAON/ 读取每轮 seed 与 init_checksum
  - 优先 xlsx Summary 的 Seed 列
  - fallback：遍历 *_best_model_*.txt 读 round_seed
- 用相同 seed 构造 ReLSTM / ReAttention，占位层保证共享层初始权重与 OAON 对齐
- 训练前做【不训练】的 WaveCNN2D() 构造，验证：
    (a) 完整 checksum 是否与 txt 记录一致  → 验证种子复现路径
    (b) OAON 共享子集 checksum 是否与新模型完整 checksum 一致 → 验证参数对齐
- 输出：
    ReLSTM      -> ./Result-ANN-ReLSTM-OAON/
    ReAttention -> ./Result-ANN-ReAttention-OAON/
"""
import os

DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import sys
import random
import secrets
import platform
import shutil
import socket
import getpass
import subprocess
import multiprocessing
import importlib.util
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from scipy.signal import decimate
import scipy
import pandas as pd
from sklearn.metrics import confusion_matrix


# ======================= 动态加载带连字符的模块 =======================
def _load_module_from_path(mod_name, path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
_ReLSTM_mod = _load_module_from_path("ANN_ReLSTM", os.path.join(_HERE, "ANN-ReLSTM.py"))
_ReAttention_mod = _load_module_from_path("ANN_ReAttention", os.path.join(_HERE, "ANN-ReAttention.py"))
WaveCNN2D_ReLSTM = _ReLSTM_mod.WaveCNN2D_ReLSTM
WaveCNN2D_ReAttention = _ReAttention_mod.WaveCNN2D_ReAttention


# ======================= 可复现性 =======================
def generate_seed():
    return secrets.randbelow(2**31 - 1)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def model_weight_checksum(model: nn.Module) -> float:
    return sum(p.detach().double().sum().item() for p in model.parameters())


# ======================= 从 OAON 结果读取种子 / 参考 checksum =======================
def read_oaon_records(oaon_dir,
                      model_name="CNN-LSTM-Attention-OAON"):
    """
    返回 list[dict]，按 round_index 排序：
      {'round_index', 'seed', 'init_checksum'(可选), 'txt_path', 'pth_path'}
    """
    records = []
    if not os.path.isdir(oaon_dir):
        print(f"[ERROR] OAON 结果目录不存在: {oaon_dir}")
        return records

    # --- 优先从 xlsx Summary 读 seed ---
    xlsx_path = os.path.join(oaon_dir, f"training_log_{model_name}.xlsx")
    seeds_from_xlsx = None
    if os.path.isfile(xlsx_path):
        try:
            df = pd.read_excel(xlsx_path, sheet_name="Summary")
            if "Seed" in df.columns:
                seeds_from_xlsx = [int(s) for s in df["Seed"].tolist()]
                print(f"[INFO] 从 {os.path.basename(xlsx_path)} Summary 读到 "
                      f"{len(seeds_from_xlsx)} 个 seed")
        except Exception as e:
            print(f"[WARN] 无法从 xlsx 读 seed: {e}")

    # --- 从 txt 读 round_seed 与 init_weight_checksum ---
    txt_files = []
    prefix = f"{model_name}_best_model_"
    for f in os.listdir(oaon_dir):
        if f.startswith(prefix) and f.endswith(".txt"):
            try:
                idx = int(f[len(prefix):-len(".txt")])
                txt_files.append((idx, os.path.join(oaon_dir, f)))
            except ValueError:
                pass
    txt_files.sort(key=lambda x: x[0])

    for idx, txt_path in txt_files:
        rec = {"round_index": idx, "txt_path": txt_path,
               "pth_path": txt_path[:-4] + ".pth"}
        with open(txt_path, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith("round_seed"):
                    try:
                        rec["seed"] = int(stripped.split(":", 1)[1].strip())
                    except (ValueError, IndexError):
                        pass
                elif stripped.startswith("init_weight_checksum"):
                    try:
                        rec["init_checksum"] = float(stripped.split(":", 1)[1].strip())
                    except (ValueError, IndexError):
                        pass
        records.append(rec)

    # --- 用 xlsx 的 seed 补 txt 缺失 ---
    if seeds_from_xlsx:
        for i, rec in enumerate(records):
            if "seed" not in rec and i < len(seeds_from_xlsx):
                rec["seed"] = seeds_from_xlsx[i]
                print(f"[INFO] round {rec['round_index']} 用 xlsx 的 seed 补全")

    # --- 筛掉仍缺 seed 的记录 ---
    valid_records = [r for r in records if "seed" in r]
    if len(valid_records) != len(records):
        print(f"[WARN] {len(records) - len(valid_records)} 个 round 缺少 seed，已过滤")
    return valid_records


def get_oaon_shared_checksum(seed, ref_mode):
    """
    set_seed(seed) 后立即构造 OAON（不训练），返回其共享子集 checksum：
      ref_mode == 'relstm'      : 排除 row_lstm.* / col_lstm.*
      ref_mode == 'reattention' : 排除 row_attn.* / col_attn.*
    同时返回 OAON 完整 checksum（用于对照 txt 里的 init_weight_checksum）。
    """
    set_seed(seed)
    oaon = WaveCNN2D()  # 只在 CPU 上构造，不训练，不搬 GPU
    full_ck = model_weight_checksum(oaon)
    shared = 0.0
    for name, p in oaon.named_parameters():
        if ref_mode == "relstm" and (name.startswith("row_lstm.") or
                                     name.startswith("col_lstm.")):
            continue
        if ref_mode == "reattention" and (name.startswith("row_attn.") or
                                          name.startswith("col_attn.")):
            continue
        shared += p.detach().double().sum().item()
    return full_ck, shared


# ======================= Dataset（与 OAON 保持一致） =======================
class WaveDatasetV2(Dataset):
    def __init__(self, event_dir, noise_dir, max_len, window_size, step_size, noise_ratio=1):
        self.samples = []
        self.labels = []
        self.window_size = window_size
        self.step_size = step_size
        self.max_len = max_len

        avalanche_samples = self._load_dir(event_dir)
        print(f"label:1 --> {len(avalanche_samples)} samples from {event_dir}")

        noise_samples = self._load_dir(noise_dir)
        print(f"label:0 --> {len(noise_samples)} samples from {noise_dir}")

        target_noise_num = int(len(avalanche_samples) * noise_ratio)
        if len(noise_samples) > target_noise_num:
            idx_keep = np.random.choice(len(noise_samples), target_noise_num, replace=False)
            print(f"Warning: imbalance! Avalanche={len(avalanche_samples)}, Noise={len(noise_samples)}")
            noise_samples = [noise_samples[i] for i in idx_keep]

        print(f"最终样本数量 --> Avalanche: {len(avalanche_samples)}, Noise: {len(noise_samples)}")

        self.samples = avalanche_samples + noise_samples
        self.labels = [1] * len(avalanche_samples) + [0] * len(noise_samples)

    def _load_dir(self, folder):
        matrices = []
        skipped_short = 0
        if not os.path.isdir(folder):
            print(f"[WARN] folder not found: {folder}")
            return matrices

        for file in sorted(os.listdir(folder)):
            if not file.lower().endswith('.npy'):
                continue
            path = os.path.join(folder, file)
            data = np.load(path)

            if data.ndim == 1:
                data = data.reshape(1, -1)

            for i in range(data.shape[0]):
                row = data[i].astype(np.float32)
                row = row - np.mean(row)
                if len(row) < self.max_len:
                    skipped_short += 1
                    continue
                matrix = self._convert_to_matrix(row)
                if matrix.shape[1] > 0:
                    matrices.append(matrix)

        if skipped_short > 0:
            print(f"[INFO] Skipped {skipped_short} too-short windows in {folder}")
        return matrices

    def _convert_to_matrix(self, data):
        if len(data) > self.max_len:
            downsample_factor = len(data) // self.max_len
            if downsample_factor > 1:
                data = decimate(data, downsample_factor)
            data = data[:self.max_len]
        num_cols = (len(data) - self.window_size) // self.step_size + 1
        matrix = np.zeros((self.window_size, num_cols), dtype=np.float32)
        for i in range(num_cols):
            start = i * self.step_size
            end = start + self.window_size
            matrix[:, i] = data[start:end]
        return matrix.astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]
        x = np.expand_dims(x, axis=0)
        y = self.labels[idx]
        return torch.tensor(x), torch.tensor(y)


# ======================= OAON 模型（仅作种子对齐参考，不训练） =======================
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, lstm_output):
        attn_weights = self.attn(lstm_output)
        attn_weights = torch.softmax(attn_weights, dim=1)
        return torch.sum(lstm_output * attn_weights, dim=1)


class FrequencyAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(FrequencyAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))


class WaveCNN2D(nn.Module):
    """OAON 原始结构，仅用于 set_seed(seed) 后构造以验证种子路径与共享层参数。"""
    def __init__(self):
        super(WaveCNN2D, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(2)

        self.freq_conv1d_1 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.freq_bn1d_1 = nn.BatchNorm1d(32)
        self.freq_conv1d_2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.freq_bn1d_2 = nn.BatchNorm1d(64)
        self.freq_conv1d_3 = nn.Conv1d(64, 96, kernel_size=5, padding=2)
        self.freq_bn1d_3 = nn.BatchNorm1d(96)

        self.freq_conv3 = nn.Conv1d(96, 96, kernel_size=3, padding=1)
        self.freq_conv5 = nn.Conv1d(96, 96, kernel_size=5, padding=2)
        self.freq_conv7 = nn.Conv1d(96, 96, kernel_size=7, padding=3)

        self.freq_attn = FrequencyAttention(96)

        dummy = torch.zeros(1, 1, 16, 16)
        out = self._forward_cnn(dummy)
        b, c, h, w = out.shape
        self.row_lstm_input = w * c
        self.col_lstm_input = h * c

        self.row_lstm = nn.LSTM(self.row_lstm_input, 384, 2,
                                bidirectional=True, batch_first=True, dropout=0.5)
        self.col_lstm = nn.LSTM(self.col_lstm_input, 384, 2,
                                bidirectional=True, batch_first=True, dropout=0.5)

        self.row_attn = Attention(768)
        self.col_attn = Attention(768)

        self.freq_weight = 1.5
        self.amp_weight = 1.0

        self.fc1 = nn.Linear(768 * 2, 384)
        self.fc2 = nn.Linear(384, 2)
        self.dropout = nn.Dropout(0.5)

    def _forward_cnn(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        b, c, h, w = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(b * w, c, h)

        x = F.relu(self.freq_bn1d_1(self.freq_conv1d_1(x)))
        x = F.relu(self.freq_bn1d_2(self.freq_conv1d_2(x)))
        x = F.relu(self.freq_bn1d_3(self.freq_conv1d_3(x)))

        x3 = F.relu(self.freq_conv3(x))
        x5 = F.relu(self.freq_conv5(x))
        x7 = F.relu(self.freq_conv7(x))
        x = x + x3 + x5 + x7
        x = self.freq_attn(x)

        x = x.view(b, w, 96, h).permute(0, 2, 3, 1).contiguous()
        return x

    def forward(self, x):
        x = self._forward_cnn(x)
        b, c, h, w = x.shape
        row_seq = x.permute(0, 2, 1, 3).contiguous().view(b, h, -1)
        row_out, _ = self.row_lstm(row_seq)
        row_feat = self.row_attn(row_out)
        col_seq = x.permute(0, 3, 1, 2).contiguous().view(b, w, -1)
        col_out, _ = self.col_lstm(col_seq)
        col_feat = self.col_attn(col_out)
        row_feat = row_feat * self.freq_weight
        col_feat = col_feat * self.amp_weight
        feat = torch.cat([row_feat, col_feat], dim=1)
        x = F.relu(self.fc1(feat))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# ======================= EarlyStopping =======================
class EarlyStopping:
    def __init__(self, patience, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_acc = None
        self.early_stop = False

    def __call__(self, val_acc, model, path):
        if self.best_acc is None:
            self.best_acc = val_acc
            self.save_checkpoint(model, path)
        elif val_acc < self.best_acc + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_acc = val_acc
            self.save_checkpoint(model, path)
            self.counter = 0

    def save_checkpoint(self, model, path):
        torch.save(model.state_dict(), path)
        if self.verbose:
            print(f"Validation accuracy increased. Saving model to {path}")


# ======================= 环境信息（原样保留） =======================
def _get_cpu_model():
    try:
        if platform.system() == "Windows":
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "name"], stderr=subprocess.DEVNULL
            ).decode(errors="ignore")
            lines = [l.strip() for l in out.splitlines()
                     if l.strip() and l.strip().lower() != "name"]
            if lines:
                return lines[0]
        elif platform.system() == "Linux":
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "model name" in line:
                        return line.split(":", 1)[1].strip()
        elif platform.system() == "Darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"]
            ).decode().strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _get_gpu_driver_version():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode(errors="ignore")
        versions = [l.strip() for l in out.splitlines() if l.strip()]
        return "; ".join(versions) if versions else "unknown"
    except Exception:
        return "unknown"


def collect_env_info():
    info = {}
    try:
        info["hostname"] = socket.gethostname()
    except Exception:
        info["hostname"] = "unknown"
    try:
        info["username"] = getpass.getuser()
    except Exception:
        info["username"] = "unknown"

    info["OS_platform"]      = platform.platform()
    info["OS_system"]        = platform.system()
    info["OS_release"]       = platform.release()
    info["OS_version"]       = platform.version()
    info["machine_arch"]     = platform.machine()
    info["processor_string"] = platform.processor() or "unknown"

    info["cpu_model"] = _get_cpu_model()
    try:
        info["cpu_logical_cores"] = multiprocessing.cpu_count()
    except Exception:
        info["cpu_logical_cores"] = "unknown"

    try:
        import psutil
        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        mem = psutil.virtual_memory()
        info["ram_total_GB"]     = f"{mem.total / (1024 ** 3):.2f}"
        info["ram_available_GB"] = f"{mem.available / (1024 ** 3):.2f}"
    except Exception:
        info["cpu_physical_cores"] = "unknown (psutil not installed)"
        info["ram_total_GB"]       = "unknown (psutil not installed)"
        info["ram_available_GB"]   = "unknown (psutil not installed)"

    try:
        info["disk_free_GB"] = f"{shutil.disk_usage('.').free / (1024 ** 3):.2f}"
    except Exception:
        info["disk_free_GB"] = "unknown"

    info["python_version"]        = sys.version.replace("\n", " ")
    info["python_implementation"] = platform.python_implementation()
    info["python_executable"]     = sys.executable

    info["torch_version"]       = torch.__version__
    info["torch_cuda_compiled"] = torch.version.cuda if torch.version.cuda else "None (CPU-only build)"
    info["cuda_available"]      = torch.cuda.is_available()
    try:
        info["cudnn_version"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "N/A"
    except Exception:
        info["cudnn_version"] = "unknown"

    if torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        info["gpu_count"]      = n_gpu
        info["gpu_names"]      = "; ".join(torch.cuda.get_device_name(i) for i in range(n_gpu))
        info["gpu_memory_GB"]  = "; ".join(
            f"{torch.cuda.get_device_properties(i).total_memory / (1024 ** 3):.2f}"
            for i in range(n_gpu)
        )
        info["gpu_compute_capability"] = "; ".join(
            f"{torch.cuda.get_device_capability(i)}" for i in range(n_gpu)
        )
        info["gpu_driver_version"] = _get_gpu_driver_version()
    else:
        info["gpu_count"]              = 0
        info["gpu_names"]              = "N/A"
        info["gpu_memory_GB"]          = "N/A"
        info["gpu_compute_capability"] = "N/A"
        info["gpu_driver_version"]     = "N/A"

    info["numpy_version"]  = np.__version__
    info["pandas_version"] = pd.__version__
    info["scipy_version"]  = scipy.__version__

    try:
        import sklearn
        info["sklearn_version"] = sklearn.__version__
    except Exception:
        info["sklearn_version"] = "unknown"

    try:
        import openpyxl
        info["openpyxl_version"] = openpyxl.__version__
    except Exception:
        info["openpyxl_version"] = "unknown"

    return info


# ======================= 参数记录 =======================
def save_model_info_txt(info_path, model, config):
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write("=" * 78 + "\n")
        f.write(f"MODEL TRAINING RECORD - {config.get('model_name', 'unknown')}\n")
        f.write(f"Saved at      : {datetime.now().isoformat(timespec='seconds')}\n")
        f.write("=" * 78 + "\n\n")

        f.write("[Reproducibility note]\n")
        f.write(
            "本次运行直接复用 OAON 已保存的 round_seed（来自\n"
            "Result-CNN-LSTM-Attention-OAON 下的 xlsx/txt），不重新生成。\n"
            "本模型 __init__ 按 OAON 顺序构造了占位层（构造后丢弃，不入 state_dict），\n"
            "使 RNG 消耗序列与 OAON 完全相同，因此：\n"
            "  - OAON-ReLSTM     : CNN 前端 / Attention / fc1 / fc2 初始权重与 OAON 逐位一致\n"
            "  - OAON-ReAttention: CNN 前端 / LSTM / fc1 / fc2 初始权重与 OAON 逐位一致\n"
            "验证结果见本节末尾的共享层 checksum 对比（容差 1e-2）。\n\n"
        )

        f.write("[Environment]\n")
        env_info = config.get("env_info")
        if env_info is None:
            env_info = collect_env_info()
        for k, v in env_info.items():
            f.write(f"{k:30s}: {v}\n")
        f.write("\n")

        for section in ("seeds", "hyperparams", "data_paths", "training_info"):
            title = {
                "seeds":         "[Random seeds]",
                "hyperparams":   "[Hyperparameters]",
                "data_paths":    "[Data paths]",
                "training_info": "[Training info]",
            }[section]
            f.write(title + "\n")
            for k, v in config.get(section, {}).items():
                f.write(f"{k:26s}: {v}\n")
            f.write("\n")

        f.write("[Model architecture]\n")
        f.write(str(model) + "\n\n")

        total_params     = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        f.write(f"Total parameters     : {total_params:,}\n")
        f.write(f"Trainable parameters : {trainable_params:,}\n")


# ======================= 推理 / 评估（原样） =======================
def evaluate(model, dataloader, device, criterion):
    model.eval()
    total_loss, total_correct, total_num = 0, 0, 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item() * y.size(0)
            total_correct += (torch.argmax(outputs, dim=1) == y).sum().item()
            total_num += y.size(0)
    return total_loss / total_num, total_correct / total_num


def predict_class_probabilities(model, dataloader, device, target_class):
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            outputs = model(x)
            prob = torch.softmax(outputs, dim=1)[:, target_class]
            probs.extend(prob.cpu().numpy())
    return probs


def load_model(path, device, model_class):
    model = model_class().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def exam(path, dataloader, device, i, model_class):
    model = load_model(path, device, model_class)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            outputs = model(x)
            all_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            all_labels.extend(y.numpy())
    cm = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm, index=["Noise", "Avalanche"], columns=["Noise", "Avalanche"])
    return cm, cm_df


def gen(path, val_dataloader, device, model_class):
    model = load_model(path, device, model_class)
    val_preds, val_labels = [], []
    with torch.no_grad():
        for x, y in val_dataloader:
            x = x.to(device)
            outputs = model(x)
            val_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            val_labels.extend(y.numpy())
    cm = confusion_matrix(val_labels, val_preds)
    cm_df = pd.DataFrame(cm, index=["Noise", "Avalanche"], columns=["Noise", "Avalanche"])
    return cm, cm_df


# ======================= 单次实验（训练 + 泛化） =======================
def run_experiment(
    type_name,
    avalanche_source,
    noise_source,
    *,
    model_class,
    seeds,
    oaon_ref_records,
    ref_mode,          # 'relstm' or 'reattention'
    env_info=None,
    max_len=256,
    window=16,
    step=16,
    loop=64,
    patience=8,
    batch_size=16,
    lr=0.001,
    noise_ratio=1,
    root_dir=DATA_ROOT,
    device=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if env_info is None:
        env_info = collect_env_info()

    type = type_name
    save_dir = f"./Result-{type}"
    os.makedirs(save_dir, exist_ok=True)

    avalanche_root = os.path.join(root_dir, avalanche_source)
    noise_root     = os.path.join(root_dir, noise_source)

    Data_fold_1 = os.path.join(avalanche_root, "train-avalanche")
    Data_fold_3 = os.path.join(avalanche_root, "val-avalanche")
    Data_fold_5 = os.path.join(avalanche_root, "test-avalanche")
    Data_fold_4 = os.path.join(noise_root, "val-noise-selected")
    Data_fold_6 = os.path.join(noise_root, "test-noise-selected")

    if not os.path.isdir(noise_root):
        print(f"[{type}] [WARN] noise_root not found: {noise_root}, skip.")
        return

    noise_folders = sorted([
        os.path.join(noise_root, d)
        for d in os.listdir(noise_root)
        if d.startswith("train-noise-selected-")
    ])
    n = len(noise_folders)
    print(f"\n{'=' * 74}")
    print(f"[{type}] Avalanche source : {avalanche_source}  ({avalanche_root})")
    print(f"[{type}] Noise source     : {noise_source}      ({noise_root})")
    print(f"[{type}] Detected {n} noise folders.")
    print(f"{'=' * 74}")

    if n == 0:
        print(f"[{type}] [WARN] No train-noise-selected-* under {noise_root}, skip.")
        return

    n = min(n, len(seeds))
    if len(seeds) < len(noise_folders):
        print(f"[{type}] [WARN] 只取前 {n} 轮（seeds 数量 {len(seeds)} < noise_folders 数量 {len(noise_folders)}）")

    excel_path = os.path.join(save_dir, f"training_log_{type}.xlsx")
    print(f"[{type}] ************* Training *************")
    all_results = []

    with pd.ExcelWriter(excel_path, engine='openpyxl', mode='w') as writer:
        for i in range(n):
            seed = seeds[i]
            ref_rec = oaon_ref_records[i] if i < len(oaon_ref_records) else None

            # ---------- 训练前验证 ----------
            full_ck_ref, shared_ref = get_oaon_shared_checksum(seed, ref_mode)
            full_ck_recorded = (ref_rec or {}).get("init_checksum")

            seed_path_ok = None
            if full_ck_recorded is not None:
                diff = abs(full_ck_ref - full_ck_recorded)
                seed_path_ok = diff < 1e-2
                flag = "✅" if seed_path_ok else "⚠️ "
                print(f"[{type}] {flag} Seed 复现验证 (round {i + 1}): "
                      f"OAON_current={full_ck_ref:.6e}, recorded={full_ck_recorded:.6e}, "
                      f"diff={diff:.2e}")

            # 构造本模型
            set_seed(seed)
            model = model_class().to(device)
            new_full_ck = model_weight_checksum(model)

            # 共享层对齐验证：本模型所有参数都属于 OAON 的共享子集
            shared_ok = abs(new_full_ck - shared_ref) < 1e-2
            flag = "✅" if shared_ok else "⚠️ "
            print(f"[{type}] {flag} 共享层对齐验证 (round {i + 1}): "
                  f"OAON_shared={shared_ref:.6e}, {type}_init={new_full_ck:.6e}, "
                  f"diff={abs(new_full_ck - shared_ref):.2e}")

            init_ck = new_full_ck
            print(f"[{type}] 🔁 Round: {i + 1}  |  seed = {seed}  (from OAON record)")

            # ---------- 数据加载 ----------
            Data_fold_2 = noise_folders[i]
            print(f"[{type}] Using noise folder: {Data_fold_2}")

            train_dataset = WaveDatasetV2(Data_fold_1, Data_fold_2, max_len, window, step,
                                          noise_ratio=noise_ratio)
            val_dataset   = WaveDatasetV2(Data_fold_3, Data_fold_4, max_len, window, step,
                                          noise_ratio=noise_ratio)

            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            early_stopping = EarlyStopping(patience=patience, verbose=True)

            epoch_logs = []
            for epoch in range(loop):
                model.train()
                running_loss, correct, total = 0, 0, 0
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    outputs = model(x)
                    loss = criterion(outputs, y)
                    loss.backward()
                    optimizer.step()

                    running_loss += loss.item() * y.size(0)
                    correct += (torch.argmax(outputs, dim=1) == y).sum().item()
                    total += y.size(0)

                epoch_loss = running_loss / total
                epoch_acc  = correct / total
                val_loss, val_acc = evaluate(model, val_loader, device, criterion)

                print(f"[{type}] Epoch [{epoch + 1}/{loop}] "
                      f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

                epoch_logs.append({
                    "Epoch": epoch + 1,
                    "Train Loss": epoch_loss,
                    "Train Accuracy": epoch_acc,
                    "Val Loss": val_loss,
                    "Val Accuracy": val_acc,
                })

                path = f"{save_dir}/{type}_best_model_{i}.pth"
                early_stopping(val_acc, model, path)
                if early_stopping.early_stop:
                    print(f"[{type}] Early stopping triggered.")
                    break

            # ---------- 记录 ----------
            info_path = f"{save_dir}/{type}_best_model_{i}.txt"
            config = {
                "model_name": type,
                "env_info": env_info,
                "seeds": {
                    "round_seed": seed,
                    "seed_source": "reused from Result-CNN-LSTM-Attention-OAON/*.txt "
                                   f"(round_index={ref_rec.get('round_index') if ref_rec else '?'})",
                    "shared_across_experiments": True,
                    "round_index": i,
                    "seed_reproduce_ok": seed_path_ok,
                    "oaon_full_checksum_at_this_seed": f"{full_ck_ref:.12e}",
                    "oaon_recorded_init_checksum": (f"{full_ck_recorded:.12e}"
                                                    if full_ck_recorded is not None else "N/A"),
                    "oaon_shared_subset_checksum": f"{shared_ref:.12e}",
                    f"{type}_init_checksum": f"{init_ck:.12e}",
                    "shared_layer_match": shared_ok,
                },
                "hyperparams": {
                    "max_len": max_len,
                    "window_size": window,
                    "step_size": step,
                    "num_epochs": loop,
                    "patience": patience,
                    "batch_size": batch_size,
                    "learning_rate": lr,
                    "noise_ratio": noise_ratio,
                    "optimizer": "Adam",
                    "loss_function": "CrossEntropyLoss",
                    "device": str(device),
                },
                "data_paths": {
                    "avalanche_source": avalanche_source,
                    "noise_source": noise_source,
                    "train_avalanche": Data_fold_1,
                    "train_noise":     Data_fold_2,
                    "val_avalanche":   Data_fold_3,
                    "val_noise":       Data_fold_4,
                },
                "training_info": {
                    "best_val_acc":  early_stopping.best_acc,
                    "epochs_trained": len(epoch_logs),
                    "train_samples": len(train_dataset),
                    "val_samples":   len(val_dataset),
                    "train_avalanche_samples": int(sum(train_dataset.labels)),
                    "train_noise_samples":     int(len(train_dataset.labels) - sum(train_dataset.labels)),
                    "val_avalanche_samples":   int(sum(val_dataset.labels)),
                    "val_noise_samples":       int(len(val_dataset.labels) - sum(val_dataset.labels)),
                },
            }
            save_model_info_txt(info_path, model, config)
            print(f"[{type}] 📝 Model info saved: {info_path}")

            df_epoch_logs = pd.DataFrame(epoch_logs)
            df_epoch_logs.to_excel(writer, sheet_name=f"Round_{i + 1}", index=False)

            cm, cm_df = exam(path, train_loader, device, i, model_class)
            TN, FP, FN, TP = cm.ravel()
            accuracy  = (TP + TN) / cm.sum()
            precision = TP / (TP + FP) if (TP + FP) else 0.0
            recall    = TP / (TP + FN) if (TP + FN) else 0.0
            f1_score  = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

            all_results.append(pd.DataFrame({
                "Round": [i + 1],
                "Seed": [seed],
                "Init_Checksum": [f"{init_ck:.12e}"],
                "Shared_Layer_Match": [shared_ok],
                "Epochs_Trained": [len(epoch_logs)],
                "TN": [TN], "FP": [FP], "FN": [FN], "TP": [TP],
                "Accuracy":  [accuracy],
                "Precision": [precision],
                "Recall":    [recall],
                "F1-Score":  [f1_score],
            }))
            print(f"[{type}] ✅ Train Accuracy: {accuracy:.4f}")

        all_results_df = pd.concat(all_results, ignore_index=True)
        all_results_df.to_excel(writer, sheet_name="Summary", index=False)

    print(f"[{type}] 📄 Training done.")

    # ==================== 泛化 ====================
    print(f"\n[{type}] ************* Generalization *************")
    all_results = []
    prob_excel_path = os.path.join(save_dir, f"Generalization_{type}-probability.xlsx")
    prob_writer = pd.ExcelWriter(prob_excel_path, engine="openpyxl")

    test_dataset = WaveDatasetV2(Data_fold_5, Data_fold_6, max_len, window, step,
                                 noise_ratio=noise_ratio)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    for i in range(n):
        print(f"[{type}] 🔁 Round: {i + 1}  |  seed = {seeds[i]}")
        path = f"{save_dir}/{type}_best_model_{i}.pth"
        cm, cm_df = gen(path, test_dataloader, device, model_class)
        model = load_model(path, device, model_class)

        labels_array = np.array(test_dataset.labels)
        total_num = len(labels_array)
        df_num    = np.sum(labels_array == 1)
        noise_num = np.sum(labels_array == 0)
        print(f"[{type}] Test: total={total_num} | Avalanche={df_num} | Noise={noise_num}")

        avalanche_loader = DataLoader(
            Subset(test_dataset, np.where(labels_array == 1)[0]),
            batch_size=batch_size, shuffle=False)
        noise_loader = DataLoader(
            Subset(test_dataset, np.where(labels_array == 0)[0]),
            batch_size=batch_size, shuffle=False)

        df_probs    = predict_class_probabilities(model, avalanche_loader, device, target_class=1)
        noise_probs = predict_class_probabilities(model, noise_loader,     device, target_class=0)

        max_len_results = max(len(df_probs), len(noise_probs))
        pd.DataFrame({
            "DF→DF_Prob":       df_probs    + [None] * (max_len_results - len(df_probs)),
            "Noise→Noise_Prob": noise_probs + [None] * (max_len_results - len(noise_probs)),
        }).to_excel(prob_writer, sheet_name=f"Model_{i}", index=False)

        TN, FP, FN, TP = cm.ravel()
        accuracy  = (TP + TN) / cm.sum()
        precision = TP / (TP + FP) if (TP + FP) else 0.0
        recall    = TP / (TP + FN) if (TP + FN) else 0.0
        f1_score  = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        all_results.append(pd.DataFrame({
            "Round": [i + 1],
            "Seed": [seeds[i]],
            "TN": [TN], "FP": [FP], "FN": [FN], "TP": [TP],
            "Accuracy":  [accuracy],
            "Precision": [precision],
            "Recall":    [recall],
            "F1-Score":  [f1_score],
        }))
        print(f"[{type}] ✅ Generalization Accuracy: {accuracy:.4f}")

    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_excel(
        f"{save_dir}/Generalization_confusion_matrix_report_all.xlsx",
        sheet_name="Summary", index=False)
    prob_writer.close()
    print(f"[{type}] 📄 Generalization done.\n")


# ======================= 主入口 =======================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CUDA Available:", torch.cuda.is_available())

    ROOT_DIR = DATA_ROOT
    OAON_RESULT_DIR = "./Result-CNN-LSTM-Attention-OAON"
    OAON_MODEL_NAME = "CNN-LSTM-Attention-OAON"

    # ---------- 环境信息（一次性收集） ----------
    ENV_INFO = collect_env_info()
    print("\n" + "=" * 74)
    print("[Environment Info] （将写入每个 _best_model_*.txt）")
    for k, v in ENV_INFO.items():
        print(f"  {k:30s}: {v}")
    print("=" * 74 + "\n")

    # ---------- 从已完成的 OAON 结果里读取 seeds ----------
    print("=" * 74)
    print(f"[OAON records] 从 {OAON_RESULT_DIR} 读取已保存的 seed 与 init_checksum …")
    oaon_ref_records = read_oaon_records(OAON_RESULT_DIR, OAON_MODEL_NAME)

    if not oaon_ref_records:
        print(f"[ERROR] 未能从 {OAON_RESULT_DIR} 读取任何 OAON 记录。")
        print("        请确认 OAON 训练结果目录存在，且包含：")
        print(f"        - training_log_{OAON_MODEL_NAME}.xlsx，或")
        print(f"        - {OAON_MODEL_NAME}_best_model_{{i}}.txt")
        sys.exit(1)

    print(f"[OAON records] 共 {len(oaon_ref_records)} 轮：")
    for rec in oaon_ref_records:
        ck_str = (f"{rec['init_checksum']:.6e}"
                  if 'init_checksum' in rec else "N/A")
        print(f"  Round {rec['round_index']:2d}  seed = {rec['seed']:<12d}  "
              f"init_checksum = {ck_str}")
    print("=" * 74 + "\n")

    shared_seeds = [r["seed"] for r in oaon_ref_records]

    # ---------- 训练两个新实验 ----------
    EXPERIMENTS = [
        # (type_name,          model_class,           ref_mode)
        ("ANN-ReLSTM-OAON",    WaveCNN2D_ReLSTM,     "relstm"),
        ("ANN-ReAttention-OAON", WaveCNN2D_ReAttention, "reattention"),
    ]

    for type_name, model_class, ref_mode in EXPERIMENTS:
        print("\n" + "#" * 74)
        print(f"# 开始训练：{type_name}   (data source: origin/origin, ref_mode={ref_mode})")
        print("#" * 74)
        run_experiment(
            type_name=type_name,
            avalanche_source="origin",
            noise_source="origin",
            model_class=model_class,
            seeds=shared_seeds,
            oaon_ref_records=oaon_ref_records,
            ref_mode=ref_mode,
            env_info=ENV_INFO,
            max_len=256,
            window=16,
            step=16,
            loop=64,
            patience=8,
            batch_size=16,
            lr=0.001,
            noise_ratio=1,
            root_dir=ROOT_DIR,
            device=device,
        )

    print("🎉 全部实验完成。结果已保存到：")
    print(f"  - ./Result-ANN-ReLSTM-OAON/")
    print(f"  - ./Result-ANN-ReAttention-OAON/")
