# CNN-Only-Add-main.py
"""
CNN-only vs CNN-only-Add 对比实验。
- CNN-only（ANN-CNN-Only-OAON）已完成（不重跑）
- CNN-only-Add：模型结构与构造顺序完全等同 CNN-only（CNN.py: WaveCNN2D_CNN，
                即纯 CNN 前端 + mean pooling + fc1/fc2，无 freq_attn / LSTM / Attention），
                仅训练数据不同：
                  Avalanche = origin/*-avalanche  +  Avalanche-Add/*-avalanche
                  Noise     = ANN-Add/{train-noise-selected-1..4, val-noise-selected, test-noise-selected}
- 从 ./Result-ANN-CNN-Only-OAON/ 读取每轮 seed 与 init_checksum
- 用相同 seed 构造 CNN-only-Add，训练前打印初始 checksum 对照
- 输出自动创建：./Result-ANN-CNN-Only-OAON-Add/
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

# 对标模型：直接复用 CNN.py 中的 CNN-only 结构，保证与对标实验完全同一份代码
from CNN import WaveCNN2D_CNN


# ======================= 可复现性 =======================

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


# ======================= 从 CNN-only 结果读取种子 / checksum =======================

def read_ref_records(ref_dir, ref_model_name="ANN-CNN-Only-OAON"):
    """读取对标实验（CNN-only）保存的 round_seed 与 init_checksum。

    CNN-only 主流程在 txt 中写入的键名是 "{ref_model_name}_init_checksum"
    （CNN-only 模型本身不含 freq_attn / LSTM / Attention，该值即该模型全部参数的
     checksum，与 CNN-only-Add 的 model_weight_checksum 可直接比较）；
    同时兼容 OAON 主流程使用的 "init_weight_checksum" 写法。
    """
    records = []
    if not os.path.isdir(ref_dir):
        print(f"[ERROR] 对标结果目录不存在: {ref_dir}")
        return records

    xlsx_path = os.path.join(ref_dir, f"training_log_{ref_model_name}.xlsx")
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

    primary_ck_key = f"{ref_model_name}_init_checksum"
    fallback_ck_key = "init_weight_checksum"

    txt_files = []
    prefix = f"{ref_model_name}_best_model_"
    for f in os.listdir(ref_dir):
        if f.startswith(prefix) and f.endswith(".txt"):
            try:
                idx = int(f[len(prefix):-len(".txt")])
                txt_files.append((idx, os.path.join(ref_dir, f)))
            except ValueError:
                pass
    txt_files.sort(key=lambda x: x[0])

    for idx, txt_path in txt_files:
        rec = {"round_index": idx, "txt_path": txt_path,
               "pth_path": txt_path[:-4] + ".pth"}
        with open(txt_path, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s.startswith("round_seed"):
                    try:
                        rec["seed"] = int(s.split(":", 1)[1].strip())
                    except (ValueError, IndexError):
                        pass
                elif s.startswith(primary_ck_key):
                    try:
                        rec["init_checksum"] = float(s.split(":", 1)[1].strip())
                    except (ValueError, IndexError):
                        pass
                elif s.startswith(fallback_ck_key) and "init_checksum" not in rec:
                    try:
                        rec["init_checksum"] = float(s.split(":", 1)[1].strip())
                    except (ValueError, IndexError):
                        pass
        records.append(rec)

    if seeds_from_xlsx:
        for i, rec in enumerate(records):
            if "seed" not in rec and i < len(seeds_from_xlsx):
                rec["seed"] = seeds_from_xlsx[i]

    valid = [r for r in records if "seed" in r]
    if len(valid) != len(records):
        print(f"[WARN] {len(records) - len(valid)} 个 round 缺少 seed，已过滤")
    return valid


# ======================= Dataset =======================

class WaveDatasetV2(Dataset):
    def __init__(self, event_dirs, noise_dir, max_len, window_size, step_size, noise_ratio=1):
        self.samples = []
        self.labels = []
        self.window_size = window_size
        self.step_size = step_size
        self.max_len = max_len

        if isinstance(event_dirs, (list, tuple)):
            event_dirs = list(event_dirs)
        else:
            event_dirs = [event_dirs]

        avalanche_samples = []
        for d in event_dirs:
            samples = self._load_dir(d)
            print(f"label:1 --> {len(samples)} samples from {d}")
            avalanche_samples.extend(samples)

        noise_samples = self._load_dir(noise_dir)
        print(f"label:0 --> {len(noise_samples)} samples from {noise_dir}")

        target_noise_num = int(len(avalanche_samples) * noise_ratio)
        if len(noise_samples) > target_noise_num:
            idx_keep = np.random.choice(len(noise_samples), target_noise_num, replace=False)
            print(f"Warning: imbalance! Avalanche={len(avalanche_samples)}, Noise={len(noise_samples)}")
            noise_samples = [noise_samples[i] for i in idx_keep]

        print(f"最终样本数量 --> Avalanche: {len(avalanche_samples)}, Noise: {len(noise_samples)}")

        self.samples = avalanche_samples + noise_samples
        self.labels  = [1] * len(avalanche_samples) + [0] * len(noise_samples)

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


# ======================= CNN-only 模型（对标 CNN.py，完全一致） =======================
#
# 对标模型：CNN.py 中的 WaveCNN2D_CNN（已在文件顶部导入）
#   - 保留：conv1/bn1/pool + freq_conv1d_1..3 + freq_conv3/5/7
#           + fc1(1536→384) / fc2(384→2) / dropout(0.5)
#   - 去除：freq_attn（前端 FrequencyAttention）、row_lstm/col_lstm、row_attn/col_attn
#   - 时序聚合改为对 row/col 序列做 mean pooling，再按 freq_weight/amp_weight 加权拼接
# 构造顺序与 CNN-only 完全相同（含占位 freq_attn / LSTM / Attention 的 RNG 对齐），
# 因此同一 seed 下本流程的初始权重与对标模型逐位一致，checksum 可直接对照。
# ==============================================================================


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


# ======================= 环境信息 =======================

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
            "本次实验直接复用 CNN-only（ANN-CNN-Only-OAON）已保存的 round_seed（来自\n"
            "Result-ANN-CNN-Only-OAON 下的 xlsx/txt），不重新生成。\n"
            "CNN-only-Add 使用与 CNN-only 完全相同的模型（CNN.py: WaveCNN2D_CNN）与构造顺序，\n"
            "在相同 seed 下构造可得到与 CNN-only 逐位一致的初始权重。\n"
            "CNN-only-Add 与 CNN-only 的唯一差别是训练数据：\n"
            "  Avalanche = origin/*-avalanche  +  Avalanche-Add/*-avalanche\n"
            "  Noise     = ANN-Add/{train-noise-selected-1..4, val-noise-selected, test-noise-selected}\n"
            "  （noise 由 select_noise_add.py 重新抽取，Avalanche:Noise = 1:1）\n"
            "注：CNN-only 模型不含 freq_attn / LSTM / Attention，\n"
            "    故本文件中的 init_checksum 即为与对标模型可比的共享层（全参数）checksum。\n\n"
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


# ======================= 推理 / 评估 =======================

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
    avalanche_roots,
    noise_selected_root,       # = ANN-Add
    *,
    model_class,
    seeds,
    ref_records,               # 对标（CNN-only）实验保存的 seed / checksum 记录
    ref_model_name="ANN-CNN-Only-OAON",
    ref_result_dir="./Result-ANN-CNN-Only-OAON",
    env_info=None,
    max_len=256,
    window=16,
    step=16,
    loop=64,
    patience=8,
    batch_size=16,
    lr=0.001,
    noise_ratio=1,
    device=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if env_info is None:
        env_info = collect_env_info()

    type = type_name
    save_dir = f"./Result-{type}"          # → ./Result-ANN-CNN-Only-OAON-Add
    os.makedirs(save_dir, exist_ok=True)   # 自动创建

    Data_fold_1_dirs = [os.path.join(r, "train-avalanche") for r in avalanche_roots]
    Data_fold_3_dirs = [os.path.join(r, "val-avalanche")   for r in avalanche_roots]
    Data_fold_5_dirs = [os.path.join(r, "test-avalanche")  for r in avalanche_roots]
    Data_fold_4 = os.path.join(noise_selected_root, "val-noise-selected")
    Data_fold_6 = os.path.join(noise_selected_root, "test-noise-selected")

    for d in Data_fold_1_dirs + Data_fold_3_dirs + Data_fold_5_dirs:
        if not os.path.isdir(d):
            print(f"[{type}] [WARN] avalanche dir not found: {d}, skip.")
            return
    for d in (Data_fold_4, Data_fold_6):
        if not os.path.isdir(d):
            print(f"[{type}] [WARN] noise selected dir not found: {d}, skip.")
            return

    noise_folders = sorted([
        os.path.join(noise_selected_root, d)
        for d in os.listdir(noise_selected_root)
        if d.startswith("train-noise-selected-")
    ])
    n = len(noise_folders)
    print(f"\n{'=' * 74}")
    print(f"[{type}] avalanche roots:")
    for r in avalanche_roots:
        print(f"    - {r}")
    print(f"[{type}] noise selected root: {noise_selected_root}")
    print(f"[{type}] Detected {n} train noise folders.")
    print(f"{'=' * 74}")

    if n == 0:
        print(f"[{type}] [WARN] No train-noise-selected-* under {noise_selected_root}, skip.")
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
            ref_rec = ref_records[i] if i < len(ref_records) else None

            # ---------- 训练前验证 ----------
            set_seed(seed)
            model = model_class().to(device)
            new_init_ck = model_weight_checksum(model)

            recorded_ck = (ref_rec or {}).get("init_checksum")
            seed_path_ok = None
            if recorded_ck is not None:
                diff = abs(new_init_ck - recorded_ck)
                seed_path_ok = diff < 1e-2
                flag = "✅" if seed_path_ok else "⚠️ "
                print(f"[{type}] {flag} Seed 复现验证 (round {i + 1}): "
                      f"{type} init = {new_init_ck:.6e}, "
                      f"{ref_model_name} recorded = {recorded_ck:.6e}, "
                      f"diff = {diff:.2e}")

            init_ck = new_init_ck
            print(f"[{type}] 🔁 Round: {i + 1}  |  seed = {seed}  "
                  f"(reused from {ref_model_name})")

            Data_fold_2 = noise_folders[i]
            print(f"[{type}] Using noise folder: {Data_fold_2}")

            train_dataset = WaveDatasetV2(Data_fold_1_dirs, Data_fold_2,
                                          max_len, window, step, noise_ratio=noise_ratio)
            val_dataset   = WaveDatasetV2(Data_fold_3_dirs, Data_fold_4,
                                          max_len, window, step, noise_ratio=noise_ratio)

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

            info_path = f"{save_dir}/{type}_best_model_{i}.txt"
            config = {
                "model_name": type,
                "env_info": env_info,
                "seeds": {
                    "round_seed": seed,
                    "seed_source": f"reused from {ref_result_dir}/*.txt "
                                   f"(round_index={ref_rec.get('round_index') if ref_rec else '?'})",
                    "shared_across_experiments": True,
                    "round_index": i,
                    "seed_reproduce_ok": seed_path_ok,
                    f"{ref_model_name}_recorded_init_checksum":
                        (f"{recorded_ck:.12e}" if recorded_ck is not None else "N/A"),
                    f"{type}_init_checksum": f"{init_ck:.12e}",
                    "checksum_note": "CNN-only 模型不含 freq_attn/LSTM/Attention，"
                                     "init_checksum 即全参数 checksum，与对标模型直接可比",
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
                    "avalanche_roots": avalanche_roots,
                    "noise_selected_root": noise_selected_root,
                    "train_avalanche": Data_fold_1_dirs,
                    "train_noise":     Data_fold_2,
                    "val_avalanche":   Data_fold_3_dirs,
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
                "Seed_Reproduce_OK": [seed_path_ok],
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

    test_dataset = WaveDatasetV2(Data_fold_5_dirs, Data_fold_6,
                                 max_len, window, step, noise_ratio=noise_ratio)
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

    ORIGIN_ROOT     = os.path.join(DATA_ROOT, 'origin')
    ADD_ROOT        = os.path.join(DATA_ROOT, 'Avalanche-Add')     # 只读 avalanche
    ANN_ROOT        = os.path.join(DATA_ROOT, 'ANN-Add')           # 读 noise
    REF_RESULT_DIR  = "./Result-ANN-CNN-Only-OAON"    # 对标（CNN-only）结果
    REF_MODEL_NAME  = "ANN-CNN-Only-OAON"
    TYPE_NAME       = "ANN-CNN-Only-OAON-Add"         # → 结果目录 ./Result-ANN-CNN-Only-OAON-Add

    ENV_INFO = collect_env_info()
    print("\n" + "=" * 74)
    print("[Environment Info]")
    for k, v in ENV_INFO.items():
        print(f"  {k:30s}: {v}")
    print("=" * 74 + "\n")

    print("=" * 74)
    print(f"[CNN-only records] 从 {REF_RESULT_DIR} 读取已保存的 seed 与 init_checksum …")
    ref_records = read_ref_records(REF_RESULT_DIR, REF_MODEL_NAME)

    if not ref_records:
        print(f"[ERROR] 未能从 {REF_RESULT_DIR} 读取任何 CNN-only 记录。")
        print("        请确认 CNN-only 训练结果目录存在，且包含：")
        print(f"        - training_log_{REF_MODEL_NAME}.xlsx，或")
        print(f"        - {REF_MODEL_NAME}_best_model_{{i}}.txt")
        sys.exit(1)

    print(f"[CNN-only records] 共 {len(ref_records)} 轮：")
    for rec in ref_records:
        ck_str = (f"{rec['init_checksum']:.6e}"
                  if 'init_checksum' in rec else "N/A")
        print(f"  Round {rec['round_index']:2d}  seed = {rec['seed']:<12d}  "
              f"init_checksum = {ck_str}")
    print("=" * 74 + "\n")

    shared_seeds = [r["seed"] for r in ref_records]

    print("\n" + "#" * 74)
    print(f"# 开始训练：{TYPE_NAME}")
    print(f"# 对标模型 : {REF_MODEL_NAME}（CNN.py: WaveCNN2D_CNN，纯 CNN + mean pooling）")
    print(f"# Avalanche: {ORIGIN_ROOT}\\*-avalanche + {ADD_ROOT}\\*-avalanche")
    print(f"# Noise    : {ANN_ROOT}\\{{train-noise-selected-*, val-noise-selected, test-noise-selected}}")
    print(f"# 输出目录 : ./Result-{TYPE_NAME}/")
    print("#" * 74)
    run_experiment(
        type_name=TYPE_NAME,
        avalanche_roots=[ORIGIN_ROOT, ADD_ROOT],
        noise_selected_root=ANN_ROOT,
        model_class=WaveCNN2D_CNN,
        seeds=shared_seeds,
        ref_records=ref_records,
        ref_model_name=REF_MODEL_NAME,
        ref_result_dir=REF_RESULT_DIR,
        env_info=ENV_INFO,
        max_len=256,
        window=16,
        step=16,
        loop=64,
        patience=8,
        batch_size=16,
        lr=0.001,
        noise_ratio=1,
        device=device,
    )

    print("🎉 CNN-only-Add 实验完成。结果已保存到：")
    print(f"  - ./Result-{TYPE_NAME}/")
