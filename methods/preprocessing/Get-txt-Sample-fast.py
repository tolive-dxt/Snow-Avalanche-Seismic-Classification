# Get-txt-Sample-fast.py
# 快速切割：多进程 + 批量 detrend/demean + 按窗口数分片保存
#
# 保存形态：
#   每个源文件按 SHARD_WINDOWS 切成若干 shard，每个 shard 一个二维文件
#   shape = (n_windows_in_shard, window_samples)
#   n_shards == 1 时文件名：prefix.npy
#   n_shards >  1 时文件名：prefix_part000.npy, prefix_part001.npy, ...
#   origin/filter 同名文件对应同一源文件的同一批时间窗口
#
# 随机选择窗口：
#   arr = np.load(path, mmap_mode="r")
#   win = arr[i]              # 第 i 个窗口，shape = (window_samples,)
#
# detrend 和 demean 仍然逐窗独立、批量向量化，在保存前完成，顺序不变。

import os

DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import time
import numpy as np
from obspy import read
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from numpy.lib.stride_tricks import sliding_window_view
except ImportError:
    sliding_window_view = None

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# ==================== 配置 ====================

ORIGIN_ROOT = os.path.join(DATA_ROOT, 'origin')
FILTER_ROOT = os.path.join(DATA_ROOT, 'filter')

SUBDIRS = [
    "train-noise", "test-noise", "val-noise",
    "train-avalanche", "test-avalanche", "val-avalanche",
]

WINDOW_SIZE = 2.56
OVERLAP = 0
SAVE_EXT = ".npy"          # 推荐 .npy；.txt 也能保存二维、按行读，但慢很多
SAVE_DTYPE = np.float64    # 4M 窗口可改 np.float32 省一半空间；这里保持原精度
MAX_WORKERS = min(16, (os.cpu_count() or 4))
SKIP_EXISTING = False      # True 则输出文件已存在的源文件直接跳过

# 每个 shard 最大窗口数；0 表示不分片（不推荐，单个 pri0 很大时会爆内存/单文件过大）
# 参考：50_000 窗 × 256 样本 × float64，单数组约 100 MB，峰值约 400 MB/进程
SHARD_WINDOWS = 50_000


# ==================== 工具 ====================

FORMAT_MAP = {
    ".sac": "SAC",
    ".pri0": None,   # 交给 ObsPy 自动检测
    ".shz": None,
}


def guess_format(path):
    return FORMAT_MAP.get(os.path.splitext(path)[1].lower())


def safe_prefix(rel_path):
    """源文件相对路径 -> 安全文件名前缀，保证 origin/filter 同名"""
    p = os.path.splitext(rel_path)[0]
    p = p.replace(os.sep, "_").replace("/", "_")
    for ch in ':*?"<>|':
        p = p.replace(ch, "_")
    return p


def collect_pairs(origin_folder, filter_folder):
    """收集 origin/filter 一一对应的源文件，按相对路径排序"""
    def scan(folder):
        result = {}
        for root, dirs, files in os.walk(folder):
            dirs.sort()
            for f in sorted(files):
                if f.lower().endswith((".sac", ".pri0", ".shz")):
                    full = os.path.join(root, f)
                    rel = os.path.relpath(full, folder)
                    result[rel] = full
        return result

    origin_map = scan(origin_folder)
    filter_map = scan(filter_folder)

    if set(origin_map) != set(filter_map):
        only_o = sorted(set(origin_map) - set(filter_map))
        only_f = sorted(set(filter_map) - set(origin_map))
        raise ValueError(
            f"origin/filter 源文件集合不一致\n"
            f"只在 origin: {only_o[:10]}\n"
            f"只在 filter: {only_f[:10]}"
        )

    # 检查 prefix 冲突（同名不同扩展名等情况）
    seen = {}
    for rel in origin_map:
        p = safe_prefix(rel)
        if p in seen and seen[p] != rel:
            raise ValueError(
                f"文件名前缀冲突: {seen[p]} 和 {rel} 都映射到 {p}"
            )
        seen[p] = rel

    return [(rel, origin_map[rel], filter_map[rel]) for rel in sorted(origin_map)]


def batch_detrend_demean(windows):
    """
    对 (n_windows, n_samples) 的每个窗口独立做：
      1. linear detrend（最小二乘）
      2. demean
    所有统计量按行计算，行间无耦合。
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
    out = out - out.mean(axis=1, keepdims=True)   # demean
    return out


def _save_new_npy(path, arr):
    with open(path, "xb") as f:
        np.save(f, arr, allow_pickle=False)


def _save_newtxt(path, arr):
    with open(path, "x", encoding="utf-8") as f:
        np.savetxt(f, arr, fmt="%.6e")


def _shard_name(prefix, si, n_shards, save_ext):
    """n_shards == 1 时不加后缀，避免小文件多出 _part000"""
    if n_shards == 1:
        return f"{prefix}{save_ext}"
    return f"{prefix}_part{si:03d}{save_ext}"


def process_one_pair(args):
    (rel_path, origin_file, filter_file,
     window_size, overlap, save_ext, save_dtype,
     skip_existing, shard_windows) = args
    t0 = time.time()
    try:
        prefix = safe_prefix(rel_path)
        origin_dir = os.path.dirname(origin_file)
        filter_dir = os.path.dirname(filter_file)

        origin_tr = read(origin_file, format=guess_format(origin_file))[0]
        filter_tr = read(filter_file, format=guess_format(filter_file))[0]

        if origin_tr.stats.sampling_rate != filter_tr.stats.sampling_rate:
            raise ValueError(
                f"采样率不一致: {origin_tr.stats.sampling_rate} vs "
                f"{filter_tr.stats.sampling_rate}"
            )
        if len(origin_tr.data) != len(filter_tr.data):
            raise ValueError(
                f"数据长度不一致: {len(origin_tr.data)} vs {len(filter_tr.data)}"
            )

        sr = origin_tr.stats.sampling_rate
        window_samples = int(window_size * sr)
        overlap_samples = int(window_samples * overlap / 100)
        step_samples = window_samples - overlap_samples

        if window_samples <= 0 or step_samples <= 0:
            raise ValueError(
                f"窗口参数非法: window_samples={window_samples}, "
                f"step_samples={step_samples}, sr={sr}"
            )

        data_len = len(origin_tr.data)
        if data_len < window_samples:
            return rel_path, 0, time.time() - t0, "数据太短"

        # 窗口视图，零拷贝
        if sliding_window_view is not None:
            o_wins = sliding_window_view(origin_tr.data, window_samples)[::step_samples]
            f_wins = sliding_window_view(filter_tr.data, window_samples)[::step_samples]
        else:
            starts = range(0, data_len - window_samples + 1, step_samples)
            o_wins = np.stack([origin_tr.data[s:s + window_samples] for s in starts])
            f_wins = np.stack([filter_tr.data[s:s + window_samples] for s in starts])

        n_win = o_wins.shape[0]

        # 分片参数
        if shard_windows and shard_windows > 0:
            chunk = shard_windows
        else:
            chunk = n_win
        n_shards = (n_win + chunk - 1) // chunk

        # 断点续跑：所有 shard 都已存在才跳过
        if skip_existing:
            all_exist = True
            for si in range(n_shards):
                name = _shard_name(prefix, si, n_shards, save_ext)
                if not (
                    os.path.exists(os.path.join(origin_dir, name))
                    and os.path.exists(os.path.join(filter_dir, name))
                ):
                    all_exist = False
                    break
            if all_exist:
                return rel_path, 0, time.time() - t0, "skip"

        # 逐片处理：每片独立 detrend + demean，内存峰值 = chunk × window_samples
        for si in range(n_shards):
            s = si * chunk
            e = min(s + chunk, n_win)

            o_out = batch_detrend_demean(o_wins[s:e]).astype(save_dtype, copy=False)
            f_out = batch_detrend_demean(f_wins[s:e]).astype(save_dtype, copy=False)

            name = _shard_name(prefix, si, n_shards, save_ext)
            o_path = os.path.join(origin_dir, name)
            f_path = os.path.join(filter_dir, name)

            if save_ext == ".npy":
                _save_new_npy(o_path, o_out)
                _save_new_npy(f_path, f_out)
            else:
                _save_newtxt(o_path, o_out)
                _save_newtxt(f_path, f_out)

        return rel_path, n_win, time.time() - t0, None

    except Exception as e:
        return rel_path, 0, time.time() - t0, f"{type(e).__name__}: {e}"


# ==================== 最后两个函数 ====================

def check_correspondence(verbose=True):
    """
    检查 origin/filter 每个子目录的源文件是否一一对应。
    不切割、不写任何文件。
    返回 (ok: bool, tasks: list)。
    """
    tasks = []
    all_ok = True

    if verbose:
        print("=" * 60)
        print("检查 origin/filter 对应关系")
        print(f"  ORIGIN_ROOT : {ORIGIN_ROOT}")
        print(f"  FILTER_ROOT : {FILTER_ROOT}")
        print("=" * 60)

    for sub in SUBDIRS:
        origin_folder = os.path.join(ORIGIN_ROOT, sub)
        filter_folder = os.path.join(FILTER_ROOT, sub)

        if not os.path.isdir(origin_folder) or not os.path.isdir(filter_folder):
            if verbose:
                print(f"[跳过] 目录不存在: {sub}")
            continue

        try:
            pairs = collect_pairs(origin_folder, filter_folder)
        except Exception as e:
            all_ok = False
            if verbose:
                print(f"[失败] {sub}: {e}")
            continue

        if verbose:
            print(f"{sub}: {len(pairs)} 对源文件")

        for rel, of, ff in pairs:
            tasks.append(
                (rel, of, ff, WINDOW_SIZE, OVERLAP,
                 SAVE_EXT, SAVE_DTYPE, SKIP_EXISTING, SHARD_WINDOWS)
            )

    if verbose:
        print(f"\n总任务数: {len(tasks)}")
        print(f"检查结果: {'通过' if all_ok else '失败'}")
        print("=" * 60)

    return all_ok, tasks


def start_cutting():
    """
    先检查对应关系，再开始切割。
    每个源文件按 SHARD_WINDOWS 切成若干二维文件：
      - .npy: shape = (n_windows_in_shard, window_samples)
      - .txt: 每行一个窗口
    n_shards == 1 时文件名 prefix.npy；否则 prefix_part000.npy, ...
    随机取窗口：
      arr = np.load(path, mmap_mode="r")
      win = arr[i]
    """
    print("=" * 60)
    print("切割配置:")
    print(f"  WINDOW_SIZE  : {WINDOW_SIZE} s")
    print(f"  OVERLAP      : {OVERLAP} %")
    print(f"  SAVE_EXT     : {SAVE_EXT}")
    print(f"  SAVE_DTYPE   : {SAVE_DTYPE}")
    print(f"  MAX_WORKERS  : {MAX_WORKERS}")
    print(f"  SKIP_EXIST   : {SKIP_EXISTING}")
    print(f"  SHARD_WINDOWS: {SHARD_WINDOWS}")
    print("=" * 60)

    ok, tasks = check_correspondence(verbose=True)
    if not ok:
        print("对应关系检查失败，停止切割。")
        return
    if not tasks:
        print("没有可处理的任务。")
        return

    t_start = time.time()
    total_windows = 0
    skipped = 0
    fail = []

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(process_one_pair, t) for t in tasks]
        it = as_completed(futures)
        if tqdm is not None:
            it = tqdm(it, total=len(futures), desc="处理")

        for fut in it:
            rel, n, dt, err = fut.result()
            if err == "skip":
                skipped += 1
            elif err:
                fail.append((rel, err))
            else:
                total_windows += n

    elapsed = time.time() - t_start

    print("=" * 60)
    print(f"完成，总窗口数: {total_windows}")
    if skipped:
        print(f"跳过已存在: {skipped} 个源文件")
    print(f"总耗时: {elapsed:.1f}s")
    if total_windows > 0:
        print(f"平均每窗口: {elapsed / total_windows * 1000:.2f} ms")

    if fail:
        print(f"\n失败文件数: {len(fail)}")
        for rel, err in fail[:20]:
            print(f"  {rel}: {err}")
        if len(fail) > 20:
            print(f"  ... 共 {len(fail)} 个")

    print("=" * 60)


if __name__ == "__main__":
    # 只检查对应关系、不切割：
    #   check_correspondence()
    # 检查并切割：
    start_cutting()
