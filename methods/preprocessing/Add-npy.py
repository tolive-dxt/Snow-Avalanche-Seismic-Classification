# Get-txt-Sample-fast.py
import os

DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import time
import numpy as np
from obspy import read
from numpy.lib.stride_tricks import sliding_window_view
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# ==================== 配置 ====================

ORIGIN_ROOT = os.path.join(DATA_ROOT, 'Avalanche-Add')

SUBDIRS = ["train-avalanche", "test-avalanche", "val-avalanche"]

WINDOW_SIZE   = 2.56         # 秒
OVERLAP       = 0            # 百分比
SAVE_DTYPE    = np.float64   # 想省一半空间改 np.float32
MAX_WORKERS   = min(16, os.cpu_count() or 4)
SKIP_EXISTING = False
SHARD_WINDOWS = 50_000       # 0 = 不分片

FORMAT_MAP = {".sac": "SAC"}  # 其他扩展名交给 obspy 自动检测


# ==================== 工具 ====================

def guess_format(path):
    return FORMAT_MAP.get(os.path.splitext(path)[1].lower())


def safe_prefix(rel_path):
    p = os.path.splitext(rel_path)[0].replace(os.sep, "_").replace("/", "_")
    for ch in ':*?"<>|':
        p = p.replace(ch, "_")
    return p


def _shard_name(prefix, si, n_shards):
    return f"{prefix}.npy" if n_shards == 1 else f"{prefix}_part{si:03d}.npy"


def _save_new(path, arr):
    with open(path, "xb") as f:
        np.save(f, arr, allow_pickle=False)


def batch_detrend_demean(windows):
    """
    逐行线性去趋势 + 去均值。
    去趋势后的残差均值恒为 0，所以只需一次 demean。
    """
    w = np.asarray(windows, dtype=np.float64)
    m = w.shape[1]

    xc = np.arange(m, dtype=np.float64)
    xc -= xc.mean()
    denom = (xc * xc).sum()

    yc = w - w.mean(axis=1, keepdims=True)
    a = (yc * xc).sum(axis=1, keepdims=True) / denom
    return yc - a * xc


def scan_files(folder):
    out = {}
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for f in sorted(files):
            if f.lower().endswith((".sac", ".pri0", ".shz")):
                full = os.path.join(root, f)
                out[os.path.relpath(full, folder)] = full
    return out


def process_one(args):
    rel, src_file = args
    t0 = time.time()
    try:
        tr = read(src_file, format=guess_format(src_file))[0]

        sr = tr.stats.sampling_rate
        ws = int(WINDOW_SIZE * sr)
        step = ws - int(ws * OVERLAP / 100)
        if ws <= 0 or step <= 0:
            raise ValueError(f"窗口参数非法: ws={ws}, step={step}, sr={sr}")
        if len(tr.data) < ws:
            return rel, 0, time.time() - t0, "数据太短"

        wins = sliding_window_view(tr.data, ws)[::step]
        n_win = wins.shape[0]

        chunk = SHARD_WINDOWS if SHARD_WINDOWS > 0 else n_win
        n_sh  = (n_win + chunk - 1) // chunk
        prefix = safe_prefix(rel)
        out_dir = os.path.dirname(src_file)

        if SKIP_EXISTING and all(
            os.path.exists(os.path.join(out_dir, _shard_name(prefix, i, n_sh)))
            for i in range(n_sh)
        ):
            return rel, 0, time.time() - t0, "skip"

        for si in range(n_sh):
            s, e = si * chunk, min((si + 1) * chunk, n_win)
            out = batch_detrend_demean(wins[s:e]).astype(SAVE_DTYPE, copy=False)
            _save_new(os.path.join(out_dir, _shard_name(prefix, si, n_sh)), out)

        return rel, n_win, time.time() - t0, None
    except Exception as e:
        return rel, 0, time.time() - t0, f"{type(e).__name__}: {e}"


# ==================== 入口 ====================

def main():
    tasks = []
    for sub in SUBDIRS:
        folder = os.path.join(ORIGIN_ROOT, sub)
        if not os.path.isdir(folder):
            print(f"[跳过] 目录不存在: {sub}")
            continue
        files = scan_files(folder)
        print(f"{sub}: {len(files)} 个源文件")
        tasks.extend(files.items())

    if not tasks:
        print("没有可处理的任务。")
        return

    print(f"开始切割，共 {len(tasks)} 个源文件...")
    t0 = time.time()
    total_win = 0
    skipped = 0
    fail = []

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(process_one, t) for t in tasks]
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
                total_win += n

    elapsed = time.time() - t0
    print("=" * 60)
    print(f"完成，总窗口数: {total_win}，耗时: {elapsed:.1f}s")
    if skipped:
        print(f"跳过已存在: {skipped} 个源文件")
    if total_win > 0:
        print(f"平均每窗口: {elapsed / total_win * 1000:.2f} ms")
    if fail:
        print(f"\n失败: {len(fail)} 个")
        for rel, err in fail[:20]:
            print(f"  {rel}: {err}")
        if len(fail) > 20:
            print(f"  ... 共 {len(fail)} 个")
    print("=" * 60)


if __name__ == "__main__":
    main()
