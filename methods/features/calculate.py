# feature-npy.py====================================================================================================
import os

DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import time
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

def load_extractor():
    try:
        from ComputeAttributesV2 import calculate_all_attributes
    except ImportError as exc:
        raise ImportError(
            "Feature extraction needs a separately obtained ComputeAttributesV2 "
            "and its dependencies. See docs/RIGHTS.md. Sample-level descriptors are restricted."
        ) from exc
    return calculate_all_attributes


# =========================
# 配置
# =========================
SPS = 100
FLAG = 0
WINDOW_SIZE = 2.56
OUTPUT_DIR = "./output_parquet"

MAX_WORKERS = min(16, os.cpu_count() or 4)
SKIP_EXISTING = True          # True: 已有输出就跳过；重新运行需使用新目录

FOLDERS = {
    "test_noise":      os.path.join(DATA_ROOT, 'origin', 'test-noise'),
    "train_noise":     os.path.join(DATA_ROOT, 'origin', 'train-noise'),
    "test_avalanche":  os.path.join(DATA_ROOT, 'origin', 'test-avalanche'),
    "train_avalanche": os.path.join(DATA_ROOT, 'origin', 'train-avalanche'),
    "val_avalanche":   os.path.join(DATA_ROOT, 'origin', 'val-avalanche'),
    "val_noise":       os.path.join(DATA_ROOT, 'origin', 'val-noise'),
}


# =========================
# 工具
# =========================
def _output_path(name, npy_file):
    """一个源 .npy 分片 -> 一个输出 parquet，文件名可反推源分片"""
    stem = os.path.splitext(os.path.basename(npy_file))[0]
    return os.path.join(OUTPUT_DIR, f"features_{name}_{stem}.parquet")


# =========================
# 子进程任务（必须可 pickle，且不依赖主进程状态）
# =========================
def process_one_shard(task):
    """
    处理一个 .npy 分片，写出一个 parquet。
    返回 (out_path, n_ok, n_fail, err_msg)
    """
    calculate_all_attributes = load_extractor()
    name, file_path, label = task
    out_path = _output_path(name, file_path)
    npy_file = os.path.basename(file_path)

    try:
        arr = np.load(file_path, mmap_mode="r")
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.ndim != 2:
            return out_path, 0, 0, f"非法形状 {arr.shape}"
        n_windows, n_samples = arr.shape
        if n_windows == 0 or n_samples == 0:
            return out_path, 0, 0, "空分片"

        expected = int(WINDOW_SIZE * SPS)
        if n_samples != expected:
            # 只告警，不阻断；但如果采样率真的错了，特征会失真，用户需自行确认
            print(f"[warn] {npy_file}: n_samples={n_samples} != {expected}")

        rows = []
        n_fail = 0
        for wi in range(n_windows):
            try:
                feats = calculate_all_attributes(
                    np.asarray(arr[wi], dtype=np.float64), SPS, FLAG
                ).flatten()
            except Exception:
                n_fail += 1
                continue
            rows.append(list(feats) + [label, name, f"{npy_file}#w{wi:06d}"])

        if not rows:
            return out_path, 0, n_fail, f"全部窗口失败({n_fail})"

        n_feat = len(rows[0]) - 3
        columns = [f"f{i+1}" for i in range(n_feat)] + ["label", "dataset", "filename"]
        df = pd.DataFrame(rows, columns=columns)

        with open(out_path, "xb") as output:
            df.to_parquet(output, index=False)
        return out_path, len(df), n_fail, None

    except Exception as e:
        return out_path, 0, 0, f"{type(e).__name__}: {e}"


# =========================
# 主流程
# =========================
def build_tasks():
    tasks = []
    for name, path in FOLDERS.items():
        if not os.path.isdir(path):
            print(f"[skip] 目录不存在: {path}")
            continue
        label = 0 if "noise" in name else 1
        npy_files = sorted(f for f in os.listdir(path) if f.endswith(".npy"))
        print(f"[{name:16s}] {len(npy_files):4d} 个 .npy")
        for f in npy_files:
            tasks.append((name, os.path.join(path, f), label))
    return tasks


def main():
    load_extractor()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 64)
    print(f"SPS={SPS}  FLAG={FLAG}  WINDOW={WINDOW_SIZE}s")
    print(f"MAX_WORKERS={MAX_WORKERS}  SKIP_EXISTING={SKIP_EXISTING}")
    print("=" * 64)

    tasks = build_tasks()
    if not tasks:
        print("无任务，退出。")
        return

    if SKIP_EXISTING:
        before = len(tasks)
        tasks = [t for t in tasks if not os.path.exists(_output_path(t[0], t[1]))]
        print(f"跳过已存在: {before - len(tasks)}，待处理: {len(tasks)}")
        if not tasks:
            print("全部已完成。")
            return

    t0 = time.time()
    ok, fail = 0, []
    total_rows, total_fail_win = 0, 0

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(process_one_shard, t) for t in tasks]
        it = as_completed(futures)
        if tqdm is not None:
            it = tqdm(it, total=len(futures), desc="分片", unit="file")

        for fut in it:
            out_path, n_rows, n_fail, err = fut.result()
            if err:
                fail.append((os.path.basename(out_path), err))
                print(f"❌ {os.path.basename(out_path)}: {err}")
            else:
                ok += 1
                total_rows += n_rows
                total_fail_win += n_fail
                if n_fail:
                    print(f"⚠️ {os.path.basename(out_path)} 有 {n_fail} 个窗口失败")

    elapsed = time.time() - t0
    print("=" * 64)
    print(f"✅ 成功分片: {ok}    ❌ 失败分片: {len(fail)}")
    print(f"   总行数: {total_rows}    失败窗口数: {total_fail_win}")
    print(f"   总耗时: {elapsed:.1f}s")
    if total_rows > 0:
        print(f"   平均每窗口: {elapsed / total_rows * 1000:.2f} ms")
    if fail:
        print("--- 失败详情 ---")
        for p, e in fail[:20]:
            print(f"  {p}: {e}")
        if len(fail) > 20:
            print(f"  ... 共 {len(fail)} 个")
    print("=" * 64)


if __name__ == "__main__":
    main()



# Sprearman=============================================================================================================
# compute_spearman.py

import glob
import numpy as np
import pandas as pd

# =========================
# 参数
# =========================
SAMPLE_SIZE = None   # 推荐大数据设为 200000（或 None 表示全量）
OUTPUT_FILE = "spearman_corr.xlsx"

# =========================
# 1. 读取 parquet
# =========================
files = glob.glob("./output_parquet/*.parquet")

df_list = []
for f in files:
    df_list.append(pd.read_parquet(f))

df = pd.concat(df_list, ignore_index=True)

print("数据规模:", df.shape)

# =========================
# 2. 只保留特征列
# =========================
feature_cols = [c for c in df.columns if c.startswith("f")]

X = df[feature_cols]

# ⚠️ 强制数值（关键）
X = X.apply(pd.to_numeric, errors="coerce")
X = X.astype(np.float32)

# =========================
# 3. 抽样（可选，强烈推荐大数据开启）
# =========================
# if SAMPLE_SIZE is not None and len(X) > SAMPLE_SIZE:
#     X = X.sample(n=SAMPLE_SIZE, random_state=42)
#     print(f"已抽样: {X.shape}")

# =========================
# 4. Spearman = rank + Pearson
# =========================
print("开始 rank ...")
X_rank = X.rank(method="average")

print("计算相关矩阵...")
corr_df = X_rank.corr(method="pearson")

# =========================
# 5. 保存
# =========================
corr_df.to_excel(OUTPUT_FILE)

print(f"✅ 已保存: {OUTPUT_FILE}")




# 特征抽样==============================================================================================================
import glob
import pandas as pd

files = glob.glob("./output_parquet/*.parquet")
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

# 抽样100行（可调）
sample_df = df.sample(n=100, random_state=42)

sample_df.to_excel("feature_sample.xlsx", index=False)

print("✅ 已保存: feature_sample.xlsx")
