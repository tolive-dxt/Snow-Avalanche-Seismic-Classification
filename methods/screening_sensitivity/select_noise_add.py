# select_noise_add.py
r"""
为 OAON-Add 实验重新选择 noise（1:1 比例，Avalanche = origin + Avalanche-Add 合并）。

关键路径：
  读取 avalanche : origin\*-avalanche  +  Avalanche-Add\*-avalanche  （只读，不落盘）
  读取 origin noise : origin\{train,val,test}-noise                 （只读）
  写入 noise     : ANN-Add\{train-noise-selected-1..4, val-noise-selected, test-noise-selected}
  写入记录       : ANN-Add\{tag}_noise_seed_*.txt

抽样策略（允许重复）：
  M >= num_groups*N   → 一次抽完（组内、组间都不重复）
  N <= M < num_groups*N → 每组独立无放回（组间可能重复）
  M < N               → 每组有放回（组内也可能重复）

随机种子默认从 origin\{tag}_noise_seed_*.txt 读取，以复用 OAON 的选择起点。
"""

import os

DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import glob
import sys
import secrets
import numpy as np
from datetime import datetime


# ======================= 路径 =======================

origin_root       = os.path.join(DATA_ROOT, 'origin')
add_root          = os.path.join(DATA_ROOT, 'Avalanche-Add')     # 只用来读 avalanche
noise_output_root = os.path.join(DATA_ROOT, 'ANN-Add')           # noise 与记录输出目录


# ======================= 工具 =======================

def scan_npy_files(folder):
    return sorted(glob.glob(os.path.join(folder, "*.npy")))


def prepare_outputs(folders):
    """Refuse to mix a new run with existing selections."""
    for folder in folders:
        if os.path.lexists(folder) and (os.path.islink(folder) or
                not os.path.isdir(folder) or os.listdir(folder)):
            raise FileExistsError(f"Choose an empty output directory: {folder}")
    for folder in folders:
        os.makedirs(folder, exist_ok=True)


def save_selection(folder, name, data):
    with open(os.path.join(folder, name), "xb") as f:
        np.save(f, data, allow_pickle=False)


def count_windows(files):
    return int(sum(np.load(f, mmap_mode="r").shape[0] for f in files))


def find_old_seed_txt(root, tag):
    """找 origin 下最新一份 {tag}_noise_seed_*.txt，供复用 seed"""
    files = sorted(glob.glob(os.path.join(root, f"{tag}_noise_seed_*.txt")))
    return files[-1] if files else None


def read_seed_from_txt(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("seed:"):
                try:
                    return int(s.split(":", 1)[1].strip())
                except ValueError:
                    pass
    return None


# ======================= 主流程 =======================

def select_noise_pair_add(
    avalanche_dirs,
    origin_noise_dir,
    selected_dir_base,
    record_tag,
    num_groups=1,
    seed=None,
):
    print("\n" + "=" * 60)
    print(f"处理: {record_tag} (OAON-Add)")
    print("=" * 60)

    # ---- avalanche 文件汇总（只读） ----
    av_files_all = []
    for d in avalanche_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"avalanche 目录不存在: {d}")
        files = scan_npy_files(d)
        av_files_all.extend(files)
        print(f"  avalanche dir: {d}, 文件数: {len(files)}, 窗口数: {count_windows(files)}")

    on_files = scan_npy_files(origin_noise_dir)
    if not on_files:
        raise FileNotFoundError(f"noise 目录为空: {origin_noise_dir}")

    N = count_windows(av_files_all)
    M = count_windows(on_files)
    if N <= 0 or M <= 0 or num_groups < 1:
        raise ValueError("Both input classes and a positive group count are required")
    target_num   = N
    total_needed = num_groups * target_num

    print(f"合并后 avalanche 总窗口数: {N}")
    print(f"origin noise 文件数: {len(on_files)}, 总窗口数: {M}")
    print(f"每组需要: {target_num}, 组数: {num_groups}, 总共需要: {total_needed}")

    if seed is None:
        seed = secrets.randbelow(2 ** 32)
        print(f"[WARN] 未指定 seed，随机生成: {seed}")
    else:
        print(f"[INFO] 使用 seed = {seed}")

    # ---------------- 抽样（允许重复）----------------
    rng = np.random.default_rng(seed)
    groups = []
    sampling_mode = ""

    if M >= total_needed:
        # 充分：一次抽完，组内、组间都不重复
        sampling_mode = "no_replacement_global"
        print(f"[INFO] noise 充足（{M} >= {total_needed}），无放回，组内组间均不重复")
        selected = rng.choice(M, size=total_needed, replace=False)
        rng.shuffle(selected)
        groups = [selected[i * target_num:(i + 1) * target_num]
                  for i in range(num_groups)]

    elif M >= target_num:
        # 折中：每组内无放回，组间可能重复
        sampling_mode = "no_replacement_per_group"
        print(f"[WARN] noise 不足以组间不重复（{M} < {total_needed}）但 >= 每组需求（{target_num}）")
        print(f"       → 每组独立无放回抽样，组间可能重复")
        for gi in range(num_groups):
            g = rng.choice(M, size=target_num, replace=False)
            rng.shuffle(g)
            groups.append(g)
            print(f"  第{gi + 1}组: 组内无放回")

    else:
        # 兜底：组内也需要放回
        sampling_mode = "replacement_per_group"
        print(f"[WARN] noise 严重不足（{M} < 每组需求 {target_num}）")
        print(f"       → 每组有放回抽样，同一样本可能在本组多次出现")
        for gi in range(num_groups):
            g = rng.choice(M, size=target_num, replace=True)
            rng.shuffle(g)
            groups.append(g)
            print(f"  第{gi + 1}组: 组内有放回")
    # ---------------- 抽样结束 ----------------

    on_n = np.array([np.load(f, mmap_mode="r").shape[0] for f in on_files], dtype=np.int64)
    on_offsets = np.concatenate([[0], np.cumsum(on_n)])

    # ---- 输出目录 ----
    if num_groups == 1:
        out_dirs = [selected_dir_base]
    else:
        out_dirs = [f"{selected_dir_base}-{i + 1}" for i in range(num_groups)]

    prepare_outputs(out_dirs)

    # ---- 建立 文件 -> {组: 局部行索引} ----
    # 注意：有放回时 local 中可能出现重复值，这会让 npy 里出现重复行——
    #      这正是"允许重复 select"的预期行为。
    file_to_groups = {}
    for gi, group in enumerate(groups):
        gs = np.sort(group)
        file_idx = np.searchsorted(on_offsets, gs, side="right") - 1
        for fi in np.unique(file_idx):
            mask = file_idx == fi
            local = gs[mask] - on_offsets[fi]
            file_to_groups.setdefault(int(fi), {})[gi] = local

    for fi, gi_locals in file_to_groups.items():
        on_file = on_files[fi]
        name    = os.path.basename(on_file)
        arr     = np.load(on_file, mmap_mode="r")
        for gi, local in gi_locals.items():
            save_selection(out_dirs[gi], name, np.array(arr[local]))

    # ---- 记录到 ANN-Add ----
    os.makedirs(noise_output_root, exist_ok=True)
    run_time  = datetime.now()
    time_str  = run_time.isoformat(timespec="seconds")
    time_tag  = run_time.strftime("%Y%m%d_%H%M%S")
    record_path = os.path.join(noise_output_root,
                               f"{record_tag}_noise_seed_{time_tag}.txt")

    with open(record_path, "x", encoding="utf-8") as f:
        f.write(f"# {record_tag} noise 抽取记录 (OAON-Add)\n\n")
        f.write("[路径参数]\n")
        f.write(f"avalanche_dirs: {avalanche_dirs}\n")
        f.write(f"origin_noise_dir: {origin_noise_dir}\n")
        f.write(f"selected_dir_base: {selected_dir_base}\n")
        f.write(f"num_groups: {num_groups}\n\n")

        f.write("[数量参数]\n")
        f.write(f"avalanche_total_windows: {N}\n")
        f.write(f"noise_total_windows: {M}\n")
        f.write(f"target_num: {target_num}\n")
        f.write(f"total_needed: {total_needed}\n")
        f.write(f"sampling_mode: {sampling_mode}\n")
        f.write("  no_replacement_global   : 一次抽完，组内组间均无放回\n")
        f.write("  no_replacement_per_group: 每组独立无放回，组间可能重复\n")
        f.write("  replacement_per_group   : 每组有放回，组内可能重复\n\n")

        f.write("[随机参数]\n")
        f.write(f"seed: {seed}\n")
        f.write("rng = numpy.random.default_rng(seed)\n")
        f.write(f"sampling_mode = {sampling_mode}\n")
        if sampling_mode == "no_replacement_global":
            f.write("selected = rng.choice(M, size=total_needed, replace=False)\n")
            f.write("rng.shuffle(selected)\n")
            f.write("groups = split(selected, num_groups)\n")
        elif sampling_mode == "no_replacement_per_group":
            f.write("for gi in range(num_groups):\n")
            f.write("    g = rng.choice(M, size=target_num, replace=False)\n")
            f.write("    rng.shuffle(g)\n")
            f.write("    groups.append(g)\n")
        else:
            f.write("for gi in range(num_groups):\n")
            f.write("    g = rng.choice(M, size=target_num, replace=True)\n")
            f.write("    rng.shuffle(g)\n")
            f.write("    groups.append(g)\n")
        f.write("\n")

        f.write("[noise 文件列表]\n")
        for name, n in zip([os.path.basename(x) for x in on_files], on_n):
            f.write(f"{name}\t{n}\n")
        f.write("\n")

        f.write("[环境]\n")
        f.write(f"python_version: {sys.version.split()[0]}\n")
        f.write(f"time: {time_str}\n")

    print(f"记录已保存: {record_path}")

    # ---- 检查 ----
    for gi in range(num_groups):
        oc = sorted(os.listdir(out_dirs[gi]))
        n_o = sum(np.load(os.path.join(out_dirs[gi], x), mmap_mode="r").shape[0] for x in oc)
        print(f"第{gi + 1}组: {out_dirs[gi]}  文件数{len(oc)}, 窗口数{n_o}")


# ======================= 入口 =======================

if __name__ == "__main__":
    USE_OLD_SEED = True   # 复现 OAON 的随机选择起点；设为 False 则重新生成

    def get_seed(tag):
        if not USE_OLD_SEED:
            return None
        path = find_old_seed_txt(origin_root, tag)
        if path is None:
            print(f"[WARN] 未找到 {tag} 的旧 seed txt，将随机生成")
            return None
        s = read_seed_from_txt(path)
        print(f"[INFO] 复用 {os.path.basename(path)} 中的 seed = {s}")
        return s

    # test（1 组）
    select_noise_pair_add(
        avalanche_dirs=[
            os.path.join(origin_root, "test-avalanche"),
            os.path.join(add_root,    "test-avalanche"),
        ],
        origin_noise_dir=os.path.join(origin_root, "test-noise"),
        selected_dir_base=os.path.join(noise_output_root, "test-noise-selected"),
        record_tag="test",
        num_groups=1,
        seed=get_seed("test"),
    )

    # val（1 组）
    select_noise_pair_add(
        avalanche_dirs=[
            os.path.join(origin_root, "val-avalanche"),
            os.path.join(add_root,    "val-avalanche"),
        ],
        origin_noise_dir=os.path.join(origin_root, "val-noise"),
        selected_dir_base=os.path.join(noise_output_root, "val-noise-selected"),
        record_tag="val",
        num_groups=1,
        seed=get_seed("val"),
    )

    # train（4 组，对应 OAON 的 4 个 round seed）
    select_noise_pair_add(
        avalanche_dirs=[
            os.path.join(origin_root, "train-avalanche"),
            os.path.join(add_root,    "train-avalanche"),
        ],
        origin_noise_dir=os.path.join(origin_root, "train-noise"),
        selected_dir_base=os.path.join(noise_output_root, "train-noise-selected"),
        record_tag="train",
        num_groups=4,
        seed=get_seed("train"),
    )

    print("\n全部完成 ✔")
