# select_noise.py
# 从 noise 中随机选择与 avalanche 窗口数匹配的子集
#
# 输入：切割后的二维 npy，shape = (n_windows, window_samples)
#       支持分片文件：prefix.npy 或 prefix_part000.npy, prefix_part001.npy, ...
# 输出：selected 目录下的二维 npy，只含被选中的行
#
# 选择粒度：窗口。noise 总窗口数必须 >= 目标窗口数。
# origin/filter 同名文件行数一致、行内容对应。

import os

DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import glob
import json
from pathlib import Path
import sys
import numpy as np
from datetime import datetime


# ======================= 基础路径 =======================

origin_root = os.path.join(DATA_ROOT, 'origin')
filter_root = os.path.join(DATA_ROOT, 'filter')


# ======================= 工具 =======================

def scan_npy_files(folder):
    """返回排序后的 npy 文件列表，保证复现顺序稳定"""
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


def build_window_index(files):
    """
    统计每个文件的窗口数，返回：
      offsets: 长度 len(files)+1，第 i 个文件全局起始
      n_rows : 每个文件的窗口数
    """
    n_rows = np.array(
        [np.load(f, mmap_mode="r").shape[0] for f in files],
        dtype=np.int64,
    )
    offsets = np.concatenate([[0], np.cumsum(n_rows)])
    return offsets, n_rows


def select_noise_pair(
    avalanche_dir,
    origin_noise_dir,
    filter_noise_dir,
    origin_selected_dir,
    filter_selected_dir,
    record_tag,
    num_groups=1,
    seed=None,
):
    """
    num_groups == 1:
        selected 目录直接用 origin_selected_dir / filter_selected_dir
    num_groups > 1:
        selected 目录为 f"{origin_selected_dir}-{i+1}"，i = 0..num_groups-1
    """
    print("\n" + "=" * 60)
    print(f"处理: {record_tag}")
    print("=" * 60)

    av_files = scan_npy_files(avalanche_dir)
    on_files = scan_npy_files(origin_noise_dir)
    fn_files = scan_npy_files(filter_noise_dir)

    # origin/filter noise 文件名必须一致
    on_names = [os.path.basename(f) for f in on_files]
    fn_names = [os.path.basename(f) for f in fn_files]
    if on_names != fn_names:
        only_o = sorted(set(on_names) - set(fn_names))
        only_f = sorted(set(fn_names) - set(on_names))
        raise ValueError(
            f"origin/filter noise 文件不一致\n"
            f"只在 origin: {only_o[:10]}\n"
            f"只在 filter: {only_f[:10]}"
        )

    # 显式校验 origin/filter 同名文件 shape 一致
    for on_file, fn_file in zip(on_files, fn_files):
        o_shape = np.load(on_file, mmap_mode="r").shape
        f_shape = np.load(fn_file, mmap_mode="r").shape
        if o_shape != f_shape:
            raise ValueError(
                f"origin/filter shape 不一致: {os.path.basename(on_file)} "
                f"{o_shape} vs {f_shape}"
            )

    av_offsets, av_n = build_window_index(av_files)
    on_offsets, on_n = build_window_index(on_files)

    N = int(av_offsets[-1])
    M = int(on_offsets[-1])
    if N <= 0 or M <= 0 or num_groups < 1:
        raise ValueError("Both input classes and a positive group count are required")
    target_num = N
    total_needed = num_groups * target_num

    print(f"avalanche 文件数: {len(av_files)}, 总窗口数: {N}")
    print(f"noise 文件数: {len(on_files)}, 总窗口数: {M}")
    print(f"每组需要: {target_num}, 组数: {num_groups}, 总共需要: {total_needed}")

    if M < total_needed:
        raise ValueError(f"noise 窗口数不足: 需要 {total_needed}, 只有 {M}")

    # 随机选择全局窗口索引
    if seed is None:
        settings = Path(__file__).resolve().parents[2] / "config/study_settings.json"
        seeds = json.loads(settings.read_text(encoding="utf-8"))["noise_sampling_seeds"]
        seed = seeds["validation" if record_tag == "val" else record_tag]
    rng = np.random.default_rng(seed)
    selected = rng.choice(M, size=total_needed, replace=False)
    rng.shuffle(selected)

    groups = [
        selected[i * target_num:(i + 1) * target_num]
        for i in range(num_groups)
    ]

    # 输出目录
    if num_groups == 1:
        origin_outs = [origin_selected_dir]
        filter_outs = [filter_selected_dir]
    else:
        origin_outs = [f"{origin_selected_dir}-{i+1}" for i in range(num_groups)]
        filter_outs = [f"{filter_selected_dir}-{i+1}" for i in range(num_groups)]

    prepare_outputs(origin_outs + filter_outs)

    # 建立 文件 -> {组: 局部行索引}，每个文件只读一次
    file_to_groups = {}
    for gi, group in enumerate(groups):
        gs = np.sort(group)
        file_idx = np.searchsorted(on_offsets, gs, side="right") - 1
        for fi in np.unique(file_idx):
            mask = file_idx == fi
            local = gs[mask] - on_offsets[fi]
            file_to_groups.setdefault(int(fi), {})[gi] = local

    # 保存选中的行
    for fi, gi_locals in file_to_groups.items():
        on_file = on_files[fi]
        fn_file = fn_files[fi]
        name = os.path.basename(on_file)
        o_arr = np.load(on_file, mmap_mode="r")
        f_arr = np.load(fn_file, mmap_mode="r")
        for gi, local in gi_locals.items():
            save_selection(origin_outs[gi], name, np.array(o_arr[local]))
            save_selection(filter_outs[gi], name, np.array(f_arr[local]))

    # 写记录
    run_time = datetime.now()
    time_str = run_time.isoformat(timespec="seconds")
    time_tag = run_time.strftime("%Y%m%d_%H%M%S")
    record_path = os.path.join(origin_root, f"{record_tag}_noise_seed_{time_tag}.txt")

    with open(record_path, "x", encoding="utf-8") as f:
        f.write(f"# {record_tag} noise 抽取记录\n\n")
        f.write("[路径参数]\n")
        f.write(f"avalanche_dir: {avalanche_dir}\n")
        f.write(f"origin_noise_dir: {origin_noise_dir}\n")
        f.write(f"filter_noise_dir: {filter_noise_dir}\n")
        f.write(f"origin_selected_dir: {origin_selected_dir}\n")
        f.write(f"filter_selected_dir: {filter_selected_dir}\n")
        f.write(f"num_groups: {num_groups}\n\n")

        f.write("[数量参数]\n")
        f.write(f"avalanche_total_windows: {N}\n")
        f.write(f"noise_total_windows: {M}\n")
        f.write(f"target_num: {target_num}\n")
        f.write(f"total_needed: {total_needed}\n\n")

        f.write("[随机参数]\n")
        f.write(f"seed: {seed}\n")
        f.write("rng = numpy.random.default_rng(seed)\n")
        f.write("selected = rng.choice(M, size=total_needed, replace=False)\n")
        f.write("rng.shuffle(selected)\n\n")

        f.write("[noise 文件列表]\n")
        for name, n in zip(on_names, on_n):
            f.write(f"{name}\t{n}\n")
        f.write("\n")

        f.write("[环境]\n")
        f.write(f"python_version: {sys.version.split()[0]}\n")
        f.write(f"time: {time_str}\n")

    print(f"记录已保存: {record_path}")

    # 检查
    for gi in range(num_groups):
        oc = sorted(os.listdir(origin_outs[gi]))
        fc = sorted(os.listdir(filter_outs[gi]))
        n_o = sum(np.load(os.path.join(origin_outs[gi], x), mmap_mode="r").shape[0] for x in oc)
        n_f = sum(np.load(os.path.join(filter_outs[gi], x), mmap_mode="r").shape[0] for x in fc)
        print(
            f"第{gi+1}组: origin文件{len(oc)}, filter文件{len(fc)}, "
            f"文件名一致={oc == fc}, origin窗口{n_o}, filter窗口{n_f}"
        )


# ======================= 入口 =======================

if __name__ == "__main__":
    # test
    select_noise_pair(
        avalanche_dir=os.path.join(origin_root, "test-avalanche"),
        origin_noise_dir=os.path.join(origin_root, "test-noise"),
        filter_noise_dir=os.path.join(filter_root, "test-noise"),
        origin_selected_dir=os.path.join(origin_root, "test-noise-selected"),
        filter_selected_dir=os.path.join(filter_root, "test-noise-selected"),
        record_tag="test",
        num_groups=1,
    )

    # val
    select_noise_pair(
        avalanche_dir=os.path.join(origin_root, "val-avalanche"),
        origin_noise_dir=os.path.join(origin_root, "val-noise"),
        filter_noise_dir=os.path.join(filter_root, "val-noise"),
        origin_selected_dir=os.path.join(origin_root, "val-noise-selected"),
        filter_selected_dir=os.path.join(filter_root, "val-noise-selected"),
        record_tag="val",
        num_groups=1,
    )

    # train
    select_noise_pair(
        avalanche_dir=os.path.join(origin_root, "train-avalanche"),
        origin_noise_dir=os.path.join(origin_root, "train-noise"),
        filter_noise_dir=os.path.join(filter_root, "train-noise"),
        origin_selected_dir=os.path.join(origin_root, "train-noise-selected"),
        filter_selected_dir=os.path.join(filter_root, "train-noise-selected"),
        record_tag="train",
        num_groups=4,
    )

    print("\n全部完成 ✔")
