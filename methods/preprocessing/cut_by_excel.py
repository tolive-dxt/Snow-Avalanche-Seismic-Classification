# -*- coding: utf-8 -*-
"""
按 Excel 中记录的时间区间，用 obspy 切割 original-data 中的 .pri0 波形。

规则
----
* 时间区间为「左闭右开」[start, end)：start 采样点包含，end 采样点不包含。
* 原始文件（.pri0 与 Excel）只读，绝不修改；结果统一写到 cut-result/。
* 每张 Excel 对应 cut-result/ 下的一个同名子目录。
* 输出保持原始格式（与你的参考脚本一致：format=tr.stats._format）。
* 若一个区间跨多个 .pri0，则每个文件各切一段，按起始时间命名区分。

依赖
----
    pip install pandas openpyxl obspy numpy

运行
----
    python cut_by_excel.py
"""

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import Trace, UTCDateTime, read

# ============================================================================
# 配置区
# ============================================================================
ORIGINAL_DIR = Path("original-data")          # 原始 .pri0 目录（只读）
OUTPUT_DIR = Path("cut-result")               # 输出根目录
EXCEL_FILES = [                               # 要处理的覆盖表，每张一个子目录
    "avalanche_time_coverage.xlsx",
    "avalanche-precise_time_coverage.xlsx",
    "avalanche-precise-complement_time_coverage.xlsx",
    "noise_time_coverage.xlsx",
]

# 采样点对齐容差：避免浮点误差在边界多切/少切一个采样点
EPS = 1e-6


# ============================================================================
# 一、读取 Excel
# ============================================================================
def parse_time(value) -> UTCDateTime:
    """把单元格统一解析成 UTCDateTime，兼容字符串和 datetime。"""
    if isinstance(value, _dt.datetime):        # pandas.Timestamp 也是 datetime 子类
        return UTCDateTime(value)

    text = str(value).strip()
    # "2000-01-01 T 12:00:00.00" -> "2000-01-01T12:00:00.00"
    text = text.replace(" T ", "T").replace(" ", "T")
    return UTCDateTime(text)


def pick_column(df, candidates):
    """在 DataFrame 中按候选列名（忽略大小写/空格）找到第一个匹配列。"""
    for col in df.columns:
        if str(col).strip().lower() in candidates:
            return col
    return None


def load_events(path: Path):
    """读取一张覆盖表，返回 [(id, start, end), ...]，并跳过空行/非法行。"""
    df = pd.read_excel(path)

    id_col = pick_column(df, {"index"}) or df.columns[0]
    start_col = pick_column(df, {"starttime", "start (utc)", "start"})
    end_col = pick_column(df, {"endtime", "end (utc)", "end"})
    if start_col is None or end_col is None:
        raise ValueError(f"{path.name} 找不到 start/end 列，实际列: {list(df.columns)}")

    events = []
    for _, row in df.iterrows():
        if pd.isna(row[start_col]) or pd.isna(row[end_col]):
            continue

        raw_id = row[id_col]
        eid = int(float(raw_id)) if not pd.isna(raw_id) else len(events) + 1

        start = parse_time(row[start_col])
        end = parse_time(row[end_col])
        if end <= start:
            print(f"  [跳过] {path.name} id={eid}: start >= end")
            continue

        events.append((eid, start, end))
    return events


def check_overlaps(events, name: str):
    """检查同一张表内部的时间区间是否重叠，并打印报告。

    按 start 排序后，若后一段 start < 前一段 end，则两段在 [start,end) 下相交。
    """
    ordered = sorted(events, key=lambda x: x[1])
    hits = []
    for (i1, s1, e1), (i2, s2, e2) in zip(ordered, ordered[1:]):
        if s2 < e1:
            hits.append((i1, s1, e1, i2, s2, e2))

    if hits:
        print(f"  [重叠] {name}: 发现 {len(hits)} 处重叠")
        for h in hits[:10]:
            print(f"      id {h[0]} [{h[1]},{h[2]})  与  id {h[3]} [{h[4]},{h[5]})")
    else:
        print(f"  [重叠] {name}: 无重叠（共 {len(events)} 行）")
    return hits


# ============================================================================
# 二、核心切割：[start, end) 右开
# ============================================================================
def slice_trace(tr: Trace, start: UTCDateTime, end: UTCDateTime):
    """截取 [start, end) 的采样点，end 对应采样点不包含。

    采样点 k 的时刻 = t0 + k/fs。取满足 start <= t0 + k/fs < end 的 k：
        i0 = ceil((start - t0) * fs)
        i1 = ceil((end   - t0) * fs)
    切片 data[i0:i1] 天然「含 i0、不含 i1」，正好是右开区间。
    """
    t0 = tr.stats.starttime
    fs = tr.stats.sampling_rate

    i0 = max(0, int(np.ceil((start - t0) * fs - EPS)))
    i1 = min(tr.stats.npts, int(np.ceil((end - t0) * fs - EPS)))
    if i1 <= i0:
        return None

    seg = Trace()
    seg.stats = tr.stats.copy()
    seg.data = tr.data[i0:i1].copy()             # 赋值 data 会自动同步 npts
    seg.stats.starttime = t0 + i0 / fs           # 新起点 = 第 i0 个采样点
    return seg


# ============================================================================
# 三、主流程
# ============================================================================
def main():
    files = sorted(ORIGINAL_DIR.rglob("*.pri0"))
    print(f"共找到 {len(files)} 个 .pri0 文件")

    for excel_name in EXCEL_FILES:
        excel_path = Path(excel_name)
        if not excel_path.exists():
            print(f"\n[跳过] 找不到 {excel_name}")
            continue

        print("\n" + "=" * 74)
        print(f"处理 {excel_name}")
        events = load_events(excel_path)
        print(f"  有效区间: {len(events)} 行")
        check_overlaps(events, excel_name)

        # 去掉结尾多余的 "_time_coverage"
        label = excel_path.stem.removesuffix("_time_coverage")
        out_dir = OUTPUT_DIR / label
        out_dir.mkdir(parents=True, exist_ok=True)

        total = 0
        for path in files:
            tr = read(str(path))[0]
            src_start = tr.stats.starttime
            src_end = src_start + tr.stats.npts / tr.stats.sampling_rate
            for eid, evt_start, evt_end in events:
                cut_start = max(src_start, evt_start)
                cut_end = min(src_end, evt_end)
                if cut_start >= cut_end:
                    continue

                seg = slice_trace(tr, cut_start, cut_end)
                if seg is None:
                    continue

                # 只对 avalanche-precise 表打印该样本的采样点数
                if excel_path.stem == "avalanche-precise_time_coverage":
                    print(f"  id={eid}  npts={seg.stats.npts}  [{cut_start} , {cut_end})")

                # 保持原始格式写出（与参考脚本一致）
                fmt = getattr(tr.stats, "_format", None) or "PRI0"
                name = f"{eid:04d}_{cut_start.strftime('%Y-%m-%dT%H-%M-%S')}.pri0"
                with (out_dir / name).open("xb") as output:
                    seg.write(output, format=fmt)
                total += 1

        print(f"  已输出 {total} 段 -> {out_dir}")

    print("\n" + "=" * 74)
    print("全部完成。")


if __name__ == "__main__":
    main()
