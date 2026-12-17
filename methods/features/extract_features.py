# extract_features.py  (WORK 草稿本)
# 从 npy/ 读取全部窗口，计算逐窗特征，保存到 WORK/features.npz
# 同时抽样保存原始窗口，供波形/包络/时频图使用

import os

DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import numpy as np
import pandas as pd

ROOT = os.path.join(DATA_ROOT, 'three_class')
NPY = os.path.join(ROOT, "npy")
WORK = os.path.join(ROOT, "WORK")
SR = 100.0
WIN = 256

CLASSES = ["avalanche-precise", "avalanche-precise-complement", "noise"]

from scipy.ndimage import uniform_filter1d


def window_features(x, sr=SR):
    """x: (n, 256) float64 -> dict of (n,) float32"""
    n, m = x.shape
    out = {}

    e = x * x
    m2 = e.mean(axis=1)
    rms = np.sqrt(m2)
    peak = np.abs(x).max(axis=1)
    m3 = (x ** 3).mean(axis=1)
    m4 = (e * e).mean(axis=1)
    m2s = np.where(m2 > 0, m2, np.nan)

    out["rms"] = rms
    out["peak"] = peak
    out["crest"] = peak / np.where(rms > 0, rms, np.nan)
    out["kurt"] = m4 / (m2s ** 2)                     # Pearson, 高斯=3
    out["skew"] = m3 / (m2s ** 1.5)
    out["zcr"] = (np.diff(np.signbit(x), axis=1).sum(axis=1)) * sr / 2.0 / m

    # STA/LTA：STA 0.2 s = 20 点，LTA 2.0 s = 200 点
    sta = uniform_filter1d(e, size=20, axis=1, mode="nearest")
    lta = uniform_filter1d(e, size=200, axis=1, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = sta / lta
    r[~np.isfinite(r)] = np.nan
    out["stalta_max"] = np.nanmax(r, axis=1)

    # 频谱
    w = np.hanning(m)
    X = np.fft.rfft(x * w, axis=1)
    P = (X.real ** 2 + X.imag ** 2)
    f = np.fft.rfftfreq(m, 1.0 / sr)

    Psum = P.sum(axis=1)
    Ps = np.where(Psum > 0, Psum, np.nan)

    out["f_dom"] = f[np.argmax(P, axis=1)]
    out["f_cent"] = (P @ f) / Ps
    out["f_bw"] = np.sqrt((P @ (f ** 2)) / Ps - out["f_cent"] ** 2)

    # 谱平坦度
    eps = 1e-20
    gm = np.exp(np.log(P + eps).mean(axis=1))
    am = P.mean(axis=1)
    out["flatness"] = gm / np.where(am > 0, am, np.nan)

    # 95% 滚降频率
    cum = np.cumsum(P, axis=1) / Ps[:, None]
    out["f_roll95"] = f[np.argmax(cum >= 0.95, axis=1)]

    # 分频带相对能量
    bands = [(0, 0.5), (0.5, 2), (2, 5), (5, 10), (10, 20), (20, 50)]
    for lo, hi in bands:
        sel = (f >= lo) & (f < hi)
        out[f"band_{lo:g}_{hi:g}"] = P[:, sel].sum(axis=1) / Ps

    return {k: v.astype(np.float32) for k, v in out.items()}


def main():
    idx = pd.read_csv(os.path.join(NPY, "index.csv"))
    idx = idx[idx.n_windows > 0].reset_index(drop=True)
    total = int(idx.n_windows.sum())
    print(f"文件 {len(idx)} 个，总窗口 {total}")

    # 预分配
    feats = None
    file_of = np.zeros(total, dtype=np.int32)
    cls_of = np.zeros(total, dtype=np.int8)

    rng = np.random.default_rng(42)
    samples = {c: [] for c in CLASSES}     # 原始窗口抽样
    psd = {c: [] for c in CLASSES}         # 周期图抽样
    N_SAMP, N_PSD = 400, 3000              # 每类抽样上限
    n_samp = {c: 0 for c in CLASSES}
    n_psd = {c: 0 for c in CLASSES}

    ptr = 0
    for ci, sub in enumerate(CLASSES):
        sub_idx = idx[idx.subdir == sub]
        print(f"\n[{sub}] {len(sub_idx)} 文件")
        for k, row in enumerate(sub_idx.itertuples()):
            path = os.path.join(NPY, sub, row.prefix + ".npy")
            if not os.path.exists(path):          # 分片情况
                path = os.path.join(NPY, sub, row.prefix + "_part000.npy")
            arr = np.load(path, mmap_mode="r")
            n = arr.shape[0]

            CH = 8192
            for s in range(0, n, CH):
                e = min(s + CH, n)
                x = np.asarray(arr[s:e], dtype=np.float64)
                f = window_features(x)
                if feats is None:
                    feats = {kk: np.empty(total, dtype=np.float32) for kk in f}
                for kk, v in f.items():
                    feats[kk][ptr:ptr + (e - s)] = v
                file_of[ptr:ptr + (e - s)] = idx.index.get_loc(row.Index)
                cls_of[ptr:ptr + (e - s)] = ci
                ptr += (e - s)

                # 抽样（按累计行数封顶）
                if n_samp[sub] < N_SAMP:
                    take = min(N_SAMP - n_samp[sub], e - s)
                    sel = rng.choice(e - s, size=take, replace=False)
                    samples[sub].append(x[sel])
                    n_samp[sub] += take
                if n_psd[sub] < N_PSD:
                    take = min(N_PSD - n_psd[sub], e - s)
                    sel = rng.choice(e - s, size=take, replace=False)
                    xw = x[sel] * np.hanning(WIN)
                    X = np.fft.rfft(xw, axis=1)
                    psd[sub].append((X.real ** 2 + X.imag ** 2) / WIN)
                    n_psd[sub] += take
            if k % 100 == 0:
                print(f"  {k+1}/{len(sub_idx)}", flush=True)

    assert ptr == total, (ptr, total)

    out = {f"feat_{k}": v for k, v in feats.items()}
    out["file_of"] = file_of
    out["cls_of"] = cls_of
    for c in CLASSES:
        out[f"samp_{c}"] = np.concatenate(samples[c]).astype(np.float32)
        out[f"psd_{c}"] = np.concatenate(psd[c]).astype(np.float32)
    out["freqs"] = np.fft.rfftfreq(WIN, 1.0 / SR).astype(np.float32)

    np.savez_compressed(os.path.join(WORK, "features.npz"), **out)
    print(f"\n已保存 {os.path.join(WORK, 'features.npz')}  ({ptr} 行)")
    print("特征列:", list(feats.keys()))


if __name__ == "__main__":
    main()
