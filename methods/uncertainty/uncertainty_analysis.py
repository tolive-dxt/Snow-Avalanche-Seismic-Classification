# Curated 2026-11-24: visualization code removed; numerical methods retained.
"""Compute uncertainty formula checks, equal-count decile accuracy, risk/coverage tables and reports. Figure generation is excluded from this deposit."""
import os

DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import sys
import glob
import numpy as np
import pandas as pd
try:
    sys.stdout.reconfigure(errors='replace')
except (AttributeError, ValueError):
    pass
ENS_CSV = os.path.join(DATA_ROOT, 'EnsembleResults', 'ensemble_uncertainty_results.csv')
MCD_DIR = os.path.join(DATA_ROOT, 'MCDropoutResults')
OUT = os.path.join(DATA_ROOT, 'Analysis')
RAW_AVALANCHE = os.path.join(DATA_ROOT, 'origin', 'test-avalanche')
RAW_NOISE = os.path.join(DATA_ROOT, 'origin', 'test-noise-selected')
EPS = 1e-12
NB = 10
_trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
C_ENS, C_ENS_L = ('#214A78', '#B0C4DC')
C_MCD, C_MCD_L = ('#C64252', '#E6B4BD')

def entropy_binary(p1, eps=EPS):
    p1 = np.clip(np.asarray(p1, dtype=float), eps, 1.0 - eps)
    return -(p1 * np.log(p1) + (1.0 - p1) * np.log(1.0 - p1))

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))

def risk_coverage(u, correct, grid=None):
    u = np.asarray(u, float)
    correct = np.asarray(correct, int)
    order = np.argsort(u, kind='mergesort')
    c = correct[order]
    k = np.arange(1, len(c) + 1)
    cov = k / len(c)
    acc = np.cumsum(c) / k
    if grid is None:
        grid = np.linspace(0.05, 1.0, 96)
    return (grid, np.interp(grid, cov, acc))

def aurc(u, correct):
    g, a = risk_coverage(u, correct, grid=np.linspace(0, 1, 201))
    return float(_trapz(1.0 - a, g))

def auroc(score, positive):
    score = np.asarray(score, float)
    positive = np.asarray(positive, int)
    n1, n0 = (positive.sum(), (1 - positive).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(score, kind='mergesort')
    s = score[order]
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return (ranks[positive == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)

def window_std(ens):
    cache_path = os.path.join(OUT, '_win_std.npy')
    if not (os.path.isdir(RAW_AVALANCHE) and os.path.isdir(RAW_NOISE)):
        return np.full(len(ens), np.nan)
    cache, out = ({}, np.zeros(len(ens)))
    for k, (f, i) in enumerate(zip(ens['source_file'].values, ens['window_index'].values)):
        if f not in cache:
            p = os.path.join(RAW_AVALANCHE, f)
            if not os.path.exists(p):
                p = os.path.join(RAW_NOISE, f)
            cache[f] = np.load(p, mmap_mode='r')
        out[k] = float(np.std(cache[f][i]))
    np.save(cache_path, out)
    return out

if __name__ == "__main__":
    if not os.path.isfile(ENS_CSV) or not glob.glob(os.path.join(MCD_DIR, '*_mc_uncertainty.csv')):
        sys.exit('This analysis requires local outputs of Ensemble.py and MCD.py. '
                 'For public aggregate metrics, run scripts/reproduce_metrics.py instead.')
    os.makedirs(OUT, exist_ok=False)
    ens = pd.read_csv(ENS_CSV)
    N = len(ens)
    mcd_frames = []
    for f in sorted(glob.glob(os.path.join(MCD_DIR, '*_mc_uncertainty.csv'))):
        d = pd.read_csv(f)
        d = d[d['type'] == 'test'].reset_index(drop=True)
        d['model'] = d['model'].astype(str)
        mcd_frames.append(d)
    mcd = pd.concat(mcd_frames, ignore_index=True)
    for d in mcd_frames:
        assert (d['label'].to_numpy() == ens['label'].to_numpy()).all(), '样本顺序不一致'
    L = []
    L.append('=' * 80)
    L.append('Ensemble / MCD 不确定性公式一致性核验')
    L.append('=' * 80)
    L.append(f'样本数 N = {N}；Ensemble 与 4 个 MCD 模型逐样本 label 顺序完全一致（已断言）')
    L.append('')
    pe_ens_recalc = entropy_binary(ens['mean_p_class1'].to_numpy())
    d_pe = np.abs(pe_ens_recalc - ens['predictive_entropy'].to_numpy())
    L.append('[1.1] Ensemble  predictive_entropy = H(mean_p_class1)')
    L.append(f"      统一公式重算 vs CSV 原列：最大绝对偏差 = {d_pe.max():.3e}  -> {('完全一致（同一公式）' if d_pe.max() < 1e-05 else '不一致')}")
    L.append(f"      mean_p_class0 + mean_p_class1 与 1 的最大偏离 = {np.abs(ens['mean_p_class0'] + ens['mean_p_class1'] - 1).max():.3e}")
    L.append('')
    L.append('[1.2] MCD  pred_entropy = H(mean over 32 dropout passes)')
    for d in mcd_frames:
        dev = np.abs(entropy_binary(d['mean_p_class1'].to_numpy()) - d['pred_entropy'].to_numpy()).max()
        L.append(f"      {d['model'].iloc[0]:<36s} 最大偏差 = {dev:.3e}  -> {('一致' if dev < 1e-05 else '不一致')}")
    L.append('')
    L.append('[1.3] mutual_information = H(mean p) - mean H(p_m)   （无法反算，用数学约束检验）')
    L.append(f"      Ensemble: MI > PE 的样本数 = {int((ens['mutual_information'] > ens['predictive_entropy'] + 1e-09).sum())}  (应为 0)")
    for d in mcd_frames:
        L.append(f"      {d['model'].iloc[0]:<36s} MI > PE 的样本数 = {int((d['mutual_info'] > d['pred_entropy'] + 1e-09).sum())}")
    L.append(f"      Ensemble MI 与 ensemble_var_sum 的相关系数 = {np.corrcoef(ens['mutual_information'], ens['ensemble_var_sum'])[0, 1]:.4f}")
    L.append('')
    L.append('[1.4] 结论')
    L.append('      PE：两侧公式完全同构，可视为同一公式（重算偏差 ~1e-7，float32 精度）。')
    L.append('      MI：两侧都是 H(mean)-mean(H) 的自然对数形式，定义一致。')
    L.append('      差异：仅“分歧来源的样本量”不同（Ensemble 4 个成员 vs MCD 32 次 dropout），')
    L.append('            有限样本偏差不同，故 MI 绝对值不能横比，只能比较趋势/排序。')
    L.append('')
    L.append('[1.5] 顺带发现的两处 ECE 实现不一致（不影响 MI/Entropy）')
    L.append('      (i)  分箱边界：Ensemble 最后一箱用 <=（含 p=1.0）；MCD 全部用 <，p=1.0 被丢弃。')
    L.append('      (ii) MCD.py 第 591 行 compute_ece(x, y) 传入的是“已分箱的 10 个点”，')
    L.append('           函数内部又按 [0,1] 重新分箱，N=10 而非 2248，该 ECE 数值不可用；')
    L.append('           MCD.py 后段的 compute_ece(conf, acc, counts) 才是正确写法。')
    formula_txt = '\n'.join(L)
    open(os.path.join(OUT, 'formula_check.txt'), 'w', encoding='utf-8').write(formula_txt + '\n')
    print(formula_txt)
    wstd = window_std(ens)
    ens_u = pd.DataFrame({'method': 'Ensemble', 'model': 'Ensemble', 'label': ens['label'], 'pred': ens['pred'], 'mean_p_class1': ens['mean_p_class1'], 'entropy': pe_ens_recalc, 'mutual_information': ens['mutual_information'], 'window_std': wstd})
    ens_u['correct'] = (ens_u['pred'] == ens_u['label']).astype(int)
    mcd_u = pd.concat([pd.DataFrame({'method': 'MCD', 'model': d['model'].iloc[0], 'label': d['label'], 'pred': d['pred'], 'mean_p_class1': d['mean_p_class1'], 'entropy': entropy_binary(d['mean_p_class1'].to_numpy()), 'mutual_information': d['mutual_info'].to_numpy(), 'window_std': wstd}) for d in mcd_frames], ignore_index=True)
    mcd_u['correct'] = (mcd_u['pred'] == mcd_u['label']).astype(int)
    pd.concat([ens_u, mcd_u], ignore_index=True).to_csv(os.path.join(OUT, 'consistent_uncertainty.csv'), index=False)

    def equal_count_index(z, nb=NB):
        """返回每个样本所属的箱号；每箱样本数 = n/nb（最多差 1）"""
        n = len(z)
        order = np.argsort(z, kind='mergesort')
        idx = np.empty(n, dtype=int)
        idx[order] = np.arange(n) * nb // n
        return idx
    bin_rows, mcd_curve, rc_store = ([], {}, {})
    for ucol, utype in [('mutual_information', 'mutual_information'), ('entropy', 'entropy')]:
        ue = ens_u[ucol].to_numpy()
        um = mcd_u[ucol].to_numpy()
        ie = equal_count_index(ue)
        model_bins = {}
        for d in mcd_frames:
            sel = mcd_u['model'].to_numpy() == d['model'].iloc[0]
            model_bins[d['model'].iloc[0]] = (sel, equal_count_index(um[sel]))
        ce = ens_u['correct'].to_numpy()
        cm = mcd_u['correct'].to_numpy()
        rows_e, rows_m, per_model_rows = ([], [], [])
        for b in range(NB):
            me = ie == b
            x = b + 1
            n_e, k_e = (int(me.sum()), int(ce[me].sum()))
            lo_e, hi_e = wilson_ci(k_e, n_e)
            rows_e.append((x, n_e, k_e / n_e, lo_e, hi_e))
            accs, los, his, n_tot = ([], [], [], 0)
            for d in mcd_frames:
                sel_model, idx_model = model_bins[d['model'].iloc[0]]
                full = np.zeros(len(cm), dtype=bool)
                full[sel_model] = idx_model == b
                n_d = int(full.sum())
                n_tot += n_d
                if n_d < 5:
                    continue
                k_d = int(cm[full].sum())
                lo_d, hi_d = wilson_ci(k_d, n_d)
                accs.append(k_d / n_d)
                los.append(lo_d)
                his.append(hi_d)
                per_model_rows.append((d['model'].iloc[0], utype, x, n_d, k_d / n_d, lo_d, hi_d))
            rows_m.append((x, n_tot, float(np.mean(accs)), float(np.mean(los)), float(np.mean(his)), float(np.std(accs))))
        se = pd.DataFrame(rows_e, columns=['x', 'n', 'accuracy', 'ci_lo', 'ci_hi'])
        se.insert(0, 'uncertainty', utype)
        se.insert(0, 'model', 'Ensemble')
        se.insert(0, 'method', 'Ensemble')
        bin_rows.append(se)
        mcd_curve['Ensemble', utype] = se
        sm = pd.DataFrame(rows_m, columns=['x', 'n', 'accuracy', 'ci_lo', 'ci_hi', 'err'])
        mcd_curve['MCD', utype] = sm
        pm = pd.DataFrame(per_model_rows, columns=['model', 'uncertainty', 'x', 'n', 'accuracy', 'ci_lo', 'ci_hi'])
        pm.insert(0, 'method', 'MCD')
        bin_rows.append(pm)
        g, a = risk_coverage(ens_u[utype], ens_u['correct'])
        rc_store['Ensemble', utype] = (g, a, aurc(ens_u[utype], ens_u['correct']))
        g, a = risk_coverage(mcd_u[utype], mcd_u['correct'])
        rc_store['MCD', utype] = (g, a, aurc(mcd_u[utype], mcd_u['correct']))
    bin_df = pd.concat(bin_rows, ignore_index=True)
    bin_df.to_csv(os.path.join(OUT, 'binned_accuracy.csv'), index=False)
    pd.DataFrame([(m, u, g, a, ar) for (m, u), (g, a, ar) in rc_store.items()], columns=['method', 'uncertainty', 'coverage', 'accuracy', 'aurc']).to_csv(os.path.join(OUT, 'risk_coverage.csv'), index=False)
    acc_ens, acc_mcd = (ens_u['correct'].mean(), mcd_u['correct'].mean())
    R = []
    R.append('=' * 80)
    R.append('“不确定度 -> 样本正确率”结果（等样本量十分位）')
    R.append('=' * 80)
    R.append(f'分箱：等样本量十分位 —— 先按原始 MI / PE 排序，再按名次等量切分（每箱约 {N // NB} 个），')
    R.append('      箱内取正确率均值；横轴 = 十分位序号（1 = 最确定，10 = 最不确定），不做归一化。')
    R.append('误差：色带 (shading) = 该箱正确率的 Wilson 95% CI（MCD 取 4 个模型各自 CI 的平均）；')
    R.append('      散点误差棒 (error bar) = 4 个模型在该箱正确率的 ±1 SD（模型间离散度），不是 CI。')
    R.append(f'N = {N}；Ensemble OA = {acc_ens:.4f}；MCD（4 模型合并）OA = {acc_mcd:.4f}')
    R.append('')
    R.append('分箱正确率（横轴 = 十分位序号，1 = 最确定）')
    R.append('-' * 80)
    for utype in ['mutual_information', 'entropy']:
        for m in ['Ensemble', 'MCD']:
            c = mcd_curve[m, utype]
            R.append(f'  {m:<9s}{utype:<20s} ' + ' '.join((f'{v:.2f}' for v in c['accuracy'])))
            R.append(f"  {'':<9s}{'x / n':<20s} " + ' '.join((f'{v:.2f}' for v in c['x'])) + '   | ' + ' '.join((str(int(v)) for v in c['n'])))
    R.append('')
    R.append('不确定度作为“错误探测器”的判别力')
    R.append('-' * 80)
    R.append(f"  Ensemble  AUROC(MI) = {auroc(ens_u['mutual_information'], 1 - ens_u['correct']):.3f}   AUROC(Entropy) = {auroc(ens_u['entropy'], 1 - ens_u['correct']):.3f}")
    R.append(f"  MCD       AUROC(MI) = {auroc(mcd_u['mutual_information'], 1 - mcd_u['correct']):.3f}   AUROC(Entropy) = {auroc(mcd_u['entropy'], 1 - mcd_u['correct']):.3f}")
    R.append('')
    R.append('“自信错分簇”（Ensemble，饱和输出 p1<0.01 且真实为雪崩）')
    R.append('-' * 80)
    clus = ens_u[(ens_u['mean_p_class1'] < 0.01) & (ens_u['label'] == 1)]
    R.append(f"  n = {len(clus)}（占 {len(clus) / N * 100:.1f}%），MI 中位数 = {clus['mutual_information'].median():.2e}，Entropy 中位数 = {clus['entropy'].median():.4f}")
    R.append(f"  窗口幅度 σ 中位数 = {clus['window_std'].median():.0f}（全体 {ens_u['window_std'].median():.0f}）")
    R.append('  这是 4 个成员共享的盲区：分歧类指标在原理上看不见它，')
    R.append('  因此第 1 档（MI≈0、PE≈0，最“确定”）的正确率被拉到 0.37/0.42，远低于 OA。')
    R.append('')
    report = '\n'.join(R)
    open(os.path.join(OUT, 'analysis_report.txt'), 'w', encoding='utf-8').write(report + '\n')
    print('\n' + report)
