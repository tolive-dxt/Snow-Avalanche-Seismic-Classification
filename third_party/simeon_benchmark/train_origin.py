#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_origin.py
=============================================================================
基于论文 "Autoencoder-based feature extraction for the automatic detection of
snow avalanches in seismic data" (GMD, 2025) 及其作者源代码，对本次提供的
origin/ 数据（已分为 train / val / test，且 train 含 4 组 noise）进行：

    1) 自编码器（TAE 或 SAE）无监督特征提取训练
    2) 用 val 验证（随机森林分类器在 val 上的表现）
    3) 在 test 上测试，输出 4 组 noise 各自的测试混淆矩阵与指标

【重要：以你的实际样本为准】
    origin/ 每个 .npy 形状为 (n_windows, 256)，每一行是一条 256 点时序窗口。
    - SAE：对每窗前 200 点做 200 点 FFT，使用全部幅值，沿用作者
           models/SAE.py（不改）。
    - TAE：作者原版结构为 Conv1d(kernel=20, stride=10) × 3 层 + LSTM，
           该结构要求输入长度很高（256 经 3 次 stride=10 卷积后长度塌缩为 0，
           无法前向）。原脚本曾把 256 补零到 1000/2000，这是错误的（~87% 是零）。
           现改用 models/TAE_origin.py 中的 TAE256：专为 256 点重新设计
           （kernel=7, stride=2, padding=3，256->128->64->32 三层卷积 + LSTM
           瓶颈 dim=32 + 对称转置卷积精确重建 256），不做任何补零。
           保留了论文精髓：时序卷积提取 + LSTM 瓶颈 + 自重建 + 随机森林分类。

本脚本将模型结构与超参数写入输出目录的 model_structure_{model_name}.txt。

---------------------------------------------------------------------------
用法（在你本地运行）：
    # 训练 TAE（适配 256 点的版本），结果保存到 ./outputs
    python train_origin.py --model tae --data-root ./origin --out ./outputs

    # 训练 SAE（基于 200 点 FFT）
    python train_origin.py --model sae --data-root ./origin --out ./outputs

提速技巧（不影响模型结构，仅改“输入层面/工程”）：
    --cache-dir DIR  预处理结果缓存目录（默认 ./.cache），重跑脚本秒级启动。

可选参数（用于快速调试，默认即论文/适配参数）：
    --epochs N           覆盖训练轮数（论文 TAE=120, SAE=10）
    --max-per-class N    每个类别(雪崩/噪声)最多取 N 个样本（调试用）
    --noise-groups 1,2,3,4  指定训练用哪几组 noise（默认全部 4 组）
    --batch N            批大小（论文=128）
    --num-workers N      DataLoader 进程数（默认 0，Windows 建议保持 0）
    --no-cuda            强制使用 CPU
---------------------------------------------------------------------------
依赖：torch, numpy, pandas, scikit-learn, openpyxl
（与作者 requirements.txt 一致；不需要 obspy）
=============================================================================
"""

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# ---- 作者源代码中的模型（请勿改动这些文件，保持与论文一致）----
from models.SAE import SAE
# TAE 适配 256 点样本：如下新模块（非作者原文件），其余分类/超参沿用作者代码
from models.TAE_origin import TAE256
from models.Random_Forests import get_random_forest


# =============================================================================
# 1. 超参数
#    TAE 部分：lr/batch/epochs/feature_dim/batch_dist 沿用 selected_tae；
#              kernel_size/stride 改为适配 256 点的 7/2（原版为 20/10，256 不可用）。
#    SAE 部分：完整沿用 selected_sae。
# =============================================================================
TAE_PARAMS = dict(
    lr=1e-4, batch=128, epochs=120,
    hidden_dim=1.0, feature_dim=32, kernel_size=7, stride=2,
    activation_fct='leaky_relu', batch_dist=0.6,
    aug=0,            # 256 点信号无法做窗口平移增广 -> 关闭
)
SAE_PARAMS = dict(
    lr=1e-4, batch=128, epochs=10,
    layers=3, hidden_dim=0, feature_dim=16, activation_fct='tanh',
    spectral_length=200, batch_dist=0.5,
    aug=0, n_freqs=200,
)


# =============================================================================
# 2. 数据集：读取 origin/ 下的 .npy 时序文件
#    关键优化：所有 .npy 只在初始化时读取一次并预计算成张量缓存到内存
#    （可选同时落盘到 cache 目录），之后每个 epoch 仅做张量索引，
#    不再重复读文件、不再给 TAE 计算它用不到的频谱 FFT。
#    TAE 直接以真实 256 点（逐样本 absmax 归一化到 [-1,1]）为输入，不做补零。
# =============================================================================
class OriginDataset(Dataset):
    def __init__(self, root, split, noise_group=None,
                 model='tae', spec_len=200, fft_n=256,
                 max_per_class=None, cache_dir='./.cache'):
        self.root = Path(root)
        self.split = split
        self.model = model
        self.spec_len = spec_len
        self.fft_n = fft_n
        self.cache_dir = cache_dir
        self.noise_group = noise_group
        self.max_per_class = max_per_class

        av_dir = self.root / f'{split}-avalanche'
        if split == 'train':
            ns_dir = self.root / f'train-noise-selected-{noise_group}'
        else:
            ns_dir = self.root / f'{split}-noise-selected'
        if not av_dir.exists() or not ns_dir.exists():
            raise FileNotFoundError(f'缺少目录: {av_dir} 或 {ns_dir}')

        # 数据源格式：每个 .npy 形状为 (n_windows, 256)，每行是一条 256 点窗口
        self.samples = []
        for f in sorted(av_dir.glob('*.npy')):
            self.samples.append((f, 1))
        for f in sorted(ns_dir.glob('*.npy')):
            self.samples.append((f, 0))
        if max_per_class is not None:
            av = [s for s in self.samples if s[1] == 1][:max_per_class]
            ns = [s for s in self.samples if s[1] == 0][:max_per_class]
            self.samples = av + ns

        print(f'[{split}] noise_group={noise_group} -> '
              f'avalanche={sum(1 for s in self.samples if s[1]==1)}, '
              f'noise={sum(1 for s in self.samples if s[1]==0)}, '
              f'total={len(self.samples)}')

        self.temporal = None   # TAE 预计算输入（真实 256 点，归一化）
        self.spectral = None   # SAE 预计算输入（200 点 FFT 幅值）
        self._load_or_cache()

    # ---- 缓存指纹（数据变化会自动失效）----
    def _fingerprint(self):
        av = self.root / f'{self.split}-avalanche'
        ns = self.root / (f'train-noise-selected-{self.noise_group}'
                          if self.split == 'train' else f'{self.split}-noise-selected')
        n_av = len(list(av.glob('*.npy')))
        n_ns = len(list(ns.glob('*.npy')))
        mt = max(av.stat().st_mtime, ns.stat().st_mtime)
        ng = self.noise_group if self.noise_group is not None else 'x'
        return f'{self.split}_{ng}_{n_av}_{n_ns}_{int(mt)}_{self.max_per_class}'

    def _cache_path(self):
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        return Path(self.cache_dir) / f'origin_{self._fingerprint()}.npz'

    def _read_all(self):
        """每个 .npy 形状为 (n_windows, 256)：把每一行展开成一条 256 点样本。"""
        rows, labels = [], []
        for p, lab in self.samples:
            a = np.load(p).astype(np.float32)
            if a.ndim == 1:
                a = a[None, :]
            rows.append(a)
            labels.append(np.full(a.shape[0], lab, dtype=np.float32))
        return np.vstack(rows), np.concatenate(labels)

    def _load_or_cache(self):
        cpath = self._cache_path()
        if cpath.exists():
            d = np.load(cpath)
            raw, labels = d['raw'], d['labels']
            print(f'  [缓存命中] 直接加载 {cpath.name}')
        else:
            t0 = time.time()
            raw, labels = self._read_all()
            np.savez(cpath, raw=raw, labels=labels)
            print(f'  [缓存写入] {cpath.name}  ({time.time()-t0:.1f}s)')
        self.raw = raw
        self.labels = labels
        self._precompute_features()

    def _precompute_features(self):
        N = self.raw.shape[0]
        if self.model == 'tae':
            # 直接以真实信号长度作为序列长度（实测全为 256，不做补零）
            T = self.raw.shape[1]
            out = np.zeros((N, 1, T), dtype=np.float32)
            for i in range(N):
                a = self.raw[i].astype(np.float32)
                am = float(np.max(np.abs(a))) + 1e-12
                out[i, 0] = a / am            # 逐样本 absmax 归一化到 [-1, 1]
            self.temporal = torch.from_numpy(out)
        else:  # sae
            F, Nf = self.spec_len, self.fft_n
            out = np.zeros((N, 1, F), dtype=np.float32)
            for i in range(N):
                a = self.raw[i]
                f = np.abs(np.fft.fft(a, n=Nf))[:F]
                fmin, fmax = float(f.min()), float(f.max())
                out[i, 0] = (f - fmin) / (fmax - fmin + 1e-12)
            self.spectral = torch.from_numpy(out)

    def __len__(self):
        return self.raw.shape[0]

    def __getitem__(self, idx):
        label = self.labels[idx]
        if self.model == 'tae':
            return {
                'temporal input': self.temporal[idx],
                'class_label': torch.tensor(label, dtype=torch.float32),
                'id': torch.tensor(idx),
            }
        return {
            'spectral input': self.spectral[idx],
            'class_label': torch.tensor(label, dtype=torch.float32),
            'id': torch.tensor(idx),
        }


def make_loader(dataset, batch_size, batch_dist, shuffle=True, num_workers=0):
    if batch_dist and batch_dist > 0:
        # 用“窗口级”标签算权重（一个 .npy 内含多条窗口，不能用文件级标签）
        labels = np.asarray(dataset.labels).astype(int)
        n0 = max((labels == 0).sum(), 1)
        n1 = max((labels == 1).sum(), 1)
        av = batch_dist
        w_r = (n0 / n1) * (av / (1 - av))
        cw = np.array([1.0, w_r])
        weights = cw[labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                          drop_last=False, pin_memory=False, num_workers=num_workers)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=False, pin_memory=False, num_workers=num_workers)


# =============================================================================
# 3. 训练 / 特征提取
# =============================================================================
def to_device(sample, device):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}


def train_autoencoder(model, loader, epochs, device, verbose=True):
    model.train()
    n_batches = max(len(loader), 1)
    for ep in range(epochs):
        running = 0.0
        for sample in loader:
            sample = to_device(sample, device)
            loss = model.fit(sample)
            running += loss.item()
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f'    epoch {ep+1}/{epochs}  avg_loss={running/n_batches:.6f}')


def extract_features(model, loader, device):
    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for sample in loader:
            sample = to_device(sample, device)
            _, features, _ = model(sample)
            feats.append(features.detach().cpu().numpy())
            labels.append(sample['class_label'].detach().cpu().numpy())
    return np.vstack(feats), np.concatenate(labels)


# =============================================================================
# 4. 指标计算
# =============================================================================
def compute_metrics(y_true, y_pred):
    from sklearn.metrics import confusion_matrix, classification_report
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    acc = (tp + tn) / (tp + tn + fp + fn)
    precision_av = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_av = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_av = (2 * precision_av * recall_av / (precision_av + recall_av)
             if (precision_av + recall_av) > 0 else 0.0)
    gmean = math.sqrt(recall_av * specificity) if (recall_av * specificity) > 0 else 0.0

    rep = classification_report(y_true, y_pred, labels=[0, 1],
                                output_dict=True, zero_division=0)
    macro = rep['macro avg']
    wavg = rep['weighted avg']

    return {
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
        'Accuracy': acc,
        'Precision_Avalanche': precision_av,
        'Recall_Avalanche': recall_av,
        'Specificity': specificity,
        'F1_Avalanche': f1_av,
        'G_Mean': gmean,
        'Macro_Precision': macro['precision'],
        'Macro_Recall': macro['recall'],
        'Macro_F1': macro['f1-score'],
        'Weighted_Precision': wavg['precision'],
        'Weighted_Recall': wavg['recall'],
        'Weighted_F1': wavg['f1-score'],
    }


# =============================================================================
# 5. 模型结构描述（自动导出，便于对照检查）
# =============================================================================
def describe_model(model_name, params, device, out_dir):
    if model_name == 'tae':
        model = TAE256(hidden_dim=params['hidden_dim'], feature_dim=params['feature_dim'],
                       kernel_size=params['kernel_size'], stride=params['stride'],
                       activation_fct=params['activation_fct'], in_length=256,
                       learning_rate=params['lr'], device=None)
    else:
        model = SAE(feature_dim=params['feature_dim'], layers=params['layers'],
                    hidden_dim=params['hidden_dim'], activation_fct=params['activation_fct'],
                    learning_rate=params['lr'], n_freqs=params['n_freqs'], device=None)

    lines = []
    lines.append(f'模型名称: {model_name.upper()}  (论文 GMD-2025 雪崩检测 / origin 256点样本适配)')
    lines.append('=' * 70)
    lines.append('【编码器 Encoder】')
    for name, module in model.encoder.named_children():
        lines.append(f'  ({name}) {module}')
    lines.append('【解码器 Decoder】')
    for name, module in model.decoder.named_children():
        lines.append(f'  ({name}) {module}')
    lines.append(f'损失函数: {model.criterion}')
    lines.append(f'优化器: Adam, lr={model.optimizer.defaults["lr"]}')
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lines.append(f'可训练参数量: {n_param:,}')
    lines.append('-' * 70)
    lines.append('本次使用的超参数:')
    for k, v in params.items():
        lines.append(f'  {k} = {v}')
    if model_name == 'tae':
        lines.append('  (注: kernel_size/stride 由原版 20/10 改为 7/2，'
                     '原因：原结构在 256 点输入下卷积后长度塌缩为 0，无法前向；'
                     '7/2 使 256->128->64->32 三层卷积可用，且对称转置卷积可'
                     '精确重建 256，不做任何补零)')

    rf, thresholds = get_random_forest(model_name)
    lines.append('-' * 70)
    lines.append('【随机森林分类器 (RandomForestClassifier)】')
    for k, v in rf.get_params().items():
        lines.append(f'  {k} = {v}')
    lines.append(f'  (论文给出的决策阈值 roc={thresholds["roc"]}, pr={thresholds["pr"]}，'
                 f'但本脚本混淆矩阵统一用 predict 默认 0.5 阈值，与作者 feature_classification.py 一致)')

    lines.append('-' * 70)
    lines.append('【关于 drop_last 的修改说明（本项目 fork 改动）】')
    lines.append('  - 原文作者（lib/dataset/dataloader.py）在构造 DataLoader 时使用了 drop_last=True，')
    lines.append('    本意是训练时让每个 batch 保持固定长度：避免末尾不完整的“小批”导致 BatchNorm 运行')
    lines.append('    统计量偏移、反向传播时小批样本梯度权重被放大，以及定长输入对部分 CUDA/分布式 kernel')
    lines.append('    更友好。该约定在原始大规模 seismic_windows 数据集上丢掉的残缺批占比极小，影响可忽略。')
    lines.append('  - 本项目 fork 后 make_loader() 将这一约定沿用到了 train/val/test 全部切分。')
    lines.append('  - 我们将其关闭（drop_last=False）的原因：要保证全部样本都被用上。在本项目 256 点小数据集')
    lines.append('    + 评估集关闭 shuffle 且 avalanche 样本排在 noise 之前的排序下，drop_last 会把末尾残缺批')
    lines.append('    （恰好全是 noise）整批丢弃，导致 test 噪声由 1124 变为 1052、val 噪声由 2644 变为 2604，')
    lines.append('    使评估集噪声偏少、指标失真。关闭后 train/val/test 均使用全部样本（train 关闭亦无影响，')
    lines.append('    因自编码器使用 LayerNorm，不依赖 batch 维度）。')

    text = '\n'.join(lines)
    out_path = Path(out_dir) / f'model_structure_{model_name}.txt'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(f'模型结构说明已写入: {out_path}')
    return out_path


# =============================================================================
# 6. 主流程
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Origin-data avalanche autoencoder training')
    parser.add_argument('--model', type=str, default='tae', choices=['tae', 'sae'])
    parser.add_argument('--data-root', type=str, default='./origin')
    parser.add_argument('--out', type=str, default='./outputs')
    parser.add_argument('--epochs', type=int, default=None, help='覆盖训练轮数')
    parser.add_argument('--batch', type=int, default=None, help='覆盖批大小')
    parser.add_argument('--max-per-class', type=int, default=None, help='调试用：每类最多样本数')
    parser.add_argument('--noise-groups', type=str, default='1,2,3,4', help='训练用 noise 组，逗号分隔')
    parser.add_argument('--cache-dir', type=str, default='./.cache', help='预处理缓存目录')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader 进程数')
    parser.add_argument('--no-cuda', action='store_true', help='强制 CPU')
    args = parser.parse_args()

    device = torch.device('cpu' if (args.no_cuda or not torch.cuda.is_available()) else 'cuda')
    print(f'使用设备: {device}')

    params = (TAE_PARAMS if args.model == 'tae' else SAE_PARAMS).copy()
    if args.epochs is not None:
        params['epochs'] = args.epochs
    if args.batch is not None:
        params['batch'] = args.batch

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    describe_model(args.model, params, device, out_dir)

    noise_groups = [int(x) for x in args.noise_groups.split(',') if x.strip()]
    test_rows, val_rows = [], []

    for ng in noise_groups:
        print(f'\n{"#"*70}\n# 训练 noise group {ng}  ({args.model.upper()})\n{"#"*70}')
        t0 = time.time()

        train_ds = OriginDataset(args.data_root, 'train', noise_group=ng, model=args.model,
                                spec_len=params.get('spectral_length', 200),
                                fft_n=params.get('n_freqs', 200), max_per_class=args.max_per_class,
                                cache_dir=args.cache_dir)
        val_ds = OriginDataset(args.data_root, 'val', model=args.model,
                               spec_len=params.get('spectral_length', 200),
                               fft_n=params.get('n_freqs', 200), max_per_class=args.max_per_class,
                               cache_dir=args.cache_dir)
        test_ds = OriginDataset(args.data_root, 'test', model=args.model,
                                spec_len=params.get('spectral_length', 200),
                                fft_n=params.get('n_freqs', 200), max_per_class=args.max_per_class,
                                cache_dir=args.cache_dir)

        train_loader = make_loader(train_ds, params['batch'], params['batch_dist'],
                                   shuffle=True, num_workers=args.num_workers)
        val_loader = make_loader(val_ds, params['batch'], 0.0, shuffle=False,
                                 num_workers=args.num_workers)
        test_loader = make_loader(test_ds, params['batch'], 0.0, shuffle=False,
                                  num_workers=args.num_workers)

        if args.model == 'tae':
            # 输入即真实 256 点，不做补零；kernel/stride 为适配 256 的 7/2
            model = TAE256(hidden_dim=params['hidden_dim'], feature_dim=params['feature_dim'],
                           kernel_size=params['kernel_size'], stride=params['stride'],
                           activation_fct=params['activation_fct'], in_length=256,
                           learning_rate=params['lr'], device=device)
        else:
            model = SAE(feature_dim=params['feature_dim'], layers=params['layers'],
                        hidden_dim=params['hidden_dim'], activation_fct=params['activation_fct'],
                        learning_rate=params['lr'], n_freqs=params['n_freqs'], device=device)

        print(f'开始训练 ({params["epochs"]} epochs, batch={params["batch"]})...')
        train_autoencoder(model, train_loader, params['epochs'], device)

        train_feat, train_lab = extract_features(model, train_loader, device)
        val_feat, val_lab = extract_features(model, val_loader, device)
        test_feat, test_lab = extract_features(model, test_loader, device)
        print(f'特征维度: train={train_feat.shape}, val={val_feat.shape}, test={test_feat.shape}')

        rf, _ = get_random_forest(args.model)
        rf.fit(train_feat, train_lab.astype(int))

        val_pred = rf.predict(val_feat)
        test_pred = rf.predict(test_feat)

        val_metrics = compute_metrics(val_lab.astype(int), val_pred.astype(int))
        test_metrics = compute_metrics(test_lab.astype(int), test_pred.astype(int))

        model_path = out_dir / f'{args.model}_noise{ng}.pth'
        torch.save({'model_name': args.model, 'noise_group': ng,
                    'params': params, 'state_dict': model.state_dict()}, model_path)
        print(f'模型已保存: {model_path}')

        test_rows.append({'NoiseGroup': ng, 'Model': args.model, **test_metrics})
        val_rows.append({'NoiseGroup': ng, 'Model': args.model, **val_metrics})

        print(f'noise{ng} 测试指标: '
              f'TN={test_metrics["TN"]} FP={test_metrics["FP"]} FN={test_metrics["FN"]} TP={test_metrics["TP"]} '
              f'Acc={test_metrics["Accuracy"]:.4f} F1_av={test_metrics["F1_Avalanche"]:.4f} '
              f'GMean={test_metrics["G_Mean"]:.4f}')
        print(f'  用时 {time.time()-t0:.1f}s')

    cols = ['NoiseGroup', 'Model', 'TN', 'FP', 'FN', 'TP', 'Accuracy',
            'Precision_Avalanche', 'Recall_Avalanche', 'Specificity',
            'F1_Avalanche', 'G_Mean',
            'Macro_Precision', 'Macro_Recall', 'Macro_F1',
            'Weighted_Precision', 'Weighted_Recall', 'Weighted_F1']

    test_df = pd.DataFrame(test_rows)[cols]
    val_df = pd.DataFrame(val_rows)[cols]
    xlsx_path = out_dir / f'{args.model}_test_confusion_matrices.xlsx'
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        test_df.to_excel(writer, sheet_name='Test', index=False)
        val_df.to_excel(writer, sheet_name='Validation', index=False)
    print(f'\n结果已写入 Excel: {xlsx_path}')
    print('\n=== TEST 混淆矩阵与指标 ===')
    print(test_df.to_string(index=False))


if __name__ == '__main__':
    main()
