# cv_benchmark.py  (WORK 草稿本)
# 按"源记录"分组的 5 折交叉验证：三类样本能否分开？靠什么分开？
#
# 两组特征：
#   A) 全部 18 个特征（含绝对幅度）
#   B) 纯形状特征（去掉 rms/peak/crest/stalta_max，只留与幅度无关的谱形与统计量）
# 分组：GroupKFold(groups=file_of)，同一段连续记录不会同时出现在训练集和测试集

import os

DATA_ROOT = os.path.abspath(os.environ.get("AVALANCHE_DATA_ROOT", "research_data"))

import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (confusion_matrix, accuracy_score, f1_score,
                             recall_score, roc_auc_score)

ROOT = os.path.join(DATA_ROOT, 'three_class')
WORK = os.path.join(ROOT, "WORK")

ALL_FEATS = ["rms", "peak", "crest", "kurt", "skew", "zcr", "stalta_max",
             "f_dom", "f_cent", "f_bw", "flatness", "f_roll95",
             "band_0_0.5", "band_0.5_2", "band_2_5", "band_5_10",
             "band_10_20", "band_20_50"]
AMP_FEATS = {"rms", "peak", "crest", "stalta_max"}
SHAPE_FEATS = [f for f in ALL_FEATS if f not in AMP_FEATS]

NAMES = ["Avalanche (precise)", "Avalanche (complement)", "Noise"]

d = np.load(os.path.join(WORK, "features.npz"))
y = d["cls_of"].astype(int)
g = d["file_of"].astype(int)
print("样本", len(y), "类别分布", np.bincount(y))


def run(feats, tag):
    X = np.column_stack([d["feat_" + f] for f in feats]).astype(np.float64)
    gkf = GroupKFold(n_splits=5)
    cm = np.zeros((3, 3), dtype=np.int64)
    proba = np.zeros((len(y), 3))
    t0 = time.time()
    for k, (tr, te) in enumerate(gkf.split(X, y, groups=g)):
        clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
            early_stopping=False, class_weight="balanced",
            random_state=0)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        proba[te] = clf.predict_proba(X[te])
        cm += confusion_matrix(y[te], pred, labels=[0, 1, 2])
        print(f"  [{tag}] fold {k+1}: acc={accuracy_score(y[te], pred):.3f} "
              f"({time.time()-t0:.0f}s)")
    acc = np.trace(cm) / cm.sum()
    rec = np.diag(cm) / cm.sum(axis=1)
    prec = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    f1m = f1_score(y, proba.argmax(1), average="macro")
    auc = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    auc_cls = [roc_auc_score((y == i).astype(int), proba[:, i]) for i in range(3)]
    from sklearn.metrics import balanced_accuracy_score
    bacc = balanced_accuracy_score(y, proba.argmax(1))
    print(f"  [{tag}] acc={acc:.3f} macroF1={f1m:.3f} macroAUC={auc:.3f} "
          f"bacc={bacc:.3f} recall={np.round(rec,3)} AUC_cls={np.round(auc_cls,3)}")
    return dict(cm=cm, acc=acc, rec=rec, prec=prec, f1=f1m, auc=auc,
                auc_cls=np.array(auc_cls), bacc=bacc)


print("\n=== A) 全部特征 ===")
A = run(ALL_FEATS, "all")
print("\n=== B) 纯形状特征（去掉绝对幅度）===")
B = run(SHAPE_FEATS, "shape")

print("\nA 混淆矩阵（行=真实，列=预测）:")
print(A["cm"])
print("\nB 混淆矩阵:")
print(B["cm"])

out = {"names": np.array(NAMES),
       "n_features_all": len(ALL_FEATS), "n_features_shape": len(SHAPE_FEATS)}
for k, v in A.items():
    out[f"A_{k}"] = v
for k, v in B.items():
    out[f"B_{k}"] = v
np.savez(os.path.join(WORK, "cv_results.npz"), **out)

print("\n汇总:")
print(f"{'':<14}{'acc':>7}{'macroF1':>9}{'macroAUC':>10}   per-class recall")
for tag, R in [("all feats", A), ("shape only", B)]:
    print(f"{tag:<14}{R['acc']:>7.3f}{R['f1']:>9.3f}{R['auc']:>10.3f}   {np.round(R['rec'],3)}")
print("\n已保存 WORK/cv_results.npz")
