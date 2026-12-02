# -*- coding: utf-8 -*-
"""
  (1) 按工况（拓扑/泄漏类型/流量）分析检测表现；
  (2) 在有意义的 FPR 水平下报告召回（阈值扫描，刻画检测权衡）；
  (3) 按独立 run bootstrap，报告 F1/Recall/FPR 的 95% 不确定性。
不重新训练，加载 models/ 已保存模型；CNN/TCN 为种子 42 的单模型。
"""
import os
import csv
import joblib
import numpy as np
from scipy import stats as sp_stats
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, precision_score
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_FS = 2560
N_BOOT = 500
FPR_LEVELS = [0.01, 0.05, 0.10]

# ---------- 数据 ----------
print("[11] 加载 dataset_windows.npz ...", flush=True)
d = np.load(os.path.join(HERE, "dataset_windows.npz"))
X_train, y_train = d["X_train"], d["y_train"]
X_val, y_val = d["X_val"], d["y_val"]
X_test, y_test, n_test = d["X_test"], d["y_test"], d["name_test"]


def extract_features(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    mean, std = x.mean(), x.std()
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.abs(x).max()
    feats = [
        mean, std, rms, x.min(), x.max(), x.max() - x.min(),
        np.abs(x).mean(), sp_stats.skew(x), sp_stats.kurtosis(x),
        peak / (rms + 1e-12),
        np.percentile(x, 25), np.median(x), np.percentile(x, 75),
        np.sqrt(np.mean(np.diff(x) ** 2)),
    ]
    fft = np.abs(np.fft.rfft(x - mean))
    freqs = np.fft.rfftfreq(n, d=1.0 / NEW_FS)
    power = fft ** 2
    total = power.sum() + 1e-12
    for lo, hi in ((0, 256), (256, 512), (512, 1000), (1000, 1280)):
        m = (freqs >= lo) & (freqs < hi)
        feats.append(power[m].sum() / total)
    feats.append((freqs * power).sum() / total)
    feats.append(freqs[np.argmax(fft)])
    return np.asarray(feats, dtype=np.float64)


F_train = np.array([extract_features(x) for x in X_train])
F_val = np.array([extract_features(x) for x in X_val])
F_test = np.array([extract_features(x) for x in X_test])
sc = StandardScaler().fit(F_train)
F_val_s, F_test_s = sc.transform(F_val), sc.transform(F_test)


class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16),
            nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32),
            nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64),
            nn.ReLU(), nn.MaxPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=2))


class TCN1D(nn.Module):
    def __init__(self, ch=16, k=7, levels=4, drop=0.1):
        super().__init__()
        blocks = []
        in_ch = 1
        for i in range(levels):
            dil = 2 ** i
            blocks.append(nn.ConstantPad1d(((k - 1) * dil, 0), 0.0))
            blocks.append(nn.Conv1d(in_ch, in_ch, k, dilation=dil,
                                    groups=in_ch, bias=False))
            blocks.append(nn.Conv1d(in_ch, ch, 1, bias=False))
            blocks.append(nn.BatchNorm1d(ch))
            blocks.append(nn.ReLU())
            blocks.append(nn.Dropout(drop))
            in_ch = ch
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(ch, 2)

    def forward(self, x):
        return self.head(self.net(x).mean(dim=2))


def net_score(model, X):
    model.eval()
    with torch.no_grad():
        lg = model(torch.tensor(np.asarray(X, np.float32)).unsqueeze(1))
    return (lg[:, 1] - lg[:, 0]).numpy()


# ---------- 加载已保存模型，构造测试集连续分数 ----------
print("[11] 加载 models/ 下已保存模型 ...", flush=True)
iforest = joblib.load(os.path.join(HERE, "models", "iforest.joblib"))
svm = joblib.load(os.path.join(HERE, "models", "svm.joblib"))
rf = joblib.load(os.path.join(HERE, "models", "rf.joblib"))
cnn = CNN1D()
cnn.load_state_dict(torch.load(os.path.join(HERE, "models", "cnn.pt"),
                              weights_only=True))
tcn = TCN1D()
tcn.load_state_dict(torch.load(os.path.join(HERE, "models", "tcn.pt"),
                              weights_only=True))

rms_te = np.sqrt(np.mean(np.asarray(X_test, np.float64) ** 2, axis=1))
rms_va = np.sqrt(np.mean(np.asarray(X_val, np.float64) ** 2, axis=1))
scores = {
    "RMS": rms_te,
    "IF": -iforest.decision_function(F_test),
    "SVM": svm.decision_function(F_test_s),
    "RF": rf.predict_proba(F_test_s)[:, 1],
    "CNN": net_score(cnn, X_test),
    "TCN": net_score(tcn, X_test),
}
val_scores = {
    "RMS": rms_va,
    "IF": -iforest.decision_function(F_val),
    "SVM": svm.decision_function(F_val_s),
    "RF": rf.predict_proba(F_val_s)[:, 1],
    "CNN": net_score(cnn, X_val),
    "TCN": net_score(tcn, X_val),
}

# ---------- (1) 按工况：每个 run 的检出/误报 ----------
def parse(rn):
    p = rn.split("_")
    return p[0], p[1], p[2].replace(" LPS", "")

run_list = sorted(set(n_test))
per_run = {m: {} for m in scores}
for rn in run_list:
    mask = n_test == rn
    for m in scores:
        per_run[m][rn] = float(scores[m][mask].mean())

print("===== 按 run：真实标签 与 各方法判泄漏比例（验证集99分位阈值）=====")
thr_val = {m: np.quantile(val_scores[m][y_val == 0], 0.99) for m in scores}
pred = {m: (scores[m] >= thr_val[m]).astype(int) for m in scores}
print(f"{'run':<22}{'拓扑':>5}{'类型':>6}{'流量':>8}  " +
      "".join(f"{m:>8}" for m in scores))
groups = {"topo": {}, "leak": {}, "flow": {}}
for rn in run_list:
    topo, lt, fl = parse(rn)
    mask = n_test == rn
    rate = {m: float(pred[m][mask].mean()) for m in scores}
    truth = "正常" if lt == "NL" else "泄漏"
    print(f"{rn:<22}{topo:>5}{lt:>6}{fl:>8}  " +
          "".join(f"{rate[m]:>8.2f}" for m in scores))
    if lt != "NL":  # 只对泄漏 run 分组统计检出率
        for key, val in (("topo", topo), ("leak", lt), ("flow", fl)):
            groups[key].setdefault(val, []).append(rate)

print("\n===== 泄漏 run 平均检出率（按工况分组）=====")
condition_rows = []
for key in groups:
    for val, rates in groups[key].items():
        agg = {m: float(np.mean([r[m] for r in rates])) for m in scores}
        condition_rows.append((key, val, len(rates), agg))
        print(f"[{key}={val}] n={len(rates)}  " +
              "  ".join(f"{m}:{agg[m]:.2f}" for m in scores))

# ---------- (2) 固定 FPR 下的召回（测试集正常窗分位，仅用于刻画权衡）----------
print("\n===== 给定 FPR 水平下的召回（阈值扫描；部署阈值仍由验证集决定）=====")
normal_mask = y_test == 0
leak_mask = y_test == 1
print(f"{'方法':<6}" + "".join(("Recall@FPR%d%%" % int(q * 100)).rjust(16)
                                for q in FPR_LEVELS))
recall_rows = []
for m in scores:
    s_norm = scores[m][normal_mask]
    s_leak = scores[m][leak_mask]
    recalls = []
    cells = []
    for q in FPR_LEVELS:
        t = np.quantile(s_norm, 1 - q)
        recalls.append(float((s_leak >= t).mean()))
        cells.append(f"{recalls[-1]:>16.3f}")
    recall_rows.append((m, recalls))
    print(f"{m:<6}" + "".join(cells))

# ---------- (3) 按 run bootstrap 的 95% 不确定性 ----------
run_to_idx = {rn: np.where(n_test == rn)[0] for rn in run_list}
rng = np.random.RandomState(0)

def fpr_of(y, p):
    neg = y == 0
    if neg.sum() == 0:
        return np.nan
    return float(p[neg].mean())

print("\n[11] 运行 500 次按 run bootstrap ...", flush=True)
print("===== 验证集阈值下，按 run bootstrap 的 95% 置信区间 =====")
print(f"{'方法':<6}{'F1[lo,hi]':>20}{'Recall[lo,hi]':>20}{'FPR[lo,hi]':>20}")
boot_summary = {}
for m in scores:
    p = pred[m]
    f1s, rcs, fprs = [], [], []
    for _ in range(N_BOOT):
        chosen = rng.choice(run_list, size=len(run_list), replace=True)
        bi = np.concatenate([run_to_idx[r] for r in chosen])
        f1s.append(f1_score(y_test[bi], p[bi], zero_division=0))
        rcs.append(recall_score(y_test[bi], p[bi], zero_division=0))
        fprs.append(fpr_of(y_test[bi], p[bi]))
    ci = lambda a: (np.nanquantile(a, 0.025), np.nanquantile(a, 0.975))
    f1ci, rcci, fpci = ci(f1s), ci(rcs), ci(fprs)
    boot_summary[m] = (f1ci, rcci, fpci)
    print(f"{m:<6}[{f1ci[0]:.3f},{f1ci[1]:.3f}]".rjust(26) +
          f"[{rcci[0]:.3f},{rcci[1]:.3f}]".rjust(20) +
          f"[{fpci[0]:.3f},{fpci[1]:.3f}]".rjust(20))

print("\n说明：bootstrap 每次按 run 有放回重抽 10 个测试 run，区间反映跨独立录音的不确定性。")

# ---------- 保存结果表（results/ 下三个 CSV）----------
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
methods = list(scores.keys())

with open(os.path.join(HERE, "results", "condition_detection_rate.csv"), "w",
          newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["GroupType", "GroupValue", "n"] + methods)
    for key, val, n, agg in condition_rows:
        w.writerow([key, val, n] + [round(agg[m], 4) for m in methods])

with open(os.path.join(HERE, "results", "recall_at_fpr.csv"), "w",
          newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Model"] + [f"Recall@FPR{int(q*100)}%" for q in FPR_LEVELS])
    for m, recalls in recall_rows:
        w.writerow([m] + [round(x, 4) for x in recalls])

with open(os.path.join(HERE, "results", "bootstrap_ci.csv"), "w",
          newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Model", "F1_lo", "F1_hi", "Recall_lo", "Recall_hi",
                "FPR_lo", "FPR_hi"])
    for m in methods:
        f1ci, rcci, fpci = boot_summary[m]
        w.writerow([m, round(f1ci[0], 4), round(f1ci[1], 4),
                    round(rcci[0], 4), round(rcci[1], 4),
                    round(fpci[0], 4), round(fpci[1], 4)])
print("[结果表] 已保存 results/condition_detection_rate.csv, "
      "recall_at_fpr.csv, bootstrap_ci.csv")
