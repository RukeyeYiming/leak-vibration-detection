# -*- coding: utf-8 -*-
"""
两个组合模型
  1) IF+SVM：孤立森林为每个窗口算"异常分数"，作为额外特征拼到 SVM（20维 -> 21维）；
  2) IF+CNN：CNN 提取波形 embedding，把异常分数（标量）拼到 embedding 后再分类；
  3) 公平对比：单独 SVM vs IF+SVM，单独 CNN vs IF+CNN（超参/训练尽量一致）；
  4) 阈值统一 = 验证集正常 99 分位（与 03 一致）。
"""
import os
import csv
import copy
import numpy as np
from scipy import stats as sp_stats
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, \
    recall_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_FS = 2560
TARGET_Q = 0.99
SEED = 42

# ---------- 数据 ----------
print("[09] 加载 dataset_windows.npz ...", flush=True)
d = np.load(os.path.join(HERE, "dataset_windows.npz"))
X_train, y_train = d["X_train"], d["y_train"]
X_val, y_val = d["X_val"], d["y_val"]
X_test, y_test = d["X_test"], d["y_test"]

# ---------- 20 维特征（与 03 一致）----------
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

print("[09] 提取 20 维特征 ...", flush=True)
F_train = np.array([extract_features(x) for x in X_train])
F_val = np.array([extract_features(x) for x in X_val])
F_test = np.array([extract_features(x) for x in X_test])
fsc = StandardScaler().fit(F_train)
F_train_s, F_val_s, F_test_s = fsc.transform(F_train), fsc.transform(F_val), fsc.transform(F_test)

# ---------- 孤立森林（无监督，只用正常训练窗）----------
iforest = IsolationForest(n_estimators=100, contamination="auto",
                          random_state=42, n_jobs=1)
iforest.fit(F_train[y_train == 0])
def if_score(F):
    return -iforest.decision_function(F)
s_train, s_val, s_test = if_score(F_train), if_score(F_val), if_score(F_test)
# 异常分数标准化（训练集统计量）
smu, ssd = s_train.mean(), s_train.std()
z_train = (s_train - smu) / ssd
z_val = (s_val - smu) / ssd
z_test = (s_test - smu) / ssd

# ============================================================
# 组合一：IF + SVM
# ============================================================
H_train = np.hstack([F_train_s, z_train.reshape(-1, 1)])
H_val = np.hstack([F_val_s, z_val.reshape(-1, 1)])
H_test = np.hstack([F_test_s, z_test.reshape(-1, 1)])

svm_base = SVC(kernel="rbf", C=1.0, class_weight="balanced",
               random_state=SEED).fit(F_train_s, y_train)
svm_hyb = SVC(kernel="rbf", C=1.0, class_weight="balanced",
              random_state=SEED).fit(H_train, y_train)

# ============================================================
# 组合二：IF + CNN
# ============================================================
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

class HybridCNN(nn.Module):
    """与 CNN 相同的波形特征，只是 head 多吃一个异常分数。"""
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
            nn.Linear(64 + 1, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2))

    def forward(self, x, z):
        emb = self.features(x).mean(dim=2)
        return self.head(torch.cat([emb, z.unsqueeze(1)], dim=1))

def train_cnn(hybrid, seed):
    torch.manual_seed(seed)
    model = HybridCNN() if hybrid else CNN1D()
    counts = np.bincount(y_train)
    w = counts.sum() / (2 * counts)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
    if hybrid:
        ds = TensorDataset(torch.tensor(X_train).unsqueeze(1),
                           torch.tensor(z_train, dtype=torch.float32),
                           torch.tensor(y_train))
        dl = DataLoader(ds, batch_size=32, shuffle=True)
    else:
        ds = TensorDataset(torch.tensor(X_train).unsqueeze(1),
                           torch.tensor(y_train))
        dl = DataLoader(ds, batch_size=32, shuffle=True)
    Xv = torch.tensor(X_val).unsqueeze(1)
    yv = torch.tensor(y_val)
    best_v, best_state, bad = np.inf, None, 0
    for _ in range(60):
        model.train()
        for batch in dl:
            xb = batch[0]; yb = batch[-1]
            opt.zero_grad()
            if hybrid:
                loss = crit(model(xb, batch[1]), yb)
            else:
                loss = crit(model(xb), yb)
            loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            if hybrid:
                vloss = crit(model(Xv, torch.tensor(z_val, dtype=torch.float32)), yv).item()
            else:
                vloss = crit(model(Xv), yv).item()
        if vloss < best_v - 1e-4:
            best_v, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad >= 15:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model

print("[09] 训练基线 CNN（CPU 较慢）...", flush=True)
cnn_base = train_cnn(False, SEED)
print("[09] 训练 IF+CNN ...", flush=True)
cnn_hyb = train_cnn(True, SEED)

# ---------- 分数与阈值（验证集正常99分位）----------
def svm_sc(model, F):
    return model.decision_function(F)
def cnn_sc(model, X, z=None):
    with torch.no_grad():
        Xt = torch.tensor(np.asarray(X, np.float32)).unsqueeze(1)
        if z is None:
            logits = model(Xt)
        else:
            logits = model(Xt, torch.tensor(z, dtype=torch.float32))
    return (logits[:, 1] - logits[:, 0]).numpy()

t_svm_b = np.quantile(svm_sc(svm_base, F_val_s[y_val == 0]), TARGET_Q)
t_svm_h = np.quantile(svm_sc(svm_hyb, H_val[y_val == 0]), TARGET_Q)
t_cnn_b = np.quantile(cnn_sc(cnn_base, X_val[y_val == 0]), TARGET_Q)
t_cnn_h = np.quantile(cnn_sc(cnn_hyb, X_val[y_val == 0], z_val[y_val == 0]), TARGET_Q)

# ---------- 评估 ----------
def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Acc": accuracy_score(y, pred),
            "Prec": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "FPR": fp / (fp + tn), "FA36": pred[y == 0].mean() * 36}

preds = {
    "SVM": (svm_sc(svm_base, F_test_s) >= t_svm_b).astype(int),
    "IF+SVM": (svm_sc(svm_hyb, H_test) >= t_svm_h).astype(int),
    "CNN": (cnn_sc(cnn_base, X_test) >= t_cnn_b).astype(int),
    "IF+CNN": (cnn_sc(cnn_hyb, X_test, z_test) >= t_cnn_h).astype(int),
}
ms = {k: metrics(y_test, p) for k, p in preds.items()}

keys = ["Acc", "Prec", "Recall", "F1", "FPR"]
print("\n========== 组合模型对比（验证集正常99分位阈值）==========")
print(f"{'模型':<10}" + "".join(f"{k:>10}" for k in keys) + f"{'误报/36s':>10}")
for k in ("SVM", "IF+SVM", "CNN", "IF+CNN"):
    m = ms[k]
    print(f"{k:<10}" + "".join(f"{m[c]:>10.4f}" for c in keys)
          + f"{m['FA36']:>10.2f}")

# ---------- 保存结果表（results/hybrid_models.csv）----------
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
deltas = {"SVM": "", "IF+SVM": ms["IF+SVM"]["F1"] - ms["SVM"]["F1"],
          "CNN": "", "IF+CNN": ms["IF+CNN"]["F1"] - ms["CNN"]["F1"]}
with open(os.path.join(HERE, "results", "hybrid_models.csv"), "w",
          newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Model", "Acc", "Prec", "Recall", "F1", "FPR",
                "FA36_per36s", "F1_delta_vs_baseline"])
    for k in ("SVM", "IF+SVM", "CNN", "IF+CNN"):
        m = ms[k]
        w.writerow([k, round(m["Acc"], 4), round(m["Prec"], 4),
                    round(m["Recall"], 4), round(m["F1"], 4), round(m["FPR"], 4),
                    round(m["FA36"], 3),
                    round(deltas[k], 4) if deltas[k] != "" else ""])
print("[结果表] 已保存 results/hybrid_models.csv")

print("\n组合带来的 F1 变化：")
print(f"  IF+SVM - SVM = {ms['IF+SVM']['F1']-ms['SVM']['F1']:+.4f}")
print(f"  IF+CNN - CNN = {ms['IF+CNN']['F1']-ms['CNN']['F1']:+.4f}")
print("\n输出完成！")
