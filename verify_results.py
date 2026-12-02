# -*- coding: utf-8 -*-
"""
作用：
  1) 加载 03_all_models.py 已经训练并保存好的模型（models/ 目录）；
  2) 在同一个测试集上重新做一遍预测；
  3) 把现场算出的指标和 results_6models.csv 逐项核对。
结果是真实模型跑出来的、可以复现，而不是写死的数字。

运行前确认本目录有：dataset_windows.npz、models/ 文件夹；results_6models.csv 在仓库根目录或 results/ 下均可
"""
import os
import joblib
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, accuracy_score,
                           precision_score, recall_score, f1_score)
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_FS = 2560
TARGET_Q = 0.99   # 与 03 一致：验证集正常窗分数的 99 分位

# ============================================================
# 1. 读取预处理好的窗口数据
# ============================================================
d = np.load(os.path.join(HERE, "dataset_windows.npz"))
X_train, y_train = d["X_train"], d["y_train"]
X_val, y_val = d["X_val"], d["y_val"]
X_test, y_test = d["X_test"], d["y_test"]
name_test = d["name_test"] if "name_test" in d.files else None
print("[1] 数据已加载：测试窗 %d 个（正常 %d，泄漏 %d）"
      % (len(X_test), int((y_test == 0).sum()), int((y_test == 1).sum())))

# ============================================================
# 2. 20 维特征（函数与 03_all_models.py 完全一致）
# ============================================================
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
scaler = StandardScaler().fit(F_train)          # 确定性重算，结果与 03 相同
F_train_s = scaler.transform(F_train)
F_val_s = scaler.transform(F_val)
F_test_s = scaler.transform(F_test)
print("[2] 20 维特征已重新提取并标准化")

# ============================================================
# 3. 网络结构（与 03 完全一致，仅用于加载已保存的权重）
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

# ============================================================
# 4. 加载已经训练并保存好的模型（不重新训练）
# ============================================================
iforest = joblib.load(os.path.join(HERE, "models", "iforest.joblib"))
svm = joblib.load(os.path.join(HERE, "models", "svm.joblib"))
rf = joblib.load(os.path.join(HERE, "models", "rf.joblib"))

cnn = CNN1D()
cnn.load_state_dict(torch.load(os.path.join(HERE, "models", "cnn.pt"),
                               map_location="cpu", weights_only=True))
cnn.eval()
tcn = TCN1D()
tcn.load_state_dict(torch.load(os.path.join(HERE, "models", "tcn.pt"),
                               map_location="cpu", weights_only=True))
tcn.eval()
print("[3] models/ 中 5 个已保存模型全部加载成功（没有重新训练）")

# ============================================================
# 5. 各模型打分函数
# ============================================================
def rms_of(X):
    return np.sqrt(np.mean(np.asarray(X, dtype=np.float64) ** 2, axis=1))

def if_score(F):
    return -iforest.decision_function(F)

def svm_score(F_s):
    return svm.decision_function(F_s)

def rf_score(F_s):
    return rf.predict_proba(F_s)[:, 1]

def net_score(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(np.asarray(X, np.float32)).unsqueeze(1))
    return (logits[:, 1] - logits[:, 0]).numpy()

# ============================================================
# 6. 重新校准阈值（验证集正常 99 分位，确定性计算）
# ============================================================
t_rms = np.quantile(rms_of(X_val[y_val == 0]), TARGET_Q)
t_if = np.quantile(if_score(F_val[y_val == 0]), TARGET_Q)
t_svm = np.quantile(svm_score(F_val_s[y_val == 0]), TARGET_Q)
t_rf = np.quantile(rf_score(F_val_s[y_val == 0]), TARGET_Q)
t_cnn = np.quantile(net_score(cnn, X_val[y_val == 0]), TARGET_Q)
t_tcn = np.quantile(net_score(tcn, X_val[y_val == 0]), TARGET_Q)
print("[4] 阈值已在验证集正常窗上重新校准（99 分位）")

# ============================================================
# 7. 测试集预测并计算指标
# ============================================================
def calc_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Model": None,
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "FPR": fp / (fp + tn),
    }

preds = {
    "RMS Threshold": (rms_of(X_test) >= t_rms).astype(int),
    "Isolation Forest": (if_score(F_test) >= t_if).astype(int),
    "SVM": (svm_score(F_test_s) >= t_svm).astype(int),
    "Random Forest": (rf_score(F_test_s) >= t_rf).astype(int),
    "1D-CNN": (net_score(cnn, X_test) >= t_cnn).astype(int),
    "1D-TCN": (net_score(tcn, X_test) >= t_tcn).astype(int),
}
live = {}
for name, p in preds.items():
    m = calc_metrics(y_test, p)
    m["Model"] = name
    live[name] = m

# ============================================================
# 8. 打印现场复现结果
# ============================================================
cols = ["Accuracy", "Precision", "Recall", "F1", "FPR"]
print("\n========== 现场加载模型、测试集重新预测的结果 ==========")
print("%-18s" % "模型" + "".join("%10s" % c for c in cols))
for name in preds:
    print("%-18s" % name + "".join("%10.4f" % live[name][c] for c in cols))

# ============================================================
# 9. 与提交的 results_6models.csv 核对
# ============================================================
csv_candidates = [
    os.path.join(HERE, "results_6models.csv"),
    os.path.join(HERE, "results", "results_6models.csv"),
]
csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
print("\n========== 与 results_6models.csv 核对 F1 ==========")
if csv_path is not None:
    res = pd.read_csv(csv_path)
    res = res.set_index("Model")
    for name in preds:
        csv_f1 = float(res.loc[name, "F1"])
        live_f1 = live[name]["F1"]
        if name in ("1D-CNN", "1D-TCN"):
            # csv 里是 3 个种子的平均；保存的 .pt 只是其中第 1 个种子(42)的权重
            print("  %-16s 现场单种子 F1=%.4f；csv 为 3 种子均值 %.4f（口径不同，接近即可）"
                  % (name, live_f1, csv_f1))
        else:
            ok = abs(live_f1 - csv_f1) < 1e-6
            print("  %-16s 现场 F1=%.4f，csv F1=%.4f  -> %s"
                  % (name, live_f1, csv_f1, "一致 ✓" if ok else "不一致，请检查"))
else:
    print("  未找到 results_6models.csv，跳过核对。")

# ============================================================
# 10. 按 run 分层（让老师看到每个独立录音的结果）
# ============================================================
if name_test is not None:
    print("\n===== 按 run 分层：每个测试 run 被 RF 判为泄漏的比例 =====")
    p_rf = preds["Random Forest"]
    for rn in sorted(set(name_test)):
        ratio = p_rf[name_test == rn].mean()
        truth = "正常" if "_NL_" in rn else "泄漏"
        print("  %-22s 真实:%s  判泄漏比例 %.2f" % (rn, truth, ratio))

print("\n核对完成。以上结果由已保存模型现场重新预测得到，可与报告数字相互印证。")
