# -*- coding: utf-8 -*-
"""
6 个独立方法的公平对比（统一框架）
------------------------------------------------------------
6 个方法（从简单到复杂）：
  1) RMS 阈值        —— 规则基线，无训练
  2) Isolation Forest —— 无监督，只用正常训练窗
  3) SVM(RBF)         —— 传统监督（20 维特征）
  4) Random Forest    —— 传统监督集成（20 维特征）
  5) 1D-CNN           —— 深度学习基线（原始波形，3 个种子）
  6) 1D-TCN           —— 轻量级新方法（深度可分离+因果膨胀卷积，3 个种子）
公平性保证：
  - 所有方法的阈值都在"留出验证集正常窗分数的 99 分位"上校准，目标误报约 1%
    （用 held-out 正常验证录音）；
  - 传统方法用相同的 20 维特征，深度学习用相同的原始波形/训练设置；
  - 统一评估 Accuracy/Precision/Recall/F1/FPR、误报、延迟、推理时间、模型大小。
"""

import os
import time
import copy
import joblib
import numpy as np
from scipy import stats as sp_stats
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_FS = 2560
SEEDS = (42, 123, 2024)
TARGET_Q = 0.99       # 阈值取正常分数 99 分位 -> 目标误报约 1%

# ============================================================
# 1. 读取 训练/验证/测试 窗口
# ============================================================
d = np.load(os.path.join(HERE, "dataset_windows.npz"))
X_train, y_train = d["X_train"], d["y_train"]
X_val, y_val = d["X_val"], d["y_val"]
X_test, y_test = d["X_test"], d["y_test"]
name_test = d["name_test"] if "name_test" in d.files else None
print(f"[数据] 训练 {len(X_train)}，验证 {len(X_val)}，测试 {len(X_test)}")
print(f"       测试集正常 {int((y_test==0).sum())}，泄漏 {int((y_test==1).sum())}")

# ============================================================
# 2. 20 个时频域特征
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

print("[特征] 提取 20 维特征 ...")
F_train = np.array([extract_features(x) for x in X_train])
F_val = np.array([extract_features(x) for x in X_val])
F_test = np.array([extract_features(x) for x in X_test])
fscaler = StandardScaler().fit(F_train)
F_train_s = fscaler.transform(F_train)
F_val_s = fscaler.transform(F_val)
F_test_s = fscaler.transform(F_test)

# ============================================================
# 3. 方法 1：RMS 阈值（规则基线，无训练）
# ============================================================
def rms_of(X):
    return np.sqrt(np.mean(np.asarray(X, dtype=np.float64) ** 2, axis=1))
rms_tr, rms_va, rms_te = rms_of(X_train), rms_of(X_val), rms_of(X_test)

# ============================================================
# 4. 方法 2：Isolation Forest（无监督，只用正常训练窗，未标准化特征）
# ============================================================
iforest = IsolationForest(n_estimators=100, contamination="auto",
                          random_state=42, n_jobs=1)
iforest.fit(F_train[y_train == 0])
def if_score(F):
    return -iforest.decision_function(F)

# ============================================================
# 5. 方法 3：SVM（RBF）
# ============================================================
svm = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42)
svm.fit(F_train_s, y_train)
def svm_score(F_s):
    return svm.decision_function(F_s)

# ============================================================
# 6. 方法 4：Random Forest（集成）
# ============================================================
rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                            random_state=42, n_jobs=1)
rf.fit(F_train_s, y_train)
def rf_score(F_s):
    return rf.predict_proba(F_s)[:, 1]

# ============================================================
# 7. 方法 5：1D-CNN（3 卷积 + 2 全连接）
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

# ============================================================
# 8. 方法 6：轻量级 1D-TCN（深度可分离 + 因果膨胀卷积）
# ============================================================
class TCN1D(nn.Module):
    """每个块：因果左填充 -> 深度可分离卷积(depthwise) -> 逐点卷积(1x1)。"""
    def __init__(self, ch=16, k=7, levels=4, drop=0.1):
        super().__init__()
        blocks = []
        in_ch = 1
        for i in range(levels):
            dil = 2 ** i                    # 膨胀 1,2,4,8
            blocks.append(nn.ConstantPad1d(((k - 1) * dil, 0), 0.0))  # 只看过去
            blocks.append(nn.Conv1d(in_ch, in_ch, k, dilation=dil,
                                    groups=in_ch, bias=False))         # depthwise
            blocks.append(nn.Conv1d(in_ch, ch, 1, bias=False))        # pointwise
            blocks.append(nn.BatchNorm1d(ch))
            blocks.append(nn.ReLU())
            blocks.append(nn.Dropout(drop))
            in_ch = ch
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(ch, 2)

    def forward(self, x):
        return self.head(self.net(x).mean(dim=2))

# ============================================================
# 9. 深度学习统一训练（3 个种子，验证集早停）
# ============================================================
def train_net(make_model, seed, epochs=60, bs=32, lr=1e-3, patience=15):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model()
    counts = np.bincount(y_train)
    w = counts.sum() / (2 * counts)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(TensorDataset(torch.tensor(X_train).unsqueeze(1),
                                  torch.tensor(y_train)),
                    batch_size=bs, shuffle=True)
    Xv = torch.tensor(X_val).unsqueeze(1)
    yv = torch.tensor(y_val)
    best_v, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad(); loss = crit(model(xb), yb)
            loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = crit(model(Xv), yv).item()
        if vloss < best_v - 1e-4:
            best_v, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    return model

def net_score(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(np.asarray(X, np.float32)).unsqueeze(1))
    return (logits[:, 1] - logits[:, 0]).numpy()

print(f"[DL] 训练 1D-CNN / 1D-TCN，各 {len(SEEDS)} 个种子 ...")
cnn_models = [train_net(CNN1D, s) for s in SEEDS]
tcn_models = [train_net(TCN1D, s) for s in SEEDS]

# ============================================================
# 10. 阈值校准：所有方法 = 留出【验证集正常窗】分数的 99 分位
#     （老师要求②：不能用训练集百分位，要用 held-out 正常验证录音）
# ============================================================
t_rms = np.quantile(rms_va[y_val == 0], TARGET_Q)
t_if = np.quantile(if_score(F_val[y_val == 0]), TARGET_Q)
t_svm = np.quantile(svm_score(F_val_s[y_val == 0]), TARGET_Q)
t_rf = np.quantile(rf_score(F_val_s[y_val == 0]), TARGET_Q)
t_cnn = [np.quantile(net_score(m, X_val[y_val == 0]), TARGET_Q)
         for m in cnn_models]
t_tcn = [np.quantile(net_score(m, X_val[y_val == 0]), TARGET_Q)
         for m in tcn_models]
print(f"[阈值-验证集正常99分位] RMS={t_rms:.4f} IF={t_if:.4f} SVM={t_svm:.4f} "
      f"RF={t_rf:.4f}")
print(f"             CNN={[round(float(x),4) for x in t_cnn]}")
print(f"             TCN={[round(float(x),4) for x in t_tcn]}")

# ============================================================
# 11. 评估函数
# ============================================================
def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "FPR": fp / (fp + tn),
            "FA36": pred[y == 0].mean() * 36,
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}

p_rms = (rms_te >= t_rms).astype(int)
p_if = (if_score(F_test) >= t_if).astype(int)
p_svm = (svm_score(F_test_s) >= t_svm).astype(int)
p_rf = (rf_score(F_test_s) >= t_rf).astype(int)
p_cnn = [(net_score(m, X_test) >= t).astype(int)
         for m, t in zip(cnn_models, t_cnn)]
p_tcn = [(net_score(m, X_test) >= t).astype(int)
         for m, t in zip(tcn_models, t_tcn)]

m_rms = metrics(y_test, p_rms)
m_if = metrics(y_test, p_if)
m_svm = metrics(y_test, p_svm)
m_rf = metrics(y_test, p_rf)
m_cnn = [metrics(y_test, p) for p in p_cnn]
m_tcn = [metrics(y_test, p) for p in p_tcn]

def agg(ms, k):
    return float(np.mean([m[k] for m in ms]))
def agg_std(ms, k):
    return float(np.std([m[k] for m in ms]))

# ============================================================
# 12. 主结果表（6 个方法）
# ============================================================
keys = ["Accuracy", "Precision", "Recall", "F1", "FPR"]
print("\n========== 6 个独立方法主结果（验证集正常99分位阈值，目标误报约 1%）==========")
print(f"{'模型':<18}" + "".join(f"{k:>10}" for k in keys) + f"{'误报/36s':>10}")
def line(name, m):
    print(f"{name:<18}" + "".join(f"{m[k]:>10.4f}" for k in keys)
          + f"{m['FA36']:>10.2f}")
line("RMS Threshold", m_rms)
line("Isolation Forest", m_if)
line("SVM", m_svm)
line("Random Forest", m_rf)
print(f"{'1D-CNN(均值)':<18}" + "".join(f"{agg(m_cnn,k):>10.4f}" for k in keys)
      + f"{agg(m_cnn,'FA36'):>10.2f}")
print(f"{'1D-TCN(均值)':<18}" + "".join(f"{agg(m_tcn,k):>10.4f}" for k in keys)
      + f"{agg(m_tcn,'FA36'):>10.2f}")
print("\n深度学习 3 个种子的 F1 标准差：  CNN %.4f   TCN %.4f"
      % (agg_std(m_cnn, "F1"), agg_std(m_tcn, "F1")))

print("\n混淆矩阵 (TN,FP,FN,TP)：")
for name, m in (("RMS", m_rms), ("IF", m_if), ("SVM", m_svm), ("RF", m_rf)):
    print(f"  {name:<4} ({m['TN']},{m['FP']},{m['FN']},{m['TP']})")
print(f"  CNN  ({m_cnn[0]['TN']},{m_cnn[0]['FP']},{m_cnn[0]['FN']},{m_cnn[0]['TP']})")
print(f"  TCN  ({m_tcn[0]['TN']},{m_tcn[0]['FP']},{m_tcn[0]['FN']},{m_tcn[0]['TP']})")

# 按 run 分层：每个 run（66窗）在各方法下被判为泄漏的比例
#   正常 run -> 该值=误报率；泄漏 run -> 该值=检出率
if name_test is not None:
    def run_breakdown(pred):
        o = {}
        for rn in sorted(set(name_test)):
            o[rn] = float(pred[name_test == rn].mean())
        return o
    bd = {
        "RMS": run_breakdown(p_rms), "IF": run_breakdown(p_if),
        "SVM": run_breakdown(p_svm), "RF": run_breakdown(p_rf),
        "CNN": run_breakdown(p_cnn[0]), "TCN": run_breakdown(p_tcn[0]),
    }
    run_order = sorted(set(name_test))
    print("\n===== 按 run 分层：每个 run 被判为泄漏的比例（正常run=误报率，泄漏run=检出率）=====")
    print(f"{'run':<22}{'真实':>5}" + "".join(f"{k:>8}" for k in bd))
    for rn in run_order:
        truth = "正常" if "_NL_" in rn else "泄漏"
        print(f"{rn:<22}{truth:>5}" + "".join(f"{bd[k][rn]:>8.2f}" for k in bd))
    print("说明：观察正常 run（尤其 Transient）在各方法下的误报，以及泄漏 run 在不同流量下的检出。")

# ============================================================
# 13. 检测延迟（秒）与检出率
# ============================================================
def delay(pred_fn, n_pairs=20, half=18):
    rng = np.random.default_rng(0)
    normal, leak = X_test[y_test == 0], X_test[y_test == 1]
    out = []
    for _ in range(n_pairs):
        a = normal[rng.integers(0, len(normal), half)]
        b = leak[rng.integers(0, len(leak), half)]
        p = pred_fn(np.vstack([a, b]))
        alarm = np.where(p[half:] == 1)[0]
        out.append(alarm[0] + 1 if len(alarm) else None)
    hit = [x for x in out if x is not None]
    return (np.mean(hit) if hit else np.nan), len(hit) / len(out)

pred_rms = lambda X: (rms_of(X) >= t_rms).astype(int)
pred_if = lambda X: (if_score(np.array([extract_features(x) for x in X])) >= t_if).astype(int)
pred_svm = lambda X: (svm_score(fscaler.transform(
    np.array([extract_features(x) for x in X]))) >= t_svm).astype(int)
pred_rf = lambda X: (rf_score(fscaler.transform(
    np.array([extract_features(x) for x in X]))) >= t_rf).astype(int)

dl_rms = delay(pred_rms); dl_if = delay(pred_if)
dl_svm = delay(pred_svm); dl_rf = delay(pred_rf)
dl_cnn_all = [delay(lambda X, m=m, t=t: (net_score(m, X) >= t).astype(int))
              for m, t in zip(cnn_models, t_cnn)]
dl_tcn_all = [delay(lambda X, m=m, t=t: (net_score(m, X) >= t).astype(int))
              for m, t in zip(tcn_models, t_tcn)]
print("\n================ 检测延迟（秒）/ 检出率 ================")
for name, d_ in (("RMS", dl_rms), ("IF", dl_if), ("SVM", dl_svm), ("RF", dl_rf)):
    print(f"  {name:<4} {d_[0]:.2f} s  {d_[1]:.0%}")
print(f"  CNN  {np.nanmean([x[0] for x in dl_cnn_all]):.2f} s  "
      f"{np.mean([x[1] for x in dl_cnn_all]):.0%}")
print(f"  TCN  {np.nanmean([x[0] for x in dl_tcn_all]):.2f} s  "
      f"{np.mean([x[1] for x in dl_tcn_all]):.0%}")

# ============================================================
# 14. 单样本推理时间（batch=1，传统方法含特征提取，毫秒）
# ============================================================
N = 200
def time_fn(fn):
    fn(X_test[0]); fn(X_test[1])
    t0 = time.perf_counter()
    for i in range(N):
        fn(X_test[i % len(X_test)])
    return (time.perf_counter() - t0) / N * 1000
def time_net(m):
    m.eval()
    x = torch.tensor(X_test[0], dtype=torch.float32).view(1, 1, -1)
    with torch.no_grad(): m(x)
    t0 = time.perf_counter()
    for i in range(N):
        xi = torch.tensor(X_test[i % len(X_test)], dtype=torch.float32).view(1, 1, -1)
        with torch.no_grad(): m(xi)
    return (time.perf_counter() - t0) / N * 1000

timing = {
    "RMS": time_fn(lambda w: rms_of(w.reshape(1, -1))),
    "IF": time_fn(lambda w: if_score(extract_features(w).reshape(1, -1))),
    "SVM": time_fn(lambda w: svm_score(fscaler.transform(
        extract_features(w).reshape(1, -1)))),
    "RF": time_fn(lambda w: rf_score(fscaler.transform(
        extract_features(w).reshape(1, -1)))),
    "CNN": np.mean([time_net(m) for m in cnn_models]),
    "TCN": np.mean([time_net(m) for m in tcn_models]),
}

# ============================================================
# 15. 模型大小与参数量
# ============================================================
os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
p_if = os.path.join(HERE, "models", "iforest.joblib")
p_svm = os.path.join(HERE, "models", "svm.joblib")
p_rf = os.path.join(HERE, "models", "rf.joblib")
p_cnn = os.path.join(HERE, "models", "cnn.pt")
p_tcn = os.path.join(HERE, "models", "tcn.pt")
joblib.dump(iforest, p_if); joblib.dump(svm, p_svm); joblib.dump(rf, p_rf)
torch.save(cnn_models[0].state_dict(), p_cnn)
torch.save(tcn_models[0].state_dict(), p_tcn)
size = {
    "RMS": 0.0,
    "IF": os.path.getsize(p_if) / 1024,
    "SVM": os.path.getsize(p_svm) / 1024,
    "RF": os.path.getsize(p_rf) / 1024,
    "CNN": os.path.getsize(p_cnn) / 1024,
    "TCN": os.path.getsize(p_tcn) / 1024,
}
nparam = {
    "CNN": sum(p.numel() for p in cnn_models[0].parameters()),
    "TCN": sum(p.numel() for p in tcn_models[0].parameters()),
}

print("\n========== 轻量化：推理时间（毫秒）/ 模型大小（KB）/ 参数量 ==========")
print(f"{'模型':<8}{'推理ms':>10}{'大小KB':>10}{'参数量':>10}")
for k in ("RMS", "IF", "SVM", "RF", "CNN", "TCN"):
    np_ = nparam.get(k, "-")
    np_s = f"{np_:>10}" if np_ != "-" else f"{'-':>10}"
    print(f"{k:<8}{timing[k]:>10.3f}{size[k]:>10.1f}{np_s}")

# ============================================================
# 16. 汇总保存
# ============================================================
import pandas as pd
rows_out = []
def pack(name, m, dl_, k):
    rows_out.append({
        "Model": name,
        "Accuracy": m["Accuracy"], "Precision": m["Precision"],
        "Recall": m["Recall"], "F1": m["F1"], "FPR": m["FPR"],
        "FalseAlarms_per36s": m["FA36"],
        "DetectionDelay_s": dl_[0], "DetectionRate": dl_[1],
        "Inference_ms": timing[k], "ModelSize_KB": size[k]})
pack("RMS Threshold", m_rms, dl_rms, "RMS")
pack("Isolation Forest", m_if, dl_if, "IF")
pack("SVM", m_svm, dl_svm, "SVM")
pack("Random Forest", m_rf, dl_rf, "RF")
rows_out.append({
    "Model": "1D-CNN",
    "Accuracy": agg(m_cnn, "Accuracy"), "Precision": agg(m_cnn, "Precision"),
    "Recall": agg(m_cnn, "Recall"), "F1": agg(m_cnn, "F1"),
    "FPR": agg(m_cnn, "FPR"), "FalseAlarms_per36s": agg(m_cnn, "FA36"),
    "DetectionDelay_s": np.nanmean([x[0] for x in dl_cnn_all]),
    "DetectionRate": np.mean([x[1] for x in dl_cnn_all]),
    "Inference_ms": timing["CNN"], "ModelSize_KB": size["CNN"]})
rows_out.append({
    "Model": "1D-TCN",
    "Accuracy": agg(m_tcn, "Accuracy"), "Precision": agg(m_tcn, "Precision"),
    "Recall": agg(m_tcn, "Recall"), "F1": agg(m_tcn, "F1"),
    "FPR": agg(m_tcn, "FPR"), "FalseAlarms_per36s": agg(m_tcn, "FA36"),
    "DetectionDelay_s": np.nanmean([x[0] for x in dl_tcn_all]),
    "DetectionRate": np.mean([x[1] for x in dl_tcn_all]),
    "Inference_ms": timing["TCN"], "ModelSize_KB": size["TCN"]})

summary = pd.DataFrame(rows_out)
out_csv = os.path.join(HERE, "results_6models.csv")
summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
print(f"\n[保存] 6 方法结果已写入 {out_csv}，模型在 models/。全部完成！")
