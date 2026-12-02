# -*- coding: utf-8 -*-
"""
标签预算实验（标签按独立 run 分配；bootstrap 按 run 而非相关窗口）。
  1) 训练集 20 个 run，模拟只有 10% / 25% / 50% / 100% 的 run 有标签
     （按 run 分层选，正常/泄漏都覆盖；A1/A2 同 run 一起有/无标签）；
  2) 每个预算下训练 SVM / RF / 1D-CNN / 1D-TCN，在固定 test 上评估 F1、FPR；
  3) 标签选择用多个种子（选哪些 run 有标签是随机的）；
  4) bootstrap 按 run 重采样 test（10 个 run），给 F1 的 95% 置信区间。
"""
import os
import csv
import numpy as np
from scipy import stats as sp_stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, fbeta_score
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_FS = 2560
BUDGETS = [0.10, 0.25, 0.50, 1.00]
LB_SEEDS = (1, 2, 3)          # 标签选择的随机种子
N_BOOT = 200
DL_EPOCHS = 60
DL_PATIENCE = 15

# ---------- 数据 ----------
print("[08] 加载 dataset_windows.npz ...", flush=True)
d = np.load(os.path.join(HERE, "dataset_windows.npz"))
X_train, y_train, n_train = d["X_train"], d["y_train"], d["name_train"]
X_val, y_val = d["X_val"], d["y_val"]
X_test, y_test, n_test = d["X_test"], d["y_test"], d["name_test"]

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

print("[08] 提取 20 维特征 ...", flush=True)
F_train = np.array([extract_features(x) for x in X_train])
F_val = np.array([extract_features(x) for x in X_val])
F_test = np.array([extract_features(x) for x in X_test])

# ---------- 模型结构（与 03 一致）----------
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

# ---------- 按 run 组织训练集 ----------
train_run_names = sorted(set(n_train))
run_idx = {rn: np.where(n_train == rn)[0] for rn in train_run_names}
normal_runs = [rn for rn in train_run_names if "_NL_" in rn]
leak_runs = [rn for rn in train_run_names if "_NL_" not in rn]

def choose_labeled(budget, seed):
    rng = np.random.RandomState(seed)
    total = int(round(budget * len(train_run_names)))
    # 至少 1 正常、1 泄漏；其余按 1:4 大致分配
    n_n = max(1, int(round(budget * len(normal_runs))))
    n_l = total - n_n
    n_n = min(n_n, len(normal_runs))
    n_l = min(n_l, len(leak_runs))
    cn = rng.choice(len(normal_runs), size=n_n, replace=False)
    cl = rng.choice(len(leak_runs), size=n_l, replace=False)
    chosen = [normal_runs[i] for i in cn] + [leak_runs[i] for i in cl]
    idx = np.concatenate([run_idx[rn] for rn in chosen])
    return chosen, idx

def train_dl(kind, idx, seed):
    import copy
    torch.manual_seed(seed)
    model = CNN1D() if kind == "CNN" else TCN1D()
    Xl = X_train[idx]; yl = y_train[idx]
    counts = np.bincount(yl, minlength=2)
    w = counts.sum() / (2 * np.maximum(counts, 1))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=DL_EPOCHS)
    ds = TensorDataset(torch.tensor(Xl).unsqueeze(1), torch.tensor(yl))
    dl = DataLoader(ds, batch_size=32, shuffle=True)
    Xv = torch.tensor(X_val).unsqueeze(1)
    yv = torch.tensor(y_val)
    best_v, best_state, bad = np.inf, None, 0
    for _ in range(DL_EPOCHS):
        model.train()
        for xb, yb in dl:
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = crit(model(Xv), yv).item()
        if vloss < best_v - 1e-4:
            best_v, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad >= DL_PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model

def dl_pred(model, X):
    with torch.no_grad():
        logits = model(torch.tensor(np.asarray(X, np.float32)).unsqueeze(1))
    return (logits[:, 1] - logits[:, 0]).numpy()

def run_once(idx, seed):
    # 特征方法（在有标签窗上拟合 scaler）
    sc = StandardScaler().fit(F_train[idx])
    svm = SVC(kernel="rbf", C=1.0, class_weight="balanced",
              random_state=seed).fit(sc.transform(F_train[idx]), y_train[idx])
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                random_state=seed, n_jobs=1).fit(
        sc.transform(F_train[idx]), y_train[idx])
    # 与 03 一致：SVM/RF 也用验证集正常窗分数的 99 分位阈值（不再用 .predict() 默认阈值）
    Fv_s, Ft_s = sc.transform(F_val), sc.transform(F_test)
    t_svm = np.quantile(svm.decision_function(Fv_s[y_val == 0]), 0.99)
    t_rf = np.quantile(rf.predict_proba(Fv_s)[:, 1][y_val == 0], 0.99)
    p_svm = (svm.decision_function(Ft_s) >= t_svm).astype(int)
    p_rf = (rf.predict_proba(Ft_s)[:, 1] >= t_rf).astype(int)
    # 深度学习（阈值用验证集正常99分位，与03一致）
    cnn = train_dl("CNN", idx, seed)
    tcn = train_dl("TCN", idx, seed)
    def dl_predict(model, Xv):
        thr = np.quantile(dl_pred(model, Xv[y_val == 0]), 0.99)
        return (dl_pred(model, X_test) >= thr).astype(int)
    p_cnn = dl_predict(cnn, X_val)
    p_tcn = dl_predict(tcn, X_val)
    return {"SVM": p_svm, "RF": p_rf, "CNN": p_cnn, "TCN": p_tcn}

# ---------- bootstrap 按 run ----------
def bootstrap_f1(pred):
    run_list = sorted(set(n_test))
    run_to_idx = {rn: np.where(n_test == rn)[0] for rn in run_list}
    rng = np.random.RandomState(0)
    vals = []
    for _ in range(N_BOOT):
        chosen = rng.choice(run_list, size=len(run_list), replace=True)
        bi = np.concatenate([run_to_idx[r] for r in chosen])
        vals.append(f1_score(y_test[bi], pred[bi], zero_division=0))
    return np.quantile(vals, [0.025, 0.5, 0.975])

# ---------- 跑全部预算 ----------
print("[08] 开始标签预算实验（CPU 训练较慢，每个预算×种子都会打印进度）...", flush=True)
results = {}     # (model, budget) -> list of F1
for b in BUDGETS:
    for seed in LB_SEEDS:
        print(f"  -> 预算 {int(b*100)}% / 标签种子 {seed}", flush=True)
        chosen, idx = choose_labeled(b, seed)
        preds = run_once(idx, seed)
        for m, p in preds.items():
            results.setdefault((m, b), []).append(
                f1_score(y_test, p, zero_division=0))
    print(f"[预算 {int(b*100):>3}%] 有标签 run {len(chosen)}："
          f"{len([c for c in chosen if '_NL_' in c])}正常/"
          f"{len([c for c in chosen if '_NL_' not in c])}泄漏")

print("\n===== 标签预算：F1（3 个标签种子的均值 ± 标准差）=====")
print(f"{'模型':<6}" + "".join(f"{int(b*100):>14}%" for b in BUDGETS))
for m in ("SVM", "RF", "CNN", "TCN"):
    cells = []
    for b in BUDGETS:
        v = np.asarray(results[(m, b)])
        cells.append(f"{v.mean():.3f}±{v.std():.3f}")
    print(f"{m:<6}" + "".join(f"{c:>15}" for c in cells))

# 100% 预算的 bootstrap 95% CI（用最后一个种子）
_, idx100 = choose_labeled(1.0, LB_SEEDS[-1])
preds100 = run_once(idx100, LB_SEEDS[-1])
print("\n100% 标签下 F1 的 bootstrap 95% 置信区间（按 run 重采样 test）：")
ci100 = {}
for m in ("SVM", "RF", "CNN", "TCN"):
    lo, mid, hi = bootstrap_f1(preds100[m])
    ci100[m] = (lo, mid, hi)
    print(f"  {m:<4} [{lo:.3f}, {hi:.3f}]（中位 {mid:.3f}）")

# ---------- 保存结果表（results/label_budget.csv）----------
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "label_budget.csv"), "w",
          newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Model", "Budget_pct", "F1_mean", "F1_std", "N_seeds",
                "F1_CI95_lo", "F1_CI95_mid", "F1_CI95_hi"])
    for m in ("SVM", "RF", "CNN", "TCN"):
        for b in BUDGETS:
            v = np.asarray(results[(m, b)])
            lo = mid = hi = ""
            if abs(b - 1.0) < 1e-9:
                lo, mid, hi = ci100[m]
            w.writerow([m, int(b * 100), round(v.mean(), 4), round(v.std(), 4),
                        len(v),
                        round(lo, 4) if lo != "" else "",
                        round(mid, 4) if mid != "" else "",
                        round(hi, 4) if hi != "" else ""])
print("[结果表] 已保存 results/label_budget.csv")

# ---------- 图：F1 vs 预算 ----------
plt.figure(figsize=(8, 5))
for m, c in (("SVM", "tab:blue"), ("RF", "tab:red"),
             ("CNN", "tab:orange"), ("TCN", "tab:green")):
    means = [np.mean(results[(m, b)]) for b in BUDGETS]
    sds = [np.std(results[(m, b)]) for b in BUDGETS]
    x = [int(b * 100) for b in BUDGETS]
    plt.errorbar(x, means, yerr=sds, marker="o", capsize=3, color=c, label=m)
plt.xlabel("label budget (% of runs labeled)")
plt.ylabel("F1")
plt.xticks([10, 25, 50, 100])
plt.grid(alpha=0.3)
plt.legend()
plt.title("F1 vs label budget")
plt.tight_layout()
out_png = os.path.join(HERE, "label_budget.png")
plt.savefig(out_png, dpi=130)
print(f"\n[图] 已保存 {out_png}")
print("解读：曲线随标签增多上升越快，说明该方法越依赖标签；起点高=少标签也可用。")
