# -*- coding: utf-8 -*-
"""
手动剪一段"正常 -> 泄漏"，模拟实时检测，演示检测延迟。
  1) 选同拓扑、同流量的一个正常 run 和一个泄漏 run（控制变量，差别只在有无泄漏）；
  2) 前 N 秒正常 + 后 M 秒泄漏，拼成一段（数据本身全是稳态，没有泄漏开始瞬间）；
  3) 用 1 秒窗、0.25 秒步长滑动，逐个过 CNN/TCN，看泄漏开始后多久第一次稳定报警；
  4) 输出文字结果 + 一张图 demo_leak_onset.png（波形、泄漏开始线、报警点）。
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy.signal import decimate
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG_FS, NEW_FS = 25600, 2560
FACTOR = ORIG_FS // NEW_FS          # 10

# ===== 可改：演示用的配对（同拓扑、同流量，差别只在泄漏）=====
NORMAL_RUN = "LO_NL_Transient"
LEAK_RUN   = "LO_CC_Transient"
CHANNEL    = "A1"
N_NORMAL   = 5      # 正常段秒数
N_LEAK     = 10     # 泄漏段秒数
STEP       = 0.25   # 滑动步长（秒）
TARGET_Q   = 0.99   # 阈值=验证集正常99分位（与03一致）

# ---------- 模型结构（与 03_all_models.py 一致）----------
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

def load_run(run, channel):
    pat = glob.glob(os.path.join(HERE, "Accelerometer", "**",
                                f"{run}_{channel}.csv"), recursive=True)
    if not pat:
        raise FileNotFoundError(f"找不到 {run}_{channel}.csv，检查 run 名是否正确")
    df = pd.read_csv(pat[0])
    x = df.select_dtypes(include=[np.number]).iloc[:, -1].to_numpy(np.float64)
    return decimate(x, FACTOR, zero_phase=True)

# ---------- 1. 拼接"正常 -> 泄漏" ----------
xn = load_run(NORMAL_RUN, CHANNEL)
xl = load_run(LEAK_RUN, CHANNEL)
seg = np.concatenate([xn[: NEW_FS * N_NORMAL], xl[: NEW_FS * N_LEAK]])
onset = float(N_NORMAL)   # 泄漏开始时刻（秒）
print(f"[拼接] 正常 {NORMAL_RUN} 前{N_NORMAL}s + 泄漏 {LEAK_RUN} 前{N_LEAK}s")
print(f"       泄漏开始时刻 = {onset:.2f}s，通道 {CHANNEL}")

# ---------- 2. 标准化参数 + 加载模型 ----------
d = np.load(os.path.join(HERE, "dataset_windows.npz"))
mu, sd = float(d["mu"]), float(d["sd"])
X_val, y_val = d["X_val"], d["y_val"]

cnn = CNN1D()
cnn.load_state_dict(torch.load(os.path.join(HERE, "models", "cnn.pt"),
                              weights_only=True))
cnn.eval()
tcn = TCN1D()
tcn.load_state_dict(torch.load(os.path.join(HERE, "models", "tcn.pt"),
                              weights_only=True))
tcn.eval()

def net_score(model, w):
    with torch.no_grad():
        w = torch.tensor(np.asarray(w, np.float32))
        if w.ndim == 1:
            w = w.view(1, 1, -1)
        elif w.ndim == 2:
            w = w.unsqueeze(1)
        logits = model(w)
    return (logits[:, 1] - logits[:, 0]).numpy()

t_cnn = float(np.quantile(net_score(cnn, X_val[y_val == 0]), TARGET_Q))
t_tcn = float(np.quantile(net_score(tcn, X_val[y_val == 0]), TARGET_Q))
print(f"[阈值] CNN={t_cnn:.3f}  TCN={t_tcn:.3f}（验证集正常99分位）")

# ---------- 3. 滑动窗口模拟实时检测 ----------
seg_n = (seg - mu) / sd
times, s_cnn, s_tcn = [], [], []
for st in np.arange(0, len(seg_n) / NEW_FS - 1.0 + 1e-9, STEP):
    i = int(round(st * NEW_FS))
    w = seg_n[i: i + NEW_FS]
    if len(w) < NEW_FS:
        break
    times.append(st + 1.0)                 # 决策时刻=窗口结束
    s_cnn.append(float(net_score(cnn, w)[0]))
    s_tcn.append(float(net_score(tcn, w)[0]))
times = np.asarray(times); s_cnn = np.asarray(s_cnn); s_tcn = np.asarray(s_tcn)

def first_alarm(t, scores, thr):
    # 连续2个窗（0.5s）超阈值才算，避免偶发抖动
    alarm = scores > thr
    for k in range(len(t) - 1):
        if t[k] >= onset and alarm[k] and alarm[k + 1]:
            return t[k]
    return None

for name, sc, thr in (("CNN", s_cnn, t_cnn), ("TCN", s_tcn, t_tcn)):
    fa = first_alarm(times, sc, thr)
    if fa is None:
        print(f"[结果] {name}：泄漏段内未稳定报警")
    else:
        print(f"[结果] {name}：首次报警 {fa:.2f}s，检测延迟 {fa - onset:.2f}s")

# ---------- 4. 画图 ----------
t_axis = np.arange(len(seg)) / NEW_FS
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(t_axis, seg, lw=0.5, color="steelblue")
ax[0].axvline(onset, color="red", ls="--", lw=1.2, label="leak onset")
ax[0].set_ylabel("acceleration")
ax[0].set_title(f"Manual splice: {NORMAL_RUN} (normal) -> {LEAK_RUN} (leak)")
ax[0].legend(loc="upper right")
for sc, thr, c, nm in ((s_cnn, t_cnn, "tab:orange", "CNN"),
                       (s_tcn, t_tcn, "tab:green", "TCN")):
    ax[1].plot(times, sc, color=c, label=nm)
    ax[1].axhline(thr, color=c, ls=":", lw=1)
ax[1].axvline(onset, color="red", ls="--", lw=1.2)
ax[1].set_ylabel("score")
ax[1].set_xlabel("time (s)")
ax[1].legend(loc="upper right")
plt.tight_layout()
out_png = os.path.join(HERE, "demo_leak_onset.png")
plt.savefig(out_png, dpi=130)
print(f"[图] 已保存 {out_png}")
print("图中：红线是泄漏开始，之后曲线超过虚线（阈值）即报警。")
