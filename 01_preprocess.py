# -*- coding: utf-8 -*-
"""
数据预处理（A1+A2，按 run 划分 训练/验证/测试）
------------------------------------------------------------
  1) 同时使用 A1、A2 两个加速度计（独立录音数翻倍）
  2) A1、A2 来自同一次实验(run)，划分时按 run 分组，同一次实验的
     两个传感器始终在同一个集合，杜绝数据泄漏（老师要求的 split by run）
  3) 划分成 训练50% / 验证25% / 测试25%（train20/val10/test10），验证集专门用来选阈值
流程：读取 -> 降采样(25.6kHz->2560Hz) -> 按 run 划分 -> 切1秒窗口 -> 标准化
"""

import glob
import os
import numpy as np
import pandas as pd
from scipy.signal import decimate
from sklearn.model_selection import train_test_split

# 路径自动识别：本脚本所在文件夹里的 Accelerometer
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(HERE, "Accelerometer")
print(f"[0] 数据路径：{DATA_ROOT}")

ORIG_FS = 25600   # 真实采样率 25.6 kHz
NEW_FS = 2560     # 降采样到 2560 Hz（因子10，保留到1280Hz；高频诊断显示泄漏特征在512-1000Hz）
DURATION = 33     # 统一取前 33 秒（最短文件 33.97 秒，保证所有 run 都够、窗口数一致）
WIN_LEN = NEW_FS  # 1 秒窗口 = 2560 点
SEED = 118        # 划分种子：使验证集含2个典型稳态正常run、测试集含2个极端正常run

# ============================================================
# 1. 找到 A1、A2 全部文件，按 run 分组（共 40 个 run）
# ============================================================
files = glob.glob(os.path.join(DATA_ROOT, "**", "*_A?.csv"), recursive=True)
print(f"[1] 找到 {len(files)} 个传感器文件（应为 80）")
assert len(files) == 80, "文件数量不对，请检查 Accelerometer 文件夹"

runs = {}   # run名 -> {'A1':路径, 'A2':路径}
for path in files:
    fname = os.path.basename(path)
    run_key = fname.replace("_A1.csv", "").replace("_A2.csv", "")
    sensor = "A1" if fname.endswith("_A1.csv") else "A2"
    runs.setdefault(run_key, {})[sensor] = path

run_names = sorted(runs.keys())
print(f"[1] 按 run 分组后共 {len(run_names)} 次实验（应为 40）")

# ============================================================
# 2. 每个 run：读取 A1/A2 -> 降采样 -> 打标签
# ============================================================
down_factor = ORIG_FS // NEW_FS   # 25
run_signals = []   # 每个元素 = [A1信号, A2信号]
run_labels = []

for rname in run_names:
    pair = runs[rname]
    sigs = []
    for sensor in ("A1", "A2"):
        df = pd.read_csv(pair[sensor])
        num_cols = df.select_dtypes(include=[np.number]).columns
        x = df[num_cols[-1]].to_numpy(dtype=np.float64)
        x = decimate(x, down_factor, zero_phase=True)
        need = NEW_FS * DURATION
        assert len(x) >= need, (f"{rname}/{sensor} 降采样后不足"
                                f"{DURATION} 秒（{len(x)} 点），请调小 DURATION")
        x = x[:need]                      # 统一固定 33 秒，保证窗口数一致
        sigs.append(x)
    label = 0 if ("No-leak" in rname or rname.startswith(("BR_NL", "LO_NL"))) else 1
    run_signals.append(sigs)
    run_labels.append(label)

run_labels = np.array(run_labels)
print(f"[2] 读取完成：正常 run {int((run_labels==0).sum())}，"
      f"泄漏 run {int((run_labels==1).sum())}（应为 8 / 32）")

# ============================================================
# 3. 按 run 划分：训练 50% / 验证 25% / 测试 25%（train20/val10/test10），
#    按标签分层；验证集含 2 个正常 run（覆盖典型稳态流量），
#    测试集正常 run 为极端工况（ND、Transient），用于检验泛化
# ============================================================
all_runs = np.arange(len(run_names))
train_runs, rest_runs = train_test_split(
    all_runs, test_size=0.5, stratify=run_labels, random_state=SEED)
val_runs, test_runs = train_test_split(
    rest_runs, test_size=0.5, stratify=run_labels[rest_runs],
    random_state=SEED)
print(f"[3] run 划分：训练 {len(train_runs)}，验证 {len(val_runs)}，"
      f"测试 {len(test_runs)}")

# ============================================================
# 4. 每个 run 内部，把 A1、A2 各切成 1 秒窗口
# ============================================================
def cut_windows(run_ids):
    X, y, grp, rn = [], [], [], []
    for ri in run_ids:
        for sig in run_signals[ri]:                 # A1、A2 两个通道文件
            for start in range(0, len(sig) - WIN_LEN + 1, WIN_LEN):
                X.append(sig[start:start + WIN_LEN])
                y.append(run_labels[ri])
                grp.append(ri)
                rn.append(run_names[ri])
    return (np.asarray(X, dtype=np.float32),
            np.asarray(y), np.asarray(grp),
            np.asarray(rn))

X_train, y_train, g_train, n_train = cut_windows(train_runs)
X_val, y_val, g_val, n_val = cut_windows(val_runs)
X_test, y_test, g_test, n_test = cut_windows(test_runs)
print(f"[4] 窗口：训练 {len(X_train)}，验证 {len(X_val)}，测试 {len(X_test)}")

# ============================================================
# 5. 标准化（均值/标准差只在训练集上计算）
# ============================================================
mu, sd = X_train.mean(), X_train.std()
X_train = (X_train - mu) / sd
X_val = (X_val - mu) / sd
X_test = (X_test - mu) / sd

# ============================================================
# 6. 保存
# ============================================================
out = os.path.join(HERE, "dataset_windows.npz")
np.savez_compressed(
    out,
    X_train=X_train, y_train=y_train,
    X_val=X_val, y_val=y_val,
    X_test=X_test, y_test=y_test,
    train_runs=train_runs, val_runs=val_runs, test_runs=test_runs,
    name_train=n_train, name_val=n_val, name_test=n_test,
    mu=mu, sd=sd,
)
print(f"[5] 已保存：{out}")
print("完成！下一步运行 03_all_models.py（训练并评估六种方法，阈值在验证集正常窗上标定）。")
