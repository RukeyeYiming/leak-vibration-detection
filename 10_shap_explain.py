# -*- coding: utf-8 -*-
"""
可解释性分析。
  1) RF 内置特征重要性（一定能跑）；
  2) SHAP 全局特征重要性（TreeExplainer，需 shap：python -m pip install shap）；
  3) 单样本解释：对一个"真泄漏且被正确判泄漏"的窗口，看各特征如何把它推向泄漏。
"""
import os
import numpy as np
from scipy import stats as sp_stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_FS = 2560

FEATURE_NAMES = [
    "mean", "std", "rms", "min", "max", "range", "absmean",
    "skew", "kurtosis", "crest", "q25", "median", "q75", "diff_rms",
    "band_0-256", "band_256-512", "band_512-1000", "band_1000-1280",
    "centroid", "dominant_freq",
]

# ---------- 数据与特征 ----------
d = np.load(os.path.join(HERE, "dataset_windows.npz"))
X_train, y_train = d["X_train"], d["y_train"]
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
F_test = np.array([extract_features(x) for x in X_test])
fsc = StandardScaler().fit(F_train)
F_train_s = fsc.transform(F_train)
F_test_s = fsc.transform(F_test)

# ---------- 训练 RF（与 03 一致）----------
rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                            random_state=42, n_jobs=1).fit(F_train_s, y_train)
p_test = rf.predict(F_test_s)

# ---------- 1) RF 内置特征重要性 ----------
imp = rf.feature_importances_
order = np.argsort(imp)[::-1]
print("===== RF 特征重要性（前 10）=====")
for i in order[:10]:
    print(f"  {FEATURE_NAMES[i]:<18} {imp[i]:.4f}")

# ---------- 2) SHAP ----------
try:
    import shap
    have_shap = True
except Exception:
    have_shap = False
    print("\n[提示] 未安装 shap，跳过 SHAP 图。安装后可重跑：python -m pip install shap")

if have_shap:
    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(F_test_s)
    # 二分类：取"泄漏类(1)"的 shap
    if isinstance(sv, list):
        sv1 = sv[1]
    elif sv.ndim == 3:
        sv1 = sv[:, :, 1]
    else:
        sv1 = sv
    mean_abs = np.abs(sv1).mean(axis=0)
    so = np.argsort(mean_abs)[::-1]
    print("\n===== SHAP 全局重要性（前 10，泄漏类）=====")
    for i in so[:10]:
        print(f"  {FEATURE_NAMES[i]:<18} {mean_abs[i]:.4f}")

    # 全局条形图
    plt.figure(figsize=(8, 6))
    top = so[:12][::-1]
    plt.barh([FEATURE_NAMES[i] for i in top], mean_abs[top], color="steelblue")
    plt.xlabel("mean |SHAP value| (leak class)")
    plt.title("SHAP global feature importance")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "shap_global.png"), dpi=130)

    # 单样本：一个真泄漏且正确判泄漏的窗口
    tp_idx = np.where((y_test == 1) & (p_test == 1))[0]
    if len(tp_idx) > 0:
        si = tp_idx[0]
        print(f"\n===== 单样本解释：窗口 {si}（run={n_test[si]}，真泄漏）=====")
        base = explainer.expected_value
        base_v = base[1] if np.ndim(base) else base
        # 打印贡献最大的几个特征
        contrib = sv1[si]
        co = np.argsort(np.abs(contrib))[::-1][:6]
        print(f"  基准值 {base_v:+.3f}（>0 倾向泄漏）")
        for i in co:
            print(f"  {FEATURE_NAMES[i]:<18} 特征值={F_test_s[si,i]:+.2f}  "
                  f"贡献={contrib[i]:+.3f}")
        # waterfall 图
        plt.figure(figsize=(9, 5))
        co_all = np.argsort(np.abs(contrib))[::-1][:10][::-1]
        colors = ["#d62728" if contrib[i] > 0 else "#1f77b4" for i in co_all]
        plt.barh([FEATURE_NAMES[i] for i in co_all], contrib[co_all], color=colors)
        plt.axvline(0, color="k", lw=0.8)
        plt.xlabel("SHAP value (red=push to leak, blue=to normal)")
        plt.title(f"Single leak window: {n_test[si]}")
        plt.tight_layout()
        plt.savefig(os.path.join(HERE, "shap_single.png"), dpi=130)
    print("\n[图] 已保存 shap_global.png、shap_single.png")

# RF 重要性图（一定生成）
plt.figure(figsize=(8, 6))
top = order[:12][::-1]
plt.barh([FEATURE_NAMES[i] for i in top], imp[top], color="seagreen")
plt.xlabel("RF feature importance")
plt.title("Random Forest feature importance")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "rf_importance.png"), dpi=130)
print("[图] 已保存 rf_importance.png")
print("\n输出完成！")
