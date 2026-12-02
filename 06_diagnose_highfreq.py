# -*- coding: utf-8 -*-
"""
验证：泄漏特征是否在"高频"（之前降到1024Hz可能把它滤掉了）。
轻微降采样到 6400Hz（保留到 3200Hz），按流量比较正常 vs 泄漏的各频段功率占比。
"""
import os
import numpy as np
import pandas as pd
from scipy.signal import decimate

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG_FS, KEEP_FS = 25600, 6400
DURATION = 33
FACTOR = ORIG_FS // KEEP_FS   # 4
BANDS = [(0, 256), (256, 512), (512, 1000), (1000, 2000), (2000, 3200)]

idx = pd.read_csv(os.path.join(HERE, "index_accelerometer.csv"))
idx = idx[idx["sensor"] == "A1"]

rows = []
for _, r in idx.iterrows():
    df = pd.read_csv(os.path.join(HERE, r["filepath"]))
    x = df.select_dtypes(include=[np.number]).iloc[:, -1].to_numpy(np.float64)
    x = decimate(x, FACTOR, zero_phase=True)[: KEEP_FS * DURATION]
    x = x - x.mean()
    n = len(x)
    fft = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(n, d=1.0 / KEEP_FS)
    power = fft ** 2
    total = power.sum() + 1e-12
    band_vals = []
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        band_vals.append(power[m].sum() / total)
    rows.append({"flow": r["flow"], "normal": int(r["leak_code"] == "NL"),
                 **{f"{lo}-{hi}": v for (lo, hi), v in zip(BANDS, band_vals)}})

r = pd.DataFrame(rows)
band_cols = [f"{lo}-{hi}" for lo, hi in BANDS]
print("=" * 78)
print("保留高频（6400Hz）后，相同流量下 正常 vs 泄漏 的频段功率占比")
print("频段(Hz):", band_cols)
for fl in ["ND", "0.18 LPS", "0.47 LPS", "Transient"]:
    sub = r[r.flow == fl]
    nrm = sub[sub.normal == 1].mean(numeric_only=True)
    lek = sub[sub.normal == 0].mean(numeric_only=True)
    print("-" * 78)
    print(f"流量 {fl}")
    print("  正常:", " ".join(f"{nrm[c]:.3f}" for c in band_cols))
    print("  泄漏:", " ".join(f"{lek[c]:.3f}" for c in band_cols))
    print("  差  :", " ".join(f"{lek[c]-nrm[c]:+.3f}" for c in band_cols))
print("=" * 78)
print("解读：若泄漏在高频段(>512Hz)功率占比稳定升高，说明之前降采样到1024把")
print("特征丢了，应提高采样率；若仍无规律，需如实报告。")
print("输出完成！")
