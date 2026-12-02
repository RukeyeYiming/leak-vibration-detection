# -*- coding: utf-8 -*-
"""
频谱可分性：在"相同流量"下，比较正常 vs 泄漏的频谱特征，
看泄漏是否产生稳定的高频/频谱差异（而非整体能量）。
"""
import os
import numpy as np
import pandas as pd
from scipy.signal import decimate

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG_FS, NEW_FS = 25600, 1024
DURATION = 33
FACTOR = ORIG_FS // NEW_FS

idx = pd.read_csv(os.path.join(HERE, "index_accelerometer.csv"))
idx = idx[idx["sensor"] == "A1"]

rows = []
for _, r in idx.iterrows():
    df = pd.read_csv(os.path.join(HERE, r["filepath"]))
    x = df.select_dtypes(include=[np.number]).iloc[:, -1].to_numpy(np.float64)
    x = decimate(x, FACTOR, zero_phase=True)[: NEW_FS * DURATION]
    x = x - x.mean()
    n = len(x)
    fft = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(n, d=1.0 / NEW_FS)
    power = fft ** 2
    total = power.sum() + 1e-12
    bands = {}
    for name, lo, hi in (("low", 0, 128), ("mid", 128, 256), ("high", 256, 512)):
        m = (freqs >= lo) & (freqs < hi)
        bands[name] = power[m].sum() / total
    centroid = (freqs * power).sum() / total
    rows.append({"leak": r["leak_code"], "flow": r["flow"],
                 "normal": int(r["leak_code"] == "NL"),
                 "low": bands["low"], "mid": bands["mid"],
                 "high": bands["high"], "centroid": centroid})

r = pd.DataFrame(rows)
print("=" * 72)
print("相同流量下：正常 vs 泄漏 的频谱特征（平均）")
print("low=0-128Hz, mid=128-256, high=256-512 功率占比；centroid=谱重心(Hz)")
for fl in ["ND", "0.18 LPS", "0.47 LPS", "Transient"]:
    sub = r[r.flow == fl]
    nrm = sub[sub.normal == 1].mean(numeric_only=True)
    lek = sub[sub.normal == 0].mean(numeric_only=True)
    print("-" * 72)
    print(f"流量 {fl}")
    print(f"  正常 : low {nrm.low:.3f}  mid {nrm.mid:.3f}  "
          f"high {nrm.high:.3f}  centroid {nrm.centroid:.1f}")
    print(f"  泄漏 : low {lek.low:.3f}  mid {lek.mid:.3f}  "
          f"high {lek.high:.3f}  centroid {lek.centroid:.1f}")
    print(f"  泄漏-正常 高频占比差 {lek.high-nrm.high:+.3f}，"
          f"谱重心差 {lek.centroid-nrm.centroid:+.1f} Hz")
print("=" * 72)
print("解读：若泄漏在各流量下 high 占比/谱重心都稳定升高，说明频谱可分，"
      "项目应转向频谱特征；否则需如实报告。")
print("输出完成！")
