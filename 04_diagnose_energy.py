# -*- coding: utf-8 -*-
"""
诊断：按 run 计算降采样后信号的真实能量（RMS），按"泄漏类型 × 流量"列成表，
看清楚：正常 vs 泄漏、不同流量，振动能量到底谁高谁低。
"""
import os
import numpy as np
import pandas as pd
from scipy.signal import decimate

HERE = os.path.dirname(os.path.abspath(__file__))
ACC = os.path.join(HERE, "Accelerometer")
ORIG_FS, NEW_FS = 25600, 1024
DURATION = 33
FACTOR = ORIG_FS // NEW_FS

idx = pd.read_csv(os.path.join(HERE, "index_accelerometer.csv"))
# 每个 run 取 A1（A1/A2 能量规律相近，取一个即可）
idx = idx[idx["sensor"] == "A1"]

rows = []
for _, r in idx.iterrows():
    path = os.path.join(HERE, r["filepath"])
    df = pd.read_csv(path)
    x = df.select_dtypes(include=[np.number]).iloc[:, -1].to_numpy(np.float64)
    x = decimate(x, FACTOR, zero_phase=True)[: NEW_FS * DURATION]
    rms = float(np.sqrt(np.mean(x ** 2)))
    rows.append({"leak": r["leak_code"], "flow": r["flow"],
                 "topo": r["topo_code"], "rms": rms})

r = pd.DataFrame(rows)

# 表：行=泄漏类型(NL正常/CC/GL/LC/OL)，列=流量，值=平均RMS
piv = r.pivot_table(index="leak", columns="flow", values="rms", aggfunc="mean")
piv = piv.reindex(index=["NL", "CC", "GL", "LC", "OL"],
                  columns=["ND", "0.18 LPS", "0.47 LPS", "Transient"])
print("=" * 64)
print("各工况平均 RMS（降采样后、原始能量，未做全局标准化）")
print("行=泄漏类型（NL=正常），列=流量")
print("-" * 64)
print(piv.round(4).to_string())
print("=" * 64)

# 正常 vs 泄漏 总体
print("正常(NL) 全部 run 平均 RMS: %.4f" % r[r.leak == "NL"].rms.mean())
print("泄漏(CC/GL/LC/OL) 平均 RMS: %.4f" % r[r.leak != "NL"].rms.mean())
print("-" * 64)
print("正常 Transient run 的 RMS（验证集校准用的就是它）：")
print(r[(r.leak == "NL") & (r.flow == "Transient")][["topo", "rms"]].to_string(index=False))
print("=" * 64)
print("输出完成！")
