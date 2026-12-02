# -*- coding: utf-8 -*-
"""
深度诊断——
1) 第一个文件：精确打印前10/后10个时间戳、相邻间隔是否恒定、Value 范围；
2) 全部 80 个文件：真实行数分布、时长分布（按 25600Hz 推）。
"""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ACC_DIR = ROOT / "Accelerometer"
FS_GUESS = 25600.0


def main():
    files = sorted(ACC_DIR.rglob("*.csv"))
    print("文件数:", len(files))

    # ---------- 第一个文件详细 ----------
    p = files[0]
    samples, values = [], []
    with open(p, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        header = next(r)
        for row in r:
            samples.append(float(row[0]))
            values.append(float(row[1]))
    n = len(samples)
    dts = [round(samples[i + 1] - samples[i], 12) for i in range(n - 1)]
    dt_counter = Counter(dts)
    print("=" * 70)
    print("【第一个文件】", p.name, " 表头:", header)
    print("数据行数:", n)
    print("前10个时间戳:")
    for x in samples[:10]:
        print("   %.10f" % x)
    print("后5个时间戳:")
    for x in samples[-5:]:
        print("   %.10f" % x)
    print("前10个相邻间隔:")
    for x in dts[:10]:
        print("   %.10f" % x)
    print("不同间隔的种类数:", len(dt_counter))
    for dt, c in dt_counter.most_common(5):
        print("   间隔 %.10f 出现 %d 次" % (dt, c))
    common_dt = dt_counter.most_common(1)[0][0]
    print("主间隔对应采样率 = %.2f Hz" % (1.0 / common_dt))
    print("末时间戳 = %.6f 秒" % samples[-1])
    print("Value: min=%.6g max=%.6g" % (min(values), max(values)))
    print("=" * 70)

    # ---------- 全部文件行数 ----------
    print("正在统计全部文件行数（稍候）...")
    row_counts = {}
    for p in files:
        with open(p, "rb") as f:
            c = sum(1 for _ in f) - 1  # 去掉表头
        row_counts[p.name] = c
    rc = Counter(row_counts.values())
    print("【行数分布】(行数: 文件个数)")
    for k in sorted(rc):
        print("   %d 行 : %d 个文件  (约 %.2f 秒)" % (k, rc[k], k / FS_GUESS))
    print("-" * 70)
    print("行数 min =", min(row_counts.values()),
          " max =", max(row_counts.values()))
    # 每个文件按行数列出，便于核对
    print("-" * 70)
    print("【逐文件行数】")
    for name, c in row_counts.items():
        print("   %-28s %8d 行  约 %.2f 秒" % (name, c, c / FS_GUESS))
    print("=" * 70)
    print("输出完成！")


if __name__ == "__main__":
    main()
