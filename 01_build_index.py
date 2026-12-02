# -*- coding: utf-8 -*-
"""
扫描 Accelerometer 文件夹，解析每个 csv 的工况标签，建立索引，并探查一个文件的内部结构。
"""
import csv
import os
from pathlib import Path

# ---- 配置 ----
ROOT = Path(__file__).resolve().parent
ACC_DIR = ROOT / "Accelerometer"          # 加速度数据根目录
OUT_INDEX = ROOT / "index_accelerometer.csv"
FS_ORIG = 51200                            # 原始采样率 Hz
DURATION = 30                              # 每个信号时长 秒
EXPECT_POINTS = FS_ORIG * DURATION         # 预期每个文件采样点数 = 1,536,000

# 泄漏类型文件夹名 -> 缩写 / 二分类标签(0=正常, 1=泄漏)
LEAK_MAP = {
    "No-leak": ("NL", 0),
    "Orifice Leak": ("OL", 1),
    "Longitudinal Crack": ("LC", 1),
    "Circumferential Crack": ("CC", 1),
    "Gasket Leak": ("GL", 1),
}
# 文件名里的流量字段
FLOWS = {"ND", "0.18 LPS", "0.47 LPS", "Transient"}


def parse_file(p: Path):
    """从路径和文件名解析元数据。p 形如 .../Accelerometer/Branched/Orifice Leak/BR_OL_0.18 LPS_A1.csv"""
    parts = p.parts
    topology_folder = parts[-3]            # Branched / Looped
    leak_folder = parts[-2]                # 例如 Orifice Leak
    stem = p.stem                          # BR_OL_0.18 LPS_A1
    tokens = stem.split("_")               # ['BR','OL','0.18 LPS','A1']
    topo = tokens[0]                       # BR / LO
    leak_code = tokens[1]
    sensor = tokens[-1]                    # A1 / A2
    flow = "_".join(tokens[2:-1])          # 0.18 LPS / 0.47 LPS / ND / Transient
    leak_name, label = LEAK_MAP.get(leak_folder, ("?", ""))
    # run_id：一个“独立实验”由 拓扑+泄漏+流量 决定（去掉传感器编号），A1/A2 属于同一 run
    run_id = f"{topo}_{leak_code}_{flow.replace(' ', '')}"
    return {
        "run_id": run_id,
        "filepath": str(p.relative_to(ROOT)),
        "topology": topology_folder,
        "topo_code": topo,
        "leak_type": leak_folder,
        "leak_code": leak_name,
        "flow": flow,
        "sensor": sensor,
        "label": label,                     # 0 正常 / 1 泄漏
    }


def probe_one(p: Path):
    """探查一个 csv 的内部结构：行数、列数、表头、前3行。"""
    with open(p, "r", newline="", encoding="utf-8-sig", errors="replace") as f:
        first = f.readline().rstrip("\n")
        ncols_first = len(next(csv.reader([first])))
        head = []
        head.append(first)
        for _ in range(2):
            head.append(f.readline().rstrip("\n"))
        nrows = sum(1 for _ in open(p, "r", encoding="utf-8-sig", errors="replace"))
    return nrows, ncols_first, head


def main():
    if not ACC_DIR.exists():
        print("找不到 Accelerometer 文件夹，请确认脚本和它在同一层。当前目录:", ROOT)
        return

    files = sorted(ACC_DIR.rglob("*.csv"))
    print("=" * 60)
    print("找到 csv 文件数:", len(files), "（预期 80）")

    records = [parse_file(p) for p in files]

    # 统计
    runs = sorted(set(r["run_id"] for r in records))
    print("独立 run 数（按 拓扑+泄漏+流量，不计 A1/A2）:", len(runs), "（预期 40）")
    print("-" * 60)
    print("按拓扑:", {t: sum(r["topology"] == t for r in records)
                      for t in ["Branched", "Looped"]})
    print("按泄漏类型:")
    for name in ["No-leak", "Orifice Leak", "Longitudinal Crack",
                 "Circumferential Crack", "Gasket Leak"]:
        c = sum(r["leak_type"] == name for r in records)
        print(f"   {name:22s}: {c}  (正常/泄漏标签={LEAK_MAP[name][1]})")
    print("按流量:", {f: sum(r["flow"] == f for r in records) for f in
                      ["ND", "0.18 LPS", "0.47 LPS", "Transient"]})

    # 写索引
    fields = ["run_id", "label", "topology", "topo_code", "leak_type",
              "leak_code", "flow", "sensor", "filepath"]
    with open(OUT_INDEX, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in fields})
    print("-" * 60)
    print("索引已保存:", OUT_INDEX)

    # 探查一个文件
    print("=" * 60)
    print("文件内部结构探查（以第一个文件为例）:", files[0].name)
    nrows, ncols, head = probe_one(files[0])
    print("行数:", nrows, "（预期约", EXPECT_POINTS, "）")
    print("列数:", ncols)
    print("前3行:")
    for h in head:
        print("   ", h)
    print("=" * 60)
    print("输出完成！")


if __name__ == "__main__":
    main()
