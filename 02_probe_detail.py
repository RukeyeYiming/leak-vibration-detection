# -*- coding: utf-8 -*-
"""
精确探查 80 个 csv 的真实行数、首末时间戳、采样间隔、采样率、时长。
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ACC_DIR = ROOT / "Accelerometer"


def first_last_rows(p: Path):
    """高效读首行、第二行、末行，不把整文件读进内存。"""
    with open(p, "rb") as f:
        header = f.readline().decode("utf-8-sig").rstrip("\r\n")
        first = f.readline().decode().rstrip("\r\n")
        second = f.readline().decode().rstrip("\r\n")
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 4000))
        tail = f.read().decode("utf-8-sig", errors="replace").strip().splitlines()
        last = tail[-1].rstrip("\r\n")
    return header, first, second, last


def parse_sample(line):
    return float(line.split(",")[0])


def count_lines(p: Path):
    with open(p, "rb") as f:
        return sum(1 for _ in f)


def main():
    files = sorted(ACC_DIR.rglob("*.csv"))
    print("文件数:", len(files))
    print("=" * 70)

    summaries = []
    for i, p in enumerate(files):
        header, first, second, last = first_last_rows(p)
        s0 = parse_sample(first)
        s1 = parse_sample(second)
        s_end = parse_sample(last)
        dt = s1 - s0
        fs = 1.0 / dt if dt > 0 else float("nan")
        duration = s_end - s0
        summaries.append((p.name, dt, fs, duration, s0, s_end))
        if i == 0:
            nrows = count_lines(p)
            print("【第一个文件详细】", p.name)
            print("  表头:", header)
            print("  行数(含表头):", nrows, " 数据行约:", nrows - 1)
            print("  首时间戳 Sample0 =", s0)
            print("  第二时间戳       =", s1, " -> 间隔 dt =", dt)
            print("  末时间戳 Sample_end =", s_end)
            print("  推算采样率 1/dt =", round(fs, 1), " Hz")
            print("  推算总时长(末-首) =", round(duration, 4), " 秒")
            print("  用行数×dt推算时长 =", round((nrows - 1) * dt, 4), " 秒")
            print("=" * 70)

    dts = [x[1] for x in summaries]
    fss = [x[2] for x in summaries]
    durs = [x[3] for x in summaries]
    s0s = [x[4] for x in summaries]
    print("【全部 80 个文件汇总】")
    print("  采样间隔 dt: min =", min(dts), " max =", max(dts),
          " 全部相同 =", len(set(dts)) == 1)
    print("  采样率 fs:  min =", round(min(fss), 1),
          " max =", round(max(fss), 1), " Hz")
    print("  时长(末-首): min =", round(min(durs), 4),
          " max =", round(max(durs), 4), " 秒  全部相同 =",
          len(set(round(d, 4) for d in durs)) == 1)
    print("  首时间戳: min =", min(s0s), " max =", max(s0s))
    print("=" * 70)
    # 列出时长不同的文件（若有）
    base = round(durs[0], 4)
    odd = [x[0] for x in summaries if round(x[3], 4) != base]
    print("时长与第一个文件不同的文件:", odd if odd else "无（全部一致）")
    print("输出完成！")


if __name__ == "__main__":
    main()
