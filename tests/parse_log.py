#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import csv
import argparse
from pathlib import Path

# 正则：逐段匹配一次实验（从 m_padding 到 Performance 一行）
PATTERN = re.compile(
    r"\[jqruan\] m_padding is:\s*(?P<m_padding>\d+).*?"
    r"\[jqruan\] block num:\s*(?P<block_num>\d+).*?"
    r"\[jqruan\] best block m:\s*(?P<best_block_m>\d+)\s*best block n:\s*(?P<best_block_n>\d+).*?"
    r"\[jqruan\] wave num:\s*(?P<wave_num>\d+).*?"
    r"\[jqruan\] real sm num used:\s*(?P<sm_used>\d+).*?"
    r"Performance\s*\(num_groups=(?P<num_groups>\d+),\s*masked_m_sample_sum\s*=\s*(?P<masked_m_sample_sum>\d+),\s*n=(?P<n>\d+),\s*k=(?P<k>\d+)\):\s*(?P<time_us>\d+)\s*us\s*\|\s*throughput:\s*(?P<throughput>\d+)\s*TFLOPS",
    re.S
)

OUT_COLUMNS = [
    "Expert Num", "Token Num", "N Dim", "BlockM", "BlockN",
    "Total Block", "SM Used", "Time(us)", "MFU"
]

def parse_log_to_rows(text: str):
    rows = []
    for m in PATTERN.finditer(text):
        g = m.groupdict()
        # 转为整数
        for k in ["block_num","best_block_m","best_block_n","wave_num","sm_used",
                  "num_groups","masked_m_sample_sum","n","k","time_us","throughput"]:
            g[k] = int(g[k])

        expert_num = g["num_groups"]
        token_num = g["masked_m_sample_sum"] // g["num_groups"] if g["num_groups"] else 0
        n_dim = g["n"]
        block_m = g["best_block_m"]
        block_n = g["best_block_n"]
        total_block = g["block_num"]
        sm_used = g["sm_used"]
        time_us = g["time_us"]
        mfu = g["throughput"]

        rows.append([expert_num, token_num, n_dim, block_m, block_n, total_block, sm_used, time_us, mfu])
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, help="path to perf log (e.g., sm50_perf.log)")
    ap.add_argument("-o", "--out", type=Path, default=Path("perf_dump_mapped.csv"),
                    help="output CSV path (default: perf_dump_mapped.csv)")
    args = ap.parse_args()

    text = args.log.read_text(encoding="utf-8")
    rows = parse_log_to_rows(text)

    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(OUT_COLUMNS)
        writer.writerows(rows)

    print(f"Saved: {args.out.resolve()} (rows={len(rows)})")

if __name__ == "__main__":
    main()
