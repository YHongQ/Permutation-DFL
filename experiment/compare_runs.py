#!/usr/bin/env python
"""DIMAT 验证结果对比: 解析多个实验的 CarryLog, 输出对比表并生成曲线图.

用法:
    python compare_runs.py <result_dir1> [<result_dir2> ...] [-o compare.png] [--acc-threshold 0.6]

输出:
    - 终端打印对比表 (最终/最佳平均准确率, 达到阈值所需仿真时间, 客户间方差)
    - 调用 plot_compare.py 生成 "时间-平均准确率" 叠加曲线图
"""
import os
import sys
import argparse
import subprocess
import pandas as pd
import numpy as np


def load_acc(path: str):
    xlsx = os.path.join(path, "CarryLog", "client_metrics.xlsx")
    df = pd.read_excel(xlsx, sheet_name="Accuracy")
    return df  # 列: Time, Client*_Accuracy, AvgAccuracy


def summarize(path: str, threshold: float):
    df = load_acc(path)
    t = df["Time"].values.astype(float)
    avg = df["AvgAccuracy"].values.astype(float)
    # 客户端列
    client_cols = [c for c in df.columns if c not in ("Time", "AvgAccuracy")]
    client_mat = df[client_cols].values.astype(float)

    final_avg = float(avg[-1])
    best_avg = float(np.nanmax(avg))
    # 达到阈值的最早仿真时间
    idx = np.where(avg >= threshold)[0]
    t_to_thr = float(t[idx[0]]) if len(idx) else float("nan")
    # 最终快照客户间方差 (稳定性)
    final_var = float(np.nanvar(client_mat[-1])) if client_mat.shape[0] else float("nan")
    # 结果目录名 (含 数据集_模型_算法_方法_时间戳)
    name = os.path.basename(os.path.normpath(path))
    return {
        "name": name, "final_avg": final_avg, "best_avg": best_avg,
        "t_to_threshold": t_to_thr, "final_var": final_var,
        "n_points": len(df),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("-o", "--output", default="compare_runs.png")
    ap.add_argument("--acc-threshold", type=float, default=0.6)
    args = ap.parse_args()

    rows = [summarize(d, args.acc_threshold) for d in args.dirs]
    print("\n=== DIMAT 验证对比 (阈值 %.2f) ===" % args.acc_threshold)
    print(f"{'实验目录':<60} {'最终Acc':>8} {'最佳Acc':>8} {'达阈值T':>9} {'客户方差':>9}")
    for r in rows:
        print(f"{r['name']:<60} {r['final_avg']:>8.4f} {r['best_avg']:>8.4f} "
              f"{r['t_to_threshold']:>9.1f} {r['final_var']:>9.4f}")

    # 生成曲线图
    plot = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "plot_compare.py")
    cmd = [sys.executable, plot, *args.dirs, "-o", args.output]
    try:
        subprocess.run(cmd, check=True)
        print(f"\n曲线图已保存: {args.output}")
    except Exception as e:  # noqa
        print(f"[warn] plot_compare 调用失败: {e}")


if __name__ == "__main__":
    main()
