"""对比实验分析: DFedAvg vs DSpodFL 的"模拟时间-平均准确率"曲线与达标时间.

用法:
    python analyze_comparison.py <dfedavg结果目录> <dspodfl结果目录> [输出目录]

输出:
    <输出目录>/comparison_accuracy_vs_time.png   曲线对比图
    <输出目录>/comparison_summary.txt            达标时间汇总
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_curve(result_dir: str):
    path = os.path.join(result_dir, "CarryLog", "client_metrics.xlsx")
    df = pd.read_excel(path, sheet_name="Accuracy")
    df = df.sort_values("Time")
    # 同一仿真时刻多次采集时取最后一次
    df = df.groupby("Time", as_index=False).last()
    return df["Time"].to_numpy(float), df["AvgAccuracy"].to_numpy(float)


def time_to_target(times, accs, target):
    """线性插值计算首次达到 target 准确率的仿真时间 (未达到返回 None)."""
    for i in range(1, len(times)):
        if accs[i - 1] < target <= accs[i]:
            t0, t1 = times[i - 1], times[i]
            a0, a1 = accs[i - 1], accs[i]
            if a1 == a0:
                return float(t1)
            return float(t0 + (target - a0) * (t1 - t0) / (a1 - a0))
    return None


def main():
    avg_dir, dsp_dir = sys.argv[1], sys.argv[2]
    out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    t_avg, a_avg = load_curve(avg_dir)
    t_dsp, a_dsp = load_curve(dsp_dir)

    targets = [0.30, 0.35, 0.40, 0.45, 0.50]
    lines = []
    lines.append("=" * 72)
    lines.append("DFedAvg vs DSpodFL — 模拟时间-平均准确率对比")
    lines.append("=" * 72)
    lines.append(f"DFedAvg : {os.path.basename(avg_dir)}")
    lines.append(f"DSpodFL : {os.path.basename(dsp_dir)}")
    lines.append(f"DFedAvg 曲线: {len(t_avg)} 点, T ∈ [{t_avg[0]:.1f}, {t_avg[-1]:.1f}]s, "
                 f"acc ∈ [{a_avg.min():.4f}, {a_avg.max():.4f}]")
    lines.append(f"DSpodFL 曲线: {len(t_dsp)} 点, T ∈ [{t_dsp[0]:.1f}, {t_dsp[-1]:.1f}]s, "
                 f"acc ∈ [{a_dsp.min():.4f}, {a_dsp.max():.4f}]")
    lines.append("")
    lines.append(f"{'目标准确率':>10} | {'DFedAvg 达标时间':>16} | {'DSpodFL 达标时间':>16} | {'加速比':>8}")
    lines.append("-" * 72)
    for tgt in targets:
        ta = time_to_target(t_avg, a_avg, tgt)
        td = time_to_target(t_dsp, a_dsp, tgt)
        if ta is None or td is None:
            ratio = "N/A"
            sa = f"{ta:.1f}s" if ta is not None else "未达到"
            sd = f"{td:.1f}s" if td is not None else "未达到"
        else:
            ratio = f"{ta / td:.2f}x"
            sa, sd = f"{ta:.1f}s", f"{td:.1f}s"
        lines.append(f"{tgt:>10.2f} | {sa:>16} | {sd:>16} | {ratio:>8}")
    lines.append("")
    # 相同时刻准确率对比
    lines.append("相同时刻平均准确率对比:")
    for t in [50, 100, 200, 400, 800, 1200]:
        aa = a_avg[t_avg <= t][-1] if (t_avg <= t).any() else float("nan")
        ad = a_dsp[t_dsp <= t][-1] if (t_dsp <= t).any() else float("nan")
        lines.append(f"  T={t:5.0f}s | DFedAvg={aa:.4f} | DSpodFL={ad:.4f} | Δ={ad - aa:+.4f}")
    lines.append("=" * 72)

    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(out_dir, "comparison_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")

    plt.figure(figsize=(10, 6))
    plt.plot(t_avg, a_avg, marker="o", markersize=3, linewidth=1.8,
             color="#D35400", label="DFedAvg")
    plt.plot(t_dsp, a_dsp, marker="s", markersize=3, linewidth=1.8,
             color="#2E86AB", label="DSpodFL (optimized)")
    plt.xlabel("Simulated Time (s)", fontsize=12)
    plt.ylabel("Average Test Accuracy", fontsize=12)
    plt.title("Average Accuracy vs Simulated Time: DFedAvg vs DSpodFL", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "comparison_accuracy_vs_time.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\n图已保存: {fig_path}")
    print(f"汇总已保存: {os.path.join(out_dir, 'comparison_summary.txt')}")


if __name__ == "__main__":
    main()
