#!/usr/bin/env python
# plot_compare.py
"""对比两个实验输出的「时间-平均准确率」折线图.

用法:
    python plot_compare.py <result_dir_A> <result_dir_B> [-o output.png]

说明:
    - 两个实验输出目录的传入顺序任意 (A/B 仅作图例标识, 不假定谁是基线);
    - 从各自 CarryLog/client_metrics.xlsx 的准确率表单中读取
      时间列 (Time) 与平均准确率列 (AvgAccuracy);
    - 两条曲线绘制在同一张图中对比;
    - 图例置于图右侧 (图外布局), 说明两次实验的数据集/模型/算法/方法层,
      以及两者配置参数的差异项; 图与图例中所有文字均为英文;
    - 依据图例行数自适应预留右侧空间, 避免图例遮挡曲线图.

示例:
    python plot_compare.py \
        results/CIFAR10_AlexCifarNet_dfedavg_none_20261017_101959 \
        results/CIFAR10_AlexCifarNet_dsgd_none_20261017_185843
"""

import os
import argparse

import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CARRY_SUBDIR = "CarryLog"
METRICS_FILENAME = "client_metrics.xlsx"

# 两次实验的曲线配色 (与 src/record.py 保持一致)
COLOR_A = "#2E86AB"
COLOR_B = "#D35400"

# 图例中最多展示的配置差异项数量 (超出部分折叠为 "... and N more")
MAX_DIFF_ITEMS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare average test accuracy over simulation time "
                    "between two experiment result directories.")
    parser.add_argument("dir_a", type=str,
                        help="Path to the first experiment result directory")
    parser.add_argument("dir_b", type=str,
                        help="Path to the second experiment result directory")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output image path "
                             "(default: <common parent>/compare_<A>_vs_<B>.png)")
    parser.add_argument("--dpi", type=int, default=150,
                        help="Output image DPI (default: 150)")
    return parser.parse_args()


def load_run_config(result_dir: str) -> dict:
    """读取实验输出目录下的 config.yaml; 缺失时回退为解析目录名.

    目录名回退格式: {dataset}_{model}_{algorithm}_{method}_{timestamp}
    """
    cfg_path = os.path.join(result_dir, "config.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    parts = os.path.basename(os.path.normpath(result_dir)).split("_")
    cfg = {"system": {}, "method": {}}
    if len(parts) >= 4:
        cfg["system"]["dataset"] = parts[0]
        cfg["system"]["model"] = parts[1]
        cfg["algorithm"] = parts[2]
        cfg["method"]["name"] = parts[3]
    return cfg


def run_summary(cfg: dict) -> dict:
    """提取图例所需的实验概要: 数据集/模型/算法/方法层."""
    system = cfg.get("system", {}) or {}
    method_node = cfg.get("method", {})
    if isinstance(method_node, str):  # 兼容 method: "pan" 简写
        method = method_node
    else:
        method = (method_node or {}).get("name", "none")
    return {
        "dataset": system.get("dataset", "unknown"),
        "model": system.get("model", "unknown"),
        "algorithm": str(cfg.get("algorithm", "unknown")).lower(),
        "method": str(method).lower(),
    }


def flatten_config(cfg: dict, prefix: str = "") -> dict:
    """将嵌套配置展平为 {dotted.key: value}, 用于差异对比."""
    flat = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            flat.update(flatten_config(v, key))
        else:
            flat[key] = v
    return flat


def _fmt_value(v) -> str:
    """配置值的紧凑英文表示."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def config_diffs(cfg_a: dict, cfg_b: dict) -> list:
    """返回两次实验配置的差异项 [(dotted_key, value_a, value_b), ...] (按键名排序)."""
    flat_a, flat_b = flatten_config(cfg_a), flatten_config(cfg_b)
    diffs = []
    for key in sorted(set(flat_a) | set(flat_b)):
        va = flat_a.get(key, "<missing>")
        vb = flat_b.get(key, "<missing>")
        if va != vb:
            diffs.append((key, va, vb))
    return diffs


def load_avg_accuracy(result_dir: str):
    """从 CarryLog/client_metrics.xlsx 读取 (时间, 平均准确率) 序列.

    返回: (times: list[float], accs: list[float]) (按时间升序, 已剔除缺失值)
    """
    xlsx_path = os.path.join(result_dir, CARRY_SUBDIR, METRICS_FILENAME)
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(
            f"Metrics file not found: {xlsx_path}\n"
            f"  Please pass an experiment result directory that contains "
            f"{CARRY_SUBDIR}/{METRICS_FILENAME}")

    xl = pd.ExcelFile(xlsx_path)
    # 定位准确率表单: 优先精确匹配 "Accuracy", 否则取名称含 "acc" 的表单
    sheet = None
    for name in xl.sheet_names:
        if str(name).strip().lower() == "accuracy":
            sheet = name
            break
    if sheet is None:
        for name in xl.sheet_names:
            if "acc" in str(name).lower():
                sheet = name
                break
    if sheet is None:
        raise ValueError(
            f"No accuracy sheet found in {xlsx_path}; "
            f"available sheets: {xl.sheet_names}")
    df = xl.parse(sheet)

    # 时间列: 优先 "Time", 否则取首列
    time_col = None
    for col in df.columns:
        if str(col).strip().lower() == "time":
            time_col = col
            break
    if time_col is None:
        time_col = df.columns[0]

    # 平均准确率列: 优先 "AvgAccuracy", 否则名称含 avg+acc 的列,
    # 否则对所有客户端准确率列取均值
    acc_col = None
    for col in df.columns:
        if str(col).strip().lower() == "avgaccuracy":
            acc_col = col
            break
    if acc_col is None:
        for col in df.columns:
            low = str(col).lower()
            if "avg" in low and "acc" in low:
                acc_col = col
                break
    if acc_col is None:
        client_cols = [c for c in df.columns
                       if str(c).lower().startswith("client")
                       and "acc" in str(c).lower()]
        if not client_cols:
            raise ValueError(
                f"No average/client accuracy column found in sheet '{sheet}'; "
                f"columns: {df.columns.tolist()}")
        acc = df[client_cols].mean(axis=1)
    else:
        acc = df[acc_col]

    out = pd.DataFrame({
        "time": pd.to_numeric(df[time_col], errors="coerce"),
        "acc": pd.to_numeric(acc, errors="coerce"),
    }).dropna().sort_values("time").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"No valid (time, accuracy) rows in sheet '{sheet}' of {xlsx_path}")
    return out["time"].tolist(), out["acc"].tolist()


def build_labels(name_a: str, name_b: str,
                 sum_a: dict, sum_b: dict, diffs: list):
    """构造图例文本: 两次实验概要 + 配置差异项 (全英文)."""
    def _run_label(tag, name, s):
        return (f"Run {tag}: {name}\n"
                f"  Dataset: {s['dataset']}\n"
                f"  Model: {s['model']}\n"
                f"  Algorithm: {s['algorithm']}\n"
                f"  Method: {s['method']}")

    label_a = _run_label("A", name_a, sum_a)
    label_b = _run_label("B", name_b, sum_b)

    lines = ["Config Differences (A vs B):"]
    if diffs:
        for key, va, vb in diffs[:MAX_DIFF_ITEMS]:
            lines.append(f"  {key}: {_fmt_value(va)} vs {_fmt_value(vb)}")
        if len(diffs) > MAX_DIFF_ITEMS:
            lines.append(f"  ... and {len(diffs) - MAX_DIFF_ITEMS} more item(s)")
    else:
        lines.append("  (none)")
    label_diff = "\n".join(lines)
    return label_a, label_b, label_diff


def main():
    args = parse_args()
    dir_a = os.path.abspath(args.dir_a)
    dir_b = os.path.abspath(args.dir_b)
    for d in (dir_a, dir_b):
        if not os.path.isdir(d):
            raise SystemExit(f"Directory not found: {d}")

    cfg_a = load_run_config(dir_a)
    cfg_b = load_run_config(dir_b)
    sum_a, sum_b = run_summary(cfg_a), run_summary(cfg_b)
    diffs = config_diffs(cfg_a, cfg_b)

    time_a, acc_a = load_avg_accuracy(dir_a)
    time_b, acc_b = load_avg_accuracy(dir_b)

    name_a = os.path.basename(os.path.normpath(dir_a))
    name_b = os.path.basename(os.path.normpath(dir_b))
    label_a, label_b, label_diff = build_labels(name_a, name_b, sum_a, sum_b, diffs)

    # --- 绘图 ---
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.plot(time_a, acc_a, color=COLOR_A, linewidth=1.8, label=label_a)
    ax.plot(time_b, acc_b, color=COLOR_B, linewidth=1.8, label=label_b)
    ax.set_xlabel("Simulation Time (s)", fontsize=12)
    ax.set_ylabel("Average Test Accuracy", fontsize=12)
    ax.set_title("Average Test Accuracy over Simulation Time", fontsize=14)
    ax.grid(alpha=0.3)

    # --- 图例置于图右侧 (图外布局) ---
    # 依据最长图例行估算所需宽度, 自适应预留右侧空间, 避免遮挡曲线图
    legend_lines = (label_a + "\n" + label_b + "\n" + label_diff).split("\n")
    max_chars = max(len(line) for line in legend_lines)
    fig_w = fig.get_size_inches()[0]
    legend_w_in = max_chars * 0.062 + 0.4  # fontsize 8 时每字符约 0.062 英寸
    right = 1.0 - min(0.55, max(0.28, legend_w_in / fig_w))
    fig.subplots_adjust(left=0.07, right=right, top=0.93, bottom=0.10)

    handles = [
        plt.Line2D([], [], color=COLOR_A, linewidth=1.8),
        plt.Line2D([], [], color=COLOR_B, linewidth=1.8),
        plt.Line2D([], [], linestyle="none"),  # 差异项无对应曲线
    ]
    fig.legend(handles, [label_a, label_b, label_diff],
               loc="center left", bbox_to_anchor=(right + 0.01, 0.5),
               fontsize=8, frameon=True,
               title="Experiment Comparison", title_fontsize=10,
               labelspacing=1.2, handlelength=2.0)

    # --- 输出 ---
    if args.output:
        out_path = os.path.abspath(args.output)
    else:
        parent = os.path.commonpath([dir_a, dir_b])
        out_path = os.path.join(parent, f"compare_{name_a}_vs_{name_b}.png")
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"[plot] Comparison figure saved: {out_path}")
    print(f"[plot] Run A: {name_a} ({len(time_a)} points, "
          f"final avg acc = {acc_a[-1]:.4f})")
    print(f"[plot] Run B: {name_b} ({len(time_b)} points, "
          f"final avg acc = {acc_b[-1]:.4f})")
    print(f"[plot] Config difference items: {len(diffs)}")
    for key, va, vb in diffs:
        print(f"         {key}: {_fmt_value(va)} (A) vs {_fmt_value(vb)} (B)")


if __name__ == "__main__":
    main()
