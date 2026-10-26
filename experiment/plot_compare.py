#!/usr/bin/env python
# plot_compare.py
"""对比任意数量实验输出的「时间-平均准确率」折线图.

用法:
    python plot_compare.py <result_dir> [<result_dir> ...] [-o output.png]

说明:
    - 接受 1 到 n 个实验输出目录 (n>=1), 传入顺序任意;
    - 从各自 CarryLog/client_metrics.xlsx 的准确率表单中读取
      时间列 (Time) 与平均准确率列 (AvgAccuracy);
    - 所有曲线绘制在同一张图中对比, 按时间轴对齐 (各曲线保持各自原始
      时间序列, 不做重采样/插值, 故不会引入数据错位或遗漏);
    - 图例置于图右侧 (图外布局), 说明每个实验的数据集/模型/算法/方法层,
      以及配置参数的差异项; 图与图例中所有文字均为英文;
    - 依据图例行数自适应预留右侧空间, 避免图例遮挡曲线图.

示例:
    python plot_compare.py \
        results/CIFAR10_AlexCifarNet_dfedavg_none_20261017_101959 \
        results/CIFAR10_AlexCifarNet_dsgd_none_20261017_185843 \
        results/CIFAR10_AlexCifarNet_dspodfl_none_20261017_200000
"""

import os
import argparse
from itertools import cycle

import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CARRY_SUBDIR = "CarryLog"
METRICS_FILENAME = "client_metrics.xlsx"

# 曲线配色循环: 起始两个颜色与 src/record.py 保持一致
PALETTE = ["#2E86AB", "#D35400", "#7B2D8B", "#2E8B57",
           "#C0392B", "#1F6F8B", "#8D6E63", "#4B0082"]
# 超出配色数量的曲线复用配色, 但改用不同线型以继续区分
LINESTYLES = ["-", "--", "-.", ":"]

# 图例中最多展示的配置差异项数量 (超出部分折叠为 "... and N more")
MAX_DIFF_ITEMS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare average test accuracy over simulation time "
                    "across one or more experiment result directories.")
    parser.add_argument("dirs", type=str, nargs="+", metavar="result_dir",
                        help="Path(s) to the experiment result directory(ies); "
                             "pass at least one, order is arbitrary")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output image path "
                             "(default: <common parent>/compare_<N>runs.png)")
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


def config_diffs(cfgs: list) -> list:
    """返回各实验配置的差异项 [(dotted_key, [v_run0, v_run1, ...]), ...] (按键名排序).

    每个差异项的取值列表按传入目录顺序给出; 值不全相同的键才算差异项。
    """
    flats = [flatten_config(c) for c in cfgs]
    diffs = []
    for key in sorted(set().union(*[set(f) for f in flats])):
        vals = [f.get(key, "<missing>") for f in flats]
        if len({repr(v) for v in vals}) > 1:
            diffs.append((key, vals))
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


def _run_tags(n: int) -> list:
    """生成实验标签序号: 1..26 -> A..Z, 之后回绕为 AA, AB, ..."""
    tags = []
    for i in range(1, n + 1):
        tag = ""
        x = i
        while x > 0:
            x, rem = divmod(x - 1, 26)
            tag = chr(ord("A") + rem) + tag
        tags.append(tag)
    return tags


def build_labels(names: list, sums: list, diffs: list) -> tuple:
    """构造图例文本: 各实验概要 + 配置差异项 (全英文).

    返回: (run_labels, diff_label); run_labels[i] 对应第 i 个目录。
    """
    tags = _run_tags(len(names))

    def _run_label(tag, name, s):
        return (f"Run {tag}: {name}\n"
                f"  Dataset: {s['dataset']}\n"
                f"  Model: {s['model']}\n"
                f"  Algorithm: {s['algorithm']}\n"
                f"  Method: {s['method']}")

    run_labels = [_run_label(t, nm, s) for t, nm, s in zip(tags, names, sums)]

    order = "[" + ", ".join(tags) + "]"
    lines = [f"Config Differences (order {order}):"]
    if diffs:
        for key, vals in diffs[:MAX_DIFF_ITEMS]:
            shown = " | ".join(f"{t}={_fmt_value(v)}"
                               for t, v in zip(tags, vals))
            lines.append(f"  {key}: {shown}")
        if len(diffs) > MAX_DIFF_ITEMS:
            lines.append(f"  ... and {len(diffs) - MAX_DIFF_ITEMS} more item(s)")
    else:
        lines.append("  (none)")
    return run_labels, "\n".join(lines)


def main():
    args = parse_args()
    dirs = [os.path.abspath(d) for d in args.dirs]
    seen = set()
    for d in dirs:
        if not os.path.isdir(d):
            raise SystemExit(f"Directory not found: {d}")
        real = os.path.realpath(d)
        if real in seen:
            raise SystemExit(f"Duplicate result directory passed: {d}")
        seen.add(real)

    # 目录名去重 (不区分大小写), 避免同名目录导致图例文字完全一致
    tags = _run_tags(len(dirs))
    name_count = {}
    names = []
    for d in dirs:
        base = os.path.basename(os.path.normpath(d))
        n = name_count.get(base.lower(), 0)
        name_count[base.lower()] = n + 1
        names.append(base if n == 0 else f"{base} (#{n + 1})")
    cfgs = [load_run_config(d) for d in dirs]
    sums = [run_summary(c) for c in cfgs]
    diffs = config_diffs(cfgs)

    series = [load_avg_accuracy(d) for d in dirs]

    run_labels, label_diff = build_labels(names, sums, diffs)

    # --- 绘图: 每条曲线保持各自原始时间序列, 不做重采样/插值 ---
    fig, ax = plt.subplots(figsize=(13, 6.5))
    colors = cycle(PALETTE)
    styles = cycle(LINESTYLES)
    for tag, (times, accs), label in zip(tags, series, run_labels):
        ax.plot(times, accs,
                color=next(colors), linestyle=next(styles),
                linewidth=1.8, label=label)
    ax.set_xlabel("Simulation Time (s)", fontsize=12)
    ax.set_ylabel("Average Test Accuracy", fontsize=12)
    ax.set_title("Average Test Accuracy over Simulation Time", fontsize=14)
    ax.grid(alpha=0.3)

    # --- 图例置于图右侧 (图外布局) ---
    # 依据最长图例行估算所需宽度, 自适应预留右侧空间, 避免遮挡曲线图
    legend_lines = ("\n".join(run_labels) + "\n" + label_diff).split("\n")
    max_chars = max(len(line) for line in legend_lines)
    fig_w = fig.get_size_inches()[0]
    legend_w_in = max_chars * 0.062 + 0.4  # fontsize 8 时每字符约 0.062 英寸
    right = 1.0 - min(0.55, max(0.28, legend_w_in / fig_w))
    fig.subplots_adjust(left=0.07, right=right, top=0.93, bottom=0.10)

    handles = [
        plt.Line2D([], [], color=PALETTE[i % len(PALETTE)],
                   linestyle=LINESTYLES[i % len(LINESTYLES)], linewidth=1.8)
        for i in range(len(dirs))
    ]
    handles.append(plt.Line2D([], [], linestyle="none"))  # 差异项无对应曲线
    fig.legend(handles, run_labels + [label_diff],
               loc="center left", bbox_to_anchor=(right + 0.01, 0.5),
               fontsize=8, frameon=True,
               title="Experiment Comparison", title_fontsize=10,
               labelspacing=1.2, handlelength=2.0)

    # --- 输出 ---
    if args.output:
        out_path = os.path.abspath(args.output)
    else:
        parent = os.path.commonpath(dirs)
        if parent in dirs:  # 单个目录时 commonpath 即其本身, 输出到上一级
            parent = os.path.dirname(parent)
        out_path = os.path.join(parent, f"compare_{len(dirs)}runs.png")
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"[plot] Comparison figure saved: {out_path}")
    for tag, name, (times, accs) in zip(tags, names, series):
        print(f"[plot] Run {tag}: {name} ({len(times)} points, "
              f"final avg acc = {accs[-1]:.4f})")
    print(f"[plot] Config difference items: {len(diffs)}")
    for key, vals in diffs:
        shown = " | ".join(f"{t}={_fmt_value(v)}" for t, v in zip(tags, vals))
        print(f"         {key}: {shown}")


if __name__ == "__main__":
    main()
