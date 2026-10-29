#!/usr/bin/env python3
"""Barrier_anlysis_plot.py — 两种启动方式插值准确率曲线对比工具.

读取两个结果目录中的 barrier_analysis.xlsx, 将两种启动方式的
「插值系数 alpha vs 插值模型准确率」绘制在同一张图上对比.

用法:
  python Barrier_anlysis_plot.py DIR1 DIR2 --time T [--pair A B] [--output OUT] \
                        [--labels L1 L2] [--band {std,sem}]

  DIR1, DIR2 : 两个结果目录 (内部定位 <dir>/CarryLog/barrier_analysis.xlsx,
               否则递归兜底查找).
  --time T   : 对比时刻; 两个目录时间列不严格一致, 各自取最邻近时刻列.
  --pair A B : 指定客户端对 (如 0 2); 给定时直接绘制该客户端对点线图,
               不跨组合统计误差.
  --output   : 输出 PNG 路径 (默认 ./barrier_compare_T<T>.png).
  --labels   : 两方式图例名 (默认取目录 basename).
  --band     : 阴影用标准差 std (默认) 或标准误 sem.
"""
import argparse
import os
import sys

import numpy as np
import openpyxl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Times New Roman 优先; 系统未安装时自动回退 Liberation Serif / DejaVu Serif
# (Liberation Serif 与 Times New Roman 度量兼容, 外观近一致).
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------
# 文件定位与解析
# ---------------------------------------------------------------------
def find_xlsx(result_dir: str) -> str:
    """在结果目录中定位 barrier_analysis.xlsx."""
    cand = os.path.join(result_dir, "CarryLog", "barrier_analysis.xlsx")
    if os.path.exists(cand):
        return cand
    for root, _, files in os.walk(result_dir):
        for f in files:
            if f == "barrier_analysis.xlsx":
                return os.path.join(root, f)
    raise FileNotFoundError(f"未在 {result_dir} 中找到 barrier_analysis.xlsx")


def _parse_sheet(ws) -> tuple:
    """解析单个 sheet.

    Returns:
        alphas: list[float]  (alpha 网格点)
        times : list[float]  (各 Acc_T<t> 时刻)
        curves: dict[float, np.ndarray]  time -> 该时刻各 alpha 的插值准确率
    """
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return [], [], {}
    header = rows[0]
    times = []
    for h in header[1:]:
        if isinstance(h, str) and h.startswith("Acc_T"):
            times.append(float(h[len("Acc_T"):]))
        else:
            times.append(float(str(h).replace("Acc_T", "")))

    alphas = []
    data = []  # 每行: [acc_t0, acc_t1, ...]
    for r in rows[1:]:
        a = r[0]
        if isinstance(a, (int, float)) and not isinstance(a, bool):
            alphas.append(float(a))
            data.append([float(v) for v in r[1:1 + len(times)]])
        else:
            # 遇到汇总行 ('T' / 'acc_barrier') 停止解析数据行
            break

    curves = {}
    for ti, t in enumerate(times):
        curves[t] = np.array([row[ti] for row in data], dtype=float)
    return alphas, times, curves


def _nearest_time(times, time):
    return min(times, key=lambda t: abs(t - time))


def load_dir(path: str, time: float, pair=None) -> dict:
    """加载一个目录的 xlsx.

    pair=None -> 聚合模式: curves.shape=(n_sheets, n_alphas)
    pair=(A,B) -> 单对模式: curves.shape=(1, n_alphas)
    """
    wb = openpyxl.load_workbook(path, data_only=True)
    sheet_names = wb.sheetnames

    if pair is not None:
        A, B = pair
        name_fwd = f"Client{A:05d}_Client{B:05d}"
        name_rev = f"Client{B:05d}_Client{A:05d}"
        if name_fwd in sheet_names:
            sname = name_fwd
        elif name_rev in sheet_names:
            sname = name_rev
        else:
            raise KeyError(
                f"未找到客户端对 ({A},{B}) 对应的表单; 候选应包含 "
                f"{name_fwd} 或 {name_rev}; 实际表单: {sheet_names}")
        alphas, times, curves = _parse_sheet(wb[sname])
        t_star = _nearest_time(times, time)
        return {
            "alphas": alphas,
            "curves": curves[t_star].reshape(1, -1),
            "t_star": t_star,
            "sheet_name": sname,
        }

    # 聚合模式: 跨所有 sheet
    first_alphas, first_times, _ = _parse_sheet(wb[sheet_names[0]])
    t_star = _nearest_time(first_times, time)
    all_alphas = None
    mat_rows = []
    for sname in sheet_names:
        alphas, times, curves = _parse_sheet(wb[sname])
        if all_alphas is None:
            all_alphas = alphas
        t_local = _nearest_time(times, time)
        mat_rows.append(curves[t_local])
    return {
        "alphas": all_alphas,
        "curves": np.vstack(mat_rows),  # (n_sheets, n_alphas)
        "t_star": t_star,
        "sheet_names": sheet_names,
    }


def verify_sheets_match(path1: str, path2: str) -> None:
    """确认两个 xlsx 的 sheet 名集合完全对应, 不一致则报错退出."""
    wb1 = openpyxl.load_workbook(path1, data_only=True)
    wb2 = openpyxl.load_workbook(path2, data_only=True)
    s1, s2 = set(wb1.sheetnames), set(wb2.sheetnames)
    if s1 != s2:
        msg = "两个目录的 xlsx 表单不对应:\n"
        if s1 - s2:
            msg += f"  仅在目录1存在: {sorted(s1 - s2)}\n"
        if s2 - s1:
            msg += f"  仅在目录2存在: {sorted(s2 - s1)}\n"
        sys.exit(msg)
    print(f"[Barrier_anlysis_plot] 表单对应校验通过: 共 {len(s1)} 个客户端组合 sheet")


# ---------------------------------------------------------------------
# Excel 输出
# ---------------------------------------------------------------------
def write_excel(path, d1, d2, labels, band, pair):
    """将两方式的聚合(或单对)结果写出 Excel.

    首列 alpha; 之后每方式依次跟 <label>_Acc 与 <label>_<band>
    (聚合模式有统计量, 单对模式仅 Acc)。另建 meta 表记录各方式取的
    最近邻时刻与样本数。
    """
    a1 = np.array(d1["alphas"], dtype=float)
    a2 = np.array(d2["alphas"], dtype=float)

    def _agg(d):
        c = d["curves"]
        if c.shape[0] > 1:
            mean = c.mean(axis=0)
            std = c.std(axis=0, ddof=1)
            if band == "sem":
                std = std / np.sqrt(c.shape[0])
            return mean, std
        return c[0], None

    m1, s1 = _agg(d1)
    m2, s2 = _agg(d2)
    # 以 d1 的 alpha 为基准, 将 d2 插值对齐 (两工程 alpha 网格通常一致)
    m2a = np.interp(a1, a2, m2)
    s2a = np.interp(a1, a2, s2) if s2 is not None else None
    has_std = (s1 is not None) and (s2 is not None)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "comparison"
    header = ["alpha"]
    for lab in labels:
        header.append(f"{lab}_Acc")
        if has_std:
            header.append(f"{lab}_{band}")
    ws.append(header)
    for i, a in enumerate(a1):
        row = [float(a), float(m1[i])]
        if has_std:
            row.append(float(s1[i]))
        row.append(float(m2a[i]))
        if has_std:
            row.append(float(s2a[i]))
        ws.append(row)

    meta = wb.create_sheet("meta")
    meta.append(["method", "t_star", "n_sheets", "band", "alpha_points"])
    meta.append([labels[0], round(float(d1["t_star"]), 4),
                 int(d1["curves"].shape[0]), band, len(a1)])
    meta.append([labels[1], round(float(d2["t_star"]), 4),
                 int(d2["curves"].shape[0]), band, len(a2)])
    if pair is not None:
        meta.append(["note", f"pair mode: 单客户端对 {pair}, 无跨组合统计量"])
    wb.save(path)
    print(f"[Barrier_anlysis_plot] 已保存 Excel: {path}")


# ---------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------
def plot_compare(dir1, dir2, time, pair, output, labels, band, excel=None) -> None:
    xlsx1 = find_xlsx(dir1)
    xlsx2 = find_xlsx(dir2)
    verify_sheets_match(xlsx1, xlsx2)

    d1 = load_dir(xlsx1, time, pair=pair)
    d2 = load_dir(xlsx2, time, pair=pair)

    fig, ax = plt.subplots(figsize=(8, 5))
    methods = [
        (d1, labels[0], "#1f77b4", "o"),  # 方式1: 蓝, 圆点
        (d2, labels[1], "#d62728", "s"),  # 方式2: 红, 方块
    ]
    for d, label, color, marker in methods:
        alphas = np.array(d["alphas"], dtype=float)
        curves = d["curves"]  # (n_sheets, n_alphas) 或 (1, n_alphas)
        if curves.shape[0] > 1:
            mean = curves.mean(axis=0)
            std = curves.std(axis=0, ddof=1)
            if band == "sem":
                std = std / np.sqrt(curves.shape[0])
            lower = np.maximum(mean - std, 0.0)  # 低于 0 截断
            upper = mean + std
            ax.fill_between(alphas, lower, upper, color=color,
                            alpha=0.2, linewidth=0)
            ax.plot(alphas, mean, color=color, marker=marker, markersize=5,
                    label=f"{label} (t≈{d['t_star']:.2f}, n={curves.shape[0]})")
        else:
            ax.plot(alphas, curves[0], color=color, marker=marker, markersize=5,
                    label=f"{label} (t≈{d['t_star']:.2f})")

    ax.set_xlabel("Alpha (Interpolation Coefficient)")
    ax.set_ylabel("Interpolation Model Accuracy")
    # 无标题
    ax.tick_params(axis="both", direction="in")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_ylim(bottom=0)  # 纵轴范围 >= 0
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"[Barrier_anlysis_plot] 已保存: {output}")

    if excel:
        write_excel(excel, d1, d2, labels, band, pair)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="两种启动方式插值准确率曲线对比工具")
    p.add_argument("dir1", help="结果目录1")
    p.add_argument("dir2", help="结果目录2")
    p.add_argument("--time", type=float, required=True,
                   help="对比时刻 (各目录取最邻近)")
    p.add_argument("--pair", type=int, nargs=2, metavar=("A", "B"),
                   default=None,
                   help="指定客户端对(如 0 2), 直接绘制不统计误差")
    p.add_argument("--output", type=str, default=None, help="输出 PNG 路径")
    p.add_argument("--labels", type=str, nargs=2, metavar=("L1", "L2"),
                   default=None, help="两方式图例名")
    p.add_argument("--band", type=str, choices=["std", "sem"],
                   default="std", help="阴影/Excel 误差列用标准差(std)或标准误(sem)")
    p.add_argument("--excel", type=str, default=None,
                   help="输出 Excel 路径 (默认与 --output 同名 .xlsx)")
    args = p.parse_args()

    def _base(d):
        return os.path.basename(d.rstrip(os.sep))
    labels = args.labels if args.labels else (_base(args.dir1), _base(args.dir2))
    output = args.output if args.output else f"barrier_compare_T{args.time}.png"
    excel = args.excel if args.excel else os.path.splitext(output)[0] + ".xlsx"

    plot_compare(
        args.dir1, args.dir2, args.time,
        tuple(args.pair) if args.pair else None,
        output, labels, args.band, excel,
    )


if __name__ == "__main__":
    main()
