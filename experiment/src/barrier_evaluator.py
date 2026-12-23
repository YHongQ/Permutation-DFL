# src/barrier_evaluator.py
"""准确率壁垒评估记录器.

计算两个客户端模型之间线性插值路径上的准确率壁垒,
用于表征模型间的连通性 (Linear Mode Connectivity).

定义 (逐 alpha 点):
  A_interp(α)  = 插值模型 α·w1 + (1-α)·w2 在测试集上的准确率
  baseline(α)  = α·A(w1) + (1-α)·A(w2)               (线性基线准确率)
  barrier(α)   = 1 - A_interp(α) / baseline(α)
  壁垒标量 B   = max_α barrier(α)  (裁剪到 [0, 1])

输出文件 (存放在 CarryLog/ 下):
  barrier_analysis.xlsx — 每个客户端对一个 Sheet, 宽表:
    alpha | Acc_T<t0> | Acc_T<t1> | ...   (行 = alpha 网格点)
    T     |   t0      |   t1      | ...   (采集时刻行)
    acc_barrier | b0  |   b1      | ...   (各时刻壁垒标量行)

输出图像 (存放在 figures/barrier/ 下):
  每个客户端对:
    <pair>_T<t>.png        — 截至时刻 t 的对比快照 (每个时刻一张, T 后缀, 不覆盖, 全部保留)
    <pair>.png             — 包含所有时刻的最终全量对比图

注意:
  所有壁垒计算参数均在本文件开头内置固化, 配置文件只需 barrier: true/false 开关.
  若配置文件中存在 sub-参数且与内置值不一致, 启动时直接抛异常退出.
"""

import os
import copy
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Tuple, Dict
from openpyxl import Workbook, load_workbook


# =====================================================================
# 内置固化参数 (请勿在配置文件中修改, 仅在程序此处调整)
# =====================================================================

# --- ① 要计算的客户端对 (索引从 0 开始) ---
# 如 [(0, 1), (1, 2), (2, 3)] 表示 A-B, B-C, C-D
BARRIER_PAIRS: List[Tuple[int, int]] = [
    (2, 5), (1, 5), (3, 6), (1, 4), (7, 8),(2,3),(4,6),(0,2),(0,3)
]

# --- ② 线性插值点数 (均匀分布在 [0, 1]) ---
# alpha_steps=7 → [0.0, 0.16667, 0.33333, 0.5, 0.66667, 0.83333, 1.0]
# 注: 下列三个 DFL_BARRIER_* 环境变量仅为无 GPU 的快速 smoke 提供测试口径覆盖,
# 默认数值与正式实验完全一致; 配置文件语义不变 (仍只有 true/false 开关).
BARRIER_ALPHA_STEPS = int(os.environ.get("DFL_BARRIER_ALPHA_STEPS", "15"))

# --- ③ 壁垒计算时的 batch size ---
BARRIER_BATCH_SIZE = 10000

# --- ④ 壁垒采集间隔 (仿真秒) ---
# 每隔此间隔计算一次 (并非每个时刻都计算)
BARRIER_INTERVAL = float(os.environ.get("DFL_BARRIER_INTERVAL", "5"))

# --- ⑤ 壁垒计算使用的 GPU (独立于训练设备) ---
# 在无 CUDA 环境下自动回退到 cpu
BARRIER_DEVICE = "cuda:1"

# --- ⑥ 测试样本数限制 (用于加速评估) ---
# >0: 仅取测试集前 N 个样本评估 (冒烟测试建议设为 1)
# 0:  使用完整测试集评估 (实际实验使用)
BARRIER_MAX_TEST_SAMPLES = int(os.environ.get("DFL_BARRIER_MAX_TEST_SAMPLES", "10000"))

# --- ⑦ 壁垒采集截止时间 (仿真秒) ---
# 模拟时间达到此值后, 所有客户端不再收集准确率壁垒
BARRIER_DEADLINE = 600.0

# --- ⑧ 壁垒可视化间隔 (仿真秒) ---
# 每隔此间隔生成一次插值准确率曲线图 (远大于采集间隔 ④)
BARRIER_VIS_INTERVAL = 30.0

# --- ⑨ 是否启用壁垒可视化 ---
# 开启 barrier 时, 默认按 ⑧ 的间隔出图; 设为 False 可只落盘不出图
BARRIER_VIS_ENABLED = True

# =====================================================================


def validate_barrier_config(analysis_cfg: dict) -> None:
    """校验配置文件中的壁垒参数是否与内置常量一致.

    配置文件只需 barrier: true/false. 若误填了 sub-参数且与内置值不一致,
    则抛出 ValueError 终止程序, 避免隐式覆盖内置参数.

    Args:
        analysis_cfg: config["analysis"] 字典

    Raises:
        ValueError: 配置存在 barrier_* 字段且与内置常量不一致
    """
    if not analysis_cfg.get("barrier", False):
        return  # 未开启壁垒评估, 跳过校验

    expected = {
        "barrier_pairs": [list(p) for p in BARRIER_PAIRS],
        "barrier_alpha_steps": BARRIER_ALPHA_STEPS,
        "barrier_batch_size": BARRIER_BATCH_SIZE,
        "barrier_interval": BARRIER_INTERVAL,
        "barrier_device": BARRIER_DEVICE,
        "barrier_deadline": BARRIER_DEADLINE,
    }
    mismatches = []
    for key, exp_val in expected.items():
        if key in analysis_cfg:
            cfg_val = analysis_cfg[key]
            if cfg_val != exp_val:
                mismatches.append(
                    f"  {key}: config={cfg_val!r} != program={exp_val!r}"
                )
    if mismatches:
        raise ValueError(
            "壁垒参数配置与程序内置值不一致, 请删除配置文件中的 barrier_* 字段 "
            "或修改 barrier_evaluator.py 开头常量.\n不一致项:\n"
            + "\n".join(mismatches)
        )


def _evaluate_model(model: nn.Module, loader: DataLoader,
                    device: torch.device) -> float:
    """评估模型在数据集上的 accuracy."""
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).long()
            out = model(x)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def _interpolate_state_dicts(sd1: dict, sd2: dict, alpha: float) -> dict:
    """线性插值两个 state_dict: w_interp = α·w1 + (1-α)·w2."""
    return {key: alpha * sd1[key] + (1.0 - alpha) * sd2[key] for key in sd1}


class BarrierRecorder:
    """准确率壁垒记录器.

    在指定的时间间隔, 对指定的客户端对计算线性插值路径上的准确率曲线,
    记录到 Excel 文件中 (每个客户端对一个 Sheet, 宽表格式).

    所有参数从本文件开头内置常量读取, 不再从 config 传入.
    """

    def __init__(self, result_dir: str, client_names: List[str]):
        """
        Args:
            result_dir: 结果目录 (CarryLog/ 与 figures/ 在其下创建)
            client_names: 客户端名称列表, 如 ["Client00000", "Client00001", ...]

        内置常量:
            BARRIER_PAIRS, BARRIER_ALPHA_STEPS, BARRIER_BATCH_SIZE,
            BARRIER_INTERVAL, BARRIER_DEVICE
        """
        self._carry_dir = os.path.join(result_dir, "CarryLog")
        os.makedirs(self._carry_dir, exist_ok=True)
        self._path = os.path.join(self._carry_dir, "barrier_analysis.xlsx")
        self._pairs = BARRIER_PAIRS
        self._client_names = client_names
        self._alphas = np.linspace(0.0, 1.0, BARRIER_ALPHA_STEPS)
        self._batch_size = BARRIER_BATCH_SIZE
        # 无 CUDA 环境自动回退到 cpu
        self._device = torch.device(
            BARRIER_DEVICE if torch.cuda.is_available() or "cuda" not in BARRIER_DEVICE else "cpu"
        )
        if "cuda" in BARRIER_DEVICE and not torch.cuda.is_available():
            self._device = torch.device("cpu")
        # 内存历史: pair -> [(t, acc_interp_list, barrier), ...]
        self._history: Dict[Tuple[int, int], List[Tuple[float, List[float], float]]] = {
            pair: [] for pair in self._pairs
        }
        # 可视化输出目录
        self._fig_dir = os.path.join(result_dir, "figures", "barrier")
        self._init_workbook()

    def _init_workbook(self):
        """初始化 Excel: 每个客户端对一个 Sheet, 仅先写 alpha 列."""
        if os.path.exists(self._path):
            return
        wb = Workbook()
        for idx, (i, j) in enumerate(self._pairs):
            sheet_name = f"{self._client_names[i]}_{self._client_names[j]}"
            if idx == 0:
                ws = wb.active
                ws.title = sheet_name
            else:
                ws = wb.create_sheet(sheet_name)
            ws.append(["alpha"])
            for a in self._alphas:
                ws.append([float(a)])
        wb.save(self._path)

    def evaluate(self, clients, testset, current_time: float,
                 logger=None) -> Dict[Tuple[int, int], float]:
        """计算所有客户端对的插值准确率曲线与壁垒标量, 并记录到 Excel.

        Args:
            clients: 客户端列表
            testset: 测试数据集
            current_time: 当前仿真时间
            logger: 可选的日志记录器

        Returns:
            {(i, j): acc_barrier} 字典 (壁垒标量, 维持日志兼容)
        """
        wall_start = time.time()
        # 根据内置常量截取测试集 (冒烟测试可设为 1 加速)
        if BARRIER_MAX_TEST_SAMPLES > 0:
            from torch.utils.data import Subset
            eval_dataset = Subset(testset, list(range(min(
                BARRIER_MAX_TEST_SAMPLES, len(testset)))))
        else:
            eval_dataset = testset
        loader = DataLoader(eval_dataset, batch_size=self._batch_size,
                            shuffle=False, num_workers=0)
        results = {}

        for (i, j) in self._pairs:
            # 获取两个客户端的模型深拷贝 (移到计算设备)
            model1 = copy.deepcopy(clients[i].get_model()).to(self._device)
            model2 = copy.deepcopy(clients[j].get_model()).to(self._device)
            sd1 = copy.deepcopy(model1.state_dict())
            sd2 = copy.deepcopy(model2.state_dict())

            # 端点准确率
            A1 = _evaluate_model(model1, loader, self._device)
            A2 = _evaluate_model(model2, loader, self._device)

            acc_interp_list = []   # 逐 alpha 插值模型准确率
            barrier_ks = []        # 逐 alpha 点 barrier
            temp_model = model1    # 复用 model1 作为模板

            for alpha in self._alphas:
                if alpha == 0.0:
                    A_interp = A2
                elif alpha == 1.0:
                    A_interp = A1
                else:
                    interp_sd = _interpolate_state_dicts(sd1, sd2, float(alpha))
                    temp_model.load_state_dict(interp_sd)
                    A_interp = _evaluate_model(
                        temp_model, loader, self._device)

                acc_interp_list.append(float(A_interp))

                # 逐点壁垒: 1 - A_interp / baseline
                acc_baseline = float(alpha) * A1 + (1.0 - float(alpha)) * A2
                if acc_baseline < 1e-8:
                    bk = 1.0
                else:
                    bk = 1.0 - A_interp / acc_baseline
                barrier_ks.append(bk)

            # 壁垒标量 = 各 alpha 点 barrier 的最大值 (裁剪到 [0, 1])
            acc_barrier = max(0.0, min(1.0, float(max(barrier_ks))))
            results[(i, j)] = acc_barrier

            # 缓存到内存历史 (供 _flush 整体重写宽表)
            self._history[(i, j)].append(
                (float(current_time), acc_interp_list, acc_barrier))

            # 释放 GPU 内存
            model1.cpu()
            model2.cpu()
            del model1, model2, sd1, sd2, temp_model
            if self._device.type == "cuda":
                torch.cuda.empty_cache()

        # 整体重写 Excel 宽表
        self._flush()

        wall_elapsed = time.time() - wall_start
        if logger is not None:
            pairs_str = ", ".join(
                f"{self._client_names[i]}_{self._client_names[j]}: "
                f"B={results[(i, j)]:.6f}"
                for (i, j) in self._pairs)
            logger.info(
                f"[BARRIER] T={current_time:.2f} | {pairs_str} | "
                f"计算耗时 {wall_elapsed:.2f}s",
                extra={"tag": "壁垒评估"},
            )
        return results

    def _flush(self) -> None:
        """整体重写 Excel 宽表 (alpha + 各时刻 Acc_T<t> + T 行 + acc_barrier 行).

        每次采集后调用; alpha 网格小、采集次数有限, 全量重写开销可忽略,
        比按列增量追加更健壮.
        """
        wb = load_workbook(self._path)
        for (i, j), snaps in self._history.items():
            sheet_name = f"{self._client_names[i]}_{self._client_names[j]}"
            if sheet_name in wb.sheetnames:
                del wb[sheet_name]
            ws = wb.create_sheet(sheet_name)

            # 表头: alpha + 各时刻 Acc_T<t>
            header = (
                ["alpha"]
                + [f"Acc_T{round(t, 2)}" for (t, _, _) in snaps]
            )
            ws.append(header)

            # 数据行: 每行一个 alpha 网格点, 各列是该时刻插值模型准确率
            for k, a in enumerate(self._alphas):
                row = [float(a)]
                for (_, acc_list, _) in snaps:
                    row.append(float(acc_list[k]))
                ws.append(row)

            # 汇总行 1: 采集时刻 T
            t_row = ["T"] + [round(t, 2) for (t, _, _) in snaps]
            ws.append(t_row)

            # 汇总行 2: 各时刻壁垒标量 acc_barrier
            b_row = ["acc_barrier"] + [round(b, 6) for (_, _, b) in snaps]
            ws.append(b_row)

        wb.save(self._path)

    def visualize(self, logger=None) -> None:
        """为每个客户端对生成插值准确率曲线图.

        每个采集时刻生成一张「截至该时刻」的对比快照图 (<pair>_T<t>.png),
        T 后缀、独立文件、互不覆盖、全部保留; 另外生成一张包含所有时刻的
        最终全量对比图 (<pair>.png).

        仅当 BARRIER_VIS_ENABLED 为 True 时出图, 由调用方按 BARRIER_VIS_INTERVAL 控制频率.
        """
        if not BARRIER_VIS_ENABLED:
            return
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs(self._fig_dir, exist_ok=True)
        for (i, j), snaps in self._history.items():
            if not snaps:
                continue
            sheet_name = f"{self._client_names[i]}_{self._client_names[j]}"

            # 每个时刻一张「截至该时刻」的对比快照 (保留, T 后缀, 不覆盖)
            for idx, (t, acc_list, _) in enumerate(snaps):
                upto = snaps[:idx + 1]
                fig, ax = plt.subplots(figsize=(8, 5))
                for (tt, al, _) in upto:
                    ax.plot(self._alphas, al, marker="o",
                            markersize=4, label=f"T={tt:.2f}")
                ax.set_xlabel("alpha (interpolation coefficient)")
                ax.set_ylabel("interpolated model accuracy")
                ax.set_title(
                    f"Interpolation Accuracy (up to T={t:.2f}) | {sheet_name}")
                ax.legend(fontsize=8, ncol=2)
                ax.grid(True, alpha=0.3)
                fig.tight_layout()
                save_path = os.path.join(
                    self._fig_dir, f"{sheet_name}_T{round(t, 2)}.png")
                fig.savefig(save_path, dpi=120)
                plt.close(fig)

            # 最终全量对比图 (所有时刻叠加)
            fig, ax = plt.subplots(figsize=(8, 5))
            for (t, acc_list, _) in snaps:
                ax.plot(self._alphas, acc_list, marker="o",
                        markersize=4, label=f"T={t:.2f}")
            ax.set_xlabel("alpha (interpolation coefficient)")
            ax.set_ylabel("interpolated model accuracy")
            ax.set_title(f"Interpolation Accuracy Curve | {sheet_name}")
            ax.legend(fontsize=8, ncol=2)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            save_path = os.path.join(self._fig_dir, f"{sheet_name}.png")
            fig.savefig(save_path, dpi=120)
            plt.close(fig)

        if logger is not None:
            logger.info(
                f"[BARRIER] 已生成 {len(self._history)} 个客户端对的插值准确率曲线图 "
                f"(每时刻 T 后缀快照 + 全量) -> {self._fig_dir}",
                extra={"tag": "壁垒评估"},
            )

    def finalize(self, logger=None) -> None:
        """仿真结束时: 最终落盘 + 统一出图."""
        self._flush()
        self.visualize(logger)
