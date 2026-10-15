# src/barrier_evaluator.py
"""准确率壁垒评估记录器.

计算两个客户端模型之间线性插值路径上的准确率壁垒,
用于表征模型间的连通性 (Linear Mode Connectivity).

定义:
  B_acc(w1, w2) = max_α [ 1 - A(α·w1 + (1-α)·w2) / (α·A(w1) + (1-α)·A(w2)) ]

输出文件 (存放在 CarryLog/ 下):
  barrier_analysis.xlsx — 每个客户端对一个 Sheet, 宽表:
    Time | Acc_Barrier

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
BARRIER_ALPHA_STEPS = 10

# --- ③ 壁垒计算时的 batch size ---
BARRIER_BATCH_SIZE = 10000

# --- ④ 壁垒采集间隔 (仿真秒) ---
# 每隔此间隔计算一次 (并非每个时刻都计算)
BARRIER_INTERVAL = 5

# --- ⑤ 壁垒计算使用的 GPU (独立于训练设备) ---
# 在无 CUDA 环境下自动回退到 cpu
BARRIER_DEVICE = "cuda:1"

# --- ⑥ 测试样本数限制 (用于加速评估) ---
# >0: 仅取测试集前 N 个样本评估 (冒烟测试建议设为 1)
# 0:  使用完整测试集评估 (实际实验使用)
BARRIER_MAX_TEST_SAMPLES = 10000

# --- ⑦ 壁垒采集截止时间 (仿真秒) ---
# 模拟时间达到此值后, 所有客户端不再收集准确率壁垒
BARRIER_DEADLINE = 600.0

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

    在指定的时间间隔, 对指定的客户端对计算线性插值路径上的壁垒值,
    记录到 Excel 文件中 (每个客户端对一个 Sheet).

    所有参数从本文件开头内置常量读取, 不再从 config 传入.
    """

    def __init__(self, result_dir: str, client_names: List[str]):
        """
        Args:
            result_dir: 结果目录 (CarryLog/ 在其下创建)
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
        self._init_workbook()

    def _init_workbook(self):
        """初始化 Excel: 每个客户端对一个 Sheet."""
        if os.path.exists(self._path):
            return
        wb = Workbook()
        for idx, (i, j) in enumerate(self._pairs):
            sheet_name = f"{self._client_names[i]}_{self._client_names[j]}"
            headers = ["Time", "Acc_Barrier"]
            if idx == 0:
                ws = wb.active
                ws.title = sheet_name
            else:
                ws = wb.create_sheet(sheet_name)
            ws.append(headers)
        wb.save(self._path)

    def evaluate(self, clients, testset, current_time: float,
                 logger=None) -> Dict[Tuple[int, int], float]:
        """计算所有客户端对的壁垒值并记录到 Excel.

        Args:
            clients: 客户端列表
            testset: 测试数据集
            current_time: 当前仿真时间
            logger: 可选的日志记录器

        Returns:
            {(i, j): acc_barrier} 字典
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

            acc_barriers = []
            temp_model = model1  # 复用 model1 作为模板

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

                acc_baseline = float(alpha) * A1 + (1.0 - float(alpha)) * A2
                if acc_baseline < 1e-8:
                    acc_b = 1.0
                else:
                    acc_b = 1.0 - A_interp / acc_baseline
                acc_barriers.append(acc_b)

            acc_barrier = max(0.0, min(1.0, float(max(acc_barriers))))
            results[(i, j)] = acc_barrier

            # 释放 GPU 内存
            model1.cpu()
            model2.cpu()
            del model1, model2, sd1, sd2, temp_model
            if self._device.type == "cuda":
                torch.cuda.empty_cache()

        # 写入 Excel
        for (i, j), ab in results.items():
            sheet_name = f"{self._client_names[i]}_{self._client_names[j]}"
            row = [float(current_time), float(ab)]
            self._append_to_sheet(sheet_name, row)

        wall_elapsed = time.time() - wall_start
        if logger is not None:
            pairs_str = ", ".join(
                f"{self._client_names[i]}_{self._client_names[j]}: "
                f"A={results[(i, j)]:.6f}"
                for (i, j) in self._pairs)
            logger.info(
                f"[BARRIER] T={current_time:.2f} | {pairs_str} | "
                f"计算耗时 {wall_elapsed:.2f}s",
                extra={"tag": "壁垒评估"},
            )
        return results

    def _append_to_sheet(self, sheet_name: str, row: List):
        wb = load_workbook(self._path)
        if sheet_name not in wb.sheetnames:
            ws = wb.create_sheet(sheet_name)
            ws.append(["Time", "Acc_Barrier"])
        else:
            ws = wb[sheet_name]
        ws.append(row)
        wb.save(self._path)
