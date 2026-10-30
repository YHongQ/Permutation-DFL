# src/channel_alignment.py
"""通道对齐率分析记录器.

针对选定客户端之间、指定某一层、同一输入样本, 计算两客户端之间的
「通道相似度占比 / 通道对齐率」:

  对样本 s、客户端对 (i, j), 取两模型在指定层的完整空间激活
  Ai_s, Aj_s ∈ R^{C×H×W}; 逐通道 L2 归一化后
      sim = Ai_norm @ Aj_norm.T ∈ R^{C×C}
  通道对齐率 = mean_a [ argmax_b sim[a, b] == a ]
  (即 C×C 相似矩阵中, 对角元素为行最大值的比例).

相似度采用余弦 (L2 归一化点积); 死通道(全 0)归一化置零避免 NaN.
按字面实现为「原始、有方向 (target=对中第一个客户端)」版本.

输出文件 (存放在 CarryLog/ 下):
  channel_align_analysis.xlsx — 按样本划分 sheet (sheet_name = sample_000 ...):
    第一列 = 采集时间; 其余各列 = 对应客户端组合的占比值;
    最后三列 = 该时刻跨所有客户端对的 均值 / 标准差 / 标准误差.

本文件为独立实现, 其客户端对 / 采集间隔 / 设备 / 截止时间 均从
barrier_evaluator.py 复制常量值 (不 import barrier), 以保证该文件可独立运行.
层名与样本数等任务专属参数写在文件顶部常量区, 便于按实验调整.
"""

import os
import copy
import time
import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Dict, Optional
from openpyxl import Workbook, load_workbook


# =====================================================================
# 从 barrier_evaluator.py 复制的常量 (独立, 不 import; 与壁垒评估保持一致)
# =====================================================================
# ① 要计算的客户端对 (索引从 0 开始), 沿用置换实验用于分析的组合配置
CHANNEL_ALIGN_PAIRS: List[Tuple[int, int]] = [
    (2, 5), (1, 5), (3, 6), (1, 4), (7, 8),
    (2, 3), (4, 6), (0, 2), (0, 3),
]

# ② 采集间隔 (仿真秒), 与 barrier 一致
CHANNEL_ALIGN_INTERVAL = 5

# ③ 推理设备 (与 barrier 一致); 无 CUDA 环境自动回退 cpu
CHANNEL_ALIGN_DEVICE = "cuda:1"

# ④ 采集截止时间 (仿真秒), 与 barrier 一致; 模拟时间达到后停止收集
CHANNEL_ALIGN_DEADLINE = 2000.0


# =====================================================================
# 本任务专属常量 (按实验调整, 位置显式, 附不同模型/样本集注释)
# =====================================================================
# 指定层: 必须是一个含空间维度的层 (Conv2d), 才能取得 (N, C, H, W) 完整空间
#   特征图, 进而逐样本构造 C×C 通道相似矩阵. 若对 Conv 层做空间均值池化,
#   C×C 相似矩阵会退化为秩 1, 对齐率恒≈1/C 失去意义.
#
# 不同网络模型层名示例 (用 model.named_modules() 可查看全部可用名):
#   AlexCifarNet        -> "features.0"   (唯一卷积, 输出 64 通道)
#   AlexCifarNetPAN     -> "features.0"   (或该结构下第一个卷积模块名)
#   ResNet_CIFAR        -> "conv1" 或 "layer1.0.conv1"
#   Lenet / MNIST 类    -> "conv1" / "conv2"
# 若填写的层名不存在, 或不是含空间维度的层, 程序会抛错并打印可用 Conv2d 层名列表.
CHANNEL_ALIGN_LAYER = "features.0"

# 参与前向推理的样本数: 取测试集前 N 个样本 (确定性).
# 如需特定样本 / 类别, 改此处数值, 或调整下方 _pick_samples() 的取样逻辑
# (例如按类别均衡取样、或指定固定索引列表).
CHANNEL_ALIGN_SAMPLES = 10


def _resolve_device() -> torch.device:
    """解析计算设备: 优先 CHANNEL_ALIGN_DEVICE, 无 CUDA 时回退 cpu."""
    if "cuda" in CHANNEL_ALIGN_DEVICE and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(CHANNEL_ALIGN_DEVICE)


def _pick_samples(testset, n: int) -> torch.Tensor:
    """取测试集前 n 个样本的输入, 组成 batch Tensor (n, C, H, W)."""
    n = max(1, min(n, len(testset)))
    xs = [testset[k][0] for k in range(n)]
    return torch.stack(xs, dim=0)


def _extract_spatial_activations(model: nn.Module, x: torch.Tensor,
                                 layer_name: str) -> torch.Tensor:
    """用 forward hook 取指定层的完整空间激活 (N, C, H, W) (不池化).

    Args:
        model: 模型 (设为 eval)
        x: 输入 batch (N, C, H, W)
        layer_name: 目标层名 (须存在于 model.named_modules 且输出为 4D 空间张量)

    Returns:
        act: (N, C, H, W) 张量 (已 .cpu())

    Raises:
        KeyError: 层名不存在
        ValueError: 层输出非 4D 空间张量 (语义退化, 无法做逐样本通道对齐)
    """
    model.eval()
    named = dict(model.named_modules())
    if layer_name not in named:
        conv_names = [name for name, m in model.named_modules()
                      if isinstance(m, nn.Conv2d)]
        raise KeyError(
            f"层 '{layer_name}' 不存在于模型中. "
            f"可用 Conv2d 层名示例: {conv_names[:10]}"
        )

    captured: Dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def hook(mod, inp, out):
            captured[name] = out.detach().cpu()
        return hook

    hooks = [named[layer_name].register_forward_hook(make_hook(layer_name))]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in hooks:
            h.remove()

    act = captured[layer_name]
    if act.dim() != 4:
        raise ValueError(
            f"层 '{layer_name}' 输出维度为 {act.dim()}D, 非 4D 空间张量 (N,C,H,W), "
            f"无法计算逐样本通道对齐率. 请指定一个 Conv2d (空间) 层."
        )
    return act


def _channel_alignment_rate(act_i: torch.Tensor,
                           act_j: torch.Tensor) -> float:
    """两客户端在单个样本上的通道对齐率.

    Args:
        act_i, act_j: 同一层、同一样本的空间激活 (C, H, W)
    Returns:
        通道对齐率 ∈ [0, 1]
    """
    # (C, H*W)
    vi = act_i.reshape(act_i.size(0), -1).to(torch.float32)
    vj = act_j.reshape(act_j.size(0), -1).to(torch.float32)
    # 逐通道 L2 归一化 (死通道置零)
    ni = vi / (vi.norm(dim=1, keepdim=True) + 1e-12)
    nj = vj / (vj.norm(dim=1, keepdim=True) + 1e-12)
    # 余弦相似矩阵 (C, C): sim[a,b] = <ni_a, nj_b>
    sim = ni @ nj.t()
    # 对角为行最大值的比例
    argmax_b = sim.argmax(dim=1)                 # (C,)
    diag_match = (argmax_b == torch.arange(sim.size(0))).float()
    return float(diag_match.mean().item())


class ChannelAlignRecorder:
    """通道对齐率记录器.

    在指定的时间间隔, 对指定的客户端对、指定层、选定样本, 计算通道对齐率,
    记录到 Excel 文件中 (按样本分 sheet).
    """

    def __init__(self, result_dir: str, client_names: List[str]):
        """
        Args:
            result_dir: 结果目录 (CarryLog/ 在其下创建)
            client_names: 客户端名称列表, 如 ["Client00000", "Client00001", ...]
        """
        self._carry_dir = os.path.join(result_dir, "CarryLog")
        os.makedirs(self._carry_dir, exist_ok=True)
        self._path = os.path.join(self._carry_dir, "channel_align_analysis.xlsx")
        self._pairs = CHANNEL_ALIGN_PAIRS
        self._client_names = client_names
        self._layer = CHANNEL_ALIGN_LAYER
        self._num_samples = CHANNEL_ALIGN_SAMPLES
        self._device = _resolve_device()
        # 内存历史: sample_idx -> [(t, {pair_label: rate}), ...]
        self._history: Dict[int, List[Tuple[float, Dict[str, float]]]] = {
            s: [] for s in range(self._num_samples)
        }
        self._pair_labels = [
            f"{client_names[i]}_{client_names[j]}" for (i, j) in self._pairs
        ]
        self._init_workbook()

    def _init_workbook(self):
        """初始化 Excel: 每个样本一个 sheet, 仅先写表头."""
        if os.path.exists(self._path):
            return
        wb = Workbook()
        for s in range(self._num_samples):
            sheet_name = f"sample_{s:03d}"
            if s == 0:
                ws = wb.active
                ws.title = sheet_name
            else:
                ws = wb.create_sheet(sheet_name)
            ws.append(["time"] + list(self._pair_labels) + ["mean", "std", "sem"])
        wb.save(self._path)

    def evaluate(self, clients, testset, current_time: float,
                 logger=None) -> Dict[Tuple[int, int], float]:
        """计算所有客户端对在指定层、各样本上的通道对齐率, 并记录到 Excel.

        Args:
            clients: 客户端列表
            testset: 测试数据集
            current_time: 当前仿真时间
            logger: 可选的日志记录器

        Returns:
            {(i, j): mean_rate} 字典 (跨样本均值, 维持日志兼容)
        """
        wall_start = time.time()

        # 参与前向的样本输入 (N, C, H, W)
        sample_inputs = _pick_samples(testset, self._num_samples).to(self._device)

        # 仅对出现在任意客户端对中的客户端各前向一次, 缓存该层激活
        involved = set()
        for (i, j) in self._pairs:
            involved.add(i)
            involved.add(j)
        per_client_act: Dict[int, torch.Tensor] = {}
        for c in involved:
            model = copy.deepcopy(clients[c].get_model()).to(self._device)
            act = _extract_spatial_activations(model, sample_inputs, self._layer)
            per_client_act[c] = act  # (N, C, H, W), 已 .cpu()
            model.cpu()
            del model
            if self._device.type == "cuda":
                torch.cuda.empty_cache()

        # 逐对、逐样本计算对齐率
        results: Dict[Tuple[int, int], float] = {}
        # 本时刻各对的占比 (按样本): {pair_label: [rate_s0, rate_s1, ...]}
        pair_rate_this_time: Dict[str, List[float]] = {
            lab: [] for lab in self._pair_labels
        }
        for idx, (i, j) in enumerate(self._pairs):
            act_i = per_client_act[i]
            act_j = per_client_act[j]
            pair_rates_per_sample = [
                _channel_alignment_rate(act_i[s], act_j[s])
                for s in range(self._num_samples)
            ]
            results[(i, j)] = float(np.mean(pair_rates_per_sample))
            pair_rate_this_time[self._pair_labels[idx]] = pair_rates_per_sample

        # 将本时刻各样本的各对占比写入历史 (每个样本一条记录)
        for s in range(self._num_samples):
            row_pairs = {lab: pair_rate_this_time[lab][s]
                         for lab in self._pair_labels}
            self._history[s].append((float(current_time), row_pairs))

        # 整体重写 Excel
        self._flush()

        wall_elapsed = time.time() - wall_start
        if logger is not None:
            pairs_str = ", ".join(
                f"{self._pair_labels[idx]}: {results[(i, j)]:.4f}"
                for idx, (i, j) in enumerate(self._pairs))
            logger.info(
                f"[CHANNEL_ALIGN] T={current_time:.2f} | layer={self._layer} | "
                f"{pairs_str} | 计算耗时 {wall_elapsed:.2f}s",
                extra={"tag": "通道对齐率"},
            )
        return results

    def _flush(self) -> None:
        """整体重写 Excel (按样本分 sheet; 第一列 time, 其后各对, 末三列 mean/std/sem)."""
        wb = load_workbook(self._path)
        k = len(self._pairs)
        for s in range(self._num_samples):
            sheet_name = f"sample_{s:03d}"
            if sheet_name in wb.sheetnames:
                del wb[sheet_name]
            ws = wb.create_sheet(sheet_name)
            ws.append(["time"] + list(self._pair_labels) + ["mean", "std", "sem"])
            for (t, row_pairs) in self._history[s]:
                rates = [row_pairs[lab] for lab in self._pair_labels]
                arr = np.array(rates, dtype=float)
                if k > 1:
                    mean = float(arr.mean())
                    std = float(arr.std(ddof=1))
                    sem = std / np.sqrt(k)
                else:
                    mean = float(arr.mean())
                    std = 0.0
                    sem = 0.0
                ws.append(
                    [round(t, 4)]
                    + [round(r, 6) for r in rates]
                    + [round(mean, 6), round(std, 6), round(sem, 6)]
                )
        wb.save(self._path)

    def finalize(self, logger=None) -> None:
        """仿真结束时最终落盘."""
        self._flush()
        if logger is not None:
            logger.info(
                f"[CHANNEL_ALIGN] 已生成 {self._num_samples} 个样本 sheet 的通道对齐率分析 "
                f"-> {self._path}",
                extra={"tag": "通道对齐率"},
            )
