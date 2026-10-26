# src/aligners/target_selector.py
"""对齐锚点目标选取器 (AnchorSelector).

DIMAT / 推送后对齐场景中, 客户端在合并前需从候选集 {本地 ∪ 邻居} 中选定一个
"锚点" 模型, 将其余候选对齐到该锚点的置换空间后再做权重平均.

本模块把三种 (及扩展) 选取模式统一到同一可切换接口, 由 DimatMerger 通过
build_anchor_selector 按配置 cfg.align_target 分发:
  · local : 锚点恒为本地模型 (论文默认)
  · random: 从 {本地 ∪ 邻居} 均匀分布随机选锚 (种子可复现)
  · medoid: 激活空间几何中位数 —— 选与各候选对齐代价总和最小的候选作锚点
            (无需标签/拓扑, 仅用探针激活, 最代表/最无偏)
  · bfs   : 以 (配置指定或样本最多的) 全局根节点为锚点 (需提供 client_id /
            neighbor_ids / sample_counts 上下文; 根不可达时优雅回退本地)

与既有模式的差异:
  - vs Local : 锚点不再恒为本地, 可动态落到最具代表性的候选
  - vs Random: 确定性、质量驱动, 而非均匀随机
  - vs BFS  : medoid 纯局部、基于模型相似度, 不依赖全局拓扑/中心节点
              (bfs 以全局根节点为锚, 需拓扑/样本上下文)

BFS 在 DFL 主线 (carry.py) 另以 BFSTreeAligner + select_center 的全局 BFS 树
实现 (各节点对齐到父节点), 与 DIMAT 的逐客户端锚点选取范式不同; 此处 bfs 选项
是其 "以根为锚" 的轻量适配, 通过 align_target 配置入口接入 DIMAT.
"""

from typing import Dict, List, Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from .activation_matcher import extract_layer_activations


# ======================================================================
# 可复用: 两两对齐代价
# ======================================================================
def pairwise_alignment_cost(act_i: Dict[str, torch.Tensor],
                           act_j: Dict[str, torch.Tensor]) -> float:
    """两模型在公共可对齐层上的对齐代价 (越小越相似).

    对每层 sim = act_i.T @ act_j, 用 LAP 求最大权和 matched_sum,
    层代价 = -matched_sum, 跨层求和. 因矩阵相同, 方向对称.

    同架构下各层 d_T == d_S, 走 LAP; 异构 (剪枝) 当前未启用, 此处对异构层
    退化为基于通道均值的 Frobenius 代理, 仅用于 medoid 粗选 (不触发 Sinkhorn).
    """
    total = 0.0
    for name in act_i:
        if name not in act_j:
            continue
        a, b = act_i[name], act_j[name]   # (N, d_T), (N, d_S)
        d_t, d_s = a.size(1), b.size(1)
        if d_t != d_s:
            total += float((a.mean(0) - b.mean(0)).norm().item())
            continue
        sim = a.T.float() @ b.float()      # (d_T, d_S)
        cost = -sim.cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost)
        matched_sum = sim[row_ind, col_ind].sum().item()
        total += float(-matched_sum)
    return total


# ======================================================================
# 统一接口
# ======================================================================
class AnchorSelector:
    """对齐锚点选取器抽象基类.

    约定返回值: -1 = 锚点为本地模型; >=0 = 邻居下标.
    与 DimatMerger.align_for_merge 下游 "重组 + 对齐循环" 零改动衔接.
    """

    def select(self, local_model: nn.Module,
               neighbor_models: Sequence[nn.Module],
               probe_input: torch.Tensor,
               *, rng_state: Optional[int] = None,
               **kwargs) -> int:
        raise NotImplementedError


class LocalSelector(AnchorSelector):
    """本地锚点: 恒选本地 (论文默认)."""

    def select(self, local_model, neighbor_models, probe_input,
               *, rng_state=None, **kwargs) -> int:
        return -1


class RandomSelector(AnchorSelector):
    """随机锚点: 从 {本地(-1)} ∪ {邻居 0..n-1} 均匀随机选一.

    种子语义与既有 random 模式一致: rng_state = i_seed*100003 + local_round,
    保证跨进程/重跑可复现且与历史结果一致.
    """

    def select(self, local_model, neighbor_models, probe_input,
               *, rng_state=None, **kwargs) -> int:
        n_nb = len(neighbor_models)
        if n_nb == 0:
            return -1
        if rng_state is None:
            rng_state = 0
        g = torch.Generator().manual_seed(int(rng_state))
        return int(torch.randint(-1, n_nb, (1,), generator=g).item())


class MedoidSelector(AnchorSelector):
    """共识中位数 (medoid) 锚点: 激活空间中与各候选对齐代价总和最小的候选.

    仅依赖候选模型与无标签探针激活, 无需标签/拓扑/邻居 id; 确定性、可复现.
    候选 = [本地] + 邻居; 对各候选提取一次激活, 两两 LAP 代价, 取总代价最小者.
    返回 0 -> -1 (本地), k -> k-1 (邻居下标). 平局取最小索引 (本地在 0 位).
    """

    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device

    def select(self, local_model, neighbor_models, probe_input,
               *, rng_state=None, **kwargs) -> int:
        n_nb = len(neighbor_models)
        if n_nb == 0:
            return -1
        cands = [local_model] + list(neighbor_models)
        probe = probe_input.to(self.device)
        acts = [extract_layer_activations(m.to(self.device).eval(), probe)
                for m in cands]
        n = len(cands)
        total_cost = np.zeros(n)
        # O(n^2) 两两 LAP (仅矩阵乘 + 指派, 不重排权重); 同架构 d_T==d_S
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                total_cost[i] += pairwise_alignment_cost(acts[i], acts[j])
        medoid = int(np.argmin(total_cost))
        return -1 if medoid == 0 else medoid - 1


class BFSSelector(AnchorSelector):
    """以全局根节点为锚点 (BFS 式中心对齐的轻量适配).

    根节点确定:
      - 配置 bfs_root_node >= 0 时直接用;
      - 否则取样本数量最多的节点 (argmax sample_counts).
    再将根映射到候选索引:
      - 根 == 本地 client_id        -> anchor_idx = -1
      - 根 ∈ neighbor_ids           -> 对应邻居下标
      - 根不可达 (非本地且非邻居)    -> 回退本地 (-1) 并告警

    说明: DIMAT 合并只持有 {本地, 邻居} 候选, 故根必须可直达才作锚; 若全局根
    不可达 (稀疏拓扑), 优雅回退本地以保持合并可运行. 若需严格全局 BFS 树对齐,
    仍走 DFL 主线的 BFSTreeAligner.
    """

    def __init__(self, bfs_root_node: int = -1):
        self.bfs_root_node = int(bfs_root_node)

    def select(self, local_model, neighbor_models, probe_input,
               *, rng_state=None, **kwargs) -> int:
        n_nb = len(neighbor_models)
        if n_nb == 0:
            return -1
        client_id = kwargs.get("client_id", None)
        neighbor_ids = kwargs.get("neighbor_ids", None)
        sample_counts = kwargs.get("sample_counts", None)
        logger = kwargs.get("logger", None)

        # 1. 确定根节点
        root = self.bfs_root_node
        if root < 0:
            if not sample_counts:
                if logger is not None:
                    logger.warning(
                        "BFS 锚点缺 sample_counts, 回退本地",
                        extra={"tag": "DIMAT"})
                return -1
            if isinstance(sample_counts, dict):
                root = max(sample_counts, key=lambda k: sample_counts[k])
            else:
                root = int(np.argmax(np.asarray(sample_counts, dtype=float)))

        # 2. 映射根 -> 候选索引
        if client_id is not None and root == client_id:
            return -1
        if neighbor_ids is not None and root in neighbor_ids:
            return int(neighbor_ids.index(root))
        if logger is not None:
            logger.warning(
                f"BFS 根节点 {root} 不在 {{本地,邻居}} 中, 回退本地锚点",
                extra={"tag": "DIMAT"})
        return -1


# ======================================================================
# 工厂
# ======================================================================
def build_anchor_selector(cfg,
                          device: torch.device = torch.device("cpu")
                          ) -> AnchorSelector:
    """按 cfg.align_target 构造对应 AnchorSelector."""
    mode = str(getattr(cfg, "align_target", "local")).lower()
    if mode == "local":
        return LocalSelector()
    if mode == "random":
        return RandomSelector()
    if mode == "medoid":
        return MedoidSelector(device=device)
    if mode == "bfs":
        return BFSSelector(bfs_root_node=int(getattr(cfg, "bfs_root_node", -1)))
    raise ValueError(f"不支持的 align_target: {mode}")
