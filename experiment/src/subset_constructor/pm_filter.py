"""Prototype Margin (PM) 评分 + 两阶段动态筛选.

PM 评分 (Prototype Margin):
  对每个样本 f_i, 计算与所有类别原型的余弦相似度:
    s^+ = sim(f_i, c_{y_i})           # 正类别相似度
    s^- = max_{k≠y_i} sim(f_i, c_k)   # 最相似异类相似度
    PM = s^+ - s^-
  取绝对值 |PM|, 越小越接近类别边界, 价值越高.
  |PM| ≈ 0 : 边界样本, 优先保留
  |PM| 大  : easy sample, 价值低
  不删除任何样本, 全部参与排序.

两阶段筛选 (|PM| 越小越优先):
  1. 均匀优先: 每类取 min(q, |X^k|) 个 |PM| 最小的样本
  2. 评分扩充: 剩余名额从全部剩余样本按 |PM| 升序取
"""

from typing import Dict, Optional
import torch
import numpy as np


def compute_pm_scores(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """计算所有样本的 Prototype Margin 绝对值 |PM|.

    PM = s^+ (正类相似度) - s^- (最相似异类相似度)
    |PM| 越小越接近类别边界, 价值越高.
    使用余弦相似度.

    Args:
        features: (N, d) 样本特征
        labels: (N,) 样本标签
        prototypes: (K, d) 共识原型
        num_classes: K

    Returns:
        scores: (N,) |PM| 分数, 范围 [0, 2]
    """
    N = features.size(0)
    device = features.device

    # 原型有效性
    proto_valid = torch.zeros(num_classes, dtype=torch.bool, device=device)
    for k in range(num_classes):
        proto_valid[k] = prototypes[k].abs().sum() > 0

    # 计算所有样本到所有原型的余弦相似度 (N, K)
    feats_norm = torch.nn.functional.normalize(features, p=2, dim=1)
    proto_norm = torch.zeros_like(prototypes)
    for k in range(num_classes):
        if proto_valid[k]:
            proto_norm[k] = torch.nn.functional.normalize(
                prototypes[k].unsqueeze(0), p=2, dim=1).squeeze(0)
    sim_matrix = feats_norm @ proto_norm.t()  # (N, K)

    # 对每个样本: s^+ = sim(正类), s^- = max(sim(异类))
    scores = torch.zeros(N, device=device)
    for k in range(num_classes):
        mask = (labels == k)
        if mask.sum() == 0:
            continue
        cls_sims = sim_matrix[mask]  # (n_k, K)

        # 正类相似度
        if proto_valid[k]:
            s_pos = cls_sims[:, k]
        else:
            s_pos = torch.zeros(mask.sum().item(), device=device)

        # 最相似异类
        other_mask = proto_valid.clone()
        other_mask[k] = False
        if other_mask.any():
            cls_other_sims = cls_sims[:, other_mask]  # (n_k, K-1_valid)
            s_neg = cls_other_sims.max(dim=1).values
        else:
            s_neg = torch.zeros(mask.sum().item(), device=device)

        pm = s_pos - s_neg
        scores[mask] = pm

    # 取绝对值: |PM| 越小越接近边界
    return scores.abs()


def compute_dynamic_ratios(
    t: int, T: int, rho_0: float, n_i: int,
) -> Dict[str, float]:
    """计算第 t 轮的动态配比.

    ρ(t) = ρ₀ + (1-ρ₀)·t/T       # 总数据比例 (ρ₀ 为自适应初始值)
    D(t) = D_Select(t) = N·ρ(t)  # 总训练量 = 筛选样本数

    Args:
        t: 客户端本地通信轮次
        T: 通信周期长度
        rho_0: 自适应初始比例 ρ₀ⁱ (由标准化熵计算得到)
        n_i: 本地样本总数 N

    Returns:
        dict: {rho, D, D_select}
            - rho: 总数据比例 ρ(t)
            - D: 总训练量 D(t) = D_Select(t)
            - D_select: 筛选样本数 (= D)
    """
    if t <= 0:
        rho = rho_0
    elif t >= T:
        rho = 1.0
    else:
        rho = rho_0 + (1.0 - rho_0) * t / T
    D = int(np.floor(n_i * rho))
    D_select = D
    return {
        "rho": rho,
        "D": D,
        "D_select": D_select,
    }


def two_stage_select(
    features: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    num_classes: int,
    D_select: int,
) -> Dict:
    """两阶段动态筛选: 均匀优先 → 评分扩充.

    |PM| 评分越小越优先 (边界样本价值高). 不删除任何样本.

    Args:
        features: (N, d) 样本特征 (用于维度参考)
        labels: (N,) 样本标签
        scores: (N,) |PM| 分数 (越小越优先)
        num_classes: K
        D_select: 筛选样本预算 D_Select(t)

    Returns:
        dict: {
            selected_idx: (n_sel,) 选中样本在原始 trainset 中的索引,
            stats: {k: {original, base, extra, sel}} 各类统计,
        }
    """
    N = labels.size(0)
    K = num_classes
    device = labels.device

    # 确保 scores 与 labels 同设备
    if scores.device != device:
        scores = scores.to(device)

    # 防御: D_select 不能超过总样本数
    D_select = min(D_select, N)
    if D_select < 0:
        D_select = 0

    # 每类基础均匀筛选数量
    q = D_select // K if K > 0 else 0

    # ===== 第一阶段: 均匀优先筛选 (|PM| 最小的 q 个) =====
    selected_set = set()
    stats = {}
    for k in range(K):
        mask = (labels == k)
        n_k = int(mask.sum().item())
        cls_indices = torch.where(mask)[0]
        cls_scores = scores[mask]
        q_k = min(q, n_k)
        if q_k > 0:
            # |PM| 最小的 q_k 个 (largest=False)
            topk_idx = torch.topk(cls_scores, q_k, largest=False).indices
            base_sel = cls_indices[topk_idx]
            selected_set.update(base_sel.tolist())
        else:
            base_sel = torch.empty(0, dtype=torch.long)
        stats[k] = {"original": n_k, "base": q_k, "extra": 0, "sel": q_k}

    D_base = len(selected_set)
    D_remain = max(0, D_select - D_base)

    # ===== 第二阶段: 评分扩充 (|PM| 最小的 D_remain 个) =====
    if D_remain > 0:
        all_indices = torch.arange(N, device=device)
        selected_tensor = (
            torch.tensor(sorted(selected_set), dtype=torch.long, device=device)
            if selected_set else torch.empty(0, dtype=torch.long, device=device))
        in_selected = torch.zeros(N, dtype=torch.bool, device=device)
        if selected_tensor.numel() > 0:
            in_selected[selected_tensor] = True
        remain_indices = all_indices[~in_selected]
        if remain_indices.numel() > 0:
            remain_scores = scores[remain_indices]
            take_n = min(D_remain, remain_indices.numel())
            # |PM| 最小的 take_n 个
            topk_remain = torch.topk(remain_scores, take_n, largest=False).indices
            extra_sel = remain_indices[topk_remain]
            selected_set.update(extra_sel.tolist())

            # 统计各类额外获得数
            extra_labels = labels[extra_sel]
            for k in range(K):
                n_extra = int((extra_labels == k).sum().item())
                stats[k]["extra"] = n_extra
                stats[k]["sel"] += n_extra

    # 转为 tensor
    if selected_set:
        selected_idx = torch.tensor(sorted(selected_set), dtype=torch.long, device=device)
    else:
        selected_idx = torch.empty(0, dtype=torch.long, device=device)

    return {
        "selected_idx": selected_idx,
        "stats": stats,
    }


def random_select(
    labels: torch.Tensor,
    num_classes: int,
    D_select: int,
    generator: Optional[torch.Generator] = None,
) -> Dict:
    """随机选择 D_select 个样本 (作为 PM 筛选的对照基线).

    与 two_stage_select 返回格式一致, 用于对比实验. 不依赖 PM 评分,
    仅按数量随机不放回抽样. 仍保证每类至少 1 个样本 (若 D_select >= 非空类数).

    Args:
        labels: (N,) 样本标签 (仅用于统计各类数量)
        num_classes: K
        D_select: 筛选样本预算
        generator: 可选 torch.Generator (用于可复现随机性)

    Returns:
        dict: {selected_idx: (n_sel,), stats: {k: {original, base, extra, sel}}}
    """
    N = labels.size(0)
    K = num_classes
    device = labels.device

    # 防御: D_select 不能超过 N, <0 则置 0
    D_select = min(D_select, N)
    if D_select < 0:
        D_select = 0

    # 各类索引
    cls_indices: list = []
    n_per_class: list = []
    for k in range(K):
        idx = torch.where(labels == k)[0]
        cls_indices.append(idx)
        n_per_class.append(int(idx.numel()))
    nonempty_classes = [k for k in range(K) if n_per_class[k] > 0]
    n_nonempty = len(nonempty_classes)

    selected_set: set = set()
    stats = {
        k: {"original": n_per_class[k], "base": 0, "extra": 0, "sel": 0}
        for k in range(K)
    }

    if D_select == 0 or n_nonempty == 0:
        selected_idx = torch.empty(0, dtype=torch.long, device=device)
        return {"selected_idx": selected_idx, "stats": stats}

    # ===== 第一阶段: 每类先取 1 个, 保证类别覆盖 =====
    # 若 D_select < 非空类数, 则随机选 D_select 个类各取 1 个
    if D_select < n_nonempty:
        # 随机选 D_select 个非空类
        perm = torch.randperm(n_nonempty, generator=generator, device=device)
        chosen_classes_idx = perm[:D_select].tolist()
        chosen_classes = [nonempty_classes[i] for i in chosen_classes_idx]
        for k in chosen_classes:
            # 该类随机选 1 个
            local_perm = torch.randperm(n_per_class[k], generator=generator, device=device)
            pick = cls_indices[k][local_perm[0]].item()
            selected_set.add(pick)
            stats[k]["base"] = 1
            stats[k]["sel"] = 1
    else:
        # 每个非空类各取 1 个
        for k in nonempty_classes:
            local_perm = torch.randperm(n_per_class[k], generator=generator, device=device)
            pick = cls_indices[k][local_perm[0]].item()
            selected_set.add(pick)
            stats[k]["base"] = 1
            stats[k]["sel"] = 1

        # ===== 第二阶段: 剩余名额从全部样本中随机不放回抽样 =====
        D_remain = D_select - len(selected_set)
        if D_remain > 0:
            all_indices = torch.arange(N, device=device)
            in_selected = torch.zeros(N, dtype=torch.bool, device=device)
            if selected_set:
                in_selected[torch.tensor(
                    sorted(selected_set), dtype=torch.long, device=device)] = True
            remain_indices = all_indices[~in_selected]
            if remain_indices.numel() > 0:
                take_n = min(D_remain, remain_indices.numel())
                perm = torch.randperm(remain_indices.numel(), generator=generator, device=device)
                extra_sel = remain_indices[perm[:take_n]]
                extra_labels = labels[extra_sel]
                selected_set.update(extra_sel.tolist())
                # 统计各类额外获得数
                for k in range(K):
                    n_extra = int((extra_labels == k).sum().item())
                    stats[k]["extra"] = n_extra
                    stats[k]["sel"] += n_extra

    # 转为 tensor
    if selected_set:
        selected_idx = torch.tensor(sorted(selected_set), dtype=torch.long, device=device)
    else:
        selected_idx = torch.empty(0, dtype=torch.long, device=device)

    return {
        "selected_idx": selected_idx,
        "stats": stats,
    }
