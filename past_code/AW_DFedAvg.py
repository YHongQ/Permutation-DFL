"""
AW-DFedAvg 自适应加权聚合模块
=============================
基于 adaptive-weighted-aggregation-dfl.md 方案实现：
  1. Metropolis-Hastings 混合矩阵谱隙计算
  2. 阶段切换中点 t_0 计算
  3. 标签分布统计
  4. 四因子计算：阶段感知、样本数量、父节点对齐方向、数据分布相似度
  5. Min-max 归一化 + 加权乘法融合 + Softmax
  6. DFedAvg 等权对比权重
"""

import numpy as np
import torch
from typing import List, Dict, Optional, Tuple


# ==================== 初始化阶段 ====================

def compute_spectral_gap(adj_matrix: np.ndarray) -> float:
    """
    计算 Metropolis-Hastings 混合矩阵 W 的谱隙 ρ
    
    步骤:
    1. 计算各节点度数 d_i = Σ_j A_ij
    2. 构建 W: W_ij = 1/(max(d_i,d_j)+1)  (i≠j, A_ij=1)
                    W_ii = 1 - Σ_{k≠i} W_ik
    3. 计算 W 的特征值，降序排列
    4. ρ = 1 - max(|λ_2|, |λ_N|)
    
    :param adj_matrix: 邻接矩阵 (N×N)
    :return: 谱隙 ρ ∈ [0, 1]
    """
    N = adj_matrix.shape[0]
    degrees = np.sum(adj_matrix, axis=1)
    W = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j and adj_matrix[i, j] == 1:
                W[i, j] = 1.0 / (max(degrees[i], degrees[j]) + 1)
    for i in range(N):
        W[i, i] = 1.0 - np.sum(W[i, :])
    eigvals = np.real(np.linalg.eigvals(W))
    eigvals = np.sort(eigvals)[::-1]
    lambda_2 = eigvals[1] if len(eigvals) > 1 else 0.0
    lambda_N = eigvals[-1]
    rho = 1.0 - max(abs(lambda_2), abs(lambda_N))
    return float(rho)


def compute_phase_midpoint(total_rounds: int, spectral_gap: float) -> float:
    """
    计算阶段切换中点 t_0 = T * (0.7 - 0.4 * ρ)
    
    :param total_rounds: 总训练轮数 T
    :param spectral_gap: 谱隙 ρ
    :return: 阶段切换中点 t_0
    """
    return total_rounds * (0.7 - 0.4 * spectral_gap)


def compute_label_distribution(trainset, num_classes: int) -> np.ndarray:
    """
    统计训练集的标签分布（C维向量）
    
    :param trainset: PyTorch Dataset
    :param num_classes: 类别数量
    :return: p_i ∈ R^C, sum(p_i) = 1
    """
    counts = np.zeros(num_classes)
    if trainset is None:
        return np.ones(num_classes) / num_classes
    for _, label in trainset:
        if isinstance(label, torch.Tensor):
            label = label.item()
        counts[int(label)] += 1
    total = counts.sum()
    if total > 0:
        return counts / total
    return np.ones(num_classes) / num_classes


# ==================== 每轮聚合阶段 ====================

def compute_phase_aware_factor(
    k_is_self: bool,
    t: float,
    t_0: float,
    T: int,
    num_neighbors: int,
    w_self_init: float = 0.8,
    w_self_min: float = 0.2
) -> float:
    """
    计算阶段感知因子 f_phase(k)
    
    对 self:  f = |N(i)| * w_target / (1 - w_target)
              w_target = w_min + (w_init - w_min) / (1 + exp(γ*(t - t_0)))
    对 neighbor: f = 1.0
    
    :param k_is_self: 是否为自身候选
    :param t: 当前轮次
    :param t_0: 阶段切换中点
    :param T: 总轮数
    :param num_neighbors: 邻居数量 |N(i)|
    :param w_self_init: 初始自权重
    :param w_self_min: 最终自权重
    :return: f_phase(k)
    """
    if not k_is_self:
        return 1.0
    gamma = 10.0 / max(T, 1)
    w_target = w_self_min + (w_self_init - w_self_min) / (1.0 + np.exp(gamma * (t - t_0)))
    # 防止除零
    denom = max(1.0 - w_target, 1e-8)
    return num_neighbors * w_target / denom


def compute_sample_size_factor(
    n_k: int,
    n_max: int,
    alpha: float = 0.5
) -> float:
    """
    计算样本数量因子 f_sample(k) = (n_k / n_max)^α
    
    :param n_k: 候选k的样本数
    :param n_max: 候选集中最大样本数
    :param alpha: 平滑指数
    :return: f_sample(k)
    """
    if n_max <= 0:
        return 1.0
    return (n_k / n_max) ** alpha


def _flatten_state_dict(state_dict: dict) -> torch.Tensor:
    """将模型 state_dict 的所有参数展平为一维向量（CPU上）"""
    tensors = []
    for key, param in state_dict.items():
        tensors.append(param.detach().cpu().flatten().float())
    return torch.cat(tensors)


def _flatten_model_delta(theta_k: dict, v_i: torch.Tensor) -> torch.Tensor:
    """
    计算候选模型相对于self的展平差分向量
    
    :param theta_k: 候选k的模型 state_dict
    :param v_i: 自身模型展平向量
    :return: d_k = flatten(θ_k) - v_i
    """
    v_k = _flatten_state_dict(theta_k)
    return v_k - v_i


def compute_parent_alignment_factor_from_delta(
    d_k: torch.Tensor,
    d_parent: torch.Tensor,
    kappa: float = 1.5
) -> float:
    """
    计算父节点对齐方向因子（使用预计算的差分向量）
    
    cos = ⟨d_k, d_parent⟩ / (||d_k|| * ||d_parent|| + 1e-8)
    f = exp(κ * cos)
    
    :param d_k: flatten(θ_k) - flatten(θ_i)
    :param d_parent: flatten(θ_parent) - flatten(θ_i)
    :param kappa: 方向增强强度
    :return: f_align(k|i)
    """
    dot = torch.dot(d_k, d_parent)
    norm_k = torch.norm(d_k)
    norm_p = torch.norm(d_parent)
    
    cos_val = dot / (norm_k * norm_p + 1e-8)
    cos_val = torch.clamp(cos_val, -1.0, 1.0)
    
    return float(np.exp(kappa * cos_val.item()))


def compute_distribution_similarity_factor(
    p_i: np.ndarray,
    p_k: np.ndarray,
    k_is_self: bool
) -> float:
    """
    计算数据分布相似度因子 f_dist(k, i)
    
    JS(p_i || p_k) = 0.5 * KL(p_i||m) + 0.5 * KL(p_k||m), m = (p_i + p_k)/2
    f = exp(-JS)
    
    :param p_i: 自身标签分布
    :param p_k: 候选k的标签分布
    :param k_is_self: 是否为自身
    :return: f_dist(k, i)
    """
    if k_is_self:
        return 1.0
    
    # 防止 log(0)
    eps = 1e-10
    p_i_safe = np.clip(p_i, eps, 1.0)
    p_k_safe = np.clip(p_k, eps, 1.0)
    
    m = (p_i_safe + p_k_safe) / 2.0
    
    kl_i = np.sum(p_i_safe * np.log(p_i_safe / m))
    kl_k = np.sum(p_k_safe * np.log(p_k_safe / m))
    js = 0.5 * kl_i + 0.5 * kl_k
    
    return float(np.exp(-js))


def minmax_normalize(
    values: np.ndarray,
    epsilon: float = 0.01
) -> np.ndarray:
    """
    Min-max 归一化到 [ε, 1]
    
    v_norm = ε + (1-ε) * (v - v_min) / (v_max - v_min + 1e-8)
    
    :param values: 原始值数组
    :param epsilon: 归一化下限
    :return: 归一化后的值数组
    """
    v_min = np.min(values)
    v_max = np.max(values)
    if v_max - v_min < 1e-8:
        return np.ones_like(values)
    return epsilon + (1.0 - epsilon) * (values - v_min) / (v_max - v_min + 1e-8)


def compute_dfedavg_weights(
    n_self: int,
    n_neighbors: List[int]
) -> np.ndarray:
    """
    计算标准 DFedAvg 的样本数加权权重（用于对比）
    
    w_k = n_k / Σ n_m
    
    :param n_self: 自身样本数
    :param n_neighbors: 邻居样本数列表
    :return: 权重数组 [w_self, w_n1, w_n2, ...]
    """
    all_n = [n_self] + list(n_neighbors)
    total = sum(all_n)
    if total == 0:
        n_total = len(all_n)
        return np.ones(n_total) / n_total
    return np.array([n / total for n in all_n])


def compute_adaptive_weights(
    candidate_models: List[dict],
    self_state_dict: dict,
    parent_state_dict: Optional[dict],
    t: float,
    t_0: float,
    T: int,
    p_self: np.ndarray,
    alphas: Optional[dict] = None,
    kappa: float = 1.5,
    epsilon: float = 0.01,
    w_self_init: float = 0.8,
    w_self_min: float = 0.2,
    verbose: bool = True
) -> Tuple[np.ndarray, dict]:
    """
    完整的自适应权重计算流程
    
    :param candidate_models: 候选列表，每个元素为 dict:
        {"state_dict": ..., "is_self": bool, "n": int, "p": np.ndarray, "name": str}
    :param self_state_dict: 自身模型 state_dict
    :param parent_state_dict: 父节点模型 state_dict (None表示无父节点)
    :param t: 当前轮次
    :param t_0: 阶段切换中点
    :param T: 总轮数
    :param p_self: 自身标签分布
    :param alphas: 各因子指数 {"phase": 1.0, "sample": 0.5, "align": 0.4, "dist": 0.2}
    :param kappa: 对齐方向强度
    :param epsilon: 归一化下限
    :param w_self_init: 初始自权重
    :param w_self_min: 最终自权重
    :param verbose: 是否打印详细因子值
    :return: (weights数组, debug_info字典)
    """
    if alphas is None:
        alphas = {"phase": 1.0, "sample": 0.5, "align": 0.4, "dist": 0.2}
    
    K = len(candidate_models)
    num_neighbors = K - 1  # 排除self
    parent_is_none = (parent_state_dict is None)
    
    # 计算各候选的样本量最大值
    n_max = max(c["n"] for c in candidate_models)
    
    # 预计算展平向量（避免重复flatten导致内存溢出）
    v_i = _flatten_state_dict(self_state_dict)  # self展平向量
    d_parent = None
    if not parent_is_none:
        v_parent = _flatten_state_dict(parent_state_dict)
        d_parent = v_parent - v_i
        del v_parent  # 释放中间变量
    
    # 计算各候选的4个因子原始值
    f_phase_raw = np.zeros(K)
    f_sample_raw = np.zeros(K)
    f_align_raw = np.zeros(K)
    f_dist_raw = np.zeros(K)
    
    for idx, cand in enumerate(candidate_models):
        f_phase_raw[idx] = compute_phase_aware_factor(
            cand["is_self"], t, t_0, T, num_neighbors,
            w_self_init, w_self_min
        )
        f_sample_raw[idx] = compute_sample_size_factor(
            cand["n"], n_max, 0.5
        )
        # 对齐因子：使用预计算的差分向量
        if cand["is_self"] or parent_is_none:
            f_align_raw[idx] = 1.0
        else:
            d_k = _flatten_model_delta(cand["state_dict"], v_i)
            f_align_raw[idx] = compute_parent_alignment_factor_from_delta(d_k, d_parent, kappa)
            del d_k  # 立即释放
        f_dist_raw[idx] = compute_distribution_similarity_factor(
            p_self, cand["p"], cand["is_self"]
        )
    
    # 量纲归一化
    f_phase_norm = minmax_normalize(f_phase_raw, epsilon)
    f_sample_norm = minmax_normalize(f_sample_raw, epsilon)
    f_align_norm = minmax_normalize(f_align_raw, epsilon)
    f_dist_norm = minmax_normalize(f_dist_raw, epsilon)
    
    # 加权乘法融合
    s = np.ones(K)
    s *= (f_phase_norm ** alphas.get("phase", 1.0))
    s *= (f_sample_norm ** alphas.get("sample", 0.5))
    s *= (f_align_norm ** alphas.get("align", 0.4))
    s *= (f_dist_norm ** alphas.get("dist", 0.2))
    
    # Softmax 归一化
    total_s = np.sum(s)
    if total_s < 1e-15:
        weights = np.ones(K) / K
    else:
        weights = s / total_s
    
    # 构建调试信息
    debug_info = {
        "candidates": [c["name"] for c in candidate_models],
        "n_values": [c["n"] for c in candidate_models],
        "f_phase_raw": f_phase_raw.tolist(),
        "f_sample_raw": f_sample_raw.tolist(),
        "f_align_raw": f_align_raw.tolist(),
        "f_dist_raw": f_dist_raw.tolist(),
        "f_phase_norm": f_phase_norm.tolist(),
        "f_sample_norm": f_sample_norm.tolist(),
        "f_align_norm": f_align_norm.tolist(),
        "f_dist_norm": f_dist_norm.tolist(),
        "scores": s.tolist(),
        "weights": weights.tolist(),
    }
    
    if verbose:
        _print_factor_table(debug_info, t, alphas)
    
    # 清理展平向量
    del v_i
    if d_parent is not None:
        del d_parent
    
    return weights, debug_info


def _print_factor_table(debug_info: dict, t: float, alphas: dict):
    """
    打印每轮的各因子值和权重表格
    
    :param debug_info: 调试信息字典
    :param t: 当前轮次
    :param alphas: 因子指数
    """
    names = debug_info["candidates"]
    K = len(names)
    
    print(f"\n{'='*80}")
    print(f"  AW-DFedAvg 权重计算详情 (Round {t:.0f})")
    print(f"{'='*80}")
    
    # 表头
    header = f"{'Candidate':<16s} {'n':>6s} | {'f_phase':>10s} {'f_sample':>10s} {'f_align':>10s} {'f_dist':>10s} | {'score':>10s} {'weight':>10s}"
    print(header)
    print("-" * 80)
    
    for idx in range(K):
        name = names[idx]
        n_val = debug_info["n_values"][idx]
        f_phase = debug_info["f_phase_raw"][idx]
        f_sample = debug_info["f_sample_raw"][idx]
        f_align = debug_info["f_align_raw"][idx]
        f_dist = debug_info["f_dist_raw"][idx]
        score = debug_info["scores"][idx]
        weight = debug_info["weights"][idx]
        
        # 标记self
        display_name = f"{name}(self)" if idx == 0 else name
        
        print(f"{display_name:<16s} {n_val:>6d} | "
              f"{f_phase:>10.4f} {f_sample:>10.4f} {f_align:>10.4f} {f_dist:>10.4f} | "
              f"{score:>10.6f} {weight:>10.4f}")
    
    print("-" * 80)
    print(f"  因子指数: α_phase={alphas.get('phase',1.0):.1f} "
          f"α_sample={alphas.get('sample',0.5):.1f} "
          f"α_align={alphas.get('align',0.4):.1f} "
          f"α_dist={alphas.get('dist',0.2):.1f}")
    print(f"{'='*80}\n")


def print_dfedavg_comparison(
    n_self: int,
    n_neighbors: List[int],
    neighbor_names: List[str],
    self_name: str,
    t: float
):
    """
    打印 DFedAvg 对比权重表
    
    :param n_self: 自身样本数
    :param n_neighbors: 邻居样本数列表
    :param neighbor_names: 邻居名称列表
    :param self_name: 自身名称
    :param t: 当前轮次
    """
    dfedavg_w = compute_dfedavg_weights(n_self, n_neighbors)
    
    print(f"{'='*80}")
    print(f"  DFedAvg 对比权重 (Round {t:.0f}) — 按样本数加权")
    print(f"{'='*80}")
    
    header = f"{'Candidate':<16s} {'n':>6s} | {'DFedAvg_weight':>15s}"
    print(header)
    print("-" * 50)
    
    # self
    print(f"{self_name + '(self)':<16s} {n_self:>6d} | {dfedavg_w[0]:>15.4f}")
    # neighbors
    for i, (name, n_val) in enumerate(zip(neighbor_names, n_neighbors)):
        print(f"{name:<16s} {n_val:>6d} | {dfedavg_w[i+1]:>15.4f}")
    
    print(f"{'='*80}\n")