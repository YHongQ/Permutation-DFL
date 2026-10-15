# src/aligners/sinkhorn.py
"""Sinkhorn 迭代求解部分最优传输 (Partial OT).

用于异构 mask 下的神经元匹配: 当两模型同层存活神经元数不同时,
用矩形传输矩阵 T ∈ R^{d_A × d_B} 替代方阵置换 P ∈ S_d,
允许部分神经元无匹配 (质量逃逸).

求解: min <T, C> - eps * H(T)   s.t.  T1 <= r,  T^T1 <= c
"""

import torch


def sinkhorn_assignment(cost: torch.Tensor,
                        n_iter: int = 200,
                        eps: float = 0.05,
                        tol: float = 1e-6) -> torch.Tensor:
    """Sinkhorn 迭代求解部分最优传输.

    Args:
        cost: 代价矩阵 (d_A, d_B), 越小越倾向匹配
        n_iter: 最大迭代次数
        eps: 熵正则系数 (越大解越平滑, 越小越逼近 hard assignment)
        tol: 收敛阈值

    Returns:
        T: 传输矩阵 (d_A, d_B), T[i,j] 大表示神经元 i(A) 与 j(B) 匹配
    """
    d_a, d_b = cost.shape
    r = torch.ones(d_a, device=cost.device) / d_a
    c = torch.ones(d_b, device=cost.device) / d_b
    # 数值稳定性: 限制代价范围, 防止 exp 爆炸为 inf
    cost_clamped = torch.clamp(cost, min=-50.0, max=50.0)
    K = torch.exp(-cost_clamped / eps)
    K = torch.clamp(K, min=1e-30, max=1e30)
    u = torch.ones(d_a, device=cost.device) / d_a
    v = torch.ones(d_b, device=cost.device) / d_b
    for _ in range(n_iter):
        u_prev = u.clone()
        Kv = K @ v
        Kv = torch.clamp(Kv, min=1e-30)
        u = r / Kv
        Ku = K.T @ u
        Ku = torch.clamp(Ku, min=1e-30)
        v = c / Ku
        if torch.norm(u - u_prev) < tol:
            break
    T = u.unsqueeze(1) * K * v.unsqueeze(0)
    return T


def sinkhorn_to_permutation(T: torch.Tensor) -> torch.Tensor:
    """将传输矩阵转为硬匹配 (贪心取最大).

    Args:
        T: 传输矩阵 (d_A, d_B)

    Returns:
        match: (d_A,), match[i]=j 表示 A 的神经元 i 匹配 B 的 j; -1=无匹配
    """
    d_a, d_b = T.shape
    match = torch.full((d_a,), -1, dtype=torch.long, device=T.device)
    used_b = torch.zeros(d_b, dtype=torch.bool, device=T.device)
    flat = T.flatten()
    order = torch.argsort(flat, descending=True)
    for idx in order:
        i = idx // d_b
        j = idx % d_b
        if match[i] == -1 and not used_b[j]:
            match[i] = j
            used_b[j] = True
        if (match != -1).all():
            break
    return match
