"""位置编码生成函数 (移植自 FedPAN, 数值完全一致).

参考:
  - 论文: Li et al., "Federated Learning with Position-Aware Neurons", CVPR 2022
    第 3.2 节 Eq.(2)~(5)
  - 源码: FedPAN-main/FedPAN-main/networks/pe_func.py::sin_pe_func

公式 (j = 0,1,...,J-1 为神经元位置索引, 卷积网络中即通道索引):
  PAN+ (add): e_j = A · sin(2π · T · j / J)        ∈ [-A, A]
  PAN◦ (mul): e_j = 1 + A · sin(2π · T · j / J)    ∈ [1-A, 1+A]

其中 T = pe_t (周期), A = pe_alpha (幅度).
T → 0 或 A = 0 时, 位置编码退化为常数 (add 时为 0, mul 时为 1),
即 PAN 退化成普通神经元.
"""

import torch


def sin_pe_func(pe_op: str, pe_t: float, pe_alpha: float,
                pe_ratio: float, n_hidden: int) -> torch.Tensor:
    """生成正弦位置编码 (与 FedPAN 参考实现逐元素一致).

    Args:
        pe_op: 位置编码类型, "add"(PAN+) 或 "mul"(PAN◦)
        pe_t: 周期 T
        pe_alpha: 幅度 A
        pe_ratio: 参与位置编码的通道比例 ∈ (0, 1], 其余通道退化为普通神经元
        n_hidden: 该层神经元/通道数 J

    Returns:
        mask: shape (1, J) 的位置编码
    """
    indx = torch.arange(n_hidden) / n_hidden
    T = pe_t
    mask = torch.sin(2.0 * torch.pi * indx * T)

    if pe_op == "add":
        mask = pe_alpha * mask
    elif pe_op == "mul":
        mask = pe_alpha * mask + 1.0
    else:
        pass

    # 仅前 n 个位置注入位置编码, 其余退化为普通神经元
    n = int(pe_ratio * n_hidden)
    if pe_op == "add":
        mask[n:] = 0.0
    elif pe_op == "mul":
        mask[n:] = 1.0

    return mask.reshape((1, -1))


def build_pe_masks(sizes, pe_op: str, pe_t: float, pe_alpha: float,
                   pe_ratio: float) -> list:
    """为各层生成 (1, C, 1, 1) 形状的卷积位置编码掩码.

    Args:
        sizes: 各层的输出通道数列表, 如 [64, 64]
        pe_op/pe_t/pe_alpha/pe_ratio: 位置编码超参

    Returns:
        masks: list[torch.Tensor], 每个元素 shape (1, C, 1, 1)
    """
    masks = []
    for size in sizes:
        pe = sin_pe_func(
            pe_op=pe_op, pe_t=pe_t, pe_alpha=pe_alpha,
            pe_ratio=pe_ratio, n_hidden=size,
        )
        masks.append(pe.reshape((1, -1, 1, 1)))
    return masks


def build_pe_fc_masks(sizes, pe_op: str, pe_t: float, pe_alpha: float,
                      pe_ratio: float) -> list:
    """为各隐藏 Linear 层生成 (1, J) 形状的位置编码掩码.

    对应官方 MLPPENet 的全连接注入: mask shape (1, J) 广播到 (B, J).
    仅用于隐藏 Linear 层 (输出层不加, 论文约束).

    Args:
        sizes: 各隐藏 Linear 层的输出维度列表, 如 [384, 192]
        pe_op/pe_t/pe_alpha/pe_ratio: 位置编码超参

    Returns:
        masks: list[torch.Tensor], 每个元素 shape (1, J)
    """
    masks = []
    for size in sizes:
        pe = sin_pe_func(
            pe_op=pe_op, pe_t=pe_t, pe_alpha=pe_alpha,
            pe_ratio=pe_ratio, n_hidden=size,
        )
        masks.append(pe.reshape((1, -1)))
    return masks


def apply_pe(hs: torch.Tensor, mask: torch.Tensor, pe_op: str) -> torch.Tensor:
    """把位置编码施加到层的预激活输出上 (卷积/全连接/残差块通用).

    论文定义的位置是 h_l = f(W·h + b + e), 即加在激活函数之前;
    AlexCifarNet 的 Conv2d 与后继 ReLU 是两个独立子层, 因此本函数紧跟
    Conv2d 调用即可保证语义一致; 残差网络中加在 BN 输出上 (Conv→BN→PE→ReLU).

    Args:
        hs: 层输出 (B, C, H, W) 或 (B, J)
        mask: 位置编码 (1, C, 1, 1) 或 (1, J), 广播到 hs 的形状
        pe_op: "add" 或 "mul"

    Returns:
        施加位置编码后的张量
    """
    mask = mask.to(device=hs.device)
    if pe_op == "add":
        return hs + mask
    elif pe_op == "mul":
        return hs * mask
    return hs
