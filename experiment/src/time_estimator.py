# src/time_estimator.py
"""仿真时间估算模块（独立文件，方便修改和扩展）.

================================================================
1. 计算时间估算 (基于设备频率模型)
================================================================
公式:
    T_comp = D × R × C / f_i

其中:
    D       : 客户端本地样本数
    R       : 本地 epoch 数
    C       : 模型单样本前向+反向总浮点运算量 (FLOPs)
    f_i     : 设备 i 计算频率 (Hz), 效率统一 100%

设备等级 (频率):
    Low     : 1.0 GHz  - 低端设备
    Medium  : 2.5 GHz  - 中端设备
    High    : 4.0 GHz  - 高端设备

随机异构: f_i = f_base × (1 + ε), ε ∈ [-0.2, 0.2]

说明:
    - 忽略 batch 对计算效率的细微影响, 假设总 FLOPs 与 N_i × E 成正比
    - 计算设备能线性扩展 (可乘效率系数 efficiency, 默认 1.0)

================================================================
2. 通信时间估算 (基于模型大小和带宽)
================================================================
公式:
    Good 状态: T_comm = M_size / W
    Bad  状态: 不传输 (耗时 0, 跳过)

其中:
    M_size : 模型参数总字节大小
    W      : 链路带宽 (字节/秒), 基础带宽根据链路质量波动
             实际带宽 = base_bandwidth × link_quality_factor

================================================================
3. 链路质量简化配置 (用户友好)
================================================================
用户只需配置:
    link_prob_range: [0.5, 0.95]   # 单条链路通信成功概率范围
    base_bandwidth: 5e6             # 基础带宽 (字节/秒), 默认 5MB/s

程序内部自动转换为 Gilbert-Elliott 两状态马尔可夫链参数:
    - p (Bad->Good 恢复率): 固定 0.8, 使链路能较快恢复
    - q (Good->Bad 恶化率): 由成功率反推, q = p × (1-P_success) / P_success
    - eps_g (Good 丢包率): 0.01 (低丢包)
    - eps_b (Bad 丢包率): 1 - P_success (高丢包)
    稳态成功率: P_success = p / (p + q)

================================================================
4. 计算能力等级 (设备频率, 效率统一100%)
================================================================
    Low    : 1.0e9 Hz (1.0 GHz)  - 低端设备
    Medium : 2.5e9 Hz (2.5 GHz)  - 中端设备
    High   : 4.0e9 Hz (4.0 GHz)  - 高端设备
随机异构: f_i = f_base × (1 + ε), ε ∈ [-0.2, 0.2]
"""

import numpy as np
import torch
from typing import Optional, Dict


# ======================================================================
# 可调参数区 (方便修改)
# ======================================================================

# --- 设备计算频率 (Hz) ---
# 用于 T_comp = D × R × C / f_i, 效率统一 100%
# f_i = f_base × (1 + ε), ε ∈ [-HETEROGENEITY_RANGE, HETEROGENEITY_RANGE]
DEVICE_FREQUENCY = {
    "Low":    2.5e9,    # 2.5 GHz - 低端设备 (IoT、低端手机)
    "Medium": 3.5e9,    # 3.5 GHz - 中端设备 (普通手机、树莓派)
    "High":   4.5e9,    # 4.5 GHz - 高端设备 (PC、GPU边缘服务器)
}

# --- 随机异构波动范围 ---
# f_i = f_base × (1 + ε), ε ∈ [-0.1, 0.1], 模拟同等级设备间的个体差异
HETEROGENEITY_RANGE = 0.1

# --- 向后兼容: COMPUTE_CAPACITY = f (效率统一100%) ---
COMPUTE_CAPACITY = {
    level: DEVICE_FREQUENCY[level]
    for level in DEVICE_FREQUENCY
}

# --- 传输能力等级 (基础带宽, 字节/秒) ---
# 用于在 base_bandwidth 基础上根据客户端等级调整 (低/中/高 = 慢/中/快)
TRANSPORT_CAPACITY_FACTOR = {
    "Low":    0.5,    # 低端链路: 基础带宽 × 0.5
    "Medium": 1.0,    # 中端链路: 基础带宽 × 1.0
    "High":   5.0,    # 高端链路: 基础带宽 × 2.0
}

# --- 预定义模型 FLOPs (前向+反向, 单样本) ---
# F_forward ≈ 2 × params × (输入像素数 / params) (近似)
# F_total = F_forward + F_backward ≈ 3 × F_forward (反向约为前向 2 倍)
# 以下数值可通过 hook 实测获得 (见 measure_model_flops)
# 注: ResNet/VGG 为 torchvision 标准架构在 32×32 输入下的实测值
#     (标准 ResNet 的 conv1 stride=2 + maxpool 会早期下采样, FLOPs 低于
#      CIFAR 适配版); LeNet/AlexCifarNet 为 28/32 输入实测口径.
MODEL_FLOPS = {
    # AlexCifarNet: 1.76M params, CIFAR10 (3×32×32), 前向≈5.9e7, 反向≈1.18e8, 总≈1.77e8
    "AlexCifarNet": 1.77e8,
    # AlexCifarNetPAN: 位置编码仅为通道维 broadcast 加/乘 (实测 hook 口径下与基线相同),
    # 额外开销约 64×32×32 + 64×16×16 ≈ 8e4 FLOPs, 相对 1.77e8 可忽略.
    # 为保证 PAN 与基线的仿真训练时长严格可比, 此处与 AlexCifarNet 取同一数值.
    "AlexCifarNetPAN": 1.77e8,
    # LeNet (MNIST/FashionMNIST/EMNIST/QMNIST, 28×28): 实测 fwd+bwd ≈ 2.5e6
    "LeNet": 2.3e8,
    # CNN (past_code, 32×32): 实测 fwd+bwd ≈ 9.1e8
    "CNN": 9.1e8,
    # SVHNCNN (2026-12_prune 轻量 CNN, 32×32, 9.5 万参数): hook 实测 fwd+bwd ≈ 6.19e7
    "SVHNCNN": 6.19392e7,
    "SVHN_CNN": 6.19392e7,
    # ResNet8 (轻量 CIFAR 骨干, 32×32): 实测 fwd ≈ 7.5e7, fwd+bwd ≈ 2.25e8
    # (参数量仅 8.4 万, 通信量 ~0.3MB, 适合异步 DFL 轻量基线)
    "ResNet8": 2.25e8,
    # MobileNetV2 (CIFAR 适配版, 32×32): 实测 fwd ≈ 5.3e8, fwd+bwd ≈ 1.59e9
    # (倒残差块, 2.35M 参数; "MobileNet" 为其别名, 同值)
    "MobileNetV2": 1.59e9,
    "MobileNet": 1.59e9,
    # torchvision ResNet 系列 (32×32 实测 fwd+bwd)
    "ResNet18": 2.2e8,
    "ResNet34": 4.5e8,
    "ResNet50": 5.0e8,
    "ResNet101": 9.6e8,
    "ResNet152": 1.4e9,
    "ResNet": 1.1e9,
    # torchvision VGG 系列 (32×32 实测 fwd+bwd)
    "VGG11": 1.6e9,
    "VGG11_bn": 1.6e9,
    "VGG13": 2.2e9,
    "VGG13_bn": 2.2e9,
    "VGG16": 2.6e9,
    "VGG16_bn": 2.6e9,
    "VGG19": 3.3e9,
    "VGG19_bn": 3.3e9,
    "VGG": 3.0e8,
}

# --- 按输入边长覆盖的 FLOPs (模型名, image_dim) -> fwd+bwd ---
# 同一模型在不同输入边长下 FLOPs 差异巨大 (ResNet8 保留分辨率的 CIFAR stem
# 在 64×64 下 FLOPs 约为 32×32 的 4 倍), 故按 (model_name, image_dim) 精确覆盖;
# 未覆盖的组合回落到 MODEL_FLOPS (保持既有行为).
MODEL_FLOPS_BY_DIM = {
    # ResNet8 @ TinyImageNet (64×64): 实测 fwd ≈ 3.0e8, fwd+bwd ≈ 9.0e8
    ("ResNet8", 64): 9.0e8,
    # VGG16_bn @ TinyImageNet (64×64): hook 实测 fwd+bwd ≈ 8.24e9
    ("VGG16_bn", 64): 8.23885824e9,
}

# --- 默认基础带宽 (字节/秒) ---
# 5 MB/s = 5 × 1024 × 1024 ≈ 5.24e6 字节/秒
DEFAULT_BASE_BANDWIDTH = 2 * 1024 * 1024 /10  # 5 MB/s

# --- 计算效率系数 ---
# 实际计算时间 = 理论时间 / efficiency (考虑 GPU 利用率、内存带宽等)
# efficiency = 1.0 表示理想情况; 实际 GPU 训练通常 0.3~0.7
DEFAULT_EFFICIENCY = 1.0

# --- Gilbert-Elliott 转换固定参数 ---
# 将简化配置 link_prob_range 转换为 GE 参数时使用的固定值
GE_FIXED_P = 0.8         # Bad->Good 恢复率 (固定, 使链路能较快恢复)
GE_FIXED_EPS_G = 0.01    # Good 状态丢包率 (固定, 低丢包)


# ======================================================================
# 核心函数
# ======================================================================

def get_model_size_bytes(model: torch.nn.Module) -> int:
    """获取模型参数总字节大小.

    Args:
        model: PyTorch 模型

    Returns:
        模型参数 + buffer 总字节数
    """
    total_bytes = 0
    for param in model.parameters():
        total_bytes += param.numel() * param.element_size()
    for buf in model.buffers():
        total_bytes += buf.numel() * buf.element_size()
    return total_bytes


def estimate_compute_time(
    model_name: str,
    num_samples: int,
    num_epochs: int,
    compute_level: str,
    heterogeneity_factor: float = 1.0,
    image_dim: int = None,
) -> float:
    """估算本地训练时间 (秒).

    公式: T_comp = D × R × C / (f_i × heterogeneity_factor)
    效率统一 100%, 仅设备频率区分等级, f_i 在小范围内随机波动.

    Args:
        model_name: 模型名称 (查找 MODEL_FLOPS 表)
        num_samples: 客户端本地样本数 D
        num_epochs: 本地 epoch 数 R
        compute_level: 计算等级 ("Low"/"Medium"/"High")
        heterogeneity_factor: 随机异构因子 (1.0=无波动, 0.8~1.2)
        image_dim: 输入边长 (可选); 提供时优先查 MODEL_FLOPS_BY_DIM
                   的 (模型, 边长) 覆盖值 (如 ResNet8@64), 未覆盖则回落
                   MODEL_FLOPS (向后兼容)

    Returns:
        训练时间 (秒)
    """
    if image_dim is not None and (model_name, image_dim) in MODEL_FLOPS_BY_DIM:
        f_model = MODEL_FLOPS_BY_DIM[(model_name, image_dim)]
    else:
        f_model = MODEL_FLOPS.get(model_name)
        if f_model is None:
            # PAN 变体 (如 ResNet8PAN): 位置编码仅为通道维 broadcast 加/乘,
            # 计算量与基线相同 (见上方 AlexCifarNetPAN 注释口径), 查找时
            # 剥离 "PAN" 后缀回落基线数值, 避免误用 1e8 默认值.
            base_name = (model_name[:-3]
                         if model_name.endswith("PAN") else model_name)
            f_model = MODEL_FLOPS.get(base_name, 1e8)
    f_i = DEVICE_FREQUENCY.get(compute_level, DEVICE_FREQUENCY["Medium"])
    effective_capacity = f_i * heterogeneity_factor
    if effective_capacity <= 0:
        return 0.0
    return (f_model * num_samples * num_epochs) / effective_capacity / 32


def _svd_cfg_get(cfg, key: str, default):
    """同时兼容 SVDConfig 对象与 dict 的配置读取。"""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _svd_ratio_from_cfg(svd_cfg):
    """读取配置注入的固定实测 B/A 比值（SVD / batch128 训练步）。"""
    calib = _svd_cfg_get(svd_cfg, "calibration", None) or {}
    if isinstance(calib, dict):
        raw = calib.get("svd_to_train_batch128_ratio")
    else:
        raw = getattr(calib, "svd_to_train_batch128_ratio", None)
    if raw is None:
        return None
    ratio = float(raw)
    return ratio if ratio > 0 else None


def estimate_svd_time(
    model_name: str,
    compute_level: str,
    heterogeneity_factor: float,
    svd_cfg,
    image_dim: int = None,
    num_layers: int = None,
    decomposed_params: int = None,
    client_train_time: float = None,
    num_batch_steps: int = None,
) -> float:
    """估算一次 30% 截断 SVD 分解耗时 (秒).

    首选口径（2026-12-09-SVD 固定实测倍率已注入 svd_cfg.calibration）:
        T_batch_i = C_i / steps_i
        T_svd_i   = T_batch_i * (B/A) * noise
    其中 C_i 是客户端本轮模拟本地训练总时间, steps_i=ceil(D_i*R_i/128),
    B/A 来自 2026-12-09-SVD 的“一次 SVD / 一次 batch128 训练步”实测倍率。
    设备异构通过 C_i 本身生效：弱设备 C_i 更大, T_svd_i 也更长。

    兼容回退（无倍率时）:
        使用 time_baseline_ms 绝对实测毫秒数, 按 f_ref/f_i 与异构因子缩放。

    注意: 通信时间模拟不受本函数影响。
    """
    noise_std = float(_svd_cfg_get(svd_cfg, "noise_std", 0.1))
    clip = tuple(_svd_cfg_get(svd_cfg, "noise_clip", (0.5, 2.0)) or (0.5, 2.0))
    scale = float(np.random.normal(1.0, noise_std)) if noise_std > 0 else 1.0
    scale = float(np.clip(scale, clip[0], clip[1]))

    ratio = _svd_ratio_from_cfg(svd_cfg)
    if (ratio is not None and client_train_time is not None
            and num_batch_steps is not None and num_batch_steps > 0):
        t_batch = max(0.0, float(client_train_time)) / int(num_batch_steps)
        return t_batch * ratio * scale

    # ---- 兼容回退：绝对基准 + 频率缩放 ----
    baselines = _svd_cfg_get(svd_cfg, "time_baseline_ms", {}) or {}
    base_ms = baselines.get(model_name)
    if base_ms is None:
        n_layers = int(num_layers if num_layers is not None else 5)
        params_m = float(decomposed_params or 0) / 1e6
        base_ms = (n_layers * float(_svd_cfg_get(svd_cfg, "fallback_per_layer_ms", 1.0))
                   + params_m * float(_svd_cfg_get(
                       svd_cfg, "fallback_ms_per_million_params", 10.0)))
    else:
        base_ms = float(base_ms)

    reference = str(_svd_cfg_get(svd_cfg, "reference_level", "High"))
    f_ref = DEVICE_FREQUENCY.get(reference, DEVICE_FREQUENCY["High"])
    f_i = DEVICE_FREQUENCY.get(compute_level, DEVICE_FREQUENCY["Medium"]) * float(heterogeneity_factor)
    if f_i <= 0:
        return 0.0
    return base_ms / 1000.0 * (f_ref / f_i) * scale


def estimate_comm_time(
    model_size_bytes: int,
    base_bandwidth: float,
    link_quality_factor: float = 1.0,
) -> float:
    """估算单次模型传输时间 (秒).

    公式: T_comm = M_size / (W × Q_factor)
    若 Q_factor <= 0 (Bad 状态), 调用方应跳过传输.

    Args:
        model_size_bytes: 模型参数字节大小
        base_bandwidth: 基础带宽 (字节/秒)
        link_quality_factor: 链路质量因子 [0, 1], 1=完美链路

    Returns:
        通信时间 (秒); 若链路质量因子 <= 0 返回 0 (不传输)
    """
    if base_bandwidth <= 0 or link_quality_factor <= 0:
        return 0.0
    actual_bandwidth = base_bandwidth * link_quality_factor
    return model_size_bytes / actual_bandwidth


def get_compute_capacity(level: str) -> float:
    """获取指定等级的计算能力 (FLOPS = f, 效率统一100%)."""
    return COMPUTE_CAPACITY.get(level, COMPUTE_CAPACITY["Medium"])


def get_device_frequency(level: str) -> float:
    """获取指定等级的设备计算频率 (Hz)."""
    return DEVICE_FREQUENCY.get(level, DEVICE_FREQUENCY["Medium"])


def get_transport_bandwidth(level: str, base_bandwidth: float) -> float:
    """获取指定等级的传输带宽 (字节/秒).

    实际带宽 = base_bandwidth × TRANSPORT_CAPACITY_FACTOR[level]

    Args:
        level: 传输等级 ("Low"/"Medium"/"High")
        base_bandwidth: 基础带宽 (字节/秒)

    Returns:
        该等级客户端的实际带宽
    """
    factor = TRANSPORT_CAPACITY_FACTOR.get(level, 1.0)
    return base_bandwidth * factor


def link_prob_to_ge_params(link_prob_range, seed: int = 42) -> dict:
    """将简化的链路成功概率范围转换为 Gilbert-Elliott 参数.

    用户配置: link_prob_range = [p_min, p_max], 例如 [0.5, 0.95]
    内部转换:
      - 稳态成功率 P_success ∈ [p_min, p_max] (每条链路独立采样)
      - GE 稳态: P_success = p / (p + q)
      - 取 p = GE_FIXED_P (固定高恢复), 则 q = p × (1-P_success) / P_success
      - eps_g = GE_FIXED_EPS_G (Good 状态低丢包)
      - eps_b = 1 - P_success (Bad 状态高丢包)

    Args:
        link_prob_range: [p_min, p_max] 成功概率范围
        seed: 随机种子 (用于生成每条链路的 P_success)

    Returns:
        dict: GE 参数 (p_range, q_range, eps_g_range, eps_b_range, init_state)
    """
    p_min, p_max = link_prob_range
    # p (Bad->Good) 固定
    p_fixed = GE_FIXED_P
    # q 范围: 由成功率反推
    # P_success = p / (p + q)  =>  q = p × (1-P_success) / P_success
    # 高成功率 p_max 对应低 q (不易恶化)
    # 低成功率 p_min 对应高 q (易恶化)
    q_min = p_fixed * (1 - p_max) / max(p_max, 1e-6)
    q_max = p_fixed * (1 - p_min) / max(p_min, 1e-6)
    # Good 状态: 低丢包 (固定)
    eps_g = GE_FIXED_EPS_G
    # Bad 状态: 高丢包, 与成功率互补
    eps_b_min = max(1 - p_max, 0.0)
    eps_b_max = max(1 - p_min, 0.0)
    return {
        "p_range": [p_fixed, p_fixed],
        "q_range": [q_min, q_max],
        "eps_g_range": [eps_g, eps_g],
        "eps_b_range": [eps_b_min, eps_b_max],
        "init_state": "steady_state",
    }


def measure_model_flops(model: torch.nn.Module, input_size: tuple) -> int:
    """实测模型 FLOPs (可选, 用于校准 MODEL_FLOPS 表).

    使用 forward hook 统计 Linear/Conv 层的 FLOPs.

    Args:
        model: PyTorch 模型
        input_size: 输入尺寸 (不含 batch 维), 如 (3, 32, 32)

    Returns:
        单次前向 FLOPs (不含反向, 反向约为前向 2 倍)
    """
    flops = [0]
    hooks = []

    def conv_hook(module, inp, out):
        # Conv2d FLOPs = 2 × C_out × H_out × W_out × C_in × k_h × k_w (含乘加)
        if isinstance(module, torch.nn.Conv2d):
            out_h, out_w = out.shape[2], out.shape[3]
            kernel_size = module.kernel_size
            in_channels = module.in_channels
            out_channels = module.out_channels
            groups = module.groups
            flops[0] += 2 * out_channels * out_h * out_w * \
                        (in_channels // groups) * kernel_size[0] * kernel_size[1]

    def linear_hook(module, inp, out):
        if isinstance(module, torch.nn.Linear):
            in_features = module.in_features
            out_features = module.out_features
            flops[0] += 2 * in_features * out_features

    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    x = torch.randn(1, *input_size)
    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()

    # 前向 + 反向 (反向约为前向 2 倍)
    return int(flops[0] * 3)
