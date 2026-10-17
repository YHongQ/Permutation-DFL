"""
AlexCifarNet 置换对齐模块 (Git-Rebasin)
========================================
针对 AlexCifarNet 架构的模型权重置换对齐实现。

支持两种匹配策略：
  1. weight: 权重向量相似度匹配（原始方法，基于余弦相似度）
  2. activation: 激活特征相似度匹配（推荐，通过前向传播抓取中间层激活输出）

激活匹配核心算法：
  1. 生成随机输入（或使用客户端真实样本），在子模型和父模型上分别前向传播
  2. 通过 hook 抓取中间层激活输出（ReLU 之后）
  3. 对每层计算通道/神经元之间的激活相似度
  4. 使用匈牙利算法求解最优排列
  5. 将子模型的权重按排列置换

参考：Git Re-Basin: Merging Models modulo Permutation Symmetries (Ainsworth et al., 2023)
"""

import torch
import torch.nn as nn
import numpy as np
import copy
from typing import Dict, List, Tuple, Optional, Callable
from scipy.optimize import linear_sum_assignment


class AlexCifarNetPermutation:
    """
    AlexCifarNet 模型的置换对齐器

    针对 AlexCifarNet 的特定架构：
      - features: Conv2d(3,64,5) → ReLU → MaxPool2d → LRN → Conv2d(64,64,5) → ReLU → LRN → MaxPool2d
      - classifier: Linear(4096,384) → ReLU → Linear(384,192) → ReLU → Linear(192,10)
    """

    def __init__(self):
        """初始化置换对齐器"""
        # 记录对齐结果
        self._alignment_results: Dict[str, float] = {}  # {layer_name: alignment_score}
        self._permutation_maps: Dict[str, np.ndarray] = {}  # {layer_name: permutation_matrix}

    def align_model_to_parent(self, child_model: nn.Module, parent_model: nn.Module) -> nn.Module:
        """
        将子模型权重置换对齐到父模型

        :param child_model: 子节点模型（将被对齐）
        :param parent_model: 父节点模型（参考目标）
        :return: 对齐后的子模型（深拷贝，不影响原模型）
        """
        aligned_model = copy.deepcopy(child_model)

        # 1. 对齐第一个卷积层 Conv2d(3, 64, 5)
        p_conv1 = parent_model.features[0].weight.data  # [64, 3, 5, 5]
        c_conv1 = aligned_model.features[0].weight.data  # [64, 3, 5, 5]
        perm1 = self._match_conv_weights(c_conv1, p_conv1)

        # 应用置换到 conv1 的输出通道
        aligned_model.features[0].weight.data = self._apply_permutation(
            c_conv1, perm1, dim=0  # 输出通道维度
        )
        aligned_model.features[0].bias.data = self._apply_permutation_1d(
            aligned_model.features[0].bias.data, perm1
        )

        # 2. 对齐第二个卷积层 Conv2d(64, 64, 5)
        # 输入通道需要适配 conv1 的输出置换
        p_conv2 = parent_model.features[4].weight.data  # [64, 64, 5, 5]
        c_conv2 = aligned_model.features[4].weight.data  # [64, 64, 5, 5]

        # 先对齐输入通道（来自于 conv1 的输出置换）
        c_conv2 = self._apply_permutation(c_conv2, perm1, dim=1)  # 输入通道维度

        perm2 = self._match_conv_weights(c_conv2, p_conv2)

        # 应用输出通道置换
        aligned_model.features[4].weight.data = self._apply_permutation(
            c_conv2, perm2, dim=0
        )
        aligned_model.features[4].bias.data = self._apply_permutation_1d(
            aligned_model.features[4].bias.data, perm2
        )

        # 3. 对齐第一个全连接层 Linear(4096, 384)
        p_fc1 = parent_model.classifier[0].weight.data  # [384, 4096]
        c_fc1 = aligned_model.classifier[0].weight.data  # [384, 4096]

        # 输入维度需要适配 conv2 的输出置换（MaxPool2d 后展平）
        # conv2 输出: [batch, 64, 8, 8] → 展平: [batch, 4096]
        # 每个输出通道对应 8*8=64 个展平元素
        fc1_perm_in = self._expand_permutation_for_flatten(perm2, 64)  # 64*64=4096
        c_fc1 = self._apply_permutation(c_fc1, fc1_perm_in, dim=1)  # 输入维度

        perm3 = self._match_linear_weights(c_fc1, p_fc1)

        aligned_model.classifier[0].weight.data = self._apply_permutation(
            c_fc1, perm3, dim=0  # 输出维度
        )
        aligned_model.classifier[0].bias.data = self._apply_permutation_1d(
            aligned_model.classifier[0].bias.data, perm3
        )

        # 4. 对齐第二个全连接层 Linear(384, 192)
        p_fc2 = parent_model.classifier[2].weight.data  # [192, 384]
        c_fc2 = aligned_model.classifier[2].weight.data  # [192, 384]

        # 输入维度适配 fc1 的输出置换
        c_fc2 = self._apply_permutation(c_fc2, perm3, dim=1)

        perm4 = self._match_linear_weights(c_fc2, p_fc2)

        aligned_model.classifier[2].weight.data = self._apply_permutation(
            c_fc2, perm4, dim=0
        )
        aligned_model.classifier[2].bias.data = self._apply_permutation_1d(
            aligned_model.classifier[2].bias.data, perm4
        )

        # 5. 对齐最后一个全连接层 Linear(192, 10)
        p_fc3 = parent_model.classifier[4].weight.data  # [10, 192]
        c_fc3 = aligned_model.classifier[4].weight.data  # [10, 192]

        # 输入维度适配 fc2 的输出置换
        c_fc3 = self._apply_permutation(c_fc3, perm4, dim=1)

        # 输出维度是10（类别数），不置换（类别顺序固定）
        aligned_model.classifier[4].weight.data = c_fc3
        # bias 也不置换

        # 存储排列矩阵
        self._permutation_maps = {
            "conv1": perm1,
            "conv2": perm2,
            "fc1": perm3,
            "fc2": perm4,
        }

        return aligned_model

    def _match_conv_weights(self, child_weight: torch.Tensor,
                            parent_weight: torch.Tensor) -> np.ndarray:
        """
        使用匈牙利算法匹配卷积层权重的最优排列

        :param child_weight: 子模型权重 [out_channels, in_channels, h, w]
        :param parent_weight: 父模型权重 [out_channels, in_channels, h, w]
        :return: 排列数组 perm[i] = j，表示子模型的第i个通道对应父模型的第j个通道
        """
        out_channels = child_weight.shape[0]

        # 展平权重并计算相似度矩阵
        child_flat = child_weight.view(out_channels, -1).cpu().numpy()
        parent_flat = parent_weight.view(out_channels, -1).cpu().numpy()

        # 使用余弦相似度构建代价矩阵（最大化相似度 = 最小化负相似度）
        cost_matrix = -np.dot(child_flat, parent_flat.T)
        # 归一化
        norms_c = np.linalg.norm(child_flat, axis=1, keepdims=True) + 1e-8
        norms_p = np.linalg.norm(parent_flat, axis=1, keepdims=True) + 1e-8
        cost_matrix = cost_matrix / (norms_c * norms_p.T)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # 构建排列映射
        perm = np.zeros(out_channels, dtype=int)
        for r, c in zip(row_ind, col_ind):
            perm[r] = c

        # 记录对齐分数
        score = np.mean([
            np.dot(child_flat[r], parent_flat[c]) /
            (np.linalg.norm(child_flat[r]) * np.linalg.norm(parent_flat[c]) + 1e-8)
            for r, c in zip(row_ind, col_ind)
        ])

        return perm

    def _match_linear_weights(self, child_weight: torch.Tensor,
                              parent_weight: torch.Tensor) -> np.ndarray:
        """
        使用匈牙利算法匹配全连接层权重的最优排列

        :param child_weight: 子模型权重 [out_features, in_features]
        :param parent_weight: 父模型权重 [out_features, in_features]
        :return: 排列数组 perm[i] = j
        """
        out_features = child_weight.shape[0]

        child_flat = child_weight.cpu().numpy()
        parent_flat = parent_weight.cpu().numpy()

        # 余弦相似度
        cost_matrix = -np.dot(child_flat, parent_flat.T)
        norms_c = np.linalg.norm(child_flat, axis=1, keepdims=True) + 1e-8
        norms_p = np.linalg.norm(parent_flat, axis=1, keepdims=True) + 1e-8
        cost_matrix = cost_matrix / (norms_c * norms_p.T)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        perm = np.zeros(out_features, dtype=int)
        for r, c in zip(row_ind, col_ind):
            perm[r] = c

        return perm

    def _apply_permutation(self, tensor: torch.Tensor, perm: np.ndarray,
                           dim: int) -> torch.Tensor:
        """
        对张量的指定维度应用排列

        :param tensor: 输入张量
        :param perm: 排列数组
        :param dim: 要置换的维度
        :return: 置换后的张量
        """
        perm_tensor = torch.from_numpy(perm).long().to(tensor.device)
        return tensor.index_select(dim, perm_tensor)

    def _apply_permutation_1d(self, tensor: torch.Tensor,
                               perm: np.ndarray) -> torch.Tensor:
        """
        对1D张量（如bias）应用排列

        :param tensor: 1D张量
        :param perm: 排列数组
        :return: 置换后的张量
        """
        perm_tensor = torch.from_numpy(perm).long().to(tensor.device)
        return tensor[perm_tensor]

    def _expand_permutation_for_flatten(self, perm: np.ndarray,
                                         block_size: int) -> np.ndarray:
        """
        将通道排列扩展为展平后的排列

        例如：通道排列 [0,2,1] 在 block_size=2 时
        扩展为 [0,1, 4,5, 2,3]

        :param perm: 通道排列 [channels]
        :param block_size: 每个通道对应的展平元素数
        :return: 展平排列 [channels * block_size]
        """
        channels = len(perm)
        expanded = np.zeros(channels * block_size, dtype=int)
        for i, p in enumerate(perm):
            for j in range(block_size):
                expanded[i * block_size + j] = p * block_size + j
        return expanded

    def get_alignment_score(self) -> float:
        """获取平均对齐分数"""
        if not self._alignment_results:
            return 0.0
        return np.mean(list(self._alignment_results.values()))

    def get_permutation_maps(self) -> Dict[str, np.ndarray]:
        """获取所有层的排列映射"""
        return self._permutation_maps.copy()


class AlexCifarNetActivationAligner:
    """
    AlexCifarNet 激活特征匹配对齐器

    通过前向传播抓取中间层激活输出，基于激活相似度进行通道/神经元匹配。
    相比权重匹配，激活匹配更关注模型的实际功能行为，匹配更准确。

    工作原理：
      1. 在子模型和父模型的目标层注册 hook，捕获激活输出
      2. 使用随机噪声（或真实样本）作为输入，同时前向传播
      3. 对每层计算通道间的激活余弦相似度矩阵
      4. 使用匈牙利算法求解最优排列
      5. 按排列逐层置换权重

    针对 AlexCifarNet 的 hook 层：
      - features[1]: ReLU(Conv2d(3,64,5)) → 64通道激活
      - features[5]: ReLU(Conv2d(64,64,5)) → 64通道激活
      - classifier[1]: ReLU(Linear(4096,384)) → 384神经元激活
      - classifier[3]: ReLU(Linear(384,192)) → 192神经元激活
    """

    # 需要 hook 的层索引及其名称
    _HOOK_LAYERS = [
        ("features", 1, "conv1"),    # ReLU after Conv2d(3,64,5)
        ("features", 5, "conv2"),    # ReLU after Conv2d(64,64,5)
        ("classifier", 1, "fc1"),    # ReLU after Linear(4096,384)
        ("classifier", 3, "fc2"),    # ReLU after Linear(384,192)
    ]

    def __init__(self, dummy_input: Optional[torch.Tensor] = None,
                 input_shape: Tuple[int, int, int] = (3, 32, 32),
                 batch_size: int = 32,
                 device: Optional[torch.device] = None):
        """
        初始化激活匹配对齐器

        :param dummy_input: 自定义输入张量 [batch, C, H, W]，默认None则生成随机噪声
        :param input_shape: 输入形状 (C, H, W)，用于生成随机噪声
        :param batch_size: 随机噪声的批次大小
        :param device: 计算设备
        """
        self._dummy_input = dummy_input
        self._input_shape = input_shape
        self._batch_size = batch_size
        self._device = device or torch.device("cpu")
        self._permutation_maps: Dict[str, np.ndarray] = {}
        self._activation_scores: Dict[str, float] = {}

    def _get_dummy_input(self) -> torch.Tensor:
        """获取或生成输入张量"""
        if self._dummy_input is not None:
            return self._dummy_input.to(self._device)
        # 生成标准正态分布随机噪声
        return torch.randn(
            self._batch_size, *self._input_shape,
            device=self._device
        )

    def _register_hooks(self, model: nn.Module) -> Tuple[List, Dict[str, torch.Tensor]]:
        """
        在模型上注册前向 hook，捕获中间层激活

        :param model: 目标模型
        :return: (hook句柄列表, 激活字典{layer_name: activation_tensor})
        """
        activations: Dict[str, torch.Tensor] = {}
        handles = []

        def make_hook(name: str) -> Callable:
            def hook_fn(module, input, output):
                activations[name] = output.detach()
            return hook_fn

        for attr_name, idx, layer_name in self._HOOK_LAYERS:
            layer = getattr(model, attr_name)[idx]
            handles.append(layer.register_forward_hook(make_hook(layer_name)))

        return handles, activations

    def align_model_to_parent(self, child_model: nn.Module,
                              parent_model: nn.Module) -> nn.Module:
        """
        使用激活特征匹配将子模型对齐到父模型

        :param child_model: 子节点模型（将被对齐）
        :param parent_model: 父节点模型（参考目标）
        :return: 对齐后的子模型（深拷贝，不影响原模型）
        """
        aligned_model = copy.deepcopy(child_model)
        child_model_device = next(child_model.parameters()).device
        parent_model_device = next(parent_model.parameters()).device

        # 生成输入
        dummy_input = self._get_dummy_input()

        # ===== 1. 前向传播，捕获激活 =====
        child_model.eval()
        parent_model.eval()

        child_handles, child_activations = self._register_hooks(child_model)
        parent_handles, parent_activations = self._register_hooks(parent_model)

        with torch.no_grad():
            _ = child_model(dummy_input.to(child_model_device))
            _ = parent_model(dummy_input.to(parent_model_device))

        # 清理 hooks
        for h in child_handles + parent_handles:
            h.remove()

        # ===== 2. 基于激活相似度匹配各层 =====
        # Layer 1: Conv1 (64 channels)
        perm1 = self._match_activation(
            child_activations["conv1"],   # [B, 64, H, W]
            parent_activations["conv1"],  # [B, 64, H, W]
            is_conv=True
        )
        # 应用 perm1 到 aligned_model
        aligned_model.features[0].weight.data = self._apply_permutation(
            aligned_model.features[0].weight.data, perm1, dim=0
        )
        aligned_model.features[0].bias.data = self._apply_permutation_1d(
            aligned_model.features[0].bias.data, perm1
        )

        # Layer 2: Conv2 (64 channels)
        # 输入通道需要适配 conv1 的输出置换
        c_conv2 = aligned_model.features[4].weight.data
        c_conv2 = self._apply_permutation(c_conv2, perm1, dim=1)

        perm2 = self._match_activation(
            child_activations["conv2"],   # [B, 64, H, W]
            parent_activations["conv2"],  # [B, 64, H, W]
            is_conv=True
        )

        aligned_model.features[4].weight.data = self._apply_permutation(
            c_conv2, perm2, dim=0
        )
        aligned_model.features[4].bias.data = self._apply_permutation_1d(
            aligned_model.features[4].bias.data, perm2
        )

        # Layer 3: FC1 (384 neurons)
        fc1_perm_in = self._expand_permutation_for_flatten(perm2, 64)  # 64*64=4096
        c_fc1 = aligned_model.classifier[0].weight.data
        c_fc1 = self._apply_permutation(c_fc1, fc1_perm_in, dim=1)

        perm3 = self._match_activation(
            child_activations["fc1"],     # [B, 384]
            parent_activations["fc1"],    # [B, 384]
            is_conv=False
        )

        aligned_model.classifier[0].weight.data = self._apply_permutation(
            c_fc1, perm3, dim=0
        )
        aligned_model.classifier[0].bias.data = self._apply_permutation_1d(
            aligned_model.classifier[0].bias.data, perm3
        )

        # Layer 4: FC2 (192 neurons)
        c_fc2 = aligned_model.classifier[2].weight.data
        c_fc2 = self._apply_permutation(c_fc2, perm3, dim=1)

        perm4 = self._match_activation(
            child_activations["fc2"],     # [B, 192]
            parent_activations["fc2"],    # [B, 192]
            is_conv=False
        )

        aligned_model.classifier[2].weight.data = self._apply_permutation(
            c_fc2, perm4, dim=0
        )
        aligned_model.classifier[2].bias.data = self._apply_permutation_1d(
            aligned_model.classifier[2].bias.data, perm4
        )

        # Layer 5: FC3 (10 outputs) — 不置换（输出类别固定）
        c_fc3 = aligned_model.classifier[4].weight.data
        c_fc3 = self._apply_permutation(c_fc3, perm4, dim=1)
        aligned_model.classifier[4].weight.data = c_fc3

        # 存储排列矩阵
        self._permutation_maps = {
            "conv1": perm1,
            "conv2": perm2,
            "fc1": perm3,
            "fc2": perm4,
        }

        return aligned_model

    def _match_activation(self, child_act: torch.Tensor,
                          parent_act: torch.Tensor,
                          is_conv: bool = True) -> np.ndarray:
        """
        基于激活相似度匹配通道/神经元

        :param child_act: 子模型激活 [B, C, H, W] 或 [B, N]
        :param parent_act: 父模型激活 [B, C, H, W] 或 [B, N]
        :param is_conv: 是否为卷积层
        :return: 排列数组 perm[i] = j
        """
        if is_conv:
            # 卷积层: [B, C, H, W] → 展平空间维度 → [B, C, H*W]
            # → 平均批次 → [C, H*W]
            B, C = child_act.shape[:2]
            child_flat = child_act.reshape(B, C, -1).mean(dim=0)  # [C, H*W]
            parent_flat = parent_act.reshape(B, C, -1).mean(dim=0)  # [C, H*W]
        else:
            # 全连接层: [B, N] → 平均批次 → [N]
            child_flat = child_act.mean(dim=0)  # [N]
            parent_flat = parent_act.mean(dim=0)  # [N]

        # 转换为 numpy
        child_np = child_flat.cpu().numpy()
        parent_np = parent_flat.cpu().numpy()

        if child_np.ndim == 1:
            child_np = child_np.reshape(-1, 1)
            parent_np = parent_np.reshape(-1, 1)

        num_channels = child_np.shape[0]

        # 余弦相似度代价矩阵
        cost_matrix = -np.dot(child_np, parent_np.T)
        norms_c = np.linalg.norm(child_np, axis=1, keepdims=True) + 1e-8
        norms_p = np.linalg.norm(parent_np, axis=1, keepdims=True) + 1e-8
        cost_matrix = cost_matrix / (norms_c * norms_p.T)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        perm = np.zeros(num_channels, dtype=int)
        for r, c in zip(row_ind, col_ind):
            perm[r] = c

        # 记录匹配分数
        scores = []
        for r, c in zip(row_ind, col_ind):
            scores.append(
                np.dot(child_np[r], parent_np[c]) /
                (np.linalg.norm(child_np[r]) * np.linalg.norm(parent_np[c]) + 1e-8)
            )
        self._activation_scores[getattr(self, '_current_layer_name', 'unknown')] = np.mean(scores) if scores else 0.0

        return perm

    def _apply_permutation(self, tensor: torch.Tensor, perm: np.ndarray,
                           dim: int) -> torch.Tensor:
        """对张量的指定维度应用排列"""
        perm_tensor = torch.from_numpy(perm).long().to(tensor.device)
        return tensor.index_select(dim, perm_tensor)

    def _apply_permutation_1d(self, tensor: torch.Tensor,
                               perm: np.ndarray) -> torch.Tensor:
        """对1D张量（如bias）应用排列"""
        perm_tensor = torch.from_numpy(perm).long().to(tensor.device)
        return tensor[perm_tensor]

    def _expand_permutation_for_flatten(self, perm: np.ndarray,
                                         block_size: int) -> np.ndarray:
        """
        将通道排列扩展为展平后的排列

        例如：通道排列 [0,2,1] 在 block_size=2 时
        扩展为 [0,1, 4,5, 2,3]
        """
        channels = len(perm)
        expanded = np.zeros(channels * block_size, dtype=int)
        for i, p in enumerate(perm):
            for j in range(block_size):
                expanded[i * block_size + j] = p * block_size + j
        return expanded

    def get_permutation_maps(self) -> Dict[str, np.ndarray]:
        """获取所有层的排列映射"""
        return self._permutation_maps.copy()

    def get_activation_scores(self) -> Dict[str, float]:
        """获取各层的激活匹配分数"""
        return self._activation_scores.copy()


def apply_permutation_alignment(
    client_model: nn.Module,
    parent_model: nn.Module,
    model_name: str = "AlexCifarNet",
    match_strategy: str = "activation",
    dummy_input: Optional[torch.Tensor] = None,
    batch_size: int = 32
) -> Tuple[nn.Module, Dict[str, np.ndarray]]:
    """
    便捷函数：将子模型对齐到父模型（统一入口，支持两种匹配策略）

    :param client_model: 待对齐的客户端模型
    :param parent_model: 父节点模型（参考目标）
    :param model_name: 模型名称，用于选择对应的对齐器
    :param match_strategy: 匹配策略 "activation" (激活特征匹配) / "weight" (权重向量匹配)
    :param dummy_input: 自定义输入张量（仅 activation 策略），None 则生成随机噪声
    :param batch_size: 随机噪声批次大小（仅 activation 策略）
    :return: (对齐后的模型, 排列映射字典)
    """
    if model_name == "AlexCifarNet":
        if match_strategy == "activation":
            device = next(client_model.parameters()).device
            aligner = AlexCifarNetActivationAligner(
                dummy_input=dummy_input,
                batch_size=batch_size,
                device=device
            )
            aligned_model = aligner.align_model_to_parent(client_model, parent_model)
            return aligned_model, aligner.get_permutation_maps()
        else:
            aligner = AlexCifarNetPermutation()
            aligned_model = aligner.align_model_to_parent(client_model, parent_model)
            return aligned_model, aligner.get_permutation_maps()
    else:
        raise ValueError(f"不支持的模型类型: {model_name}")



def compute_l2_alignment_loss(child_model: nn.Module,
                               parent_model: nn.Module) -> torch.Tensor:
    """
    计算子模型与父模型之间的 L2 对齐损失（MSE）

    对所有参数的L2距离求和：
    L = sum(||child_param - parent_param||^2)

    :param child_model: 子节点模型
    :param parent_model: 父节点模型
    :return: L2 对齐损失标量
    """
    loss = 0.0
    for (c_name, c_param), (p_name, p_param) in zip(
        child_model.named_parameters(),
        parent_model.named_parameters()
    ):
        loss += torch.sum((c_param - p_param) ** 2)
    return loss


def compute_relative_l2_loss(child_model: nn.Module,
                              parent_model: nn.Module,
                              eps: float = 1e-8) -> torch.Tensor:
    """
    计算相对 L2 对齐损失

    L = sum(||child_param - parent_param||^2) / (||parent_param||^2 + eps)

    优点：归一化后不同层的参数尺度差异被消除，损失值更稳定

    :param child_model: 子节点模型
    :param parent_model: 父节点模型
    :param eps: 防止除零的小常数
    :return: 相对 L2 对齐损失标量
    """
    loss = 0.0
    for (c_name, c_param), (p_name, p_param) in zip(
        child_model.named_parameters(),
        parent_model.named_parameters()
    ):
        diff = torch.sum((c_param - p_param) ** 2)
        norm = torch.sum(p_param ** 2) + eps
        loss += diff / norm
    return loss


def compute_cosine_similarity_loss(child_model: nn.Module,
                                    parent_model: nn.Module) -> torch.Tensor:
    """
    计算基于余弦相似度的对齐损失

    对每层权重计算 (1 - cosine_similarity)，然后取平均
    L = mean(1 - cosine_similarity(flat(child_param), flat(parent_param)))

    优点：关注方向一致性而非数值大小

    :param child_model: 子节点模型
    :param parent_model: 父节点模型
    :return: 余弦相似度损失标量
    """
    loss = 0.0
    count = 0
    for (c_name, c_param), (p_name, p_param) in zip(
        child_model.named_parameters(),
        parent_model.named_parameters()
    ):
        if c_param.dim() >= 1:  # 跳过标量参数
            c_flat = c_param.view(-1).float()
            p_flat = p_param.view(-1).float()
            cos_sim = torch.nn.functional.cosine_similarity(
                c_flat.unsqueeze(0), p_flat.unsqueeze(0)
            )
            loss += 1.0 - cos_sim
            count += 1
    return loss / max(count, 1)


def compute_kl_divergence_loss(child_model: nn.Module,
                                parent_model: nn.Module,
                                eps: float = 1e-8) -> torch.Tensor:
    """
    计算基于 KL 散度的对齐损失

    将每层参数转换为概率分布（softmax），然后计算 KL 散度
    L = sum(KL(softmax(child_param) || softmax(parent_param)))

    注意：KL散度不对称，这里计算 KL(child || parent)

    :param child_model: 子节点模型
    :param parent_model: 父节点模型
    :param eps: 防止 log(0) 的小常数
    :return: KL 散度损失标量
    """
    loss = 0.0
    for (c_name, c_param), (p_name, p_param) in zip(
        child_model.named_parameters(),
        parent_model.named_parameters()
    ):
        if c_param.dim() >= 1:
            c_flat = c_param.view(-1).float()
            p_flat = p_param.view(-1).float()
            # 转换为概率分布
            c_prob = torch.nn.functional.softmax(c_flat, dim=0)
            p_prob = torch.nn.functional.softmax(p_flat, dim=0)
            # KL(child || parent)
            kl = torch.sum(c_prob * torch.log((c_prob + eps) / (p_prob + eps)))
            loss += kl
    return loss


def compute_huber_loss(child_model: nn.Module,
                        parent_model: nn.Module,
                        delta: float = 1.0) -> torch.Tensor:
    """
    计算基于 Huber 损失的对齐损失

    Huber 损失在误差小时为 L2，误差大时为 L1，对异常值更鲁棒
    L = sum(huber(child_param - parent_param, delta))

    :param child_model: 子节点模型
    :param parent_model: 父节点模型
    :param delta: Huber 损失阈值
    :return: Huber 损失标量
    """
    loss = 0.0
    for (c_name, c_param), (p_name, p_param) in zip(
        child_model.named_parameters(),
        parent_model.named_parameters()
    ):
        loss += torch.sum(torch.nn.functional.huber_loss(
            c_param, p_param, delta=delta, reduction='none'
        ))
    return loss


# 损失类型注册表
_LOSS_FUNCTIONS = {
    "mse": compute_l2_alignment_loss,
    "relative_l2": compute_relative_l2_loss,
    "cosine_similarity": compute_cosine_similarity_loss,
    "kl_divergence": compute_kl_divergence_loss,
    "huber": compute_huber_loss,
}


def compute_alignment_loss(child_model: nn.Module,
                            parent_model: nn.Module,
                            loss_type: str = "relative_l2") -> torch.Tensor:
    """
    统一接口：根据指定的损失类型计算对齐损失

    :param child_model: 子节点模型
    :param parent_model: 父节点模型
    :param loss_type: 损失类型: "mse" / "relative_l2" / "cosine_similarity" / "kl_divergence" / "huber"
    :return: 对齐损失标量
    """
    if loss_type not in _LOSS_FUNCTIONS:
        raise ValueError(
            f"不支持的损失类型: {loss_type}，"
            f"可选: {list(_LOSS_FUNCTIONS.keys())}"
        )
    return _LOSS_FUNCTIONS[loss_type](child_model, parent_model)