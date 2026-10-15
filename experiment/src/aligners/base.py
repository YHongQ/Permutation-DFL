# src/aligners/base.py
"""对齐算法抽象基类."""
from abc import ABC, abstractmethod
from typing import Dict, Optional
import torch
import torch.nn as nn


class Aligner(ABC):
    """模型置换对齐基类.

    将 source_model 对齐到 target_model 的参数空间,
    使得两者落入同一损失盆地, 支持线性插值/平均.
    """

    @abstractmethod
    def align(self, target_model: nn.Module,
              source_model: nn.Module,
              prune_mask: Optional[Dict[str, torch.Tensor]] = None,
              probe_input: Optional[torch.Tensor] = None) -> nn.Module:
        """将 source_model 对齐到 target_model.

        Args:
            target_model: 对齐目标 (不修改)
            source_model: 被对齐模型 (不修改, 返回新对象)
            prune_mask: source 的剪枝掩码 {param_name: bool_tensor}
            probe_input: 探针输入 (n, C, H, W), 用于提取激活

        Returns:
            aligned_model: 对齐后的新模型
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str:
        """对齐算法名称."""
        raise NotImplementedError
