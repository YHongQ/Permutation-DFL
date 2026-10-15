# src/aligners/__init__.py
"""模型置换对齐模块 (可拓展).

当前实现:
  - LayerwiseActivationAligner: 逐层激活匹配 (禁止跨层)
  - BFSTreeAligner: 基于固定中心节点 BFS 树的对齐协调器
"""
from .base import Aligner
from .activation_matcher import LayerwiseActivationAligner
from .bfs_tree import BFSTreeAligner
from .center_selector import select_center

__all__ = ["Aligner", "LayerwiseActivationAligner", "BFSTreeAligner", "select_center"]
