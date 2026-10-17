"""
Permutation 模块 - 模型对齐与树结构构建
=======================================
提供两种去中心化联邦学习中的模型对齐方法：
  1. 置换对齐（Git-Rebasin）：基于BFS树结构，将子节点模型权重置换匹配到父节点
  2. L2对齐损失：在训练时添加与父节点模型的L2距离损失

同时提供BFS树构建、可视化和领导者选举功能。
"""

from .bfs_tree import BFSTreeBuilder, visualize_bfs_tree
from .Alexnet_cifar10 import (
    AlexCifarNetPermutation,
    apply_permutation_alignment,
    compute_l2_alignment_loss,
    compute_relative_l2_loss,
    compute_cosine_similarity_loss,
    compute_kl_divergence_loss,
    compute_huber_loss,
    compute_alignment_loss,
)