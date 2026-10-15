"""子集构造模块: 动态配比 + 两阶段筛选 + 自适应初始比例.

组件:
  - config: 子集配置加载与校验 (含自适应初始比例参数)
  - entropy: 标准化熵计算 (量化客户端数据分布偏斜度)
  - prototype: 语义原型聚合 (本地原型 + 邻居加权聚合)
  - pm_filter: Prototype Margin 评分 + 两阶段筛选
  - dataset: 真实子集 Dataset (真实样本索引)
  - constructor: 动态配比协调器 (纯通信轮次线性驱动 + 自适应初始比例)
  - stats_recorder: 统计宽列表 Excel + 客户端日志比对
"""

from .config import SubsetConfig
from .constructor import SubsetConstructor

__all__ = ["SubsetConfig", "SubsetConstructor"]
