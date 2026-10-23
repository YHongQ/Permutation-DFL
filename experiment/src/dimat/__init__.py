# src/dimat/__init__.py
"""DIMAT (去中心化迭代合并-训练) 模块.

来源: Saadati et al., "DIMAT: Decentralized Iterative Merging-And-Training
for Deep Learning Models", CVPR 2024.

核心思想: 用激活匹配 (Git Re-Basin) 替代朴素权重平均作为去中心化
通信算子, 周期性合并使各 agent 进入更好的共识域 (更大谱间隙 → 更紧
误差界). 与 PAN 的差异: PAN 在模型结构层关闭排列不变性 (预防),
DIMAT 在聚合层矫正排列失配 (事后对齐); 与 FedPFN 的差异: FedPFN
在训练期用梯度掩码预防失配, DIMAT 在聚合期用激活匹配矫正失配.
三者同为 method 层互斥选项.

组件:
  - config : DIMATConfig 加载与校验 + 默认配置自动导入 + 调度判定
  - merger : DimatMerger 探针获取 / 锚点选择 / 激活匹配对齐 / BN 重校准

使用方式 (与主工程的对接见 src/config_loader.py::resolve_method):
    主配置只写 method.name: "dimat",
    细节参数由本模块自动从 config/config_dimat.yaml 导入;
    宿主算法仅支持 dfedavg / dsgd.
"""

from .config import (
    DEFAULT_DIMAT_CONFIG_PATH,
    VALID_ALIGN_TARGETS,
    VALID_DIMAT_ALGORITHMS,
    VALID_WARMUP_MODES,
    DIMATConfig,
    LogConfig,
    load_default_dimat_config,
)
from .merger import DimatMerger

__all__ = [
    "DIMATConfig",
    "LogConfig",
    "DEFAULT_DIMAT_CONFIG_PATH",
    "VALID_ALIGN_TARGETS",
    "VALID_DIMAT_ALGORITHMS",
    "VALID_WARMUP_MODES",
    "load_default_dimat_config",
    "DimatMerger",
]
