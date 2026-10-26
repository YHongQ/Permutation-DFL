# src/dimat/config.py
"""DIMAT (去中心化迭代合并-训练) 配置加载与校验.

组织方式对齐 src/pan/config.py:
  - 细节参数全部集中在 config/config_dimat.yaml (由程序自动加载)
  - 主配置 config_default.yaml 中只保留开关 method.name: "dimat"
  - 实验结束时会把运行期实际生效的参数随结果输出

来源: Saadati et al., "DIMAT: Decentralized Iterative Merging-And-Training
for Deep Learning Models", CVPR 2024.

调度单位统一定义: warmup_rounds / merge_every / finetune_rounds 的单位
全部是客户端本地通信轮 (一次 train() + 聚合流程为 1 轮), 与
client.num_local_epoch 解耦 (见 DIMAT_DFL_Implementation.md §1.6).
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import yaml


# ======================================================================
# 默认配置文件路径 (自动导入用)
# ======================================================================
# src/dimat/config.py -> src/dimat -> src -> experiment
_CONFIG_DIRNAME = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config",
)
DEFAULT_DIMAT_CONFIG_PATH = os.path.join(_CONFIG_DIRNAME, "config_dimat.yaml")

# 对齐目标可选值 (文档 §1.7): local=论文默认; random=随机选锚;
# medoid=共识中位数 (激活空间几何中位数); bfs=全局根节点为锚
VALID_ALIGN_TARGETS = ("local", "random", "medoid", "bfs")

# 预训练期行为可选值 (文档 §1.6): none=纯本地预训练; aggregate=朴素聚合
VALID_WARMUP_MODES = ("none", "aggregate")

# DIMAT 宿主聚合算法 (文档 §3.2): DIMAT 定义在聚合算子层面, DSpodFL 聚合
# 参数差值语义不兼容, 仅支持 dfedavg / dsgd
VALID_DIMAT_ALGORITHMS = ("dfedavg", "dsgd")

# 模块级缓存: 默认配置只从磁盘读取一次
_CACHED_DEFAULT_DIMAT_CONFIG: Optional["DIMATConfig"] = None


@dataclass
class LogConfig:
    verbose: bool = True


@dataclass
class DIMATConfig:
    """DIMAT 配置.

    Attributes:
        merge_every: 置换对齐间隔 (客户端本地通信轮); 每 merge_every 轮
                     执行一次激活匹配合并, 其余轮跳过聚合
        warmup_rounds: 预训练轮数 (本地通信轮); 前若干轮不置换
        warmup_mode: 预训练期行为, "none"(纯本地训练, 论文原始预训练) /
                     "aggregate"(DFedAvg 朴素聚合但不置换)
        finetune_rounds: 收尾微调轮数 (本地通信轮); 最后若干轮禁用合并
        align_target: 对齐锚点, "local"(邻居→本地, 论文默认) /
                      "random"(随机选锚, 跳出局部最优) /
                      "medoid"(共识中位数, 选与各候选对齐代价最小者) /
                      "bfs"(以全局根节点为锚, 需 bfs_root_node 或样本量上下文)
        bfs_root_node: bfs 模式下的根节点 ID; -1 表示由样本数量最多的节点自动
                       构造根节点 (需在 align_for_merge 调用时提供 sample_counts)
        probe_size: 激活匹配探针样本数 (本地训练集确定性子集)
        probe_shuffle: 每次合并是否重采探针
        self_in_merge: 合并是否含本地自项 π_ii·x_i
        bn_recalibrate: 合并后是否用本地探针重估 BN 运行统计
        bn_recalib_batches: BN 重校准前向批次数
        sinkhorn_iters: 异维兜底 Sinkhorn 迭代数 (等维走匈牙利, 不生效)
        sinkhorn_eps: 异维兜底 Sinkhorn 熵正则系数
        log: 日志配置
    """
    merge_every: int = 1
    warmup_rounds: int = 20
    warmup_mode: str = "none"
    finetune_rounds: int = 0
    align_target: str = "local"
    bfs_root_node: int = -1
    probe_size: int = 256
    probe_shuffle: bool = False
    self_in_merge: bool = True
    bn_recalibrate: bool = True
    bn_recalib_batches: int = 4
    sinkhorn_iters: int = 200
    sinkhorn_eps: float = 0.05
    log: LogConfig = field(default_factory=LogConfig)

    # ---------------- 构造 ----------------
    @classmethod
    def from_yaml(cls, yaml_path: str = None) -> "DIMATConfig":
        """从 YAML 文件加载配置, 默认使用 config/config_dimat.yaml."""
        path = yaml_path or DEFAULT_DIMAT_CONFIG_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"DIMAT 配置文件不存在: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DIMATConfig":
        """从字典构造配置 (带默认值与合法性校验)."""
        data = data or {}

        merge_every = int(data.get("merge_every", 1))
        if merge_every < 1:
            raise ValueError(f"merge_every 必须 >= 1, 实际: {merge_every}")

        warmup_rounds = int(data.get("warmup_rounds", 20))
        if warmup_rounds < 0:
            raise ValueError(f"warmup_rounds 必须 >= 0, 实际: {warmup_rounds}")

        finetune_rounds = int(data.get("finetune_rounds", 0))
        if finetune_rounds < 0:
            raise ValueError(f"finetune_rounds 必须 >= 0, 实际: {finetune_rounds}")

        warmup_mode = str(data.get("warmup_mode", "none")).lower()
        if warmup_mode not in VALID_WARMUP_MODES:
            raise ValueError(
                f"warmup_mode 必须是 {VALID_WARMUP_MODES} 之一, 实际: {warmup_mode}")

        align_target = str(data.get("align_target", "local")).lower()
        if align_target not in VALID_ALIGN_TARGETS:
            raise ValueError(
                f"align_target 必须是 {VALID_ALIGN_TARGETS} 之一, 实际: {align_target}")

        bfs_root_node = int(data.get("bfs_root_node", -1))

        probe_size = int(data.get("probe_size", 256))
        if probe_size < 16:
            raise ValueError(
                f"probe_size 过小 (<16) 激活匹配不稳定, 实际: {probe_size}")

        bn_recalib_batches = int(data.get("bn_recalib_batches", 4))
        if bn_recalib_batches < 1:
            raise ValueError(
                f"bn_recalib_batches 必须 >= 1, 实际: {bn_recalib_batches}")

        sinkhorn_iters = int(data.get("sinkhorn_iters", 200))
        if sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters 必须 >= 1, 实际: {sinkhorn_iters}")

        sinkhorn_eps = float(data.get("sinkhorn_eps", 0.05))
        if not (0.0 < sinkhorn_eps <= 1.0):
            raise ValueError(
                f"sinkhorn_eps 必须落在 (0, 1], 实际: {sinkhorn_eps}")

        return cls(
            merge_every=merge_every,
            warmup_rounds=warmup_rounds,
            warmup_mode=warmup_mode,
            finetune_rounds=finetune_rounds,
            align_target=align_target,
            bfs_root_node=bfs_root_node,
            probe_size=probe_size,
            probe_shuffle=bool(data.get("probe_shuffle", False)),
            self_in_merge=bool(data.get("self_in_merge", True)),
            bn_recalibrate=bool(data.get("bn_recalibrate", True)),
            bn_recalib_batches=bn_recalib_batches,
            sinkhorn_iters=sinkhorn_iters,
            sinkhorn_eps=sinkhorn_eps,
            log=LogConfig(**(data.get("log", {}) or {})),
        )

    # ---------------- 序列化 ----------------
    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典 (用于输出配置文件与 params 回填)."""
        return {
            "merge_every": self.merge_every,
            "warmup_rounds": self.warmup_rounds,
            "warmup_mode": self.warmup_mode,
            "finetune_rounds": self.finetune_rounds,
            "align_target": self.align_target,
            "bfs_root_node": self.bfs_root_node,
            "probe_size": self.probe_size,
            "probe_shuffle": self.probe_shuffle,
            "self_in_merge": self.self_in_merge,
            "bn_recalibrate": self.bn_recalibrate,
            "bn_recalib_batches": self.bn_recalib_batches,
            "sinkhorn_iters": self.sinkhorn_iters,
            "sinkhorn_eps": self.sinkhorn_eps,
            "log": {"verbose": self.log.verbose},
        }

    def save_yaml(self, out_path: str):
        """保存配置到 YAML 文件 (用于实验结果输出)."""
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)

    # ---------------- 辅助 ----------------
    def describe(self) -> str:
        """一行摘要 (用于日志)."""
        return (f"merge_every={self.merge_every} | "
                f"warmup={self.warmup_rounds}({self.warmup_mode}) | "
                f"finetune={self.finetune_rounds} | align={self.align_target} | "
                f"bfs_root={self.bfs_root_node} | "
                f"probe={self.probe_size} | self_in_merge={self.self_in_merge} | "
                f"bn_recalib={self.bn_recalibrate}×{self.bn_recalib_batches}")

    # ---------------- 调度判定 (单位: 客户端本地通信轮) ----------------
    def should_merge(self, local_round: int, num_round: int) -> bool:
        """本地通信轮 local_round (从 0 计) 是否为置换对齐轮.

        三重门控 (文档 §3.1):
          1) 预训练期 (local_round < warmup_rounds): 不置换;
          2) 收尾微调期 (local_round >= num_round - finetune_rounds,
             finetune_rounds > 0 时): 不合并;
          3) 合并间隔 (local_round % merge_every == 0): 非合并轮跳过聚合.
        """
        if local_round < self.warmup_rounds:
            return False
        if self.finetune_rounds > 0 and \
                local_round >= num_round - self.finetune_rounds:
            return False
        return local_round % self.merge_every == 0

    def should_aggregate_plain(self, local_round: int) -> bool:
        """预训练期是否执行朴素聚合 (不置换).

        仅 warmup_mode="aggregate" 且处于预训练期时为 True
        (文档 §1.6: 预训练期即共享信息, 正式合并阶段被对齐机制矫正).
        """
        return (local_round < self.warmup_rounds
                and self.warmup_mode == "aggregate")


def load_default_dimat_config(refresh: bool = False) -> DIMATConfig:
    """自动加载默认 DIMAT 配置 (带模块级缓存, 只读取磁盘一次).

    Args:
        refresh: True 时强制重新读取配置文件

    Returns:
        DIMATConfig 实例
    """
    global _CACHED_DEFAULT_DIMAT_CONFIG
    if refresh or _CACHED_DEFAULT_DIMAT_CONFIG is None:
        _CACHED_DEFAULT_DIMAT_CONFIG = DIMATConfig.from_yaml(DEFAULT_DIMAT_CONFIG_PATH)
    return _CACHED_DEFAULT_DIMAT_CONFIG
