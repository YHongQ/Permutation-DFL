"""子集构造配置加载与校验 (纯通信轮次线性驱动 + 自适应初始比例).

客户端按本地通信轮次 t 决策:
  t = 0      : 全量 trainset 训练 (无原型, 不筛选)
  1 <= t < T  : 动态配比两阶段筛选 (真实样本)
  t >= T      : 全量 trainset 训练 (停止筛选/原型传输)

动态配比公式 (基于标准化熵的自适应初始比例):
  ρ₀ⁱ = ρ_min + (ρ_max - ρ_min) · H_normⁱ    # 自适应初始比例
  ρ(t) = ρ₀ⁱ + (1 - ρ₀ⁱ) · t/T               # 从 ρ₀ⁱ 线性增长到 1.0
  D(t) = D_Select(t) = N · ρ(t)               # 总训练量 = 筛选样本数
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any
import yaml


@dataclass
class FeatureConfig:
    batch_size: int = 256
    l2_normalize: bool = True


@dataclass
class LogConfig:
    verbose: bool = True


@dataclass
class SubsetConfig:
    """子集构造配置 (纯通信轮次线性驱动 + 自适应初始比例).

    动态配比公式:
      ρ₀ⁱ = ρ_min + (ρ_max - ρ_min) · H_normⁱ  # 自适应初始比例 (基于标准化熵)
      ρ(t) = ρ₀ⁱ + (1 - ρ₀ⁱ) · t/T             # 总数据比例: ρ₀ⁱ → 1.0
      D(t) = D_Select(t) = N · ρ(t)             # 总训练量 = 筛选样本数

    客户端本地轮次 t 决策:
      t = 0      : 全量 trainset 训练 (无原型)
      1 <= t < T  : 动态配比两阶段筛选 (真实样本)
      t >= T      : 全量 trainset 训练 (停止筛选/原型传输)

    selection_method 控制子集样本筛选策略:
      "pm"     : Prototype Margin 两阶段筛选 (默认, 原方法)
      "random" : 随机不放回抽样 (对照实验基线, 不依赖 PM 评分)
    """
    T: int = 40                          # 通信周期长度
    rho_min: float = 0.3                 # 自适应初始比例下限
    rho_max: float = 0.8                 # 自适应初始比例上限
    entropy_bins: int = 10               # 熵计算分箱数 (保留参数, 当前实现直接使用标签)
    rho_0: float = 0.6                   # 运行时由自适应计算覆盖, 配置中保留默认值仅用于回退
    selection_method: str = "pm"         # 选择方法: "pm"=Prototype Margin 两阶段筛选, "random"=随机选择
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    log: LogConfig = field(default_factory=LogConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "SubsetConfig":
        """从 YAML 文件加载配置."""
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"子集配置文件不存在: {yaml_path}")
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubsetConfig":
        """从字典构造配置 (带默认值)."""
        selection_method = str(data.get("selection_method", "pm")).lower()
        if selection_method not in ("pm", "random"):
            raise ValueError(
                f"selection_method 必须是 'pm' 或 'random', 实际: {selection_method}")
        return cls(
            T=int(data.get("T", 40)),
            rho_min=float(data.get("rho_min", 0.3)),
            rho_max=float(data.get("rho_max", 0.8)),
            entropy_bins=int(data.get("entropy_bins", 10)),
            rho_0=float(data.get("rho_0", 0.6)),  # 回退默认值, 运行时由自适应覆盖
            selection_method=selection_method,
            feature=FeatureConfig(**data.get("feature", {})),
            log=LogConfig(**data.get("log", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典 (用于输出配置文件)."""
        return {
            "T": self.T,
            "rho_min": self.rho_min,
            "rho_max": self.rho_max,
            "entropy_bins": self.entropy_bins,
            "rho_0": self.rho_0,
            "selection_method": self.selection_method,
            "feature": {
                "batch_size": self.feature.batch_size,
                "l2_normalize": self.feature.l2_normalize,
            },
            "log": {"verbose": self.log.verbose},
        }

    def save_yaml(self, out_path: str):
        """保存配置到 YAML 文件 (用于实验结果输出)."""
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)

    # --- 自适应初始比例计算 ---
    def compute_adaptive_rho0(self, H_norm: float, n_i: int, num_classes: int) -> float:
        """基于标准化熵计算客户端自适应初始比例 ρ₀ⁱ.

        ρ₀ⁱ = ρ_min + (ρ_max - ρ_min) · H_normⁱ
        硬约束: ρ₀ⁱ · N ≥ |{k: n_k > 0}| (每个非空类至少能选1个样本)

        Args:
            H_norm: 客户端数据分布的标准化熵 ∈ [0, 1]
            n_i: 客户端样本总数 N
            num_classes: 类别数 K (仅用于日志, 实际硬约束使用非空类数)

        Returns:
            rho_0: 自适应初始比例 ∈ [rho_min, rho_max]
        """
        # 线性映射: 偏斜越严重 (H_norm 越小), 初始比例越低
        rho_0 = self.rho_min + (self.rho_max - self.rho_min) * H_norm

        # 硬约束: ρ₀ⁱ · N ≥ |{k: n_k > 0}|
        # 注: 此处仅用 num_classes 作为上界估计, 实际非空类数由调用方传入更精确
        # 调用方 (constructor) 会基于真实标签再次校验
        if n_i > 0 and num_classes > 0:
            min_required = num_classes / n_i  # 每个非空类至少1个样本
            if rho_0 < min_required:
                rho_0 = min_required

        # 截断到 [rho_min, rho_max]
        return max(self.rho_min, min(rho_0, self.rho_max))

    # --- 动态配比计算辅助方法 ---
    def rho(self, t: int, rho_0: float = None) -> float:
        """总数据比例 ρ(t) = ρ₀ + (1-ρ₀)·t/T.

        Args:
            t: 通信轮次
            rho_0: 自适应初始比例 (None 时使用 self.rho_0)
        """
        r0 = self.rho_0 if rho_0 is None else rho_0
        if t <= 0:
            return r0
        if t >= self.T:
            return 1.0
        return r0 + (1.0 - r0) * t / self.T

    def is_full_train(self, t: int) -> bool:
        """是否使用全量 trainset 训练 (t=0 或 t>=T)."""
        return t <= 0 or t >= self.T
