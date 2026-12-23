"""DGSR 配置：只保留"重置多少、持续多久、如何衰减"几个直观超参.

每层重置哪些神经元不由超参指定 —— 由本地一批样本前向推理得到的
激活变化决定（见 diagnose.py）。

参数说明见 config/config_dgsr.yaml。
"""
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import yaml

_CONFIG_DIRNAME = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config",
)
DEFAULT_DGSR_CONFIG_PATH = os.path.join(_CONFIG_DIRNAME, "config_dgsr.yaml")

# 分布偏差参考值（TV 距离达到它时，客户端取满 reset_ratio_max）。
# 这是方法内部的归一化常数，不作为可调超参暴露。
D_REF = 0.5

_CACHED_DEFAULT_DGSR_CONFIG: Optional["DGSRConfig"] = None


@dataclass
class DGSRConfig:
    # 重置持续多少轮通信：到第 r_sub 轮时重置比例降为 0（R_Sub）
    r_sub: int = 100
    # 初始重置比例上限（0-1）：单个客户端每轮最多重置的参数比例
    reset_ratio_max: float = 0.10
    # 衰减曲线指数：>1 时"前期降得快、后期降得慢"；=1 为线性
    decay_power: float = 2.0
    # 本地前向推理用的样本数（一批）
    probe_size: int = 256
    # 激活变化敏感阈值：变化超过它才认为是受聚合影响的神经元
    sensitive_threshold: float = 0.10

    @classmethod
    def from_yaml(cls, yaml_path: str = None) -> "DGSRConfig":
        path = yaml_path or DEFAULT_DGSR_CONFIG_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"DGSR 配置文件不存在: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DGSRConfig":
        data = data or {}
        cfg = cls(
            r_sub=int(data.get("r_sub", 100)),
            reset_ratio_max=float(data.get("reset_ratio_max", 0.10)),
            decay_power=float(data.get("decay_power", 2.0)),
            probe_size=int(data.get("probe_size", 256)),
            sensitive_threshold=float(data.get("sensitive_threshold", 0.10)),
        )
        cfg.validate()
        return cfg

    def validate(self):
        if self.r_sub < 1:
            raise ValueError(f"DGSR 要求 r_sub>=1, 实际 {self.r_sub}")
        if not (0.0 < self.reset_ratio_max <= 1.0):
            raise ValueError(
                f"DGSR 要求 0<reset_ratio_max<=1, 实际 {self.reset_ratio_max}")
        if self.decay_power <= 0:
            raise ValueError(f"DGSR 要求 decay_power>0, 实际 {self.decay_power}")
        if self.probe_size < 1:
            raise ValueError(f"DGSR 要求 probe_size>=1, 实际 {self.probe_size}")
        if self.sensitive_threshold <= 0:
            raise ValueError(
                f"DGSR 要求 sensitive_threshold>0, 实际 {self.sensitive_threshold}")

    def initial_ratio(self, d_k: float) -> float:
        """按邻居分布偏差得到该客户端的初始重置比例（0-1）。

        d_k 越大（本地与邻居分布差得越多）→ 取越接近 reset_ratio_max；
        偏差为 0 时初始比例为 0（聚合不会造成错位，无需重置）。
        """
        return float(self.reset_ratio_max * min(1.0, max(0.0, d_k) / D_REF))

    def decay_factor(self, round_idx: int) -> float:
        """重置比例随通信轮次的衰减系数：前期快、后期慢。

        gamma(t) = (1 - t / r_sub) ^ decay_power，t >= r_sub 时为 0。
        decay_power > 1 时前半段下降快于线性，后半段下降慢于线性。
        """
        x = 1.0 - min(1.0, max(0, int(round_idx)) / float(self.r_sub))
        return float(x ** self.decay_power)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "r_sub": self.r_sub,
            "reset_ratio_max": self.reset_ratio_max,
            "decay_power": self.decay_power,
            "probe_size": self.probe_size,
            "sensitive_threshold": self.sensitive_threshold,
        }

    def save_yaml(self, out_path: str):
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)

    def describe(self) -> str:
        return (f"r_sub={self.r_sub} | 初始比例上限={self.reset_ratio_max} | "
                f"衰减指数={self.decay_power} | 前向样本={self.probe_size} | "
                f"敏感阈值={self.sensitive_threshold}")


def load_default_dgsr_config(refresh: bool = False) -> DGSRConfig:
    global _CACHED_DEFAULT_DGSR_CONFIG
    if refresh or _CACHED_DEFAULT_DGSR_CONFIG is None:
        _CACHED_DEFAULT_DGSR_CONFIG = DGSRConfig.from_yaml(DEFAULT_DGSR_CONFIG_PATH)
    return _CACHED_DEFAULT_DGSR_CONFIG
