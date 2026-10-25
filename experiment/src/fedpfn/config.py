"""TNA-PFN (FedPFN) 配置加载与校验 (组织方式对齐 src/pan/config.py)."""
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple
import yaml

_CONFIG_DIRNAME = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config",
)
# 公开配置段为 tna, 默认参数文件命名 config_tna.yaml (与 config_<method>.yaml 约定一致)
DEFAULT_FEDPFN_CONFIG_PATH = os.path.join(_CONFIG_DIRNAME, "config_tna.yaml")

VALID_VARIANTS = ("fedpfn", "fedpnu")
VALID_ANCHORS = ("random", "magnitude")

_CACHED_DEFAULT_FEDPFN_CONFIG: Optional["FedPFNConfig"] = None


@dataclass
class LogConfig:
    verbose: bool = True


@dataclass
class FedPFNConfig:
    variant: str = "fedpfn"          # "fedpfn" / "fedpnu"
    rho: float = 0.4                 # 冻结比例
    delta_t: float = 500.0           # 掩码更新间隔 (虚拟秒)
    anchor: str = "random"           # "random" / "magnitude"
    mask_bias: bool = False          # 是否掩码 bias
    exclude_patterns: Tuple[str, ...] = ("bn", "norm")
    mask_seed_offset: int = 1000003  # 与 i_seed 叠加, 避免随机流冲突
    log: LogConfig = field(default_factory=LogConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str = None) -> "FedPFNConfig":
        path = yaml_path or DEFAULT_FEDPFN_CONFIG_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"TNA-PFN 配置文件不存在: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FedPFNConfig":
        data = data or {}
        variant = str(data.get("variant", "fedpfn")).lower()
        if variant not in VALID_VARIANTS:
            raise ValueError(f"variant 必须是 {VALID_VARIANTS} 之一, 实际: {variant}")
        anchor = str(data.get("anchor", "random")).lower()
        if anchor not in VALID_ANCHORS:
            raise ValueError(f"anchor 必须是 {VALID_ANCHORS} 之一, 实际: {anchor}")
        rho = float(data.get("rho", 0.4))
        if not (0.0 <= rho < 1.0):
            raise ValueError(f"rho 必须落在 [0, 1), 实际: {rho}")
        delta_t = float(data.get("delta_t", 500.0))
        if delta_t <= 0:
            raise ValueError(f"delta_t 必须 > 0, 实际: {delta_t}")
        return cls(
            variant=variant, rho=rho, delta_t=delta_t, anchor=anchor,
            mask_bias=bool(data.get("mask_bias", False)),
            exclude_patterns=tuple(data.get("exclude_patterns", ["bn", "norm"])),
            mask_seed_offset=int(data.get("mask_seed_offset", 1000003)),
            log=LogConfig(**(data.get("log", {}) or {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant": self.variant, "rho": self.rho, "delta_t": self.delta_t,
            "anchor": self.anchor, "mask_bias": self.mask_bias,
            "exclude_patterns": list(self.exclude_patterns),
            "mask_seed_offset": self.mask_seed_offset,
            "log": {"verbose": self.log.verbose},
        }

    def save_yaml(self, out_path: str):
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)

    def describe(self) -> str:
        return (f"variant={self.variant} | rho={self.rho} | "
                f"delta_t={self.delta_t} | anchor={self.anchor}")

    def is_disabled(self) -> bool:
        """rho=0 时退化为普通训练 (用于自检退化一致性)."""
        return self.rho == 0.0


def load_default_fedpfn_config(refresh: bool = False) -> "FedPFNConfig":
    global _CACHED_DEFAULT_FEDPFN_CONFIG
    if refresh or _CACHED_DEFAULT_FEDPFN_CONFIG is None:
        _CACHED_DEFAULT_FEDPFN_CONFIG = FedPFNConfig.from_yaml(
            DEFAULT_FEDPFN_CONFIG_PATH)
    return _CACHED_DEFAULT_FEDPFN_CONFIG
