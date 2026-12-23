"""PruneGrow（阶梯扩张 DFL）配置加载与校验（组织方式对齐 src/fedpfn/config.py）。"""
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import yaml

_CONFIG_DIRNAME = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config",
)
DEFAULT_PRUNEGROW_CONFIG_PATH = os.path.join(_CONFIG_DIRNAME, "config_prunegrow.yaml")

_CACHED_DEFAULT_PRUNEGROW_CONFIG: Optional["PruneGrowConfig"] = None


@dataclass
class PruneGrowConfig:
    alpha_min: float = 0.25
    alpha_max: float = 0.6
    L: int = 4
    g: int = 16
    order_seed_offset: int = 2000003
    n_lo: int = 100
    n_hi: int = 5000
    beta: float = 0.2
    W_0: float = 5.0
    eps_p: float = 0.01
    epsilon: float = 1e-8
    D_min: int = 10
    D_max: int = 60
    c_min: int = 2
    tau_min: int = 1
    gamma_0: float = 0.1
    T_ramp: int = 1

    @classmethod
    def from_yaml(cls, yaml_path: str = None) -> "PruneGrowConfig":
        path = yaml_path or DEFAULT_PRUNEGROW_CONFIG_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"PruneGrow 配置文件不存在: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PruneGrowConfig":
        data = data or {}
        cfg = cls(
            alpha_min=float(data.get("alpha_min", 0.25)),
            alpha_max=float(data.get("alpha_max", 0.6)),
            L=int(data.get("L", 4)),
            g=int(data.get("g", 16)),
            order_seed_offset=int(data.get("order_seed_offset", 2000003)),
            n_lo=int(data.get("n_lo", 100)),
            n_hi=int(data.get("n_hi", 5000)),
            beta=float(data.get("beta", 0.2)),
            W_0=float(data.get("W_0", 5.0)),
            eps_p=float(data.get("eps_p", 0.01)),
            epsilon=float(data.get("epsilon", 1e-8)),
            D_min=int(data.get("D_min", 10)),
            D_max=int(data.get("D_max", 60)),
            c_min=int(data.get("c_min", 2)),
            tau_min=int(data.get("tau_min", 1)),
            gamma_0=float(data.get("gamma_0", 0.1)),
            T_ramp=max(1, int(data.get("T_ramp", 1))),
        )
        cfg.validate()
        return cfg

    def validate(self):
        if not (0.0 < self.alpha_min <= self.alpha_max < 1.0):
            raise ValueError(
                f"PruneGrow 要求 0<alpha_min<=alpha_max<1, 实际 "
                f"alpha_min={self.alpha_min}, alpha_max={self.alpha_max}")
        if self.L < 1 or self.g < 1:
            raise ValueError(f"PruneGrow 要求 L>=1, g>=1, 实际 L={self.L}, g={self.g}")
        if self.n_lo <= 0 or self.n_hi <= self.n_lo:
            raise ValueError(
                f"PruneGrow 要求 0<n_lo<n_hi, 实际 n_lo={self.n_lo}, n_hi={self.n_hi}")
        if not (0.0 < self.beta <= 1.0):
            raise ValueError(f"PruneGrow 要求 0<beta<=1, 实际 beta={self.beta}")
        if self.W_0 <= 0 or self.epsilon <= 0 or self.eps_p <= 0:
            raise ValueError("PruneGrow 要求 W_0/epsilon/eps_p 均为正")
        if self.D_min < 0 or self.D_max <= self.D_min:
            raise ValueError(
                f"PruneGrow 要求 0<=D_min<D_max, 实际 D_min={self.D_min}, D_max={self.D_max}")
        if self.c_min < 1 or self.tau_min < 0:
            raise ValueError("PruneGrow 要求 c_min>=1, tau_min>=0")
        if not (0.0 < self.gamma_0 <= 1.0):
            raise ValueError(f"PruneGrow 要求 0<gamma_0<=1, 实际 gamma_0={self.gamma_0}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alpha_min": self.alpha_min, "alpha_max": self.alpha_max,
            "L": self.L, "g": self.g,
            "order_seed_offset": self.order_seed_offset,
            "n_lo": self.n_lo, "n_hi": self.n_hi,
            "beta": self.beta, "W_0": self.W_0, "eps_p": self.eps_p,
            "epsilon": self.epsilon, "D_min": self.D_min, "D_max": self.D_max,
            "c_min": self.c_min, "tau_min": self.tau_min,
            "gamma_0": self.gamma_0, "T_ramp": self.T_ramp,
        }

    def save_yaml(self, out_path: str):
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)

    def describe(self) -> str:
        return (f"alpha=[{self.alpha_min},{self.alpha_max}] L={self.L} g={self.g} | "
                f"W0={self.W_0} eps_p={self.eps_p} D=[{self.D_min},{self.D_max}] | "
                f"c_min={self.c_min} tau_min={self.tau_min}")


def load_default_prunegrow_config(refresh: bool = False) -> PruneGrowConfig:
    global _CACHED_DEFAULT_PRUNEGROW_CONFIG
    if refresh or _CACHED_DEFAULT_PRUNEGROW_CONFIG is None:
        _CACHED_DEFAULT_PRUNEGROW_CONFIG = PruneGrowConfig.from_yaml(
            DEFAULT_PRUNEGROW_CONFIG_PATH)
    return _CACHED_DEFAULT_PRUNEGROW_CONFIG
