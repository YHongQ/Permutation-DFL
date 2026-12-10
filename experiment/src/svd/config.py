"""SVD 低秩分解方法配置加载与校验 (组织方式对齐 src/fedpfn/config.py)."""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import yaml

_CONFIG_DIRNAME = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config",
)
DEFAULT_SVD_CONFIG_PATH = os.path.join(_CONFIG_DIRNAME, "config_svd.yaml")

VALID_LEVELS = ("Low", "Medium", "High")

_CACHED_DEFAULT_SVD_CONFIG: Optional["SVDConfig"] = None


@dataclass
class LogConfig:
    verbose: bool = True


@dataclass
class SVDConfig:
    rank_ratio: float = 0.3
    oversample: int = 10
    niter: int = 2
    reference_level: str = "High"
    time_baseline_ms: Dict[str, float] = field(default_factory=dict)
    fallback_per_layer_ms: float = 1.0
    fallback_ms_per_million_params: float = 10.0
    noise_std: float = 0.1
    noise_clip: Tuple[float, float] = (0.5, 2.0)
    # 任务前标定协议参数（与运行时标定结果 calibration 区分）
    benchmark: Dict[str, Any] = field(default_factory=dict)
    log: LogConfig = field(default_factory=LogConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str = None) -> "SVDConfig":
        path = yaml_path or DEFAULT_SVD_CONFIG_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"SVD 配置文件不存在: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SVDConfig":
        data = data or {}
        rank_ratio = float(data.get("rank_ratio", 0.3))
        if not (0.0 < rank_ratio <= 1.0):
            raise ValueError(f"rank_ratio 必须落在 (0, 1], 实际: {rank_ratio}")
        reference_level = str(data.get("reference_level", "High"))
        if reference_level not in VALID_LEVELS:
            raise ValueError(f"reference_level 必须是 {VALID_LEVELS} 之一, 实际: {reference_level}")
        oversample = int(data.get("oversample", 10))
        niter = int(data.get("niter", 2))
        if oversample < 0 or niter < 0:
            raise ValueError("oversample/niter 必须 >= 0")
        noise_std = float(data.get("noise_std", 0.1))
        if noise_std < 0:
            raise ValueError("noise_std 必须 >= 0")
        clip = tuple(float(x) for x in (data.get("noise_clip", [0.5, 2.0]) or [0.5, 2.0]))
        if len(clip) != 2 or clip[0] <= 0 or clip[1] < clip[0]:
            raise ValueError(f"noise_clip 必须为 [min,max] 且 0<min<=max, 实际: {clip}")
        baselines = {str(k): float(v) for k, v in (data.get("time_baseline_ms", {}) or {}).items()}
        benchmark = dict(data.get("benchmark", {}) or {})
        policy = benchmark.get("gpu_busy_policy")
        if policy is not None and str(policy).strip().lower() not in ("abort", "warn_and_continue"):
            raise ValueError(
                f"benchmark.gpu_busy_policy 必须是 abort/warn_and_continue, 实际: {policy}")
        return cls(
            rank_ratio=rank_ratio,
            oversample=oversample,
            niter=niter,
            reference_level=reference_level,
            time_baseline_ms=baselines,
            fallback_per_layer_ms=float(data.get("fallback_per_layer_ms", 1.0)),
            fallback_ms_per_million_params=float(data.get("fallback_ms_per_million_params", 10.0)),
            noise_std=noise_std,
            noise_clip=(clip[0], clip[1]),
            benchmark=benchmark,
            log=LogConfig(**(data.get("log", {}) or {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank_ratio": self.rank_ratio,
            "oversample": self.oversample,
            "niter": self.niter,
            "reference_level": self.reference_level,
            "time_baseline_ms": dict(self.time_baseline_ms),
            "fallback_per_layer_ms": self.fallback_per_layer_ms,
            "fallback_ms_per_million_params": self.fallback_ms_per_million_params,
            "noise_std": self.noise_std,
            "noise_clip": list(self.noise_clip),
            "benchmark": dict(self.benchmark),
            "log": {"verbose": self.log.verbose},
        }

    def save_yaml(self, out_path: str):
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)

    def describe(self) -> str:
        return (f"rank_ratio={self.rank_ratio} | oversample={self.oversample} | "
                f"niter={self.niter} | noise_std={self.noise_std}")


def load_default_svd_config(refresh: bool = False) -> "SVDConfig":
    global _CACHED_DEFAULT_SVD_CONFIG
    if refresh or _CACHED_DEFAULT_SVD_CONFIG is None:
        _CACHED_DEFAULT_SVD_CONFIG = SVDConfig.from_yaml(DEFAULT_SVD_CONFIG_PATH)
    return _CACHED_DEFAULT_SVD_CONFIG
