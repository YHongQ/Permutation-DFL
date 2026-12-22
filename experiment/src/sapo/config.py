"""Configuration for Shared Asymmetric Preconditioned Optimization (SAPO)."""

import os
from dataclasses import dataclass
from typing import Any, Dict

import yaml

_DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config", "config_sapo.yaml",
)


@dataclass(frozen=True)
class SAPOConfig:
    strength: float = 0.08
    scale_min: float = 0.80
    scale_max: float = 1.25
    seed_offset: int = 20261222
    log_verbose: bool = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SAPOConfig":
        data = data or {}
        log_node = data.get("log", {}) or {}
        verbose = log_node.get("verbose", True)
        if isinstance(verbose, str):
            verbose = verbose.strip().lower() in ("true", "1", "yes", "on")
        result = cls(
            strength=float(data.get("strength", 0.08)),
            scale_min=float(data.get("scale_min", 0.80)),
            scale_max=float(data.get("scale_max", 1.25)),
            seed_offset=int(data.get("seed_offset", 20261222)),
            log_verbose=bool(verbose),
        )
        result.validate()
        return result

    @classmethod
    def from_yaml(cls, path: str = None) -> "SAPOConfig":
        path = path or _DEFAULT_PATH
        if not os.path.isfile(path):
            raise FileNotFoundError(f"SAPO config missing: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def validate(self) -> None:
        if self.strength < 0:
            raise ValueError("SAPO strength must be >= 0")
        if not (0 < self.scale_min <= 1 <= self.scale_max):
            raise ValueError("SAPO requires 0 < scale_min <= 1 <= scale_max")
        if self.seed_offset < 0:
            raise ValueError("SAPO seed_offset must be >= 0")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strength": self.strength,
            "scale_min": self.scale_min,
            "scale_max": self.scale_max,
            "seed_offset": self.seed_offset,
            "log": {"verbose": self.log_verbose},
        }

    def save_yaml(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, allow_unicode=True, sort_keys=False)


def load_default_sapo_config() -> SAPOConfig:
    return SAPOConfig.from_yaml()
