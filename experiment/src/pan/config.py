"""PAN (位置感知神经元) 配置加载与校验.

组织方式对齐 src/subset_constructor/config.py:
  - 细节参数全部集中在 config/config_pan.yaml (由程序自动加载)
  - 主配置 config_default.yaml 中只保留开关 method.name: "pan"
  - 实验结束时会把运行期实际生效的参数随结果输出

支持的位置编码 (论文 Eq.2~Eq.5):
  "add" (PAN+): h = f(W·h + b + e),  e_j = A · sin(2π·T·j/J)
  "mul" (PAN◦): h = f((W·h + b) ⊙ e), e_j = 1 + A · sin(2π·T·j/J)

默认值依据 (论文主实验): pe_op="mul" (PAN◦), pe_alpha=0.1 (mul 甜蜜点),
pe_t=1.0, pe_ratio=1.0 — 见 PAN_Consistency_Audit.md §5.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import yaml


# ======================================================================
# 默认配置文件路径 (自动导入用)
# ======================================================================
# src/pan/config.py -> src/pan -> src -> experiment
_CONFIG_DIRNAME = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config",
)
DEFAULT_PAN_CONFIG_PATH = os.path.join(_CONFIG_DIRNAME, "config_pan.yaml")

# 支持的位置编码操作类型
VALID_PE_OPS = ("add", "mul")

# 模型自动切换映射: 基础模型名 -> 带 PAN 的模型变体名
# 开启 PAN 且 auto_switch_model=true 时, system.model 会被自动替换为右侧名字
# 未列入的模型 (CNN/MobileNetV2/VGG*) 暂无 PAN 变体, 主配置解析时会明确报错,
# 不会静默退化为无增强的基线 (见 config_loader.resolve_method).
PAN_MODEL_MAP: Dict[str, str] = {
    "AlexCifarNet": "AlexCifarNetPAN",
    "LeNet": "LeNetPAN",
    "MLP": "MLPPAN",
    "ResNet8": "ResNet8PAN",
    "ResNet18": "ResNet18PAN",
    "ResNet34": "ResNet34PAN",
    "ResNet50": "ResNet50PAN",
    "ResNet101": "ResNet101PAN",
    "ResNet152": "ResNet152PAN",
}

# 模块级缓存: 默认配置只从磁盘读取一次
_CACHED_DEFAULT_PAN_CONFIG: Optional["PANConfig"] = None


@dataclass
class LogConfig:
    verbose: bool = True


@dataclass
class PANConfig:
    """PAN 配置.

    Attributes:
        pe_way: 位置编码函数 ("sin")
        pe_t: 周期 T
        pe_op: 位置编码类型, "add"(PAN+) / "mul"(PAN◦), 默认 "mul"
               (论文主实验以 PAN◦ 为主, Fig.9/12 最优结果集中在 mul)
        pe_alpha: 幅度 A (A=0 时退化为普通神经元); mul 默认 0.1 (论文甜蜜点)
        pe_ratio: 参与位置编码的通道比例 ∈ (0, 1]
        auto_switch_model: 是否自动把 system.model 切换为 PAN 变体
        log: 日志配置
    """
    pe_way: str = "sin"
    pe_t: float = 1.0
    pe_op: str = "mul"
    pe_alpha: float = 0.1
    pe_ratio: float = 1.0
    auto_switch_model: bool = True
    log: LogConfig = field(default_factory=LogConfig)

    # ---------------- 构造 ----------------
    @classmethod
    def from_yaml(cls, yaml_path: str = None) -> "PANConfig":
        """从 YAML 文件加载配置, 默认使用 config/config_pan.yaml."""
        path = yaml_path or DEFAULT_PAN_CONFIG_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"PAN 配置文件不存在: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PANConfig":
        """从字典构造配置 (带默认值与合法性校验)."""
        data = data or {}
        pe_way = str(data.get("pe_way", "sin")).lower()
        if pe_way != "sin":
            raise ValueError(
                f"pe_way 当前仅支持 'sin', 实际: {pe_way}")

        pe_op = str(data.get("pe_op", "mul")).lower()
        if pe_op not in VALID_PE_OPS:
            raise ValueError(
                f"pe_op 必须是 'add'(PAN+) 或 'mul'(PAN◦), 实际: {pe_op}")

        pe_t = float(data.get("pe_t", 1.0))
        if pe_t < 0:
            raise ValueError(f"pe_t (周期 T) 必须 >= 0, 实际: {pe_t}")

        pe_ratio = float(data.get("pe_ratio", 1.0))
        if not (0.0 < pe_ratio <= 1.0):
            raise ValueError(
                f"pe_ratio 必须落在 (0, 1], 实际: {pe_ratio}")

        return cls(
            pe_way=pe_way,
            pe_t=pe_t,
            pe_op=pe_op,
            pe_alpha=float(data.get("pe_alpha", 0.1)),
            pe_ratio=pe_ratio,
            auto_switch_model=bool(data.get("auto_switch_model", True)),
            log=LogConfig(**(data.get("log", {}) or {})),
        )

    # ---------------- 序列化 ----------------
    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典 (用于输出配置文件)."""
        return {
            "pe_way": self.pe_way,
            "pe_t": self.pe_t,
            "pe_op": self.pe_op,
            "pe_alpha": self.pe_alpha,
            "pe_ratio": self.pe_ratio,
            "auto_switch_model": self.auto_switch_model,
            "log": {"verbose": self.log.verbose},
        }

    def save_yaml(self, out_path: str):
        """保存配置到 YAML 文件 (用于实验结果输出)."""
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)

    # ---------------- 辅助 ----------------
    def describe(self) -> str:
        """一行摘要 (用于日志)."""
        return (f"pe_way={self.pe_way} | pe_t={self.pe_t} | "
                f"pe_op={self.pe_op} | pe_alpha={self.pe_alpha} | "
                f"pe_ratio={self.pe_ratio}")

    def is_disabled(self) -> bool:
        """位置编码是否退化为普通神经元 (用于自检退化一致性)."""
        return self.pe_alpha == 0.0 or self.pe_t == 0.0


def load_default_pan_config(refresh: bool = False) -> PANConfig:
    """自动加载默认 PAN 配置 (带模块级缓存, 只读取磁盘一次).

    Args:
        refresh: True 时强制重新读取配置文件

    Returns:
        PANConfig 实例
    """
    global _CACHED_DEFAULT_PAN_CONFIG
    if refresh or _CACHED_DEFAULT_PAN_CONFIG is None:
        _CACHED_DEFAULT_PAN_CONFIG = PANConfig.from_yaml(DEFAULT_PAN_CONFIG_PATH)
    return _CACHED_DEFAULT_PAN_CONFIG


def has_pan_variant(base_model_name: str) -> bool:
    """判断基础模型是否有对应的 PAN 变体 (见 PAN_MODEL_MAP)."""
    return base_model_name in PAN_MODEL_MAP


def resolve_pan_model_name(base_model_name: str,
                           auto_switch: bool = True) -> str:
    """把基础模型名映射为带 PAN 的模型变体名.

    Args:
        base_model_name: 如 "AlexCifarNet"
        auto_switch: False 时直接返回原名

    Returns:
        存在映射时返回 PAN 变体名, 否则返回原名
        (调用方应先用 has_pan_variant 校验, 详见
         config_loader.resolve_method 的 pan 分支)
    """
    if not auto_switch:
        return base_model_name
    return PAN_MODEL_MAP.get(base_model_name, base_model_name)
