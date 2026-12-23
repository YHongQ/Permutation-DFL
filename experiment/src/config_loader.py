# src/config_loader.py
"""配置加载模块：YAML 深合并 + 方法层选择解析."""

import os
import warnings
from typing import Optional

import yaml


# --- 可选的方法层 Machine (与 algorithm 执行层并列, 互斥) ---
# "none"  : 不使用增强方法 (默认)
# "pan"   : PAN 位置感知神经元 (CVPR 2022), 位置编码参数见 config/config_pan.yaml
# "subset": 子集构造 (动态配比 + 两阶段筛选), 参数见 config/config_subset.yaml
# "dimat" : DIMAT 去中心化迭代合并-训练 (CVPR 2024), 激活匹配对齐合并,
#           参数见 config/config_dimat.yaml; 宿主算法仅 dfedavg/dsgd
# "tna"   : TNA-PFN 训练时神经元对齐 + 固定神经元锚点 (TPAMI 2026, Li et al.),
#           参数见 config/config_tna.yaml; 内部实现模块为 src/fedpfn/ (FedPFN 命名)
# "svd"   : 30% 截断 SVD 低秩分解, 传输 U/S/V 因子并在聚合端还原;
#           参数见 config/config_svd.yaml; 内部实现模块为 src/svd/
# "prunegrow": 阶梯扩张 DFL — 共享嵌套通道组掩码 + 数据量决定起点 +
#           本地损失平台触发扩张 + 邻居继承/同层随机补参;
#           参数见 config/config_prunegrow.yaml; 仅支持 algorithm=dfedavg;
#           内部实现模块为 src/prunegrow/
# "dgsr"  : 聚合后重置敏感神经元 — 一批本地样本前向比较激活变化, 变化大的
#           按预算重新初始化; 超参只有比例/持续轮数/衰减曲线等 5 项, 不指定层;
#           参数见 config/config_dgsr.yaml; 仅支持 algorithm=dfedavg;
#           内部实现模块为 src/dgsr/; 模拟时间保持现状.
# 扩展新方法: 在下方 UNIMPLEMENTED_METHOD_DOCS 之外的名字, 需新增
#            config/config_<name>.yaml + 在 resolve_method 中补充自动设置分支.
VALID_METHOD_NAMES = ("none", "pan", "subset", "dimat", "tna", "svd",
                      "prunegrow", "dgsr")

# 已注册但尚未实现的方法 -> 实现文档路径提示 (启动时抛 NotImplementedError,
# 避免静默退化为无增强的基线, 参见 resolve_method).
# 注意: "tna" 已实现 (TNA-PFN / FedPFN, 见 src/fedpfn/ 与
#       TNA-PFN_DFL_Implementation.md), 不再列入下方未实现占位字典.
UNIMPLEMENTED_METHOD_DOCS: dict = {}


def _deep_merge(base: dict, override: dict) -> dict:
    """递归深合并：override 覆盖 base."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(default_path: str, override_path: Optional[str] = None) -> dict:
    """加载默认配置，可选叠加实验组配置（深合并）.

    参数:
        default_path: 默认配置路径
        override_path: 实验组配置路径（可选）
    返回:
        合并后的配置 dict
    """
    with open(default_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if override_path and os.path.exists(override_path):
        with open(override_path, "r", encoding="utf-8") as f:
            override = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, override)
    return cfg


def _get_bool(node, key: str, default: bool = False) -> bool:
    """从配置节点读取布尔开关 (兼容 true/false 字符串写法)."""
    if not isinstance(node, dict):
        return default
    value = node.get(key, None)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "yes", "1", "on")


def resolve_method(config: dict) -> str:
    """解析「方法层」选择并完成自动设置 (幂等, 可重复调用).

    两套写法:
      1) 新写法 (推荐): method.name ∈ {none, pan, subset, dimat, tna},
          优先级最高; 与旧开关冲突时以 method.name 为准, 另一种方法被强制
          关闭并给出告警.
      2) 旧写法: 只有 pan.enabled / subset_construct.enabled / dimat.enabled;
          此时任意两个同时为 true 视为配置冲突, 直接抛 ValueError 并给出修正提示.

    dimat / tna 说明:
      - dimat 已完整实现 (去中心化迭代合并-训练, 见 src/dimat/ 与
        DIMAT_DFL_Implementation.md); 宿主算法仅支持 dfedavg/dsgd.
      - tna 已完整实现 (TNA-PFN / FedPFN 训练时神经元对齐 + 固定神经元锚点,
        TPAMI 2026, 见 src/fedpfn/ 与 TNA-PFN_DFL_Implementation.md);
        细节参数来自 config/config_tna.yaml, 与四种 algorithm 正交可组合.

    自动设置内容 (以 pan/dimat/tna 为例):
      - pan: 校验 system.model 存在 PAN 变体 (无变体时明确报错, 不静默
        退化基线); 加载 config/config_pan.yaml 回填 params; auto_switch_model
        时把 system.model 映射为 PAN 变体 (结果目录名随之体现);
      - dimat: 加载 config/config_dimat.yaml 回填 params + 宿主算法校验.
      - tna: 加载 config/config_tna.yaml 回填 params (不修改模型结构).

    Args:
        config: 合并后的配置 dict (会被就地修改)

    Returns:
        解析后生效的方法名: "none" / "pan" / "subset" / "dimat" / "tna"

    Raises:
        ValueError: method.name 取值非法, 旧写法下多种方法同时开启,
                    pan 模式下模型无 PAN 变体, 或 dimat 宿主算法不支持
    """
    method_node = config.get("method", {})
    if isinstance(method_node, str):  # 兼容 method: "pan" 简写
        explicit_name = method_node.strip().lower()
    else:
        explicit_name = str(method_node.get("name", "none") or "none").strip().lower()

    pan_cfg = config.get("pan", {}) or {}
    subset_cfg = config.get("subset_construct", {}) or {}
    dimat_cfg_node = config.get("dimat", {}) or {}
    tna_cfg_node = config.get("tna", {}) or {}
    svd_cfg_node = config.get("svd", {}) or {}
    prunegrow_cfg_node = config.get("prunegrow", {}) or {}
    dgsr_cfg_node = config.get("dgsr", {}) or {}
    pan_enabled = _get_bool(pan_cfg, "enabled", False)
    subset_enabled = _get_bool(subset_cfg, "enabled", False)
    dimat_enabled = _get_bool(dimat_cfg_node, "enabled", False)
    tna_enabled = _get_bool(tna_cfg_node, "enabled", False)
    svd_enabled = _get_bool(svd_cfg_node, "enabled", False)
    prunegrow_enabled = _get_bool(prunegrow_cfg_node, "enabled", False)
    dgsr_enabled = _get_bool(dgsr_cfg_node, "enabled", False)

    if explicit_name not in VALID_METHOD_NAMES:
        raise ValueError(
            f"method.name 必须是 {VALID_METHOD_NAMES} 之一, 实际: {explicit_name}\n"
            f"  - none  : 不使用增强方法 (默认)\n"
            f"  - pan   : PAN 位置感知神经元 (参数见 config/config_pan.yaml)\n"
            f"  - subset: 子集构造 (参数见 config/config_subset.yaml)\n"
            f"  - dimat : DIMAT 去中心化迭代合并-训练 (参数见 config/config_dimat.yaml)\n"
            f"  - tna   : TNA-PFN 训练时神经元对齐+固定神经元锚点 (参数见 config/config_tna.yaml)\n"
            f"  - svd   : 30% 截断 SVD 低秩分解 (参数见 config/config_svd.yaml)\n"
            f"  - prunegrow: 阶梯扩张 DFL (参数见 config/config_prunegrow.yaml, "
            f"仅支持 dfedavg)\n"
            f"  - dgsr   : 偏差引导的种子化重置 (参数见 config/config_dgsr.yaml, "
            f"仅支持 dfedavg)"
        )

    # 预留方法 (已注册未实现): 明确报错, 避免静默退化为无增强基线.
    # 置于任何延迟导入 (torch) 之前, 保证报错路径不依赖重依赖环境.
    if explicit_name in UNIMPLEMENTED_METHOD_DOCS:
        raise NotImplementedError(
            f"method.name=\"{explicit_name}\" 为已注册但尚未实现的预留方法.\n"
            f"  实现方案见仓库根目录: {UNIMPLEMENTED_METHOD_DOCS[explicit_name]}\n"
            f"  如需先跑基线请使用 method.name: \"none\"."
        )

    if explicit_name == "none":
        # 兼容模式: 由旧开关推断 (三向互斥: 任意两个同开即报错)
        legacy_on = [name for name, on in (("pan", pan_enabled),
                                           ("subset", subset_enabled),
                                           ("dimat", dimat_enabled),
                                           ("tna", tna_enabled),
                                           ("svd", svd_enabled),
                                           ("prunegrow", prunegrow_enabled),
                                           ("dgsr", dgsr_enabled)) if on]
        if len(legacy_on) > 1:
            raise ValueError(
                f"多种增强方法同时被开启 ({', '.join(legacy_on)}), 方法层互斥.\n"
                "  请只保留一个 method.name, 例如:\n"
                "    method:\n      name: \"pan\"     # 或 \"subset\" / \"dimat\"\n"
                "  并删除其余旧开关 (pan.enabled / subset_construct.enabled / "
                "dimat.enabled)."
            )
        name = legacy_on[0] if legacy_on else "none"
    else:
        name = explicit_name
        # method.name 优先级最高, 冲突时覆盖旧开关并告警
        legacy_conflicts = {"pan": pan_enabled, "subset": subset_enabled,
                            "dimat": dimat_enabled, "tna": tna_enabled,
                            "svd": svd_enabled, "prunegrow": prunegrow_enabled,
                            "dgsr": dgsr_enabled}
        for other, on in legacy_conflicts.items():
            if on and other != name:
                warnings.warn(
                    f"method.name=\"{name}\" 但 {other} 旧开关为 true, "
                    f"已按 method.name 为准关闭 {other}.", stacklevel=2)

    # --- 归一化回写 (保证后续模块只读一处开关) ---
    config["method"] = {"name": name}
    config.setdefault("pan", {})["enabled"] = (name == "pan")
    config.setdefault("subset_construct", {})["enabled"] = (name == "subset")
    config.setdefault("dimat", {})["enabled"] = (name == "dimat")
    config.setdefault("tna", {})["enabled"] = (name == "tna")
    config.setdefault("svd", {})["enabled"] = (name == "svd")
    config.setdefault("prunegrow", {})["enabled"] = (name == "prunegrow")
    config.setdefault("dgsr", {})["enabled"] = (name == "dgsr")

    if name == "pan":
        from src.pan import PANConfig, load_default_pan_config, resolve_pan_model_name
        from src.pan.config import PAN_MODEL_MAP, has_pan_variant

        # 模型必须有 PAN 变体 (基础模型名有映射, 或已手填 PAN 变体名,
        # 如 auto_switch_model=false 时直接写 AlexCifarNetPAN), 否则明确
        # 报错, 杜绝 VGG/MobileNet/CNN 等无变体模型静默跑成无增强基线
        system_cfg = config.setdefault("system", {})
        base_model = system_cfg.get("model")
        if not (has_pan_variant(base_model)
                or base_model in PAN_MODEL_MAP.values()):
            supported = ", ".join(sorted(PAN_MODEL_MAP.keys()))
            raise ValueError(
                f"method.name=\"pan\" 但模型 {base_model!r} 没有 PAN 变体, "
                f"继续运行将静默退化为无增强基线, 已阻止.\n"
                f"  可用 PAN 变体的基础模型: {supported}\n"
                f"  或改用 method.name: \"none\" / \"subset\"."
            )

        # 默认参数自动来自 config/config_pan.yaml;
        # 同时允许实验组在 pan: 段直接覆写单个参数 (与 YAML 深合并习惯一致)
        pan_config = load_default_pan_config()
        overridable = ("pe_way", "pe_t", "pe_op", "pe_alpha", "pe_ratio",
                       "auto_switch_model")
        user_params = {k: v for k, v in config.get("pan", {}).items()
                       if k in overridable}
        if user_params:
            pan_config = PANConfig.from_dict({**pan_config.to_dict(), **user_params})
            config["pan"]["overrides"] = user_params
        config["pan"]["params"] = pan_config.to_dict()

        model = resolve_pan_model_name(base_model, pan_config.auto_switch_model)
        if model != base_model:
            system_cfg["model"] = model
        # 幂等: 重复调用时保留首次记录的原始模型名 (run_experiment 已调用过一次)
        if not config["pan"].get("base_model"):
            config["pan"]["base_model"] = base_model
        config["pan"]["model"] = model

    if name == "dimat":
        from src.dimat import DIMATConfig, VALID_DIMAT_ALGORITHMS, \
            load_default_dimat_config

        # 宿主算法校验 (文档 §3.2): DIMAT 定义在聚合算子层面, DSpodFL 聚合
        # 参数差值的语义与 DIMAT 不兼容, 仅支持 dfedavg / dsgd
        algorithm = str(config.get("algorithm", "dfedavg")).strip().lower()
        if algorithm not in VALID_DIMAT_ALGORITHMS:
            raise ValueError(
                f"method.name=\"dimat\" 仅支持宿主算法 {VALID_DIMAT_ALGORITHMS}, "
                f"实际 algorithm={algorithm!r}.\n"
                f"  DIMAT 替换的是聚合算子 (对齐后加权平均), 与 DSpodFL 的差值"
                f"聚合语义不兼容; 请改用 dfedavg 或 dsgd."
            )

        # 默认参数自动来自 config/config_dimat.yaml;
        # 同时允许实验组在 dimat: 段直接覆写单个参数 (与 YAML 深合并习惯一致)
        dimat_config = load_default_dimat_config()
        overridable = ("merge_every", "warmup_rounds", "warmup_mode",
                       "finetune_rounds", "align_target", "probe_size",
                       "probe_shuffle", "self_in_merge", "bn_recalibrate",
                       "bn_recalib_batches", "sinkhorn_iters", "sinkhorn_eps")
        user_params = {k: v for k, v in config.get("dimat", {}).items()
                       if k in overridable}
        if user_params:
            dimat_config = DIMATConfig.from_dict(
                {**dimat_config.to_dict(), **user_params})
            config["dimat"]["overrides"] = user_params
        config["dimat"]["params"] = dimat_config.to_dict()

    if name == "tna":
        from src.fedpfn import FedPFNConfig, load_default_fedpfn_config

        # 默认参数自动来自 config/config_tna.yaml;
        # 同时允许实验组在 tna: 段直接覆写单个参数 (与 YAML 深合并习惯一致)
        fedpfn_config = load_default_fedpfn_config()
        overridable = ("variant", "rho", "delta_t", "anchor",
                       "mask_bias", "exclude_patterns", "mask_seed_offset")
        user_params = {k: v for k, v in config.get("tna", {}).items()
                       if k in overridable}
        if user_params:
            fedpfn_config = FedPFNConfig.from_dict(
                {**fedpfn_config.to_dict(), **user_params})
            config["tna"]["overrides"] = user_params
        config["tna"]["params"] = fedpfn_config.to_dict()

    if name == "svd":
        from src.svd import SVDConfig, load_default_svd_config, resolve_time_ratio

        # 默认参数自动来自 config/config_svd.yaml; 允许在 svd: 段覆写单个参数
        svd_config = load_default_svd_config()
        overridable = ("rank_ratio", "oversample", "niter", "reference_level",
                       "time_baseline_ms", "time_ratio", "fallback_per_layer_ms",
                       "fallback_ms_per_million_params", "noise_std",
                       "noise_clip", "benchmark")
        svd_node = config.get("svd", {}) or {}
        user_params = {k: v for k, v in svd_node.items()
                       if k in overridable}
        if user_params:
            svd_config = SVDConfig.from_dict(
                {**svd_config.to_dict(), **user_params})
            config["svd"]["overrides"] = user_params

        params = svd_config.to_dict()
        # 固定实测倍率（2026-12-09-SVD）注入 params.calibration，供仿真时间计算；
        # 显式 params.calibration 优先，且 resolve_method 重复调用时必须保留。
        existing_params = svd_node.get("params") or {}
        calibration = (existing_params.get("calibration")
                       if isinstance(existing_params, dict) else None)
        if calibration is None:
            system = config.get("system", {}) or {}
            calibration = resolve_time_ratio(
                params.get("time_ratio"),
                system.get("dataset"), system.get("model"))
        params["calibration"] = calibration
        config["svd"]["params"] = params

    if name == "prunegrow":
        from src.prunegrow import PruneGrowConfig, load_default_prunegrow_config

        # 阶梯扩张作用在 DFedAvg 的切片聚合与梯度掩码上, 首版只兼容 dfedavg.
        algorithm = str(config.get("algorithm", "dfedavg")).strip().lower()
        if algorithm != "dfedavg":
            raise ValueError(
                f"method.name=\"prunegrow\" 仅支持 algorithm=\"dfedavg\", "
                f"实际 algorithm={algorithm!r}.\n"
                f"  PruneGrow 替换的是 DFedAvg 的聚合算子与本地梯度掩码, "
                f"与 dsgd/dspodfl/dfedsam 的更新语义不兼容.")

        prunegrow_config = load_default_prunegrow_config()
        overridable = ("alpha_min", "alpha_max", "L", "g", "order_seed_offset",
                       "n_lo", "n_hi", "beta", "W_0", "eps_p", "epsilon",
                       "D_min", "D_max", "c_min", "tau_min", "gamma_0", "T_ramp")
        node = config.get("prunegrow", {}) or {}
        user_params = {k: v for k, v in node.items() if k in overridable}
        if user_params:
            prunegrow_config = PruneGrowConfig.from_dict(
                {**prunegrow_config.to_dict(), **user_params})
            config["prunegrow"]["overrides"] = user_params
        config["prunegrow"]["params"] = prunegrow_config.to_dict()

    if name == "dgsr":
        from src.dgsr import DGSRConfig, load_default_dgsr_config

        # DGSR 的聚合后诊断/重置挂在 DFedAvg 聚合之后, 首版仅兼容 dfedavg.
        algorithm = str(config.get("algorithm", "dfedavg")).strip().lower()
        if algorithm != "dfedavg":
            raise ValueError(
                f"method.name=\"dgsr\" 仅支持 algorithm=\"dfedavg\", "
                f"实际 algorithm={algorithm!r}.\n"
                f"  DGSR 在 DFedAvg 聚合之后执行前向诊断与分支重置, "
                f"与 dsgd/dspodfl/dfedsam 的更新语义不兼容.")

        dgsr_config = load_default_dgsr_config()
        overridable = ("r_sub", "reset_ratio_max", "decay_power",
                       "probe_size", "sensitive_threshold")
        node = config.get("dgsr", {}) or {}
        user_params = {k: v for k, v in node.items() if k in overridable}
        if user_params:
            dgsr_config = DGSRConfig.from_dict(
                {**dgsr_config.to_dict(), **user_params})
            config["dgsr"]["overrides"] = user_params
        config["dgsr"]["params"] = dgsr_config.to_dict()

    return name
