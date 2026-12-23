# src/client.py
"""异步 DFL 客户端（迁移自 Energy_DFL，去除对齐/AW/旧版同步通信）.

核心:
  - epoch 训练（num_local_epoch 控制本地计算量）
  - 低/中/高等级计算/传输时间 FLOPs 估算
  - DFedAvg: 按样本数加权平均
  - 通信量统计: 累计发送字节数
"""

import os
import copy
import math
import random
import logging
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.sam_optimizer import SAM, ASAM

from src.communication import Mailbox, NeighborInfo
from src.models import init_model
from src.time_estimator import (
    estimate_compute_time, estimate_svd_time,
    get_device_frequency, get_model_size_bytes, HETEROGENEITY_RANGE,
)
from src.utils import Set_ClientName, assign_dataset
from src.fedpfn import apply_gradient_mask
from src.prunegrow import (
    PruneGrowConfig, Ladder, build_branch_masks, make_preseed_entries,
    masks_to_device, nontrivial_slice_dim, output_col_slice, plan_expansion,
    apply_expansion, ramp_entry_gain, scan_layer_specs,
)
from src.svd import (average_factors, decompose_state_dict, factors_byte_size,
                     factors_to_model, factors_to_state_dict)
from src.dgsr import (
    DGSRConfig, D_REF, build_probe, build_reset_plan, derive_seed,
    activation_changes, sensitive_units, count_by_layer, reset_unit,
)
from typing import Dict, List, Optional, Tuple
from src.logger import get_null_logger


class AsyncDFLClient:
    """异步 DFL 客户端."""

    def __init__(self, client_id: int, model_name: str, dataset_name: str,
                 batch_size: int, num_local_epoch: int, lr: float, momentum: float,
                 device: torch.device, config: dict, result_dir: str,
                 init_seed: int = None, verbose: bool = True):
        self._client_id = client_id
        self._client_name = Set_ClientName(client_id)
        self._model_name = model_name
        self._dataset_name = dataset_name
        num_class, image_dim, image_channel = assign_dataset(dataset_name)

        # PAN 位置感知神经元 (可选, 由 config 的 pan 段自动注入;
        # 通过 method.name: "pan" 或 pan.enabled: true 开启, 细节参数来自 config/config_pan.yaml)
        pan_node = config.get("pan") or {}
        self._pan_enabled = bool(pan_node.get("enabled", False))
        self._pan_cfg: Optional[dict] = (
            pan_node.get("params") if self._pan_enabled else None)

        # DIMAT 去中心化迭代合并-训练 (可选, 由 config 的 dimat 段自动注入;
        # 通过 method.name: "dimat" 或 dimat.enabled: true 开启, 细节参数来自
        # config/config_dimat.yaml; 宿主算法仅 dfedavg/dsgd, 见 resolve_method)
        dimat_node = config.get("dimat") or {}
        self._dimat_enabled = bool(dimat_node.get("enabled", False))
        self._dimat_cfg: Optional[dict] = (
            dimat_node.get("params") if self._dimat_enabled else None)
        # 合并器与探针: 首次合并时惰性构建 (无状态, 断点恢复无需保存)
        self._dimat_merger = None
        self._dimat_merge_now = False   # 本轮是否执行置换对齐 (合并调度门控结果)
        self._dimat_probe = None        # 合并轮探针 (BN 重校准传递用, 用后释放)
        # 全局随机种子 (探针确定性与 random 锚点播种用; init_seed 缺省 0)
        self._i_seed = int(init_seed if init_seed is not None else 0)

        # TNA-PFN (FedPFN): 训练时神经元对齐 + 固定神经元锚点 (可选, 由 config 的
        # tna 段自动注入; 通过 method.name: "tna" 开启, 细节参数来自
        # config/config_tna.yaml). 作用于梯度层: 训练循环内 loss.backward() 后
        # 对 .grad 做 Hadamard 掩码; 掩码版本由仿真虚拟时间驱动, 不改模型结构、
        # 不进 state_dict、不增加通信字节.
        fedpfn_node = config.get("tna") or {}
        self._fedpfn_enabled = bool(fedpfn_node.get("enabled", False))
        self._fedpfn_cfg: Optional[dict] = (
            fedpfn_node.get("params") if self._fedpfn_enabled else None)
        self._mask_scheduler = None       # set_fedpfn_config 时构建
        self._current_sim_time = 0.0      # 由模拟器在 TRAIN_START 前同步
        self._fedpfn_base_mask = None
        self._fedpfn_active_mask_for_batch = None

        # SVD 低秩分解方法 (可选, 由 config 的 svd 段自动注入; 通过
        # method.name="svd" 开启, 细节参数来自 config/config_svd.yaml)
        svd_node = config.get("svd") or {}
        self._svd_enabled = bool(svd_node.get("enabled", False))
        self._svd_cfg: Optional[dict] = svd_node.get("params") if self._svd_enabled else None
        self._last_svd_time = 0.0

        # PruneGrow（阶梯扩张 DFL）: 共享通道组掩码 + 本地损失平台触发扩张 +
        # 邻居继承补参。首版仅 dfedavg; 掩码不进 state_dict、不改仿真时间。
        pg_node = config.get("prunegrow") or {}
        self._prunegrow_enabled = bool(pg_node.get("enabled", False))
        self._prunegrow_cfg: Optional[dict] = (
            pg_node.get("params") if self._prunegrow_enabled else None)
        self._prunegrow_ladder: Optional[Ladder] = None
        self._prunegrow_level = 0
        self._prunegrow_level_since_round = 0
        self._prunegrow_t_level = 0        # 本级驻留轮数
        self._prunegrow_ema: List[float] = []
        self._prunegrow_flat_windows = 0
        self._prunegrow_preseed: List[dict] = []
        self._prunegrow_prov: Dict[tuple, str] = {}
        self._prunegrow_ramp: List[dict] = []
        self._prunegrow_mask: Optional[dict] = None

        # DGSR（偏差引导的种子化重置）: 聚合后前向诊断 -> 定向分支种子化重置.
        # 只改本地参数与日志, 不进 state_dict/通信消息/仿真时间.
        dgsr_node = config.get("dgsr") or {}
        self._dgsr_enabled = bool(dgsr_node.get("enabled", False))
        self._dgsr_cfg: Optional[dict] = (
            dgsr_node.get("params") if self._dgsr_enabled else None)
        self._dgsr_plan = None            # 神经元清单 (结构确定, 无需断点序列化)
        self._dgsr_probe = None           # 本地一批探针 (确定性重建, 无需序列化)
        self._dgsr_initial_ratio = 0.0    # 按邻居分布偏差调整后的初始重置比例
        self._dgsr_dk = 0.0               # 本地与邻居标签分布的 TV 距离
        self._dgsr_base_seed = 0          # 共享基准种子 (system.i_seed)
        self._dgsr_neighbor_ids: List[int] = []

        # 独立 init_seed（DFL 标准设定: 各客户端初始权重不同）
        if init_seed is not None:
            prev_torch = torch.initial_seed()
            prev_np = np.random.get_state()
            prev_rand = random.getstate()
            torch.manual_seed(init_seed)
            np.random.seed(init_seed)
            random.seed(init_seed)
            self._model = init_model(model_name, num_class, image_channel,
                                     image_dim=image_dim, pan_cfg=self._pan_cfg)
            torch.manual_seed(prev_torch)
            np.random.set_state(prev_np)
            random.setstate(prev_rand)
        else:
            self._model = init_model(model_name, num_class, image_channel,
                                     image_dim=image_dim, pan_cfg=self._pan_cfg)

        self._num_class = num_class
        self._image_channel = image_channel
        self._image_dim = image_dim
        self._batch_size = batch_size
        self._num_local_epoch = num_local_epoch
        self._lr = lr
        self._momentum = momentum
        self._device = device
        self._config = config

        # 时间均值/标准差（旧 Gaussian 模式, 仅在未配置 FLOPs 模型时使用）
        self._train_time_mean = 20.0
        self._train_time_std = 2.0
        self._transport_time_mean = 5.0
        self._transport_time_std = 0.5

        # 客户端能力等级 (Low/Medium/High)
        self._compute_level = "Medium"
        # 设备频率 (Hz, 由 set_compute_level 设置) 和随机异构因子
        self._device_frequency = 2.5e9   # 默认 Medium
        self._heterogeneity_factor = 1.0  # f_i = f_base × (1 + ε)
        self._transport_level = "Medium"

        # 聚合权重类型: "total" (训练集总大小 N) 或 "subset" (本轮实际训练子集大小 D(t))
        client_cfg = config.get("client", {})
        self._aggregation_weight = str(client_cfg.get("aggregation_weight", "total")).lower()
        if self._aggregation_weight not in ("total", "subset"):
            self._aggregation_weight = "total"

        # 正则化与学习率调度 (对抗客户端过拟合: 本地 E 个 epoch 反复训练同一
        # Non-IID 子集, 无正则时训练损失可降至 ~0 而测试精度停滞, 见
        # config 中 client.weight_decay / client.lr_schedule 注释).
        # 默认 0 / "none" 保持历史行为, 保证既有实验可比.
        self._weight_decay = float(client_cfg.get("weight_decay", 0.0) or 0.0)
        self._lr_schedule = str(client_cfg.get("lr_schedule", "none")).lower()
        if self._lr_schedule not in ("none", "step", "cosine", "exponential"):
            raise ValueError(
                f"client.lr_schedule 仅支持 none/step/cosine/exponential, "
                f"实际: {self._lr_schedule}")
        self._lr_decay_gamma = float(client_cfg.get("lr_decay_gamma", 0.1))
        # step 调度里程碑 (相对 num_round 的比例列表, 如 [0.5, 0.75])
        self._lr_decay_milestones = [float(m) for m in
                                     client_cfg.get("lr_decay_milestones", [0.5, 0.75])]
        # exponential 调度: lr(k) = lr × base^(k / step_rounds)
        self._lr_decay_exp_base = float(client_cfg.get("lr_decay_exp_base", 0.95))
        # step_rounds=0 时按 num_round/10 推导 (整程衰减 base^10 倍)
        self._lr_decay_step_rounds = int(client_cfg.get("lr_decay_step_rounds", 0) or 0)
        # cosine/exponential 调度周期 (总轮次, 取 system.num_round)
        self._num_round_total = int(config.get("system", {}).get("num_round", 0) or 0)
        # 生效调度日志只打印一次 (避免每轮刷屏)
        self._lr_schedule_logged = False

        # 通信量统计
        self._total_bytes_sent = 0  # 累计发送字节数
        self._model_size_original = get_model_size_bytes(self._model)  # 原始模型大小 (字节)

        # 数据集
        self._trainset = None
        self._trainsetSize = 0
        self._testset = None

        # 时钟与轮次
        self._start_time = 0.0
        self._communication_round = 0
        self._sent_rounds: set = set()  # 去重: 已发送的轮次, 防止重复广播
        self._round_loss = []
        self._round_time = []

        # 信箱 (磁盘缓存, 聚合时主动清理旧版本)
        # 缓存根目录默认位于结果目录下; 可通过环境变量 DFL_MAILBOX_CACHE 重定向
        # (例如重定向到 /tmp, 避免缓存清理的文件删除落入工作区批量删除保护范围)
        cache_root = os.environ.get(
            "DFL_MAILBOX_CACHE", os.path.join(result_dir, "cache"))
        self.mailbox = Mailbox(cache_root=cache_root)

        # 优化器（持久化）
        self._optimizer = None

        # BFS 树对齐器 (可选, 由 carry 注入; None=未启用对齐)
        self._bfs_aligner = None

        # 子集构造器 (可选, 由 carry 注入; None=未启用)
        self._subset_constructor = None
        self._num_classes = 10  # 默认, 由 carry 设置实际值
        self._cached_neighbor_protos = []
        self._cached_data_sizes = []

        # 子集训练时实际使用的样本索引 (全量训练时为 None)
        self._current_train_indices: Optional[List[int]] = None

        # 子集动态配比日程轮次: 只计"真实本地训练轮".
        # DSpodFL 跳过轮 (v_i(k)=0) 也会递增通信轮次但不训练, 若子集日程
        # 沿用通信轮次, 跳过轮会无谓消耗动态配比阶段 T; 详见
        # _subset_schedule_round().
        self._local_train_rounds: int = 0

        # DSpodFL (可选, 由 carry 注入; None=未启用)
        self._dspodfl_enabled = False
        self._dspodfl_cfg: Optional[dict] = None
        self._neighbor_degrees: dict = {}  # {neighbor_id: degree}
        self._degree_i: int = 0  # 本地节点度数
        self._sporadic_rng = np.random.default_rng(
            init_seed if init_seed is not None else 42)  # 可复现的偶发性采样流
        self._v_i_k: int = 1  # 当前轮次客户端活跃度 v_i(k)
        self._v_ij_k: dict = {}  # 当前轮次链路活跃度 {neighbor_id: v̂_ij(k)}
        self._dspodfl_aggr: Optional[dict] = None  # 缓存的聚合结果 (state_dict)
        self._dspodfl_lr: float = lr  # DSpodFL 当前学习率 α(k)
        self._dspodfl_max_grad_norm: float = 100.0  # 梯度安全裁剪阈值 (仅防数值爆炸)
        self._dspodfl_nan_detected: bool = False  # NaN检测标志
        # 环境对齐的固定偶发概率 (目标一):
        #   d_i: 按客户端算力等级一次性确定 (compute_aligned 模式)
        #   b_ij: 按 GE 链路稳态成功率逐链路注入 (link_quality 模式)
        self._dspodfl_d_i: Optional[float] = None      # 固定客户端激活概率 d_i
        self._dspodfl_b_ij: dict = {}                  # 固定链路激活概率 {neighbor_id: b_ij}
        self._local_epochs_k: int = 0                  # 本轮决策的本地 epoch 数 E_i(k) ∈ {0..max}
        self._last_grad_norm: float = 0.0              # 上轮整 epoch 漂移的 L2 范数 (日志)

        # DFedSAM (可选, 由 carry 注入; None=未启用)
        self._sam_enabled = False
        self._sam_cfg: Optional[dict] = None
        self._sam_rho: float = 0.05
        self._sam_eta: float = 0.0
        self._sam_use_asam: bool = False
        self._sam_minimizer = None  # SAM minimizer 实例
        self._sam_first_grad_norm = 0.0  # 第一轮梯度范数 (用于日志)

        # 客户端日志 (输出到 logs/ClientLog/)
        # verbose=False (日志开关关闭) 时不创建 ClientLog 目录与文件, 改用空日志器,
        # 以减少任务过程中的磁盘写操作; 测试/指标日志 (RecordLog) 不受此开关控制.
        if verbose:
            client_dir = os.path.join(result_dir, "logs", "ClientLog")
            os.makedirs(client_dir, exist_ok=True)
            self.logger = logging.getLogger(self._client_name)
            self.logger.setLevel(logging.INFO)
            if not self.logger.handlers:
                fh = logging.FileHandler(
                    os.path.join(client_dir, f"{self._client_name}.log"),
                    mode="a", encoding="utf-8",
                )
                fmt = logging.Formatter(
                    f"%(asctime)s - {self._client_name} - [%(tag)s] - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
                fh.setFormatter(fmt)
                self.logger.addHandler(fh)
        else:
            self.logger = get_null_logger(self._client_name)
        self.logger.info(
            f"初始化完成 | model={model_name} | epoch={num_local_epoch} | "
            f"batch_size={batch_size} | lr={lr} | device={device}",
            extra={"tag": "客户端初始化"},
        )

        # PAN: 启用时补齐日志 (模型已在初始化时按 pan_cfg 构建)
        if self._pan_enabled and self._pan_cfg is not None:
            self.set_pan_config(self._pan_cfg, enabled=True)

        # TNA-PFN (FedPFN): 启用时构建 MaskScheduler (掩码版本由虚拟时间驱动)
        if self._fedpfn_enabled and self._fedpfn_cfg is not None:
            self.set_fedpfn_config(self._fedpfn_cfg, enabled=True)

    # ---------- 数据加载 ----------
    def load_trainset(self, trainset):
        self._trainset = trainset
        self._trainsetSize = len(trainset)
        self.logger.info(
            f"训练集大小: {self._trainsetSize} | 原始模型大小={self._model_size_original}B",
            extra={"tag": "数据集初始化"},
        )

    def load_testset(self, testset):
        self._testset = testset
        self.logger.info(f"测试集大小: {len(testset)}", extra={"tag": "数据集初始化"})

    # ---------- 访问器 ----------
    def get_client_name(self): return self._client_name
    def get_client_id(self): return self._client_id

    def get_model(self, to_cpu: bool = False):
        """返回模型深拷贝 (用于本地训练和测试)."""
        m = copy.deepcopy(self._model)
        if to_cpu:
            m = m.cpu()
        return m

    def get_pruned_model(self) -> tuple:
        """返回用于 P2P 传输的模型副本.

        Returns:
            (model, prune_mask, model_size_bytes)
            - model: 模型副本 (CPU, 可 deepcopy)
            - prune_mask: 空掩码字典 (保留接口, 当前不剪枝)
            - model_size_bytes: 原始模型大小 (字节)
        """
        model_copy = copy.deepcopy(self._model).cpu()
        masks = {}
        pruned_size = get_model_size_bytes(model_copy)
        return model_copy, masks, pruned_size

    def get_trainset_size(self): return self._trainsetSize
    def get_communication_round(self): return self._communication_round
    def get_local_start_time(self): return self._start_time
    def set_local_start_time(self, t: float): self._start_time = t
    def get_round_loss(self): return self._round_loss, self._round_time
    def get_total_bytes_sent(self) -> int: return self._total_bytes_sent
    def get_model_size_original(self) -> int: return self._model_size_original

    # ---------- 等级设置 ----------
    def set_compute_level(self, level: str):
        if level not in ("Low", "Medium", "High"):
            raise ValueError(f"Unknown level: {level}")
        self._compute_level = level
        self._device_frequency = get_device_frequency(level)
        # 随机异构因子: f_i = f_base × (1 + ε), ε ∈ [-0.2, 0.2]
        self._heterogeneity_factor = 1.0 + np.random.uniform(
            -HETEROGENEITY_RANGE, HETEROGENEITY_RANGE)
        effective_freq = self._device_frequency * self._heterogeneity_factor
        self.logger.info(
            f"计算等级: {level} | f_base={self._device_frequency/1e9:.2f}GHz | "
            f"hetero={self._heterogeneity_factor:.4f} | "
            f"f_eff={effective_freq/1e9:.4f}GHz",
            extra={"tag": "计算等级"},
        )

    def set_transport_level(self, level: str):
        if level not in ("Low", "Medium", "High"):
            raise ValueError(f"Unknown level: {level}")
        self._transport_level = level
        self.logger.info(
            f"传输等级: {level}",
            extra={"tag": "传输等级"},
        )

    def set_bfs_aligner(self, aligner):
        """设置 BFS 树对齐器 (可选, 由 carry 注入).

        设置后, dfed_avg 聚合时会对非父邻居做置换对齐到父节点模型.
        """
        self._bfs_aligner = aligner

    def set_subset_constructor(self, constructor, num_classes: int):
        """设置子集构造器 (可选, 由 carry 注入).

        设置后, 每轮训练前会构造子集 (仅真实筛选样本),
        使用真实样本训练, 并在通信前计算本地原型附带传输.
        """
        self._subset_constructor = constructor
        self._num_classes = num_classes

    def set_dspodfl_config(self, dspodfl_cfg: dict, enabled: bool):
        """设置 DSpodFL 配置 (可选, 由 carry 注入)."""
        self._dspodfl_enabled = enabled
        self._dspodfl_cfg = dspodfl_cfg
        if enabled:
            # 读取梯度安全裁剪阈值 (仅防数值爆炸, 正常训练远低于该值)
            self._dspodfl_max_grad_norm = float(dspodfl_cfg.get("max_grad_norm", 100.0))
            self.logger.info(
                f"DSpodFL 已启用 | client_activation={dspodfl_cfg.get('client_activation_mode', 'uniform')} | "
                f"d_base={dspodfl_cfg.get('d_base', 0.6)} | "
                f"link_mode={dspodfl_cfg.get('link_activation_mode', 'independent')} | "
                f"lr_schedule={dspodfl_cfg.get('lr_schedule', 'constant')} | "
                f"local_epoch={dspodfl_cfg.get('local_epoch_mode', 'uniform')}/"
                f"max={dspodfl_cfg.get('max_local_epoch', 5)} | "
                f"max_grad_norm={self._dspodfl_max_grad_norm}",
                extra={"tag": "DSpodFL配置"},
            )
        else:
            self.logger.info("DSpodFL 已关闭", extra={"tag": "DSpodFL配置"})

    def set_dspodfl_environment(self, link_probs: dict = None):
        """注入环境对齐的固定偶发概率 (目标一, 由 carry 在初始化期调用).

        - compute_aligned 模式: 客户端依据自身算力 (设备频率×异构因子) 自行
          计算并固定 d_i, 无需外部注入;
        - link_quality 模式: 由 carry 从 LinkQualityModel 提取每条链路的
          GE 稳态成功率, 逐链路注入为固定 b_ij.

        Args:
            link_probs: {neighbor_id: b_ij} 固定链路激活概率 (link_quality 模式)
        """
        if link_probs:
            self._dspodfl_b_ij = {int(j): float(p) for j, p in link_probs.items()}
        self._ensure_dspodfl_d_i()
        self.logger.info(
            f"DSpodFL 环境对齐 | d_i={self._dspodfl_d_i:.4f} (compute_aligned) | "
            f"b_ij={ {j: round(p, 4) for j, p in sorted(self._dspodfl_b_ij.items())} }",
            extra={"tag": "DSpodFL配置"},
        )

    def _ensure_dspodfl_d_i(self) -> float:
        """compute_aligned 模式: 按算力等级一次性确定并固定 d_i.

        d_i = d_base + (1-d_base)·clip((f_i - f_Low)/(f_High - f_Low), 0, 1),
        f_i = 设备频率 × 个体异构因子. 算力越强参与概率越高;
        d_base=0.6 时 d_i ∈ [0.6, 1.0] (d_min=0.6, 满足非凸条件 d_min>0).
        """
        if self._dspodfl_d_i is not None:
            return self._dspodfl_d_i
        cfg = self._dspodfl_cfg or {}
        d_base = float(cfg.get("d_base", 0.6))
        f_low = get_device_frequency("Low")
        f_high = get_device_frequency("High")
        f_i = self._device_frequency * self._heterogeneity_factor
        ratio = 0.0 if f_high <= f_low else (f_i - f_low) / (f_high - f_low)
        self._dspodfl_d_i = float(min(1.0, max(d_base, d_base + (1.0 - d_base) * min(1.0, max(0.0, ratio)))))
        return self._dspodfl_d_i

    def set_neighbor_degrees(self, neighbor_degrees: dict, degree_i: int):
        """设置邻居度数信息 (由 carry 注入, 用于 Metropolis-Hastings 权重)."""
        self._neighbor_degrees = neighbor_degrees
        self._degree_i = degree_i
        self.logger.info(
            f"邻居度数信息 | degree_i={degree_i} | "
            f"neighbor_degrees={neighbor_degrees}",
            extra={"tag": "DSpodFL配置"},
        )

    def get_dspodfl_prob_sgd(self) -> float:
        """获取 DSpodFL 客户端激活概率 d_i (用于归一化时间计算).

        Returns:
            d_i: P(v_i(k) = 1), 即客户端本地计算激活概率.
                 compute_aligned 模式返回按算力固定的 d_i; 其余模式返回
                 配置/本轮采样值.
        """
        if not self._dspodfl_enabled or self._dspodfl_cfg is None:
            return 1.0

        activation_mode = self._dspodfl_cfg.get("client_activation_mode", "uniform")
        if activation_mode == "compute_aligned":
            # 环境对齐模式: 返回按算力等级固定的 d_i
            return self._ensure_dspodfl_d_i()
        elif activation_mode == "heterogeneous":
            # 异构模式: 返回当前客户端的激活概率 (采样时保存)
            return getattr(self, "_prob_sgd_i", 0.8)
        else:
            # 统一模式: 返回配置的统一概率
            return self._dspodfl_cfg.get("activation_prob", 0.8)

    def get_dspodfl_prob_aggr(self, neighbor_id: int) -> float:
        """获取 DSpodFL 链路激活概率 b_ij (用于归一化传输时间计算).

        Args:
            neighbor_id: 邻居客户端 ID (传 -1 表示取所有已注入链路的平均值)

        Returns:
            b_ij: P(v̂_ij(k) = 1), 即链路激活概率
        """
        if not self._dspodfl_enabled or self._dspodfl_cfg is None:
            return 1.0

        link_mode = self._dspodfl_cfg.get("link_activation_mode", "independent")
        if link_mode == "link_quality":
            # 环境对齐模式: 返回按 GE 稳态成功率注入的固定 b_ij
            if neighbor_id is not None and int(neighbor_id) >= 0 and int(neighbor_id) in self._dspodfl_b_ij:
                return self._dspodfl_b_ij[int(neighbor_id)]
            if self._dspodfl_b_ij:
                return float(np.mean(list(self._dspodfl_b_ij.values())))
            return self._dspodfl_cfg.get("link_activation_prob", 0.7)
        elif link_mode == "node_dependent":
            # 节点相关模式: b_ij = d_i * d_j
            prob_i = self.get_dspodfl_prob_sgd()
            prob_j = prob_i  # 简化处理, 假设同分布
            return prob_i * prob_j
        else:
            # 独立链路模式
            return self._dspodfl_cfg.get("link_activation_prob", 0.7)

    def set_sam_config(self, sam_cfg: dict, enabled: bool):
        """设置 DFedSAM 配置 (可选, 由 carry 注入)."""
        self._sam_enabled = enabled
        self._sam_cfg = sam_cfg
        if enabled:
            self._sam_rho = sam_cfg.get("rho", 0.05)
            self._sam_eta = sam_cfg.get("eta", 0.0)
            self._sam_use_asam = sam_cfg.get("use_asam", False)
            self.logger.info(
                f"DFedSAM 已启用 | rho={self._sam_rho} | eta={self._sam_eta} | "
                f"use_asam={self._sam_use_asam}",
                extra={"tag": "DFedSAM配置"},
            )
        else:
            self.logger.info("DFedSAM 已关闭", extra={"tag": "DFedSAM配置"})

    def set_pan_config(self, pan_cfg: dict, enabled: bool):
        """设置 PAN 配置 (可选, 由 config 的 pan 段自动注入, carry 亦可显式调用).

        PAN 作用于模型结构层: 客户端使用带位置编码的模型变体
        (如 AlexCifarNet -> AlexCifarNetPAN). 位置编码固定不可学习,
        不进 state_dict, 不增加任何通信字节.

        Args:
            pan_cfg: PAN 超参 dict (见 src/pan/config.py::PANConfig)
            enabled: 是否启用
        """
        from src.pan import resolve_pan_model_name

        self._pan_enabled = enabled
        self._pan_cfg = pan_cfg if enabled else None
        if not enabled:
            return

        # 若构造时尚未切换到 PAN 变体 (例如程序化构造客户端且未经 resolve_method),
        # 此处重建模型并保持已有权重 (PAN 变体与基线 state_dict 完全一致)
        target_name = resolve_pan_model_name(self._model_name, True)
        if target_name != self._model_name and type(self._model).__name__ != target_name:
            state = self._model.state_dict()
            self._model_name = target_name
            self._model = init_model(
                target_name, self._num_class, self._image_channel,
                image_dim=self._image_dim, pan_cfg=self._pan_cfg)
            self._model.load_state_dict(state)

        self.logger.info(
            f"PAN 已启用 | model={self._model_name} | "
            f"pe_way={self._pan_cfg.get('pe_way', 'sin')} | "
            f"pe_t={self._pan_cfg.get('pe_t', 1.0)} | "
            f"pe_op={self._pan_cfg.get('pe_op', 'mul')} | "
            f"pe_alpha={self._pan_cfg.get('pe_alpha', 0.1)} | "
            f"pe_ratio={self._pan_cfg.get('pe_ratio', 1.0)}",
            extra={"tag": "PAN配置"},
        )

    def set_fedpfn_config(self, fedpfn_cfg: dict, enabled: bool):
        """设置 TNA-PFN (FedPFN) 配置 (由 config 的 tna 段自动注入, carry 亦可显式调用).

        FedPFN 作用于梯度层: 训练循环中 loss.backward() 之后对 .grad 做
        Hadamard 掩码 (w ← w - η·(m⊙g)). 掩码版本由虚拟时间驱动, 不改模型
        结构、不加通信字节; 掩码 (i_seed, 虚拟时间) 确定性导出, 断点恢复后自动一致.
        """
        from src.fedpfn import (MaskScheduler, select_maskable_params,
                                generate_mask_magnitude)

        self._fedpfn_enabled = enabled
        self._fedpfn_cfg = fedpfn_cfg if enabled else None
        if not enabled:
            self._mask_scheduler = None
            return

        shapes = select_maskable_params(
            self._model, self._fedpfn_cfg.get("mask_bias", False),
            tuple(self._fedpfn_cfg.get("exclude_patterns", ["bn", "norm"])))
        mag_mask = None
        if self._fedpfn_cfg.get("anchor", "random") == "magnitude":
            mag_mask = generate_mask_magnitude(
                self._model, self._fedpfn_cfg.get("rho", 0.4), shapes)
        self._mask_scheduler = MaskScheduler(
            seed=self._i_seed + self._fedpfn_cfg.get("mask_seed_offset", 1000003),
            rho=self._fedpfn_cfg.get("rho", 0.4),
            delta_t=self._fedpfn_cfg.get("delta_t", 500.0),
            param_shapes=shapes,
            anchor=self._fedpfn_cfg.get("anchor", "random"),
            magnitude_mask=mag_mask)
        self.logger.info(
            f"TNA-PFN (FedPFN) 已启用 | "
            f"variant={self._fedpfn_cfg.get('variant', 'fedpfn')} | "
            f"rho={self._fedpfn_cfg.get('rho', 0.4)} | "
            f"delta_t={self._fedpfn_cfg.get('delta_t', 500.0)} | "
            f"anchor={self._fedpfn_cfg.get('anchor', 'random')} | "
            f"掩码参数数={sum(int(np.prod(s)) for s in shapes.values())}",
            extra={"tag": "TNA-PFN配置"},
        )

    def _fedpfn_active_mask(self, ep: int, local_epochs: int):
        """本轮训练第 ep 个 epoch 使用的梯度掩码 (FedPNU 前半 m / 后半 1-m)."""
        if self._fedpfn_base_mask is None:
            return None
        mask_dict = self._fedpfn_base_mask
        if (self._fedpfn_cfg is not None
                and self._fedpfn_cfg.get("variant") == "fedpnu"
                and ep >= local_epochs // 2):
            active = self._mask_scheduler.reverse_mask(mask_dict)
        else:
            active = mask_dict
        self._fedpfn_active_mask_for_batch = active
        return active

    # ---------- PruneGrow（阶梯扩张 DFL）----------
    def set_prunegrow_config(self, cfg: dict, enabled: bool, trainset_size: int = None):
        """按本地数据量设定初始等级并构造共享阶梯/通道组梯度掩码。

        掩码只作用在 .grad 与聚合坐标上，不进 state_dict、不改模型结构，
        训练/通信仿真时间计算完全保持原样。
        """
        self._prunegrow_enabled = bool(enabled)
        self._prunegrow_cfg = cfg if enabled else None
        if not enabled:
            self._prunegrow_ladder = None
            self._prunegrow_mask = None
            return

        pc = PruneGrowConfig.from_dict(cfg)
        specs = scan_layer_specs(self._model, pc.g)
        ladder = Ladder(pc, specs, self._i_seed)
        n_k = int(trainset_size if trainset_size is not None
                  else (self._trainsetSize if self._trainsetSize else pc.n_lo))
        level = ladder.initial_level(n_k)
        self._prunegrow_ladder = ladder
        self._prunegrow_level = level
        self._prunegrow_level_since_round = int(self._communication_round)
        self._prunegrow_t_level = 0
        self._prunegrow_ema = []
        self._prunegrow_flat_windows = 0
        self._prunegrow_preseed = []
        self._prunegrow_prov = {}
        self._prunegrow_ramp = []
        self._prunegrow_refresh_mask()

        # 未激活分支的出边先按 gamma_0 压低；这些分支尚未进入训练/聚合，
        # 因此不注册 ramp。ramp 只在分支真正扩张（apply_expansion）时开始，
        # 避免 T_ramp=1 时第一轮就把所有未来分支恢复到 1。
        params = {n: p for n, p in self._model.named_parameters()}
        for i, spec in enumerate(ladder.specs):
            if not spec.participating:
                continue
            active = ladder.active_groups(i, level)
            for gi in range(spec.M):
                if gi in active:
                    continue
                col = output_col_slice(ladder.specs, i, gi, int(pc.g))
                if col is None:
                    continue
                key, sl = col
                p = params.get(key)
                if p is None:
                    continue
                with torch.no_grad():
                    p[sl].mul_(float(pc.gamma_0))
        self.logger.info(
            f"PruneGrow 已启用 | n_k={n_k} | 初始等级={level}/{pc.L} | "
            f"alpha_l={[round(a, 4) for a in ladder.alphas]} | "
            f"W_k={ladder.window_for(n_k)} | 分支组 g={pc.g} | "
            f"配置: {pc.describe()}",
            extra={"tag": "PruneGrow配置"},
        )

    def _prunegrow_refresh_mask(self):
        if self._prunegrow_ladder is None:
            self._prunegrow_mask = None
            return
        masks = build_branch_masks(self._model, self._prunegrow_ladder,
                                   self._prunegrow_level)
        self._prunegrow_mask = masks_to_device(masks, self._device)

    def get_prunegrow_level(self) -> Optional[int]:
        return int(self._prunegrow_level) if self._prunegrow_enabled else None

    def get_prunegrow_level_since_round(self) -> Optional[int]:
        return (int(self._prunegrow_level_since_round)
                if self._prunegrow_enabled else None)

    def _prunegrow_cap_preseed(self):
        """每个 (层, 分支) 最多保留 4 个来源，避免缓冲无限增长。"""
        buckets: Dict[tuple, List[dict]] = {}
        for e in self._prunegrow_preseed:
            buckets.setdefault((e["spec_idx"], e["group"]), []).append(e)
        kept = []
        for key, entries in buckets.items():
            entries.sort(key=lambda x: int(x["iter"]), reverse=True)
            kept.extend(entries[:4])
        self._prunegrow_preseed = kept

    def _prunegrow_expand(self, target_level: int):
        ladder, pc = self._prunegrow_ladder, PruneGrowConfig.from_dict(self._prunegrow_cfg)
        seed = int(self._i_seed + 7919 * self._communication_round)
        plan = plan_expansion(self._model, ladder, target_level,
                              self._prunegrow_preseed, seed)
        ramp_new = apply_expansion(self._model, ladder, target_level, plan)
        self._prunegrow_ramp.extend(ramp_new)
        for item in plan:
            self._prunegrow_prov[(item["spec_idx"], item["group"])] = item["prov"]
        new_groups = {(i, g) for i, g in ladder.new_groups(target_level)}
        self._prunegrow_preseed = [
            e for e in self._prunegrow_preseed
            if (e["spec_idx"], e["group"]) not in new_groups]
        self._prunegrow_level = target_level
        self._prunegrow_level_since_round = int(self._communication_round)
        self._prunegrow_t_level = 0
        self._prunegrow_flat_windows = 0
        self._prunegrow_refresh_mask()
        counts = {}
        for item in plan:
            counts[item["prov"]] = counts.get(item["prov"], 0) + 1
        self.logger.info(
            f"[PruneGrow] 扩张到等级 {target_level}/{pc.L} | 新增分支={len(plan)} | "
            f"来源={counts} | round={self._communication_round}",
            extra={"tag": "PruneGrow扩张"},
        )

    def _prunegrow_on_train_end(self, avg_loss: float):
        """训练后更新 EMA / 驻留计数，判定扩张并推进渐进入场。"""
        if not self._prunegrow_enabled or self._prunegrow_ladder is None:
            return
        pc = PruneGrowConfig.from_dict(self._prunegrow_cfg)
        loss = float(avg_loss)
        beta = float(pc.beta)
        if not self._prunegrow_ema:
            self._prunegrow_ema.append(loss)
        else:
            self._prunegrow_ema.append((1.0 - beta) * self._prunegrow_ema[-1] + beta * loss)
        self._prunegrow_t_level += 1

        W = self._prunegrow_ladder.window_for(self._trainsetSize or pc.n_lo)
        if len(self._prunegrow_ema) > W + 1:
            self._prunegrow_ema = self._prunegrow_ema[-(W + 1):]
        if len(self._prunegrow_ema) > W:
            prev = self._prunegrow_ema[-1 - W]
            delta = (prev - self._prunegrow_ema[-1]) / max(prev, float(pc.epsilon))
            self._prunegrow_flat_windows = (self._prunegrow_flat_windows + 1
                                           if delta < float(pc.eps_p) else 0)
            t = self._prunegrow_t_level
            plateau = (self._prunegrow_flat_windows >= 2 and t >= int(pc.D_min))
            forced = t >= int(pc.D_max)
            if (plateau or forced) and self._prunegrow_level < int(pc.L):
                self._prunegrow_expand(self._prunegrow_level + 1)

        # 入场增益按轮推进（T_ramp=1 时一轮到 1）
        self._prunegrow_ramp = ramp_entry_gain(self._model, pc, self._prunegrow_ramp)

    def prunegrow_aggregate(self):
        """等级感知的 DFedAvg 聚合 + 预播种。

        每个坐标按实际贡献邻居集合归一化；慢客户端在全部本地支持集上聚合，
        快客户端只在 S_min(l_k,l_j) 上聚合，多出分支保持本地值。
        """
        if not self._prunegrow_enabled or self._prunegrow_ladder is None:
            return self.dfed_avg()

        valid = self.mailbox.get_valid_neighbor_info(self._start_time)
        before = len(valid)
        valid = [nb for nb in valid if nb.model_path and os.path.exists(nb.model_path)]
        if before != len(valid):
            self.logger.warning(
                f"PruneGrow: 跳过 {before - len(valid)} 个模型文件缺失的邻居 (视为丢包)",
                extra={"tag": "PruneGrow聚合"},
            )
        if not valid:
            self.logger.info("PruneGrow: 无有效邻居模型, 仅用本地模型",
                             extra={"tag": "PruneGrow聚合"})
            return valid

        ladder = self._prunegrow_ladder
        self._model.to(self._device)
        local_state = self._model.state_dict()
        local_mask = self._prunegrow_mask or masks_to_device(
            build_branch_masks(self._model, ladder, self._prunegrow_level), self._device)
        if self._aggregation_weight == "subset":
            w_local = float(self.get_real_trainset_size())
        else:
            w_local = float(self._trainsetSize)

        neighbor_states = []
        try:
            for nb in valid:
                m = nb.load_model().to(self._device)
                nb_level = getattr(nb, "prunegrow_level", None)
                if nb_level is None:
                    nb_level = self._prunegrow_level
                nb_level = int(nb_level)
                nb_mask = masks_to_device(
                    build_branch_masks(m, ladder, nb_level), self._device)
                if self._aggregation_weight == "subset" and nb.subset_num is not None:
                    w_nb = float(nb.subset_num)
                else:
                    w_nb = float(nb.data_num)
                neighbor_states.append((m, m.state_dict(), nb_mask, nb, w_nb, nb_level))

            agg_state = {}
            for key, local_val in local_state.items():
                lm = local_mask.get(key)
                if lm is None:
                    agg_state[key] = local_val.clone()
                    continue
                lv = local_val.float().to(self._device)
                num = lv * lm * w_local
                den = lm * w_local
                for _, nb_state, nm, _, w_nb, _ in neighbor_states:
                    nm_k = nm.get(key)
                    if nm_k is None:
                        continue
                    common = lm * nm_k
                    num = num + nb_state[key].float().to(self._device) * common * w_nb
                    den = den + common * w_nb
                agg_state[key] = torch.where(den > 0, num / den.clamp_min(1e-12), lv)

            # 预播种: 高阶邻居的下一级新分支参数（含下一层输入列）写入 D_k
            if self._prunegrow_level < int(ladder.cfg.L):
                target = self._prunegrow_level + 1
                for m, _, _, nb, _, nb_level in neighbor_states:
                    if nb_level <= self._prunegrow_level:
                        continue
                    since = getattr(nb, "prunegrow_level_since_round", None)
                    iters = max(0, int(nb.comm_round) - int(since if since is not None else nb.comm_round))
                    self._prunegrow_preseed.extend(make_preseed_entries(
                        m, ladder, target, int(nb.sender_id), int(nb.data_num), iters))
                self._prunegrow_cap_preseed()

            with torch.no_grad():
                for key, val in agg_state.items():
                    local_state[key].copy_(val.to(device=local_state[key].device,
                                                  dtype=local_state[key].dtype))
            self.logger.info(
                f"PruneGrow 聚合完成 | 等级={self._prunegrow_level} | "
                f"邻居={len(valid)} | 预播种条目={len(self._prunegrow_preseed)}",
                extra={"tag": "PruneGrow聚合"},
            )
        finally:
            for m, _, _, nb, _, _ in neighbor_states:
                m.cpu()
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            for nb in valid:
                nb.release_model()

        return valid

    def set_dimat_config(self, dimat_cfg: dict, enabled: bool):
        """设置 DIMAT 配置 (可选, 由 config 的 dimat 段自动注入, carry 亦可显式调用).

        DIMAT 作用于聚合算子层: 合并轮用激活匹配将邻域模型对齐到锚点排列
        后再加权平均 (替代朴素平均), 非合并轮跳过聚合. 不改模型结构,
        不增加任何通信字节; 对齐计算发生在聚合环节 (无状态, 可断点恢复).

        Args:
            dimat_cfg: DIMAT 超参 dict (见 src/dimat/config.py::DIMATConfig)
            enabled: 是否启用
        """
        from src.dimat import DIMATConfig

        self._dimat_enabled = enabled
        self._dimat_cfg = dimat_cfg if enabled else None
        if not enabled:
            return

        # 校验并透传 (无效配置在启动装配期即暴露, 不在训练中段失败)
        cfg = DIMATConfig.from_dict(self._dimat_cfg)
        self._dimat_cfg = cfg.to_dict()
        self.logger.info(
            f"DIMAT 已启用 | {cfg.describe()}",
            extra={"tag": "DIMAT配置"},
        )

    def set_svd_config(self, svd_cfg: dict, enabled: bool):
        """设置 SVD 低秩分解配置 (由 config 的 svd 段自动注入).

        仅校验并规范化超参; 不改变模型结构, 也不改变通信时间模拟口径.
        """
        from src.svd import SVDConfig

        self._svd_enabled = enabled
        self._svd_cfg = svd_cfg if enabled else None
        if not enabled:
            return
        cfg = SVDConfig.from_dict(self._svd_cfg or {})
        normalized = cfg.to_dict()
        # 任务前实测标定结果由 run_experiment 注入, SVDConfig 不负责校验,
        # 这里原样保留, 供 estimate_svd_time() 使用 B/A 比值。
        calibration = (self._svd_cfg or {}).get("calibration")
        if calibration is not None:
            normalized["calibration"] = calibration
        self._svd_cfg = normalized
        self.logger.info(
            f"SVD 已启用 | {cfg.describe()}",
            extra={"tag": "SVD配置"},
        )

    def decompose_to_svd(self) -> dict:
        """把当前本地模型分解为低秩因子, 供本轮发送。"""
        if not self._svd_enabled:
            return {}
        # train() 结束会把模型移回 CPU; 分解放到计算设备执行 (VGG 等大模型尤甚)
        self._model.to(self._device)
        factors = decompose_state_dict(self._model, self._svd_cfg or {})
        self._svd_factors_for_send = factors
        self._last_svd_factor_bytes = factors_byte_size(factors)
        self.logger.info(
            f"SVD 分解完成 | R={self.get_communication_round()} | "
            f"layers={len(factors['matrices'])} | "
            f"factor_bytes={self._last_svd_factor_bytes}",
            extra={"tag": "SVD分解"},
        )
        return factors

    def get_svd_factors(self):
        """取本轮待发送的因子 (由 decompose_to_svd 生成)。"""
        return getattr(self, "_svd_factors_for_send", None)

    def load_neighbor_factors(self, info: NeighborInfo):
        """从邻居 NeighborInfo 读取因子 dict。"""
        return info.load_svd_factors()

    def svd_aggregate(self):
        """对 U/S/V 因子按样本数加权平均, 还原权重后替换本地模型。

        与 dfed_avg 共用同一套邻居筛选/权重口径; 通信时间模拟不受影响。
        """
        if not self._svd_enabled:
            return []
        valid = self.mailbox.get_valid_neighbor_info(self._start_time)
        n_before = len(valid)
        valid = [nb for nb in valid
                 if nb.model_path and os.path.exists(nb.model_path)
                 and nb.svd_factor_path and os.path.exists(nb.svd_factor_path)]
        if len(valid) != n_before:
            self.logger.warning(
                f"SVD: 跳过 {n_before - len(valid)} 个因子文件缺失的邻居 (视为丢包)",
                extra={"tag": "SVD聚合"},
            )
        if not valid:
            self.logger.info("SVD: 无有效邻居因子, 仅用本地模型", extra={"tag": "SVD聚合"})
            return valid

        local_weight = (self.get_real_trainset_size()
                        if self._aggregation_weight == "subset"
                        else self._trainsetSize)
        factor_list = [decompose_state_dict(self._model, self._svd_cfg or {})]
        weight_list = [local_weight]
        for nb in valid:
            fac = nb.load_svd_factors()
            if fac is None:
                continue
            factor_list.append(fac)
            weight_list.append(nb.subset_num if (self._aggregation_weight == "subset"
                                                 and nb.subset_num is not None)
                               else nb.data_num)
        if len(factor_list) == 1:
            return valid

        averaged = average_factors(factor_list, weight_list)
        state = factors_to_state_dict(averaged, self._model.state_dict())
        self._model.load_state_dict(state)
        self._model.to(self._device)
        self._optimizer = torch.optim.SGD(
            self._model.parameters(), lr=self._lr,
            momentum=self._momentum, weight_decay=self._weight_decay)

        for nb in valid:
            nb.release_model()
        self.logger.info(
            f"SVD 聚合完成 | neighbors={len(factor_list)-1} | "
            f"weight_mode={self._aggregation_weight} | "
            f"weights={[int(w) for w in weight_list]}",
            extra={"tag": "SVD聚合"},
        )
        return valid

    # ---------- SAM Minimizer ----------
    def _create_sam_minimizer(self, optimizer):
        """创建 SAM/ASAM Minimizer 实例.

        Args:
            optimizer: PyTorch 优化器 (SGD)

        Returns:
            SAM minimizer 实例
        """
        params = {
            "model": self._model,
            "optimizer": optimizer,
            "rho": self._sam_rho,
            "eta": self._sam_eta,
        }
        if self._sam_use_asam:
            return ASAM(**params)
        else:
            return SAM(**params)

    def _train_step_sam(self, x, y, loss_fn):
        """执行单步 SAM 训练 (Ascent + Descent).

        Args:
            x: 输入数据
            y: 标签
            loss_fn: 损失函数

        Returns:
            loss: 当前 batch 的损失值
            grad_norm: 第一轮梯度的 L2 范数 (用于日志)
        """
        y = y.long()
        self._model.train()
        self._sam_minimizer.optimizer.zero_grad()

        # === Ascent Step ===
        # 1. 在当前权重 w 处计算梯度
        out = self._model(x)
        loss = loss_fn(out, y)
        loss.backward()

        # 2. 执行上升步: w -> w + epsilon (扰动)
        self._sam_minimizer.ascent_step()

        # === Descent Step ===
        # 3. 在扰动点 w' 处计算梯度
        self._model.train()
        out = self._model(x)
        loss = loss_fn(out, y)
        loss.backward()

        # TNA-PFN (FedPFN): 仅对下降步梯度施加掩码 (上升步梯度用于计算扰动, 不约束)
        if getattr(self, "_fedpfn_active_mask_for_batch", None) is not None:
            apply_gradient_mask(self._model, self._fedpfn_active_mask_for_batch)

        # 4. 使用扰动点的梯度更新原始权重 w
        self._sam_minimizer.descent_step()

        # 计算第一轮梯度范数 (用于日志)
        grad_norm = self._sam_minimizer.get_last_grad_norm()

        return loss.item(), grad_norm

    # ---------- DSpodFL 偶发性采样 ----------
    def sample_sporadic_indicators(self, neighbors: list):
        """采样双偶发性指示变量 v_i(k) 和 {v̂_ij(k)}, 以及本地 epoch 数决策 E_i(k).

        论文结构 (Def 4.6 / Assumption 4.3):
          - v_i(k) ~ Bernoulli(d_i), d_i 为客户端激活概率
          - v̂_ij(k) ~ Bernoulli(b_ij), b_ij 为链路激活概率
          - 各变量跨客户端/跨链路独立 (uncorrelated)
        环境对齐 (目标一):
          - compute_aligned: d_i 按客户端算力等级一次性确定并固定
          - link_quality: b_ij 按 GE 链路稳态成功率逐链路注入并固定
        本地 epoch 粒度 (目标二):
          - v_i(k)=1 时采样 E_i(k) ∈ {local_epoch_min..max_local_epoch} (上限 5),
            作为本轮本地训练的 epoch 数; E_i(k)=0 表示本轮不参与本地计算.

        Args:
            neighbors: 邻居 ID 列表
        """
        if not self._dspodfl_enabled or self._dspodfl_cfg is None:
            self._v_i_k = 1
            self._v_ij_k = {j: 1 for j in neighbors}
            self._prob_sgd_i = 1.0
            self._local_epochs_k = self._num_local_epoch
            return

        cfg = self._dspodfl_cfg
        rng = self._sporadic_rng

        # === 采样 v_i(k): 客户端活跃度 (概率 d_i) ===
        activation_mode = cfg.get("client_activation_mode", "uniform")
        if activation_mode == "compute_aligned":
            # 环境对齐: 按算力等级固定的 d_i (不随轮次重采样)
            d_i = self._ensure_dspodfl_d_i()
        elif activation_mode == "heterogeneous":
            # 论文原设定: 每轮独立重采样激活概率
            d_i = rng.uniform(
                cfg.get("activation_prob_min", 0.5),
                cfg.get("activation_prob_max", 0.9),
            )
        elif activation_mode == "beta":
            # 论文原设定: Beta(alpha, beta)
            alpha, beta = cfg.get("prob_sgd_dist_params", (0.5, 0.5))
            d_i = float(rng.beta(alpha, beta))
        else:
            # 统一模式: 所有客户端使用相同激活概率
            d_i = cfg.get("activation_prob", 0.8)
        self._v_i_k = int(rng.random() < d_i)
        self._prob_sgd_i = d_i  # 保存概率值供归一化时间计算使用

        # === 本地 epoch 粒度决策 E_i(k) (目标二) ===
        # v_i(k)=1 时本轮执行 E_i(k) ∈ {min..max} 个 local_epoch;
        # 上限同时受 max_local_epoch (默认 5) 与 client.num_local_epoch 约束.
        if self._v_i_k == 1:
            e_max = int(cfg.get("max_local_epoch", 5))
            e_max = max(1, min(e_max, self._num_local_epoch))
            e_min = max(1, min(int(cfg.get("local_epoch_min", 1)), e_max))
            if cfg.get("local_epoch_mode", "uniform") == "full":
                self._local_epochs_k = e_max
            else:
                self._local_epochs_k = int(rng.integers(e_min, e_max + 1))
        else:
            self._local_epochs_k = 0

        # === 采样 {v̂_ij(k)}: 链路活跃度 (概率 b_ij) ===
        link_mode = cfg.get("link_activation_mode", "independent")
        self._v_ij_k = {}

        if link_mode == "link_quality":
            # 环境对齐: 使用按 GE 稳态成功率注入的固定 b_ij
            default_b = cfg.get("link_activation_prob", 0.7)
            for j in neighbors:
                b_ij = self._dspodfl_b_ij.get(j, default_b)
                self._v_ij_k[j] = int(rng.random() < b_ij)
        elif link_mode == "node_dependent":
            # 节点相关模式: v̂_ij(k) = u_i(k) · u_j(k)
            # u_i(k) 已由 v_i(k) 决定 (客户端活跃则链路可能活跃)
            u_i = self._v_i_k
            for j in neighbors:
                # 邻居 j 的活跃状态 (使用相同概率采样)
                if activation_mode == "heterogeneous":
                    p_j = rng.uniform(
                        cfg.get("activation_prob_min", 0.5),
                        cfg.get("activation_prob_max", 0.9),
                    )
                else:
                    p_j = d_i
                u_j = int(rng.random() < p_j)
                self._v_ij_k[j] = u_i * u_j
        else:
            # 独立链路模式: 每条链路独立采样
            p_link = cfg.get("link_activation_prob", 0.7)
            for j in neighbors:
                self._v_ij_k[j] = int(rng.random() < p_link)

        if cfg.get("log", {}).get("verbose", True):
            active_links = sum(1 for v in self._v_ij_k.values() if v == 1)
            self.logger.info(
                f"DSpodFL 偶采样 | v_i(k)={self._v_i_k} (d_i={d_i:.2f}) | "
                f"E_i(k)={self._local_epochs_k} | "
                f"活跃链路={active_links}/{len(neighbors)}",
                extra={"tag": "DSpodFL偶发性"},
            )

    @staticmethod
    def _clip_gradient(grad: torch.Tensor, max_norm: float = 1.0) -> torch.Tensor:
        """梯度裁剪: 防止梯度爆炸导致 NaN.

        使用 L2 范数裁剪, 如果梯度范数超过 max_norm, 则按比例缩放.

        Args:
            grad: 梯度张量
            max_norm: 最大梯度范数阈值

        Returns:
            裁剪后的梯度
        """
        grad_norm = torch.norm(grad)
        if grad_norm > max_norm:
            grad = grad * (max_norm / (grad_norm + 1e-8))
        return grad

    def compute_dspodfl_lr(self) -> float:
        """计算 DSpodFL 当前学习率 α(k).

        调度策略 (论文 Prop 4.10 / Sec 4.4):
          - "constant": α(k) = lr (默认, 常步长满足 Prop 4.10 约束时获几何
            收敛率 O(ρ(Φ)^K), 与 DFedAvg 对齐, 保证"模拟时间-准确率"快速收敛)
          - "inverse": α(k) = lr / (k+1)^beta (递减步长, 零最优性 gap)
        """
        if not self._dspodfl_enabled or self._dspodfl_cfg is None:
            return self._lr

        schedule = self._dspodfl_cfg.get("lr_schedule", "constant")
        if schedule == "inverse":
            beta = self._dspodfl_cfg.get("lr_beta", 0.5)
            k = max(self._communication_round, 0)
            self._dspodfl_lr = self._lr / ((k + 1) ** beta)
        else:
            self._dspodfl_lr = self._lr
        return self._dspodfl_lr

    def _apply_dspodfl_lr(self):
        """将 DSpodFL 当前学习率 α(k) 写入 optimizer (修复调度死代码).

        在 train() 构建/复用 optimizer 后调用; constant 模式下 α(k)=lr,
        与 DFedAvg 完全一致, 无需改动 param_groups.
        """
        if not self._dspodfl_enabled or self._optimizer is None:
            return
        alpha_k = self.compute_dspodfl_lr()
        for param_group in self._optimizer.param_groups:
            param_group["lr"] = alpha_k

    # ---------- DSpodFL 聚合与更新 ----------
    def dspodfl_avg(self):
        """DSpodFL  gossip 聚合: 使用 Metropolis-Hastings 权重计算邻居差异加权和.

        聚合公式 (论文 Eq.(2)):
          aggr_i(k) = Σ_{j∈N_i} r_ij · (θ_j(k) - θ_i(k)) · v̂_ij(k)
        其中 Metropolis-Hastings 权重:
          r_ij = 1 / (1 + max{|N_i|, |N_j|})

        v̂_ij(k) 的门控位置 (目标三, 关键修正):
          论文同步模型中 v̂_ij(k) 是"每条链路每次迭代一次"的判定, 同时决定
          发送与接收. 异步仿真下两端 round 计数器不同, 旧实现让接收方再用
          本轮重新采样的 v̂_ij 门控一次, 导致链路有效可用性变为 b_ij²
          (旧 independent 模式仅 0.7²=0.49), 与 Def 4.6 (b_ij = E[v̂_ij])
          不符, 共识收缩被显著拖慢.
          修正: v̂_ij(k) 仅在发送方生效 (链路被使用 <=> 发送方在该链路广播),
          信箱中到达的模型必然来自被使用的链路, 接收方直接聚合全部有效
          邻居模型 — 有效链路可用性回到 b_ij 本身.

        子集协同 (subset + DSpodFL):
          除模型差值和外, 还缓存各有效邻居附带的语义原型
          (_cached_neighbor_protos), 供本轮子集构造的 PM 筛选做跨客户端
          共识原型聚合 — 与 dfed_avg 的行为保持一致.

        Returns:
            (valid_neighbors, aggr_state)
            - aggr_state: 聚合结果 state_dict (参数差值和), 无有效邻居时为 None
        """
        self.logger.info(
            f"开始 DSpodFL 聚合 | 本轮开始时间={self._start_time:.4f} | "
            f"信箱状态: {self.mailbox.get_storage_summary()}",
            extra={"tag": "DSpodFL"},
        )
        valid_neighbors = self.mailbox.get_valid_neighbor_info(self._start_time)

        # 防御: 过滤模型文件缺失的邻居 (best-effort 恢复后仍有个别模型可能缺失,
        # 视为本轮丢包跳过聚合, 与 Gilbert-Elliott / DSpodFL 偶发丢包语义一致)
        n_before = len(valid_neighbors)
        valid_neighbors = [nb for nb in valid_neighbors
                           if nb.model_path and os.path.exists(nb.model_path)]
        if len(valid_neighbors) != n_before:
            self.logger.warning(
                f"DSpodFL: 跳过 {n_before - len(valid_neighbors)} 个模型文件缺失的邻居 "
                f"(视为丢包, best-effort 降级)", extra={"tag": "DSpodFL"})

        if len(valid_neighbors) == 0:
            self.logger.info("无有效邻居模型, 聚合项为零", extra={"tag": "DSpodFL"})
            self._dspodfl_aggr = None
            return valid_neighbors, self._dspodfl_aggr

        for nb in valid_neighbors:
            self.logger.info(
                f"  选用邻居 Client{nb.sender_id:05d} | recv_time={nb.recv_time:.4f} | "
                f"comm_round={nb.comm_round} | data_num={nb.data_num}",
                extra={"tag": "DSpodFL"},
            )

        # 本地模型移到 GPU
        self._model.to(self._device)
        local_state = self._model.state_dict()
        old_model = self._model

        neighbor_models_on_device = []
        try:
            for nb in valid_neighbors:
                if self._svd_enabled and nb.svd_factor_path and os.path.exists(nb.svd_factor_path):
                    # svd 方法: 先把收到的因子还原为权重, 再走原有 DSpodFL gossip
                    factors = nb.load_svd_factors()
                    nb_model_cpu = factors_to_model(factors, self._model) if factors else nb.load_model()
                else:
                    nb_model_cpu = nb.load_model()
                nb_model_cpu.to(self._device)
                neighbor_models_on_device.append(nb_model_cpu)

            # 计算 DSpodFL 聚合: aggr = Σ r_ij · (θ_j - θ_i)
            # (v̂_ij(k) 已在发送方门控: 信箱仅收录被使用链路上到达的模型)
            aggr_state = {}
            active_count = 0
            for i, nb in enumerate(valid_neighbors):
                # Metropolis-Hastings 权重: r_ij = 1 / (1 + max(|N_i|, |N_j|))
                degree_j = self._neighbor_degrees.get(nb.sender_id, self._degree_i)
                r_ij = 1.0 / (1 + max(self._degree_i, degree_j))

                nb_state = neighbor_models_on_device[i].state_dict()
                active_count += 1

                for key in local_state.keys():
                    local_val = local_state[key].float().to(self._device)
                    nb_val = nb_state[key].float().to(self._device)
                    diff = nb_val - local_val
                    if key not in aggr_state:
                        aggr_state[key] = r_ij * diff
                    else:
                        aggr_state[key] += r_ij * diff

                self.logger.info(
                    f"  聚合邻居 Client{nb.sender_id:05d} | r_ij={r_ij:.4f} | "
                    f"degree_i={self._degree_i}, degree_j={degree_j}",
                    extra={"tag": "DSpodFL"},
                )

            del local_state

            if active_count == 0:
                self.logger.info("无有效邻居模型, 聚合项为零", extra={"tag": "DSpodFL"})
                self._dspodfl_aggr = None
            else:
                self._dspodfl_aggr = aggr_state
                self.logger.info(
                    f"DSpodFL 聚合完成 | 聚合邻居={active_count}/{len(valid_neighbors)}",
                    extra={"tag": "DSpodFL"},
                )

            # 子集构造: 缓存邻居原型供本轮子集构造使用 (与 dfed_avg 同款).
            # 修复前 _cached_neighbor_protos 只在 dfed_avg 中填充, DSpodFL 下
            # 恒为空列表, 导致 construct_subset 收到空邻居原型、
            # aggregate_consensus_prototypes 退化为纯本地原型, PM 筛选的
            # "跨客户端共识"分量失效; 同时 TRAIN_FINISH 计算并随广播附带的
            # 原型也无人消费 (浪费带宽与计算). 缓存后两者同时解决.
            if self._subset_constructor is not None:
                neighbor_protos = []
                data_sizes_for_proto = [self._trainsetSize]
                for nb in valid_neighbors:
                    if nb.prototypes is not None:
                        neighbor_protos.append(nb.prototypes)
                        data_sizes_for_proto.append(nb.data_num)
                self._cached_neighbor_protos = neighbor_protos
                self._cached_data_sizes = data_sizes_for_proto
                self.logger.info(
                    f"DSpodFL 邻居原型已缓存 | 有效原型={len(neighbor_protos)}/"
                    f"{len(valid_neighbors)} (供本轮子集 PM 筛选的共识聚合使用)",
                    extra={"tag": "DSpodFL"},
                )

            # 释放旧模型
            old_model.cpu()
            del old_model
            if self._device.type == "cuda":
                torch.cuda.empty_cache()

        finally:
            # 释放 GPU 显存 (模型对象)
            for m in neighbor_models_on_device:
                m.cpu()
            del neighbor_models_on_device
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            # 注意: 不释放磁盘上的模型文件!
            # DSpodFL 需要保留模型文件供下一轮聚合使用
            # 信箱会在模型过时自动清理 (get_valid_neighbor_info)

        return valid_neighbors, self._dspodfl_aggr

    def dspodfl_update(self, gradient_state: dict = None):
        """应用 DSpodFL 更新方程: θ_i(k+1) = θ_i(k) + aggr_i - g_i(k)·v_i(k)

        本地 epoch 粒度下的耦合方式 (目标二/目标三, 关键修正):
          本框架的 train() 已就地对 self._model 施加本地训练 (E_i(k) 个 epoch 的
          整段漂移 step), 即 Eq.(2) 中的 -α(k)·g_i(k)·v_i(k) 项已经体现在
          训练后的模型里 (g_i(k) = θ_before - θ_after = -step).
          官方参考实现 (Agent.py) 的等价语义: 梯度在临时副本 w2 上计算,
          模型本身不被原地训练, 再执行 param += aggregation - gradient,
          最终 θ_new = θ_k + aggr + step.
          若在此处对"已训练模型"再减一次 g_i(k), 本地步长会被二次施加
          (旧实现等效 ×1.2, 整 epoch 漂移口径下为 ×2), 与 Eq.(2) 不符.
          因此本方法对已训练模型仅再施加聚合项:
              θ_i(k+1) = θ_trained + aggr_i = θ_i(k) + step + aggr_i
          gradient_state 仅用于日志/数值安全检查, 不参与参数更新.

        Args:
            gradient_state: 本地梯度 state_dict (若 v_i(k)=0 则为 None 或零)
        """
        if not self._dspodfl_enabled:
            return

        # NaN检测: 如果上一轮检测到NaN, 跳过更新 (保持旧模型)
        if self._dspodfl_nan_detected:
            self.logger.warning(
                "[DSpodFL] 上一轮检测到NaN, 跳过本轮更新 (保持旧模型)",
                extra={"tag": "DSpodFL更新"},
            )
            self._dspodfl_nan_detected = False
            return

        self._model.to(self._device)
        local_state = self._model.state_dict()

        # 应用聚合项: θ_trained += aggr_i
        # (本地 epoch 漂移已由 train() 就地施加, 此处不重复施加梯度项, 见 docstring)
        if self._dspodfl_aggr is not None:
            for key in local_state.keys():
                aggr_val = self._dspodfl_aggr[key].to(self._device)
                local_state[key] = local_state[key].float().to(self._device) + aggr_val

        # NaN检测: 检查更新后的参数是否包含NaN
        for key, val in local_state.items():
            if torch.isnan(val).any() or torch.isinf(val).any():
                self._dspodfl_nan_detected = True
                self.logger.error(
                    f"[DSpodFL] 检测到NaN/Inf in {key}, 取消本轮更新",
                    extra={"tag": "DSpodFL更新"},
                )
                self._model.cpu()
                if self._device.type == "cuda":
                    torch.cuda.empty_cache()
                return

        # 加载更新后的参数
        self._model.load_state_dict(local_state)
        self._model.cpu()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()

        self.logger.info(
            f"DSpodFL 更新完成 | v_i(k)={self._v_i_k} | E_i(k)={self._local_epochs_k} | "
            f"aggr={'有' if self._dspodfl_aggr is not None else '无'} | "
            f"drift={'已由train()就地施加' if self._v_i_k == 1 and gradient_state is not None else '无'} | "
            f"grad_norm={self._last_grad_norm:.4f}",
            extra={"tag": "DSpodFL更新"},
        )

    def _subset_schedule_round(self) -> int:
        """子集动态配比日程所使用的轮次索引.

        DFedAvg 等算法每轮都训练, 日程轮次 = 通信轮次 (原语义, 行为不变).
        DSpodFL 启用时, v_i(k)=0 的跳过轮也会递增通信轮次但不训练; 若沿用
        通信轮次, 跳过轮会无谓消耗子集动态配比阶段 T, 使动态配比提前结束、
        更早进入全量训练. 因此 DSpodFL 下日程按"真实本地训练轮"推进
        (每完成一次本地训练 _local_train_rounds +1, 见 train()).
        """
        if self._dspodfl_enabled:
            return self._local_train_rounds
        return self._communication_round

    def compute_local_prototype(self, round_idx: int = None) -> Optional[torch.Tensor]:
        """计算本地语义原型 (用于通信前附带传输).

        在本地训练完成后、通信前调用.
        t>=T (全量训练阶段) 停止计算 (返回 None).
        round_idx 缺省取子集日程轮次 (见 _subset_schedule_round).
        """
        if self._subset_constructor is None:
            return None
        t = self._subset_schedule_round() if round_idx is None else round_idx
        if self._subset_constructor.is_full_train(t):
            return None
        if self._trainset is None or self._trainsetSize == 0:
            return None
        from src.subset_constructor.prototype import compute_local_prototypes_from_dataset
        proto = compute_local_prototypes_from_dataset(
            model=self._model,
            dataset=self._trainset,
            num_classes=self._num_classes,
            device=self._device,
            batch_size=self._subset_constructor.cfg.feature.batch_size,
            l2_normalize=self._subset_constructor.cfg.feature.l2_normalize,
        )
        return proto

    def get_real_trainset_size(self, round_idx: int = None) -> int:
        """获取本轮实际训练样本数 (真实筛选, 用于时间估算).

        t=0 或 t>=T 返回原始训练集大小.
        round_idx 缺省取子集日程轮次 (见 _subset_schedule_round).
        """
        if self._subset_constructor is None:
            return self._trainsetSize
        t = self._subset_schedule_round() if round_idx is None else round_idx
        if self._subset_constructor.is_full_train(t):
            return self._trainsetSize
        # 动态配比阶段: D(t) = N·ρ(t)
        ratios = self._subset_constructor.compute_ratios(t, self._trainsetSize)
        return max(1, ratios["D"])

    def simulate_train_time(self) -> float:
        """估算本轮本地训练时间 (FLOPs 口径, 与 DFedAvg 等算法一致).

        DSpodFL 启用时 R 取本轮实际决策的本地 epoch 数 E_i(k) (v_i(k)=1 时
        E_i(k)∈{1..5}, v_i(k)=0 时由调用方直接置 0); 其余算法 R=num_local_epoch.
        公式 T = D×R×C/f_i 本身不变.
        """
        num_samples = self.get_real_trainset_size()
        # DSpodFL: 使用本轮决策的 epoch 数 (目标二), 未启用时用配置的全量 epoch 数
        if self._dspodfl_enabled:
            num_epochs = self._local_epochs_k if self._v_i_k == 1 else 0
        else:
            num_epochs = self._num_local_epoch
        if num_samples > 0 and num_epochs > 0:
            t = estimate_compute_time(
                model_name=self._model_name,
                num_samples=num_samples,
                num_epochs=num_epochs,
                compute_level=self._compute_level,
                heterogeneity_factor=self._heterogeneity_factor,
                image_dim=self._image_dim,
            )
            self.logger.info(
                f"训练时间估算 | N={num_samples} (子集={self._subset_constructor is not None}) | "
                f"E={num_epochs} (dspodfl={self._dspodfl_enabled}) | "
                f"f={self._device_frequency/1e9:.2f}GHz | "
                f"hetero={self._heterogeneity_factor:.4f} | T={t:.4f}s",
                extra={"tag": "训练时间"},
            )
            return t
        if num_samples <= 0:
            return float(np.random.normal(self._train_time_mean, self._train_time_std))
        return 0.0

    def simulate_svd_time(self, train_time: float = None) -> float:
        """估算本轮训练后 30% 截断 SVD 分解耗时 (秒).

        首选口径: T_svd = (C/steps) * (B/A) * noise, 其中 C 是本轮模拟
        本地训练总时间, steps=ceil(D*R/128), B/A 来自任务前同机实测标定。
        弱设备 C 更大, 因而 T_svd 更长; DSpodFL v_i(k)=0 时返回 0。
        """
        if not self._svd_enabled:
            self._last_svd_time = 0.0
            return 0.0
        if self._dspodfl_enabled and getattr(self, "_v_i_k", 1) == 0:
            # 本轮不训练则不分解; 必须清空上一轮缓存, 否则 _handle_train_finish
            # 会把旧值当作本轮 SVD 时间写入记录.
            self._last_svd_time = 0.0
            return 0.0

        num_samples = self.get_real_trainset_size()
        if self._dspodfl_enabled:
            num_epochs = self._local_epochs_k if self._v_i_k == 1 else 0
        else:
            num_epochs = self._num_local_epoch
        steps = max(1, math.ceil(num_samples * num_epochs / 128.0))

        if train_time is None:
            train_time = getattr(self, "_last_train_time", 0.0)
        if train_time is None or train_time <= 0:
            train_time = estimate_compute_time(
                model_name=self._model_name,
                num_samples=num_samples,
                num_epochs=num_epochs,
                compute_level=self._compute_level,
                heterogeneity_factor=self._heterogeneity_factor,
                image_dim=self._image_dim,
            )

        num_layers = 0
        decomposed_params = 0
        for module in self._model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                num_layers += 1
                decomposed_params += module.weight.numel()
        t = estimate_svd_time(
            model_name=self._model_name,
            compute_level=self._compute_level,
            heterogeneity_factor=self._heterogeneity_factor,
            svd_cfg=self._svd_cfg,
            image_dim=self._image_dim,
            num_layers=num_layers,
            decomposed_params=decomposed_params,
            client_train_time=train_time,
            num_batch_steps=steps,
        )
        self._last_svd_time = t

        calib = (self._svd_cfg or {}).get("calibration") or {}
        ratio = (calib.get("svd_to_train_batch128_ratio", 0.0)
                 if isinstance(calib, dict)
                 else getattr(calib, "svd_to_train_batch128_ratio", 0.0))
        self.logger.info(
            f"SVD 分解时间估算 | model={self._model_name} | "
            f"basis={'measured_ratio' if ratio else 'baseline_fallback'} | "
            f"B/A={float(ratio):.4f} | C={train_time:.6f}s | steps={steps} | "
            f"T_batch={train_time / steps:.6f}s | "
            f"level={self._compute_level} | f={self._device_frequency/1e9:.2f}GHz | "
            f"hetero={self._heterogeneity_factor:.4f} | T_svd={t:.6f}s",
            extra={"tag": "SVD时间"},
        )
        return t

    # ---------- 训练 ----------
    def _apply_lr_schedule(self):
        """按通信轮次应用学习率调度 (step / cosine / exponential).

        step:        越过里程碑 (相对 num_round 的比例) 时乘以 gamma
        cosine:      lr(k) = lr × 0.5 × (1 + cos(π·k/T)), T = num_round
        exponential: lr(k) = lr × base^(k / step_rounds),
                     base=lr_decay_exp_base, step_rounds=lr_decay_step_rounds
                     (0 时按 num_round/10 推导, 整程衰减 base^10 倍)

        轮次 k 取客户端自身 communication_round (异步 DFL 下各客户端略有参差).

        优先级策略 (与 DSpodFL/DFedSAM 原生调度的关系, 杜绝静默覆盖):
          - lr_schedule == "none" (默认): 本方法不生效, 算法原生调度
            (DSpodFL constant/inverse, DFedSAM inverse) 行为与改造前一致;
          - lr_schedule 显式设置: 本方法为最终生效者 — 在 train() 中
            原生调度之后、训练之前统一应用, 并打印一次生效日志.
        """
        if self._optimizer is None:
            return
        k = max(self._communication_round, 0)
        if self._lr_schedule == "step":
            factor = 1.0
            for ratio in self._lr_decay_milestones:
                if self._num_round_total > 0 and k >= ratio * self._num_round_total:
                    factor *= self._lr_decay_gamma
            new_lr = self._lr * factor
        elif self._lr_schedule == "cosine":
            T = self._num_round_total if self._num_round_total > 0 else max(k + 1, 1)
            new_lr = self._lr * 0.5 * (1.0 + float(np.cos(np.pi * min(k, T) / T)))
        elif self._lr_schedule == "exponential":
            step_rounds = self._lr_decay_step_rounds
            if step_rounds <= 0:
                step_rounds = max(self._num_round_total // 10, 1)
            new_lr = self._lr * (self._lr_decay_exp_base ** (k / step_rounds))
        else:
            return
        for param_group in self._optimizer.param_groups:
            param_group["lr"] = new_lr

        # 生效调度日志 (仅一次): 说明当前生效调度及被覆盖的算法原生调度
        if not self._lr_schedule_logged:
            self._lr_schedule_logged = True
            overridden = []
            if self._dspodfl_enabled:
                dspodfl_sched = (self._dspodfl_cfg.get("lr_schedule", "constant")
                                 if self._dspodfl_cfg else "constant")
                overridden.append(f"DSpodFL({dspodfl_sched})")
            if (self._sam_enabled and self._sam_cfg
                    and self._sam_cfg.get("lr_schedule", "constant") == "inverse"):
                overridden.append("DFedSAM(inverse)")
            msg = f"[LR] 生效调度: {self._lr_schedule} (client.lr_schedule)"
            if overridden:
                msg += f" | 已覆盖算法原生调度: {', '.join(overridden)}"
            self.logger.info(msg, extra={"tag": "LR调度"})

    def train(self, test_mode: bool = False, return_gradient: bool = False):
        """本地训练 (支持 DSpodFL 偶发性计算).

        Args:
            test_mode: 测试模式 (跳过实际训练)
            return_gradient: 是否返回梯度 state_dict (用于 DSpodFL 更新)

        Returns:
            若 return_gradient=True, 返回 (avg_loss, gradient_state_dict)
            否则返回 avg_loss
        """
        if test_mode:
            self.logger.info(
                f"[测试模式] 第{self._communication_round}轮跳过实际训练",
                extra={"tag": "本地训练"},
            )
            self._round_loss.append(0.0)
            if return_gradient:
                return 0.0, None
            return 0.0

        # DSpodFL: 若 v_i(k)=0, 跳过本地计算
        if self._dspodfl_enabled and self._v_i_k == 0:
            self.logger.info(
                f"[DSpodFL] v_i(k)=0, 跳过第{self._communication_round}轮本地计算",
                extra={"tag": "本地训练"},
            )
            self._round_loss.append(0.0)
            if return_gradient:
                return 0.0, None
            return 0.0

        # DSpodFL: 本轮实际执行的本地 epoch 数 E_i(k) (目标二).
        # v_i(k)=1 时 E_i(k)∈{1..5} 由偶发性采样决策; 未启用 DSpodFL 时为全量
        # num_local_epoch (与 DFedAvg 等算法一致).
        local_epochs = (self._local_epochs_k
                        if self._dspodfl_enabled and self._v_i_k == 1
                        else self._num_local_epoch)

        self.logger.info(
            f"开始第{self._communication_round}轮本地训练 "
            f"(epoch={local_epochs}, dspodfl={self._dspodfl_enabled})",
            extra={"tag": "本地训练"},
        )

        # 子集动态配比日程轮次: DSpodFL 下按真实训练轮推进 (跳过轮不消耗日程)
        t_subset = self._subset_schedule_round()

        # DSpodFL: 保存训练前模型状态 (用于计算整 epoch 漂移梯度)
        if self._dspodfl_enabled:
            self._pre_train_state = {
                key: val.clone().cpu()
                for key, val in self._model.state_dict().items()
            }

        # ===== 子集构造: rho 变化日志 (训练前) =====
        if self._subset_constructor is not None:
            t = t_subset
            rho_0 = self._subset_constructor._adaptive_rho_0
            if rho_0 is not None and self._trainset is not None:
                ratios = self._subset_constructor.compute_ratios(t, self._trainsetSize)
                if self._subset_constructor.is_full_train(t):
                    self.logger.info(
                        f"ρ 变化 | t={t}/{self._subset_constructor.cfg.T} | "
                        f"全量训练阶段 (ρ₀ⁱ={rho_0:.4f}, ρ(t)=1.0, D={self._trainsetSize})",
                        extra={"tag": "ρ变化"},
                    )
                else:
                    self.logger.info(
                        f"ρ 变化 | t={t}/{self._subset_constructor.cfg.T} | "
                        f"ρ₀ⁱ={rho_0:.4f} → ρ(t)={ratios['rho']:.4f} | "
                        f"D(t)={ratios['D']}/{self._trainsetSize}",
                        extra={"tag": "ρ变化"},
                    )
        self._model.to(self._device)
        if self._optimizer is None:
            self._optimizer = torch.optim.SGD(
                self._model.parameters(), lr=self._lr, momentum=self._momentum,
                weight_decay=self._weight_decay)
        # DSpodFL: 应用当前学习率 α(k) (修复 inverse 调度死代码; constant 模式
        # 下 α(k)=lr, 与 DFedAvg 完全一致)
        if self._dspodfl_enabled:
            self._apply_dspodfl_lr()
        # 通用学习率调度 (client.lr_schedule): 显式设置时在算法原生调度之后、
        # 训练之前统一应用, 保证训练使用的就是最终生效值 (见 _apply_lr_schedule
        # 优先级策略; lr_schedule="none" 时完全不应用, 原生调度行为不变).
        if self._lr_schedule != "none":
            self._apply_lr_schedule()
        loss_fn = nn.CrossEntropyLoss()
        epoch_losses = []

        # DFedSAM: 创建 SAM minimizer
        self._sam_minimizer = None
        if self._sam_enabled:
            self._sam_minimizer = self._create_sam_minimizer(self._optimizer)
            if self._sam_cfg and self._sam_cfg.get("log", {}).get("verbose", True):
                self.logger.info(
                    f"DFedSAM | SAM Minimizer 已创建 | rho={self._sam_rho} | "
                    f"eta={self._sam_eta} | use_asam={self._sam_use_asam}",
                    extra={"tag": "DFedSAM"},
                )

        # ===== 子集构造 (若启用且在动态配比阶段 1<=t<T) =====
        # t 取子集日程轮次 (DSpodFL 下为真实训练轮索引, 非通信轮次)
        use_subset = (self._subset_constructor is not None
                      and not self._subset_constructor.is_full_train(t_subset)
                      and t_subset > 0
                      and self._trainset is not None)
        subset_dataset = None
        if use_subset:
            neighbor_protos = self._cached_neighbor_protos
            data_sizes = self._cached_data_sizes if self._cached_data_sizes else [self._trainsetSize]
            local_proto = self.compute_local_prototype(t_subset)
            try:
                selected_idx, stats = \
                    self._subset_constructor.construct_subset(
                        model=self._model, trainset=self._trainset,
                        local_proto=local_proto,
                        neighbor_protos=neighbor_protos, data_sizes=data_sizes,
                        current_round=t_subset)
                if selected_idx.numel() > 0:
                    from src.subset_constructor.dataset import SubsetDataset, collate_subset
                    selected_indices = selected_idx.tolist()
                    subset_dataset = SubsetDataset(selected_indices)
                    self._current_train_indices = selected_indices
            except Exception as e:
                self.logger.warning(
                    f"子集构造失败, 回退全量训练: {e}",
                    extra={"tag": "子集构造"},
                )
                use_subset = False

        # ===== 训练 =====
        # 子集构造/原型计算内部会 model.cpu(), 训练前需重新移到 device
        self._model.to(self._device)

        # ===== TNA-PFN (FedPFN): 取本轮掩码并锁定 =====
        # 掩码版本由当前虚拟时间驱动; 一轮本地训练 (E 个 epoch) 内版本锁定.
        self._fedpfn_base_mask = None
        self._fedpfn_active_mask_for_batch = None
        if self._mask_scheduler is not None:
            self._fedpfn_base_mask = self._mask_scheduler.mask_at(
                self._current_sim_time)

        if use_subset and subset_dataset is not None:
            # 子集训练: 仅真实样本, 完整网络前向
            loader = DataLoader(
                subset_dataset, batch_size=self._batch_size, shuffle=True,
                collate_fn=lambda batch: collate_subset(batch, self._trainset, self._device),
                num_workers=0)
            for ep in range(local_epochs):
                active_mask = self._fedpfn_active_mask(ep, local_epochs)
                if self._prunegrow_enabled and self._prunegrow_mask is not None:
                    active_mask = self._prunegrow_mask
                for real_x, real_y in loader:
                    # BatchNorm 训练模式要求每通道 >1 个值: 跳过不足 2 样本的尾批
                    # (子集大小 D(t) 满足 D≡1 (mod batch_size) 时尾批恰为 1 样本;
                    #  ResNet 在 32×32 输入下 layer4 特征图为 1×1, 会直接抛
                    #  ValueError: Expected more than 1 value per channel)
                    if real_x.size(0) < 2:
                        continue
                    if self._sam_enabled and self._sam_minimizer is not None:
                        # DFedSAM: 两步梯度计算
                        loss_val, grad_norm = self._train_step_sam(real_x, real_y, loss_fn)
                        epoch_losses.append(loss_val)
                        self._sam_first_grad_norm = grad_norm
                    else:
                        self._model.train()
                        self._optimizer.zero_grad()
                        out = self._model(real_x)
                        loss = loss_fn(out, real_y)
                        epoch_losses.append(loss.item())
                        loss.backward()
                        if active_mask is not None:
                            apply_gradient_mask(self._model, active_mask)
                        self._optimizer.step()
        else:
            # 全量训练 (t=0 或 t>=T, 原逻辑)
            self._current_train_indices = None
            loader = DataLoader(
                self._trainset, batch_size=self._batch_size, shuffle=True,
            )
            for ep in range(local_epochs):
                active_mask = self._fedpfn_active_mask(ep, local_epochs)
                if self._prunegrow_enabled and self._prunegrow_mask is not None:
                    active_mask = self._prunegrow_mask
                for x, y in loader:
                    x, y = x.to(self._device), y.to(self._device)
                    # BatchNorm 训练模式要求每通道 >1 个值: 跳过不足 2 样本的尾批
                    # (客户端本地数据量满足 N≡1 (mod batch_size) 时尾批恰为 1 样本,
                    #  对含 BatchNorm 的模型 (ResNet/VGG_bn) 会直接崩溃)
                    if x.size(0) < 2:
                        continue
                    if self._sam_enabled and self._sam_minimizer is not None:
                        # DFedSAM: 两步梯度计算
                        loss_val, grad_norm = self._train_step_sam(x, y, loss_fn)
                        epoch_losses.append(loss_val)
                        self._sam_first_grad_norm = grad_norm
                    else:
                        self._model.train()
                        self._optimizer.zero_grad()
                        out = self._model(x)
                        loss = loss_fn(out, y.long())
                        epoch_losses.append(loss.item())
                        loss.backward()
                        if active_mask is not None:
                            apply_gradient_mask(self._model, active_mask)
                        self._optimizer.step()

        avg = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        self._round_loss.append(avg)

        # PruneGrow: 损失 EMA + 平台判定 + 扩张 + 渐进入场（在模型移回 CPU 前完成；
        # 不触碰训练时间估算，只改变哪些梯度/坐标被更新）
        self._prunegrow_on_train_end(avg)

        # 子集动态配比日程: 本轮完成了一次真实本地训练, 日程轮次 +1.
        # (v_i(k)=0 的跳过轮已在函数前部早退, 不会到达此处; 非 DSpodFL
        #  算法每轮都训练, 该计数器不被使用, 日程仍取通信轮次.)
        self._local_train_rounds += 1

        # DFedSAM: 学习率调度 (逆时间递减).
        # 注意: client.lr_schedule 显式设置时通用调度优先 (在训练前已应用),
        # 此处不再覆盖, 避免两种调度静默冲突 (见 _apply_lr_schedule 优先级策略).
        if self._sam_enabled and self._sam_cfg and self._lr_schedule == "none":
            schedule = self._sam_cfg.get("lr_schedule", "constant")
            if schedule == "inverse":
                beta = self._sam_cfg.get("lr_beta", 0.5)
                k = max(self._communication_round, 0)
                new_lr = self._lr / ((k + 1) ** beta)
                for param_group in self._optimizer.param_groups:
                    param_group["lr"] = new_lr

        # DSpodFL: 计算梯度 g_i(k) = θ_before - θ_after (整 epoch 漂移)
        # 口径说明 (目标二):
        #   - 与官方参考实现 Agent.py 同口径: gradient = param.data - param2.data,
        #     即本地训练前后的参数差 (已包含学习率 α 与动量效应);
        #   - 本地 epoch 粒度下, 该差值就是"客户端本轮 E_i(k) 个本地 epoch 相对
        #     轮初模型的整 epoch 漂移", 直接作为 Eq.(2) 中的 g_i(k)·v_i(k) 项,
        #     不再除以 epoch 数 (旧版 /num_local_epoch + L2≤1.0 裁剪会把有效
        #     学习率压低约两个数量级, 是收敛变慢的主因之一);
        #   - max_grad_norm (默认 100) 仅作数值安全阀, 正常训练远低于该值.
        # 更新方程: θ_i(k+1) = θ_i(k) + aggr_i - g_i(k)·v_i(k)
        gradient_state = None
        if return_gradient and self._dspodfl_enabled:
            gradient_state = {}
            post_train_state = self._model.state_dict()
            total_norm_sq = 0.0
            for key in self._pre_train_state.keys():
                grad = (self._pre_train_state[key].float().to(self._device) -
                        post_train_state[key].float().to(self._device))
                total_norm_sq += float(torch.sum(grad * grad))
                gradient_state[key] = grad.cpu()
            self._last_grad_norm = total_norm_sq ** 0.5
            # 数值安全阀: 仅在漂移整体范数异常 (数值爆炸) 时按比例缩放
            if self._last_grad_norm > self._dspodfl_max_grad_norm:
                scale = self._dspodfl_max_grad_norm / (self._last_grad_norm + 1e-12)
                self.logger.warning(
                    f"[DSpodFL] 整 epoch 漂移范数 {self._last_grad_norm:.4f} 超过安全阈值 "
                    f"{self._dspodfl_max_grad_norm}, 按比例缩放 scale={scale:.6f}",
                    extra={"tag": "DSpodFL更新"},
                )
                for key in gradient_state:
                    gradient_state[key] = gradient_state[key] * scale
                self._last_grad_norm = self._dspodfl_max_grad_norm

        # 训练完成后将模型移回 CPU, 释放 GPU 显存
        self._model.cpu()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        self.logger.info(
            f"完成第{self._communication_round}轮训练 | avg_loss={avg:.4f} | "
            f"E={local_epochs} | grad_norm={self._last_grad_norm:.4f}",
            extra={"tag": "本地训练"},
        )

        if return_gradient:
            return avg, gradient_state
        return avg

    def test(self, test_mode: bool = False) -> float:
        if test_mode or self._testset is None:
            return 0.0
        self._model.to(self._device)
        self._model.eval()
        loader = DataLoader(self._testset, batch_size=10000, shuffle=False)
        correct = 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self._device), y.to(self._device)
                out = self._model(x)
                pred = torch.max(out, 1)[1]
                correct += (pred == y).sum().item()
        acc = correct / len(self._testset)
        # 测试完成后将模型移回 CPU, 释放 GPU 显存
        self._model.cpu()
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        return acc

    # ---------- DFedAvg 聚合 ----------
    def dfed_avg(self):
        """DFedAvg 聚合: 邻居模型按样本数加权平均.

        模型从磁盘加载到 GPU, 聚合完成后立即释放并删除磁盘文件.

        聚合权重类型 (由 client.aggregation_weight 配置):
          - "total": 使用客户端训练集总大小 N (默认, 原 DFedAvg)
          - "subset": 使用本轮实际训练的子集样本数 D(t) (需子集构造开启, 否则等价于 total)

        DIMAT (method.name="dimat", 可选): 合并调度门控按本地通信轮判定.
        每一轮都执行普通 DFedAvg 聚合 (传输+聚合模型); 仅"置换匹配合并"在
        合并轮 (每 merge_every 轮, 过 warmup 后) 条件触发 —— 即合并轮用激活
        匹配将邻域模型对齐到锚点排列后再加权平均, 替代该轮的朴素平均
        (见 src/dimat/). 例外: 预训练期 warmup_mode="none" 可纯本地跳过聚合.

        Returns:
            valid_neighbors: 本轮参与聚合的有效邻居 NeighborInfo 列表
        """
        self.logger.info(
            f"开始 DFedAvg | 本轮开始时间={self._start_time:.4f} | "
            f"信箱状态: {self.mailbox.get_storage_summary()}",
            extra={"tag": "DFedAvg"},
        )

        # ===== DIMAT 注入点 A: 合并调度门控 (文档 §3.1) =====
        # 调度单位 = 客户端本地通信轮 (self._communication_round, 与
        # num_local_epoch 解耦; TRAIN_START 时即当前轮索引, TRAIN_FINISH 后才递增).
        # 设计: 每一轮都走下方既有 DFedAvg 朴素聚合 (传输+聚合模型); 仅"置换匹配"
        # 在合并轮条件触发:
        #   warmup 期 (r < warmup_rounds):
        #       warmup_mode="none" 纯本地训练跳过聚合 (论文原始预训练语义);
        #       "aggregate" 走下方既有 DFedAvg 朴素聚合 (不置换);
        #   合并轮 (r>=warmup 且 r%merge_every==0 且未到 finetune 期):
        #       执行置换对齐合并 (注入点 B 触发), 覆盖该轮朴素平均;
        #   其余间隔轮 / 收尾微调期: 继续朴素平均聚合 (不置换).
        self._dimat_merge_now = False
        self._dimat_probe = None
        if self._dimat_enabled:
            from src.dimat import DIMATConfig
            _dcfg = DIMATConfig.from_dict(self._dimat_cfg)
            self._dimat_merge_now = _dcfg.should_merge(
                self._communication_round, self._num_round_total)
            # 非合并轮默认仍执行朴素平均聚合 (传输+聚合模型), 仅"置换匹配"为条件触发;
            #   唯一例外: 预训练期 warmup_mode="none" 可纯本地跳过聚合 (论文原始
            #   预训练语义, 可由用户显式选择). 其余间隔轮/收尾微调期均保持聚合.
            _warmup_none_skip = (
                self._communication_round < _dcfg.warmup_rounds
                and _dcfg.warmup_mode == "none")
            if (not self._dimat_merge_now) and _warmup_none_skip:
                self.logger.info(
                    f"DIMAT 预训练期(warmup_mode=none) 纯本地, 跳过聚合 "
                    f"(local_round={self._communication_round})",
                    extra={"tag": "DIMAT"},
                )
                return []

        valid_neighbors = self.mailbox.get_valid_neighbor_info(self._start_time)
        if len(valid_neighbors) == 0:
            self.logger.info("无有效邻居模型, 仅用本地模型", extra={"tag": "DFedAvg"})
            return valid_neighbors

        # 防御: 过滤模型文件缺失的邻居 (best-effort 恢复后仍有个别模型可能缺失,
        # 视为本轮丢包跳过聚合, 与 Gilbert-Elliott / DSpodFL 偶发丢包语义一致)
        n_before = len(valid_neighbors)
        valid_neighbors = [nb for nb in valid_neighbors
                           if nb.model_path and os.path.exists(nb.model_path)]
        if len(valid_neighbors) != n_before:
            self.logger.warning(
                f"DFedAvg: 跳过 {n_before - len(valid_neighbors)} 个模型文件缺失的邻居 "
                f"(视为丢包, best-effort 降级)", extra={"tag": "DFedAvg"})
        if len(valid_neighbors) == 0:
            self.logger.info("有效邻居模型均缺失, 仅用本地模型", extra={"tag": "DFedAvg"})
            return valid_neighbors

        for nb in valid_neighbors:
            # 显示聚合权重: 子集样本数 (若启用) vs 总样本数
            weight_info = ""
            if self._aggregation_weight == "subset" and nb.subset_num is not None:
                weight_info = f" | 子集样本={nb.subset_num}"
            self.logger.info(
                f"  选用邻居 Client{nb.sender_id:05d} | recv_time={nb.recv_time:.4f} | "
                f"comm_round={nb.comm_round} | data_num={nb.data_num}{weight_info}",
                extra={"tag": "DFedAvg"},
            )

        # 本地模型移到 GPU, 保存 state_dict 引用
        self._model.to(self._device)
        local_state = self._model.state_dict()

        # 根据聚合权重类型选择本地权重
        if self._aggregation_weight == "subset":
            local_weight = self.get_real_trainset_size()  # 本轮实际训练子集大小 D(t)
        else:
            local_weight = self._trainsetSize  # 训练集总大小 N
        data_sizes = [local_weight]
        neighbor_models_on_device = []
        # 持有旧模型引用, 用于聚合后释放
        old_model = self._model
        try:
            for nb in valid_neighbors:
                nb_model_cpu = nb.load_model()  # 从磁盘加载到 CPU
                nb_model_cpu.to(self._device)    # 移到 GPU
                neighbor_models_on_device.append(nb_model_cpu)
                # 根据聚合权重类型选择邻居权重
                if self._aggregation_weight == "subset" and nb.subset_num is not None:
                    nb_weight = nb.subset_num  # 使用子集样本数 D(t)
                else:
                    nb_weight = nb.data_num  # 使用训练集总大小 N
                data_sizes.append(nb_weight)

            # 子集构造: 提取邻居原型供下一轮构造使用
            if self._subset_constructor is not None:
                neighbor_protos = []
                data_sizes_for_proto = [self._trainsetSize]
                for nb in valid_neighbors:
                    if nb.prototypes is not None:
                        neighbor_protos.append(nb.prototypes)
                        data_sizes_for_proto.append(nb.data_num)
                self._cached_neighbor_protos = neighbor_protos
                self._cached_data_sizes = data_sizes_for_proto

            total_samples = sum(data_sizes)

            # BFS 树置换对齐 (若启用): 非父邻居对齐到父节点最新缓存模型
            # (DIMAT 合并轮与其互斥: 二者均为训练中对齐方案, 见实现文档 FAQ Q1)
            dimat_merge_models = None   # DIMAT 合并轮的模型序列 (None=走既有平均)
            dimat_merge_sizes = None
            if self._bfs_aligner is not None and not self._dimat_merge_now:
                parent_id = self._bfs_aligner.get_parent_id(self._client_id)
                if parent_id is not None:
                    for i, nb in enumerate(valid_neighbors):
                        # 父节点本身是锚点, 不对齐
                        if nb.sender_id == parent_id:
                            continue
                        aligned = self._bfs_aligner.align_neighbor(
                            client_id=self._client_id,
                            neighbor_model=neighbor_models_on_device[i],
                            prune_mask=None,
                            mailbox=self.mailbox)
                        if aligned is not None:
                            neighbor_models_on_device[i].cpu()
                            neighbor_models_on_device[i] = aligned.to(self._device)
                            self.logger.info(
                                f"  对齐邻居 Client{nb.sender_id:05d} → 父节点 Client{parent_id:05d}",
                                extra={"tag": "DFedAvg-Align"},
                            )
                        else:
                            self.logger.info(
                                f"  跳过对齐 Client{nb.sender_id:05d} (父节点 Client{parent_id:05d} 无缓存模型)",
                                extra={"tag": "DFedAvg-Align"},
                            )

            # ===== DIMAT 注入点 B: 激活匹配对齐后加权合并 (文档 §5.1) =====
            if self._dimat_enabled and self._dimat_merge_now:
                if self._dimat_merger is None:
                    from src.dimat import DIMATConfig, DimatMerger
                    self._dimat_merger = DimatMerger(
                        DIMATConfig.from_dict(self._dimat_cfg), self._device)
                probe = self._dimat_merger.get_probe(self)
                self._dimat_probe = probe
                anchor_model, aligned_others, anchor_idx = \
                    self._dimat_merger.align_for_merge(
                        local_model=self._model,
                        neighbor_models=neighbor_models_on_device,
                        probe_input=probe,
                        local_round=self._communication_round,
                        i_seed=self._i_seed,
                        logger=self.logger,
                        client_id=self._client_id,
                        neighbor_ids=[int(nb.sender_id) for nb in valid_neighbors],
                        sample_counts={
                            int(self._client_id): int(self._trainsetSize),
                            **{int(nb.sender_id): int(getattr(nb, "data_num", 0))
                               for nb in valid_neighbors},
                        })

                # 重组 (模型, 权重, 是否本地) 序列, 与 data_sizes 对齐:
                #   "local" (anchor_idx=-1): [本地(锚)] + 对齐邻居(原序)
                #   "random" 锚=邻居 k:      [锚邻居k] + 对齐其余邻居(原序)
                #                            + 对齐本地(末位, align_for_merge 契约)
                pairs = []
                if anchor_idx == -1:
                    pairs.append((anchor_model, data_sizes[0], True))
                    for j in range(len(valid_neighbors)):
                        pairs.append((aligned_others[j], data_sizes[j + 1], False))
                else:
                    k = anchor_idx
                    pairs.append((anchor_model, data_sizes[k + 1], False))
                    nb_ids = [j for j in range(len(valid_neighbors)) if j != k]
                    for pos, j in enumerate(nb_ids):
                        pairs.append((aligned_others[pos], data_sizes[j + 1], False))
                    local_pos = len(nb_ids)
                    if local_pos < len(aligned_others):
                        pairs.append((aligned_others[local_pos], data_sizes[0], True))
                # self_in_merge=false: 剔除本地自项 π_ii·x_i (文档 §4.2)
                if not self._dimat_merger.cfg.self_in_merge:
                    pairs = [p for p in pairs if not p[2]]
                dimat_merge_models = [p[0] for p in pairs]
                dimat_merge_sizes = [p[1] for p in pairs]
                local_in = any(p[2] for p in pairs)
                self.logger.info(
                    f"DIMAT 合并 | local_round={self._communication_round} | "
                    f"锚点={'本地' if anchor_idx == -1 else f'邻居{anchor_idx}'} | "
                    f"参与模型={len(dimat_merge_models)} | "
                    f"本地自项={'在列' if local_in else '剔除'}",
                    extra={"tag": "DIMAT"},
                )

            # 加权平均 (DIMAT 合并轮走对齐后序列; 其余轮走既有逻辑, 字节级不变)
            if dimat_merge_models is not None:
                merge_total = float(sum(dimat_merge_sizes))
                agg_state = {}
                for key in local_state.keys():
                    agg = None
                    for m, w in zip(dimat_merge_models, dimat_merge_sizes):
                        val = m.state_dict()[key].float().to(self._device)
                        term = val * w
                        agg = term if agg is None else agg + term
                    agg_state[key] = agg / merge_total
                # 释放对齐副本显存 (本地原模型由下方 old_model 统一释放)
                for m in dimat_merge_models:
                    m.cpu()
                del dimat_merge_models, dimat_merge_sizes
            else:
                agg_state = {}
                for key in local_state.keys():
                    local_val = local_state[key].float().to(self._device)
                    agg = local_val * data_sizes[0]
                    for i, nb in enumerate(valid_neighbors):
                        nb_val = neighbor_models_on_device[i].state_dict()[key].float().to(self._device)
                        agg = agg + nb_val * data_sizes[i + 1]
                    agg_state[key] = agg / total_samples

            # 释放 local_state (持有旧模型 GPU tensor 引用)
            del local_state

            # 应用到新模型
            agg_model = init_model(self._model_name, self._num_class,
                                   self._image_channel, image_dim=self._image_dim,
                                   pan_cfg=self._pan_cfg)
            agg_model.to(self._device)
            agg_model.load_state_dict(agg_state)

            # ===== DIMAT 注入点 C: BN 运行统计重校准 (文档 §5.1 步骤 6) =====
            # 对齐只置换 Conv/Linear 权重, BN running 统计来自未对齐模型的直接
            # 平均; 用本地探针做若干次无梯度前向重估 (REPAIR 式轻量校准)
            if self._dimat_enabled and self._dimat_merge_now and \
                    self._dimat_merger is not None and self._dimat_probe is not None:
                self._dimat_merger.recalibrate_bn(agg_model, self._dimat_probe)

            # 释放 agg_state (聚合中间结果, 已在 load_state_dict 后无用)
            del agg_state

            # 释放旧模型显存 (先移到 CPU 再删除)
            old_model.cpu()
            del old_model
            # 释放旧优化器 (持有旧模型参数的 momentum buffer 等 GPU 状态)
            if self._optimizer is not None:
                del self._optimizer
            self._optimizer = None

            self._model = agg_model
            # 重建优化器绑定新模型参数
            self._optimizer = torch.optim.SGD(
                self._model.parameters(), lr=self._lr, momentum=self._momentum)
            if self._device.type == "cuda":
                torch.cuda.empty_cache()

        finally:
            # 释放邻居模型: 先移回 CPU, 再清理 GPU 显存
            for m in neighbor_models_on_device:
                m.cpu()
            del neighbor_models_on_device
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            # 删除磁盘上的模型文件
            for nb in valid_neighbors:
                nb.release_model()
            # DIMAT: 释放本轮探针引用 (合并器内缓存按 probe_shuffle 策略保留)
            self._dimat_probe = None

        self.logger.info(
            f"DFedAvg 完成 | 聚合 {len(valid_neighbors)} 个邻居 | 总样本 {total_samples}",
            extra={"tag": "DFedAvg"},
        )
        return valid_neighbors

    # ---------- DGSR：聚合后按激活变化重置敏感神经元 ----------
    def set_dgsr_config(self, cfg: dict, enabled: bool,
                        class_distribution=None, neighbor_ids=None,
                        base_seed: int = 0):
        """按邻居分布偏差确定该客户端的初始重置比例，并扫描可重置神经元。

        偏差越大，初始比例越接近 reset_ratio_max；偏差为 0 则初始比例为 0。
        这里只定"最多重置多少"，不指定重置哪一层 —— 由前向激活变化决定。
        """
        self._dgsr_enabled = bool(enabled)
        self._dgsr_cfg = cfg if enabled else None
        if not enabled:
            self._dgsr_plan = None
            self._dgsr_probe = None
            return

        dc = DGSRConfig.from_dict(cfg)
        self._dgsr_base_seed = int(base_seed)
        self._dgsr_neighbor_ids = [int(j) for j in (neighbor_ids or [])]
        self._dgsr_probe = None

        if class_distribution is None:
            self._dgsr_dk = float(D_REF)  # 无分布信息时取满初始比例
        else:
            dist = np.asarray(class_distribution, dtype=np.float64)
            if dist.ndim != 2 or int(self._client_id) >= dist.shape[0]:
                self._dgsr_dk = float(D_REF)
            else:
                p = dist[int(self._client_id)].copy()
                p_sum = float(p.sum())
                p = p / p_sum if p_sum > 0 else np.ones_like(p) / max(1, p.size)
                neighbor_hists = [dist[j] for j in self._dgsr_neighbor_ids
                                  if 0 <= j < dist.shape[0]]
                if neighbor_hists:
                    p_bar = np.mean(np.stack(neighbor_hists), axis=0)
                    bar_sum = float(p_bar.sum())
                    p_bar = p_bar / bar_sum if bar_sum > 0 else np.ones_like(p_bar) / max(1, p_bar.size)
                    self._dgsr_dk = float(0.5 * np.abs(p - p_bar).sum())
                else:
                    self._dgsr_dk = float(D_REF)

        self._dgsr_initial_ratio = dc.initial_ratio(self._dgsr_dk)
        self._dgsr_plan = build_reset_plan(self._model)
        self.logger.info(
            f"DGSR 已启用 | 邻居={self._dgsr_neighbor_ids} | "
            f"分布偏差={self._dgsr_dk:.4f} | "
            f"初始重置比例={self._dgsr_initial_ratio:.4f} "
            f"(上限={dc.reset_ratio_max}) | 设置: {dc.describe()}",
            extra={"tag": "DGSR设置"},
        )

    def dgsr_aggregate(self):
        """先做 DFedAvg 聚合，再按本地一批前向的激活变化重置敏感神经元。

        不动事件队列、训练时间估算、通信轮次、陈旧度与消息格式。
        """
        if not self._dgsr_enabled or self._dgsr_cfg is None or self._dgsr_plan is None:
            return self.dfed_avg()

        dc = DGSRConfig.from_dict(self._dgsr_cfg)
        plan = self._dgsr_plan
        round_idx = int(self._communication_round)
        decay = dc.decay_factor(round_idx)  # 前期快、后期慢
        budget_ratio = self._dgsr_initial_ratio * decay
        budget_params = budget_ratio * float(plan.total_params)

        pre_state = {k: v.detach().clone() for k, v in self._model.state_dict().items()}
        valid_neighbors = self.dfed_avg()
        if not valid_neighbors:
            self.logger.info(
                f"DGSR | 轮次={round_idx} | 无有效邻居，本轮未聚合，跳过 | "
                f"预算比例={budget_ratio:.4f} | 种子轮次={round_idx}",
                extra={"tag": "DGSR"},
            )
            del pre_state
            return valid_neighbors

        pre_model = None
        try:
            pre_model = init_model(
                self._model_name, self._num_class, self._image_channel,
                image_dim=self._image_dim, pan_cfg=self._pan_cfg)
            pre_model.to(self._device)
            pre_model.load_state_dict(pre_state)

            # 取本地一批样本做一次前向，比较聚合前后各神经元的激活变化
            x, _ = build_probe(self, dc, self._num_class)
            changes = activation_changes(
                pre_model, self._model, x, plan, dc, self._device)
            sensitive = sensitive_units(changes, dc.sensitive_threshold)

            # 按变化从大到小重置，总量不超过本轮预算（实际用量常低于预算）
            unit_by_key = {(u.layer_idx, u.unit_idx): u for u in plan.all_units()}
            selected: List = []
            used_params = 0.0
            for key, _change in sensitive:
                unit = unit_by_key.get(key)
                if unit is None or used_params + unit.in_cost > budget_params:
                    continue
                seed = derive_seed(
                    self._dgsr_base_seed, round_idx, unit.layer_idx, unit.unit_idx)
                reset_unit(self._model, unit, seed)
                selected.append(unit)
                used_params += unit.in_cost

            if self._optimizer is not None:
                self._optimizer.state.clear()

            # 逐层日志：每层多少神经元、其中敏感多少、本轮重置多少
            sensitive_by_layer: Dict[int, int] = {}
            for key, _ in sensitive:
                sensitive_by_layer[key[0]] = sensitive_by_layer.get(key[0], 0) + 1
            reset_by_layer = count_by_layer(selected)
            for layer in plan.layers:
                self.logger.info(
                    f"DGSR 逐层 | 轮次={round_idx} | 层={layer.layer_name} | "
                    f"神经元数={layer.n_units} | 敏感={sensitive_by_layer.get(layer.layer_idx, 0)} | "
                    f"本轮重置={reset_by_layer.get(layer.layer_idx, 0)} | "
                    f"单个入边参数={layer.units[0].in_cost}",
                    extra={"tag": "DGSR"},
                )
            used_ratio = used_params / float(plan.total_params) if plan.total_params > 0 else 0.0
            used_of_budget = used_params / budget_params if budget_params > 0 else 0.0
            self.logger.info(
                f"DGSR | 轮次={round_idx} | R_Sub={dc.r_sub} | "
                f"初始比例={self._dgsr_initial_ratio:.4f}(上限={dc.reset_ratio_max}) | "
                f"衰减系数={decay:.4f}(t={round_idx}/{dc.r_sub}, 指数={dc.decay_power}) | "
                f"本轮预算比例={budget_ratio:.6f}({budget_params:.0f}参数) | "
                f"敏感神经元={len(sensitive)} 实际重置={len(selected)} | "
                f"实际比例={used_ratio:.6f}({used_params:.0f}参数, 占预算={used_of_budget:.3f}) | "
                f"种子轮次={round_idx}",
                extra={"tag": "DGSR"},
            )
        finally:
            if pre_model is not None:
                pre_model.cpu()
                del pre_model
            del pre_state
            if self._device.type == "cuda":
                torch.cuda.empty_cache()

        return valid_neighbors

    def update_communication_round(self):
        self._communication_round += 1
        self._round_time.append(self._start_time)

    def mark_round_sent(self, round_num: int):
        """标记某轮已发送, 防止重复广播."""
        self._sent_rounds.add(round_num)

    def has_sent_round(self, round_num: int) -> bool:
        """检查某轮是否已发送过."""
        return round_num in self._sent_rounds

    def add_bytes_sent(self, num_bytes: int):
        """累计发送字节数."""
        self._total_bytes_sent += num_bytes

    # ---------- 断点状态序列化 ----------
    def get_state(self, mailbox_snapshot_dir: Optional[str] = None) -> dict:
        """序列化客户端全量训练状态 (断点保存用).

        Args:
            mailbox_snapshot_dir: 若提供, 将信箱被引用的邻居模型 .pt 物化到该目录,
                并把元数据中的 model_path 改写为代内路径 (断点自包含, 见 Mailbox).
        """
        dspodfl_state = None
        if self._dspodfl_enabled:
            dspodfl_state = {
                "sporadic_rng": self._sporadic_rng.bit_generator.state,
                "v_i_k": self._v_i_k,
                "v_ij_k": dict(self._v_ij_k),
                "dspodfl_aggr": (self._dspodfl_aggr if self._dspodfl_aggr is not None
                                 else None),
                "dspodfl_lr": self._dspodfl_lr,
                "d_i": self._dspodfl_d_i,
                "b_ij": dict(self._dspodfl_b_ij),
                "local_epochs_k": self._local_epochs_k,
                "last_grad_norm": self._last_grad_norm,
                "nan_detected": self._dspodfl_nan_detected,
                "prob_sgd_i": getattr(self, "_prob_sgd_i", None),
                "neighbor_degrees": {int(k): int(v)
                                     for k, v in self._neighbor_degrees.items()},
                "degree_i": self._degree_i,
            }
        return {
            "client_id": self._client_id,
            "model_name": self._model_name,
            "model": {k: v.cpu() for k, v in self._model.state_dict().items()},
            "optimizer": (self._optimizer.state_dict()
                          if self._optimizer is not None else None),
            "communication_round": self._communication_round,
            "start_time": self._start_time,
            "sent_rounds": sorted(self._sent_rounds),
            "round_loss": list(self._round_loss),
            "round_time": list(self._round_time),
            "total_bytes_sent": self._total_bytes_sent,
            "trainsetSize": self._trainsetSize,
            "compute_level": self._compute_level,
            "transport_level": self._transport_level,
            "device_frequency": self._device_frequency,
            "heterogeneity_factor": self._heterogeneity_factor,
            "svd_enabled": self._svd_enabled,
            "svd_cfg": self._svd_cfg,
            "last_svd_time": self._last_svd_time,
            "last_svd_factor_bytes": getattr(self, "_last_svd_factor_bytes", 0),
            "local_train_rounds": self._local_train_rounds,
            "cached_neighbor_protos": [p.cpu() for p in self._cached_neighbor_protos],
            "cached_data_sizes": list(self._cached_data_sizes),
            "prunegrow": ({
                "level": int(self._prunegrow_level),
                "level_since_round": int(self._prunegrow_level_since_round),
                "t_level": int(self._prunegrow_t_level),
                "ema": list(self._prunegrow_ema),
                "flat_windows": int(self._prunegrow_flat_windows),
                "preseed": [
                    {**{k: v for k, v in e.items() if k != "tensors"},
                     "tensors": [[kr[0], kr[1], t.cpu()]
                                 for kr, t in e["tensors"].items()]}
                    for e in self._prunegrow_preseed],
                "prov": [[int(i), int(g), p]
                         for (i, g), p in self._prunegrow_prov.items()],
                "ramp": [dict(item) for item in self._prunegrow_ramp],
            } if self._prunegrow_enabled else None),
            "dgsr": ({
                "initial_ratio": float(self._dgsr_initial_ratio),
                "dk": float(self._dgsr_dk),
            } if self._dgsr_enabled else None),
            "dspodfl": dspodfl_state,
            "mailbox": (self.mailbox.get_state(
                path_map=self.mailbox.snapshot_into(mailbox_snapshot_dir))
                if mailbox_snapshot_dir is not None
                else self.mailbox.get_state()),
        }

    def load_state(self, state: dict, mailbox_dir: Optional[str] = None,
                   logger=None):
        """从 get_state() 字典恢复客户端状态 (断点恢复用).

        恢复顺序: 先加载模型参数, 再重建/复用优化器并加载其状态
        (保证优化器动量缓冲区与模型参数正确绑定).

        Args:
            state: get_state() 产生的字典
            mailbox_dir: 快照代际的 mailbox 目录 (best-effort 校验/重链用)
            logger: 可选日志器, 用于信箱缺失降级告警
        """
        # --- 模型参数 ---
        model_state = {k: v.cpu() for k, v in state["model"].items()}
        self._model.load_state_dict(model_state)

        # --- 优化器 (SGD 动量等) ---
        if state.get("optimizer") is not None:
            if self._optimizer is None:
                self._optimizer = torch.optim.SGD(
                    self._model.parameters(), lr=self._lr, momentum=self._momentum)
            self._optimizer.load_state_dict(state["optimizer"])
        else:
            self._optimizer = None

        # --- 轮次/step 进度 ---
        self._communication_round = int(state["communication_round"])
        self._start_time = float(state["start_time"])
        self._sent_rounds = set(int(r) for r in state["sent_rounds"])
        self._round_loss = list(state["round_loss"])
        self._round_time = list(state["round_time"])
        self._total_bytes_sent = int(state["total_bytes_sent"])
        self._trainsetSize = int(state["trainsetSize"])

        # --- 设备异构状态 ---
        self._compute_level = state["compute_level"]
        self._transport_level = state["transport_level"]
        self._device_frequency = float(state["device_frequency"])
        self._heterogeneity_factor = float(state["heterogeneity_factor"])
        self._svd_enabled = bool(state.get("svd_enabled", self._svd_enabled))
        self._svd_cfg = state.get("svd_cfg", self._svd_cfg)
        self._last_svd_time = float(state.get("last_svd_time", 0.0))
        self._last_svd_factor_bytes = int(state.get("last_svd_factor_bytes", 0))

        # --- 子集日程与邻居原型缓存 ---
        self._local_train_rounds = int(state.get("local_train_rounds", 0))
        self._cached_neighbor_protos = list(state.get("cached_neighbor_protos", []))
        self._cached_data_sizes = list(state.get("cached_data_sizes", []))

        # --- PruneGrow 状态（等级/平台判定/预播种/入场增益）---
        pg = state.get("prunegrow")
        if pg is not None and self._prunegrow_enabled and self._prunegrow_ladder is not None:
            self._prunegrow_level = int(pg["level"])
            self._prunegrow_level_since_round = int(pg.get("level_since_round", 0))
            self._prunegrow_t_level = int(pg.get("t_level", 0))
            self._prunegrow_ema = [float(x) for x in pg.get("ema", [])]
            self._prunegrow_flat_windows = int(pg.get("flat_windows", 0))
            self._prunegrow_preseed = []
            for e in pg.get("preseed", []):
                entry = {k: v for k, v in e.items() if k != "tensors"}
                entry["tensors"] = {(str(k), str(r)): t.cpu()
                                    for k, r, t in e.get("tensors", [])}
                self._prunegrow_preseed.append(entry)
            self._prunegrow_prov = {(int(i), int(g)): str(p)
                                    for i, g, p in pg.get("prov", [])}
            self._prunegrow_ramp = [dict(x) for x in pg.get("ramp", [])]
            self._prunegrow_refresh_mask()

        # --- DGSR: 初始比例与分布偏差（探针/神经元清单确定性重建, 无需序列化）---
        dg = state.get("dgsr")
        if dg is not None and self._dgsr_enabled:
            self._dgsr_initial_ratio = float(
                dg.get("initial_ratio", self._dgsr_initial_ratio))
            self._dgsr_dk = float(dg.get("dk", self._dgsr_dk))

        # --- DSpodFL 偶发性采样流与激活状态 ---
        ds = state.get("dspodfl")
        if ds is not None and self._dspodfl_enabled:
            self._sporadic_rng = np.random.default_rng()
            self._sporadic_rng.bit_generator.state = ds["sporadic_rng"]
            self._v_i_k = int(ds["v_i_k"])
            self._v_ij_k = {int(k): int(v) for k, v in ds["v_ij_k"].items()}
            self._dspodfl_aggr = ds.get("dspodfl_aggr")
            self._dspodfl_lr = float(ds["dspodfl_lr"])
            self._dspodfl_d_i = ds.get("d_i")
            self._dspodfl_b_ij = {int(k): float(v) for k, v in ds.get("b_ij", {}).items()}
            self._local_epochs_k = int(ds["local_epochs_k"])
            self._last_grad_norm = float(ds["last_grad_norm"])
            self._dspodfl_nan_detected = bool(ds["nan_detected"])
            if ds.get("prob_sgd_i") is not None:
                self._prob_sgd_i = float(ds["prob_sgd_i"])
            self._neighbor_degrees = {int(k): int(v)
                                      for k, v in ds.get("neighbor_degrees", {}).items()}
            self._degree_i = int(ds.get("degree_i", 0))

        # --- 信箱 (邻居模型磁盘缓存) ---
        self.mailbox.load_state(state["mailbox"], mailbox_dir=mailbox_dir,
                                logger=logger)
