# src/carry.py
"""事件驱动异步 DFL 仿真器（迁移自 Energy_DFL Carry + 新增 P2P 通信失效）.

事件类型与优先级（同时间下数值小先处理）:
  TRAIN_FINISH(0) > MODEL_ARRIVE(1) > TRAIN_START(2) > RECORD(3)
P2P 通信: 每个客户端向所有邻居广播模型, Gilbert-Elliott 决定每条链路是否丢包.
"""

import heapq
import os
import random
import copy
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional

# cuBLAS 确定性工作区 (须在 CUDA 上下文创建前设置; setdefault 允许用户覆盖).
# 与 torch.use_deterministic_algorithms 配合, 保证同 seed 训练逐比特可复现.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from src.client import AsyncDFLClient
from src.communication import NeighborInfo
from src.config_loader import resolve_method
from src.checkpoint import CheckpointManager, CheckpointIncompatibleError
from src.data_loader import load_data, load_cifar10, dirichlet_partition, visualize_distribution, save_distribution_excel
from src.link_quality import LinkQualityModel, GE_TRANSITION_PROB, DROP_PROB
from src.logger import setup_carry_logger, setup_record_logger, setup_client_logger
from src.models import init_model
from src.record import Recorder
from src.set_connect_matrix import ConnectivityMatrix
from src.time_estimator import get_model_size_bytes
from src.utils import Set_ClientName, Get_ClientID, assign_dataset
from src.barrier_evaluator import (BarrierRecorder, validate_barrier_config,
                                   BARRIER_VIS_INTERVAL, BARRIER_VIS_ENABLED)
from src.channel_alignment import (ChannelAlignRecorder, CHANNEL_ALIGN_INTERVAL,
                                   CHANNEL_ALIGN_DEADLINE)


class EventType(Enum):
    TRAIN_START = 2
    MODEL_ARRIVE = 1
    TRAIN_FINISH = 0
    RECORD = 3


@dataclass(order=True)
class Event:
    time: float
    priority: int
    seq: int
    etype: Any = field(compare=False)
    client_id: int = field(compare=False, default=0)
    src: int = field(compare=False, default=-1)
    dst: int = field(compare=False, default=-1)
    payload: Any = field(compare=False, default=None)


class AsyncDFLSimulator:
    """异步 DFL 事件驱动仿真器."""

    def __init__(self, config: dict, result_dir: str, resume: bool = False):
        self.config = config
        self.result_dir = result_dir
        os.makedirs(result_dir, exist_ok=True)
        # 是否为断点恢复运行 (恢复后跳过 T=0 初始采集, 见 run())
        self._resumed = False

        # 方法层选择 (none/pan/subset): 互斥校验 + PAN 自动导入与自动模型绑定
        # 幂等, 必须在所有下游读取 config["system"]["model"] 之前完成
        self._method = resolve_method(self.config)

        sys_cfg = config["system"]
        cli_cfg = config["client"]
        exp_cfg = config.get("experiment", {})
        self.seed = sys_cfg.get("i_seed", 42)
        self.n = sys_cfg["num_client"]
        self.num_round = sys_cfg.get("num_round", 100)
        # 截止期限 (真实程序运行时间, 秒): 超过则强制停止; 0=不限
        self.deadline_seconds = float(sys_cfg.get("deadline_hours", 0)) * 3600
        # 仿真时间上限 (虚拟秒): 事件时间超过则停止; 0=不限 (由 num_round 主导)
        self.sim_time_limit = float(sys_cfg.get("sim_time_limit", 0) or 0)
        self.record_train_finish_interval = int(sys_cfg.get("record_train_finish_interval", 1))
        self.test_mode = exp_cfg.get("test_mode", False)
        # 日志输出开关 (默认开启):
        #   client_log     : 控制每客户端独立日志 (ClientLog/); 关闭时不写该目录文件.
        #   event_queue_log: 控制主执行日志文件 logs/CarryLog.log 是否落盘 (事件执行/
        #                    队列快照等全部执行日志均写入此文件); 关闭时仅输出到控制台、
        #                    不创建/写入 CarryLog.log, 以减少任务过程中的磁盘 IO、提升
        #                    执行速度. 测试/指标日志 RecordLog (记录准确率变化) 不受此
        #                    开关控制, 始终输出.
        log_cfg = config.get("logging", {})
        self.verbose_client_log = bool(log_cfg.get("client_log", True))
        self.verbose_event_log = bool(log_cfg.get("event_queue_log", True))
        device_str = sys_cfg.get("device", "cpu")
        self.device = torch.device(device_str)

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        random.seed(self.seed)

        # cuDNN/cuBLAS 确定性: 默认开启 (实验配置 experiment.deterministic,
        # 默认 true). 否则 cuDNN 的原子加约减卷积反向为非确定算法, 同 seed
        # 两次运行的训练轨迹会出现微小浮点差异并逐轮放大 (实测: 划分与仿真
        # 时间一致, 但准确率/损失曲线偏离), 无法满足论文级可复现要求.
        # 代价: 禁用少量非确定性算法, 卷积吞吐可能略降; 追求极限速度可置 false.
        self._deterministic = bool(exp_cfg.get("deterministic", True))
        if self._deterministic and self.device.type == "cuda":
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False   # 禁止自动选择不确定性算法
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass  # 旧版本 torch 无该 API 时静默跳过 (cudnn 设置已覆盖主要来源)
            # LocalResponseNorm (AlexCifarNet 等) 的 CUDA 反向由 avg_pool3d 实现,
            # PyTorch 未为其提供确定性实现, 每次反向都会打印一条 UserWarning.
            # 该算子本身确定性良好, 且此处已用 warn_only=True 容错, 故按消息过滤,
            # 避免任务启动日志被这条与模型无关的噪声告警淹没.
            warnings.filterwarnings(
                "ignore",
                message=r"avg_pool3d_backward_cuda does not have a deterministic implementation",
                category=UserWarning,
            )

        # 数据
        data_dir = sys_cfg.get("data_dir", "../data")
        # 相对路径相对 experiment 目录解析 (兼容服务器绝对路径与本地相对路径)
        if not os.path.isabs(data_dir):
            experiment_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(experiment_dir, data_dir)
        alpha = sys_cfg.get("non_iid_alpha", 0.5)
        # 数据集元信息 (类别数/边长/通道): 驱动数据加载、划分与模型初始化
        dataset_name = sys_cfg.get("dataset", "CIFAR10")
        model_name = sys_cfg.get("model", "AlexCifarNet")
        num_class, image_dim, image_channel = assign_dataset(dataset_name)
        if not self.test_mode:
            trainset, testset = load_data(
                dataset_name, data_dir, download=False,
                preload=sys_cfg.get("preload_data", True))
            self.partition, self.class_distribution = dirichlet_partition(
                trainset, self.n, alpha, seed=self.seed, num_classes=num_class)
            self.testset = testset
            fig_dir = os.path.join(result_dir, "figures")
            visualize_distribution(self.class_distribution, fig_dir, alpha,
                                    dataset_name=dataset_name)
            dist_excel_path = os.path.join(result_dir, "CarryLog",
                                           f"Clients_class_distribution_Dirichlet_{alpha}.xlsx")
            os.makedirs(os.path.dirname(dist_excel_path), exist_ok=True)
            save_distribution_excel(self.class_distribution, dist_excel_path, alpha)
        else:
            self.partition = None
            self.class_distribution = None
            # test_mode 下若开启壁垒评估或对齐, 仍需加载测试集
            analysis_cfg = config.get("analysis", {})
            if (analysis_cfg.get("barrier", False)
                    or analysis_cfg.get("align", False)
                    or analysis_cfg.get("channel_align", False)):
                _, testset = load_data(
                    dataset_name, data_dir, download=False,
                    preload=sys_cfg.get("preload_data", True))
                self.testset = testset
            else:
                self.testset = None

        # 拓扑
        self.cm = ConnectivityMatrix(
            num_clients=self.n,
            topology_type=sys_cfg.get("topology_type", "random"),
            connected_matrix_density=sys_cfg.get("connected_matrix_density", 0.2),
            grid_rows=sys_cfg.get("grid_rows"),
            grid_cols=sys_cfg.get("grid_cols"),
            target_spectral_gap=sys_cfg.get("target_spectral_gap"),
            seed=self.seed,
        )
        self.cm.visualize(os.path.join(result_dir, "connected_matrix.png"))
        self.cm.print_topology()
        np.save(os.path.join(result_dir, "adjacency_matrix.npy"), self.cm.get_adjacency_matrix())

        # 链路质量 (传入模型大小用于计算传输延迟)
        lq_cfg = config.get("link_quality", {})
        tmp_model = init_model(model_name, num_class, image_channel,
                               image_dim=image_dim)
        self._model_size_full = get_model_size_bytes(tmp_model)
        model_size_for_link = self._model_size_full
        # 分配客户端链路等级 (Low/Medium/High), 按 client_level_ratio 比例
        level_ratio = config.get("client_level_ratio",
                                 {"Low": 0.3, "Medium": 0.5, "High": 0.2})
        self._client_levels = self._assign_levels(level_ratio)
        self.link_quality = LinkQualityModel(
            self.cm.get_adjacency_matrix(), lq_cfg, seed=self.seed,
            model_size_bytes=model_size_for_link,
            client_levels=self._client_levels)

        # 日志 (必须在 DSpodFL 初始化之前, 因为 DSpodFL 配置加载需要日志)
        self.carry_logger = setup_carry_logger(
            result_dir, file_enabled=self.verbose_event_log)
        self.record_logger = setup_record_logger(result_dir)

        # 断点管理 (周期性快照写入 <result_dir>/checkpoint/; 恢复在 __init__ 末尾执行)
        ckpt_cfg = config.get("checkpoint", {}) or {}
        ckpt_interval = float(ckpt_cfg.get("interval_seconds", 600) or 0)
        ckpt_enabled = str(ckpt_cfg.get("enabled", True)).strip().lower() not in (
            "false", "0", "no", "off")
        ckpt_keep = int(ckpt_cfg.get("keep_generations", 2) or 2)
        ckpt_async = str(ckpt_cfg.get("async_write", False)).strip().lower() in (
            "1", "true", "yes", "on")
        self.checkpoint = CheckpointManager(
            result_dir, interval_seconds=ckpt_interval,
            enabled=ckpt_enabled, logger=self.carry_logger,
            keep_generations=ckpt_keep, async_write=ckpt_async)

        # 算法选择 (DFedAvg / DFedSAM / DSpodFL / DSGD)
        self._algorithm = config.get("algorithm", "dfedavg").lower()
        self._dspodfl_enabled = (self._algorithm == "dspodfl")
        self._dspodfl_cfg = None
        self._sam_cfg = None

        # DSpodFL 配置 (双偶发性去中心化联邦学习)
        if self._dspodfl_enabled:
            import yaml as _yaml
            dspodfl_cfg_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config", "config_dspodfl.yaml")
            with open(dspodfl_cfg_path, "r", encoding="utf-8") as f:
                self._dspodfl_cfg = _yaml.safe_load(f)
            self.carry_logger.info(
                f"算法: DSpodFL | client_activation={self._dspodfl_cfg.get('client_activation_mode', 'compute_aligned')} | "
                f"d_base={self._dspodfl_cfg.get('d_base', 0.6)} | "
                f"link_mode={self._dspodfl_cfg.get('link_activation_mode', 'link_quality')} | "
                f"lr_schedule={self._dspodfl_cfg.get('lr_schedule', 'constant')} | "
                f"local_epoch_max={self._dspodfl_cfg.get('max_local_epoch', 5)}",
                extra={"tag": "算法选择"},
            )

        # DFedSAM 配置
        if self._algorithm == "dfedsam":
            import yaml as _yaml
            sam_cfg_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config", "config_dfedsam.yaml")
            with open(sam_cfg_path, "r", encoding="utf-8") as f:
                self._sam_cfg = _yaml.safe_load(f)
            # 输出 DFedSAM 配置到结果目录
            sam_out = os.path.join(self.result_dir, "config_dfedsam.yaml")
            import shutil as _shutil
            _shutil.copy2(sam_cfg_path, sam_out)
            self.carry_logger.info(
                f"算法: DFedSAM | rho={self._sam_cfg.get('rho', 0.05)} | "
                f"eta={self._sam_cfg.get('eta', 0.0)} | "
                f"use_asam={self._sam_cfg.get('use_asam', False)} | "
                f"lr_schedule={self._sam_cfg.get('lr_schedule', 'constant')} | "
                f"配置已输出到 {sam_out}",
                extra={"tag": "算法选择"},
            )
        elif self._algorithm == "dsgd":
            # DSGD: 强制 local_epoch=1
            config.setdefault("client", {})["num_local_epoch"] = 1
            self.carry_logger.info(
                "算法: DSGD (local_epoch=1 的 DFedAvg)",
                extra={"tag": "算法选择"},
            )
        else:
            self.carry_logger.info(
                f"算法: {self._algorithm.upper()}",
                extra={"tag": "算法选择"},
            )

        # PAN 位置感知神经元 (可选, 与子集构造互斥)
        # 细节参数由 config/config_pan.yaml 自动导入 (见 resolve_method),
        # 此处只负责输出摘要并把配置随结果导出
        self._pan_enabled = bool(self.config.get("pan", {}).get("enabled", False))
        self._pan_cfg = (self.config.get("pan", {}).get("params")
                         if self._pan_enabled else None)
        if self._pan_enabled and self._pan_cfg is not None:
            from src.pan import PANConfig
            pan_out = os.path.join(self.result_dir, "config_pan.yaml")
            PANConfig.from_dict(self._pan_cfg).save_yaml(pan_out)
            self.carry_logger.info(
                f"方法: PAN (位置感知神经元) | "
                f"模型={self.config['pan'].get('base_model')} → {self.config['pan'].get('model')} | "
                f"pe_way={self._pan_cfg.get('pe_way')} | pe_t={self._pan_cfg.get('pe_t')} | "
                f"pe_op={self._pan_cfg.get('pe_op')} | pe_alpha={self._pan_cfg.get('pe_alpha')} | "
                f"pe_ratio={self._pan_cfg.get('pe_ratio')} | 配置已输出到 {pan_out}",
                extra={"tag": "算法选择"},
            )

        # DIMAT 去中心化迭代合并-训练 (可选, 与 PAN/子集构造互斥)
        # 细节参数由 config/config_dimat.yaml 自动导入 (见 resolve_method),
        # 此处只负责输出摘要并把配置随结果导出
        self._dimat_enabled = bool(self.config.get("dimat", {}).get("enabled", False))
        self._dimat_cfg = (self.config.get("dimat", {}).get("params")
                           if self._dimat_enabled else None)
        if self._dimat_enabled and self._dimat_cfg is not None:
            from src.dimat import DIMATConfig
            dimat_out = os.path.join(self.result_dir, "config_dimat.yaml")
            DIMATConfig.from_dict(self._dimat_cfg).save_yaml(dimat_out)
            self.carry_logger.info(
                f"方法: DIMAT (去中心化迭代合并-训练) | "
                f"宿主算法={self._algorithm} | "
                f"merge_every={self._dimat_cfg.get('merge_every')} | "
                f"warmup={self._dimat_cfg.get('warmup_rounds')}({self._dimat_cfg.get('warmup_mode')}) | "
                f"finetune={self._dimat_cfg.get('finetune_rounds')} | "
                f"align_target={self._dimat_cfg.get('align_target')} | "
                f"probe={self._dimat_cfg.get('probe_size')} | "
                f"bn_recalibrate={self._dimat_cfg.get('bn_recalibrate')} | "
                f"配置已输出到 {dimat_out}",
                extra={"tag": "算法选择"},
            )
            if self.config.get("analysis", {}).get("align", False):
                self.carry_logger.warning(
                    "method.name=\"dimat\" 与 analysis.align (BFS 训练中对齐) 同时开启: "
                    "DIMAT 合并轮将跳过 BFS 对齐 (互斥, 见实现文档 FAQ Q1); "
                    "如需 BFS 后对齐评估请单独运行.",
                    extra={"tag": "算法选择"},
                )

        # TNA-PFN (FedPFN) 训练时神经元对齐 + 固定神经元锚点 (可选, 与 PAN/子集/DIMAT 互斥)
        # 细节参数由 config/config_tna.yaml 自动导入 (见 resolve_method),
        # 此处只负责输出摘要并把配置随结果导出
        self._tna_enabled = bool(self.config.get("tna", {}).get("enabled", False))
        self._tna_cfg = (self.config.get("tna", {}).get("params")
                         if self._tna_enabled else None)
        if self._tna_enabled and self._tna_cfg is not None:
            from src.fedpfn import FedPFNConfig
            tna_out = os.path.join(self.result_dir, "config_tna.yaml")
            FedPFNConfig.from_dict(self._tna_cfg).save_yaml(tna_out)
            self.carry_logger.info(
                f"方法: TNA-PFN (训练时神经元对齐+固定神经元锚点) | "
                f"variant={self._tna_cfg.get('variant')} | "
                f"rho={self._tna_cfg.get('rho')} | "
                f"delta_t={self._tna_cfg.get('delta_t')} | "
                f"anchor={self._tna_cfg.get('anchor')} | "
                f"配置已输出到 {tna_out}",
                extra={"tag": "算法选择"},
            )

        # SVD 30% 截断低秩分解 (与四种 algorithm 均可组合)
        self._svd_enabled = bool(self.config.get("svd", {}).get("enabled", False))
        self._svd_cfg = (self.config.get("svd", {}).get("params")
                         if self._svd_enabled else None)
        if self._svd_enabled and self._svd_cfg is not None:
            from src.svd import SVDConfig
            svd_out = os.path.join(self.result_dir, "config_svd.yaml")
            SVDConfig.from_dict(self._svd_cfg).save_yaml(svd_out)
            self.carry_logger.info(
                f"方法: SVD 30%截断低秩分解 | rank_ratio={self._svd_cfg.get('rank_ratio')} | "
                f"noise_std={self._svd_cfg.get('noise_std')} | "
                f"分解时间按设备异构计入训练后, 通信时间模拟不变 | "
                f"配置已输出到 {svd_out}",
                extra={"tag": "算法选择"},
            )

        # PruneGrow（阶梯扩张 DFL）: 首版仅 dfedavg, 细节参数随结果导出
        self._prunegrow_enabled = bool(
            self.config.get("prunegrow", {}).get("enabled", False))
        self._prunegrow_cfg = (self.config.get("prunegrow", {}).get("params")
                               if self._prunegrow_enabled else None)
        if self._prunegrow_enabled and self._prunegrow_cfg is not None:
            from src.prunegrow import PruneGrowConfig
            pg_out = os.path.join(self.result_dir, "config_prunegrow.yaml")
            PruneGrowConfig.from_dict(self._prunegrow_cfg).save_yaml(pg_out)
            self.carry_logger.info(
                f"方法: PruneGrow 阶梯扩张 DFL | "
                f"alpha=[{self._prunegrow_cfg.get('alpha_min')},"
                f"{self._prunegrow_cfg.get('alpha_max')}] | "
                f"L={self._prunegrow_cfg.get('L')} g={self._prunegrow_cfg.get('g')} | "
                f"宿主算法=dfedavg | 模拟时间不变 | 配置已输出到 {pg_out}",
                extra={"tag": "算法选择"},
            )

        # DGSR（偏差引导的种子化重置）: 仅 dfedavg; 细节参数随结果导出.
        # 诊断/重置只改本地参数与日志, 不触碰事件队列/仿真时间/陈旧度判定.
        self._dgsr_enabled = bool(
            self.config.get("dgsr", {}).get("enabled", False))
        self._dgsr_cfg = (self.config.get("dgsr", {}).get("params")
                          if self._dgsr_enabled else None)
        if self._dgsr_enabled and self._dgsr_cfg is not None:
            from src.dgsr import DGSRConfig
            dg_out = os.path.join(self.result_dir, "config_dgsr.yaml")
            DGSRConfig.from_dict(self._dgsr_cfg).save_yaml(dg_out)
            self.carry_logger.info(
                f"方法: DGSR 聚合后按激活变化重置敏感神经元 | "
                f"R_Sub={self._dgsr_cfg.get('r_sub')}轮 | "
                f"初始比例上限={self._dgsr_cfg.get('reset_ratio_max')} | "
                f"衰减指数={self._dgsr_cfg.get('decay_power')} | "
                f"宿主算法=dfedavg | 模拟时间不变 | 配置已输出到 {dg_out}",
                extra={"tag": "算法选择"},
            )

        # 客户端
        self._init_clients()
        level_dist = {lv: self._client_levels.count(lv) for lv in ["Low", "Medium", "High"]}
        self.carry_logger.info(
            f"链路质量模型 | Gilbert-Elliott 分级客户端 | "
            f"模型大小={self._model_size_full / 1024:.2f}KB | "
            f"传输模型大小={model_size_for_link / 1024:.2f}KB | "
            f"等级分布={level_dist}",
            extra={"tag": "链路质量"},
        )

        # DSpodFL: 环境对齐摘要 (d_i 按算力, b_ij 按 GE 稳态成功率)
        if self._dspodfl_enabled:
            d_values = [c.get_dspodfl_prob_sgd() for c in self.clients]
            b_values = [c.get_dspodfl_prob_aggr(-1) for c in self.clients]
            self.carry_logger.info(
                f"DSpodFL 环境对齐摘要 | d_i: min={min(d_values):.4f} max={max(d_values):.4f} "
                f"mean={sum(d_values)/len(d_values):.4f} | "
                f"b_ij: min={min(b_values):.4f} max={max(b_values):.4f} "
                f"mean={sum(b_values)/len(b_values):.4f} | "
                f"(d_min={min(d_values):.4f} 满足非凸条件 d_min>0; ρ̃ 随 b_ij 增大而减小)",
                extra={"tag": "DSpodFL配置"},
            )

        # 记录器 (传入 client_names 用于 Excel 列命名, 对齐 Energy_DFL)
        client_names = [Set_ClientName(i) for i in range(self.n)]
        self.recorder = Recorder(result_dir, self.n, client_names=client_names)

        # 分析指标记录器 (可选, 根据配置开启)
        analysis_cfg = config.get("analysis", {})
        # 校验壁垒参数: 若 config 存在 barrier_* 字段且与内置常量不一致则抛异常
        validate_barrier_config(analysis_cfg)
        self._barrier_recorder = None
        self._barrier_interval = 0.0
        self._last_barrier_time = -float('inf')
        self._last_vis_time = -float('inf')  # 壁垒可视化上次触发时间
        self._barrier_deadline_logged = False  # 截止时间首次触发日志标志
        if analysis_cfg.get("barrier", False):
            # 壁垒参数全部从 barrier_evaluator.py 内置常量读取
            from src.barrier_evaluator import BARRIER_INTERVAL
            self._barrier_recorder = BarrierRecorder(result_dir, client_names)
            self._barrier_interval = float(BARRIER_INTERVAL)

        # 通道对齐率分析器 (可选, 指定层 + 指定样本; 参数全部在 channel_alignment.py 顶部常量)
        self._channel_align_recorder = None
        self._last_channel_align_time = -float('inf')
        self._channel_align_deadline_logged = False  # 截止时间首次触发日志标志
        if analysis_cfg.get("channel_align", False):
            self._channel_align_recorder = ChannelAlignRecorder(result_dir, client_names)

        # BFS 树置换对齐器 (可选, 固定中心节点 + 逐层激活匹配)
        self._bfs_aligner = None
        if analysis_cfg.get("align", False):
            from src.aligners.bfs_tree import BFSTreeAligner
            from src.aligners.center_selector import select_center

            # 准备训练集大小
            train_sizes = [c._trainsetSize for c in self.clients]
            center = select_center(self.cm.get_adjacency_matrix(), train_sizes)

            # 准备探针输入 (从测试集取 32 样本用于激活提取)
            probe_input = None
            if self.testset is not None:
                from torch.utils.data import DataLoader
                loader = DataLoader(self.testset, batch_size=32, shuffle=False)
                probe_input, _ = next(iter(loader))

            self._bfs_aligner = BFSTreeAligner(
                adj=self.cm.get_adjacency_matrix(),
                center=center,
                train_sizes=train_sizes,
                device=self.device,
                probe_input=probe_input)

            # 注入到所有客户端
            for c in self.clients:
                c.set_bfs_aligner(self._bfs_aligner)

            parent_map = {i: p for i, p in enumerate(self._bfs_aligner.parent) if p is not None}
            self.carry_logger.info(
                f"BFS 树对齐已启用 | 算法=LayerwiseActivation (禁止跨层) | "
                f"中心节点=Client{center:05d} | 父节点映射={parent_map}",
                extra={"tag": "对齐"},
            )

        # 子集构造器 (可选, 动态配比两阶段筛选 + 自适应初始比例)
        # 每个客户端创建独立实例, 确保有各自的 ρ₀ⁱ
        self._subset_constructors: List = []  # 每个客户端独立的构造器
        self._subset_stats_recorder = None
        if config.get("subset_construct", {}).get("enabled", False):
            from src.subset_constructor.config import SubsetConfig
            from src.subset_constructor.constructor import SubsetConstructor

            subset_cfg_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config", "config_subset.yaml")
            subset_cfg = SubsetConfig.from_yaml(subset_cfg_path)

            num_classes = self.clients[0]._num_class if self.clients else 10

            # 输出子集配置到结果目录
            subset_out = os.path.join(self.result_dir, "config_subset.yaml")
            subset_cfg.save_yaml(subset_out)

            # 初始化统计记录器 (所有客户端共享同一个 Excel 文件)
            stats_path = os.path.join(self.result_dir, "subset_stats.xlsx")
            from src.subset_constructor.stats_recorder import SubsetStatsRecorder
            self._subset_stats_recorder = SubsetStatsRecorder(
                out_path=stats_path, num_classes=num_classes, logger=self.carry_logger)

            # 为每个客户端创建独立的 SubsetConstructor 实例
            rho0_summaries = []
            for c in self.clients:
                constructor = SubsetConstructor(
                    config=subset_cfg, num_classes=num_classes,
                    device=self.device, logger=c.logger)  # 使用客户端自己的日志
                # 注入统计记录器
                constructor.set_stats_recorder(
                    self._subset_stats_recorder,
                    client_id=c.get_client_id(),
                    client_name=c.get_client_name(),
                )
                # 注入到客户端
                c.set_subset_constructor(constructor, num_classes)
                self._subset_constructors.append(constructor)

                # 预计算自适应初始比例 ρ₀ⁱ (基于客户端本地数据标签)
                if not self.test_mode and c._trainset is not None:
                    rho0_info = constructor.precompute_adaptive_rho0(c._trainset)
                    if rho0_info is not None:
                        rho0_summaries.append(rho0_info)

            # ===== 总日志: 各客户端初始化 ρ₀ⁱ 说明 =====
            self.carry_logger.info(
                f"子集构造已启用 | T={subset_cfg.T} | "
                f"ρ_min={subset_cfg.rho_min} | ρ_max={subset_cfg.rho_max} | "
                f"entropy_bins={subset_cfg.entropy_bins} | "
                f"K={num_classes} | 配置已输出到 {subset_out}",
                extra={"tag": "子集构造"},
            )
            if rho0_summaries:
                self.carry_logger.info(
                    "=" * 80,
                    extra={"tag": "自适应初始比例"},
                )
                self.carry_logger.info(
                    f"各客户端自适应初始比例 ρ₀ⁱ 汇总 (共 {len(rho0_summaries)} 个客户端):",
                    extra={"tag": "自适应初始比例"},
                )
                self.carry_logger.info(
                    f"  {'客户端':<12} | {'H_norm':>8} | {'非空类':>6} | {'N':>6} | {'ρ₀ⁱ':>8} | {'偏斜度':>8}",
                    extra={"tag": "自适应初始比例"},
                )
                self.carry_logger.info(
                    f"  {'-'*12}-+-{'-'*8}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}",
                    extra={"tag": "自适应初始比例"},
                )
                # 按 rho_0 升序排列 (偏斜严重的在前)
                for info in sorted(rho0_summaries, key=lambda x: x["rho_0"]):
                    skew_label = ("严重偏斜" if info["H_norm"] < 0.3
                                  else "中等偏斜" if info["H_norm"] < 0.7
                                  else "较均匀")
                    self.carry_logger.info(
                        f"  {info['client_name']:<12} | {info['H_norm']:>8.4f} | "
                        f"{info['n_nonempty']:>4}/{num_classes:<2} | {info['n_total']:>6} | "
                        f"{info['rho_0']:>8.4f} | {skew_label:>8}",
                        extra={"tag": "自适应初始比例"},
                    )
                rho0_values = [info["rho_0"] for info in rho0_summaries]
                self.carry_logger.info(
                    f"  {'-'*12}-+-{'-'*8}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}",
                    extra={"tag": "自适应初始比例"},
                )
                self.carry_logger.info(
                    f"  统计: min={min(rho0_values):.4f} | max={max(rho0_values):.4f} | "
                    f"mean={sum(rho0_values)/len(rho0_values):.4f} | "
                    f"方差={sum((x-sum(rho0_values)/len(rho0_values))**2 for x in rho0_values)/len(rho0_values):.6f}",
                    extra={"tag": "自适应初始比例"},
                )
                self.carry_logger.info(
                    "=" * 80,
                    extra={"tag": "自适应初始比例"},
                )

        # DSpodFL: 输出配置到结果目录
        if self._dspodfl_enabled and self._dspodfl_cfg is not None:
            dspodfl_cfg_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config", "config_dspodfl.yaml")
            dspodfl_out = os.path.join(self.result_dir, "config_dspodfl.yaml")
            import shutil as _shutil
            _shutil.copy2(dspodfl_cfg_path, dspodfl_out)
            self.carry_logger.info(f"DSpodFL 配置已输出到 {dspodfl_out}", extra={"tag": "DSpodFL配置"})

        # 事件队列
        self.event_queue: List[Event] = []
        self.seq_counter = 0
        self.event_count = 0
        self.stats = {"TRAIN_START": 0, "TRAIN_FINISH": 0, "MODEL_ARRIVE": 0, "RECORD": 0}
        self._svd_time_samples = []  # (svd_time, train_time) 每轮记录, 供汇总统计
        self._train_finish_count = 0

        # 初始化事件
        self._init_events()

        self.carry_logger.info(
            f"事件驱动异步 DFL 模拟开始 | 客户端数={self.n} | num_round={self.num_round} | "
            f"record_train_finish_interval={self.record_train_finish_interval} | test_mode={self.test_mode}",
            extra={"tag": "总流程"},
        )

        # 断点恢复: 在所有确定性初始化 (拓扑/数据划分/日志/对齐器等) 完成后,
        # 用快照中的可变状态覆盖, 最大限度复用既有初始化逻辑
        if resume:
            if not CheckpointManager.has_checkpoint(result_dir):
                raise FileNotFoundError(
                    f"--resume 已指定, 但输出目录中不存在断点文件: "
                    f"{CheckpointManager.checkpoint_path(result_dir)}\n"
                    f"  请检查 --result-dir 是否指向曾运行并产生断点的输出目录.")
            self.checkpoint.restore(self)

    def _init_clients(self):
        self.clients: List[AsyncDFLClient] = []
        self.client_loggers = []
        cli_cfg = self.config["client"]
        compute_levels = self._assign_levels(
            self.config["system"].get("Compute_LevelRate", {"Low": 0.3, "Medium": 0.4, "High": 0.3}))
        # 传输等级 = 链路等级 (统一使用 client_level_ratio 分配)
        trans_levels = self._client_levels

        for i in range(self.n):
            init_seed = self.seed + i + 1000
            client = AsyncDFLClient(
                client_id=i, model_name=self.config["system"]["model"],
                dataset_name=self.config["system"]["dataset"],
                batch_size=cli_cfg["batch_size"], num_local_epoch=cli_cfg["num_local_epoch"],
                lr=cli_cfg["lr"], momentum=cli_cfg["momentum"],
                device=self.device, config=self.config, result_dir=self.result_dir,
                init_seed=init_seed, verbose=self.verbose_client_log,
            )
            client.set_compute_level(compute_levels[i])
            client.set_transport_level(trans_levels[i])

            # DSpodFL: 注入配置和邻居度数信息
            if self._dspodfl_enabled and self._dspodfl_cfg is not None:
                client.set_dspodfl_config(self._dspodfl_cfg, enabled=True)
                # 计算邻居度数 (用于 Metropolis-Hastings 权重)
                neighbors_i = self.cm.get_neighbors(i)
                degree_i = len(neighbors_i)
                neighbor_degrees = {}
                for j in neighbors_i:
                    neighbor_degrees[j] = len(self.cm.get_neighbors(j))
                client.set_neighbor_degrees(neighbor_degrees, degree_i)
                # 目标一 (环境对齐): link_quality 模式下, 从 GE 链路模型提取每条
                # 链路的稳态成功率, 作为固定 b_ij 注入客户端 (仅初始化期, 事件流零改动)
                link_mode = self._dspodfl_cfg.get("link_activation_mode", "link_quality")
                if link_mode == "link_quality":
                    link_probs = self._compute_dspodfl_link_probs(i)
                    client.set_dspodfl_environment(link_probs=link_probs)
                else:
                    client.set_dspodfl_environment()

            # DFedSAM: 注入 SAM 配置
            if self._algorithm == "dfedsam" and self._sam_cfg is not None:
                client.set_sam_config(self._sam_cfg, enabled=True)

            # PAN: 显式注入配置 (客户端初始化时已按同一份参数为模型注入位置编码,
            # 此处调用不会重建模型, 仅用于补齐校验与日志)
            if self._pan_enabled and self._pan_cfg is not None:
                client.set_pan_config(self._pan_cfg, enabled=True)

            # DIMAT: 显式注入配置 (客户端初始化时已读取同一份参数;
            # 此处调用不重建模型, 仅用于校验与日志, 合并器首次合并时惰性构建)
            if self._dimat_enabled and self._dimat_cfg is not None:
                client.set_dimat_config(self._dimat_cfg, enabled=True)

            # TNA-PFN (FedPFN): 显式注入配置 (客户端初始化时已读取同一份参数;
            # 此处调用不重建模型, 仅用于校验与日志)
            if self._tna_enabled and self._tna_cfg is not None:
                client.set_fedpfn_config(self._tna_cfg, enabled=True)

            # SVD: 显式注入配置 (客户端初始化时已读取同一份参数)
            if self._svd_enabled and self._svd_cfg is not None:
                client.set_svd_config(self._svd_cfg, enabled=True)

            if not self.test_mode:
                name = Set_ClientName(i)
                client.load_trainset(self.partition[name])
                client.load_testset(self.testset)
            else:
                client._trainsetSize = int(np.random.randint(500, 2000))

            # DGSR: 注入方法配置 + 全局标签分布矩阵与拓扑邻居集合, 由客户端
            # 按邻居分布偏差自适应确定初始重置范围 (不改通信字节/仿真时间).
            if self._dgsr_enabled and self._dgsr_cfg is not None:
                client.set_dgsr_config(
                    self._dgsr_cfg, enabled=True,
                    class_distribution=self.class_distribution,
                    neighbor_ids=self.cm.get_neighbors(i),
                    base_seed=self.seed)

            # PruneGrow: 按本客户端真实数据量确定初始等级（test_mode 用模拟量）
            if self._prunegrow_enabled and self._prunegrow_cfg is not None:
                n_k = (client._trainsetSize if self.test_mode
                       else client.get_trainset_size())
                client.set_prunegrow_config(self._prunegrow_cfg, enabled=True,
                                            trainset_size=n_k)

            self.clients.append(client)
            self.client_loggers.append(setup_client_logger(i, self.result_dir))

    def _assign_levels(self, level_rate: dict) -> List[str]:
        levels = list(level_rate.keys())
        weights = list(level_rate.values())
        return random.choices(levels, weights=weights, k=self.n)

    def _compute_dspodfl_link_probs(self, client_id: int) -> dict:
        """计算客户端 client_id 到各邻居的 GE 稳态通信成功率 (目标一: b_ij 环境对齐).

        与 link_quality.py 的 Gilbert-Elliott 模型严格同参:
            b_ij = π_G·(1-ε_g) + (1-π_G)·(1-ε_b),  π_G = r/(p+r)
        其中 (p, r) 取发送方 client_id 所在等级的 GE 转移概率, ε_g/ε_b 为
        Good/Bad 状态丢包率. 该值是链路 (i,j) 单次传输的期望成功概率,
        作为 DSpodFL 的固定链路激活概率 b_ij = E[v̂_ij(k)] 注入客户端,
        使算法层通信频率与实验框架真实链路质量/丢失分布一致.

        Args:
            client_id: 发送方客户端 ID

        Returns:
            {neighbor_id: b_ij}
        """
        eps_g = DROP_PROB.get("good", 0.06)
        eps_b = DROP_PROB.get("bad", 0.32)
        link_probs = {}
        for j in self.cm.get_neighbors(client_id):
            level_i = self._client_levels[client_id]
            p, r = GE_TRANSITION_PROB[level_i]
            pi_good = r / (p + r + 1e-12)
            b_ij = pi_good * (1.0 - eps_g) + (1.0 - pi_good) * (1.0 - eps_b)
            link_probs[j] = float(min(1.0, max(1e-3, b_ij)))
        return link_probs

    def _init_events(self):
        for i in range(self.n):
            self._push_event(Event(
                time=0.0, priority=EventType.TRAIN_START.value, seq=0,
                etype=EventType.TRAIN_START, client_id=i))

    def _push_event(self, event: Event):
        event.seq = self.seq_counter
        self.seq_counter += 1
        heapq.heappush(self.event_queue, event)

    def _run_event_loop(self, max_events: int, progress_log_interval: int,
                        sim_start_wall: float):
        """事件驱动主循环 (由 run() 调用).

        终止语义: 所有客户端都至少完成 num_round 轮才停止.
        快设备完成 num_round 后继续训练 (不空闲等待), 直至最慢设备也达到 num_round.
        截止期限: 真实程序运行时间超过 deadline_hours 时强制停止.
        仿真时间闸门: 事件时间超过 system.sim_time_limit (虚拟秒) 时停止 (0=不限).
        断点保存: 每次事件处理后按墙钟间隔周期性保存 (覆盖旧快照).
        """
        import time as _real_time
        last_progress_round = 0

        while self.event_queue and self.event_count < max_events:
            # 截止期限检查: 真实运行时间超过则强制停止
            if self.deadline_seconds > 0:
                elapsed_wall = _real_time.time() - sim_start_wall
                if elapsed_wall > self.deadline_seconds:
                    self.carry_logger.warning(
                        f"[DEADLINE] 真实运行时间 {elapsed_wall:.0f}s 超过截止期限 "
                        f"{self.deadline_seconds:.0f}s ({self.deadline_seconds/3600:.1f}h), "
                        f"强制停止 | 已完成事件 {self.event_count} | "
                        f"客户端轮次范围 [{min(c.get_communication_round() for c in self.clients)}, "
                        f"{max(c.get_communication_round() for c in self.clients)}]",
                        extra={"tag": "总流程"},
                    )
                    break

            # 仿真时间闸门: 事件时间超过 sim_time_limit 则停止 (0=不限)
            if self.sim_time_limit > 0 and self.event_queue[0].time > self.sim_time_limit:
                self.carry_logger.info(
                    f"[SIM_TIME_LIMIT] 仿真时间 {self.event_queue[0].time:.2f}s 超过上限 "
                    f"{self.sim_time_limit:.2f}s, 停止 | 已完成事件 {self.event_count} | "
                    f"客户端轮次范围 [{min(c.get_communication_round() for c in self.clients)}, "
                    f"{max(c.get_communication_round() for c in self.clients)}]",
                    extra={"tag": "总流程"},
                )
                break

            event = heapq.heappop(self.event_queue)
            self.event_count += 1

            if event.etype == EventType.TRAIN_START:
                self._handle_train_start(event)
            elif event.etype == EventType.TRAIN_FINISH:
                self._handle_train_finish(event)
            elif event.etype == EventType.MODEL_ARRIVE:
                self._handle_model_arrive(event)

            if all(c.get_communication_round() >= self.num_round for c in self.clients):
                break

            # 周期性断点保存 (墙钟固定间隔, 覆盖旧快照控制磁盘占用)
            self.checkpoint.maybe_save(self)

            min_round = min(c.get_communication_round() for c in self.clients)
            if min_round - last_progress_round >= progress_log_interval:
                last_progress_round = min_round
                progress = min_round / self.num_round
                elapsed = _real_time.time() - sim_start_wall
                if progress > 0 and elapsed > 0:
                    eta = elapsed * (1 - progress) / progress
                    rounds = [c.get_communication_round() for c in self.clients]
                    self.carry_logger.info(
                        f"[PROGRESS] 进度 {progress*100:.1f}% | "
                        f"最慢客户端 {min_round}/{self.num_round} | "
                        f"轮次范围 [{min(rounds)}, {max(rounds)}] | "
                        f"事件 {self.event_count} | 仿真时间 {event.time:.2f}s | "
                        f"已运行 {elapsed:.1f}s | 预计剩余 {eta:.1f}s",
                        extra={"tag": "进度"},
                    )

    def run(self) -> dict:
        """运行仿真主循环.

        终止语义: 所有客户端都至少完成 num_round 轮才停止.
        快设备完成 num_round 后继续训练 (不空闲等待), 直至最慢设备也达到 num_round.
        截止期限: 真实程序运行时间超过 deadline_hours 时强制停止.
        仿真时间闸门: 事件时间超过 system.sim_time_limit (虚拟秒) 时停止 (0=不限).
        """
        # T=0 初始采集: 任务开始前记录所有客户端的初始准确率 (随机初始化, 约 1/num_class),
        # 使准确率曲线从初始点开始, 而非第一次训练后采集的值
        # (断点恢复运行时跳过: 初始采集已在断点前完成, 见 __init__ 的 resume 分支)
        if not self._resumed:
            self._do_collect_initial()

        max_events = self.num_round * self.n * 40
        progress_log_interval = max(1, self.num_round // 20)
        import time as _real_time
        sim_start_wall = _real_time.time()

        try:
            self._run_event_loop(max_events, progress_log_interval, sim_start_wall)
        except KeyboardInterrupt:
            # 异常中断: 立即保存断点并保留文件 (不清理), 供 --resume 恢复续跑
            try:
                self.checkpoint.save(self, force=True)
            except Exception as save_err:  # 保存失败不掩盖原始中断
                self.carry_logger.warning(
                    f"中断时保存断点失败: {save_err}", extra={"tag": "断点恢复"})
            self.carry_logger.warning(
                "收到 KeyboardInterrupt, 已保存断点并退出 | "
                "断点文件保留 (训练异常中断不清理), 可使用 "
                f"--result-dir {self.result_dir} --resume 恢复",
                extra={"tag": "断点恢复"})
            raise

        # 仿真结束前做最终采集
        self._do_collect(self._current_time)

        elapsed_total = _real_time.time() - sim_start_wall
        final_rounds = [c.get_communication_round() for c in self.clients]
        deadline_info = ""
        if self.deadline_seconds > 0:
            deadline_info = f" | 截止期限 {self.deadline_seconds/3600:.1f}h"
        self.carry_logger.info(
            f"[PROGRESS] 进度 100.0% | 总事件 {self.event_count} | "
            f"仿真结束时间 {self._current_time:.2f}s | 实际运行 {elapsed_total:.1f}s | "
            f"客户端轮次范围 [{min(final_rounds)}, {max(final_rounds)}] | "
            f"平均轮次 {sum(final_rounds)/len(final_rounds):.1f}{deadline_info}",
            extra={"tag": "进度"},
        )

        # 清理所有客户端信箱缓存 (删除磁盘临时文件)
        for c in self.clients:
            c.mailbox.clear_all()
        self.carry_logger.info("信箱缓存已清理", extra={"tag": "总流程"})

        summary = self._get_summary()
        self.recorder.finalize(summary)
        self.recorder.visualize()

        # 壁垒评估收尾: 最终落盘 + 统一出图
        if self._barrier_recorder is not None:
            self._barrier_recorder.finalize(self.carry_logger)

        # 通道对齐率分析收尾: 最终落盘
        if self._channel_align_recorder is not None:
            self._channel_align_recorder.finalize(self.carry_logger)

        best_acc, best_acc_time = self.recorder.get_best_avg_acc()
        self.carry_logger.info(
            f"仿真结束 | 事件数={self.event_count} | stats={self.stats} | "
            f"历史平均最大准确率={best_acc:.4f} @ T={best_acc_time:.2f}s",
            extra={"tag": "总流程"},
        )

        # 训练正常结束 (含 deadline/sim_time_limit 停止): 清理断点状态文件,
        # 实现缓存式效果 — 仅异常中断时保留 (见 run() 的 KeyboardInterrupt 分支)
        self.checkpoint.cleanup()
        return summary

    # ---------- 断点序列化 ----------
    def _config_fingerprint(self) -> dict:
        """配置校验指纹: 恢复时比对, 防止用不同配置恢复导致静默错配."""
        sys_cfg = self.config["system"]
        return {
            "dataset": sys_cfg.get("dataset"),
            "model": sys_cfg.get("model"),
            "algorithm": str(self.config.get("algorithm", "dfedavg")).lower(),
            "method": self._method,
            "num_client": sys_cfg.get("num_client"),
            "num_round": sys_cfg.get("num_round"),
            "seed": self.seed,
        }

    def _validate_fingerprint(self, saved: dict):
        """校验断点配置指纹与当前配置一致, 不一致则报错退出."""
        if not saved:
            return
        current = self._config_fingerprint()
        diff = {k: (saved.get(k), current.get(k))
                for k in current if saved.get(k) != current.get(k)}
        if diff:
            detail = "; ".join(f"{k}: 断点={v[0]!r} vs 当前={v[1]!r}"
                               for k, v in diff.items())
            raise CheckpointIncompatibleError(
                f"断点配置与当前配置不一致, 拒绝恢复: {detail}\n"
                f"  请使用与断点相同的配置 (数据集/模型/算法/方法/客户端数/轮数/种子), "
                f"或改用一致的结果目录.")

    def get_checkpoint_state(self, inflight_dir: str,
                              mailbox_dir: str) -> dict:
        """序列化仿真器全量状态 (断点保存, 由 CheckpointManager 调用).

        Args:
            inflight_dir: 在途事件内存模型的落盘目录 (本代 checkpoint/inflight/)
            mailbox_dir: 信箱模型物化目录 (本代 checkpoint/mailbox/),
                各客户端信箱被引用的邻居 .pt 会复制/硬链到此, model_path 改写为
                代内路径, 使断点自包含、不依赖易变的 cache/mailbox_<uuid>/.

        Returns:
            可直接 torch.save 的 state dict (见 CHECKPOINT.md 状态清单)
        """
        events = []
        for ev in self.event_queue:
            item = {
                "time": ev.time, "priority": ev.priority, "seq": ev.seq,
                "etype": ev.etype.name, "client_id": ev.client_id,
                "src": ev.src, "dst": ev.dst, "payload": None,
            }
            if ev.etype == EventType.MODEL_ARRIVE and ev.payload is not None:
                info = ev.payload
                payload_state = info.get_state()
                # 在途模型此时还在内存 (尚未入信箱), 以 state_dict 落盘
                if info.model is not None:
                    model_file = os.path.join(inflight_dir, f"payload_{ev.seq}.pt")
                    torch.save(info.model.state_dict(), model_file)
                    payload_state["model_state_file"] = model_file
                item["payload"] = payload_state
            events.append(item)

        return {
            "sim_time": (self.event_queue[0].time if self.event_queue else 0.0),
            "event_count": self.event_count,
            "seq_counter": self.seq_counter,
            "stats": dict(self.stats),
            "train_finish_count": self._train_finish_count,
            "events": events,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            },
            "topology": {
                "adjacency": self.cm.get_adjacency_matrix(),
                "topology_type": self.cm.get_topology_type(),
            },
            "link_quality": self.link_quality.get_state(),
            "client_levels": list(self._client_levels),
            "clients": [c.get_state(mailbox_snapshot_dir=mailbox_dir)
                        for c in self.clients],
            "recorder": self.recorder.get_state(),
            "barrier": {
                "last_barrier_time": self._last_barrier_time,
                "deadline_logged": self._barrier_deadline_logged,
            },
            "config_fingerprint": self._config_fingerprint(),
        }

    def load_checkpoint_state(self, state: dict, inflight_dir: str,
                              mailbox_dir: str = None):
        """从快照恢复仿真器状态 (断点恢复, 由 CheckpointManager 调用).

        假设 __init__ 已完成全部确定性初始化 (拓扑/数据划分/日志/对齐器等),
        此处仅用快照覆盖可变状态, 保证与断点前严格衔接.

        Args:
            state: 快照 state dict
            inflight_dir: 在途事件模型落盘目录 (本代 checkpoint/inflight/)
            mailbox_dir: 信箱模型物化目录 (本代 checkpoint/mailbox/), 用于 best-effort
                校验与重链 (缺失模型视为丢包跳过)
        """
        # 0) 配置一致性校验 (不一致直接报错, 防止静默错配)
        self._validate_fingerprint(state.get("config_fingerprint"))

        # 1) 拓扑校验 (拓扑由 seed 确定性生成, 应与快照一致)
        saved_adj = state["topology"]["adjacency"]
        current_adj = self.cm.get_adjacency_matrix()
        if saved_adj.shape != current_adj.shape or \
                not np.array_equal(saved_adj, current_adj):
            raise CheckpointIncompatibleError(
                "断点中的拓扑邻接矩阵与当前初始化结果不一致 "
                f"({saved_adj.shape} vs {current_adj.shape}), 拒绝恢复.")

        # 3) 链路质量 (GE 状态矩阵 + 随机流)
        self.link_quality.load_state(state["link_quality"])

        # 4) 客户端 (模型/优化器/轮次/信箱/DSpodFL 状态)
        if len(state["clients"]) != len(self.clients):
            raise ValueError(
                f"断点客户端数 {len(state['clients'])} 与当前 {len(self.clients)} 不一致")
        for client, client_state in zip(self.clients, state["clients"]):
            client.load_state(client_state, mailbox_dir=mailbox_dir,
                              logger=self.carry_logger)

        # 5) 记录器内存态 (Excel 文件已落盘, 恢复后续写)
        self.recorder.load_state(state["recorder"])

        # 6) 壁垒评估进度
        barrier = state.get("barrier", {})
        self._last_barrier_time = barrier.get("last_barrier_time", -float('inf'))
        self._barrier_deadline_logged = barrier.get("deadline_logged", False)

        # 7) 事件队列 (含在途 MODEL_ARRIVE 负载)
        num_class, image_dim, image_channel = assign_dataset(
            self.config["system"]["dataset"])
        self.event_queue = []
        for item in state["events"]:
            payload = None
            if item.get("payload") is not None:
                ps = item["payload"]
                info = NeighborInfo.from_state(
                    {k: v for k, v in ps.items() if k != "model_state_file"})
                model_file = ps.get("model_state_file")
                if model_file:
                    if not os.path.isabs(model_file):
                        model_file = os.path.join(
                            inflight_dir, os.path.basename(model_file))
                    if not os.path.exists(model_file):
                        raise FileNotFoundError(
                            f"断点不完整: 在途事件模型文件缺失 ({model_file}). "
                            f"请从更早的完好断点恢复, 或删除该断点重新运行.")
                    model = init_model(
                        self.config["system"]["model"], num_class,
                        image_channel, image_dim=image_dim,
                        pan_cfg=self._pan_cfg)
                    model.load_state_dict(torch.load(
                        model_file, map_location="cpu", weights_only=False))
                    info.model = model
                payload = info
            self.event_queue.append(Event(
                time=item["time"], priority=item["priority"], seq=item["seq"],
                etype=EventType[item["etype"]], client_id=item["client_id"],
                src=item["src"], dst=item["dst"], payload=payload))
        heapq.heapify(self.event_queue)

        # 8) 全局随机流 (保证恢复后随机序列连续).
        #    注意: 必须放在最后 — 上面的在途模型重建 (init_model) 会消耗
        #    torch RNG, 若先恢复随机流再重建模型, 恢复后的随机流将偏离快照.
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])

        # 9) 计数器
        self.seq_counter = state["seq_counter"]
        self.event_count = state["event_count"]
        self.stats = dict(state["stats"])
        self._train_finish_count = state["train_finish_count"]
        self._resumed = True

    @property
    def _current_time(self) -> float:
        return self.event_queue[0].time if self.event_queue else 0.0

    # ---------- 事件处理 ----------
    def _handle_train_start(self, event: Event):
        client = self.clients[event.client_id]
        client.set_local_start_time(event.time)
        self.carry_logger.info(
            f"[TRAIN_START] Client={client.get_client_name()} | Round={client.get_communication_round()} | "
            f"Time={event.time:.4f}",
            extra={"tag": "训练开始"},
        )
        self.client_loggers[event.client_id].info(
            f"[TRAIN_START] Round={client.get_communication_round()} | Time={event.time:.4f}",
            extra={"tag": "训练开始"},
        )
        self.recorder.record_timeline(
            client.get_client_name(), event.time, "TRAIN_START",
            client.get_communication_round(), 0.0, "开始本地训练")

        if self._dspodfl_enabled:
            # DSpodFL: 采样偶发性指示变量 + gossip 聚合
            neighbors = self.cm.get_neighbors(event.client_id)
            client.sample_sporadic_indicators(neighbors)
            client.dspodfl_avg()
        else:
            # DFedAvg 聚合信箱; svd 方法先对因子加权平均再还原权重
            if self._method == "svd":
                client.svd_aggregate()
            elif self._method == "prunegrow":
                client.prunegrow_aggregate()
            elif self._method == "dgsr":
                client.dgsr_aggregate()
            else:
                client.dfed_avg()

        # 训练时间估算
        if self._dspodfl_enabled:
            # DSpodFL: 若 v_i(k)=0 则训练时间为 0, 否则使用 FLOPs 计算实际训练时间
            if client._v_i_k == 0:
                train_time = 0.0
                self.carry_logger.info(
                    f"[DSpodFL] {client.get_client_name()} v_i(k)=0, 训练时间=0.0s (跳过计算)",
                    extra={"tag": "训练时间"},
                )
            else:
                # DSpodFL: 使用与其他算法相同的 FLOPs 时间估算
                # 归一化时间 (1/prob_sgd) 仅用于理论分析, 不用于仿真计时
                train_time = client.simulate_train_time()
                self.carry_logger.info(
                    f"[DSpodFL] {client.get_client_name()} v_i(k)=1, "
                    f"训练时间={train_time:.4f}s (FLOPs 估算, 与其他算法一致)",
                    extra={"tag": "训练时间"},
                )
        else:
            train_time = client.simulate_train_time()

        # SVD 方法: 在训练时间之后追加分解时间估计 (通信时间模拟保持不变).
        # TRAIN_FINISH 事件因此发生在 train_time + svd_time 之后, 采集点自动包含该开销.
        svd_time = client.simulate_svd_time(train_time) if self._method == "svd" else 0.0
        if svd_time > 0:
            client._last_svd_time = svd_time
            self._svd_time_samples.append((svd_time, train_time))
            self.carry_logger.info(
                f"[SVD_TIME] {client.get_client_name()} R{client.get_communication_round()} | "
                f"train={train_time:.6f}s | svd={svd_time:.6f}s | "
                f"svd/train={svd_time/train_time if train_time > 0 else 0:.3f}× | "
                f"level={client._compute_level} | hetero={client._heterogeneity_factor:.4f}",
                extra={"tag": "SVD时间"},
            )
            self.client_loggers[event.client_id].info(
                f"[SVD_TIME] R{client.get_communication_round()} | "
                f"train={train_time:.6f}s | svd={svd_time:.6f}s | "
                f"ratio={svd_time/train_time if train_time > 0 else 0:.3f}×",
                extra={"tag": "SVD时间"},
            )

        # TNA-PFN (FedPFN): 同步当前虚拟时间, 客户端据此取本轮掩码版本
        if getattr(client, "_fedpfn_enabled", False):
            client._current_sim_time = event.time

        if self._dspodfl_enabled:
            # DSpodFL: 训练并返回梯度
            _, gradient_state = client.train(test_mode=self.test_mode, return_gradient=True)
            client._dspodfl_gradient = gradient_state
        else:
            client.train(test_mode=self.test_mode)
        client._last_train_time = train_time
        self._push_event(Event(
            time=event.time + train_time + svd_time, priority=EventType.TRAIN_FINISH.value, seq=0,
            etype=EventType.TRAIN_FINISH, client_id=event.client_id))
        self.stats["TRAIN_START"] += 1

    def _handle_train_finish(self, event: Event):
        client = self.clients[event.client_id]
        cur_round = client.get_communication_round()
        train_time = getattr(client, "_last_train_time", 0.0)
        svd_time = getattr(client, "_last_svd_time", 0.0) if self._method == "svd" else 0.0
        phase_time = train_time + svd_time
        self.carry_logger.info(
            f"[TRAIN_FINISH] Client={client.get_client_name()} | Round={cur_round} | "
            f"Time={event.time:.4f} | train_time={train_time:.4f}s | svd_time={svd_time:.4f}s",
            extra={"tag": "训练完成"},
        )
        self.client_loggers[event.client_id].info(
            f"[TRAIN_FINISH] Round={cur_round} | Time={event.time:.4f} | "
            f"train_time={train_time:.4f}s | svd_time={svd_time:.4f}s",
            extra={"tag": "训练完成"},
        )
        self.recorder.record_timeline(
            client.get_client_name(), event.time, "TRAIN_FINISH",
            cur_round, phase_time,
            f"训练耗时 {train_time:.4f}s + SVD分解 {svd_time:.4f}s")

        # 去重: 同一轮次只广播一次
        if client.has_sent_round(cur_round):
            self.carry_logger.warning(
                f"[DUP_SKIP] {client.get_client_name()} Round={cur_round} 已发送过, 跳过广播",
                extra={"tag": "训练完成"},
            )
            client.update_communication_round()
            self.stats["TRAIN_FINISH"] += 1
            self._train_finish_count += 1
            if self._train_finish_count % self.record_train_finish_interval == 0:
                self._do_collect(event.time)
            self._push_event(Event(
                time=event.time, priority=EventType.TRAIN_START.value, seq=0,
                etype=EventType.TRAIN_START, client_id=event.client_id))
            return

        # DSpodFL: 应用更新方程 θ_i(k+1) = θ_i(k) + aggr_i - α(k)·g_i(k)·v_i(k)
        if self._dspodfl_enabled:
            gradient_state = getattr(client, "_dspodfl_gradient", None)
            client.dspodfl_update(gradient_state=gradient_state)

        # SVD 方法: 训练完成后分解当前权重, 发送 U/S/V 因子 (接收端落盘).
        # 注意: 通信时间模拟仍按完整模型大小计算, 不随因子大小变化.
        svd_factors = client.decompose_to_svd() if self._method == "svd" else None

        # P2P 广播: 向所有邻居广播
        neighbors = self.cm.get_neighbors(event.client_id)
        sent = len(neighbors)
        dropped = 0
        delivered = 0
        total_comm_delay = 0.0

        # 获取模型副本 (接口保留, 当前不剪枝)
        pruned_model, prune_masks, pruned_size = client.get_pruned_model()
        client.add_bytes_sent(pruned_size * sent)  # 累计发送字节数

        # 子集构造: 通信前计算本地原型附带传输 (t>=T 全量训练阶段停止)
        client_prototypes = None
        if client._subset_constructor is not None:
            client._subset_constructor.set_current_time(event.time)
            client_prototypes = client.compute_local_prototype()

        # DSpodFL: 获取链路激活状态 (v̂_ij(k))
        # 当 DSpodFL 启用时, v̂_ij(k) 是唯一的通信门控机制
        # Gilbert-Elliott 仅用于计算传输延迟, 不用于丢包决策
        dspodfl_link_active = {}
        if self._dspodfl_enabled:
            for j in neighbors:
                dspodfl_link_active[j] = client._v_ij_k.get(j, 1)

        for j in neighbors:
            # DSpodFL: 检查链路是否激活 (v̂_ij(k) = 0 则跳过)
            # 这是算法层面的通信门控, 优先级高于物理层丢包
            if self._dspodfl_enabled and dspodfl_link_active.get(j, 1) == 0:
                dropped += 1
                self.carry_logger.info(
                    f"[DSpodFL_DROP] {client.get_client_name()} -> Client{j:05d} | "
                    f"Time={event.time:.4f} | v̂_ij(k)=0 (链路未激活)",
                    extra={"tag": "模型传输"},
                )
                self.recorder.record_timeline(
                    client.get_client_name(), event.time, "COMM_DROP",
                    cur_round, 0.0, f"-> Client{j:05d} v̂_ij(k)=0")
                continue

            # 非 DSpodFL 模式: 使用 Gilbert-Elliott 决定丢包
            if not self._dspodfl_enabled:
                success, delay = self.link_quality.transmit(event.client_id, j)
                if not success:
                    dropped += 1
                    self.carry_logger.info(
                        f"[DROP] {client.get_client_name()} -> Client{j:05d} | Time={event.time:.4f} | 丢包",
                        extra={"tag": "模型传输"},
                    )
                    self.recorder.record_timeline(
                        client.get_client_name(), event.time, "COMM_DROP",
                        cur_round, 0.0, f"-> Client{j:05d} 丢包")
                    continue
            else:
                # DSpodFL 模式: 链路已激活, 计算传输延迟 (使用 GE 模型但强制成功)
                _, delay = self.link_quality.transmit(event.client_id, j)
                # 确保延迟为正
                delay = max(delay, 1e-6)

            delivered += 1
            total_comm_delay += delay
            arrive_time = event.time + delay
            # 每个邻居发送独立的模型副本 + 原型 + 子集样本数
            # 原型在传输前统一移到 CPU, 接收端按需转到本地 device, 保证多设备一致性并释放 GPU 显存
            payload = NeighborInfo(
                sender_id=event.client_id, data_num=client.get_trainset_size(),
                recv_time=arrive_time, comm_round=cur_round,
                model=copy.deepcopy(pruned_model),
                prototypes=(copy.deepcopy(client_prototypes).cpu()
                            if client_prototypes is not None else None),
                subset_num=client.get_real_trainset_size(),
                svd_factors=svd_factors,
                prunegrow_level=client.get_prunegrow_level(),
                prunegrow_level_since_round=client.get_prunegrow_level_since_round(),
            )
            self._push_event(Event(
                time=arrive_time, priority=EventType.MODEL_ARRIVE.value, seq=0,
                etype=EventType.MODEL_ARRIVE, src=event.client_id, dst=j, payload=payload))
            self.carry_logger.info(
                f"[SEND] {client.get_client_name()} -> Client{j:05d} | delay={delay:.4f}s | "
                f"arrival={arrive_time:.4f} | size={pruned_size}B",
                extra={"tag": "模型传输"},
            )
            self.recorder.record_timeline(
                client.get_client_name(), event.time, "COMM_SEND",
                cur_round, delay, f"-> Client{j:05d} 延迟 {delay:.4f}s 大小 {pruned_size}B")
        self.recorder.accumulate_communication(sent, dropped, delivered)
        self.client_loggers[event.client_id].info(
            f"[P2P] sent={sent} dropped={dropped} delivered={delivered} | "
            f"comm_time={total_comm_delay:.4f}s | pruned_size={pruned_size}B",
            extra={"tag": "模型传输"},
        )

        # DSpodFL: 计算归一化传输时间 (用于分析)
        dspodfl_transmission_time = 0.0
        if self._dspodfl_enabled:
            # transmission_time = Σ_{j∈N_i: v̂_ij(k)=1} (1/p̂_ij) / |N_i|
            active_neighbors = sum(1 for v in client._v_ij_k.values() if v == 1)
            degree = len(neighbors)
            if degree > 0:
                # 简化计算: 使用平均链路概率
                avg_prob_aggr = client.get_dspodfl_prob_aggr(-1) if active_neighbors > 0 else 1.0
                if avg_prob_aggr > 0:
                    dspodfl_transmission_time = active_neighbors / (avg_prob_aggr * degree)

        # 记录每轮训练+通信时间
        self.recorder.record_round_time(
            time=event.time, client_id=event.client_id,
            client_name=client.get_client_name(), round_num=cur_round,
            train_time=train_time, comm_time=total_comm_delay,
            dspodfl_transmission_time=dspodfl_transmission_time,
            svd_time=svd_time)

        self.carry_logger.info(
            f"[ROUND_TIME] {client.get_client_name()} R{cur_round} | "
            f"train={train_time:.4f}s | svd={svd_time:.4f}s | "
            f"svd/train={svd_time/train_time if train_time > 0 else 0:.3f}× | "
            f"comm={total_comm_delay:.4f}s | "
            f"total={phase_time + total_comm_delay:.4f}s",
            extra={"tag": "轮次时间"},
        )

        client.update_communication_round()
        client.mark_round_sent(cur_round)  # 标记已发送, 防止重复广播
        self.stats["TRAIN_FINISH"] += 1
        self._train_finish_count += 1

        # 事件驱动采集: 每 N 次 TRAIN_FINISH 采集一次
        if self._train_finish_count % self.record_train_finish_interval == 0:
            self._do_collect(event.time)

        # 调度下一轮训练
        self._push_event(Event(
            time=event.time, priority=EventType.TRAIN_START.value, seq=0,
            etype=EventType.TRAIN_START, client_id=event.client_id))

        # 记录事件队列快照: 展示所有客户端的当前执行顺序和时间
        # (受日志开关 event_queue_log 控制; 关闭时既不计算也不写该快照, 进一步减少开销)
        if self.verbose_event_log:
            self._log_queue_snapshot(event.time, event.client_id)

    def _handle_model_arrive(self, event: Event):
        info: NeighborInfo = event.payload
        # 用实际事件时间覆盖 recv_time, 防止调度时间与实际不一致
        info.recv_time = event.time
        self.clients[event.dst].mailbox.receive(info)
        self.carry_logger.info(
            f"[MODEL_ARRIVE] Client{event.src:05d} -> Client{event.dst:05d} | "
            f"Time={event.time:.4f} | version={info.comm_round}",
            extra={"tag": "模型到达"},
        )
        self.client_loggers[event.dst].info(
            f"[MODEL_ARRIVE] From Client{event.src:05d} | recv_time={event.time:.4f}",
            extra={"tag": "模型到达"},
        )
        self.recorder.record_timeline(
            self.clients[event.dst].get_client_name(), event.time, "MODEL_ARRIVE",
            info.comm_round, 0.0, f"From Client{event.src:05d}")
        self.stats["MODEL_ARRIVE"] += 1

    def _log_queue_snapshot(self, current_time: float, finished_client_id: int):
        """记录事件队列快照: 展示所有客户端的当前执行顺序和时间.

        从事件队列中提取每个客户端最早的事件 (按时间排序), 展示执行顺序.
        格式: [QUEUE] T=60.0 | C0(R3,t=60.0) -> C1(R2,t=70.0) -> C2(R1,t=120.0)
        """
        # 提取每个客户端最早的事件
        client_events = {}  # {client_id: (time, etype, round)}
        for ev in self.event_queue:
            cid = ev.client_id
            if cid not in client_events or ev.time < client_events[cid][0]:
                # 获取客户端当前轮次
                cl_round = self.clients[cid].get_communication_round()
                client_events[cid] = (ev.time, ev.etype.name, cl_round)

        # 按事件时间排序
        sorted_clients = sorted(client_events.items(), key=lambda x: x[1][0])

        # 构建快照字符串
        parts = []
        for cid, (ev_time, etype_name, cl_round) in sorted_clients:
            parts.append(f"C{cid}(R{cl_round},t={ev_time:.1f})")

        finished_round = self.clients[finished_client_id].get_communication_round()
        self.carry_logger.info(
            f"[QUEUE] T={current_time:.1f} | "
            f"完成: C{finished_client_id} R{finished_round} | "
            f"队列({len(sorted_clients)}): {' -> '.join(parts)}",
            extra={"tag": "队列快照"},
        )

    def _do_collect_initial(self):
        """T=0 (任务开始前) 采集一次所有客户端的初始准确率并写入 Excel.

        在事件循环启动前调用: 此时各客户端模型刚完成随机初始化 (尚未训练),
        记录其测试准确率作为准确率曲线的起点 (约 1/num_class).
        仅记录准确率 — 训练未开始, 无损失与通信可记 (见 Recorder.collect_initial_metrics).
        """
        accs = [c.test(test_mode=self.test_mode) for c in self.clients]
        names = [c.get_client_name() for c in self.clients]
        self.recorder.collect_initial_metrics(accs, names)
        self.record_logger.info(
            f"[采集 #{self.recorder.collect_count}] Time=0.00s (初始) | "
            f"mean_acc={float(np.mean(accs)):.4f} | 已写入Excel",
            extra={"tag": "指标收集"},
        )

    def _do_collect(self, t: float):
        losses = []
        accs = []
        names = []
        for c in self.clients:
            ll, _ = c.get_round_loss()
            losses.append(ll[-1] if ll else 0.0)
            acc = c.test(test_mode=self.test_mode) if not self.test_mode else 0.0
            accs.append(acc)
            names.append(c.get_client_name())
        # 通信量统计
        comm_bytes = {c.get_client_name(): c.get_total_bytes_sent() for c in self.clients}
        self.recorder.collect_metrics(t, losses, accs, names, comm_bytes)

        Q = self.link_quality.get_Q()
        states = self.link_quality.get_states()
        interval_sent = self.recorder._interval_sent
        dropped_ratio = (self.recorder._interval_dropped / interval_sent
                         if interval_sent > 0 else 0.0)
        self.recorder.log_link_quality(t, Q, states, dropped_ratio)

        best_acc, best_acc_time = self.recorder.get_best_avg_acc()
        self.record_logger.info(
            f"[采集 #{self.recorder.collect_count}] Time={t:.2f}s | "
            f"mean_loss={float(np.mean(losses)):.4f} | mean_acc={float(np.mean(accs)):.4f} | "
            f"best_avg_acc={best_acc:.4f} @ T={best_acc_time:.2f}s | "
            f"已写入Excel",
            extra={"tag": "指标收集"},
        )

        # 壁垒评估 (按指定间隔采集, 超过截止时间停止)
        if self._barrier_recorder is not None and self.testset is not None:
            from src.barrier_evaluator import BARRIER_DEADLINE
            if t >= BARRIER_DEADLINE:
                if not self._barrier_deadline_logged:
                    self.carry_logger.info(
                        f"壁垒采集截止时间到达 T={t:.2f}s >= {BARRIER_DEADLINE}s, 停止收集",
                        extra={"tag": "壁垒评估"},
                    )
                    self._barrier_deadline_logged = True
            elif t - self._last_barrier_time >= self._barrier_interval:
                self._barrier_recorder.evaluate(
                    self.clients, self.testset, t, logger=self.carry_logger)
                self._last_barrier_time = t
                # 壁垒可视化: 按远大于采集间隔的固定间隔出图
                if (BARRIER_VIS_ENABLED
                        and t - self._last_vis_time >= BARRIER_VIS_INTERVAL):
                    self._barrier_recorder.visualize(self.carry_logger)
                    self._last_vis_time = t

        # 通道对齐率分析 (按指定间隔采集, 超过截止时间停止)
        if (self._channel_align_recorder is not None
                and self.testset is not None):
            if t >= CHANNEL_ALIGN_DEADLINE:
                if not self._channel_align_deadline_logged:
                    self.carry_logger.info(
                        f"通道对齐率采集截止时间到达 T={t:.2f}s >= "
                        f"{CHANNEL_ALIGN_DEADLINE}s, 停止收集",
                        extra={"tag": "通道对齐率"},
                    )
                    self._channel_align_deadline_logged = True
            elif t - self._last_channel_align_time >= CHANNEL_ALIGN_INTERVAL:
                self._channel_align_recorder.evaluate(
                    self.clients, self.testset, t, logger=self.carry_logger)
                self._last_channel_align_time = t

    def _svd_time_stats(self) -> dict:
        """SVD 分解时间估计的汇总统计 (秒, 不含通信时间)."""
        samples = getattr(self, "_svd_time_samples", [])
        if not samples:
            return {"sample_count": 0}
        svd_vals = [s for s, _ in samples]
        ratios = [s / t if t > 0 else 0.0 for s, t in samples]
        return {
            "sample_count": len(samples),
            "svd_mean_s": round(sum(svd_vals) / len(svd_vals), 6),
            "svd_max_s": round(max(svd_vals), 6),
            "svd_train_ratio_mean": round(sum(ratios) / len(ratios), 4),
        }

    def _get_summary(self) -> dict:
        rounds = [c.get_communication_round() for c in self.clients]
        # 通信量汇总 (MB)
        MB_FACTOR = 1024 * 1024
        comm_summary = {}
        for c in self.clients:
            name = c.get_client_name()
            total_sent_mb = c.get_total_bytes_sent() / MB_FACTOR
            # 压缩率: 1 - 实际发送量 / (原始大小 × 发送次数)
            # 发送次数 = 总轮次 × 邻居数
            neighbors = self.cm.get_neighbors(c.get_client_id())
            send_count = c.get_communication_round() * len(neighbors)
            orig_total_mb = (c.get_model_size_original() / MB_FACTOR) * send_count if send_count > 0 else 0
            compression_ratio = (1 - total_sent_mb / orig_total_mb) if orig_total_mb > 0 else 0
            comm_summary[name] = {
                "total_mb_sent": round(total_sent_mb, 4),
                "model_size_original_mb": round(c.get_model_size_original() / MB_FACTOR, 4),
                "send_count": send_count,
                "compression_ratio": round(compression_ratio, 4),
            }
        return {
            "experiment_name": self.config["system"].get("model", "unknown"),
            "num_clients": self.n,
            "num_round_configured": self.num_round,
            "deadline_hours_configured": self.config["system"].get("deadline_hours", 0),
            "seed": self.seed,
            "topology_type": self.config["system"].get("topology_type", "random"),
            "test_mode": self.test_mode,
            "method": self._method,
            "algorithm": self._algorithm,
            "pan_enabled": self._pan_enabled,
            "pan_cfg": self._pan_cfg if self._pan_enabled else None,
            "dimat_enabled": self._dimat_enabled,
            "dimat_cfg": self._dimat_cfg if self._dimat_enabled else None,
            "tna_enabled": self._tna_enabled,
            "tna_cfg": self._tna_cfg if self._tna_enabled else None,
            "sam_cfg": self._sam_cfg if self._algorithm == "dfedsam" else None,
            "dspodfl_enabled": self._dspodfl_enabled,
            "dspodfl_cfg": self._dspodfl_cfg if self._dspodfl_enabled else None,
            "svd_enabled": self._svd_enabled,
            "svd_cfg": self._svd_cfg if self._svd_enabled else None,
            "prunegrow_enabled": self._prunegrow_enabled,
            "prunegrow_cfg": self._prunegrow_cfg if self._prunegrow_enabled else None,
            "svd_time_stats": self._svd_time_stats(),
            "total_events": self.event_count,
            "event_stats": self.stats,
            "comm_stats": self.recorder.comm_stats,
            "collect_count": self.recorder.collect_count,
            "max_round_done": max(rounds),
            "min_round_done": min(rounds),
            "communication_volume": comm_summary,
            "total_comm_mb": round(sum(c.get_total_bytes_sent() for c in self.clients) / MB_FACTOR, 4),
        }