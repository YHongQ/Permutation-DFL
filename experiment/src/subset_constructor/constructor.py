"""动态配比协调器 (纯通信轮次线性驱动 + 自适应初始比例).

无 Phase/η/δ/t_stable 状态机, 客户端按本地通信轮次 t 决策:
  t = 0      : 全量 trainset 训练 (无原型, 不筛选)
  1 <= t < T  : 动态配比两阶段筛选 + 真实样本训练
  t >= T      : 全量 trainset 训练 (停止筛选/原型传输)

动态配比公式 (基于标准化熵的自适应初始比例):
  ρ₀ⁱ = ρ_min + (ρ_max - ρ_min) · H_normⁱ    # 自适应初始比例
  ρ(t) = ρ₀ⁱ + (1 - ρ₀ⁱ) · t/T               # 从 ρ₀ⁱ 线性增长到 1.0
  D(t) = D_Select(t) = N · ρ(t)               # 总训练量 = 筛选样本数

子集样本筛选策略由 cfg.selection_method 控制:
  "pm"     : Prototype Margin 两阶段筛选 (默认)
  "random" : 随机不放回抽样 (对照基线, 跳过 PM 评分与共识原型计算)
"""

import time as _real_time
from typing import List, Dict, Tuple, Optional
import logging
import torch
import torch.nn as nn
import numpy as np

from .config import SubsetConfig
from .prototype import (compute_local_prototypes_from_dataset,
                         aggregate_consensus_prototypes)
from .pm_filter import (
    compute_pm_scores, two_stage_select, compute_dynamic_ratios, random_select,
)
from .entropy import compute_normalized_entropy


class SubsetConstructor:
    """动态配比协调器 (纯通信轮次线性驱动 + 自适应初始比例)."""

    def __init__(self, config: SubsetConfig, num_classes: int,
                 device: torch.device, logger: Optional[logging.Logger] = None):
        self.cfg = config
        self.K = num_classes
        self.device = device
        self.logger = logger

        # 缓存 (每轮更新)
        self._consensus_proto: Optional[torch.Tensor] = None

        # 客户端自适应初始比例 (首次 construct_subset 时基于熵计算)
        self._adaptive_rho_0: Optional[float] = None
        # 预计算信息 (用于总日志汇总)
        self._rho0_info: Optional[Dict] = None

        # 统计记录器 (由 carry 注入)
        self._recorder = None
        self._recorder_client_id: int = -1
        self._recorder_client_name: str = ""
        self._current_time: float = 0.0

    # ---------- 动态配比计算 ----------
    def is_full_train(self, t: int) -> bool:
        """是否使用全量 trainset 训练 (t=0 或 t>=T)."""
        return self.cfg.is_full_train(t)

    def compute_ratios(self, t: int, n_i: int) -> Dict[str, float]:
        """计算第 t 轮的动态配比 (使用自适应初始比例 ρ₀ⁱ)."""
        rho_0 = self._adaptive_rho_0 if self._adaptive_rho_0 is not None else self.cfg.rho_0
        return compute_dynamic_ratios(t, self.cfg.T, rho_0, n_i)

    def should_transmit_prototype(self, t: int) -> bool:
        """是否需要传输语义原型 (仅 1<=t<T 时传输)."""
        return 0 < t < self.cfg.T

    def set_stats_recorder(self, recorder, client_id: int, client_name: str):
        """设置统计记录器 (由 carry 注入)."""
        self._recorder = recorder
        self._recorder_client_id = client_id
        self._recorder_client_name = client_name

    def set_current_time(self, t: float):
        """设置当前仿真时间 (由 carry 在每轮调用前注入)."""
        self._current_time = t

    # ---------- 自适应初始比例预计算 ----------
    def precompute_adaptive_rho0(self, trainset) -> Dict:
        """基于训练集标签预计算自适应初始比例 ρ₀ⁱ (不需要模型).

        在 carry 初始化阶段调用, 确保每个客户端有独立的 ρ₀ⁱ.
        同时在客户端日志和总日志中记录.

        Args:
            trainset: 客户端本地训练集 (Dataset)

        Returns:
            dict: {client_id, client_name, H_norm, n_nonempty, n_total, rho_0}
        """
        n_i = len(trainset)
        # 提取所有标签
        labels_list = []
        for i in range(n_i):
            try:
                _, y = trainset[i]
                labels_list.append(int(y))
            except Exception:
                continue
        labels = torch.tensor(labels_list, dtype=torch.long)

        H_norm = compute_normalized_entropy(labels, self.K)
        unique_labels = torch.unique(labels)
        n_nonempty = int(unique_labels.numel())

        # 计算自适应 ρ₀ⁱ
        rho_0 = self.cfg.rho_min + (self.cfg.rho_max - self.cfg.rho_min) * H_norm
        # 硬约束: 每个非空类至少1个样本
        if n_i > 0 and n_nonempty > 0:
            min_required = n_nonempty / n_i
            if rho_0 < min_required:
                rho_0 = min_required
        # 截断到 [rho_min, rho_max]
        rho_0 = max(self.cfg.rho_min, min(rho_0, self.cfg.rho_max))

        # 保存到实例
        self._adaptive_rho_0 = rho_0
        self._rho0_info = {
            "client_id": self._recorder_client_id,
            "client_name": self._recorder_client_name,
            "H_norm": float(H_norm),
            "n_nonempty": n_nonempty,
            "n_total": n_i,
            "rho_0": float(rho_0),
            "rho_min": float(self.cfg.rho_min),
            "rho_max": float(self.cfg.rho_max),
        }

        if self.logger and self.cfg.log.verbose:
            self.logger.info(
                f"自适应初始比例预计算 | H_norm={H_norm:.4f} | "
                f"非空类数={n_nonempty}/{self.K} | N={n_i} | "
                f"ρ₀ⁱ={rho_0:.4f} (ρ_min={self.cfg.rho_min}, ρ_max={self.cfg.rho_max})",
                extra={"tag": "自适应初始比例"},
            )

        return self._rho0_info

    def get_rho0_info(self) -> Optional[Dict]:
        """获取预计算的 ρ₀ⁱ 信息 (用于总日志汇总)."""
        return self._rho0_info

    # ---------- 核心构造逻辑 ----------
    def construct_subset(
        self,
        model: nn.Module,
        trainset,
        local_proto: torch.Tensor,
        neighbor_protos: List[torch.Tensor],
        data_sizes: List[int],
        current_round: int,
    ) -> Tuple[torch.Tensor, Dict]:
        """构造本轮训练子集 (仅真实样本筛选).

        根据 cfg.selection_method 切换筛选策略:
          - "pm"     : 提取全量特征 → 聚合共识原型 → PM 评分 → 两阶段筛选
          - "random" : 仅提取标签 (不调用模型 forward) → 随机不放回抽样

        Args:
            model: 本地模型 (selection_method="pm" 时用于特征提取)
            trainset: 本地训练集
            local_proto: 本地原型 (K, d) (selection_method="random" 时可传 None)
            neighbor_protos: 邻居原型列表
            data_sizes: [n_local, n_neighbor1, ...]
            current_round: 客户端本地通信轮次 t

        Returns:
            selected_idx: (n_real,) 筛选真实样本在原始 trainset 中的索引
            stats: 统计字典
        """
        wall_start = _real_time.time()
        n_i = len(trainset)
        method = self.cfg.selection_method

        # ===== 提取全量特征与标签 (PM 模式需要特征; 随机模式仅需标签) =====
        from torch.utils.data import DataLoader
        all_feats, all_labels = [], []
        if method == "pm":
            model.eval()
            model.to(self.device)
            loader = DataLoader(trainset, batch_size=self.cfg.feature.batch_size,
                                shuffle=False, num_workers=0)
            with torch.no_grad():
                for x, y in loader:
                    x = x.to(self.device)
                    _, feats = model.forward_with_features(x)
                    if self.cfg.feature.l2_normalize:
                        feats = torch.nn.functional.normalize(feats, p=2, dim=1)
                    all_feats.append(feats.cpu())
                    all_labels.append(y)
            features = torch.cat(all_feats)
            labels = torch.cat(all_labels).long()
            model.cpu()
        else:
            # 随机选择: 仅遍历数据集收集标签 (不计算特征)
            loader = DataLoader(trainset, batch_size=self.cfg.feature.batch_size,
                                shuffle=False, num_workers=0)
            for _, y in loader:
                all_labels.append(y)
            labels = torch.cat(all_labels).long()
            features = None

        # ===== 自适应初始比例计算 (首次调用时基于标准化熵, 或使用预计算值) =====
        if self._adaptive_rho_0 is None:
            H_norm = compute_normalized_entropy(labels, self.K)
            unique_labels = torch.unique(labels)
            n_nonempty = int(unique_labels.numel())
            rho_0 = self.cfg.rho_min + (self.cfg.rho_max - self.cfg.rho_min) * H_norm
            if n_i > 0 and n_nonempty > 0:
                min_required = n_nonempty / n_i
                if rho_0 < min_required:
                    rho_0 = min_required
            self._adaptive_rho_0 = max(self.cfg.rho_min, min(rho_0, self.cfg.rho_max))
            if self.logger and self.cfg.log.verbose:
                self.logger.info(
                    f"自适应初始比例 | H_norm={H_norm:.4f} | "
                    f"非空类数={n_nonempty} | ρ₀ⁱ={self._adaptive_rho_0:.4f} "
                    f"(ρ_min={self.cfg.rho_min}, ρ_max={self.cfg.rho_max})",
                    extra={"tag": "自适应初始比例"},
                )

        # ===== 动态配比计算 (基于自适应 ρ₀ⁱ) =====
        ratios = self.compute_ratios(current_round, n_i)
        D = ratios["D"]
        D_select = ratios["D_select"]  # = D

        # ===== rho 变化日志 =====
        if self.logger and self.cfg.log.verbose:
            method_label = "[随机选择]" if method == "random" else "[PM 筛选]"
            self.logger.info(
                f"动态配比 | t={current_round}/{self.cfg.T} | "
                f"ρ₀ⁱ={self._adaptive_rho_0:.4f} → ρ(t)={ratios['rho']:.4f} | "
                f"D(t)={D} (N={n_i}) | {method_label}",
                extra={"tag": "动态配比"},
            )

        # ===== 筛选策略分支 =====
        if method == "random":
            # 随机选择: 不计算共识原型与 PM 评分
            self._consensus_proto = None
            select_result = random_select(labels, self.K, D_select)
        else:
            # PM 筛选: 聚合共识原型 → PM 评分 → 两阶段筛选
            self._consensus_proto = aggregate_consensus_prototypes(
                local_proto, neighbor_protos, data_sizes)
            scores = compute_pm_scores(features, labels, self._consensus_proto, self.K)
            select_result = two_stage_select(
                features, labels, scores, self.K, D_select=D_select)

        selected_idx = select_result["selected_idx"]
        filter_stats = select_result["stats"]

        # ===== 汇总统计 (仅真实样本) =====
        stats = {}
        for k in range(self.K):
            stats[k] = {
                "original": filter_stats[k]["original"],
                "selected_real": filter_stats[k]["sel"],
            }
        stats["_ratios"] = ratios

        n_real = int(selected_idx.numel())
        wall_elapsed = _real_time.time() - wall_start
        if self.logger and self.cfg.log.verbose:
            real_dist = {k: stats[k]["selected_real"] for k in range(self.K)}
            method_label = "随机选择" if method == "random" else "PM 筛选"
            self.logger.info(
                f"子集构造完成 | t={current_round} | ρ={ratios['rho']:.4f} | "
                f"D={D} | D_select={D_select} | 方法={method_label} | "
                f"真实样本={n_real} | "
                f"构造耗时={wall_elapsed:.3f}s (不计入仿真时间) | "
                f"筛选分布={real_dist}",
                extra={"tag": "子集构造"},
            )

        # 记录统计到 Excel + 客户端日志比对
        if self._recorder is not None:
            self._recorder.record(
                sheet_name=self._recorder_client_name,
                time=self._current_time,
                comm_round=current_round,
                client_id=self._recorder_client_id,
                ratios=ratios,
                stats=stats,
            )
            if self.logger is not None:
                self._recorder.log_comparison(self.logger, current_round, stats)

        return selected_idx, stats

    @property
    def consensus_proto(self) -> Optional[torch.Tensor]:
        return self._consensus_proto
