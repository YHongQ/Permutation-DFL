# src/dimat/merger.py
"""DIMAT 合并器: 激活匹配对齐 + 加权合并 (复用 src/aligners).

对齐目标 (align_target) 由 src/aligners/target_selector 统一分发, 匹配
计算量恒为 deg 次对齐 (deg = 有效邻居数):
  · "local":  论文默认, 邻居 (source) → 本地 (target), 本地为锚点.
  · "random": 从 {本地 ∪ 邻居} 随机选一锚点 (i_seed+轮次播种可复现),
              其余模型 (含本地) 全部对齐到锚点 —— 锚点随机轮换,
              避免本地差排列长期垄断导致的局部最优, 不依赖 BFS 拓扑假设.
  · "medoid": 共识中位数 —— 选与各候选对齐代价总和最小的候选作锚点
              (激活空间几何中位数, 仅用无标签探针, 确定性/最代表),
              见 target_selector.MedoidSelector.
  · "bfs":    以 (配置指定或样本最多的) 全局根节点为锚点, 需提供
              client_id / neighbor_ids / sample_counts 上下文, 见
              target_selector.BFSSelector (DFL 主线另以 BFSTreeAligner 实现).

对齐原语为 src/aligners/activation_matcher.py::LayerwiseActivationAligner
(等维匈牙利 / 异维 Sinkhorn, 禁止跨层), DIMAT 零改动复用.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.aligners.activation_matcher import LayerwiseActivationAligner
from src.aligners.target_selector import build_anchor_selector


class DimatMerger:
    """DIMAT 周期性合并原语.

    用法 (client.dfed_avg 内):
        merger = DimatMerger(cfg, device)
        probe = merger.get_probe(client)          # 确定性本地探针 (缓存)
        anchor, aligned_others, anchor_idx = merger.align_for_merge(
            local_model, neighbor_models, probe, local_round, seed, logger)
        # 将 [anchor] + aligned_others 重组为加权平均的模型/权重序列
    """

    def __init__(self, cfg, device: torch.device):
        """
        Args:
            cfg: DIMATConfig 实例
            device: 计算设备
        """
        self.cfg = cfg
        self.device = device
        self._aligner = LayerwiseActivationAligner(
            device=device,
            sinkhorn_iters=cfg.sinkhorn_iters,
            sinkhorn_eps=cfg.sinkhorn_eps)
        self._probe_cache: Optional[torch.Tensor] = None
        self._probe_draw = 0   # 重采模式抽签序号 (probe_shuffle=true 时每次合并递增)

    # ------------------------------------------------------------------
    # 探针
    # ------------------------------------------------------------------
    def get_probe(self, client) -> torch.Tensor:
        """取确定性本地探针 batch.

        从 client._trainset 按 (i_seed, client_id) 播种取 probe_size 个样本,
        默认缓存复用 (probe_shuffle=false), 保证跨轮置换可比、
        且激活提取开销每客户端仅一次 (文档 §4.4).

        test_mode 等无训练集场景退化为按种子生成的随机张量, 保证冒烟可跑通.
        """
        if self._probe_cache is not None and not self.cfg.probe_shuffle:
            return self._probe_cache

        seed = int(getattr(client, "_i_seed", 0) or 0) + int(client._client_id)
        if self.cfg.probe_shuffle:
            # 重采模式: 每次调用递增抽签序号, 使跨轮探针有变化;
            # 仍确定于调用序列 (同次序重跑结果一致)
            seed = seed + self._probe_draw
            self._probe_draw += 1
        n = self.cfg.probe_size
        trainset = getattr(client, "_trainset", None)

        if trainset is not None and len(trainset) > 0:
            g = torch.Generator().manual_seed(seed)
            take = min(n, len(trainset))
            idx = torch.randperm(len(trainset), generator=g)[:take]
            xs = torch.stack([trainset[int(i)][0] for i in idx])
        else:
            # 无训练集 (test_mode): 随机张量占位, 保持确定性
            channels = int(getattr(client, "_image_channel", 3) or 3)
            dim = int(getattr(client, "_image_dim", 32) or 32)
            g = torch.Generator().manual_seed(seed)
            xs = torch.randn(n, channels, dim, dim, generator=g)

        self._probe_cache = xs
        return xs

    # ------------------------------------------------------------------
    # 对齐
    # ------------------------------------------------------------------
    def align_for_merge(self, local_model: nn.Module,
                        neighbor_models: List[nn.Module],
                        probe_input: torch.Tensor,
                        local_round: int, i_seed: int,
                        logger=None,
                        client_id: Optional[int] = None,
                        neighbor_ids: Optional[List[int]] = None,
                        sample_counts: Optional[Dict[int, int]] = None
                        ) -> Tuple[nn.Module, List[nn.Module], int]:
        """确定锚点并将其余模型对齐到锚点排列空间.

        Args:
            local_model: 本地当前模型 (不动)
            neighbor_models: 信箱有效邻居模型列表 (已在 device 上; 被对齐的
                             原副本会被移回 CPU 释放显存, 调用方 finally 仍安全)
            probe_input: 本地探针 batch
            local_round: 本地通信轮 (random 锚点播种用)
            i_seed: 全局随机种子 (random 锚点播种用)
            logger: 客户端 logger (可选)
            client_id: 本客户端 ID (bfs 锚点映射根节点用, 可选)
            neighbor_ids: 与 neighbor_models 平行的邻居客户端 ID 列表 (bfs 用)
            sample_counts: {client_id: 训练集大小} (bfs 缺省根时取样本最多者用)

        Returns:
            anchor_model:   锚点模型 (不改动; 参与后续加权平均)
            aligned_others: 对齐后的其余模型列表; 顺序严格为
                            "邻居 (除锚) 按原序 + 本地 (末位, 仅当锚为邻居时)"
            anchor_idx:     锚点索引 (-1=本地, >=0=邻居下标), 供加权时重组权重

        计算量: 恰好 deg 次逐层 LAP (deg=有效邻居数), 各模式相同 (文档 §1.7).
        """
        n_nb = len(neighbor_models)
        if n_nb == 0:
            # 无邻居: 无对齐可做 (dfed_avg 已在信箱读取处提前返回, 此为防御)
            return local_model, [], -1

        # ---- Step 1: 选锚点 (统一接口分发) ----
        # random 种子语义保持历史一致: rng_state = i_seed*100003 + local_round
        selector = build_anchor_selector(self.cfg, self.device)
        anchor_idx = selector.select(
            local_model, neighbor_models, probe_input,
            rng_state=int(i_seed) * 100003 + int(local_round),
            client_id=client_id, neighbor_ids=neighbor_ids,
            sample_counts=sample_counts, logger=logger)
        anchor_model = (local_model if anchor_idx == -1
                        else neighbor_models[anchor_idx])

        # ---- Step 2: 其余模型对齐到锚点 (deg 次对齐) ----
        aligned_others: List[nn.Module] = []
        if anchor_idx == -1:
            # local 模式: 全部邻居按原序对齐到本地
            candidates = list(enumerate(neighbor_models))
        else:
            # random 模式: 邻居 (除锚) 按原序 + 本地 (末位)
            candidates = ([(i, m) for i, m in enumerate(neighbor_models)
                           if i != anchor_idx]
                          + [(-1, local_model)])

        for idx, model in candidates:
            aligned = self._aligner.align(
                target_model=anchor_model,
                source_model=model,
                prune_mask=None,
                probe_input=probe_input)
            aligned_others.append(aligned.to(self.device))
            # 显存管理 (BFS 同款): 被对齐的邻居原副本立即移回 CPU
            if idx >= 0 and model is not anchor_model:
                model.cpu()
            if logger is not None and self.cfg.log.verbose:
                src_tag = "本地" if idx == -1 else f"邻居{idx}"
                anchor_tag = "本地" if anchor_idx == -1 else f"邻居{anchor_idx}"
                logger.info(
                    f"  DIMAT 对齐 {src_tag} → 锚点{anchor_tag}",
                    extra={"tag": "DIMAT"})

        return anchor_model, aligned_others, anchor_idx

    # ------------------------------------------------------------------
    # BN 统计重校准
    # ------------------------------------------------------------------
    def recalibrate_bn(self, model: nn.Module, probe_input: torch.Tensor):
        """合并后 BN 运行统计重校准 (REPAIR 式, 仅前向, 无梯度).

        对齐只置换 Conv/Linear 的 weight/bias, BN running_mean/var 来自
        未对齐模型的直接平均, 存在轻微统计失配 (文档 §6). 用本地探针做
        若干次 train 模式前向重估统计, 结束后置回 eval (train() 每 batch
        前会重新置 train, 无副作用).
        """
        if not self.cfg.bn_recalibrate:
            return
        has_bn = any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
                     for m in model.modules())
        if not has_bn:
            return
        model.train()   # BN 在 train 模式下更新 running stats
        with torch.no_grad():
            for _ in range(self.cfg.bn_recalib_batches):
                model(probe_input.to(self.device))
        model.eval()
