"""
事件驱动模拟器 - Carry 模块
=============================
核心设计思路：
  1. 使用优先队列（最小堆）管理所有事件，按事件时间排序
  2. 事件类型（3种）：
     - TRAIN_START:  客户端开始本地训练（聚合信箱中的模型后训练）
     - TRAIN_FINISH: 客户端完成本地训练（发送模型给邻居）
     - MODEL_ARRIVE: 模型到达邻居信箱（在正确到达时刻存入信箱）
  3. 事件优先级（同时间下）：TRAIN_FINISH(0) > MODEL_ARRIVE(1) > TRAIN_START(2)
     确保同时间：先完成所有训练 → 再完成所有模型投递 → 最后才开始新训练
     这样同时间完成的客户端可以先交换模型，再开始下一轮（不会漏掉模型）

时间线示意（假设 transport=0 即瞬时传输）：
  Client 0:  TRAIN_START(t=0) → 训练 → TRAIN_FINISH(t=3.2)
             → MODEL_ARRIVE(Client1, t=3.2) → TRAIN_START(t=3.2)
  Client 1:  TRAIN_START(t=0) → 训练 → TRAIN_FINISH(t=3.2)
             → MODEL_ARRIVE(Client0, t=3.2) → TRAIN_START(t=3.2)
  同时间 t=3.2 处理顺序：
    1. TRAIN_FINISH(0)、TRAIN_FINISH(1)  → 发送模型
    2. MODEL_ARRIVE(0)、MODEL_ARRIVE(1)  → 模型存入信箱
    3. TRAIN_START(0)、TRAIN_START(1)    → 聚合信箱模型（此时双方模型已到达）

时间线示意（transport > 0 有传输延迟）：
  Client 0:  TRAIN_START(t=0) → 训练 → TRAIN_FINISH(t=3.2)
             → MODEL_ARRIVE(Client1, t=3.2+delay) → TRAIN_START(t=3.2)
  Client 1:  TRAIN_START(t=0) → 训练 → TRAIN_FINISH(t=4.1)
             → MODEL_ARRIVE(Client0, t=4.1+delay) → TRAIN_START(t=4.1)
  t=3.2: Client 0 的 TRAIN_START → 信箱为空（Client 1 未完成，模型未到）
  t=3.2+delay: MODEL_ARRIVE → Client 1 信箱收到 Client 0 的模型
  t=4.1: Client 1 的 TRAIN_START → DFedAvg 筛选 RecvTime<=4.1 → 含 Client 0 的模型 ✓
"""

import heapq
import os
import logging
import numpy as np
from enum import Enum
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from main_branch.client import Client
from main_branch.utils import Get_ClientID, Set_ClientName
from main_branch.SetConnectMatrix import ConnectivityMatrix
from main_branch.Record import Record


class EventType(Enum):
    """事件类型枚举"""
    TRAIN_START = "TRAIN_START"      # 客户端开始本地训练（聚合后训练）
    TRAIN_FINISH = "TRAIN_FINISH"    # 客户端完成训练，创建模型发送包
    MODEL_ARRIVE = "MODEL_ARRIVE"    # 模型到达邻居信箱（在正确的到达时刻）


# 事件优先级：同时间下，数值越小越优先处理
# 设计原则：
#   1. TRAIN_FINISH(0) 最先：同时间所有客户端完成训练，创建发送包
#   2. MODEL_ARRIVE(1) 其次：模型到达信箱（在正确的到达时刻）
#   3. TRAIN_START(2)  最后：聚合信箱中的模型，开始新训练
# 这样保证：同时间完成的客户端，模型先存入信箱，再被聚合
_EVENT_PRIORITY = {
    EventType.TRAIN_FINISH: 0,     # 最先：完成训练，准备发送
    EventType.MODEL_ARRIVE: 1,     # 其次：模型到达信箱
    EventType.TRAIN_START: 2,      # 最后：开始新训练
}


@dataclass(order=True)
class Event:
    """
    事件数据类，按 (time, priority, seq) 排序
    - time: 事件发生的模拟时间
    - priority: 同时间下的事件优先级，值越小越优先处理
    - seq: 同优先级下的序列号（FIFO），保证推送顺序
    - event_type: 事件类型
    - client_id: 事件所属客户端ID
    - from_client_id: 发送方客户端ID（仅 MODEL_ARRIVE 使用）
    - payload: 附加数据（如 sendinfo 发送包）
    """
    time: float
    priority: int = field(compare=True)
    event_type: EventType = field(compare=False)
    client_id: int = field(compare=False)
    seq: int = field(compare=True, default=0)        # 序列号：_push_event 自动分配
    from_client_id: int = field(compare=False, default=-1)  # 发送方ID（MODEL_ARRIVE专用）
    payload: Dict[str, Any] = field(compare=False, default_factory=dict)


class Carry:
    """
    事件驱动异步DFL模拟器

    负责管理整个异步去中心化联邦学习的执行流程：
    - 维护事件优先队列，按时间顺序处理事件
    - 协调客户端的训练、模型发送、模型接收
    - 记录全流程日志和统计信息

    与旧版 for 循环方案的区别：
    - 旧版：所有客户端同时出发 → 同时到达 → 信箱始终为空
    - 新版：事件驱动 → 训练时间不一致 → 自然错峰 → 信箱中始终有模型可用
    """

    def __init__(self, client_List: List[Client], max_events: int,
                 CM: ConnectivityMatrix, OutputDir: str, test_mode: bool = False,
                 record_interval: float = 60.0,
                 alignment_method: str = "none",
                 alignment_leader_id: int = -1,
                 alignment_loss_weight: float = 1.0,
                 alignment_loss_type: str = "relative_l2",
                 alignment_model_name: str = "AlexCifarNet",
                 match_strategy: str = "activation",
                 dummy_input_batch_size: int = 32,
                 aw_enabled: bool = False,
                 aw_config: dict = None,
                 num_round: int = 500):
        """
        初始化事件驱动模拟器

        :param client_List: 客户端对象列表（按ID顺序排列）
        :param max_events: 最大处理事件数（控制模拟时长）
        :param CM: 客户端通信矩阵对象
        :param OutputDir: 日志输出目录
        :param test_mode: 是否为测试模式（跳过实际训练和数据加载）
        :param record_interval: 指标收集间隔（秒），默认60秒
        :param alignment_method: 模型对齐方法 ("permutation" / "l2_loss" / "none")
        :param alignment_leader_id: 指定的Leader客户端ID（-1=自动选择度数最大节点）
        :param alignment_loss_weight: 对齐损失权重（仅v2模式）
        :param alignment_loss_type: 对齐损失类型（仅v2模式）
        :param alignment_model_name: 模型名称（用于选择置换对齐器）
        :param match_strategy: 匹配策略: "activation" (激活特征匹配) / "weight" (权重向量匹配)
        :param dummy_input_batch_size: 激活匹配时的随机噪声批次大小
        :param aw_enabled: 是否启用AW-DFedAvg自适应加权聚合
        :param aw_config: AW-DFL配置参数字典
        :param num_round: 全局训练轮数（用于AW阶段中点计算）
        """
        self._clientNum = len(client_List)
        self._clientList = client_List
        self._max_events = max_events
        self._CM = CM
        self._Record = Record(client_List, OutputDir, record_interval, test_mode, alignment_method)
        self._test_mode = test_mode
        self._record_interval = record_interval
        self._last_collect_time = -float('inf')  # 首次必定收集
        self._num_round = num_round

        # AW-DFL 配置
        self._aw_enabled = aw_enabled
        self._aw_config = aw_config if aw_config is not None else {}
        self._aw_spectral_gap = 0.0
        self._aw_t_0 = 0.0
        self._aw_bfs_tree = None
        self._aw_leader_id = 0

        # 对齐配置（AW模式下强制关闭置换对齐）
        if self._aw_enabled:
            alignment_method = "none"
            self.logger = logging.getLogger("Carry")  # 临时logger，后面会重新设置
            print("[AW-DFL] AW模式已启用，强制关闭置换对齐 (alignment_method='none')")

        self._alignment_method = alignment_method
        self._alignment_leader_id = alignment_leader_id
        self._alignment_loss_weight = alignment_loss_weight
        self._alignment_loss_type = alignment_loss_type
        self._alignment_model_name = alignment_model_name
        self._match_strategy = match_strategy
        self._dummy_input_batch_size = dummy_input_batch_size
        self._bfs_tree = None
        self._leader_id = 0

        # 事件优先队列（最小堆，按 (time, priority, seq) 排序）
        self._event_queue: List[Event] = []
        self._event_seq = 0  # 全局事件序列号，保证同优先级下 FIFO

        # 事件统计计数器
        self._event_count = 0
        self._stats = {
            "TRAIN_START": 0,
            "TRAIN_FINISH": 0,
            "MODEL_ARRIVE": 0,
        }

        # 日志初始化
        if not os.path.exists(OutputDir):
            os.makedirs(OutputDir)
        self.logger = logging.getLogger("Carry")
        self.logger.setLevel(logging.INFO)
        # 避免重复添加 handler
        if not self.logger.handlers:
            self.file_handler = logging.FileHandler(
                os.path.join(OutputDir, "CarryLog.log"), mode="a", encoding="utf-8"
            )
            self.formatter = logging.Formatter(
                "%(asctime)s - [%(Tag)s] - %(message)s"
            )
            self.file_handler.setFormatter(self.formatter)
            self.logger.addHandler(self.file_handler)

        # 初始化BFS树和对齐配置
        self._setup_bfs_tree_and_alignment()

        # AW-DFL 初始化（独立于对齐，在BFS树构建后执行）
        if self._aw_enabled:
            self._setup_aw_dfl()

    # ==================== BFS树与对齐初始化 ====================

    def _setup_bfs_tree_and_alignment(self):
        """
        构建BFS树并配置每个客户端的模型对齐

        流程：
        1. 确定Leader客户端：leader_id=-1 时自动选择度数最大节点
        2. 基于邻接矩阵构建BFS最短路径树
        3. 为每个客户端配置父节点引用和对齐方法
        4. 可视化并打印BFS树结构
        """
        from main_branch.SetConnectMatrix import SelectLeaderByDegree
        from main_branch.Permutation.bfs_tree import BFSTreeBuilder

        adj_matrix = self._CM.get_adjacency_matrix()

        # 1. 确定Leader：-1 表示自动选择度数最大节点
        if self._alignment_leader_id < 0:
            self._leader_id = SelectLeaderByDegree(adj_matrix)
            self.logger.info(
                f"Leader自动选择: Client{self._leader_id} (度数={np.sum(adj_matrix[self._leader_id])})",
                extra={"Tag": "BFS对齐"}
            )
        else:
            self._leader_id = self._alignment_leader_id

        # 2. 构建BFS树
        self._bfs_tree = BFSTreeBuilder(
            adj_matrix, self._leader_id,
            output_dir=self._Record._OutputDir,
            logger=self.logger
        )

        # 获取客户端名称
        client_names = [c.GetClientName() for c in self._clientList]

        # 可视化BFS树
        self._bfs_tree.visualize("bfs_tree.png", client_names)
        self._bfs_tree.print_tree()

        # 3. 配置每个客户端的对齐
        if self._alignment_method == "none":
            self.logger.info("模型对齐: 未启用 (mode=off)", extra={"Tag": "BFS对齐"})
            return

        self.logger.info(
            f"模型对齐: 方法={self._alignment_method}, "
            f"Leader=Client{self._leader_id}, "
            f"匹配策略={self._match_strategy}, "
            f"损失权重={self._alignment_loss_weight}, "
            f"损失类型={self._alignment_loss_type}, "
            f"模型={self._alignment_model_name}",
            extra={"Tag": "BFS对齐"}
        )

        for client_id in range(self._clientNum):
            client = self._clientList[client_id]
            parent_id = self._bfs_tree.get_parent(client_id)
            is_leader = (client_id == self._leader_id)

            if is_leader:
                # Leader：无父节点，不需要对齐
                client.SetupAlignment(
                    alignment_method=self._alignment_method,
                    parent_client_id=-1,
                    parent_model=None,
                    alignment_loss_weight=self._alignment_loss_weight,
                    alignment_loss_type=self._alignment_loss_type,
                    alignment_model_name=self._alignment_model_name,
                    match_strategy=self._match_strategy,
                    dummy_input_batch_size=self._dummy_input_batch_size,
                    is_leader=True
                )
                self.logger.info(
                    f"  [Leader] {client_names[client_id]}",
                    extra={"Tag": "BFS对齐"}
                )
            else:
                # 非Leader：引用父节点模型
                parent_model = self._clientList[parent_id].GetClientModel()
                client.SetupAlignment(
                    alignment_method=self._alignment_method,
                    parent_client_id=parent_id,
                    parent_model=parent_model,
                    alignment_loss_weight=self._alignment_loss_weight,
                    alignment_loss_type=self._alignment_loss_type,
                    alignment_model_name=self._alignment_model_name,
                    match_strategy=self._match_strategy,
                    dummy_input_batch_size=self._dummy_input_batch_size,
                    is_leader=False
                )
                self.logger.info(
                    f"  {client_names[client_id]} -> parent={client_names[parent_id]} "
                    f"(depth={self._bfs_tree.get_depth(client_id)})",
                    extra={"Tag": "BFS对齐"}
                )

    # ==================== AW-DFL 初始化 ====================

    def _setup_aw_dfl(self):
        """
        AW-DFL 初始化：独立BFS树 + 谱隙计算 + 标签分布 + 统计交换 + 配置下发
        
        关键设计：
        - AW使用独立的BFS树（与置换对齐的BFS树分离）
        - leader_id=-1时自动选择度数最大节点
        - 强制置换对齐保持off，不干扰AW权重验证
        """
        from main_branch.AW_DFedAvg import (
            compute_spectral_gap, compute_phase_midpoint,
            compute_label_distribution
        )
        from main_branch.SetConnectMatrix import SelectLeaderByDegree
        from main_branch.Permutation.bfs_tree import BFSTreeBuilder

        adj_matrix = self._CM.get_adjacency_matrix()

        # ===== 1. 计算谱隙并打印 =====
        self._aw_spectral_gap = compute_spectral_gap(adj_matrix)
        print(f"\n{'='*60}")
        print(f"  AW-DFL 谱隙计算")
        print(f"{'='*60}")
        print(f"  谱隙 (ρ): {self._aw_spectral_gap:.6f}")
        print(f"  含义: ρ≈1 信息传播快(完全图), ρ≈0 信息传播慢(大环图)")
        print(f"{'='*60}\n")

        # ===== 2. 计算阶段切换中点 =====
        T = self._aw_config.get("T", self._num_round)
        self._aw_t_0 = compute_phase_midpoint(T, self._aw_spectral_gap)
        print(f"  阶段切换中点 t_0 = {self._aw_t_0:.1f} (总轮数 T={T})")
        print(f"  物理含义: 训练早期(t < t_0) self占主导, 后期(t > t_0) neighbor占主导\n")

        # ===== 3. 独立的BFS树（AW专用） =====
        # 选举Leader: leader_id=-1 → 自动选择度数最大节点
        aw_leader_id = self._aw_config.get("aw_leader_id", -1)
        if aw_leader_id < 0:
            self._aw_leader_id = SelectLeaderByDegree(adj_matrix)
        else:
            self._aw_leader_id = aw_leader_id

        client_names = [client.GetClientName() for client in self._clientList]

        self._aw_bfs_tree = BFSTreeBuilder(
            adj_matrix, self._aw_leader_id,
            output_dir=self._Record._OutputDir,
            logger=self.logger
        )
        self._aw_bfs_tree.visualize("aw_bfs_tree.png", client_names)
        self._aw_bfs_tree.print_tree()

        self.logger.info(
            f"AW-DFL BFS树: Leader=Client{self._aw_leader_id}, "
            f"谱隙ρ={self._aw_spectral_gap:.4f}, t_0={self._aw_t_0:.1f}",
            extra={"Tag": "AW-DFL"}
        )
        print(f"  AW-DFL BFS树已构建: Leader=Client{self._aw_leader_id}, "
              f"谱隙ρ={self._aw_spectral_gap:.4f}, t_0={self._aw_t_0:.1f}")

        # ===== 4. 各客户端计算标签分布 =====
        num_classes = self._clientList[0]._num_class
        print(f"\n  标签分布统计 ({num_classes}类):")
        for client in self._clientList:
            if client._trainset is not None:
                p = compute_label_distribution(client._trainset, num_classes)
            else:
                # 测试模式：随机生成标签分布
                p = np.random.dirichlet(np.ones(num_classes) * 0.5)
            client.SetLabelDistribution(p)
            top3 = np.argsort(p)[-3:][::-1]
            top3_str = ", ".join([f"c{k}({p[k]:.3f})" for k in top3])
            print(f"    {client.GetClientName()}: Top3={top3_str}")

        # ===== 5. 首轮统计交换 =====
        self._exchange_neighbor_stats()
        print(f"  首轮统计交换完成: {self._clientNum}个客户端已获知邻居样本数和标签分布\n")

        # ===== 6. 为每个客户端配置AW参数 =====
        aw_client_config = {
            "t_0": self._aw_t_0,
            "T": T,
            "alphas": self._aw_config.get("alphas", {
                "phase": 1.0, "sample": 0.5, "align": 0.4, "dist": 0.2
            }),
            "kappa": self._aw_config.get("kappa", 1.5),
            "epsilon": self._aw_config.get("epsilon", 0.01),
            "w_self_init": self._aw_config.get("w_self_init", 0.8),
            "w_self_min": self._aw_config.get("w_self_min", 0.2),
        }

        for client_id in range(self._clientNum):
            client = self._clientList[client_id]
            client.SetAWConfig(aw_client_config)

            # 设置AW BFS树的父节点引用
            parent_id = self._aw_bfs_tree.get_parent(client_id)
            is_leader = (client_id == self._aw_leader_id)

            if is_leader:
                client._parent_client_id = -1
                client._parent_model = None
                client._is_leader = True
            else:
                client._parent_client_id = parent_id
                client._parent_model = self._clientList[parent_id]._model  # 引用
                client._is_leader = False

        self.logger.info(
            f"AW-DFL配置已下发: {self._clientNum}个客户端",
            extra={"Tag": "AW-DFL"}
        )
        print(f"  AW-DFL配置已下发到{self._clientNum}个客户端")

    def _exchange_neighbor_stats(self):
        """
        首轮统计交换：每个客户端获取所有邻居的样本数和标签分布
        
        直接遍历邻接矩阵，为每个客户端填充其邻居的统计信息。
        """
        for i in range(self._clientNum):
            client = self._clientList[i]
            neighbors = self._CM.get_neighbors(i)
            if i in neighbors:
                neighbors.remove(i)

            for j in neighbors:
                neighbor = self._clientList[j]
                client.SetNeighborStats(
                    neighbor.GetClientName(),
                    neighbor.GetClientTrainsetSize(),
                    neighbor.GetLabelDistribution()
                )

        self.logger.info(
            f"首轮统计交换完成: {self._clientNum}个客户端已获知邻居统计信息",
            extra={"Tag": "AW-DFL"}
        )

    # ==================== 事件队列操作 ====================

    def _push_event(self, event: Event):
        """
        将事件推入优先队列，自动分配序列号以保证同优先级下 FIFO

        :param event: 待入队的事件对象（seq 会自动设置）
        """
        event.seq = self._event_seq
        self._event_seq += 1
        heapq.heappush(self._event_queue, event)
        self.logger.debug(
            f"事件入队: {event.event_type.value} | "
            f"Client={event.client_id} | "
            f"Time={event.time:.4f} | "
            f"队列大小={len(self._event_queue)}",
            extra={"Tag": "事件队列"}
        )

    def _pop_event(self) -> Event:
        """
        从优先队列弹出最早的事件

        :return: 最早的事件对象
        """
        return heapq.heappop(self._event_queue)

    # ==================== 事件处理器 ====================

    def _handle_train_start(self, event: Event):
        """
        处理 TRAIN_START 事件：客户端聚合信箱中的模型，然后开始训练

        流程：
        1. 设置客户端当前时间为事件时间
        2. 调用 DFedAvg 聚合信箱中接收时间 <= 当前时间的模型
        3. 模拟训练时间（或执行实际训练）
        4. 调度 TRAIN_FINISH 事件

        :param event: TRAIN_START 事件
        """
        client = self._clientList[event.client_id]
        client_name = client.GetClientName()
        current_round = client.GetClientCommunicationRound()

        self.logger.info(
            f"🚀 [TRAIN_START]  Client={client_name} | "
            f"Round={current_round} | "
            f"Time={event.time:.4f} | "
            f"队列剩余={len(self._event_queue)}",
            extra={"Tag": "训练开始"}
        )

        # 1. 设置当前时间（DFedAvg 依据此时间筛选有效模型：RecvTime <= 当前时间）
        client.SetClientLocalStartTime(event.time)

        # 2. 聚合信箱中的模型（DFedAvg）
        client.DFedAvg()

        # 3. 模拟训练时间
        train_time = client.SimuilatorTrainTime()

        # 4. 执行训练（测试模式下跳过实际训练，仅模拟时间）
        if not self._test_mode:
            client.train()

        # 5. 调度 TRAIN_FINISH 事件
        finish_time = event.time + train_time
        self._push_event(Event(
            time=finish_time,
            priority=_EVENT_PRIORITY[EventType.TRAIN_FINISH],
            event_type=EventType.TRAIN_FINISH,
            client_id=event.client_id
        ))

        self._stats["TRAIN_START"] += 1

        client.logger.info(
            f"🚀 开始第{current_round}轮训练 | "
            f"训练时间={train_time:.4f}s | "
            f"预计完成时间={finish_time:.4f} | "
            f"当前信箱状态: 已聚合",
            extra={"Tag": "训练开始"}
        )

    def _handle_train_finish(self, event: Event):
        """
        处理 TRAIN_FINISH 事件：训练完成后创建发送包，通过 MODEL_ARRIVE 事件投递

        关键设计：
        - 模型不在此处存入信箱，而是创建 MODEL_ARRIVE 事件
        - MODEL_ARRIVE 事件在正确的到达时刻（发送时间 + 传输延迟）将模型存入信箱
        - 这样模型在信箱中一定处于"已到达"状态，不会出现"在信箱但未到达"的中间态

        流程：
        1. 获取邻居列表
        2. 模拟传输延迟
        3. 向每个邻居创建 SenderInfo 发送包（RecvTime = 到达时间）
        4. 为每个邻居调度 MODEL_ARRIVE 事件（时间 = 到达时间）
        5. 更新通信轮次计数器
        6. 立即安排下一轮 TRAIN_START

        :param event: TRAIN_FINISH 事件
        """
        client = self._clientList[event.client_id]
        client_name = client.GetClientName()
        current_round = client.GetClientCommunicationRound()

        self.logger.info(
            f"✅ [TRAIN_FINISH] Client={client_name} | "
            f"Round={current_round} | "
            f"Time={event.time:.4f} | "
            f"队列剩余={len(self._event_queue)}",
            extra={"Tag": "训练完成"}
        )

        # 1. 获取邻居列表（排除自身）
        neighbor_list = self._CM.get_neighbors(event.client_id)
        if event.client_id in neighbor_list:
            neighbor_list.remove(event.client_id)

        # 1.5 置换对齐（方法1）：在通信前将模型对齐到BFS树父节点
        if self._alignment_method == "permutation":
            client.ApplyPermutationAlignment()

        # 2. 模拟传输延迟
        transport_time = client.SimuilatorTransportTime()

        # 3. 向每个邻居创建发送包，通过 MODEL_ARRIVE 事件在正确时刻投递
        #    RecvTime = 训练完成时间 + 传输延迟 = 实际到达时间
        arrive_time = event.time + transport_time

        for neighbor_id in neighbor_list:
            neighbor = self._clientList[neighbor_id]

            # 创建发送信息包，RecvTime 设为实际到达时间
            sendinfo = client.SenderInfo(
                client_name,
                client.GetClientTrainsetSize(),
                arrive_time,         # RecvTime = 到达时间（训练完成 + 传输延迟）
                current_round,
                client.GetClientModel()
            )

            # 调度 MODEL_ARRIVE 事件：在到达时刻将模型存入邻居信箱
            self._push_event(Event(
                time=arrive_time,
                priority=_EVENT_PRIORITY[EventType.MODEL_ARRIVE],
                event_type=EventType.MODEL_ARRIVE,
                client_id=neighbor_id,
                from_client_id=event.client_id,
                payload={"sendinfo": sendinfo}
            ))

            self.logger.info(
                f"📤 模型发送: {client_name}(R{current_round}) → "
                f"{neighbor.GetClientName()} | "
                f"发送时间={event.time:.4f} | "
                f"传输延迟={transport_time:.4f}s | "
                f"到达时间={arrive_time:.4f} | "
                f"MODEL_ARRIVE事件已调度",
                extra={"Tag": "模型传输"}
            )

        # 4. 更新通信轮次计数器
        client.UpdateClientCommunicationRound()

        # 5. 立即安排下一轮训练（训练完成即可开始下一轮，不等传输完成）
        #    同时间下 TRAIN_FINISH(0) > MODEL_ARRIVE(1) > TRAIN_START(2)
        self._push_event(Event(
            time=event.time,
            priority=_EVENT_PRIORITY[EventType.TRAIN_START],
            event_type=EventType.TRAIN_START,
            client_id=event.client_id
        ))

        self._stats["TRAIN_FINISH"] += 1

        client.logger.info(
            f"✅ 完成第{current_round}轮训练 | "
            f"完成时间={event.time:.4f} | "
            f"传输延迟={transport_time:.4f}s | "
            f"已为{len(neighbor_list)}个邻居调度MODEL_ARRIVE事件 | "
            f"立即安排下一轮训练",
            extra={"Tag": "训练完成"}
        )

    def _handle_model_arrive(self, event: Event):
        """
        处理 MODEL_ARRIVE 事件：模型在正确的到达时刻存入邻居信箱

        关键设计：
        - 此时刻 = 发送时间 + 传输延迟，模型实际到达
        - 将模型存入信箱，RecvTime 就是到达时间
        - 模型在信箱中一定处于"已到达"状态，DFedAvg 可直接使用

        :param event: MODEL_ARRIVE 事件
        """
        sendinfo = event.payload["sendinfo"]
        neighbor = self._clientList[event.client_id]
        neighbor.ReceiverInfo(sendinfo)

        from_client = self._clientList[event.from_client_id]
        from_name = from_client.GetClientName()
        to_name = neighbor.GetClientName()

        self.logger.info(
            f"📬 [MODEL_ARRIVE] {from_name}(R{sendinfo.CommRound}) → "
            f"{to_name} | "
            f"到达时间={event.time:.4f} | "
            f"模型已存入信箱",
            extra={"Tag": "模型到达"}
        )

        self._stats["MODEL_ARRIVE"] += 1

    # ==================== 主循环 ====================

    def CarryTrainAndCommunication(self):
        """
        事件驱动模拟主循环

        流程：
        1. 初始化：所有客户端在 t=0 时刻安排 TRAIN_START 事件
        2. 主循环：不断从优先队列中取出最早的事件并处理
        3. 统计：模拟结束后输出事件统计信息
        """
        self.logger.info("=" * 70, extra={"Tag": "总流程"})
        self.logger.info("事件驱动异步DFL模拟开始", extra={"Tag": "总流程"})
        self.logger.info(f"  客户端数量: {self._clientNum}", extra={"Tag": "总流程"})
        self.logger.info(f"  最大事件数: {self._max_events}", extra={"Tag": "总流程"})
        self.logger.info(f"  测试模式: {self._test_mode}", extra={"Tag": "总流程"})
        self.logger.info("=" * 70, extra={"Tag": "总流程"})

        # 初始化：所有客户端在 t=0 时刻开始训练
        for i in range(self._clientNum):
            self._push_event(Event(
                time=0.0,
                priority=_EVENT_PRIORITY[EventType.TRAIN_START],
                event_type=EventType.TRAIN_START,
                client_id=i
            ))

        self.logger.info(
            f"初始化完成: 已为{self._clientNum}个客户端安排TRAIN_START事件(t=0.0)",
            extra={"Tag": "总流程"}
        )

        # 主事件循环
        while self._event_queue and self._event_count < self._max_events:
            event = self._pop_event()
            self._event_count += 1

            # 每处理一定数量的事件，输出一次进度日志
            if self._event_count % 100 == 0 or self._event_count == 1:
                self.logger.info(
                    f"⏳ 事件处理进度: {self._event_count}/{self._max_events} | "
                    f"当前事件时间={event.time:.4f} | "
                    f"队列剩余={len(self._event_queue)}",
                    extra={"Tag": "总流程"}
                )

            # 根据事件类型分发处理
            if event.event_type == EventType.TRAIN_START:
                self._handle_train_start(event)
            elif event.event_type == EventType.TRAIN_FINISH:
                self._handle_train_finish(event)
            elif event.event_type == EventType.MODEL_ARRIVE:
                self._handle_model_arrive(event)

            # 定时收集指标：间隔指定时间后从所有客户端收集损失和准确率
            if event.time - self._last_collect_time >= self._record_interval:
                self._Record.CollectMetrics(event.time)
                self._last_collect_time = event.time

        # 输出统计信息
        self.logger.info("=" * 70, extra={"Tag": "总流程"})
        self.logger.info("事件驱动模拟结束", extra={"Tag": "总流程"})
        self.logger.info(f"  总处理事件数: {self._event_count}", extra={"Tag": "总流程"})
        self.logger.info(f"  TRAIN_START:  {self._stats['TRAIN_START']}", extra={"Tag": "总流程"})
        self.logger.info(f"  TRAIN_FINISH: {self._stats['TRAIN_FINISH']}", extra={"Tag": "总流程"})
        self.logger.info(f"  MODEL_ARRIVE: {self._stats['MODEL_ARRIVE']}", extra={"Tag": "总流程"})
        self.logger.info(f"  队列剩余事件: {len(self._event_queue)}", extra={"Tag": "总流程"})
        self.logger.info("=" * 70, extra={"Tag": "总流程"})

        # 生成可视化图表（所有客户端准确率、平均准确率、所有客户端损失）
        self._Record.VisualizeResults()

        # 记录对齐结果摘要
        self._record_alignment_summary()

    def _record_alignment_summary(self):
        """
        记录对齐结果摘要到日志
        """
        if self._alignment_method == "none":
            return

        self.logger.info("=" * 70, extra={"Tag": "对齐结果"})
        self.logger.info("模型对齐结果摘要", extra={"Tag": "对齐结果"})
        self.logger.info(f"  对齐方法: {self._alignment_method}", extra={"Tag": "对齐结果"})
        if self._alignment_method == "l2_loss":
            self.logger.info(f"  L2对齐损失权重: {self._alignment_loss_weight}", extra={"Tag": "对齐结果"})
            self.logger.info(f"  对齐损失类型: {self._alignment_loss_type}", extra={"Tag": "对齐结果"})
        self.logger.info(f"  Leader ID: {self._leader_id}", extra={"Tag": "对齐结果"})
        self.logger.info(f"  BFS树深度分布:", extra={"Tag": "对齐结果"})

        # 统计各深度节点
        depth_counts: Dict[int, int] = {}
        for client_id in range(self._clientNum):
            if self._bfs_tree:
                depth = self._bfs_tree.get_depth(client_id)
                depth_counts[depth] = depth_counts.get(depth, 0) + 1

        for depth, count in sorted(depth_counts.items()):
            self.logger.info(f"    深度 {depth}: {count} 个节点", extra={"Tag": "对齐结果"})

        # 输出每个客户端的对齐信息
        self.logger.info("  客户端对齐关系:", extra={"Tag": "对齐结果"})
        for client_id in range(self._clientNum):
            client = self._clientList[client_id]
            parent_id = client.GetParentClientId()
            is_leader = client.IsLeader()
            if is_leader:
                self.logger.info(
                    f"    {client.GetClientName()}: [Leader]",
                    extra={"Tag": "对齐结果"}
                )
            else:
                depth = self._bfs_tree.get_depth(client_id) if self._bfs_tree else -1
                parent_name = self._clientList[parent_id].GetClientName() if parent_id >= 0 else "None"
                if self._alignment_method == "l2_loss":
                    hist = client.GetAlignmentLossHistory()
                    avg_align = sum(hist) / len(hist) if hist else 0
                    self.logger.info(
                        f"    {client.GetClientName()}: parent={parent_name} "
                        f"(depth={depth}) | 平均对齐损失={avg_align:.6f}",
                        extra={"Tag": "对齐结果"}
                    )
                elif self._alignment_method == "permutation":
                    hist = client.GetAlignmentScoresHistory()
                    avg_score = sum(hist) / len(hist) if hist else 0
                    self.logger.info(
                        f"    {client.GetClientName()}: parent={parent_name} "
                        f"(depth={depth}) | 平均对齐分数={avg_score:.4f}",
                        extra={"Tag": "对齐结果"}
                    )
        self.logger.info("=" * 70, extra={"Tag": "对齐结果"})