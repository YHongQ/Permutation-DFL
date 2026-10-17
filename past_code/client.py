import sys
import os 
sys.path.append(os.path.join(os.path.dirname(__file__), '../main_branch'))
from models import *
from torch.utils.data import DataLoader
from utils import *
import copy 
import torch
from torch import nn    
from typing import List
from Communication import CommunicationSimulator
from SetConnectMatrix import ConnectivityMatrix
import logging 
import numpy as np
import pandas as pd


# 模拟客户端类，包含客户端的本地训练和测试
# 1. 客户端是具有能源可回收能力的设备，训练和传输模型时需要考虑能源消耗
# 2. 客户端根据能源情况、模型参数量、本地设备能力估算训练时间
# 3. 客户端根据训练时间和能源消耗，选择是否参与训练
# 4. 客户端时变参加训练，根据当前全局模型的质量和客户端的能源消耗，动态调整是否参与训练
# 5. 继承CommunicationSimulator类，包含客户端的通信模拟（信箱机制）
#
# 事件驱动模式下的客户端工作流程：
#   TRAIN_START → DFedAvg(聚合信箱模型) → 训练 → TRAIN_FINISH → 发送模型给邻居
#   模型经过传输延迟后到达邻居信箱，邻居在下一轮TRAIN_START时聚合

class Client(CommunicationSimulator):

    def __init__(self, ClientName , ModelName, DatasetName, batch_size = 128, num_local_epoch = 5,
                  lr = 0.01, momentum = 0.5 , gpu = 0, GlobalTimeStamp = 0.0, 
                  OutputDir = "./Clientlog", test_mode = False, init_seed = None):
        super().__init__()
        """
        初始化客户端

        :param ClientName: 客户端名称（如 "Client00000"）
        :param ModelName: 模型名称（如 "AlexCifarNet"）
        :param DatasetName: 数据集名称（如 "CIFAR10"）
        :param batch_size: 本地训练批次大小
        :param num_local_epoch: 本地训练轮数
        :param lr: 学习率
        :param momentum: 动量
        :param gpu: GPU编号
        :param GlobalTimeStamp: 全局时钟初始时间戳
        :param OutputDir: 日志输出目录
        :param test_mode: 是否为测试模式（跳过实际训练，仅验证异步逻辑）
        :param init_seed: 模型初始化随机种子（None则使用全局随机状态，每个客户端相同）
        """
        # 客户端属性：模型、数据集、批次大小、本地训练轮数、学习率、动量、GPU、设备
        self._ClientName = ClientName
        self._ModelName = ModelName
        self._DatasetName = DatasetName
        self._num_class, self._image_dim, self._image_channel = assign_dataset(DatasetName)

        # 使用独立随机种子初始化模型，确保每个客户端初始权重不同（DFL的标准设定）
        if init_seed is not None:
            prev_torch_seed = torch.initial_seed()
            prev_np_state = np.random.get_state()
            prev_random_state = random.getstate()
            torch.manual_seed(init_seed)
            np.random.seed(init_seed)
            random.seed(init_seed)
            self._model = init_model(ModelName, self._num_class, self._image_channel)
            torch.manual_seed(prev_torch_seed)
            np.random.set_state(prev_np_state)
            random.setstate(prev_random_state)
        else:
            self._model = init_model(ModelName, self._num_class, self._image_channel)
        self._model_params_size = sum(p.numel() for p in self._model.parameters()) / (1024 * 1024)   # 计算模型参数量大小，单位MB
        self._batch_size = batch_size
        self._num_local_epoch = num_local_epoch
        self._lr = lr
        self._momentum = momentum
        self._gpu = gpu
        self._device = torch.device(f"cuda:{self._gpu}" if torch.cuda.is_available() else "cpu")
        self._output_dir = OutputDir
        self._test_mode = test_mode  # 测试模式标志
        if os.path.exists(self._output_dir) == False:
            os.makedirs(self._output_dir)
        

        # 传输时间均值、标准差，模拟高斯分布生成对应的传输时间（单位：秒）
        self._transport_time_mean = 0.0
        self._transport_time_std = 0.0
        # 训练时间均值、标准差，模拟高斯分布生成对应的训练时间（单位：秒）
        self._train_time_mean = 1.0
        self._train_time_std = 0.0


        # 初始化本地数据集和客户端测试集
        self._trainset = None
        self._trainsetSize = 0
        self._testset = None 
        self._testsetSize = 0

        # 客户端全局时钟：记录当前轮训练的开始时间
        # 事件驱动模式下，由 Carry 在 TRAIN_START 时通过 SetClientLocalStartTime 设置
        self._start_time = GlobalTimeStamp
        # 通信轮次计数器
        self._CommunicationRound = 0

        # 日志记录：每轮的损失值和完成时间
        self._Round_loss = []
        self._Round_time = []

        # 模型对齐相关字段
        self._alignment_method = None       # 对齐方法: "permutation" / "l2_loss" / None
        self._parent_model = None           # BFS树中的父节点模型（用于对齐参考）
        self._parent_client_id = -1         # 父节点客户端ID（-1表示无父节点，即Leader）
        self._alignment_loss_weight = 1.0   # 对齐损失权重
        self._alignment_loss_type = "relative_l2"  # 对齐损失类型: "mse" / "relative_l2" / "cosine_similarity" / "kl_divergence" / "huber"
        self._alignment_model_name = "AlexCifarNet"  # 模型名称（用于选择置换对齐器）
        self._match_strategy = "activation" # 匹配策略: "activation" (激活特征匹配) / "weight" (权重向量匹配)
        self._dummy_input_batch_size = 32   # 激活匹配时的随机噪声批次大小
        self._alignment_loss_history = []   # 每轮对齐损失记录（L2方法）
        self._alignment_scores_history = [] # 每轮对齐分数记录（置换方法）
        self._is_leader = False             # 是否为Leader节点

        # AW-DFL 自适应加权聚合字段
        self._label_distribution = None     # 标签分布 (C维向量, np.ndarray)
        self._aw_mode = False               # 是否启用AW聚合模式
        self._aw_config = {}                # AW参数: {t_0, T, alphas, kappa, epsilon, ...}
        self._neighbor_stats = {}           # 邻居统计 {neighbor_name: {"n": int, "p": np.ndarray}}

        # 优化器（持久化，避免每轮重建丢失momentum状态）
        self._optimizer = None

        # 客户端日志记录器
        self.logger = logging.getLogger(self._ClientName)
        self.logger.setLevel(logging.INFO)
        # 避免重复添加 handler
        if not self.logger.handlers:
            self.file_handler = logging.FileHandler(
                os.path.join(self._output_dir, f"{self._ClientName}.log"),
                mode="a", encoding="utf-8"
            )
            self.formatter = logging.Formatter('%(asctime)s - %(name)s - [%(Tag)s] - %(message)s')
            self.file_handler.setFormatter(self.formatter)
            self.logger.addHandler(self.file_handler)
        

        # 记录客户端初始化信息
        self.logger.info("初始化完成", extra={"Tag": "客户端初始化"})
        self.logger.info(f"模型参数量: {self._model_params_size:.2f} MB", extra={"Tag": "客户端初始化"})
        self.logger.info(f"本地训练轮数: {self._num_local_epoch}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"学习率: {self._lr}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"动量: {self._momentum}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"GPUID: {self._gpu}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"设备: {self._device}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"数据集: {self._DatasetName}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"类别数量: {self._num_class}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"图像通道数: {self._image_channel}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"图像尺寸: {self._image_dim}", extra={"Tag": "客户端初始化"}) 
        self.logger.info(f"本地训练批次大小: {self._batch_size}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"初始训练开始时间: {self._start_time}", extra={"Tag": "客户端初始化"})
        self.logger.info(f"测试模式: {self._test_mode}", extra={"Tag": "客户端初始化"})


    def load_trainset(self,trainset):
        self._trainset = trainset
        self._trainsetSize = len(trainset)
        self.logger.info(f"本地训练数据集大小: {self._trainsetSize}",extra={"Tag":"数据集初始化"})
        

    def load_testset(self,testset):
        self._testset = testset
        self._testsetSize = len(testset)
        self.logger.info(f"测试数据集大小: {self._testsetSize}",extra={"Tag":"数据集初始化"})

    def GetClientName(self):
        return self._ClientName
    
    def GetClientModelName(self):
        return self._ModelName
    
    def GetClientLocalStartTime(self):
        """获取客户端当前轮训练的开始时间"""
        return self._start_time
    
    def SetClientLocalStartTime(self, time: float):
        """
        设置客户端当前轮训练的开始时间（事件驱动模式下由Carry调用）

        :param time: 当前事件时间（训练开始时刻）
        """
        self._start_time = time
    
    def GetClientModel(self):
        """获取客户端模型的深拷贝"""
        return copy.deepcopy(self._model)
    
    def GetClientTrainsetSize(self):
        """获取客户端训练集大小"""
        return self._trainsetSize
    
    def GetClientDatasetName(self):
        """获取客户端数据集名称"""
        return self._DatasetName    
    
    def GetClientDevice(self):
        """获取客户端设备"""
        return self._device
    
    def GetClientCommunicationRound(self):
        """获取客户端当前通信轮次"""
        return self._CommunicationRound
    
    def UpdateClientCommunicationRound(self):
        """
        更新通信轮次计数器（事件驱动模式下，在TRAIN_FINISH时调用）
        """
        self._CommunicationRound += 1
        self._Round_time.append(self._start_time)
        self.logger.debug(
            f"通信轮次更新: {self._CommunicationRound - 1} → {self._CommunicationRound}",
            extra={"Tag": "通信轮次"}
        )
    
    def GetClientRoundLoss(self):
        """
        获取客户端每轮训练的损失值及对应时间

        :return: (损失值列表, 完成时间列表)，二者长度相等
        """
        return self._Round_loss, self._Round_time
    
    def UpdateModel(self, ModelName: str, Model: nn.Module):
        """
        更新客户端模型

        :param ModelName: 模型名称
        :param Model: 新模型对象
        """
        self._ModelName = ModelName
        self._model = copy.deepcopy(Model)

        # 优化器参数引用刷新：模型替换后需要重新绑定参数到优化器
        if self._optimizer is not None:
            self._optimizer.param_groups[0]['params'] = list(self._model.parameters())

        self.logger.info("模型更新完成", extra={"Tag": "模型更新"})

    def SetClientComputeLevel(self,Level:str):
        """
        设置客户端计算能力
        
        :param self: 客户端对象
        :type self: Client

        :param Level: 客户端计算能力等级，可选值为'Low','Medium','High'
        :type Level: str

        """
        if Level == 'Low':
            self._train_time_mean, self._train_time_std = 50.0, 2
        elif Level == 'Medium':
            self._train_time_mean, self._train_time_std = 20.0, 2
        elif Level == 'High':
            self._train_time_mean, self._train_time_std = 10.0, 2
        else:
            raise ValueError("Level must be 'Low', 'Medium', or 'High'")
        
        self.logger.info(f"计算能力等级设置为: {Level} 计算时间均值: {self._train_time_mean:.2f}s 计算时间标准差: {self._train_time_std:.2f}s",
                         extra={"Tag":"计算能力等级设置"})

    # 设置客户端传输能力
    def SetClientTransportLevel(self,Level:str):
        """
        设置客户端传输能力
        
        :param self: 客户端对象
        :type self: Client

        :param Level: 客户端传输能力等级，可选值为'Low','Medium','High'
        :type Level: str
        """
        if Level == 'Low':
            self._transport_time_mean, self._transport_time_std = 10.0, 0.5
        elif Level == 'Medium':
            self._transport_time_mean, self._transport_time_std = 5.0, 0.5
        elif Level == 'High':
            self._transport_time_mean, self._transport_time_std = 2.0, 0.5
        else:
            raise ValueError("Level must be 'Low', 'Medium', or 'High'")
        
        self.logger.info(f"传输能力等级设置为: {Level} 传输时间均值: {self._transport_time_mean:.2f}s 传输时间标准差: {self._transport_time_std:.2f}s",
                         extra={"Tag":"传输能力等级设置"})

    def SimuilatorTrainTime(self):
        """
        SimuilatorTrainTime 的 模拟训练时间
        :return: 模拟训练时间，单位s
        """
        return np.random.normal(self._train_time_mean,self._train_time_std)
    
    def SimuilatorTransportTime(self):
        """
        SimuilatorTransportTime 的 Docstring
        :return: 模拟传输时间，单位s
        """
        return np.random.normal(self._transport_time_mean,self._transport_time_std)


    def train(self):
        """
        客户端本地训练

        测试模式下跳过实际训练，仅记录日志（训练时间由事件驱动模拟器管理）。
        正常模式下执行完整的本地训练流程。

        :return: None
        """
        if self._test_mode:
            # 测试模式：跳过实际训练，仅记录日志
            self.logger.info(
                f"🧠 [测试模式] 第{self._CommunicationRound}轮训练（跳过实际训练，仅模拟时间）",
                extra={"Tag": "本地训练"}
            )
            return

        self.logger.info(
            f"🧠 开始第{self._CommunicationRound}轮本地训练! --------------------------------",
            extra={"Tag": "本地训练"}
        )
        train_loader = DataLoader(self._trainset, batch_size=self._batch_size, shuffle=True)
        self._model.to(self._device)

        # 持久化优化器：首次创建，后续复用（避免每轮重建丢失momentum状态）
        if self._optimizer is None:
            self._optimizer = torch.optim.SGD(
                self._model.parameters(), lr=self._lr, momentum=self._momentum
            )
        optimizer = self._optimizer

        loss_func = nn.CrossEntropyLoss()

        for epoch in range(self._num_local_epoch):
            epoch_loss = []
            epoch_align_loss = []
            for step, (x, y) in enumerate(train_loader):
                b_x = x.to(self._device)
                b_y = y.to(self._device)

                self._model.train()
                optimizer.zero_grad()
                output = self._model(b_x)
                loss = loss_func(output, b_y.long())

                # L2对齐损失：将当前模型拉向父节点模型
                align_loss = 0.0
                if self._alignment_method == "l2_loss" and not self._is_leader:
                    align_loss = self.ComputeAlignmentLoss()
                    loss = loss + self._alignment_loss_weight * align_loss

                epoch_loss.append(loss.data.cpu().numpy())
                epoch_align_loss.append(align_loss)
                loss.backward()
                optimizer.step()

            # 记录对齐损失
            if self._alignment_method == "l2_loss" and not self._is_leader:
                self._alignment_loss_history.append(np.mean(epoch_align_loss) if epoch_align_loss else 0.0)

        self._Round_loss.append(np.mean(epoch_loss))
        self.logger.info(
            f"完成本地训练: epoch={self._num_local_epoch}, 平均损失={np.mean(epoch_loss):.4f}",
            extra={"Tag": "本地训练"}
        )
        self.logger.info(
            f"🧠 结束第{self._CommunicationRound}轮本地训练! --------------------------------",
            extra={"Tag": "本地训练"}
        )
        
    def test(self):
        """
        客户端本地测试

        :return: 测试准确率（测试模式下返回0.0）
        """
        if self._test_mode:
            self.logger.info("[测试模式] 跳过本地测试", extra={"Tag": "本地测试"})
            return 0.0

        self.logger.info("🚻 开始本地测试! ------------------------------", extra={"Tag": "本地测试"})
        test_loader = DataLoader(self._testset, batch_size=self._batch_size, shuffle=True)
        self._model.to(self._device)
        self._model.eval()
        accuracy_collector = 0
        with torch.no_grad():
            for step, (x, y) in enumerate(test_loader):
                b_x = x.to(self._device)  # Tensor on GPU
                b_y = y.to(self._device)  # Tensor on GPU
                output = self._model(b_x)
                predictions = torch.max(output, 1)[1].to(self._device).data.squeeze()
                accuracy_collector += (predictions == b_y).sum().item()
        accuracy = accuracy_collector / len(self._testset)
        self.logger.info(f"测试准确率: {accuracy:.4f}", extra={"Tag": "本地测试"})
        self.logger.info("🚻 本地测试完成! -----------------------------------", extra={"Tag": "本地测试"})
        return accuracy   
    
    # ==================== 模型对齐方法 ====================

    def SetupAlignment(self, alignment_method: str, parent_client_id: int,
                       parent_model=None, alignment_loss_weight: float = 1.0,
                       alignment_loss_type: str = "relative_l2",
                       alignment_model_name: str = "AlexCifarNet",
                       match_strategy: str = "activation",
                       dummy_input_batch_size: int = 32,
                       is_leader: bool = False):
        """
        配置模型对齐参数

        :param alignment_method: 对齐方法 ("permutation" / "l2_loss" / "none")
        :param parent_client_id: BFS树中的父节点客户端ID（Leader为-1）
        :param parent_model: 父节点模型引用（用于对齐参考）
        :param alignment_loss_weight: 对齐损失权重
        :param alignment_loss_type: 对齐损失类型: "mse" / "relative_l2" / "cosine_similarity" / "kl_divergence" / "huber"
        :param alignment_model_name: 模型名称（用于选择置换对齐器）
        :param match_strategy: 匹配策略: "activation" (激活特征匹配) / "weight" (权重向量匹配)
        :param dummy_input_batch_size: 激活匹配时的随机噪声批次大小
        :param is_leader: 是否为Leader节点
        """
        self._alignment_method = alignment_method
        self._parent_client_id = parent_client_id
        self._parent_model = parent_model
        self._alignment_loss_weight = alignment_loss_weight
        self._alignment_loss_type = alignment_loss_type
        self._alignment_model_name = alignment_model_name
        self._match_strategy = match_strategy
        self._dummy_input_batch_size = dummy_input_batch_size
        self._is_leader = is_leader

    def ApplyPermutationAlignment(self):
        """
        方法1：将当前模型置换对齐到父节点模型（Git-Rebasin风格）

        仅在非Leader客户端且 alignment_method="permutation" 时执行。
        对齐后的模型替换当前模型，并记录对齐分数。

        :return: 对齐分数（浮点数），Leader或无对齐时返回0.0
        """
        if self._is_leader or self._alignment_method != "permutation":
            return 0.0
        if self._parent_model is None:
            return 0.0

        from main_branch.Permutation.Alexnet_cifar10 import apply_permutation_alignment

        aligned_model, perm_maps = apply_permutation_alignment(
            self._model, self._parent_model, self._ModelName,
            match_strategy=self._match_strategy,
            batch_size=self._dummy_input_batch_size
        )

        # 计算对齐分数（各层余弦相似度的平均值）
        align_score = self._compute_permutation_alignment_score(self._model, aligned_model)

        # 替换模型
        self._model = aligned_model
        self._alignment_scores_history.append(align_score)

        self.logger.info(
            f"🔄 [置换对齐] 已对齐到父节点Client{self._parent_client_id} | "
            f"排列层数: {len(perm_maps)} | 对齐分数: {align_score:.4f}",
            extra={"Tag": "模型对齐"}
        )
        return align_score

    def _compute_permutation_alignment_score(self, original_model, aligned_model) -> float:
        """
        计算置换对齐前后的模型相似度（各层余弦相似度平均值）

        :param original_model: 原始模型
        :param aligned_model: 对齐后模型
        :return: 平均余弦相似度
        """
        import torch
        cos_sims = []
        for (n1, p1), (n2, p2) in zip(
            original_model.named_parameters(),
            aligned_model.named_parameters()
        ):
            if 'weight' in n1 and p1.dim() >= 2:
                flat1 = p1.view(p1.shape[0], -1).float()
                flat2 = p2.view(p2.shape[0], -1).float()
                sim = torch.nn.functional.cosine_similarity(
                    flat1.mean(dim=0, keepdim=True),
                    flat2.mean(dim=0, keepdim=True)
                )
                cos_sims.append(sim.item())
        return np.mean(cos_sims) if cos_sims else 0.0

    def ComputeAlignmentLoss(self) -> float:
        """
        方法2：计算当前模型与父节点模型之间的对齐损失

        根据配置的 `alignment_loss_type` 使用不同损失函数：
        - "mse": 均方误差损失 (sum( (c - p)^2 ))
        - "relative_l2": 相对L2损失 (sum( (c - p)^2 ) / (||p||^2 + eps))
        - "cosine_similarity": 余弦相似度 (1 - mean(cosine_sim))
        - "kl_divergence": KL散度
        - "huber": Huber损失

        :return: 对齐损失值（Leader返回0.0）
        """
        if self._is_leader or self._alignment_method != "l2_loss":
            return 0.0
        if self._parent_model is None:
            return 0.0

        from main_branch.Permutation.Alexnet_cifar10 import compute_alignment_loss

        loss = compute_alignment_loss(
            self._model, self._parent_model,
            loss_type=self._alignment_loss_type
        )
        return loss.item()

    def GetAlignmentMethod(self):
        """获取对齐方法"""
        return self._alignment_method

    def GetAlignmentLossHistory(self):
        """获取对齐损失历史记录（L2方法）"""
        return self._alignment_loss_history.copy()

    def GetAlignmentScoresHistory(self):
        """获取对齐分数历史记录（置换方法）"""
        return self._alignment_scores_history.copy()

    def GetParentClientId(self) -> int:
        """获取父节点客户端ID"""
        return self._parent_client_id

    def IsLeader(self) -> bool:
        """是否为Leader节点"""
        return self._is_leader

    # ==================== AW-DFL 自适应加权聚合方法 ====================

    def SetLabelDistribution(self, distribution: np.ndarray):
        """设置本地标签分布"""
        self._label_distribution = distribution.copy()

    def GetLabelDistribution(self) -> np.ndarray:
        """获取本地标签分布"""
        if self._label_distribution is None:
            return np.ones(self._num_class) / self._num_class
        return self._label_distribution.copy()

    def SetAWConfig(self, config: dict):
        """设置AW-DFL配置参数"""
        self._aw_mode = True
        self._aw_config = config

    def IsAWMode(self) -> bool:
        """是否启用AW聚合模式"""
        return self._aw_mode

    def SetNeighborStats(self, neighbor_name: str, n: int, p: np.ndarray):
        """存储邻居的样本数和标签分布"""
        self._neighbor_stats[neighbor_name] = {"n": n, "p": p.copy()}

    def GetNeighborStats(self, neighbor_name: str):
        """获取邻居的样本数和标签分布"""
        return self._neighbor_stats.get(neighbor_name, None)

    def Communication2Neighbor(self, ClientList: List["Client"], CM: ConnectivityMatrix):
        """
        将本地模型和相关数据信息广播给所有邻居客户端（旧版同步通信方法）

        注意：事件驱动模式下不再使用此方法，通信由 Carry._handle_train_finish 直接管理。
        保留此方法以兼容旧版 for 循环方案。

        :param ClientList: 存储所有客户端对象的列表，按ID顺序排列
        :param CM: 邻接矩阵，对应客户端之间的连接关系
        """
        self.logger.info(
            f"📢 开始第{self._CommunicationRound}轮广播通讯! -------------------------------",
            extra={"Tag": "广播通讯"}
        )
        # 当前客户端要发送的信息包
        sendinfo = self.SenderInfo(self._ClientName,
                                   self._trainsetSize,
                                   self._start_time,
                                   self._CommunicationRound,
                                   self._model)
        neighborID_list = CM.get_neighbors(Get_ClientID(self._ClientName))
        # 排除自身
        if Get_ClientID(self._ClientName) in neighborID_list:
            neighborID_list.remove(Get_ClientID(self._ClientName))
        
        for neighbor in neighborID_list:
            if ClientList[neighbor].GetClientName() != Set_ClientName(neighbor):
                raise ValueError("Client List 顺序错误！请以客户端ID顺序组织！传输失败！\n")
            else:
                ClientList[neighbor].ReceiverInfo(sendinfo)
                self.logger.info(
                    f"ℹ️ 在{self._start_time:.4f}时刻第{self._CommunicationRound}轮广播，"
                    f"向{ClientList[neighbor].GetClientName()}发送信息包",
                    extra={"Tag": "广播通讯"}
                )
                ClientList[neighbor].logger.info(
                    f"🔚 在{self._start_time:.4f}时刻接收{self._ClientName}的第{self._CommunicationRound}轮广播",
                    extra={"Tag": "接收通讯"}
                )

        self.logger.info(
            f"📢 结束第{self._CommunicationRound}轮广播通讯! -------------------------------",
            extra={"Tag": "广播通讯"}
        )
        self._CommunicationRound += 1
        self._Round_time.append(self._start_time)

    def DFedAvg(self):
        """
        DFedAvg 聚合：根据信箱中收到的邻居模型进行加权聚合

        聚合策略：
        - AW模式: 4因子自适应加权聚合
        - 普通模式: 按各客户端训练集样本数加权平均

        :return: 实际参与聚合的邻居信息列表
        """
        if self._aw_mode:
            return self._aw_dfedavg()
        return self._standard_dfedavg()

    def _standard_dfedavg(self):
        """
        标准 DFedAvg：按样本数加权平均聚合
        """
        self.logger.info(
            f"🍊🈴 {self._ClientName} 开始DFedAvg聚合! *****************************",
            extra={"Tag": "DFedAvg"}
        )
        # 记录聚合前信箱状态
        self.logger.info("聚合前信箱中的邻居信息:", extra={"Tag": "DFedAvg"})
        if len(self._NeighborInfoArrayList) == 0:
            self.logger.info("  (信箱为空)", extra={"Tag": "DFedAvg"})
        for neighborInfoArray in self._NeighborInfoArrayList:
            self.logger.info(f"  {neighborInfoArray.NeighborInfoArrayAbstract()}", extra={"Tag": "DFedAvg"})

        # 获取符合时间要求的邻居模型（接收时间 <= 当前训练开始时间）
        neighborArray = self.GetValidNeighborInfo(self.GetClientLocalStartTime())

        self.logger.info(
            f"符合时间要求的邻居模型数量: {len(neighborArray)}",
            extra={"Tag": "DFedAvg"}
        )
        if len(neighborArray) == 0:
            self.logger.info("  (无有效邻居模型，仅使用本地模型)", extra={"Tag": "DFedAvg"})
        for neighbor in neighborArray:
            self.logger.info(f"  {neighbor.NeighborInfoAbstract()}", extra={"Tag": "DFedAvg"})

        # 聚合：本地模型 + 有效邻居模型，按样本数加权平均
        AggModel = init_model(self._ModelName, self._num_class, self._image_channel)
        AggModel.to(self._device)
        ModelArray = [self._model.state_dict()]
        trainsetSizeArray = [self._trainsetSize]
        for neighbor in neighborArray:
            ModelArray.append(neighbor.Model.state_dict())
            trainsetSizeArray.append(neighbor.DataNum)
        totalTrainsetSize = sum(trainsetSizeArray)

        # 加权平均聚合
        agg_state_dict = AggModel.state_dict()
        for key in agg_state_dict.keys():
            agg_state_dict[key] = sum(
                [ModelArray[i][key] * trainsetSizeArray[i] / totalTrainsetSize
                 for i in range(len(ModelArray))]
            )
        AggModel.load_state_dict(agg_state_dict)
        # 更新客户端模型
        self.UpdateModel(self._ModelName, AggModel)

        self.logger.info(
            f"🍊🈴 {self._ClientName} DFedAvg聚合完成! "
            f"聚合模型数={len(ModelArray)} 总样本数={totalTrainsetSize} "
            f"*******************************",
            extra={"Tag": "DFedAvg"}
        )
        return neighborArray

    def _aw_dfedavg(self):
        """
        AW-DFedAvg 自适应加权聚合

        流程:
        1. 获取有效邻居模型（同原有逻辑）
        2. 构建候选集: {self} ∪ {neighbors}
        3. 获取父节点模型: self._parent_model
        4. 调用 AW_DFedAvg.compute_adaptive_weights() 计算权重
        5. 打印DFedAvg对比权重
        6. 加权聚合
        7. 更新模型
        """
        from main_branch.AW_DFedAvg import compute_adaptive_weights, print_dfedavg_comparison

        self.logger.info(
            f"🍊🈴 {self._ClientName} 开始AW-DFedAvg聚合! *****************************",
            extra={"Tag": "AW-DFedAvg"}
        )

        # 获取有效邻居
        neighborArray = self.GetValidNeighborInfo(self.GetClientLocalStartTime())

        self.logger.info(
            f"符合时间要求的邻居模型数量: {len(neighborArray)}",
            extra={"Tag": "AW-DFedAvg"}
        )

        # 构建候选列表
        candidates = []
        # self
        candidates.append({
            "state_dict": self._model.state_dict(),
            "is_self": True,
            "n": self._trainsetSize,
            "p": self.GetLabelDistribution(),
            "name": self._ClientName
        })
        # neighbors
        for neighbor in neighborArray:
            neighbor_name = neighbor.ClientName
            stats = self._neighbor_stats.get(neighbor_name, {})
            n_k = stats.get("n", neighbor.DataNum)
            p_k = stats.get("p", None)
            if p_k is None:
                p_k = np.ones(self._num_class) / self._num_class
            candidates.append({
                "state_dict": neighbor.Model.state_dict(),
                "is_self": False,
                "n": n_k,
                "p": p_k,
                "name": neighbor_name
            })

        # 父节点模型state_dict（AW模式下使用独立的BFS树父节点）
        parent_sd = None
        if self._parent_model is not None and not self._is_leader:
            parent_sd = self._parent_model.state_dict()

        # 计算AW权重
        weights, debug_info = compute_adaptive_weights(
            candidate_models=candidates,
            self_state_dict=self._model.state_dict(),
            parent_state_dict=parent_sd,
            t=self._CommunicationRound,
            t_0=self._aw_config.get("t_0", 0),
            T=self._aw_config.get("T", 500),
            p_self=self.GetLabelDistribution(),
            alphas=self._aw_config.get("alphas", None),
            kappa=self._aw_config.get("kappa", 1.5),
            epsilon=self._aw_config.get("epsilon", 0.01),
            w_self_init=self._aw_config.get("w_self_init", 0.8),
            w_self_min=self._aw_config.get("w_self_min", 0.2),
            verbose=True
        )

        # 打印DFedAvg对比权重
        n_neighbors = [c["n"] for c in candidates[1:]]
        neighbor_names = [c["name"] for c in candidates[1:]]
        print_dfedavg_comparison(
            n_self=self._trainsetSize,
            n_neighbors=n_neighbors,
            neighbor_names=neighbor_names,
            self_name=self._ClientName,
            t=self._CommunicationRound
        )

        # 加权聚合
        AggModel = init_model(self._ModelName, self._num_class, self._image_channel)
        AggModel.to(self._device)
        agg_state_dict = AggModel.state_dict()
        for key in agg_state_dict.keys():
            # 使用循环累加替代 sum()，避免创建大量中间tensor导致内存溢出
            result = weights[0] * candidates[0]["state_dict"][key].float()
            for i in range(1, len(candidates)):
                result = result + weights[i] * candidates[i]["state_dict"][key].float()
            agg_state_dict[key] = result
        AggModel.load_state_dict(agg_state_dict)
        self.UpdateModel(self._ModelName, AggModel)
        num_aggregated = len(candidates)

        # 清理中间变量，释放内存
        import gc
        del candidates, agg_state_dict, AggModel
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.logger.info(
            f"🍊🈴 {self._ClientName} AW-DFedAvg聚合完成! "
            f"聚合模型数={num_aggregated} "
            f"*******************************",
            extra={"Tag": "AW-DFedAvg"}
        )
        return neighborArray



    def ShowAllInfo(self):
        """
        展示客户端的所有信息，包括
        客户端名称，数据集名称，模型名称，训练集大小，测试集大小，
        本地训练+传输完成所消耗的时间，下一次本地训练的开始时间，当前通信轮数
        通讯轮数 
        本地训练轮数
        当前状态下的客户端收到的数据信息，包括
        邻居客户端的ID，邻居客户端的训练集大小，邻居客户端的模型参数
        :param self: 说明
        """
        print("*"*50,f"{self._ClientName}","*"*50)
        print(f"客户端名称: {self._ClientName}")
        print(f"数据集名称: {self._DatasetName}")
        print(f"模型名称: {self._ModelName}")
        print(f"训练集大小: {self._trainsetSize}")
        print(f"测试集大小: {self._testsetSize}")
        print(f"第{self._CommunicationRound}轮本地训练+传输完成所消耗的时间: {self._Round_use_time}")
        print(f"下一次本地训练的开始时间: {self._start_time}")
        print(f"当前状态下的客户端收到的数据信息:")
        self.ShowNeighborInfoArray()
        print("*"*50,f"{self._ClientName}","*"*50)

        print("\n")


    
  


        



        
