"""
通信模拟模块 - CommunicationSimulator
======================================

信箱机制（Mailbox Mechanism）：
  每个客户端维护一个信箱（NeighborInfoArrayList），存储收到的邻居模型。
  关键设计：
  1. 模型到达时存入信箱，无论接收方当前状态（训练中/空闲）
  2. 训练开始时（DFedAvg），从信箱中取出符合时间条件的模型进行聚合
  3. 同一邻居只保留最新版本（按 RecvTime 排序取最新）
  4. 聚合后删除已使用的模型，保证时效性

数据流：
  发送方: SenderInfo() → NeighborInfo 数据包
  接收方: ReceiverInfo() → 存入信箱(NeighborInfoArrayList)
  聚合时: GetValidNeighborInfo() → 筛选 + 删除已用模型
"""

import copy
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import List, Optional
import logging
import os


@dataclass(frozen=True)
class NeighborInfo:
    """
    邻居信息数据包，存储从邻居收到的模型相关信息

    :param ClientName: 发送方客户端名称
    :param DataNum: 发送方客户端的数据集大小（用于加权聚合）
    :param RecvTime: 接收时间（即发送方的训练完成时间 + 传输延迟）
    :param CommRound: 发送方的通信轮次
    :param Model: 发送方模型的深拷贝
    """
    ClientName: str
    DataNum: int
    RecvTime: float
    CommRound: int
    Model: nn.Module = field(compare=False, hash=False)

    def __post_init__(self):
        """验证数据包的有效性"""
        if self.DataNum <= 0:
            raise ValueError("Client {}'s data_num is not positive".format(self.ClientName))

    def NeighborInfoAbstract(self):
        """返回数据包的摘要信息（用于日志）"""
        return "ClientName: {}, DataNum: {}, RecvTime: {}, CommRound: {}".format(
            self.ClientName, self.DataNum, self.RecvTime, self.CommRound)


@dataclass
class NeighborInfoArray:
    """
    同一邻居客户端的多条信息列表，按 RecvTime 排序

    注意：同一客户端可能在不同轮次发送多个模型，全都存储在此数组中。
    聚合时（GetValidNeighborInfo）只保留最新（RecvTime 最大）的有效模型。
    """
    NeighborInfoList: List[NeighborInfo] = field(default_factory=list)

    def __post_init__(self):
        """确保列表按 RecvTime 排序"""
        self.NeighborInfoList.sort(key=lambda x: x.RecvTime)

    def NeighborInfoArrayAbstract(self):
        """返回数组的摘要信息（用于日志）"""
        return [neighborinfo.NeighborInfoAbstract() for neighborinfo in self.NeighborInfoList]


@dataclass(frozen=True)
class LogNeighborInfo:
    """
    日志用邻居信息，记录模型到达事件

    :param ClientName: 发送方客户端名称
    :param RecvTime: 接收时间
    :param CommRound: 通信轮次
    """
    ClientName: str
    RecvTime: float
    CommRound: int


class CommunicationSimulator:
    """
    通信模拟器基类
    
    实现信箱机制，管理邻居模型的接收、存储和检索。
    客户端类（Client）继承此类，获得通信能力。
    """

    def __init__(self):
        """初始化通信模拟器"""
        # 信箱：存储所有收到的邻居模型
        self._NeighborInfoArrayList: List[NeighborInfoArray] = []
        # 日志：记录所有模型到达事件
        self._LogNeighborInfoList: List[LogNeighborInfo] = []

    def SenderInfo(self, client_name: str, data_num: int, recv_time: float,
                   comm_round: int, model: nn.Module) -> NeighborInfo:
        """
        创建发送信息包

        :param client_name: 发送方客户端名称
        :param data_num: 发送方训练集大小
        :param recv_time: 接收/到达时间（训练完成时刻 + 传输延迟）
        :param comm_round: 发送方的通信轮次
        :param model: 发送方模型（会进行深拷贝）
        :return: NeighborInfo 数据包
        """
        return NeighborInfo(client_name, data_num, recv_time, comm_round,
                            copy.deepcopy(model))

    def ReceiverInfo(self, neighborinfo: NeighborInfo):
        """
        接收邻居信息包，存入信箱

        如果信箱中已有该客户端的信息，追加到末尾；否则新建一条记录。

        :param neighborinfo: 邻居信息数据包
        """
        for neighbor_info_array in self._NeighborInfoArrayList:
            if neighbor_info_array.NeighborInfoList[0].ClientName == neighborinfo.ClientName:
                # 追加到已有客户端的记录中，按 RecvTime 排序
                neighbor_info_array.NeighborInfoList.append(neighborinfo)
                neighbor_info_array.NeighborInfoList.sort(key=lambda x: x.RecvTime)
                return
        # 新客户端的首次接收
        self._NeighborInfoArrayList.append(NeighborInfoArray([neighborinfo]))
        self._LogNeighborInfoList.append(LogNeighborInfo(
            neighborinfo.ClientName, neighborinfo.RecvTime, neighborinfo.CommRound))

    def GetValidNeighborInfo(self, LocalStartTime: float) -> List[NeighborInfo]:
        """
        获取有效邻居信息并根据需要更新信箱

        筛选规则：
        1. 接收时间 <= 当前训练开始时间的模型为有效
        2. 同一邻居只保留最新（接收时间最大）的有效模型
        3. 已使用的模型从信箱中删除

        :param LocalStartTime: 当前客户端的训练开始时间
        :return: 有效邻居信息列表
        """
        # 收集所有接收时间 <= LocalStartTime 的模型
        valid_neighbor_info_array = []
        for neighbor_info_array in self._NeighborInfoArrayList:
            for neighbor_info in neighbor_info_array.NeighborInfoList:
                if neighbor_info.RecvTime <= LocalStartTime:
                    valid_neighbor_info_array.append(neighbor_info)
                else:
                    # 列表已按 RecvTime 排序，后面的都大于 LocalStartTime
                    break

        # 删除已使用的模型（保留 RecvTime > LocalStartTime 的模型）
        update_NeighborInfoArrayList = []
        for neighbor_info_array in self._NeighborInfoArrayList:
            temp = [info for info in neighbor_info_array.NeighborInfoList
                    if info.RecvTime > LocalStartTime]
            if len(temp) > 0:
                update_NeighborInfoArrayList.append(NeighborInfoArray(temp))
        self._NeighborInfoArrayList = update_NeighborInfoArrayList

        # 同一邻居只保留最新（RecvTime 最大）的有效模型
        valid_neighbor_info_array = sorted(
            valid_neighbor_info_array,
            key=lambda x: (x.ClientName, x.RecvTime),
            reverse=True
        )
        valid_neighbor_info_array = [
            valid_neighbor_info_array[i] for i in range(len(valid_neighbor_info_array))
            if (i == 0 or valid_neighbor_info_array[i].ClientName !=
                valid_neighbor_info_array[i - 1].ClientName)
        ]

        return valid_neighbor_info_array

    def GetLogNeighborInfoList(self) -> List[LogNeighborInfo]:
        """获取模型到达日志列表"""
        return self._LogNeighborInfoList