"""
记录模块 - 负责定时收集、实时写入Excel、可视化
==============================================
功能：
  1. 定时（间隔指定秒）从所有客户端收集损失和测试准确率
  2. 每次收集后立即写入Excel，防止意外中断导致数据丢失
  3. 收集对齐损失（L2对齐方法）或对齐结果（置换对齐方法）
  4. 计算并记录平均准确率和平均损失
  5. 模拟结束后生成可视化图表：
     - 所有客户端的准确率曲线（一张图）
     - 平均准确率曲线（一张图）
     - 所有客户端的损失曲线（一张图）
     - 所有客户端的对齐损失曲线（一张图，仅L2对齐方法）
"""

import copy
import sys
import os
from typing import List, Dict, Optional
from main_branch.client import Client
import logging
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns


class Record:
    """
    记录类，负责定时收集客户端指标、实时写入Excel、可视化

    工作流程：
      1. 初始化时设置收集间隔（record_interval）
      2. 模拟过程中定期调用 CollectMetrics(current_time)
      3. 每次收集后立即写入Excel（防止数据丢失）
      4. 模拟结束后调用 VisualizeResults() 生成图表
    """

    def __init__(self, ClientList: List[Client], OutputDir: str,
                 record_interval: float = 60.0, test_mode: bool = False,
                 alignment_method: str = "none") -> None:
        """
        初始化记录器

        :param ClientList: 客户端对象列表
        :param OutputDir: 输出目录
        :param record_interval: 收集间隔（秒），默认60秒
        :param test_mode: 是否为测试模式
        :param alignment_method: 对齐方法 ("permutation" / "l2_loss" / "none")
        """
        self._ClientList = ClientList
        self._OutputDir = OutputDir
        self._record_interval = record_interval
        self._test_mode = test_mode
        self._alignment_method = alignment_method
        if not os.path.exists(self._OutputDir):
            os.makedirs(self._OutputDir)

        # 收集时间戳
        self._timestamps: List[float] = []

        # 损失记录：{client_name: [loss1, loss2, ...]}
        self._client_loss: Dict[str, List[float]] = {}
        for client in self._ClientList:
            clientname = client.GetClientName()
            self._client_loss[clientname] = []

        # 准确率记录：{client_name: [accuracy1, accuracy2, ...]}
        self._client_accuracy: Dict[str, List[float]] = {}
        for client in self._ClientList:
            clientname = client.GetClientName()
            self._client_accuracy[clientname] = []

        # 对齐损失记录：{client_name: [align_loss1, align_loss2, ...]}（仅L2方法，Leader无）
        self._client_align_loss: Dict[str, List[float]] = {}
        for client in self._ClientList:
            clientname = client.GetClientName()
            self._client_align_loss[clientname] = []

        # 平均指标
        self._avg_accuracy: List[float] = []
        self._avg_loss: List[float] = []
        self._avg_align_loss: List[float] = []  # 平均对齐损失

        # Excel 输出路径
        self._metrics_excel_path = os.path.join(self._OutputDir, "client_metrics.xlsx")
        self._align_excel_path = os.path.join(self._OutputDir, "alignment_metrics.xlsx")

        # 收集次数计数器
        self._collect_count = 0

        # 日志
        self.logger = logging.getLogger("Record")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            self.file_handler = logging.FileHandler(
                os.path.join(self._OutputDir, "RecordLog.log"), mode="a", encoding="utf-8"
            )
            self.formatter = logging.Formatter(
                "%(asctime)s - [%(Tag)s] - %(message)s"
            )
            self.file_handler.setFormatter(self.formatter)
            self.logger.addHandler(self.file_handler)

    def _get_client_last_loss(self, client: Client) -> float:
        """
        获取客户端最近一轮的训练损失

        :param client: 客户端对象
        :return: 最近一轮的损失值（无记录时返回0.0）
        """
        round_loss, _ = client.GetClientRoundLoss()
        if len(round_loss) > 0:
            return round_loss[-1]
        return 0.0

    def _get_client_accuracy(self, client: Client) -> float:
        """
        获取客户端当前模型的测试准确率

        :param client: 客户端对象
        :return: 测试准确率（测试模式下返回0.0）
        """
        if self._test_mode:
            return 0.0
        return client.test()

    def _get_client_align_loss(self, client: Client) -> float:
        """
        获取客户端最近一轮的对齐损失/对齐分数

        - L2方法：从训练时记录的 _alignment_loss_history 中获取最新值
        - 置换方法：从 _alignment_scores_history 中获取最新对齐分数
        - Leader客户端：始终返回0.0

        :param client: 客户端对象
        :return: 最近一轮的对齐损失/分数值（无记录时返回0.0）
        """
        if client.IsLeader():
            return 0.0
        # L2方法：取对齐损失
        align_history = client.GetAlignmentLossHistory()
        if len(align_history) > 0:
            return align_history[-1]
        # 置换方法：取对齐分数（分数越高越好，这里取负值以便与损失统一）
        scores_history = client.GetAlignmentScoresHistory()
        if len(scores_history) > 0:
            return scores_history[-1]  # 返回对齐分数
        return 0.0

    def CollectMetrics(self, current_time: float):
        """
        定时收集所有客户端的损失、准确率和对齐损失，立即写入Excel

        每次收集：
        1. 遍历所有客户端，获取最新损失和测试准确率
        2. 收集对齐损失（L2方法）或对齐历史（置换方法）
        3. 计算平均准确率、平均损失和平均对齐损失
        4. 立即写入Excel（防止意外中断数据丢失）

        :param current_time: 当前模拟时间
        """
        self._timestamps.append(current_time)
        avg_acc = 0.0
        avg_loss = 0.0
        avg_align_loss = 0.0
        client_count = len(self._ClientList)

        for client in self._ClientList:
            clientname = client.GetClientName()

            # 收集损失
            loss = self._get_client_last_loss(client)
            self._client_loss[clientname].append(loss)
            avg_loss += loss

            # 收集准确率
            accuracy = self._get_client_accuracy(client)
            self._client_accuracy[clientname].append(accuracy)
            avg_acc += accuracy

            # 收集对齐损失（仅L2方法，非Leader客户端）
            align_loss = self._get_client_align_loss(client)
            self._client_align_loss[clientname].append(align_loss)
            avg_align_loss += align_loss

        # 计算平均
        avg_acc /= client_count
        avg_loss /= client_count
        avg_align_loss /= client_count
        self._avg_accuracy.append(avg_acc)
        self._avg_loss.append(avg_loss)
        self._avg_align_loss.append(avg_align_loss)

        self._collect_count += 1

        # 控制台输出
        align_str = ""
        if self._alignment_method != "none":
            align_str = f" | 平均对齐损失={avg_align_loss:.4f}"
        print(f"  [指标收集 #{self._collect_count}] Time={current_time:.2f}s | "
              f"平均损失={avg_loss:.4f} | 平均准确率={avg_acc:.4f}{align_str}")

        self.logger.info(
            f"📊 [指标收集 #{self._collect_count}] "
            f"Time={current_time:.2f}s | "
            f"平均损失={avg_loss:.4f} | "
            f"平均准确率={avg_acc:.4f} | "
            f"平均对齐损失={avg_align_loss:.4f} | "
            f"已写入Excel",
            extra={"Tag": "指标收集"}
        )

        # 立即写入Excel（防止意外中断导致数据丢失）
        self._write_to_excel()

    def _write_to_excel(self):
        """
        将当前收集的所有指标写入Excel文件

        包含Sheet：
        - "Loss": 时间 + 各客户端损失 + 平均损失
        - "Accuracy": 时间 + 各客户端准确率 + 平均准确率
        - "Alignment": 时间 + 各客户端对齐指标 + 平均对齐（仅对齐方法启用时）
        """
        # 构建损失 DataFrame
        loss_data = {"Time": self._timestamps}
        for clientname in self._client_loss:
            loss_data[clientname + "_Loss"] = self._client_loss[clientname]
        loss_data["AvgLoss"] = self._avg_loss
        df_loss = pd.DataFrame(loss_data)

        # 构建准确率 DataFrame
        acc_data = {"Time": self._timestamps}
        for clientname in self._client_accuracy:
            acc_data[clientname + "_Accuracy"] = self._client_accuracy[clientname]
        acc_data["AvgAccuracy"] = self._avg_accuracy
        df_acc = pd.DataFrame(acc_data)

        # 写入Excel（多个Sheet）
        with pd.ExcelWriter(self._metrics_excel_path, engine="openpyxl") as writer:
            df_loss.to_excel(writer, sheet_name="Loss", index=False)
            df_acc.to_excel(writer, sheet_name="Accuracy", index=False)

            # 对齐损失Sheet（仅当有对齐方法时写入）
            if self._alignment_method != "none":
                align_data = {"Time": self._timestamps}
                for clientname in self._client_align_loss:
                    align_data[clientname + "_AlignLoss"] = self._client_align_loss[clientname]
                align_data["AvgAlignLoss"] = self._avg_align_loss
                df_align = pd.DataFrame(align_data)
                df_align.to_excel(writer, sheet_name="Alignment", index=False)

        # 额外：将对齐损失单独保存到 alignment_metrics.xlsx
        if self._alignment_method != "none":
            align_data = {"Time": self._timestamps}
            for clientname in self._client_align_loss:
                align_data[clientname + "_AlignLoss"] = self._client_align_loss[clientname]
            align_data["AvgAlignLoss"] = self._avg_align_loss
            df_align = pd.DataFrame(align_data)
            df_align.to_excel(self._align_excel_path, index=False)

    def VisualizeResults(self):
        """
        模拟结束后生成可视化图表：
        1. 所有客户端的准确率曲线（一张图）
        2. 平均准确率曲线（一张图）
        3. 所有客户端的损失曲线（一张图）
        4. 所有客户端的对齐损失曲线（一张图，仅L2对齐方法）
        """
        if len(self._timestamps) == 0:
            self.logger.warning("无数据可可视化", extra={"Tag": "可视化"})
            return

        # 设置 seaborn 样式
        sns.set_style("whitegrid")
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # ========== 图1：所有客户端的准确率曲线 ==========
        plt.figure(figsize=(14, 7))
        for clientname in self._client_accuracy:
            plt.plot(
                self._timestamps,
                self._client_accuracy[clientname],
                marker='o',
                markersize=3,
                linewidth=1.5,
                alpha=0.8,
                label=clientname
            )
        plt.xlabel("Time (s)", fontsize=12)
        plt.ylabel("Accuracy", fontsize=12)
        plt.title("All Clients Test Accuracy Over Time", fontsize=14)
        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
        plt.tight_layout()
        plt.savefig(
            os.path.join(self._OutputDir, "all_clients_accuracy.png"),
            dpi=150, bbox_inches='tight'
        )
        plt.close()
        self.logger.info("图表已保存: all_clients_accuracy.png", extra={"Tag": "可视化"})

        # ========== 图2：平均准确率曲线 ==========
        plt.figure(figsize=(10, 6))
        plt.plot(
            self._timestamps,
            self._avg_accuracy,
            marker='s',
            markersize=5,
            linewidth=2,
            color='#2E86AB',
            label='Average Accuracy'
        )
        plt.fill_between(
            self._timestamps, self._avg_accuracy,
            alpha=0.2, color='#2E86AB'
        )
        plt.xlabel("Time (s)", fontsize=12)
        plt.ylabel("Average Accuracy", fontsize=12)
        plt.title("Average Test Accuracy Over Time", fontsize=14)
        plt.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(
            os.path.join(self._OutputDir, "avg_accuracy.png"),
            dpi=150
        )
        plt.close()
        self.logger.info("图表已保存: avg_accuracy.png", extra={"Tag": "可视化"})

        # ========== 图3：所有客户端的损失曲线 ==========
        plt.figure(figsize=(14, 7))
        for clientname in self._client_loss:
            plt.plot(
                self._timestamps,
                self._client_loss[clientname],
                marker='.',
                markersize=3,
                linewidth=1.5,
                alpha=0.8,
                label=clientname
            )
        plt.xlabel("Time (s)", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.title("All Clients Training Loss Over Time", fontsize=14)
        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
        plt.tight_layout()
        plt.savefig(
            os.path.join(self._OutputDir, "all_clients_loss.png"),
            dpi=150, bbox_inches='tight'
        )
        plt.close()
        self.logger.info("图表已保存: all_clients_loss.png", extra={"Tag": "可视化"})

        # ========== 图4：对齐指标曲线（仅对齐方法启用时） ==========
        if self._alignment_method != "none":
            if self._alignment_method == "permutation":
                align_label = "Alignment Score"
            else:
                align_label = "Alignment Loss"
            plt.figure(figsize=(14, 7))
            for clientname in self._client_align_loss:
                plt.plot(
                    self._timestamps,
                    self._client_align_loss[clientname],
                    marker='.',
                    markersize=3,
                    linewidth=1.5,
                    alpha=0.8,
                    label=clientname
                )
            plt.xlabel("Time (s)", fontsize=12)
            plt.ylabel(align_label, fontsize=12)
            plt.title(f"All Clients {align_label} Over Time", fontsize=14)
            plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
            plt.tight_layout()
            plt.savefig(
                os.path.join(self._OutputDir, "all_clients_alignment.png"),
                dpi=150, bbox_inches='tight'
            )
            plt.close()
            self.logger.info("图表已保存: all_clients_alignment.png", extra={"Tag": "可视化"})

            # 平均对齐指标曲线
            plt.figure(figsize=(10, 6))
            plt.plot(
                self._timestamps,
                self._avg_align_loss,
                marker='s',
                markersize=5,
                linewidth=2,
                color='#D35400',
                label=f'Average {align_label}'
            )
            plt.fill_between(
                self._timestamps, self._avg_align_loss,
                alpha=0.2, color='#D35400'
            )
            plt.xlabel("Time (s)", fontsize=12)
            plt.ylabel(f"Average {align_label}", fontsize=12)
            plt.title(f"Average {align_label} Over Time", fontsize=14)
            plt.legend(fontsize=10)
            plt.tight_layout()
            plt.savefig(
                os.path.join(self._OutputDir, "avg_alignment.png"),
                dpi=150
            )
            plt.close()
            self.logger.info("图表已保存: avg_alignment.png", extra={"Tag": "可视化"})

        print(f"\n可视化结果已保存到: {self._OutputDir}")
        print(f"  - all_clients_accuracy.png")
        print(f"  - avg_accuracy.png")
        print(f"  - all_clients_loss.png")
        if self._alignment_method != "none":
            print(f"  - all_clients_alignment.png")
            print(f"  - avg_alignment.png")

    # ==================== 兼容旧接口（可选） ====================

    def WriterClientLoss(self, filename: str):
        """
        兼容旧接口：将所有客户端的损失值写入Excel文件
        """
        output_path = os.path.join(self._OutputDir, filename)
        df = pd.DataFrame()
        for client in self._ClientList:
            clientname = client.GetClientName()
            clientloss, clientroundtime = client.GetClientRoundLoss()
            newcolumnloss = pd.DataFrame({clientname + "_loss": clientloss})
            newcolumntime = pd.DataFrame({clientname + "_time": clientroundtime})
            df = pd.concat([df, newcolumnloss, newcolumntime], axis=1)
        df.index.name = "round"
        df.to_excel(output_path, index=True, header=True)
        print(f"Client Loss Recorded in {output_path}")

    def WriterClientTestAccuracy(self, filename: str):
        """
        兼容旧接口：将所有客户端的测试准确率写入Excel文件
        """
        if self._test_mode:
            print("[测试模式] 跳过测试准确率记录")
            return
        # 新接口已通过 CollectMetrics 实时写入，此处不再重复
        print(f"Client Test Accuracy already recorded in {self._metrics_excel_path}")