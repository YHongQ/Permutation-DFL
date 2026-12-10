# src/record.py
"""记录器模块 — 事件驱动采集 + 多 Sheet Excel + 可视化（对齐 Energy_DFL 风格）.

输出:
  CarryLog/client_metrics.xlsx
    - Sheet "Loss":     Time | {client_name}_Loss... | AvgLoss
    - Sheet "Accuracy": Time | {client_name}_Accuracy... | AvgAccuracy
  CarryLog/link_quality.xlsx         (首列 Time)
  CarryLog/communication_stats.xlsx  (首列 Time)
  CarryLog/round_time_detail.xlsx    (每轮每客户端训练/通信时间, 追加写入)
    - Sheet "RoundTime": Time | ClientID | ClientName | Round | TrainTime | SvdTime | SvdTrainRatio | CommTime | TotalTime | DspodflTransmissionTime
  CarryLog/client_timeline.xlsx      (每客户端时间线, 多 Sheet 追加写入)
    - Sheet "Client00000": Time | Event | Round | Duration | Detail
    - Sheet "Client00001": ...
  CarryLog/results_summary.yaml
  CarryLog/README.txt
  figures/
    - all_clients_loss.png           (所有客户端损失曲线)
    - all_clients_accuracy.png       (所有客户端准确率曲线)
    - avg_loss.png                   (平均损失曲线 + fill_between)
    - avg_accuracy.png               (平均准确率曲线 + fill_between)
"""

import os
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    sns.set_style("whitegrid")
    _HAS_SNS = True
except ImportError:
    _HAS_SNS = False
import time
import warnings
from typing import List, Dict, Any, Optional, Callable
from openpyxl import Workbook, load_workbook

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore", category=UserWarning, message=".*missing from font.*")


class Recorder:
    """事件驱动指标记录器（Excel + 可视化）."""

    def __init__(self, result_dir: str, num_clients: int, client_names: Optional[List[str]] = None):
        self.carry_dir = os.path.join(result_dir, "CarryLog")
        os.makedirs(self.carry_dir, exist_ok=True)
        self.fig_dir = os.path.join(result_dir, "figures")
        os.makedirs(self.fig_dir, exist_ok=True)
        self.num_clients = num_clients
        # 客户端名称列表（用于列命名，与 Energy_DFL 一致: Client00000 格式）
        if client_names is None:
            client_names = [f"Client{i:05d}" for i in range(num_clients)]
        self.client_names = client_names

        self._metrics_path = os.path.join(self.carry_dir, "client_metrics.xlsx")
        self._link_path = os.path.join(self.carry_dir, "link_quality.xlsx")
        self._comm_path = os.path.join(self.carry_dir, "communication_stats.xlsx")
        self._comm_volume_path = os.path.join(self.carry_dir, "communication_volume.xlsx")
        self._round_time_path = os.path.join(self.carry_dir, "round_time_detail.xlsx")
        self._timeline_path = os.path.join(self.carry_dir, "client_timeline.xlsx")

        self._init_metrics_workbook()
        self._init_workbook(self._link_path,
                            ["Time", "mean_Q", "min_Q", "max_Q", "good_ratio", "dropped_ratio"])
        self._init_workbook(self._comm_path,
                            ["Time", "sent", "dropped", "delivered", "delivery_rate"])
        # 通信量统计表 (采集时刻各客户端累计发送量, MB)
        vol_headers = ["Time"] + [f"{name}_MBSent" for name in client_names] + ["TotalMBSent"]
        self._init_workbook(self._comm_volume_path, vol_headers)
        # 每轮训练/通信时间详细表 (追加写入)
        self._init_workbook(self._round_time_path,
                            ["Time", "ClientID", "ClientName", "Round",
                             "TrainTime", "SvdTime", "SvdTrainRatio",
                             "CommTime", "TotalTime", "DspodflTransmissionTime"])
        # 客户端时间线表 (多 Sheet, 每个 Sheet 对应一个客户端, 追加写入)
        self._init_timeline_workbook()

        # 断点恢复健壮性: 记录各追加型工作簿的表头与重建函数.
        # 若运行被中断导致 .xlsx 写坏 (zip 损坏), _safe_load_workbook 会将其备份为
        # .corrupt.<ts>, 之后首个追加调用借此重建该工作簿, 避免恢复时崩溃.
        self._wb_headers = {
            self._link_path: ["Time", "mean_Q", "min_Q", "max_Q",
                              "good_ratio", "dropped_ratio"],
            self._comm_path: ["Time", "sent", "dropped", "delivered",
                              "delivery_rate"],
            self._comm_volume_path: (["Time"]
                                     + [f"{name}_MBSent" for name in self.client_names]
                                     + ["TotalMBSent"]),
            self._round_time_path: ["Time", "ClientID", "ClientName", "Round",
                                    "TrainTime", "SvdTime", "SvdTrainRatio",
                                    "CommTime", "TotalTime", "DspodflTransmissionTime"],
        }
        self._path_init: Dict[str, Callable[[], None]] = {
            self._link_path: lambda: self._init_workbook(
                self._link_path, self._wb_headers[self._link_path]),
            self._comm_path: lambda: self._init_workbook(
                self._comm_path, self._wb_headers[self._comm_path]),
            self._comm_volume_path: lambda: self._init_workbook(
                self._comm_volume_path, self._wb_headers[self._comm_volume_path]),
            self._round_time_path: lambda: self._init_workbook(
                self._round_time_path, self._wb_headers[self._round_time_path]),
            self._metrics_path: self._init_metrics_workbook,
            self._timeline_path: self._init_timeline_workbook,
        }

        self.comm_stats = {"total_sent": 0, "total_dropped": 0, "total_delivered": 0}
        self.collect_count = 0
        self._interval_sent = 0
        self._interval_dropped = 0
        self._interval_delivered = 0

        # 内存缓存（用于可视化）
        self._timestamps: List[float] = []
        self._avg_loss: List[float] = []
        self._avg_acc: List[float] = []
        self._client_loss: Dict[str, List[float]] = {name: [] for name in self.client_names}
        self._client_acc: Dict[str, List[float]] = {name: [] for name in self.client_names}

        # 历史平均最大准确率追踪
        self._best_avg_acc: float = 0.0
        self._best_avg_acc_time: float = 0.0

    def _init_metrics_workbook(self):
        """初始化 client_metrics.xlsx: Loss / Accuracy 两个 Sheet.

        列命名遵循 Energy_DFL 风格: {client_name}_Loss, {client_name}_Accuracy, AvgLoss, AvgAccuracy
        """
        if os.path.exists(self._metrics_path):
            return
        wb = Workbook()
        # Loss Sheet
        ws_loss = wb.active
        ws_loss.title = "Loss"
        loss_headers = ["Time"] + [f"{name}_Loss" for name in self.client_names] + ["AvgLoss"]
        ws_loss.append(loss_headers)
        # Accuracy Sheet
        ws_acc = wb.create_sheet("Accuracy")
        acc_headers = ["Time"] + [f"{name}_Accuracy" for name in self.client_names] + ["AvgAccuracy"]
        ws_acc.append(acc_headers)
        wb.save(self._metrics_path)

    def _init_workbook(self, path: str, headers: List[str]):
        if os.path.exists(path):
            return
        wb = Workbook()
        ws = wb.active
        ws.title = "data"
        ws.append(headers)
        wb.save(path)

    def _safe_load_workbook(self, path: str):
        """加载工作簿; 若文件损坏 (被中断写坏) 则备份为 .corrupt.<ts> 并返回 None.

        返回 None 时调用方应走重建逻辑, 避免恢复时因破损 .xlsx 崩溃.
        """
        try:
            return load_workbook(path)
        except Exception:
            try:
                if os.path.exists(path):
                    corrupt = f"{path}.corrupt_{int(time.time() * 1000)}"
                    os.replace(path, corrupt)
            except OSError:
                pass
            return None

    def _init_timeline_workbook(self):
        """初始化 client_timeline.xlsx: 每个客户端一个 Sheet (追加写入).

        断点恢复: 若既有文件被中断写坏, _safe_load_workbook 会备份并重建, 不崩溃.
        """
        if os.path.exists(self._timeline_path):
            wb = self._safe_load_workbook(self._timeline_path)
            if wb is not None:
                # 检查是否已包含所有客户端 Sheet
                for name in self.client_names:
                    if name not in wb.sheetnames:
                        ws = wb.create_sheet(name)
                        ws.append(["Time", "Event", "Round", "Duration", "Detail"])
                wb.save(self._timeline_path)
                return
            # 损坏已备份, 下面重新创建
        wb = Workbook()
        # 默认 Sheet 改名为第一个客户端
        first_ws = wb.active
        first_ws.title = self.client_names[0]
        first_ws.append(["Time", "Event", "Round", "Duration", "Detail"])
        for name in self.client_names[1:]:
            ws = wb.create_sheet(name)
            ws.append(["Time", "Event", "Round", "Duration", "Detail"])
        wb.save(self._timeline_path)

    def record_round_time(self, time: float, client_id: int, client_name: str,
                          round_num: int, train_time: float, comm_time: float,
                          dspodfl_transmission_time: float = 0.0,
                          svd_time: float = 0.0):
        """记录某客户端某轮的训练+通信时间 (追加写入 round_time_detail.xlsx).

        Args:
            time: 该轮完成时的仿真时间
            client_id: 客户端 ID
            client_name: 客户端名称
            round_num: 轮次 (0-based)
            train_time: 训练耗时 (秒)
            comm_time: 通信耗时 (秒, 所有邻居发送的总延迟)
            dspodfl_transmission_time: DSpodFL 归一化传输时间 (可选)
            svd_time: SVD 分解估计耗时 (秒), 计入本轮 TotalTime
        """
        total = train_time + svd_time + comm_time
        ratio = svd_time / train_time if train_time > 0 else 0.0
        row = [float(time), int(client_id), client_name, int(round_num),
               float(train_time), float(svd_time), float(ratio),
               float(comm_time), float(total),
               float(dspodfl_transmission_time)]
        self._append_row(self._round_time_path, row)

    def record_timeline(self, client_name: str, time: float, event: str,
                        round_num: int, duration: float, detail: str = ""):
        """记录客户端时间线事件 (追加写入 client_timeline.xlsx 对应 Sheet).

        Args:
            client_name: 客户端名称 (Sheet 名)
            time: 仿真时间
            event: 事件类型 (TRAIN_START/TRAIN_FINISH/MODEL_ARRIVE/COMM_SEND/COMM_DROP)
            round_num: 轮次
            duration: 持续时间 (秒)
            detail: 详细信息
        """
        row = [float(time), event, int(round_num), float(duration), detail]
        self._append_to_sheet(self._timeline_path, client_name, row)

    def accumulate_communication(self, sent: int, dropped: int, delivered: int):
        self._interval_sent += sent
        self._interval_dropped += dropped
        self._interval_delivered += delivered
        self.comm_stats["total_sent"] += sent
        self.comm_stats["total_dropped"] += dropped
        self.comm_stats["total_delivered"] += delivered

    def collect_metrics(self, time: float, client_losses: List[float],
                        client_accs: List[float], client_names: List[str],
                        comm_bytes: Optional[Dict[str, int]] = None):
        """采集一次全局快照, 立即写入 Excel（防止中断丢数据）."""
        self.collect_count += 1
        self._timestamps.append(time)

        mean_loss = float(np.mean(client_losses))
        max_loss = float(np.max(client_losses))
        min_loss = float(np.min(client_losses))

        # 写入 Loss Sheet: Time | client0_Loss | ... | AvgLoss
        loss_row = [float(time)] + [float(x) for x in client_losses] + [mean_loss]
        self._append_to_sheet(self._metrics_path, "Loss", loss_row)
        self._avg_loss.append(mean_loss)

        mean_acc = float(np.mean(client_accs))
        max_acc = float(np.max(client_accs))
        min_acc = float(np.min(client_accs))

        # 写入 Accuracy Sheet: Time | client0_Accuracy | ... | AvgAccuracy
        acc_row = [float(time)] + [float(x) for x in client_accs] + [mean_acc]
        self._append_to_sheet(self._metrics_path, "Accuracy", acc_row)
        self._avg_acc.append(mean_acc)

        # 更新历史平均最大准确率
        if mean_acc > self._best_avg_acc:
            self._best_avg_acc = mean_acc
            self._best_avg_acc_time = time

        # 缓存用于可视化
        for i, name in enumerate(client_names):
            self._client_loss[name].append(float(client_losses[i]))
            self._client_acc[name].append(float(client_accs[i]))

        # 通信量统计 (累计发送量, 转换为 MB)
        if comm_bytes is not None:
            MB_FACTOR = 1024 * 1024
            mb_list = [comm_bytes.get(name, 0) / MB_FACTOR for name in self.client_names]
            total_mb = sum(mb_list)
            vol_row = [float(time)] + mb_list + [total_mb]
            self._append_row(self._comm_volume_path, vol_row)

        # 通信统计
        sent = self._interval_sent
        dropped = self._interval_dropped
        delivered = self._interval_delivered
        rate = delivered / sent if sent > 0 else 0.0
        self._append_row(self._comm_path, [float(time), sent, dropped, delivered, float(rate)])
        self._interval_sent = 0
        self._interval_dropped = 0
        self._interval_delivered = 0

    def collect_initial_metrics(self, client_accs: List[float],
                                client_names: List[str]):
        """记录 T=0 (训练开始前) 的初始准确率, 仅写入 Accuracy Sheet.

        与 collect_metrics 的区别:
          - 训练尚未开始, 无损失值可记, 故不写 Loss Sheet (避免写入无意义的 0);
          - 尚无通信发生, 故不写通信量/通信统计/链路质量表;
          - 内存缓存中损失序列以 NaN 占位, 保持与 _timestamps 等长 (可视化对齐).

        效果: 准确率曲线从随机初始化的准确率 (约 1/num_class) 开始,
        而非第一次训练后采集的值.

        Args:
            client_accs: 各客户端 T=0 的测试准确率 (与 client_names 顺序一致)
            client_names: 客户端名称列表
        """
        if not client_accs:
            return
        t0 = 0.0
        self.collect_count += 1
        self._timestamps.append(t0)

        mean_acc = float(np.mean(client_accs))
        # 写入 Accuracy Sheet: Time | client0_Accuracy | ... | AvgAccuracy
        acc_row = [t0] + [float(x) for x in client_accs] + [mean_acc]
        self._append_to_sheet(self._metrics_path, "Accuracy", acc_row)
        self._avg_acc.append(mean_acc)

        # 损失序列以 NaN 占位 (T=0 无损失测量), 保持可视化时与 _timestamps 等长
        self._avg_loss.append(float("nan"))
        for i, name in enumerate(client_names):
            self._client_acc[name].append(float(client_accs[i]))
            self._client_loss[name].append(float("nan"))

        # 更新历史平均最大准确率 (T=0 通常不是最优, 但保持追踪逻辑一致)
        if mean_acc > self._best_avg_acc:
            self._best_avg_acc = mean_acc
            self._best_avg_acc_time = t0

    def get_state(self) -> dict:
        """序列化记录器内存态 (断点保存用).

        Excel 文件本身已在结果目录追加落盘 (恢复后继续追加写),
        此处仅保存内存缓存与计数器, 保证可视化曲线与采集节拍无缝衔接.
        """
        return {
            "collect_count": self.collect_count,
            "comm_stats": dict(self.comm_stats),
            "interval_sent": self._interval_sent,
            "interval_dropped": self._interval_dropped,
            "interval_delivered": self._interval_delivered,
            "timestamps": list(self._timestamps),
            "avg_loss": list(self._avg_loss),
            "avg_acc": list(self._avg_acc),
            "client_loss": {k: list(v) for k, v in self._client_loss.items()},
            "client_acc": {k: list(v) for k, v in self._client_acc.items()},
            "best_avg_acc": self._best_avg_acc,
            "best_avg_acc_time": self._best_avg_acc_time,
        }

    def load_state(self, state: dict):
        """从 get_state() 字典恢复记录器内存态 (断点恢复用).

        快照按固定间隔保存, 最后一次采集到快照之间可能又有采集写入 Excel;
        因此恢复时以磁盘 Excel 为准重建内存缓存 (采集计数/曲线/最优准确率),
        保证恢复后与断点前的记录严格无缝衔接 (见 _rebuild_memory_from_excel).
        """
        self.collect_count = int(state.get("collect_count", 0))
        self._interval_sent = int(state.get("interval_sent", 0))
        self._interval_dropped = int(state.get("interval_dropped", 0))
        self._interval_delivered = int(state.get("interval_delivered", 0))
        self._best_avg_acc = float(state.get("best_avg_acc", 0.0))
        self._best_avg_acc_time = float(state.get("best_avg_acc_time", 0.0))

        # 以磁盘 Excel 为准重建 (快照之后新增的采集也已落盘, 必须纳入)
        self._rebuild_memory_from_excel()

        # 通信总量: Excel 中已完成的各区间行求和 + 快照中尚未写入 Excel 的待定区间
        # (快照的 interval_* 不含其最后一次采集行, 与 Excel 行无重复计算)
        self.comm_stats = self._sum_comm_stats_from_excel()
        self.comm_stats["total_sent"] += self._interval_sent
        self.comm_stats["total_dropped"] += self._interval_dropped
        self.comm_stats["total_delivered"] += self._interval_delivered

    def _rebuild_memory_from_excel(self):
        """从 CarryLog Excel 重建采集内存缓存 (断点恢复用).

        - client_metrics.xlsx: Accuracy Sheet (含 T=0 初始行) 为准重建
          _timestamps/_avg_acc/_client_acc; Loss Sheet 行与 Accuracy 行
          (除去 T=0 初始行) 按顺序对齐, T=0 处损失以 NaN 占位;
        - collect_count 以 Excel 实际行数为准;
        - 历史平均最大准确率取 max(快照值, Excel 均值).
        """
        if not os.path.exists(self._metrics_path):
            return
        try:
            wb = load_workbook(self._metrics_path, read_only=True)
            try:
                if "Accuracy" not in wb.sheetnames:
                    return
                acc_rows = list(wb["Accuracy"].iter_rows(values_only=True))[1:]
                loss_rows = (list(wb["Loss"].iter_rows(values_only=True))[1:]
                             if "Loss" in wb.sheetnames else [])
            finally:
                wb.close()
        except Exception:
            return  # Excel 损坏/不可读时保留快照值, 不阻断恢复
        if not acc_rows:
            return

        self._timestamps = [float(r[0]) for r in acc_rows]
        self._avg_acc = [float(r[-1]) for r in acc_rows]
        # Loss Sheet 无 T=0 初始行, 前面以 NaN 占位对齐
        loss_offset = len(acc_rows) - len(loss_rows)
        self._avg_loss = ([float("nan")] * loss_offset +
                          [float(r[-1]) for r in loss_rows])
        self._client_acc = {name: [] for name in self.client_names}
        self._client_loss = {name: [] for name in self.client_names}
        for i, name in enumerate(self.client_names):
            self._client_acc[name] = [float(r[1 + i]) for r in acc_rows]
            self._client_loss[name] = ([float("nan")] * loss_offset +
                                       [float(r[1 + i]) for r in loss_rows])
        self.collect_count = len(acc_rows)

        # 历史平均最大准确率 (Excel 覆盖断点前全部采集, 不小于快照值)
        best_idx = max(range(len(self._avg_acc)),
                       key=lambda k: self._avg_acc[k])
        excel_best = self._avg_acc[best_idx]
        if excel_best >= self._best_avg_acc:
            self._best_avg_acc = excel_best
            self._best_avg_acc_time = self._timestamps[best_idx]

    def _sum_comm_stats_from_excel(self) -> dict:
        """从 communication_stats.xlsx 汇总累计通信统计 (断点恢复用)."""
        totals = {"total_sent": 0, "total_dropped": 0, "total_delivered": 0}
        if not os.path.exists(self._comm_path):
            return totals
        try:
            wb = load_workbook(self._comm_path, read_only=True)
            try:
                rows = list(wb.active.iter_rows(values_only=True))[1:]
            finally:
                wb.close()
        except Exception:
            return totals
        for r in rows:
            # 行格式: Time | sent | dropped | delivered | delivery_rate
            if r is None or len(r) < 4:
                continue
            for key, idx in (("total_sent", 1), ("total_dropped", 2),
                             ("total_delivered", 3)):
                try:
                    totals[key] += int(r[idx] or 0)
                except (TypeError, ValueError):
                    pass
        return totals

    def get_best_avg_acc(self) -> tuple:
        """返回 (历史平均最大准确率, 对应仿真时间)."""
        return self._best_avg_acc, self._best_avg_acc_time

    def log_link_quality(self, time: float, Q: np.ndarray, states: np.ndarray,
                         dropped_ratio: float = 0.0):
        flat = Q[Q > 0]
        mean_q = float(np.mean(flat)) if flat.size else 0.0
        min_q = float(np.min(flat)) if flat.size else 0.0
        max_q = float(np.max(flat)) if flat.size else 0.0
        good = np.sum(states == 'good')
        total = np.sum(states != '')
        good_ratio = float(good / total) if total > 0 else 0.0
        row = [float(time), mean_q, min_q, max_q, good_ratio, float(dropped_ratio)]
        self._append_row(self._link_path, row)

    def _append_to_sheet(self, path: str, sheet_name: str, row: List):
        wb = self._safe_load_workbook(path)
        if wb is None:
            # 文件损坏: 重建对应工作簿 (已备份原文件), 再加载
            init = self._path_init.get(path)
            if init is not None:
                init()
            wb = self._safe_load_workbook(path)
            if wb is None:
                return  # 极端情况: 重建失败则跳过本行, 不阻断训练
        if sheet_name not in wb.sheetnames:
            wb.create_sheet(sheet_name)
        ws = wb[sheet_name]
        ws.append(row)
        wb.save(path)

    def _append_row(self, path: str, row: List):
        wb = self._safe_load_workbook(path)
        if wb is None:
            # 文件损坏: 重建对应工作簿 (已备份原文件), 再加载
            init = self._path_init.get(path)
            if init is not None:
                init()
            wb = self._safe_load_workbook(path)
            if wb is None:
                return  # 极端情况: 重建失败则跳过本行, 不阻断训练
        ws = wb.active
        ws.append(row)
        wb.save(path)

    def finalize(self, summary: Dict[str, Any] = None):
        if summary is not None:
            with open(os.path.join(self.carry_dir, "results_summary.yaml"),
                      "w", encoding="utf-8") as f:
                yaml.dump(summary, f, allow_unicode=True, default_flow_style=False)
        self._write_readme(summary)

    def _write_readme(self, summary: Optional[Dict]):
        n = self.num_clients
        lines = ["=" * 70,
                 "PlanE 异步 DFL 模拟实验 - 结果说明",
                 "=" * 70,
                 "",
                 "采集机制: 事件驱动采集 (每次 TRAIN_FINISH 后做一次全局快照)",
                 "  Time 列记录仿真时间 (虚拟秒), 对应实际训练完成事件的时间点",
                 "  同一仿真时刻多个客户端完成时只采集一次 (去重)",
                 "  T=0 行: 任务开始前记录的初始准确率 (随机初始化, 仅 Accuracy Sheet)",
                 ""]
        if summary:
            lines.append("[实验摘要]")
            lines.append("-" * 50)
            for k, v in summary.items():
                lines.append(f"  {k}: {v}")
            lines.append("")
        lines += ["[文件清单]",
                  "-" * 70,
                  "CarryLog/client_metrics.xlsx",
                  f"  - Sheet 'Loss':     Time | {n} 个 {self.client_names[0]}_Loss ... | AvgLoss",
                  f"  - Sheet 'Accuracy': Time | {n} 个 {self.client_names[0]}_Accuracy ... | AvgAccuracy",
                  "CarryLog/link_quality.xlsx         (Time | mean_Q | min_Q | max_Q | good_ratio | dropped_ratio)",
                  "CarryLog/communication_stats.xlsx  (Time | sent | dropped | delivered | delivery_rate)",
                  "CarryLog/round_time_detail.xlsx    (Time | ClientID | ClientName | Round | TrainTime | SvdTime | SvdTrainRatio | CommTime | TotalTime | DspodflTransmissionTime)",
                  f"CarryLog/client_timeline.xlsx      ({n} 个 Sheet, 每客户端一个: Time | Event | Round | Duration | Detail)",
                  "CarryLog/results_summary.yaml",
                  "CarryLog/README.txt",
                  "",
                  "logs/                              (所有日志文件)",
                  "  - CarryLog.log                   (主执行日志)",
                  "  - RecordLog.log                  (指标采集日志)",
                  f"  - ClientLog/{self.client_names[0]}~{self.client_names[-1]}.log  (每客户端独立日志)",
                  "",
                  "figures/",
                  "  - all_clients_loss.png           (所有客户端损失曲线)",
                  "  - all_clients_accuracy.png        (所有客户端准确率曲线)",
                  "  - avg_loss.png                    (平均损失曲线 + fill_between)",
                  "  - avg_accuracy.png                (平均准确率曲线 + fill_between)",
                  "  - Distribution_Dirichlet_*.png    (数据分布热图, 仅非 test_mode)",
                  "  - Distribution_Bar_Dirichlet_*.png (数据分布堆积柱状图, 仅非 test_mode)",
                  "",
                  "=" * 70]
        with open(os.path.join(self.carry_dir, "README.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def visualize(self):
        """生成可视化图表（对齐 Energy_DFL VisualizeResults 风格）."""
        if not self._timestamps:
            return

        # ========== 图1: 所有客户端的准确率曲线 ==========
        plt.figure(figsize=(14, 7))
        for name in self._client_acc:
            plt.plot(self._timestamps, self._client_acc[name],
                     marker='o', markersize=3, linewidth=1.5, alpha=0.8, label=name)
        plt.xlabel("Time (s)", fontsize=12)
        plt.ylabel("Accuracy", fontsize=12)
        plt.title("All Clients Test Accuracy Over Time", fontsize=14)
        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.fig_dir, "all_clients_accuracy.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

        # ========== 图2: 平均准确率曲线（带 fill_between）==========
        plt.figure(figsize=(10, 6))
        plt.plot(self._timestamps, self._avg_acc,
                 marker='s', markersize=5, linewidth=2, color='#2E86AB',
                 label='Average Accuracy')
        plt.fill_between(self._timestamps, self._avg_acc,
                         alpha=0.2, color='#2E86AB')
        plt.xlabel("Time (s)", fontsize=12)
        plt.ylabel("Average Accuracy", fontsize=12)
        plt.title("Average Test Accuracy Over Time", fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.fig_dir, "avg_accuracy.png"), dpi=150)
        plt.close()

        # ========== 图3: 所有客户端的损失曲线 ==========
        plt.figure(figsize=(14, 7))
        for name in self._client_loss:
            plt.plot(self._timestamps, self._client_loss[name],
                     marker='.', markersize=3, linewidth=1.5, alpha=0.8, label=name)
        plt.xlabel("Time (s)", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.title("All Clients Training Loss Over Time", fontsize=14)
        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.fig_dir, "all_clients_loss.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

        # ========== 图4: 平均损失曲线（带 fill_between）==========
        plt.figure(figsize=(10, 6))
        plt.plot(self._timestamps, self._avg_loss,
                 marker='s', markersize=5, linewidth=2, color='#D35400',
                 label='Average Loss')
        plt.fill_between(self._timestamps, self._avg_loss,
                         alpha=0.2, color='#D35400')
        plt.xlabel("Time (s)", fontsize=12)
        plt.ylabel("Average Loss", fontsize=12)
        plt.title("Average Training Loss Over Time", fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.fig_dir, "avg_loss.png"), dpi=150)
        plt.close()

        print(f"[Record] 图表已保存: {self.fig_dir}")
        print(f"  - all_clients_accuracy.png")
        print(f"  - avg_accuracy.png")
        print(f"  - all_clients_loss.png")
        print(f"  - avg_loss.png")
