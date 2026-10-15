"""子集构造统计记录器 (仅真实样本筛选).

宽列表 Excel + 客户端日志比对.
"""

import os
from typing import Dict, Optional
import logging
from openpyxl import Workbook, load_workbook


class SubsetStatsRecorder:
    """记录每轮每个客户端的子集构造统计到 Excel."""

    def __init__(self, out_path: str, num_classes: int, logger: Optional[logging.Logger] = None):
        self._path = out_path
        self.K = num_classes
        self.logger = logger
        self._init_workbook()

    def _get_headers(self):
        return (
            ["Time", "Round", "ClientID", "rho", "D", "D_Select"]
            + [f"orig_{k}" for k in range(self.K)]
            + [f"sel_{k}" for k in range(self.K)]
            + ["total_real"]
        )

    def _init_workbook(self):
        if os.path.exists(self._path):
            return
        wb = Workbook()
        headers = self._get_headers()
        ws = wb.active
        ws.title = "summary"
        ws.append(headers)
        wb.save(self._path)

    def record(
        self,
        sheet_name: str,
        time: float,
        comm_round: int,
        client_id: int,
        ratios: Dict[str, float],
        stats: Dict,
    ) -> None:
        """记录一行统计.

        Args:
            sheet_name: 客户端名称 (作为 sheet 名)
            time: 仿真时间
            comm_round: 客户端本地通信轮次
            client_id: 客户端 ID
            ratios: {rho, D, D_select}
            stats: {k: {original, selected_real}, "_ratios": ...}
        """
        wb = load_workbook(self._path)
        if sheet_name not in wb.sheetnames:
            ws = wb.create_sheet(sheet_name)
            ws.append(self._get_headers())
        else:
            ws = wb[sheet_name]

        orig = [stats.get(k, {}).get("original", 0) for k in range(self.K)]
        sel = [stats.get(k, {}).get("selected_real", 0) for k in range(self.K)]
        total_real = sum(sel)

        row = [
            float(time), int(comm_round), int(client_id),
            float(ratios["rho"]),
            int(ratios["D"]), int(ratios["D_select"]),
        ] + orig + sel + [int(total_real)]
        ws.append(row)
        wb.save(self._path)

    def log_comparison(
        self,
        client_logger: logging.Logger,
        comm_round: int,
        stats: Dict,
    ) -> None:
        """输出客户端日志比对列表 (原始 vs 筛选)."""
        lines = [f"子集分布比对 (t={comm_round}):"]
        lines.append(f"  {'类':>3} | {'原始':>6} | {'筛选':>6}")
        lines.append(f"  {'---':>3}-+-{'---':>6}-+-{'---':>6}")
        for k in range(self.K):
            o = stats.get(k, {}).get("original", 0)
            s = stats.get(k, {}).get("selected_real", 0)
            lines.append(f"  {k:>3} | {o:>6} | {s:>6}")
        tot_o = sum(stats.get(k, {}).get("original", 0) for k in range(self.K))
        tot_s = sum(stats.get(k, {}).get("selected_real", 0) for k in range(self.K))
        lines.append(f"  {'合计':>3} | {tot_o:>6} | {tot_s:>6}")
        client_logger.info("\n".join(lines), extra={"tag": "子集分布比对"})
