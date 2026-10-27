# src/logger.py
"""日志模块（三层, 统一存放在 logs/ 子目录）.

目录结构:
  results/<timestamp>/
    ├── CarryLog/        # 仅 Excel + summary
    ├── logs/            # 所有日志文件
    │   ├── CarryLog.log       # 主执行日志
    │   ├── RecordLog.log      # 指标采集日志
    │   └── ClientLog/         # 每客户端独立日志
    │       ├── Client00000.log
    │       └── ...
    └── figures/

格式:
  - CarryLog:   时间 - [标签] - 消息
  - RecordLog:  时间 - [标签] - 消息
  - ClientLog:  时间 - ClientXXXXX - [标签] - 消息
"""

import os
import logging


def _get_logs_dir(result_dir: str) -> str:
    """获取日志根目录 (logs/), 不存在则创建."""
    logs_dir = os.path.join(result_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    return logs_dir


def setup_carry_logger(result_dir: str, file_enabled: bool = True) -> logging.Logger:
    """初始化 CarryLog 主执行日志.

    file_enabled=True  : 同时输出到 logs/CarryLog.log 文件与控制台;
    file_enabled=False : 仅输出到控制台, 不创建/写入 CarryLog.log 文件
                         (由日志开关 event_queue_log 控制, 关闭时减少磁盘写).
    """
    logs_dir = _get_logs_dir(result_dir)
    logger = logging.getLogger("CarryLog")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    fmt = logging.Formatter(
        "%(asctime)s - [%(tag)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if file_enabled:
        log_file = os.path.join(logs_dir, "CarryLog.log")
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


def setup_record_logger(result_dir: str) -> logging.Logger:
    """初始化 RecordLog 指标采集日志 (仅文件, 输出到 logs/RecordLog.log)."""
    logs_dir = _get_logs_dir(result_dir)
    logger = logging.getLogger("RecordLog")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    log_file = os.path.join(logs_dir, "RecordLog.log")
    fmt = logging.Formatter(
        "%(asctime)s - [%(tag)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def setup_client_logger(client_id: int, result_dir: str) -> logging.Logger:
    """初始化单个客户端日志 (输出到 logs/ClientLog/ClientXXXXX.log)."""
    logs_dir = _get_logs_dir(result_dir)
    client_dir = os.path.join(logs_dir, "ClientLog")
    os.makedirs(client_dir, exist_ok=True)
    client_name = f"Client{client_id:05d}"
    logger = logging.getLogger(client_name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    log_file = os.path.join(client_dir, f"{client_name}.log")
    fmt = logging.Formatter(
        f"%(asctime)s - {client_name} - [%(tag)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def get_null_logger(name: str) -> logging.Logger:
    """返回一个不写磁盘的空日志器 (NullHandler).

    用于日志输出开关关闭时, 替代每客户端日志器, 避免打开/写入 ClientLog 文件,
    从而减少任务过程中的磁盘 IO. 命名沿用 client_name 以保证与 carry 侧引用一致.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    return logger
