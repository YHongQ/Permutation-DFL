"""SVD 方法任务前实测标定。

每次 svd 任务开始前，对“当前配置对应的模型 + 数据集”实测：
  A = batch=128 一次本地训练步时间（fp32 SGD + CrossEntropyLoss）
  B = 一次完整模型 30% 截断 SVD 分解时间（torch.svd_lowrank）
并计算 ratio = B / A。

产物写入 <result_dir>/SVD_Calibration/：
  - measurement.json
  - SVD_calibration_report.md

仿真换算口径见报告与 estimate_svd_time()：
  C = 客户端本轮模拟本地训练总时间
  steps = ceil(D * R / 128)
  T_batch = C / steps
  T_svd = T_batch * (B / A) * clip(N(1, noise_std), noise_clip)
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import time
from datetime import datetime
from typing import Callable, Dict, Optional

import torch
from torch.utils.data import DataLoader

from src.data_loader import load_data
from src.models import init_model
from src.time_estimator import DEVICE_FREQUENCY, MODEL_FLOPS, MODEL_FLOPS_BY_DIM
from src.utils import assign_dataset

from .factors import decompose_state_dict

CALIBRATION_BATCH = 128


def _stats(values_ms):
    mean = statistics.mean(values_ms)
    return {
        "warmup": None,
        "repeat": len(values_ms),
        "mean_ms": mean,
        "median_ms": statistics.median(values_ms),
        "stdev_ms": statistics.pstdev(values_ms),
        "min_ms": min(values_ms),
        "max_ms": max(values_ms),
        "cv": statistics.pstdev(values_ms) / mean if mean else 0.0,
    }


def time_callable(fn: Callable[[], object], device: torch.device,
                  warmup: int, repeat: int) -> dict:
    """统一计时：CUDA 用 Event，CPU 用 perf_counter；返回毫秒统计。

    非默认 CUDA 设备（如 cuda:1）必须在该设备的 context 中创建/记录 Event，
    否则会出现 `RuntimeError: CUDA error: device not ready`。若 Event 计时仍
    失败，则退化为逐次 synchronize + perf_counter，保证标定不会因计时 API
    失败而中断任务。
    """
    if device.type == "cuda":
        torch.cuda.set_device(device)
        with torch.cuda.device(device):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize(device)
            try:
                starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
                ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
                for i in range(repeat):
                    starts[i].record()
                    fn()
                    ends[i].record()
                torch.cuda.synchronize(device)
                ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
            except RuntimeError:
                # Event 在当前驱动/设备上不可用时，使用同步墙钟计时兜底。
                ms = []
                for _ in range(repeat):
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    fn()
                    torch.cuda.synchronize(device)
                    ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        for _ in range(warmup):
            fn()
        ms = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            ms.append((time.perf_counter() - t0) * 1000.0)
    out = _stats(ms)
    out["warmup"] = warmup
    return out


def _environment(device: torch.device) -> dict:
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cpu_count": os.cpu_count(),
        "device": str(device),
        "device_type": device.type,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update({
            "device_name": props.name,
            "device_sm_count": props.multi_processor_count,
            "device_memory_gib": round(props.total_memory / 1024 ** 3, 2),
        })
    return info


def _flops_for(model_name: str, image_dim: int) -> float:
    key = (model_name, image_dim)
    if key in MODEL_FLOPS_BY_DIM:
        return float(MODEL_FLOPS_BY_DIM[key])
    return float(MODEL_FLOPS.get(model_name, 1e8))


def _write_report(out_dir: str, payload: dict):
    actual = payload["actual_measurement"]
    sim = payload["simulation_reference"]
    env = payload["environment"]
    lines = [
        "# SVD 任务前实测标定与仿真换算说明",
        "",
        "## 1. 本次标定范围",
        "",
        f"- 数据集：`{payload['dataset']}`（只加载该数据集）",
        f"- 模型：`{payload['model']}`（只实例化该模型）",
        f"- 标定 batch：`{payload['calibration_batch']}`",
        f"- 标定设备：`{payload['device']}`",
        f"- 数据目录：`{payload['data_dir']}`",
        f"- 实测时间：`{payload['timestamp']}`",
        "",
        "本标定在任务开始前执行，目的是把当前模型和当前设备上的",
        "“一次 batch128 本地训练”与“一次完整模型 30% 截断 SVD”做同机实测，",
        "得到比值 B/A 供仿真使用。标定不涉及多客户端通信。",
        "",
        "## 2. 当前模拟环境",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| Python | {env['python']} |",
        f"| PyTorch | {env['torch']} |",
        f"| CUDA available | {env['cuda_available']} |",
        f"| CUDA version | {env['cuda_version']} |",
        f"| CPU 核数 | {env['cpu_count']} |",
        f"| 计算设备 | {env['device']} |",
        f"| 设备名称 | {env.get('device_name', 'CPU')} |",
        "",
        "## 3. 实际测量情况",
        "",
        "| 量 | 含义 | 实测 median |",
        "|---|---|---:|",
        f"| A | batch={payload['calibration_batch']} 一次本地训练步（前向+反向+optimizer.step） | "
        f"{actual['train_batch128']['median_ms']:.6f} ms |",
        f"| B | 一次完整模型 30% 截断 SVD（torch.svd_lowrank, q=k+oversample） | "
        f"{actual['svd_lowrank']['median_ms']:.6f} ms |",
        f"| B/A | 一次 SVD 相当于多少个 batch128 训练步 | "
        f"{actual['svd_to_train_batch128_ratio']:.6f} |",
        "",
        f"计时口径：warmup={actual['train_batch128']['warmup']}/"
        f"{actual['svd_lowrank']['warmup']}，repeat={actual['train_batch128']['repeat']}/"
        f"{actual['svd_lowrank']['repeat']}，取 median。",
        "",
        "## 4. 仿真换算公式与方法",
        "",
        "设客户端 i 本轮模拟本地训练总时间为 C_i，实际执行的 batch128 训练步数为 steps_i：",
        "",
        "```text",
        "D_i     = 本轮本地样本数（子集构造开启时为实际筛选样本数）",
        "R_i     = 本轮本地 epoch 数（DSpodFL 下为 E_i(k)）",
        "steps_i = ceil(D_i * R_i / 128)",
        "T_batch_i = C_i / steps_i",
        "T_svd_i   = T_batch_i * (B / A) * clip(N(1, noise_std), noise_clip)",
        "```",
        "",
        "其中 C_i 由工程既有 FLOPs 频率模型给出：",
        "",
        "```text",
        "C_i = F_model * D_i * R_i / (f_i * heterogeneity_factor_i) / 32",
        "f_i = DEVICE_FREQUENCY[compute_level_i]",
        "```",
        "",
        "因此客户端计算能力越弱（f_i 或 heterogeneity_factor_i 越小），",
        "C_i 越大，T_batch_i 越大，换算出的 T_svd_i 也越长；",
        "设备异构对训练和分解同时生效。DSpodFL 中 v_i(k)=0 时 C_i=0，T_svd_i=0。",
        "",
        "## 5. 各设备等级的单步模拟时间（hetero=1.0）",
        "",
        f"模型 FLOPs（前向+反向，单样本）：`{sim['model_flops']:.3e}`",
        "",
        "| 设备等级 | 频率 (GHz) | 一次 batch128 本地训练模拟 | 一次 SVD 分解模拟 |",
        "|---|---:|---:|---:|",
    ]
    for level, row in sim["levels"].items():
        lines.append(
            f"| {level} | {row['freq_ghz']:.2f} | "
            f"{row['train_batch128_s']:.6f} s | {row['svd_s']:.6f} s |")
    lines += [
        "",
        f"客户端异构因子 h_i 会把上表两个时间同时乘以 `1/h_i`。",
        "",
        "## 6. 与通信时间的关系",
        "",
        "本标定和换算只改变训练后追加的 SVD 分解时间；",
        "通信时间模拟仍按完整模型大小与链路带宽计算，未使用因子大小。",
        "",
        "## 7. 近似说明",
        "",
        "U/S/V 直接逐元素加权平均未做符号/置换对齐，聚合还原为近似；",
        "这是当前方法已确认的口径。",
        "",
    ]
    with open(os.path.join(out_dir, "SVD_calibration_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def calibrate_svd(config: dict, result_dir: str,
                  device: Optional[torch.device] = None) -> dict:
    """实测当前模型/数据的 A、B，写入结果子目录并返回可注入 config 的 dict。"""
    system = config.get("system", {})
    client_cfg = config.get("client", {})
    svd_cfg = (config.get("svd", {}).get("params") or {})

    dataset = system["dataset"]
    model_name = system["model"]
    data_dir = system["data_dir"]
    seed = int(system.get("i_seed", 1114) or 1114)

    if device is None:
        device = torch.device(system.get("device", "cpu"))
    fallback_note = None
    if device.type == "cuda":
        cuda_ok = torch.cuda.is_available()
        if cuda_ok and device.index is not None:
            cuda_ok = device.index < torch.cuda.device_count()
        if not cuda_ok:
            fallback_note = "配置请求 CUDA，但当前进程不可用；标定回退到 CPU。"
            device = torch.device("cpu")
        else:
            # 确保后续 .to(device) 与 Event 计时都在同一张卡上。
            torch.cuda.set_device(device)

    num_class, image_dim, image_channel = assign_dataset(dataset)
    torch.manual_seed(seed)

    trainset, _ = load_data(
        dataset, data_dir, download=False,
        preload=bool(system.get("preload_data", True)))
    loader = DataLoader(trainset, batch_size=CALIBRATION_BATCH,
                        shuffle=False, num_workers=0)
    images, labels = next(iter(loader))
    images = images.to(device)
    labels = torch.as_tensor(labels).long().to(device)

    model = init_model(model_name, num_class, image_channel,
                       image_dim=image_dim).to(device)

    # A: batch128 一次本地训练步，口径与 client.train() / benchmark.py 一致
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(client_cfg.get("lr", 0.01)),
        momentum=float(client_cfg.get("momentum", 0.9)))
    loss_fn = torch.nn.CrossEntropyLoss()

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        out = model(images)
        loss = loss_fn(out, labels)
        loss.backward()
        optimizer.step()

    t_train = time_callable(train_step, device, warmup=2, repeat=5)

    # B: 一次完整模型 30% 截断 SVD，口径与 2026-12-09-SVD 报告一致
    lowrank_cfg = {
        "rank_ratio": float(svd_cfg.get("rank_ratio", 0.3)),
        "oversample": int(svd_cfg.get("oversample", 10)),
        "niter": int(svd_cfg.get("niter", 2)),
    }

    def svd_step():
        return decompose_state_dict(model, lowrank_cfg)

    t_svd = time_callable(svd_step, device, warmup=1, repeat=3)

    a_ms = float(t_train["median_ms"])
    b_ms = float(t_svd["median_ms"])
    if a_ms <= 0 or b_ms <= 0:
        raise RuntimeError(f"SVD 标定测量值非法: A={a_ms}, B={b_ms}")
    ratio = b_ms / a_ms

    flops = _flops_for(model_name, image_dim)
    levels = {}
    for level, freq in DEVICE_FREQUENCY.items():
        t_batch_s = flops * CALIBRATION_BATCH / (freq * 32.0)
        levels[level] = {
            "freq_ghz": freq / 1e9,
            "train_batch128_s": t_batch_s,
            "svd_s": t_batch_s * ratio,
        }

    out_dir = os.path.join(result_dir, "SVD_Calibration")
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "version": 1,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset,
        "model": model_name,
        "data_dir": data_dir,
        "calibration_batch": CALIBRATION_BATCH,
        "device": str(device),
        "environment": _environment(device),
        "fallback_note": fallback_note,
        "svd_params": lowrank_cfg,
        "actual_measurement": {
            "train_batch128": t_train,
            "svd_lowrank": t_svd,
            "svd_to_train_batch128_ratio": ratio,
        },
        "simulation_reference": {
            "model_flops": flops,
            "levels": levels,
            "formula": "T_svd_i = (C_i / ceil(D_i*R_i/128)) * (B/A) * clip(N(1,noise_std),noise_clip)",
        },
    }
    with open(os.path.join(out_dir, "measurement.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    _write_report(out_dir, payload)

    return {
        "train_batch128_median_ms": a_ms,
        "svd_lowrank_median_ms": b_ms,
        "svd_to_train_batch128_ratio": ratio,
        "calibration_batch": CALIBRATION_BATCH,
        "device": str(device),
        "artifact_dir": "SVD_Calibration",
        "fallback_note": fallback_note,
    }
