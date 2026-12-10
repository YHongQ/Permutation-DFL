"""SVD 实测标定工具（手动重测用，run_experiment 启动时不再调用）。

如需重测固定倍率，可对“当前配置对应的模型 + 数据集”实测：
  A = batch=128 一次本地训练步时间（fp32 SGD + CrossEntropyLoss）
  B = 一次完整模型 30% 截断 SVD 分解时间（torch.svd_lowrank）
并计算 ratio = B / A，再更新 config/config_svd.yaml 的 time_ratio。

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
import subprocess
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

DEFAULT_BENCHMARK = {
    "warmup_train": 10,
    "discard_first_train": 5,
    "repeat_train": 50,
    "warmup_svd": 3,
    "discard_first_svd": 2,
    "repeat_svd": 20,
    "max_cv": 0.25,
    "retries": 2,
    "gpu_idle_util_percent": 10.0,
    "gpu_idle_memory_mib": 512.0,
    "gpu_idle_timeout_s": 30.0,
    # 忙时策略：abort=无法确认独占则中止；warn_and_continue=告警后继续。
    "gpu_busy_policy": "abort",
    # 配置卡忙时自动改用其他已确认空闲的 GPU；全程只读 nvidia-smi，不终止进程。
    "allow_idle_gpu_selection": True,
    # 如需限定为与配置卡同型号，改为 true。
    "gpu_require_same_model": False,
    # 旧配置别名：未显式设置 gpu_busy_policy 时，true 等价于 abort。
    "strict_gpu_idle": True,
}

VALID_GPU_BUSY_POLICIES = ("abort", "warn_and_continue")


def _stats(values_ms, warmup, discard_first, attempt, max_cv):
    mean = statistics.mean(values_ms)
    cv = statistics.pstdev(values_ms) / mean if mean else 0.0
    return {
        "warmup": warmup,
        "discard_first": discard_first,
        "repeat": len(values_ms),
        "mean_ms": mean,
        "median_ms": statistics.median(values_ms),
        "stdev_ms": statistics.pstdev(values_ms),
        "min_ms": min(values_ms),
        "max_ms": max(values_ms),
        "cv": cv,
        "stable": cv <= float(max_cv),
        "attempt": attempt,
        "samples_ms": [round(float(v), 6) for v in values_ms],
    }


def time_callable(fn: Callable[[], object], device: torch.device,
                  warmup: int, repeat: int, discard_first: int = 0,
                  max_cv: float = 0.25, retries: int = 0) -> dict:
    """稳定计时：跳过启动/冷启动，多次采样，CV 过高则追加 warmup 重测。

    - warmup：预热 kernel/clock；
    - discard_first：额外执行但不计时，专门跳过首批冷启动样本；
    - repeat：正式采样次数；
    - max_cv/retries：变异系数超限时加倍 warmup 复测，最多 retries 次。
    CUDA 计时在目标设备 context 中创建 Event；Event 不可用时退化为逐次
    synchronize + perf_counter。
    """
    warmup = max(0, int(warmup))
    repeat = max(1, int(repeat))
    discard_first = max(0, int(discard_first))
    retries = max(0, int(retries))
    current_warmup = warmup

    for attempt in range(retries + 1):
        if device.type == "cuda":
            torch.cuda.set_device(device)
            with torch.cuda.device(device):
                # 启动/冷启动阶段全部跳过，不进入统计样本。
                for _ in range(current_warmup + discard_first):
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
                    ms = []
                    for _ in range(repeat):
                        torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        fn()
                        torch.cuda.synchronize(device)
                        ms.append((time.perf_counter() - t0) * 1000.0)
        else:
            for _ in range(current_warmup + discard_first):
                fn()
            ms = []
            for _ in range(repeat):
                t0 = time.perf_counter()
                fn()
                ms.append((time.perf_counter() - t0) * 1000.0)

        out = _stats(ms, current_warmup, discard_first, attempt, max_cv)
        if out["stable"] or attempt >= retries:
            return out
        current_warmup = max(current_warmup * 2, current_warmup + 5)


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


def _to_float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _nvidia_smi(args):
    try:
        out = subprocess.run(["nvidia-smi"] + list(args), capture_output=True,
                             text=True, timeout=5)
        if out.returncode != 0:
            return {"ok": False, "error": out.stderr.strip() or "nvidia-smi 失败"}
        return {"ok": True, "stdout": out.stdout.strip()}
    except Exception as exc:  # nvidia-smi 不存在或沙箱限制
        return {"ok": False, "error": str(exc)}


def _gpu_snapshot(device: torch.device) -> dict:
    """读取目标 GPU 的利用率/显存/时钟与占用进程（尽力而为）。"""
    if device.type != "cuda":
        return {"available": False, "reason": "CPU device"}
    idx = device.index if device.index is not None else 0
    query = ("name,utilization.gpu,memory.used,memory.total,clocks.sm,"
             "clocks.max.sm,temperature.gpu,power.draw")
    result = _nvidia_smi([f"--id={idx}", f"--query-gpu={query}",
                          "--format=csv,noheader,nounits"])
    snap = {"available": result["ok"], "index": idx, "error": result.get("error")}
    if result["ok"] and result["stdout"]:
        parts = [p.strip() for p in result["stdout"].splitlines()[0].split(",")]
        snap["name"] = parts[0]
        keys = ["utilization.gpu", "memory.used", "memory.total",
                "clocks.sm", "clocks.max.sm", "temperature.gpu", "power.draw"]
        snap.update({k: _to_float(v) for k, v in zip(keys, parts[1:])})

    apps_result = _nvidia_smi([f"--id={idx}",
                               "--query-compute-apps=pid,used_memory",
                               "--format=csv,noheader,nounits"])
    apps = []
    if apps_result["ok"] and apps_result["stdout"]:
        for line in apps_result["stdout"].splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                apps.append({"pid": int(parts[0]) if parts[0].isdigit() else parts[0],
                             "used_memory_mib": _to_float(parts[1])})
    snap["compute_apps"] = apps
    return snap


def _gpu_busy(snap: dict, bench: dict):
    util = float(snap.get("utilization.gpu") or 0.0)
    mem = float(snap.get("memory.used") or 0.0)
    app_mem = sum(float(a.get("used_memory_mib") or 0.0)
                  for a in snap.get("compute_apps", []))
    metrics = {
        "utilization_percent": util,
        "memory_used_mib": mem,
        "compute_app_memory_mib": app_mem,
    }
    busy = (util > float(bench.get("gpu_idle_util_percent", 10.0))
            or mem > float(bench.get("gpu_idle_memory_mib", 512.0))
            or app_mem > float(bench.get("gpu_idle_memory_mib", 512.0)))
    return busy, metrics


def _gpu_busy_policy(bench: dict) -> str:
    """返回忙时策略；显式 gpu_busy_policy 优先，兼容旧 strict_gpu_idle。"""
    raw = bench.get("gpu_busy_policy")
    if raw is None:
        return "abort" if bool(bench.get("strict_gpu_idle", True)) else "warn_and_continue"
    policy = str(raw).strip().lower()
    if policy not in VALID_GPU_BUSY_POLICIES:
        raise ValueError(
            f"gpu_busy_policy 必须是 {VALID_GPU_BUSY_POLICIES} 之一, 实际: {raw}")
    return policy


def _annotate_snapshot(snap: dict, bench: dict) -> dict:
    busy, metrics = _gpu_busy(snap, bench)
    snap["busy"] = busy
    snap["busy_metrics"] = metrics
    snap["idle_verified"] = bool(snap.get("available")) and not busy
    return snap


def _cuda_candidates(requested: torch.device, bench: dict):
    """配置卡优先，其次按索引遍历其余可见 GPU；不做任何进程操作。"""
    if requested.type != "cuda":
        return [requested]
    count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    idx = requested.index if requested.index is not None else 0
    indices = [idx] + [i for i in range(count) if i != idx]
    return [torch.device("cuda", i) for i in indices if i < count]


def _select_calibration_device(requested: torch.device, bench: dict):
    """为标定选择已确认空闲的 GPU，返回 (device, selection_info)。

    - 只读 nvidia-smi，不终止任何进程；
    - 配置卡空闲时优先用配置卡，忙时按 allow_idle_gpu_selection 选空闲卡；
    - nvidia-smi 不可用或全部忙时按 gpu_busy_policy 中止/告警；
    - 等待阶段同样会在任一 GPU 变为空闲时立即返回。
    """
    policy = _gpu_busy_policy(bench)
    allow_alt = bool(bench.get("allow_idle_gpu_selection", True))
    require_same = bool(bench.get("gpu_require_same_model", False))
    info = {
        "policy": policy,
        "requested_device": str(requested),
        "allow_idle_gpu_selection": allow_alt,
        "require_same_model": require_same,
        "waited_seconds": 0.0,
        "snapshots": {},
        "note": None,
    }
    if requested.type != "cuda":
        info.update({"selected_device": str(requested), "selection": "cpu",
                     "idle_verified": True})
        return requested, info

    candidates = _cuda_candidates(requested, bench)
    if not candidates:
        info.update({"selected_device": str(requested),
                     "selection": "cuda_unavailable", "idle_verified": False,
                     "note": "无可用 CUDA 设备，标定将回退 CPU。"})
        return requested, info
    requested_dev = candidates[0]

    def _scan():
        snaps = {}
        for dev in candidates:
            snaps[str(dev)] = _annotate_snapshot(_gpu_snapshot(dev), bench)
        requested_snap = snaps[str(requested_dev)]
        chosen, reason, note = None, None, None
        if not requested_snap.get("available"):
            note = "nvidia-smi 不可用，无法确认标定设备是否独占。"
            if policy == "abort":
                raise RuntimeError(
                    f"{note} 配置请求 {requested_dev}；不终止其他进程。"
                    f"如需继续请设置 gpu_busy_policy=warn_and_continue")
        elif requested_snap.get("idle_verified"):
            chosen, reason = requested_dev, "requested_idle"
        elif allow_alt:
            base_name = requested_snap.get("name") if require_same else None
            for dev in candidates[1:]:
                candidate = snaps[str(dev)]
                if (candidate.get("idle_verified")
                        and (not require_same or candidate.get("name") == base_name)):
                    chosen, reason = dev, "requested_busy_idle_alternative"
                    note = (f"配置设备 {requested_dev} 忙，已自动改用空闲 {dev} 做标定；"
                            f"实验训练仍使用 {requested_dev}。全程未终止其他进程。")
                    break
        return snaps, chosen, reason, note

    started = time.monotonic()
    snaps, chosen, reason, note = _scan()
    timeout = max(0.0, float(bench.get("gpu_idle_timeout_s", 30.0)))
    while (chosen is None and note is None and timeout > 0
           and (time.monotonic() - started) < timeout):
        time.sleep(min(2.0, max(0.1, timeout - (time.monotonic() - started))))
        snaps, chosen, reason, note = _scan()

    info["waited_seconds"] = round(time.monotonic() - started, 2)
    info["snapshots"] = snaps
    if chosen is not None:
        info.update({"selected_device": str(chosen), "selection": reason,
                     "idle_verified": True, "note": note})
        return chosen, info

    if note is None:
        requested_snap = snaps[str(requested_dev)]
        detail = {
            "requested_busy": requested_snap.get("busy"),
            "busy_metrics": requested_snap.get("busy_metrics"),
            "compute_apps": requested_snap.get("compute_apps"),
            "idle_verified": requested_snap.get("idle_verified"),
        }
        if policy == "abort":
            raise RuntimeError(
                f"未找到可用于独占标定的空闲 GPU（配置请求 {requested_dev}）；"
                f"不终止其他进程。状态={detail}")
        note = (f"未找到空闲 GPU，按 gpu_busy_policy=warn_and_continue 在 "
                f"{requested_dev} 标定；A/B 可能受其他进程影响。状态={detail}")
        info["busy_detail"] = detail

    info.update({"selected_device": str(requested_dev),
                 "selection": "requested_busy_warn", "idle_verified": False,
                 "note": note})
    return requested_dev, info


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
        f"- 配置请求设备：`{payload.get('requested_device', payload['device'])}`",
        f"- 实际标定设备：`{payload['device']}`",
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
        "### GPU 干扰检查",
        "",
    ]
    gpu = payload.get("gpu_interference", {}) or {}
    selection = payload.get("gpu_selection", {}) or {}
    before = gpu.get("before", {}) or {}
    after = gpu.get("after", {}) or {}

    def _gpu_cell(snap, key, default="N/A"):
        val = snap.get(key, default)
        return default if val is None else str(val)

    is_cpu = env.get("device_type") != "cuda"
    verified_before = "N/A" if is_cpu else _gpu_cell(
        before, "idle_verified", selection.get("idle_verified", "N/A"))
    verified_after = "N/A" if is_cpu else _gpu_cell(after, "idle_verified", "N/A")

    lines += [
        "| 项 | 标定前 | 标定后 |",
        "|---|---|---|",
        f"| 配置请求设备 | {payload.get('requested_device', selection.get('requested_device', 'N/A'))} | - |",
        f"| 实际标定设备 | {selection.get('selected_device', payload['device'])} | - |",
        f"| GPU 选择方式 | {selection.get('selection', 'N/A')} | - |",
        f"| 忙时策略 | {selection.get('policy', 'N/A')} | - |",
        f"| 自动选择空闲卡 | {selection.get('allow_idle_gpu_selection', 'N/A')} | - |",
        f"| 要求同型号 GPU | {selection.get('require_same_model', 'N/A')} | - |",
        f"| nvidia-smi 可用 | {_gpu_cell(before, 'available')} | {_gpu_cell(after, 'available')} |",
        f"| GPU 名称 | {_gpu_cell(before, 'name')} | {_gpu_cell(after, 'name')} |",
        f"| GPU 利用率 (%) | {_gpu_cell(before, 'utilization.gpu')} | {_gpu_cell(after, 'utilization.gpu')} |",
        f"| 已用显存 (MiB) | {_gpu_cell(before, 'memory.used')} | {_gpu_cell(after, 'memory.used')} |",
        f"| SM 时钟 (MHz) | {_gpu_cell(before, 'clocks.sm')} | {_gpu_cell(after, 'clocks.sm')} |",
        f"| 其他计算进程数 | {len(before.get('compute_apps', []))} | {len(after.get('compute_apps', []))} |",
        f"| 等待空闲耗时 (s) | {_gpu_cell(before, 'waited_seconds', selection.get('waited_seconds', 0.0))} | - |",
        "| 已确认独占 | "
        f"{verified_before} | {verified_after} |",
        "",
    ]
    if selection.get("note"):
        lines += [f"> 注意：{selection['note']}", ""]
    lines += [
        "标定只读取 `nvidia-smi` 状态，不会终止任何进程。优先使用配置设备；"
        "配置设备忙时按 `benchmark.allow_idle_gpu_selection` 选择其他已确认空闲的 GPU，"
        "实验训练仍使用配置设备。若无法确认独占，默认 `benchmark.gpu_busy_policy=abort` "
        "中止标定；设为 `warn_and_continue` 时仅告警继续，此时 A/B 可能受影响。",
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
        "### 计时稳定性",
        "",
        "| 量 | warmup | 跳过冷启动 | 正式采样 | 重测次数 | CV | min / median / max (ms) | 稳定 |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for label, key in (("A 训练步", "train_batch128"), ("B 截断SVD", "svd_lowrank")):
        t = actual[key]
        lines.append(
            f"| {label} | {t['warmup']} | {t['discard_first']} | {t['repeat']} | "
            f"{t['attempt']} | {t['cv']:.4f} | "
            f"{t['min_ms']:.4f} / {t['median_ms']:.4f} / {t['max_ms']:.4f} | "
            f"{t['stable']} |")
    lines += [
        "",
        "说明：warmup 与跳过的冷启动样本均不进入统计；CV 超过 `benchmark.max_cv` "
        "时自动加倍 warmup 重测。所有正式样本保存在 `measurement.json` 的 "
        "`samples_ms` 中。",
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
    requested_device = device
    fallback_note = None
    if device.type == "cuda":
        cuda_ok = torch.cuda.is_available()
        if cuda_ok and device.index is not None:
            cuda_ok = device.index < torch.cuda.device_count()
        if not cuda_ok:
            fallback_note = "配置请求 CUDA，但当前进程不可用；标定回退到 CPU。"
            device = torch.device("cpu")

    bench = dict(DEFAULT_BENCHMARK)
    bench.update(svd_cfg.get("benchmark") or {})
    # 优先在已确认空闲的 GPU 上标定；只读 nvidia-smi，不终止任何进程。
    device, gpu_selection = _select_calibration_device(device, bench)
    if gpu_selection.get("note"):
        fallback_note = (fallback_note + " " if fallback_note else "") + gpu_selection["note"]
    if device.type == "cuda":
        # 确保后续 .to(device) 与 Event 计时都在选中的卡上。
        torch.cuda.set_device(device)
    gpu_before = gpu_selection.get("snapshots", {}).get(str(device)) or _gpu_snapshot(device)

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

    t_train = time_callable(
        train_step, device,
        warmup=int(bench["warmup_train"]),
        repeat=int(bench["repeat_train"]),
        discard_first=int(bench["discard_first_train"]),
        max_cv=float(bench["max_cv"]),
        retries=int(bench["retries"]),
    )

    # B: 一次完整模型 30% 截断 SVD，口径与 2026-12-09-SVD 报告一致
    lowrank_cfg = {
        "rank_ratio": float(svd_cfg.get("rank_ratio", 0.3)),
        "oversample": int(svd_cfg.get("oversample", 10)),
        "niter": int(svd_cfg.get("niter", 2)),
    }

    def svd_step():
        return decompose_state_dict(model, lowrank_cfg)

    t_svd = time_callable(
        svd_step, device,
        warmup=int(bench["warmup_svd"]),
        repeat=int(bench["repeat_svd"]),
        discard_first=int(bench["discard_first_svd"]),
        max_cv=float(bench["max_cv"]),
        retries=int(bench["retries"]),
    )

    gpu_after = _annotate_snapshot(_gpu_snapshot(device), bench)
    if device.type == "cuda":
        detail = {
            "busy": gpu_after.get("busy"),
            "busy_metrics": gpu_after.get("busy_metrics"),
            "compute_apps": gpu_after.get("compute_apps"),
            "idle_verified": gpu_after.get("idle_verified"),
        }
        if _gpu_busy_policy(bench) == "abort" and not gpu_after.get("idle_verified"):
            raise RuntimeError(
                f"标定结束后无法确认 {device} 独占，拒绝使用可能受污染的 A/B；"
                f"不终止其他进程。状态={detail}")
        if not gpu_after.get("idle_verified"):
            note = ("测量期间标定 GPU 出现其他负载或 nvidia-smi 不可用，A/B 可能受影响；"
                    f"状态={detail}")
            fallback_note = (fallback_note + " " if fallback_note else "") + note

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
        "requested_device": str(requested_device),
        "device": str(device),
        "environment": _environment(device),
        "benchmark_protocol": bench,
        "gpu_selection": gpu_selection,
        "gpu_interference": {"before": gpu_before, "after": gpu_after},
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
        "requested_device": str(requested_device),
        "device": str(device),
        "selection": gpu_selection.get("selection"),
        "artifact_dir": "SVD_Calibration",
        "fallback_note": fallback_note,
    }
