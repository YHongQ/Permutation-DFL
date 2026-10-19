# run_checkpoint_verify.py
"""断点恢复机制端到端验证 (test_mode 模拟, 无 GPU 可跑).

验证流程:
  阶段1 (异常中断保留):
    子进程运行实验 (周期性保存断点, 间隔 1s) → 出现 checkpoint.pt 后
    等待至少一次覆盖保存 → kill 子进程 (模拟异常中断) → 断言断点文件保留.
  阶段2 (恢复续跑 + 结束清理):
    --result-dir 同目录 --resume 恢复 → 断言:
      a) 恢复运行成功退出, 日志含断点恢复标记;
      b) 从断点续跑: 最终事件数超过断点值, 最终轮次达到 num_round;
      c) 指标 Excel 行数与采集次数一致 (训练/测试结果无缝衔接);
      d) 正常结束后 checkpoint/ 目录已自动清理 (缓存式效果).

用法:
    conda run --no-capture-output -n Py310 python run_checkpoint_verify.py
"""

import os
import re
import sys
import time
import shutil
import subprocess

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable  # 当前解释器 (Py310)
CONFIG = os.path.join("config", "config_checkpoint_verify.yaml")
RESULT_DIR = os.path.join(EXPERIMENT_DIR, "results", "checkpoint_verify")
CKPT_DIR = os.path.join(RESULT_DIR, "checkpoint")
CKPT_FILE = os.path.join(CKPT_DIR, "checkpoint.pt")

_CHECKS = []


def check(name: str, ok: bool, detail: str = ""):
    _CHECKS.append((name, bool(ok)))
    mark = "PASS" if ok else "FAIL"
    line = f"  [{mark}] {name}"
    if detail:
        line += f" | {detail}"
    print(line, flush=True)


def run_async(cmd, tag: str):
    """启动子进程, 输出重定向到文件 (不能用 PIPE: 日志量大, 不读会撑爆缓冲区死锁).

    子进程统一以 UTF-8 输出 (PYTHONIOENCODING), 避免 Windows 默认 GBK
    导致中文日志读回时乱码.
    """
    out_path = os.path.join(EXPERIMENT_DIR, f"verify_{tag}.log")
    fh = open(out_path, "w", encoding="utf-8", errors="replace")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(cmd, cwd=EXPERIMENT_DIR, stdout=fh,
                            stderr=subprocess.STDOUT, env=env)
    fh.close()
    proc.verify_out_path = out_path
    return proc


def read_proc_output(proc) -> str:
    try:
        with open(proc.verify_out_path, "r", encoding="utf-8",
                  errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def wait_for(path: str, timeout: float = 180.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if os.path.exists(path):
            return True
        time.sleep(0.3)
    return False


def wait_for_mtime_change(path: str, old_mtime: float, timeout: float = 30.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if os.path.getmtime(path) != old_mtime:
                return True
        except OSError:
            return False
        time.sleep(0.3)
    return False


def phase1_run_and_kill():
    """阶段1: 运行 → 产生周期快照 → kill (异常中断) → 断言保留."""
    print("\n===== 阶段1: 周期快照 + 异常中断保留 =====", flush=True)
    if os.path.isdir(RESULT_DIR):
        shutil.rmtree(RESULT_DIR, ignore_errors=True)

    cmd = [PY, "run_experiment.py", "--config", CONFIG,
           "--result-dir", RESULT_DIR, "--checkpoint-interval", "3"]
    proc = run_async(cmd, "phase1")
    try:
        if not wait_for(CKPT_FILE, timeout=180):
            proc.kill()
            out = read_proc_output(proc)
            check("阶段1: 周期快照已生成", False,
                  f"180s 内未出现 {CKPT_FILE}; 输出尾部: ...{out[-800:]}")
            return None
        check("阶段1: 周期快照已生成", True, CKPT_FILE)

        mtime1 = os.path.getmtime(CKPT_FILE)
        overwritten = wait_for_mtime_change(CKPT_FILE, mtime1, timeout=30)
        check("阶段1: 周期性覆盖保存 (旧快照被覆盖)", overwritten)

        # 读取断点内容, 供阶段2 对比
        import torch
        state = torch.load(CKPT_FILE, map_location="cpu", weights_only=False)
        saved_events = int(state["event_count"])
        saved_rounds = max(int(c["communication_round"]) for c in state["clients"])
        print(f"  [info] 断点状态: 事件数={saved_events}, "
              f"最大轮次={saved_rounds}, 待处理事件={len(state['events'])}",
              flush=True)

        # 模拟异常中断: 直接 kill (不走 KeyboardInterrupt 路径)
        proc.kill()
        proc.wait(timeout=30)
        time.sleep(0.5)
        check("阶段1: 异常中断 (kill) 后断点文件保留", os.path.exists(CKPT_FILE))
        return {"event_count": saved_events, "max_round": saved_rounds}
    finally:
        if proc.poll() is None:
            proc.kill()


def phase2_resume(saved):
    """阶段2: 恢复续跑 → 断言续跑正确 + 正常结束清理断点."""
    print("\n===== 阶段2: --resume 恢复续跑 + 结束清理 =====", flush=True)
    cmd = [PY, "run_experiment.py", "--result-dir", RESULT_DIR, "--resume"]
    proc = run_async(cmd, "phase2")
    try:
        proc.wait(timeout=600)
        out = read_proc_output(proc)
    except subprocess.TimeoutExpired:
        proc.kill()
        out = read_proc_output(proc)
        check("阶段2: 恢复运行在 600s 内完成", False)
        return
    check("阶段2: 恢复运行成功退出 (returncode=0)", proc.returncode == 0,
          f"returncode={proc.returncode}")
    if proc.returncode != 0:
        print(f"  [info] 阶段2 输出尾部:\n{out[-1500:]}", flush=True)
    check("阶段2: 日志含断点恢复标记", "断点已恢复" in out)

    # 从 stdout 摘要解析最终事件数
    m = re.search(r"总事件数:\s*(\d+)", out)
    final_events = int(m.group(1)) if m else -1
    check("阶段2: 从断点续跑 (最终事件数超过断点值)",
          final_events > saved["event_count"],
          f"断点={saved['event_count']} → 最终={final_events}")

    # 结果摘要: 最终轮次应达到 num_round (60)
    import yaml
    summary_path = os.path.join(RESULT_DIR, "CarryLog", "results_summary.yaml")
    max_round = None
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = yaml.safe_load(f) or {}
        max_round = summary.get("max_round_done")
        collect_count = summary.get("collect_count")
        check("阶段2: 最终轮次达到 num_round (4)",
              max_round is not None and int(max_round) >= 4,
              f"max_round_done={max_round}")

        # 指标 Excel 行数 == 采集次数 + 表头 (证明采集无缝衔接, 无重复/丢失)
        metrics_path = os.path.join(RESULT_DIR, "CarryLog", "client_metrics.xlsx")
        if os.path.exists(metrics_path) and collect_count is not None:
            from openpyxl import load_workbook
            wb = load_workbook(metrics_path, read_only=True)
            ws = wb["Accuracy"]
            rows = ws.max_row - 1  # 减去表头
            wb.close()
            check("阶段2: 指标 Excel 行数与采集次数一致 (结果无缝衔接)",
                  rows == int(collect_count),
                  f"Accuracy 行数={rows}, collect_count={collect_count}")
    else:
        check("阶段2: results_summary.yaml 存在", False, summary_path)

    # 正常结束 → 断点目录自动清理
    check("阶段2: 正常结束后 checkpoint/ 已自动清理",
          not os.path.exists(CKPT_DIR))


def main():
    # Windows 控制台默认 GBK: 子进程输出含不可编码字符时打印会崩, 切到 utf-8
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("=" * 70)
    print("断点恢复机制端到端验证 (test_mode 模拟, 无 GPU)")
    print(f"  输出目录: {RESULT_DIR}")
    print(f"  解释器:   {PY}")
    print("=" * 70)

    saved = phase1_run_and_kill()
    if saved is None:
        _print_result()
        return
    phase2_resume(saved)
    _print_result()


def _print_result():
    failed = [name for name, ok in _CHECKS if not ok]
    print("\n" + "=" * 70)
    if failed:
        print(f"验证结果: FAIL ({len(failed)}/{len(_CHECKS)} 项未通过)")
        for name in failed:
            print(f"  - {name}")
        sys.exit(1)
    print(f"验证结果: PASS (全部 {len(_CHECKS)} 项通过)")
    print("=" * 70)


if __name__ == "__main__":
    main()
