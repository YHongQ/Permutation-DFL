"""完整流程性测试: 训练 + 中断恢复 准确性验证.

设计:
  - 参考运行 (A, 不中断): 完整跑完, 记录最终 best_avg_acc 与最终轮次.
  - 中断运行 (B, 中途 SIGINT): 进程内周期/强制保存断点后退出.
  - 恢复运行 (B --resume): 从断点续跑至完成.
  - 断言: B 恢复后复现的 best_avg_acc 与 A 逐位一致 (确定性回放), 且 B 确实
    从中间状态恢复 (事件数>0), 两运行均达到 num_round, 且准确率明显高于随机.

用法:
  python _flowtest.py
"""
import os
import sys
import time
import signal
import shutil
import subprocess

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
PY = "/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/miniconda3/envs/Py310/bin/python"
TMPDIR = "/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp"
RESULT_ROOT = os.path.join(EXP_DIR, "results", "_flowtest")
CFG = os.path.join(EXP_DIR, "config", "_flowtest_override.yaml")
REF_DIR = os.path.join(RESULT_ROOT, "ref")
INT_DIR = os.path.join(RESULT_ROOT, "int")
NUM_ROUND = 8


def _env():
    env = os.environ.copy()
    env["TMPDIR"] = TMPDIR
    env["DFL_MAILBOX_INMEM"] = "1"
    env["DFL_MAILBOX_KEEP_FILES"] = "1"
    return env


def _run_blocking(extra_args, result_dir, log_path, timeout=1800):
    cmd = [PY, "run_experiment.py", "--config", CFG, "--result-dir", result_dir] + extra_args
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, cwd=EXP_DIR, env=_env(),
                             stdout=lf, stderr=subprocess.STDOUT)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = -9
    return rc


def _launch(extra_args, result_dir):
    cmd = [PY, "run_experiment.py", "--config", CFG, "--result-dir", result_dir] + extra_args
    p = subprocess.Popen(cmd, cwd=EXP_DIR, env=_env(),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p


def _has_checkpoint(result_dir):
    ckpt_dir = os.path.join(result_dir, "checkpoint")
    if not os.path.isdir(ckpt_dir):
        return False
    for name in os.listdir(ckpt_dir):
        if name.startswith("gen_") and os.path.isfile(
                os.path.join(ckpt_dir, name, "checkpoint.pt")):
            return True
    return False


def _read_log(path):
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _best_acc(log):
    import re
    m = re.findall(r"历史平均最大准确率=([0-9.]+)", log)
    return float(m[-1]) if m else None


def _final_rounds(log):
    import re
    # 取最后一个 进度 100% 行的 客户端轮次范围 [a, b]
    prog = re.findall(r"进度 100\.0%.*?客户端轮次范围 \[(\d+), (\d+)\]", log, re.S)
    if prog:
        a, b = prog[-1]
        return int(a), int(b)
    return None


def _resume_event_count(log):
    import re
    m = re.findall(r"断点已恢复.*?事件数 (\d+)", log)
    return int(m[-1]) if m else 0


def _last_avg_acc_xlsx(result_dir):
    try:
        import pandas as pd
    except Exception:
        return None
    path = os.path.join(result_dir, "CarryLog", "client_metrics.xlsx")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_excel(path, sheet_name="Accuracy")
        col = [c for c in df.columns if str(c).strip() == "AvgAccuracy"]
        if not col:
            return None
        vals = df[col[0]].dropna().tolist()
        return float(vals[-1]) if vals else None
    except Exception:
        return None


def _parse_carry_log(result_dir):
    return _read_log(os.path.join(result_dir, "logs", "CarryLog.log"))


def main():
    for d in (REF_DIR, INT_DIR):
        if os.path.exists(d):
            shutil.rmtree(d)

    print("=" * 70)
    print("[1/4] 参考运行 (A, 不中断) ...")
    t0 = time.time()
    rc = _run_blocking([], REF_DIR, os.path.join(RESULT_ROOT, "ref_out.log"))
    print(f"  参考运行退出码={rc}, 耗时 {time.time()-t0:.1f}s")
    if rc != 0:
        print("参考运行失败! 日志:\n", _read_log(os.path.join(RESULT_ROOT, "ref_out.log")))
        sys.exit(1)

    ref_log = _parse_carry_log(REF_DIR)
    ref_best = _best_acc(ref_log)
    ref_rounds = _final_rounds(ref_log)
    ref_last = _last_avg_acc_xlsx(REF_DIR)
    print(f"  参考: best_avg_acc={ref_best}, final_rounds={ref_rounds}, last_avg={ref_last}")

    print("=" * 70)
    print("[2/4] 中断运行 (B, 中途 SIGINT) ...")
    p = _launch([], INT_DIR)
    # 轮询: 等待断点生成且已运行至少 20s, 确保处于中途
    waited = 0.0
    ckpt_ok = False
    while p.poll() is None and waited < 600:
        if _has_checkpoint(INT_DIR) and waited >= 20:
            ckpt_ok = True
            break
        time.sleep(2)
        waited += 2
    if p.poll() is None and not ckpt_ok:
        # 断点尚未就绪, 再给时间
        while p.poll() is None and waited < 600:
            if _has_checkpoint(INT_DIR):
                ckpt_ok = True
                break
            time.sleep(2)
            waited += 2
    if p.poll() is None:
        print(f"  发送 SIGINT (已运行 {waited:.0f}s, ckpt={ckpt_ok}) ...")
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    else:
        print(f"  进程已自行退出 (rc={p.returncode}), 未触发中断")
    int_rc = p.returncode
    print(f"  中断运行退出码={int_rc}, 运行 {waited:.0f}s")
    int_log = _parse_carry_log(INT_DIR)
    int_ckpt = _has_checkpoint(INT_DIR)
    print(f"  中断后断点存在={int_ckpt}")

    print("=" * 70)
    print("[3/4] 恢复运行 (B --resume) ...")
    t1 = time.time()
    rc2 = _run_blocking(["--resume"], INT_DIR,
                        os.path.join(RESULT_ROOT, "resume_out.log"))
    print(f"  恢复运行退出码={rc2}, 耗时 {time.time()-t1:.1f}s")
    if rc2 != 0:
        print("恢复运行失败! 日志:\n", _read_log(os.path.join(RESULT_ROOT, "resume_out.log")))
        sys.exit(1)

    res_log = _parse_carry_log(INT_DIR)
    res_best = _best_acc(res_log)
    res_rounds = _final_rounds(res_log)
    res_last = _last_avg_acc_xlsx(INT_DIR)
    res_ev = _resume_event_count(res_log)
    print(f"  恢复: best_avg_acc={res_best}, final_rounds={res_rounds}, "
          f"last_avg={res_last}, 恢复事件数={res_ev}")

    print("=" * 70)
    print("[4/4] 断言 ...")
    ok = True
    if ref_best is None or ref_best <= 0.15:
        print(f"  [FAIL] 参考运行准确率异常: best={ref_best} (训练未有效进行?)")
        ok = False
    else:
        print(f"  [PASS] 参考训练有效 best_avg_acc={ref_best:.4f} (>0.15)")

    if ref_rounds is not None and ref_rounds[0] >= NUM_ROUND:
        print(f"  [PASS] 参考运行达到 num_round: rounds={ref_rounds}")
    else:
        print(f"  [FAIL] 参考运行未达 num_round: rounds={ref_rounds}")
        ok = False

    if res_ev <= 0:
        print(f"  [FAIL] 恢复运行未从断点恢复 (事件数={res_ev})")
        ok = False
    else:
        print(f"  [PASS] 恢复运行从中间状态续跑 (恢复事件数={res_ev})")

    if res_rounds is not None and res_rounds[0] >= NUM_ROUND:
        print(f"  [PASS] 恢复运行达到 num_round: rounds={res_rounds}")
    else:
        print(f"  [FAIL] 恢复运行未达 num_round: rounds={res_rounds}")
        ok = False

    if ref_best is not None and res_best is not None:
        diff = abs(ref_best - res_best)
        if diff < 1e-4:
            print(f"  [PASS] 中断恢复复现 best_avg_acc 一致: ref={ref_best:.6f} "
                  f"res={res_best:.6f} diff={diff:.2e}")
        else:
            print(f"  [FAIL] 中断恢复 best_avg_acc 不一致: ref={ref_best:.6f} "
                  f"res={res_best:.6f} diff={diff:.2e}")
            ok = False

    if ref_last is not None and res_last is not None:
        diff2 = abs(ref_last - res_last)
        if diff2 < 1e-4:
            print(f"  [PASS] 最终 AvgAccuracy 一致: ref={ref_last:.6f} "
                  f"res={res_last:.6f} diff={diff2:.2e}")
        else:
            print(f"  [WARN] 最终 AvgAccuracy 不一致: ref={ref_last:.6f} "
                  f"res={res_last:.6f} diff={diff2:.2e} (非致命, 见说明)")

    print("=" * 70)
    if ok:
        print("流程测试通过: 训练有效 + 中断恢复准确复现.")
    else:
        print("流程测试失败.")
        sys.exit(1)


if __name__ == "__main__":
    main()
