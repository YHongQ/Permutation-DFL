#!/bin/bash
# 端到端验证运行器: 并行 (最多3个) 运行 config_e2e/ 下全部实验组配置.
# 每个运行独立日志 (logs/e2e_<name>.log), 结束后由 check 步骤统一判定.
export DFL_MAILBOX_KEEP_FILES=1
export TMPDIR=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp_dfl
mkdir -p "$TMPDIR" /tmp/e2e_logs
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/0928PlanE_FedPAN/0924_experiment/experiment
PY=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/miniconda3/envs/Py310/bin/python

MAX_PARALLEL=3
running=0
for cfg in config_e2e/config_e2e_*.yaml; do
    name=$(basename "$cfg" .yaml)
    setsid nohup "$PY" run_experiment.py --config "$cfg" > "/tmp/e2e_logs/${name}.log" 2>&1 < /dev/null &
    echo "launched: $name (pid $!)"
    running=$((running + 1))
    if [ $running -ge $MAX_PARALLEL ]; then
        wait -n 2>/dev/null || sleep 30
        running=$((running - 1))
    fi
done
wait
echo "ALL E2E RUNS FINISHED"
