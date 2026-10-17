#!/bin/bash
# 子集方法验证运行器: 并行运行 config_e2e/config_e2e_subset_*.yaml
export DFL_MAILBOX_KEEP_FILES=1
export TMPDIR=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp_dfl
mkdir -p "$TMPDIR" /tmp/e2e_logs
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/0928PlanE_FedPAN/0924_experiment/experiment
PY=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/miniconda3/envs/Py310/bin/python
for cfg in config_e2e/config_e2e_subset_*.yaml; do
    name=$(basename "$cfg" .yaml)
    setsid nohup "$PY" run_experiment.py --config "$cfg" > "/tmp/e2e_logs/${name}.log" 2>&1 < /dev/null &
    echo "launched: $name (pid $!)"
done
wait
echo "ALL SUBSET E2E RUNS FINISHED"
