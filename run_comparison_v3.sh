#!/bin/bash
# 并行启动: (1) seed2026 DSpodFL 重跑 (E~U{2..5} + 持续动量)
#           (2) seed777 DFedAvg  (3) seed777 DSpodFL
export DFL_MAILBOX_KEEP_FILES=1
export TMPDIR=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp_dfl
mkdir -p "$TMPDIR"
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/0928PlanE_FedPAN/0924_experiment/experiment
PY=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/miniconda3/envs/Py310/bin/python
mkdir -p /tmp/cmp_logs
setsid nohup "$PY" run_experiment.py --config config/config_cmp_dspodfl.yaml  > /tmp/cmp_logs/dspodfl_s2026.out 2>&1 < /dev/null &
echo "dspodfl seed2026 pid $!"
setsid nohup "$PY" run_experiment.py --config config/config_cmp2_dfedavg.yaml > /tmp/cmp_logs/dfedavg_s777.out 2>&1 < /dev/null &
echo "dfedavg seed777 pid $!"
setsid nohup "$PY" run_experiment.py --config config/config_cmp2_dspodfl.yaml > /tmp/cmp_logs/dspodfl_s777.out 2>&1 < /dev/null &
echo "dspodfl seed777 pid $!"
sleep 5
echo "running experiment processes: $(pgrep -fc 'run_experiment.py')"
