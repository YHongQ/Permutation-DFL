#!/bin/bash
# 对比实验: DFedAvg vs DSpodFL (同 seed=1114, 同规模, 仅算法不同)
# 两个进程并行 (cuda:1, AlexCifarNet 显存占用极小, 可安全并行)
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/0928PlanE_FedPAN/0924_experiment/experiment
PY=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/miniconda3/envs/Py310/bin/python
mkdir -p /tmp/cmp_logs
setsid nohup "$PY" run_experiment.py --config config/config_cmp_dfedavg.yaml  > /tmp/cmp_logs/dfedavg.out 2>&1 < /dev/null &
echo "dfedavg pid $!"
setsid nohup "$PY" run_experiment.py --config config/config_cmp_dspodfl.yaml  > /tmp/cmp_logs/dspodfl.out 2>&1 < /dev/null &
echo "dspodfl pid $!"
