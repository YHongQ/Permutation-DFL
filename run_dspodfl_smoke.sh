#!/bin/bash
# 启动 DSpodFL 冒烟实验 (修正耦合 bug 后的代码)
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/0928PlanE_FedPAN/0924_experiment/experiment
rm -rf results/CIFAR10_AlexCifarNet_dspodfl_none_20261015_172541
PY=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/miniconda3/envs/Py310/bin/python
setsid nohup "$PY" run_smoke_dspodfl.py > /tmp/smoke_dspodfl.out 2>&1 < /dev/null &
echo "started pid $!"
