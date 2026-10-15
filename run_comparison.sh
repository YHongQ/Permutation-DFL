#!/bin/bash
# 对比实验: DFedAvg vs DSpodFL (同 seed=1114, 同规模, 仅算法不同)
# 两个进程并行 (cuda:1, AlexCifarNet 显存占用极小, 可安全并行)
# mailbox 磁盘缓存重定向到工作区外 (避免落入工作区批量删除保护), /tmp 所在
# 根分区已满, 故放到同磁盘的工作区外目录.
export DFL_MAILBOX_CACHE=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/dfl_cache
export TMPDIR=$DFL_MAILBOX_CACHE/tmp
mkdir -p "$DFL_MAILBOX_CACHE" "$TMPDIR"
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/0928PlanE_FedPAN/0924_experiment/experiment
PY=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/miniconda3/envs/Py310/bin/python
mkdir -p /tmp/cmp_logs
setsid nohup "$PY" run_experiment.py --config config/config_cmp_dfedavg.yaml  > /tmp/cmp_logs/dfedavg.out 2>&1 < /dev/null &
echo "dfedavg pid $!"
setsid nohup "$PY" run_experiment.py --config config/config_cmp_dspodfl.yaml  > /tmp/cmp_logs/dspodfl.out 2>&1 < /dev/null &
echo "dspodfl pid $!"
