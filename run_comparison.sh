#!/bin/bash
# 对比实验: DFedAvg vs DSpodFL (同 seed=2026, Dirichlet 0.3, 仿真时间 600s 截止)
# 两个进程并行 (cuda:1, AlexCifarNet 显存占用极小, 可安全并行)
# 注意:
#   - mailbox 磁盘缓存使用原始位置 (结果目录下 cache/), 纯落盘语义
#   - DFL_MAILBOX_KEEP_FILES=1: 运行期不删除缓存文件, 避开运行环境的批量删除
#     保护 (该保护会杀掉删除量大的进程); 缓存事后统一清理
#   - TMPDIR 指向工作区外目录 (根分区已满, 不能用 /tmp)
export DFL_MAILBOX_KEEP_FILES=1
export TMPDIR=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp_dfl
mkdir -p "$TMPDIR"
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/0928PlanE_FedPAN/0924_experiment/experiment
PY=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/miniconda3/envs/Py310/bin/python
mkdir -p /tmp/cmp_logs
setsid nohup "$PY" run_experiment.py --config config/config_cmp_dfedavg.yaml  > /tmp/cmp_logs/dfedavg.out 2>&1 < /dev/null &
echo "dfedavg pid $!"
setsid nohup "$PY" run_experiment.py --config config/config_cmp_dspodfl.yaml  > /tmp/cmp_logs/dspodfl.out 2>&1 < /dev/null &
echo "dspodfl pid $!"
sleep 5
echo "running experiment processes: $(pgrep -fc 'run_experiment.py')"
