# run_experiment.py 启动命令速查

> 命令行参数优先级最高：**命令行 > 实验组配置(config.yaml) > 默认配置(config_default.yaml)**。
> 未在命令行提供的参数自动从配置文件加载；结果目录名（`数据集_模型_算法_方法_时间戳`）以命令行最新配置为准。

---

## 1. nohup 后台启动（推荐，整段复制即用）

```bash
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/0928PlanE_FedPAN/0924_experiment/experiment

conda activate Py310

nohup python run_experiment.py \
  --config config/config_default.yaml \
  --method-name none \
  --algorithm dfedavg \
  > logs/run_dfedavg_none.log &
```

说明：
- 日志输出到 `experiment/logs/run_dfedavg_none.log`（`*.log` 已被 .gitignore 忽略）；
- `setsid nohup ... < /dev/null &`：脱离终端，SSH 断开不影响运行；
- 改实验只需改 `--config` 与各覆盖参数、日志文件名，其余不变。

## 2. 前台快速启动（调试用）

```bash
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/0928PlanE_FedPAN/0924_experiment/experiment
conda run --no-capture-output -n Py310 python run_experiment.py \
  --config config/config_default.yaml --method-name none --algorithm dfedavg
```

## 3. 常用运维命令

```bash
# 实时查看日志
tail -f logs/run_dfedavg_none.log

# 查看运行中的实验进程
ps aux | grep run_experiment | grep -v grep

# 停止指定实验（pid 为启动时 echo 出的进程号）
kill <pid>

# 停止全部实验
pkill -f run_experiment.py
```

## 4. 命令行覆盖参数一览（全部可选）

| 参数 | 类型 | 覆盖目标 | 示例 |
|---|---|---|---|
| `--num-client` | int | `system.num_client` | `--num-client 20` |
| `--dataset` | str | `system.dataset` | `--dataset CIFAR100` |
| `--model` | str | `system.model` | `--model AlexCifarNet` |
| `--i-seed` | int | `system.i_seed` | `--i-seed 777` |
| `--non-iid-alpha` | float | `system.non_iid_alpha` | `--non-iid-alpha 0.3` |
| `--record-train-finish-interval` | int | `system.record_train_finish_interval` | `--record-train-finish-interval 5` |
| `--method-name` | none/pan/subset | `method.name` | `--method-name pan` |
| `--algorithm` | str | `algorithm` | `--algorithm dspodfl` |

- 连字符与下划线写法等价（`--num-client` = `--num_client`）；
- `--method-name` 仅接受 `none`/`pan`/`subset`，非法值直接报错退出；
- `--method-name pan` 时模型自动切换为带位置编码的变体（如 `AlexCifarNet` → `AlexCifarNetPAN`），目录名随之体现。

## 5. 注意事项

- **根分区已满**：`TMPDIR` 必须指向 `/mnt` 下目录（如上），否则临时文件写不进去；
- `DFL_MAILBOX_KEEP_FILES=1`：mailbox 磁盘缓存不自动删除（运行环境有批量删除保护），缓存位于各结果目录的 `cache/` 下，事后需手动清理；
- 结果保存在 `experiment/results/<数据集>_<模型>_<算法>_<方法>_<时间戳>/`，其中 `config.yaml` 为本次运行的完整配置副本（含命令行覆盖值）。

## 6. 断点恢复（周期性快照 + 异常中断保留）

训练状态按固定墙钟间隔（`checkpoint.interval_seconds`，默认 600s，可用
`--checkpoint-interval` 覆盖）周期性保存到**输出目录的 `checkpoint/` 子目录**
（单一 `checkpoint.pt` 原子覆盖写，控制磁盘占用），快照内容与完整状态清单见
[`CHECKPOINT.md`](CHECKPOINT.md)。

```bash
# 指定输出目录运行（跳过时间戳命名，便于已知路径恢复；断点写入该目录 checkpoint/）
python run_experiment.py --config config/config_default.yaml --result-dir results/my_run

# 异常中断（Ctrl-C / 进程被杀）后恢复续跑：自动定位 <result-dir>/checkpoint/
python run_experiment.py --result-dir results/my_run --resume
```

- 清理策略：训练**正常结束**（含 deadline/sim_time_limit 停止）自动删除 `checkpoint/`；
  **异常中断保留**最新快照（缓存式效果），供 `--resume` 恢复；
- 恢复时优先加载输出目录内的 `config.yaml`，并校验数据集/模型/算法/方法/客户端数/
  轮数/种子一致，不一致拒绝恢复；
- 端到端验证（test_mode 模拟，无 GPU 可跑）：
  `python run_checkpoint_verify.py`；状态一致性单测：
  `python -m pytest tests/test_checkpoint.py -v`。
