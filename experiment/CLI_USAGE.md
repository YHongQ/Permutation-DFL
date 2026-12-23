# run_experiment.py 启动命令速查

> 参数优先级：**命令行 > `--config` 指定的实验组配置 > `config/config_default.yaml`**。
> 命令行未提供的值从配置文件加载；结果目录名形如 `数据集_模型_算法_方法_时间戳`，以最终生效配置为准。

工程根目录：`/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/2026-11-25NewProj`

---

## 1. 配置文件约定

| 目录 | 用途 |
|---|---|
| `experiment/config/` | 默认配置与各算法/方法**必须**的参数文件：`config_default.yaml`、`config_pan.yaml`、`config_subset.yaml`、`config_dimat.yaml`、`config_tna.yaml`、`config_svd.yaml`、`config_dspodfl.yaml`、`config_dfedsam.yaml`、`config_prunegrow.yaml`。程序按 `method.name` / `algorithm` 自动加载，无需手动指定。 |
| `experiment/config_test/` | **测试/任务示例**配置，如 `config_checkpoint_verify.yaml`、`config_svd_<task>.yaml`、smoke 覆盖配置。仅在需要时用 `--config config_test/<file>.yaml` 显式指定。 |

`method.name` 与 `algorithm` 是两个正交维度：`method` 是增强手段，`algorithm` 是聚合/更新策略。

## 2. 启动命令

后台启动（先确认 `logs/` 存在）：

```bash
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/2026-11-25NewProj/experiment

export DFL_MAILBOX_KEEP_FILES=1
export TMPDIR=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/tmp

setsid nohup conda run --no-capture-output -n Py310 python run_experiment.py \
  --config config/config_default.yaml \
  --method-name none \
  --algorithm dfedavg \
  > logs/run_dfedavg_none.log < /dev/null &
```

前台调试启动：

```bash
conda run --no-capture-output -n Py310 python run_experiment.py \
  --config config/config_default.yaml --method-name none --algorithm dfedavg
```

新版方法示例（细节参数自动来自 `config/config_prunegrow.yaml`）：

```bash
python run_experiment.py --method-name PruneGrow --algorithm dfedavg \
  --dataset CIFAR10 --model AlexCifarNet --num-round 40
```

> `PruneGrow`（阶梯扩张 DFL）首版仅支持 `algorithm=dfedavg`；使用其他算法会明确报错。
> 它按数据量决定初始稀疏等级、按本地损失平台决定扩张时刻，新增分支优先从已训练过该分支的邻居继承；
> 聚合时对等级交集切片按坐标归一化。**模拟时间计算保持原样，不因剪枝改变**；不做激活缩放。

DGSR 示例（细节参数自动来自 `config/config_dgsr.yaml`）：

```bash
python run_experiment.py --method-name dgsr --algorithm dfedavg \
  --dataset CIFAR10 --model AlexCifarNet --num-round 40
```

> `dgsr` 仅支持 `algorithm=dfedavg`。每次聚合后取本地一批样本做一次前向，比较聚合前后各神经元的激活变化，变化大的按预算重新初始化（种子由共享基准种子 + 本客户端通信轮次 + 层号 + 神经元号确定）。它不指定重置哪一层，由前向结果决定。**只有 5 个超参**：`r_sub`（重置持续多少轮通信）、`reset_ratio_max`（初始重置比例上限，0-1）、`decay_power`（衰减曲线，>1 时前期快后期慢）、`probe_size`（一批样本数）、`sensitive_threshold`（激活变化敏感阈值）。每客户端按邻居分布偏差调整初始比例，实际用量常低于预算。逐客户端逐层日志见 `logs/ClientLog/ClientXXXXX.log`（tag=`DGSR`）。**模拟时间保持原样**。

## 3. 命令行覆盖参数一览（全部可选）

| 参数 | 类型 | 覆盖目标 | 示例 |
|---|---|---|---|
| `--config` | str | 实验组配置路径（相对 experiment 目录） | `--config config_test/config_svd_svhn.yaml` |
| `--num-client` / `--num_client` | int | `system.num_client` | `--num-client 20` |
| `--dataset` | str | `system.dataset` | `--dataset CIFAR100` |
| `--model` | str | `system.model` | `--model ResNet8` |
| `--i-seed` | int | `system.i_seed` | `--i-seed 777` |
| `--non-iid-alpha` | float | `system.non_iid_alpha` | `--non-iid-alpha 0.3` |
| `--record-train-finish-interval` | int | `system.record_train_finish_interval` | `--record-train-finish-interval 5` |
| `--method-name` / `--method_name` | none/pan/subset/dimat/tna/svd/prunegrow/dgsr | `method.name` | `--method-name PruneGrow` / `--method-name dgsr` |
| `--algorithm` | dfedavg/dfedsam/dspodfl/dsgd | `algorithm` | `--algorithm dspodfl` |
| `--lr` | float | `client.lr` | `--lr 0.05` |
| `--batch-size` | int | `client.batch_size` | `--batch-size 64` |
| `--num-local-epoch` | int | `client.num_local_epoch` | `--num-local-epoch 2` |
| `--num-round` | int | `system.num_round` | `--num-round 500` |
| `--checkpoint-interval` | int | `checkpoint.interval_seconds` | `--checkpoint-interval 100` |
| `--checkpoint-keep-generations` | int | `checkpoint.keep_generations` | `--checkpoint-keep-generations 3` |
| `--checkpoint-async` | flag | `checkpoint.async_write=true` | `--checkpoint-async` |
| `--result-dir` | str | 显式输出目录 | `--result-dir results/my_run` |
| `--resume` | flag | 从输出目录断点恢复 | `--resume --result-dir results/my_run` |

- 连字符与下划线写法等价（`--num-client` = `--num_client`）；方法名大小写不敏感；
- `--method-name` 非法值直接报错退出，不会静默退化为基线；
- 各方法细节参数自动从对应 `config_<name>.yaml` 读取，运行期生效参数副本写入结果目录 `config.yaml`；
- `pan` 会自动切换为 PAN 模型变体（无变体模型明确报错）；`dimat` 仅支持 `dfedavg`/`dsgd`；
- `svd` 的分解时间倍率来自 `config/config_svd.yaml` 的 `time_ratio.by_task`，按 `dataset+model` 解析并注入 `svd.params.calibration`；通信时间模拟不变；
- `prunegrow` / `dgsr` 仅支持 `dfedavg`；`dgsr` 的逐客户端逐层诊断/重置/预算日志写入 `logs/ClientLog/ClientXXXXX.log`（tag=`DGSR`），参数见 `config/config_dgsr.yaml`，模拟时间不变；
- `dsgd` 强制 `num_local_epoch=1`（框架行为），需要 E>1 请用 `dfedavg`。

## 4. 常用运维命令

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

## 5. 注意事项

- **根分区已满**：`TMPDIR` 必须指向 `/mnt` 下目录（如上），否则临时文件写不进去；
- `DFL_MAILBOX_KEEP_FILES=1`：mailbox 磁盘缓存不自动删除（运行环境有批量删除保护），缓存位于各结果目录的 `cache/` 下，事后需手动清理；
- 结果保存在 `experiment/results/<数据集>_<模型>_<算法>_<方法>_<时间戳>/`，其中 `config.yaml` 为本次运行的完整配置副本（含命令行覆盖值）；
- 分析脚本：`compare_runs.py`（准确率摘要）、`plot_compare.py`（时间-准确率曲线）、`Barrier_anlysis_plot.py`（两个实验的准确率壁垒对比）。

## 6. DIMAT 对齐目标模式 (align_target)

合并轮每个客户端从 `{本地模型 ∪ 有效邻居}` 中选锚点，其余模型经 `LayerwiseActivationAligner`
（Git-Re-Basin 逐层匈牙利对齐）对齐到锚点排列空间后按样本数加权平均。锚点由
`config/config_dimat.yaml` 的 `align_target` 决定，接口为 `src/aligners/target_selector.AnchorSelector`：

| 模式 | 锚点逻辑 | 说明 |
|---|---|---|
| `local` | 恒为本地模型 | 论文默认，简单；本地排列偏斜时邻域可能被拖入局部最优 |
| `random` | `{本地 ∪ 邻居}` 均匀随机（由种子可复现） | 锚点轮换跳出局部最优 |
| `medoid` | 激活空间几何中位数 | 无标签探针、确定性、代表性强；代价 O(deg²) 次 LAP 粗选 |
| `bfs` | 配置指定或样本最多节点为根 | 根不可达时优雅回退本地；框架主线另有 `BFSTreeAligner` 实现完整 BFS 树 |

`bfs_root_node`（默认 `-1`）仅在 `align_target=bfs` 时生效。

## 7. 断点恢复（周期性快照 + 异常中断保留）

训练状态按固定墙钟间隔（`checkpoint.interval_seconds`，默认 100s，可用
`--checkpoint-interval` 覆盖）保存到输出目录的 `checkpoint/gen_<idx>/` 代际快照
（保留最近 `checkpoint.keep_generations` 代，默认 2；`--checkpoint-async` 可异步写）。
完整状态清单见 [`CHECKPOINT.md`](CHECKPOINT.md)。

```bash
# 指定输出目录运行（跳过时间戳命名，便于已知路径恢复）
python run_experiment.py --config config/config_default.yaml --result-dir results/my_run

# 异常中断（Ctrl-C / 进程被杀）后恢复续跑
python run_experiment.py --result-dir results/my_run --resume
```

- 训练**正常结束**（含 deadline/sim_time_limit 停止）自动删除 `checkpoint/`；
  **异常中断保留**最新快照，供 `--resume` 恢复（best-effort 降级）；
- 恢复时优先加载输出目录内的 `config.yaml`，并校验数据集/模型/算法/方法/客户端数/
  轮数/种子一致，不一致拒绝恢复；
- 端到端验证（test_mode 模拟，无 GPU 可跑）：`python run_checkpoint_verify.py`
  （使用 `config_test/config_checkpoint_verify.yaml`）；状态一致性单测：
  `python -m pytest tests/test_checkpoint.py -v`。
