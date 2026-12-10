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
| `--model` | str | `system.model` | `--model ResNet8` |
| `--i-seed` | int | `system.i_seed` | `--i-seed 777` |
| `--non-iid-alpha` | float | `system.non_iid_alpha` | `--non-iid-alpha 0.3` |
| `--record-train-finish-interval` | int | `system.record_train_finish_interval` | `--record-train-finish-interval 5` |
| `--method-name` | none/pan/subset/dimat/tna/svd | `method.name` | `--method-name pan` |
| `--algorithm` | str | `algorithm` | `--algorithm dspodfl` |
| `--lr` | float | `client.lr` | `--lr 0.05` |
| `--batch-size` | int | `client.batch_size` | `--batch-size 64` |
| `--num-local-epoch` | int | `client.num_local_epoch` | `--num-local-epoch 2` |
| `--num-round` | int | `system.num_round` | `--num-round 500` |

- 连字符与下划线写法等价（`--num-client` = `--num_client`）；
- `--method-name` 仅接受 `none`/`pan`/`subset`/`dimat`/`tna`/`svd`，非法值直接报错退出；`tna`（TNA-PFN）与 `svd`（30% 截断低秩分解）均已实现；`svd` 超参见 `config/config_svd.yaml`，任务示例配置 `config/config_svd_svhn.yaml`、`config_svd_cifar100.yaml`、`config_svd_tinyimagenet.yaml`；
- `svd` 仿真时 `T_svd=(C/steps)*(B/A)*noise`，其中 `C` 为客户端模拟本地训练总时间、`steps=ceil(D*R/128)`，设备异构通过 `C` 生效，通信时间模拟保持不变；`B/A` 固定取自 `2026-12-09-SVD` 的实测结果（RTX 4090 `cuda:1`，30% 截断 SVD / batch128 训练步），**程序启动时不再实测**。`config/config_svd.yaml` 的 `time_ratio.by_task` 按 `dataset+model` 给出 7 个任务倍率（如 `CIFAR10+AlexCifarNet=10.940607701304`），未覆盖组合用 `time_ratio.default`；`resolve_method` 会将其注入 `svd.params.calibration`；
- 后续若有设备需重测，可手动调用 `src.svd.calibrate_svd`，并按新结果更新 `time_ratio`；其协议在 `config/config_svd.yaml` 的 `benchmark` 段配置：默认 A 为 `warmup=10 / discard=5 / repeat=50`，B 为 `warmup=3 / discard=2 / repeat=20`，CV 超阈值会自动追加 warmup 重测。手动重测时 GPU 选择只读 `nvidia-smi`，绝不终止其他进程：配置设备忙时由 `allow_idle_gpu_selection=true` 自动改用其他已确认空闲的 GPU；无空闲卡时按 `gpu_busy_policy=abort` 中止（默认），设为 `warn_and_continue` 则告警后继续但 A/B 可能受影响；`gpu_require_same_model=true` 可限定空闲卡与配置卡同型号。旧配置 `strict_gpu_idle` 仅作为 `gpu_busy_policy` 未设置时的别名；
- `--method-name pan` 时模型自动切换为带位置编码的变体（`AlexCifarNet`→`AlexCifarNetPAN`、`LeNet`→`LeNetPAN`、`ResNet8`→`ResNet8PAN`、`ResNet18/34/50/101/152`→对应 `*PAN`），目录名随之体现；无 PAN 变体的模型（CNN/MobileNetV2/VGG*）会明确报错；
- `--method-name dimat` 时启用 DIMAT 去中心化迭代合并-训练（合并轮激活匹配对齐后加权平均，非合并轮跳过聚合），宿主算法仅 `dfedavg`/`dsgd`（其他算法启动报错）；超参默认取自 `config/config_dimat.yaml`（`warmup_rounds=20`、`merge_every=1`、`align_target=local`、`probe_size=256`），运行期生效值随结果输出 `config_dimat.yaml`；
- PAN 超参默认取自 `config/config_pan.yaml`（`pe_op="mul"`、`pe_alpha=0.1`，与论文主实验对齐），位置编码不进 state_dict，通信量与基线一致；
- `dsgd` 算法会强制 `num_local_epoch=1`（框架行为），需 E>1 时请用 `dfedavg`。

## 4.5 常用实验组配置快捷脚本

```bash
# CIFAR-100 + ResNet8 (轻量骨干, 内置 E=2 + weight_decay=5e-4 + cosine 调度)
python run_cifar100_resnet8.py
# CIFAR-100 + MobileNetV2 (CIFAR 适配版, 2.35M 参数)
python run_cifar100_mobilenetv2.py
# ImageNet (TinyImageNet-200, 64×64, 200类) + ResNet8
python run_imagenet_resnet8.py
# Tiny ImageNet + ResNet18
python run_experiment.py --config config/config_tinyimagenet_resnet18.yaml
# 追加覆盖 (示例):
python run_cifar100_mobilenetv2.py --num-round 500 --lr 0.05 --method-name subset
```

## 5. 注意事项

- **根分区已满**：`TMPDIR` 必须指向 `/mnt` 下目录（如上），否则临时文件写不进去；
- `DFL_MAILBOX_KEEP_FILES=1`：mailbox 磁盘缓存不自动删除（运行环境有批量删除保护），缓存位于各结果目录的 `cache/` 下，事后需手动清理；
- 结果保存在 `experiment/results/<数据集>_<模型>_<算法>_<方法>_<时间戳>/`，其中 `config.yaml` 为本次运行的完整配置副本（含命令行覆盖值）。

## 6. DIMAT 对齐目标模式 (align_target)

合并轮上每个客户端从候选集 `{本地模型 ∪ 有效邻居}` 中选一个**锚点**，其余模型经
`LayerwiseActivationAligner`（Git-Re-Basin 逐层匈牙利对齐，已修复置换方向使合并落回
锚点空间）对齐到锚点排列空间后，再按样本数加权平均。锚点选取由 `config_dimat.yaml`
的 `align_target` 切换（统一接口 `src/aligners/target_selector.AnchorSelector`）：

| 模式 | 锚点确定逻辑 | 相对差异 / 适用 |
|------|-------------|----------------|
| `local`（论文默认） | 恒为本地模型 | 实现简单；本地排列差（non-IID 偏斜）时邻域被拖入局部最优 |
| `random` | 从 `{本地 ∪ 邻居}` 均匀随机选一（种子 `i_seed*100003+local_round` 可复现） | 锚点轮换跳出局部最优；纯随机、质量无偏 |
| `medoid`（**新增**） | 激活空间几何中位数：选与各候选"对齐代价"总和最小的候选 | 仅用无标签探针激活，确定性、最代表/最无偏；某邻居比本地更"居中"时自动选其为锚，避免 `local` 垄断与 `random` 噪声。代价 O(deg²) 次 LAP 粗选 |
| `bfs`（**新增**） | 以（配置指定或样本最多的）全局根节点为锚 | 需调用方在 `align_for_merge` 传入 `client_id`/`neighbor_ids`/`sample_counts`；根不可达（稀疏拓扑）时优雅回退本地。DFL 主线另以 `BFSTreeAligner` 实现完整 BFS 树（各节点对齐到父节点），二者互斥 |

**新增配置参数**：`bfs_root_node`（int，默认 `-1`）仅 `align_target=bfs` 时生效；
为 `-1` 时由样本数量最多的节点自动构造根节点。

**推送后对齐场景规则**：客户端收到推送/拉取的邻居模型后，与本地模型构成候选集；
`medoid` 对各候选一次性提取探针激活 → 两两 LAP 代价 → 取总代价最小者索引
（本地映射为 `-1`、否则为邻居下标）作锚点，其余模型沿用 `LayerwiseActivationAligner`
对齐到该锚点后加权平均。`bfs` 则直接将上述根节点选为锚点。

## 7. 断点恢复（周期性快照 + 异常中断保留）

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
