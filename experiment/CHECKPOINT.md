# 训练断点恢复机制 — 状态清单与设计说明

本文档基于 `experiment/` 工程现有代码结构，列出恢复训练所需的完整状态信息及其落盘路径，
对应实现见 `src/checkpoint.py`（CheckpointManager）与 `src/carry.py` 的集成。

## 1. 文件落盘位置

所有断点状态写入**与输出目录对应的子目录**，恢复任务通过 `--result-dir` 参数直接定位：

```
<result_dir>/                          # 例: results/CIFAR10_AlexCifarNet_dsgd_none_20261019_101010/
├── checkpoint/
│   ├── gen_0000/                      # 第 0 代检查点目录 (自包含)
│   │   ├── checkpoint.pt              #   本代唯一快照文件 (torch.save dict, 原子覆盖写)
│   │   ├── inflight/                  #   在途 MODEL_ARRIVE 事件携带的模型 state_dict
│   │   │   └── payload_<seq>.pt       #     按事件 seq 命名, 随本代快照物化
│   │   └── mailbox/                   #   信箱模型自包含副本 (关键!)
│   │       └── mb_<sender>_r<round>_t<time>.pt  # 各客户端信箱被引用的邻居模型
│   ├── gen_0001/                      # 第 1 代检查点目录 (结构同上)
│   └── ...                            # 仅保留最近 keep_generations 代 (默认 2), 超出整体回收
├── cache/mailbox_<uuid>/*.pt          # 信箱磁盘缓存 (既有机制, 邻居模型文件; 恢复时优先用
│                                       #   代际 mailbox/ 副本, 缺失再 best-effort 回退到此)
├── CarryLog/*.xlsx                    # 指标/时间线 Excel (既有机制, 追加写, 恢复后续写)
├── logs/                              # 既有日志
└── config.yaml                        # 本次运行的完整配置副本 (恢复时优先加载, 保证配置一致)
```

### 1.1 代际自包含设计（修复恢复失败的根因）

早期实现只把信箱模型的**路径元数据**纳入快照，而文件本体存放在易变的
`cache/mailbox_<uuid>/` 中，由训练主循环在聚合时"聚合并清除"。检查点间隔较长时，
两次快照之间已发生大量删除，原始运行在快照之后继续训练、删掉被快照引用的文件后才被杀，
恢复时引用落空 → `FileNotFoundError`（见 `dfed_avg` 加载信箱）。

现改为**自包含代际快照**：每次保存写入一个递增的 `gen_<idx>/` 目录，其中除
`checkpoint.pt` 与 `inflight/` 外，还把各客户端信箱当前被引用的邻居模型 `.pt`
**复制/硬链**进本代 `mailbox/`，并把元数据里的 `model_path` 改写为代内路径。这样快照
不再依赖存活的 `cache/`，恢复时从代际 `mailbox/` 加载，彻底规避"文件已被清除"问题。

- **周期性保存**：按墙钟固定间隔（`checkpoint.interval_seconds`，默认 600s，可用
  `--checkpoint-interval` 覆盖）写入新的 `gen_<idx>/`（临时文件 + `os.replace` 原子替换，
  保存中途被杀则保留上一次完好代）。
- **保留窗口**：仅保留最近 `keep_generations` 代（默认 2，可用 `--checkpoint-keep-generations`
  覆盖），超出窗口的最旧代整体 `shutil.rmtree` 回收，磁盘占用有界。
- **回退容错**：`--resume` 优先恢复最新代；若最新代损坏/版本不符，自动回退上一可用代。
- **异步写（可选）**：`--checkpoint-async` 开启后，`torch.save` + 原子替换在后台线程完成，
  主循环不被序列化阻塞（重叠保存自动跳过，由节流保证不过频）。默认关闭，行为可预测。
- **清理策略**：训练正常结束（含 deadline_hours / sim_time_limit 停止）后自动删除整个
  `checkpoint/` 目录；异常中断（KeyboardInterrupt / 进程被杀）时保留最新代，实现缓存式效果。

## 2. 快照内容清单（checkpoint.pt）

### 2.1 meta
| 字段 | 说明 |
|---|---|
| `version` | 快照格式版本 |
| `saved_at` | 保存时的墙钟时间（ISO 字符串） |
| `sim_time` | 保存时的仿真时间（事件队列头时间） |

### 2.2 仿真器全局（AsyncDFLSimulator）
| 状态 | 来源 | 说明 |
|---|---|---|
| `event_queue` | `carry.py` | 全部待处理事件：time/priority/seq/etype/client_id/src/dst + payload 引用 |
| `seq_counter` / `event_count` | 事件编号与计数，保证 seq 单调不乱序 |
| `stats` | TRAIN_START/FINISH/MODEL_ARRIVE/RECORD 计数 |
| `_train_finish_count` | 采集节拍计数（配合 record_train_finish_interval） |
| `_resumed` 前的 T=0 采集标志 | 恢复后跳过 `_do_collect_initial`，避免 Excel 初始行重复 |

### 2.3 全局随机流（保证恢复后随机序列连续）
- `random.getstate()`、`np.random.get_state()`、`torch.get_rng_state()`

### 2.4 模拟环境与拓扑
| 状态 | 来源 | 说明 |
|---|---|---|
| 邻接矩阵 | `ConnectivityMatrix` | 拓扑结构（冗余保存 + 与配置校验一致性） |
| `topology_type` | 同上 | 校验用 |
| GE 链路状态矩阵 `_states` | `LinkQualityModel` | 每条链路当前 Good/Bad 状态 |
| `LinkQualityModel.rng` 状态 | 同上 | 链路随机流（丢包/速率采样） |
| `client_levels` | `carry._client_levels` | 每客户端的传输/链路等级 |
| 每客户端 `compute_level` | `client._compute_level` | 计算等级（驱动训练时间估算） |

### 2.5 每客户端状态（AsyncDFLClient，逐客户端一份）
| 状态 | 说明 |
|---|---|
| `model` state_dict | 模型参数 checkpoint |
| `optimizer` state_dict | SGD 动量等优化器状态（聚合后重建的优化器同样保存/恢复） |
| `_dspodfl_lr` | 学习率调度器当前学习率 α(k)（DSpodFL inverse/constant 调度状态） |
| `_communication_round` | 当前通信轮次（step 进度） |
| `_start_time` | 本轮训练开始时间（信箱有效性判定基准） |
| `_sent_rounds` | 已广播轮次集合（去重，防重复广播） |
| `_round_loss` / `_round_time` | 每轮损失与时间记录 |
| `_total_bytes_sent` | 累计通信字节数 |
| `_trainsetSize` | 本地训练集大小（校验数据加载进度；划分本身由 seed 确定性再生，不序列化） |
| `_device_frequency` / `_heterogeneity_factor` / `_transport_level` | 设备异构状态 |
| `_local_train_rounds` | 子集动态配比日程轮次 |
| `_cached_neighbor_protos` / `_cached_data_sizes` | 子集构造的邻居原型缓存 |
| DSpodFL：`_sporadic_rng` 状态、`_v_i_k`、`_v_ij_k`、`_dspodfl_aggr`、`_dspodfl_d_i`、`_dspodfl_b_ij`、`_local_epochs_k`、`_last_grad_norm`、`_dspodfl_nan_detected`、`_prob_sgd_i` | 双偶发性采样流与链路/客户端激活状态 |
| Mailbox：`cache_dir`（uuid 子目录）、`_storage`（每个 NeighborInfo 的 sender_id/data_num/recv_time/comm_round/model_path/prototypes/subset_num）、`_received_rounds` | 邻居信箱缓存元数据；**保存时信箱被引用的模型 .pt 会随快照物化进本代 `checkpoint/gen_<idx>/mailbox/`，`model_path` 改写为代内路径**；恢复时优先从该代 `mailbox/` 加载，不再依赖易变的 `cache/`（详见 §1.1） |

### 2.6 在途事件负载（MODEL_ARRIVE 尚未入信箱的模型）
- 每个 payload 的 `NeighborInfo` 元数据同上；其中内存中的 `model`（nn.Module）以 state_dict
  形式存至 `checkpoint/inflight/payload_<seq>.pt`，恢复时重建。

### 2.7 指标记录器（Recorder，保证测试结果曲线无缝衔接）
- `collect_count`、`comm_stats`、`_interval_sent/_dropped/_delivered`
- `_timestamps`、`_avg_loss`、`_avg_acc`、`_client_loss`、`_client_acc`（可视化缓存）
- `_best_avg_acc` / `_best_avg_acc_time`（历史最优追踪）
- Excel 文件本身已在结果目录追加落盘，恢复后继续追加写入。
- **恢复校准**：快照按固定间隔保存，最后一次采集到快照之间可能又有采集写入 Excel；
  恢复时以磁盘 Excel 为准重建采集内存缓存（计数/曲线/最优准确率），
  通信总量 = Excel 各区间行求和 + 快照中尚未落盘的待定区间，保证恢复后与
  断点前的训练/测试记录严格一致。

### 2.8 分析模块
- 壁垒评估：`_last_barrier_time`、`_barrier_deadline_logged`
- 通道对齐率分析的进度字段（`_last_channel_align_time` 等）未纳入快照：该分析仅为旁路观测，
  恢复后按当前仿真时间继续调度；壁垒/对齐 Excel 已落盘，恢复后继续追加，不会报错，
  仅可能在恢复点附近多产生一条评估记录。
- TNA-FedPFN 掩码缓存、DIMAT 合并轮标志、DFedSAM 最小化器属于单轮瞬时状态或可由
  固定种子与虚拟时间确定性重建，同样不纳入快照。

### 2.9 配置校验指纹
- `dataset` / `model` / `algorithm` / `method` / `num_client` / `num_round` / `seed`
- 恢复时逐一比对，不一致立即报错退出，防止静默错配。

## 3. 使用方式

```bash
# 1) 启动（周期性保存断点到结果目录 checkpoint/ 子目录）
conda run --no-capture-output -n Py310 python run_experiment.py \
    --config config/config_default.yaml --method-name none --algorithm dsgd \
    --checkpoint-interval 600

# 2) 指定输出目录启动（跳过时间戳目录命名，便于已知路径恢复）
python run_experiment.py --config config/config_default.yaml --result-dir results/my_run

# 3) 异常中断后恢复（自动定位 <result-dir>/checkpoint/gen_<idx>/checkpoint.pt）
python run_experiment.py --result-dir results/my_run --resume

# 4) 自定义保留窗口与异步写（降低主循环阻塞）
python run_experiment.py --result-dir results/my_run \
    --checkpoint-keep-generations 3 --checkpoint-async
```

恢复语义：
- 恢复时优先加载 `<result-dir>/config.yaml`（运行时的完整配置副本），再套用命令行覆盖；
- 恢复从最新且校验通过的 `gen_<idx>/` 代继续；若最新代损坏，自动回退上一可用代；
- 信箱模型从本代 `mailbox/` 加载，**缺失时 best-effort**（同发送者就近重链，仍缺失则
  视为本轮丢包跳过并告警，而非崩溃），保证恢复必能续跑；
- 恢复后从断点事件队列继续驱动仿真，训练/采集/通信统计无缝衔接；
- 正常结束后 `checkpoint/` 自动删除；被杀/中断则保留最新代，供下次 `--resume`。

## 4. 验证

- `python run_checkpoint_verify.py`：端到端验证（test_mode 模拟，无 GPU 可跑）：
  1. 子进程正常运行并产生代际周期快照；
  2. 杀死子进程（模拟异常中断）→ 断言最新代 `checkpoint.pt` 保留；
  3. **健壮性前置**：删除最新代 `mailbox/` 下一个邻居模型文件（模拟被聚合清除/外部清理）
     → 断言 `--resume` 仍能续跑完成（best-effort 降级，不再 `FileNotFoundError`）；
  4. `--result-dir ... --resume` 恢复 → 断言从断点续跑至完成、event_count 超过断点值；
  5. 正常结束 → 断言 `checkpoint/` 已自动清理。
- `python -m pytest tests/test_checkpoint.py`：save/restore 状态一致性单测。
