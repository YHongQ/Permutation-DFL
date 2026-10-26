# DIMAT 有效性验证协议 (CIFAR-10 / AlexCifarNet / DFedAvg)

> 实验框架: PlanE 异步去中心化联邦学习 (Async-DFL) 模拟器 (`run_experiment.py`)
> 方法: DIMAT — 合并轮用逐层激活匹配 (Git-Re-Basin) 将邻域模型对齐到锚点排列后按样本数加权合并 (CVPR 2024)
> 运行日期: 2026-10-26 | 环境: conda Py310, 双 NVIDIA RTX 4090

---

## 1. 验证目标与判定标准 (如何定义"有效性")

**目标**: 在 Non-IID 去中心化场景下, 验证 DIMAT 的"合并轮置换对齐 + 加权合并"机制
相对纯 DFedAvg 是否带来实质增益。

**"有效性" 判定标准** (满足其一即可宣称有效):
1. **最终精度更高**: DIMAT 的最终平均测试准确率显著高于 `none` 基线
   (Δ ≥ 2~3 个百分点, 且在同配置下稳定, 非噪声);
2. **收敛更快**: 达到相同准确率阈值 (如 60%) 所需的通信轮次 / 仿真时间更少;
3. **更公平/稳定**: 客户间最终准确率方差更小 (对齐缓解"排列错位平均"导致的劣化)。

同时记录**通信代价** (每轮合并需 deg 次逐层 LAP 对齐, 无额外通信字节), 确认
有效性不以通信带宽换取。

---

## 2. 标准数据集及其来源

| 项 | 值 |
|----|----|
| 数据集 | **CIFAR-10** (标准图像分类基准) |
| 来源 | Krizhevsky et al., 2009; 本机已就位于 `system.data_dir` 的 `cifar-10-batches-py` (torchvision 格式, **无需联网下载**) |
| 规格 | 32×32×3, 10 类, 训练 50000 / 测试 10000 |
| 分布 | 非独立同分布 (Non-IID): Dirichlet 划分, 浓度 `non_iid_alpha = 0.5` |

**为何选 CIFAR-10**: 是置换/模型合并类方法 (Git-Re-Basin, DIMAT, FedPFN) 的标准评测集;
规模适中, 可在单卡短时间完成多组对照, 保证可复现。

---

## 3. 输入与输出指标

**输入 (实验配置, 全部写入结果目录 `config.yaml` 副本)**:
- 数据集 / 模型: CIFAR-10 / AlexCifarNet
- 客户端数 `num_client=4`, Non-IID `alpha=0.5`, 拓扑 `fully_connected`
- 通信轮 `num_round=30`, 本地 epoch `E=5`, batch `128`, lr `0.01` + cosine 调度
- 共享初始化 `shared_init=true` (DFL 标准, 保证合并语义有效且对照公平)
- 种子 `i_seed=1114`
- DIMAT: `align_target=local` (论文原版锚点), `merge_every=5`, `warmup_rounds=10`, `probe_size=256`
- 注: 规模经压缩 (原拟 n=10/rounds=80, 但异步模拟事件量使单任务需 ~9h; 现 n=4/rounds=30
  与 pilot 同量级, 单任务 ~1h, 两卡并行), 结论定性不变 (受控对照).

**输出指标 (由 `src/record.py` 写入 `CarryLog/`)**:
- `client_metrics.xlsx` → Sheet `Accuracy`: `Time | Client*_Accuracy | AvgAccuracy`
  (每 `record_train_finish_interval=2` 轮采集一次全局快照)
- 同表 `Loss` Sheet: `AvgLoss`
- `results_summary.yaml`: 含历史最佳平均准确率、通信统计、轮次范围等
- `communication_stats.xlsx` / `communication_volume.xlsx`: 发送/丢包/送达率、累计 MB
- `round_time_detail.xlsx`: 每轮训练/通信耗时
- `figures/avg_accuracy.png` 等可视化

**用于判定**: 最终平均测试准确率、达到 60% 所需轮次 (收敛速度)、客户间准确率方差
(稳定性)、通信开销。

---

## 4. 对比基线

| 方法 | 含义 | 角色 |
|------|------|------|
| `none` (纯 DFedAvg) | 合并轮直接按样本数加权平均, **不做置换对齐** | **主基线** (对照 DIMAT 的"对齐"增量) |
| `dimat` (align_target=local) | 合并轮激活匹配对齐到本地锚点后合并 | **实验组** |

> 二者共享完全相同配置 (数据划分、拓扑、种子、超参), 唯一差异是合并轮是否做置换对齐 ——
> 构成针对"对齐有效性"的受控对照。`subset` (框架默认方法, 机制不同) 仅作参考, 不纳入核心对照。

---

## 5. 运行步骤与所需依赖

**依赖** (`requirements.txt`, 均已安装于 conda `Py310`):
`torch>=2.0, torchvision>=0.15, numpy, pandas, openpyxl, matplotlib, scipy, networkx, PyYAML, pytest`

**数据准备**: 数据集已本地化于 `data_dir`, 无需准备; 若换机, 将 CIFAR-10 置于
`/mnt/.../Code11/data/cifar-10-batches-py` 即可。

**执行** (后台, 两卡并行以缩短墙钟):
```bash
cd experiment
export DFL_MAILBOX_KEEP_FILES=1 TMPDIR=/mnt/.../tmp
PY=/mnt/.../miniconda3/envs/Py310/bin/python
# 基线 none (cuda:0)
setsid nohup $PY run_experiment.py --config config/config_verify_none.yaml \
    --method-name none --algorithm dfedavg > logs/verify_none.log 2>&1 < /dev/null &
# 实验组 dimat (cuda:1)
setsid nohup $PY run_experiment.py --config config/config_verify_dimat.yaml \
    --method-name dimat --algorithm dfedavg > logs/verify_dimat.log 2>&1 < /dev/null &
```

**结果记录要求**: 每个实验独立时间戳结果目录; `config.yaml` 副本保证配置可回溯;
`CarryLog/` 下 Excel + `results_summary.yaml` + `figures/` 完整留存指标。

---

## 6. 可复现性要求

- **随机种子**: `i_seed=1114` 固定; 数据 Dirichlet 划分、初始化、拓扑均由其派生。
- **配置锁定**: 两组共用同一组超参 (仅 `device` / 是否含 `dimat` 段不同), 由
  `config_verify_none.yaml` / `config_verify_dimat.yaml` 显式固化。
- **环境**: 同 conda `Py310`、同 GPU; `TMPDIR` 指向 `/mnt` 下 (根分区已满约束);
  `DFL_MAILBOX_KEEP_FILES=1` 保留 mailbox 缓存以便复核。
- **复现命令**: 同上; 重跑将生成新时间戳目录, 但指标应一致 (同种子)。

---

## 7. 结论呈现形式

1. **对比表**: 最终平均准确率、达到 60% 所需轮次、客户间方差、通信开销 (dimat vs none)。
2. **曲线图**: `python plot_compare.py <dir_none> <dir_dimat> -o compare.png`
   叠加"仿真时间-平均准确率"曲线, 直观显示收敛差异。
3. **文字结论**: 是否达到 §1 判定标准, 给出量化增益与适用条件。

---

## 8. 实验结果 (运行后填充)

<!-- 待两组实验完成后由脚本解析 client_metrics.xlsx / results_summary.yaml 填入 -->
- none  : 结果目录 `results/CIFAR10_AlexCifarNet_dfedavg_none_*` | 最终 AvgAcc = ?
- dimat: 结果目录 `results/CIFAR10_AlexCifarNet_dfedavg_dimat_*` | 最终 AvgAcc = ?
- 判定: ?
