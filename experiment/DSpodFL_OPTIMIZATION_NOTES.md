# DSpodFL 算法层优化说明（与论文理论的对应关系及收敛性影响）

论文：Zehtabi et al., *Decentralized Sporadic Federated Learning: A Unified Algorithmic Framework
with Convergence Guarantees*, ICLR 2025（arXiv:2402.03448）。

本文档记录在 PlanE 异步 DFL 实验框架（`experiment/`）中，对 DSpodFL 算法层所做的全部修改、
每项修改与论文 Eq.(2) / Assumption 4.3 / Assumption 4.4 / Def 4.6 / Prop 4.10 的对应关系，
以及对收敛性的影响。**实验框架的时间估计（FLOPs 公式 T=D×R×C/f_i）、异步事件驱动仿真流程、
Gilbert-Elliott 链路模型、采集机制均未改动**；所有修改仅涉及算法层
（`config/config_dspodfl.yaml`、`src/client.py` 的 DSpodFL 专区、`src/carry.py` 的初始化期注入）。

---

## 0. 统一更新方程保持不变（论文 Eq.(2)）

所有修改均保持论文 Eq.(2) 的结构不变：

```
θ_i(k+1) = θ_i(k) + Σ_{j∈N_i} r_ij·(θ_j(k) − θ_i(k))·v̂_ij(k) − α(k)·g_i(k)·v_i(k)
```

- `r_ij = 1/(1 + max{|N_i|, |N_j|})`（Metropolis-Hastings，论文 Algorithm 1 第 13 行）——**未改动**；
- 聚合项 `Σ r_ij·(θ_j−θ_i)·v̂_ij` 的形式与"先加聚合、后减梯度"的顺序（对齐官方 Agent.py
  `run_step2` 的 `param.data += aggregation − gradient`）——**未改动**；
- 随机结构 `v_i(k)~Bernoulli(d_i)`、`v̂_ij(k)~Bernoulli(b_ij)`（论文 Def 4.6）——**未改动**，
  仅修改 d_i、b_ij 的**取值来源**（见第 1 节）与 g_i 的**计算口径**（见第 2 节）。

因此论文的全部理论前提（双重随机混合矩阵、指示变量独立性、渐近连通）继续成立，
收敛性结论（Prop 4.10、Theorem 4.11/4.12）的适用性不受影响。

---

## 1. 目标一：d_i / b_ij 与真实异构环境对齐

### 1.1 修改前的问题（复现偏差）

| 量 | 修改前 | 问题 |
|---|---|---|
| d_i | `heterogeneous` 模式：每轮重采样 p_i ~ U(0.5, 0.9) | ① 与客户端算力等级完全无关，"异构"只是均匀噪声；② 每轮重采样使 d_i 成为纯轮次噪声，Def 4.6 中"客户端 i 的 SGD 概率"这一稳定属性消失，收敛行为被随机抖动主导；③ E[d]≈0.7 且 d_min 期望过低 |
| b_ij | `independent` 模式：所有链路固定 p=0.7 | 与 Gilbert-Elliott 真实链路质量/丢失分布无关；低质量链路与高质量链路被赋予相同通信频率，ρ̃（期望混合矩阵谱半径）无法反映真实链路异构 |

### 1.2 修改内容

**d_i（`client_activation_mode: "compute_aligned"`，默认）**

客户端初始化时依据自身算力一次性确定并**固定**：

```
d_i = d_base + (1 − d_base) · clip((f_i − f_Low)/(f_High − f_Low), 0, 1)
f_i = 设备频率 × 个体异构因子（Low 2.5GHz / Medium 3.5GHz / High 4.5GHz，ε∈[−0.1, 0.1]）
```

默认 `d_base = 0.7` ⇒ d_i ∈ [0.7, 1.0]：High≈1.0、Medium≈0.84、Low≈0.7
（按 Compute_LevelRate Low 0.2/Medium 0.5/High 0.3，E[d]≈0.9，d_min≈0.7）。
算力越强的客户端参与本地 SGD 的概率越高——算力异构从参数层面直接映射为参与频率异构；
d_min 取 0.7（而非 0.6）的依据是论文 Sec 4.4：d_min 越大，ρ(Φ) 与最优性 gap 越小、
收敛越快，同时弱设备仍保持可观的偶发 skip 比例。

**b_ij（`link_activation_mode: "link_quality"`，默认）**

初始化时从 `LinkQualityModel` 的 GE 参数逐链路提取**稳态通信成功率**并**固定**：

```
b_ij = π_G·(1 − ε_g) + (1 − π_G)·(1 − ε_b),   π_G = r/(p + r)
```

(p, r) 取发送方等级的 GE 转移概率（Low (0.12,0.08) / Medium (0.08,0.12) / High (0.05,0.18)），
ε_g=0.06、ε_b=0.32 为 Good/Bad 状态丢包率。得到 **Low 发送方 b_ij≈0.784、
Medium≈0.836、High≈0.884**——即真实丢失率越高的链路，算法层通信频率越低，
与论文 Sec 5"按资源可用性选择 d_i、b_ij 可加速达到性能目标"的思想一致。

旧模式（`uniform` / `heterogeneous` / `beta` / `independent` / `node_dependent`）全部保留，
可通过配置一键切换，用于论文原设定复现与消融对照。

### 1.3 与论文的对应关系及收敛性影响

- **Def 4.6**：d_i^(k)∈(0,1]、b_ij^(k)∈(0,1]——修改后 d_i∈[0.6,1.0]、b_ij∈[0.784,0.884]，均严格满足；
  "概率分布可时变"的表述允许固定概率（静态）这一特例。
- **Assumption 4.3-(b)**：v_i(k) 跨客户端不相关、v̂_ij(k) 跨链路不相关——每轮仍为独立伯努利采样，
  概率取固定值不引入相关性，假设继续成立。
- **d_min 提升（0.7→0.6 下界、均值 0.7→0.82）**：论文 Sec 4.4 明确指出
  "ρ(Φ) 与最优性 gap 均可通过取更大 d_min 而减小"——d_min 越大，Lemma 4.7 中
  ϕ_11 的 sporadicity 惩罚项 (1−d_min) 越小、ψ_1 中的梯度多样性项 (1−d_min)δ² 越小，
  平均模型误差收敛更快、gap 更低。
- **b_ij 对齐链路质量后取值 0.78–0.88（原固定 0.7）**：论文 Sec 4.4 与 Appendix E.4 指出
  通信概率 b_ij 通过谱半径参数 ρ̃ 影响收敛——通信越频繁 ρ̃ 越小，共识误差收缩越快；
  同时 Prop 4.10 中学习率上界含 (1−ρ̃(k)) 因子，ρ̃ 减小直接**放松对 α 的上界约束**，
  允许更大的有效学习率（原实现 ρ̃ 偏大致有效学习率受限的问题由此缓解）。
- **Assumption 4.4（渐近连通）**：所有链路 b_ij>0 且每轮独立采样，任意边以概率 1 被无限次使用，
  底层图连通 ⇒ 渐近并图连通，假设成立。

---

## 2. 目标二：更新单位改为可决策的本地 epoch 粒度

### 2.1 修改前的问题（复现偏差）

原实现以"单轮全量训练"为 sporadic 单位：v_i(k)=1 时固定跑满 `num_local_epoch=5` 个 epoch，
且梯度被 `θ_before−θ_after` **除以 5** 再做 **L2≤1.0 裁剪**。后果：

1. 有效梯度步长被压低约两个数量级（l lr=0.01 的 SGD 步在裁剪后所剩无几），
   这是"模拟时间-准确率"收敛变慢的**主因**；
2. 每轮本地计算量恒定最大，客户端与全局模型的偏差分歧（本地漂移）最大，
   且无法通过算法决策调节；
3. 与论文 Algorithm 1 第 8-9 行"v_i=1 时采样 mini-batch 计算一个梯度步"相比，
   单位粒度的选择没有体现"客户端自主决定每次迭代做多少次 SGD"（论文 Sec 3.1）。

### 2.2 修改内容

**偶发性决策作用于本地 epoch 数（0–5，上限 5）**：

```
v_i(k) ~ Bernoulli(d_i)                      # 是否参与（论文结构不变）
v_i(k)=1 ⇒ E_i(k) ~ Uniform{1, …, 5}        # 本轮执行几个本地 epoch（新，可配置）
v_i(k)=0 ⇒ E_i(k)=0                          # 本轮不参与本地计算
```

上限同时受 `max_local_epoch`（默认 5）与 `client.num_local_epoch` 约束；
`local_epoch_mode: "full"` 可退回旧的全量语义。

**梯度口径改为整 epoch 漂移**（`src/client.py` 训练尾段）：

```
g_i(k) = θ_before − θ_after      # E_i(k) 个本地 epoch 的整段参数漂移（含 lr 与动量）
```

与官方参考实现 `DSpodFL-main/src/Agent.py` 的 `gradient = param.data − param2.data`
（单步 SGD 漂移）**同口径**，只是把"单 mini-batch 步"换成本场景的"整 epoch 漂移"；
删除 `/num_local_epoch` 归一化与 L2≤1.0 过度裁剪，仅保留 `max_grad_norm=100` 的
数值安全阀（整段漂移的 L2 范数量级约 0.1–1，远低于阈值，正常情况下不触发）。

**聚合与梯度步的耦合方式（关键修正）**：本框架的 `train()` 就地对 `self._model`
施加本地训练，即 Eq.(2) 的 `−α(k)·g_i(k)·v_i(k)` 项已经体现在训练后的模型中
（官方 Agent.py 的等价语义：梯度在临时副本上计算、模型不被原地训练，再
`param += aggregation − gradient`，最终 θ_new = θ_k + aggr + step）。
旧实现对"已训练模型"又减一次 `g_i(k)`，导致本地步长被**二次施加**
（旧口径等效 ×1.2，整 epoch 漂移口径下为 ×2），与 Eq.(2) 不符。
修正后 `dspodfl_update` 对已训练模型仅再施加聚合项：
θ_i(k+1) = θ_trained + aggr_i = θ_i(k) + step + aggr_i，与官方实现的结果严格一致；
`gradient_state` 仅用于日志与数值安全检查。

**聚合逻辑**：`dspodfl_avg` 严格按 Eq.(2) 计算 `Σ_j r_ij·(θ_j−θ_i)·v̂_ij(k)`，
r_ij 为 MH 权重；其中 v̂_ij(k) 的判定落在**发送方**（链路被使用 ⇔ 发送方在该链路广播，
信箱仅收录此类模型），接收方聚合全部有效邻居——避免异步下两端重复判定把链路
可用性压成 b_ij²（详见第 3 节第 7 项）；更新阶段对已训练模型仅施加聚合项
（本地漂移已由训练就地施加，不重复施加）。

**时间口径自洽**：`simulate_train_time` 的 R 参数由固定 `num_local_epoch` 改取
本轮实际决策的 E_i(k)（v_i(k)=0 时训练时间为 0，沿用 carry 现有逻辑）。
FLOPs 公式 T=D×R·C/f_i、设备频率、样本数估计逻辑完全不变——即"样本估计训练时间"
未被破坏，只是按算法真实执行的 epoch 数计费。

### 2.3 与论文的对应关系及收敛性影响

- **论文 Sec 3.1**："we allow for autonomy in the number of SGDs conducted …"——
  本地 epoch 粒度正是这一自主性的落地：每轮的 SGD 工作量由算法决策（而非固定配置）决定。
- **Eq.(2)/Algorithm 1 结构**：v_i(k)、v̂_ij(k)、r_ij 的角色不变；g_i(k) 由"一个 mini-batch
  梯度步"变为"E 个本地 epoch 的累积漂移"。后者仍是对 ∇F_i(θ_i) 的有界方差随机估计
  （Assumption 4.3-(a) 的方差上界按 E_i 放大，仍有限），因此 Lemma 4.7/4.8 的界仍然成立，
  仅 ψ 项略有增大——以略大的单轮方差换取显著更短的轮次时长与更频繁的聚合。
- **Assumption 4.3-(c)**（噪声与 v_i 不相关）：E_i(k) 由 v_i(k)=1 时的独立均匀采样决定，
  与梯度噪声独立，假设成立。
- **缩短偏差分歧**：E_i(k)∈{1..5}（均值 3）使单轮本地漂移降至全量训练的约 60%，
  客户端模型偏离全局平均的程度减小，直接减小 Lemma 4.8 共识误差的源项；
  同时轮次时长同比缩短，单位仿真时间内聚合次数增加，共识收缩更快
  （ρ(Φ) 不变但等效迭代频率提升）。

---

## 3. 目标三：算法层收敛加速修正汇总

| # | 问题（修改前） | 修改 | 论文依据 / 收敛性影响 |
|---|---|---|---|
| 1 | d_i 每轮重采样 U(0.5,0.9)，与算力无关，E[d]≈0.7 | 按算力等级固定 d_i∈[0.7,1.0]，E[d]≈0.9 | Def 4.6；Sec 4.4：d_min↑ ⇒ ρ(Φ)↓、gap↓ |
| 2 | b_ij 固定 0.7，与链路质量无关 | 按 GE 稳态成功率固定 b_ij∈[0.784,0.884] | Appendix E.4：b_ij↑ ⇒ ρ̃↓ ⇒ 共识误差↓、Prop 4.10 对 α 的上界放松 |
| 3 | 梯度 /5 + L2≤1.0 裁剪，有效学习率被压低约两个数量级 | 整 epoch 漂移直接进入 Eq.(2)，仅保留 100 的安全阀 | Eq.(2)；官方 Agent.py 同口径；有效步长恢复至与 DFedAvg 同量级 |
| 3b | **聚合与梯度步耦合错误**：train() 已就地施加本地漂移，dspodfl_update 又减一次 g_i(k)，本地步长被二次施加（旧 ×1.2 / 新口径 ×2） | 更新阶段对已训练模型仅施加聚合项（θ(k+1)=θ_trained+aggr，与官方 Agent.py 结果严格一致），gradient_state 仅作日志/安全检查 | Eq.(2)；官方 Agent.py 的 param+=aggr−gradient 语义（模型不原地训练时二者等价） |
| 4 | v_i=1 时固定跑满 5 epoch，本地漂移最大且不可调 | E_i(k)~U{1..5} 决策，均值 3 | Sec 3.1 自主性；本地漂移↓、聚合频率↑ |
| 5 | `lr_schedule: inverse` 是死代码（从未写入 optimizer），配置具有误导性 | 默认 `constant`（α=0.01，与 DFedAvg 对齐）；inverse 真正接入 optimizer | Prop 4.10：常步长满足约束 ⇒ 几何收敛率 O(ρ(Φ)^K)；递减步长次线性率，不利于快速达标 |
| 6 | v̂_ij 两端各自独立采样（异步适配） | 保持（文档化偏差） | Assumption 4.3-(b) 跨链路不相关仍成立；异步仿真下两端 round 计数器不同，无法共享同一次判定，属于合理的异步适配 |
| 7 | **接收侧重复门控**：发送方已按 v̂_ij 门控广播，接收方聚合时又用本轮重新采样的 v̂_ij 过滤一次，链路有效可用性变为 b_ij²（旧 independent 模式仅 0.49） | v̂_ij 仅在发送方生效（信箱仅收录被使用链路上到达的模型），接收方聚合全部有效邻居 | Def 4.6：b_ij=E[v̂_ij] 应为链路单次判定概率而非 b²；有效通信频率回升至 b_ij，ρ̃ 进一步减小 |
| 8 | （已验证后回退）曾按轮重建 optimizer 重置动量：E_i(k) 平均仅 3 个 epoch（约 24 个 batch），动量每轮从零开始、永远达不到稳态，实测显著拖慢中期收敛（alpha=0.3 下达 0.35–0.45 慢 8–26%） | 恢复跨轮持续动量（本框架原有行为）：本地 epoch 内动量持续累积，聚合造成的模型跳变相对漂移量很小，陈旧速度仍近似指向下山方向 | 实现细节（官方 Agent.py 无动量；DFedAvg 每轮重建但单轮 5 epoch 动量可发育完全）；持续动量避免小 epoch 轮的重启开销 |

**理论前提复核**：图渐近连通（Assumption 4.4）——b_ij>0 且图连通 ⇒ 成立；
d_min>0（非凸条件，Prop G.6 / Theorem 4.12）——d_min≈0.6 ⇒ 成立；
双重随机混合矩阵——MH 权重与 v̂ 门控不改变 R 的双重随机性（P(k) 逐次实现仍为
对称双重随机矩阵的随机实现）⇒ 成立。

**预期加速机制**（待实验验证）：单轮计算量降至约 60%（E 均值 3/5）× 参与率 0.9
≈ DFedAvg 的 54% 的本地训练时长，换来约 1.7 倍的轮次/聚合频率，且每轮本地漂移
仅为全量的 60%（偏差分歧显著缩小）；有效链路可用性回到 b_ij（修正接收侧重复
门控后不再打 b² 折扣），动量按轮重置避免陈旧速度拖累。综合效果：单位仿真时间内
本地训练量约为 DFedAvg 的 90%，聚合频率约 1.7 倍，模型更新基准更"新鲜"，
与论文 Sec 5"按资源可用性选择偶发概率加速达标"及 Sec 4.4"d_min↑、ρ̃↓ 收敛更快"
的结论一致。

---

## 4. 改动文件清单

| 文件 | 改动 |
|---|---|
| `experiment/config/config_dspodfl.yaml` | 新增 `compute_aligned`/`link_quality` 模式、`d_base`、`max_local_epoch`/`local_epoch_min`/`local_epoch_mode`、`max_grad_norm=100`；`lr_schedule` 默认 `constant`；旧模式全部保留 |
| `experiment/src/client.py` | DSpodFL 专区：`set_dspodfl_environment()`（注入固定 b_ij）、`_ensure_dspodfl_d_i()`（按算力固定 d_i）、`sample_sporadic_indicators()`（固定概率 + E_i(k) 决策）、`train()`（E_i(k) 控制本地轮数、整 epoch 漂移梯度、α(k) 写入 optimizer）、`simulate_train_time()`（R=E_i(k)）、`compute_dspodfl_lr()`/`_apply_dspodfl_lr()`（修复死代码）、概率访问器返回固定环境概率 |
| `experiment/src/carry.py` | 仅初始化期：`_compute_dspodfl_link_probs()`（GE 稳态成功率）与 `_init_clients` 中的注入调用、环境对齐摘要日志；**事件循环与时间估算逻辑零改动** |
| `experiment/DSpodFL_OPTIMIZATION_NOTES.md` | 本文档 |

未改动：`time_estimator.py`、`link_quality.py`、`record.py`、`communication.py`、
carry 事件处理函数、DFedAvg/DFedSAM/DSGD 全部代码路径。
