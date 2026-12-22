# SAPO：DFL 共享非对称预条件优化实现报告

> 版本：v0.1（研究原型）  
> 实现分支：`feature/sapo-shared-asymmetric-optimizer`  
> 适用工程：`experiment/` 下事件驱动、异步、P2P DFL 模拟器  
> 方法名：`method.name: sapo`

## 1. 目标与定位

本方案将“思路 1”落实为 **SAPO（Shared Asymmetric Preconditioned Optimization，共享非对称预条件优化）**。

目标不是改变神经网络前向计算，也不是在训练后寻找置换矩阵，而是在客户端本地优化阶段，对隐藏神经元的参数更新施加一组**所有客户端共享、按神经元位置区分、确定性生成的正对角预条件系数**。

希望验证的研究假设是：

> 当 DFL 各节点从相同初始化出发时，共享的神经元级非对称优化几何可以打破普通 SGD 更新规则的置换等变性，使节点在训练中更倾向于沿着共同的神经元坐标偏好演化，从而减少参数平均时由置换错位引起的更新抵消，并改善达到目标精度所需的训练时间或通信轮数。

必须严格区分三个命题：

1. **数学上可证明：** 非恒定、位置特异的对角预条件器通常不与非平凡神经元置换交换，因此优化更新不再具有普通 SGD 的置换等变性。
2. **需要实验验证：** 这种共同优化偏好是否能减少真实 DFL 客户端的神经元错位。
3. **需要实验验证：** 错位减少是否进一步降低聚合抵消并加速收敛。

SAPO 不会从数学上消除网络函数的置换对称性，也不保证不同 Non-IID 客户端学习到相同的语义特征。论文表述应使用“bias / discourage / reduce permutation-induced misalignment”，不要写成“eliminate permutation symmetry”或“guarantee neuron semantic alignment”。

## 2. 仓库现有训练链路与改造位置

本次按仓库当前代码结构设计，而不是另建一套 DFL 训练框架。

| 文件 | 现有职责 | SAPO 改造 |
|---|---|---|
| `experiment/src/config_loader.py` | 方法层注册、配置解析 | 将 `sapo` 加入合法方法；读取并校验 SAPO 参数 |
| `experiment/src/client.py` | 客户端模型、持久化 SGD、local epoch/batch 训练 | 构造预条件器；在两个普通 SGD 更新入口统一调用 `_optimizer_step()` |
| `experiment/src/carry.py` | 异步事件循环、客户端装配、结果/断点管理 | 支持共享初始化；输出配置；把 SAPO 参数纳入 checkpoint fingerprint |
| `experiment/run_experiment.py` | CLI 与实验入口 | 识别 `--method-name sapo` 并显示方法说明 |
| `experiment/src/sapo/` | 新增方法模块 | SAPO 配置与架构适配预条件器 |
| `experiment/config/` | 实验 YAML | 新增默认 SAPO 参数及 CIFAR-10 样例 |
| `experiment/tests/test_sapo.py` | 单元测试 | 验证共享系数、置换非交换、SGD 退化和架构映射 |

工程中的训练更新顺序是：

`zero_grad -> forward -> loss.backward -> (optional gradient mask) -> optimizer.step`

SAPO 插入在最后一步之前。它不修改 mailbox、P2P 消息、邻居选择、DFedAvg/DSGD/DSpodFL 聚合方程，也不向 `state_dict` 增加参数。

## 3. 方法定义

### 3.1 共享的神经元坐标系

对于第 (l) 个隐藏层，定义神经元级正缩放向量：

[
d_l = (d_{l,1},ldots,d_{l,n_l}),qquad
D_l = operatorname{diag}(d_l).
]

所有客户端使用相同的全局 seed、层标识、模型结构与 SAPO 配置，因此相同层的 (D_l) 完全相同。

实现中为每层生成一个确定性排列的对数均匀码本：

[
r_{l,j}in[-s_l,s_l],qquad d_{l,j}=exp(r_{l,j}),
]

其中

[
s_l=min{s,;-log(d_{min}),;log(d_{max})}.
]

码本由固定长度的 SHA-256 层级 seed 派生，再由局部 CPU generator 打乱。不同神经元获得不同缩放值；对数值对称使缩放的几何均值为 1。此过程不消耗客户端的全局随机流。

### 3.2 对 Linear / Conv 的映射

对全连接层 (W_linmathbb R^{n_l	imes n_{l-1}})，梯度预条件为：

[
widetilde G_l
=
D_l(G_l+lambda W_l)D_{l-1}.
]

等价的逐元素缩放矩阵为：

[
S_l=d_l d_{l-1}^{	op}.
]

偏置梯度按输出神经元缩放：

[
widetilde g_{b_l}=d_lodot(g_{b_l}+lambda b_l).
]

对普通卷积层，采用输出通道与输入通道的同样映射，并在 kernel 高宽维广播：

[
widetilde G_l[o,i,:,:]
=
d_{l,o},d_{l-1,i},(G_l[o,i,:,:]+lambda W_l[o,i,:,:]).
]

外部输入特征与最终分类 logits 不做置换编码，对应缩放取 1。每个隐藏通道在其产生层的输出轴和下一层的输入轴使用同一个缩放值，从而保持跨层坐标一致。

对卷积网络展平后的 NCHW 特征，按 channel-major 顺序使用 `repeat_interleave(spatial_size)` 扩展通道缩放向量，与 PyTorch flatten 索引顺序一致。

### 3.3 与 SGD momentum 的结合

预条件器在 `optimizer.step()` 前直接修改梯度，因此持久化的 SGD momentum buffer 接收的是预条件后的梯度：

[
v_l^{t+1}=mu v_l^t+widetilde G_l^t,qquad
W_l^{t+1}=W_l^t-eta v_l^{t+1}.
]

仓库的权重衰减由 SAPO 在预条件前折入梯度，并临时将 optimizer group 的 `weight_decay` 置零，避免重复施加或让 weight decay 绕过预条件器；step 后恢复原值。`strength=0` 时缩放矩阵是全 1，应该退化为原始 SGD（包括 momentum 与 weight decay）。

当前实现面向仓库现有的 SGD + momentum 训练路径，不宣称兼容 Adam/AdamW 或 SAM。SAPO 与 `dfedsam` 在配置阶段明确拒绝组合。

## 4. 置换非等变性的数学依据

以单个隐藏层的参数向量 (	heta) 为例，记普通损失满足置换不变性：

[
F(P	heta)=F(	heta),
]

其中 (P) 为隐藏神经元置换矩阵。由链式法则：

[

abla F(P	heta)=P
abla F(	heta).
]

普通 SGD 更新 (T(	heta)=	heta-eta
abla F(	heta)) 因而满足：

[
T(P	heta)=P T(	heta).
]

现在将更新变为：

[
T_D(	heta)=	heta-eta D
abla F(	heta).
]

那么：

[
T_D(P	heta)-P T_D(	heta)
=
eta(PD-DP)
abla F(	heta).
]

若 (D) 的对角元素两两不同，则任何交换不同缩放位置的非平凡置换 (P) 都满足：

[
PD
e DP.
]

因此，对一般梯度方向：

[
T_D(P	heta)
e P T_D(	heta).
]

多层模型中的参数置换作用为：

[
W_lmapsto P_lW_lP_{l-1}^{	op},
]

而 SAPO 的梯度映射为：

[
G_lmapsto D_lG_lD_{l-1}.
]

只要对应隐藏层的 (D_l) 不是标量矩阵，非平凡的隐藏层置换通常不再与预条件更新交换。

**这个证明的精确含义：SAPO 打破了优化器更新映射对隐藏层置换的等变性。** 它并没有改变前向函数本身，网络仍存在函数层面的置换等价表示。共同的 (D_l) 只是给所有客户端同一个位置相关的优化偏好。

## 5. 当前代码实现状态

### 已接入

- `method.name: sapo` 已注册到配置解析器。
- 新增 `experiment/src/sapo/config.py` 与 `preconditioner.py`。
- 客户端在初始化后构建确定性预条件器，两个普通 SGD batch 更新入口统一经过 `_optimizer_step()`。
- 预条件器对模型前向和 `state_dict` 无改动，不新增通信 payload。
- `experiment.shared_init: true` 现在会让所有客户端使用相同初始化 seed；默认 `false` 保留旧实验逐客户端不同 seed 的行为。
- SAPO 启用时强制 `shared_init: true`，并拒绝与 DFedSAM/SAM 同时使用。
- SAPO 主实验禁止同时开启 `analysis.align`（BFS 训练时置换对齐），避免把收益归因混淆；仅记录指标的 `channel_align` 可保留。
- 断点配置指纹加入 `shared_init` 和 SAPO 参数。
- 新增 SAPO 默认参数、CIFAR-10 样例配置和单元测试。
- `run_experiment.py` 的 CLI 方法列表已补充 SAPO。

### 首版支持范围

| 模型 | 状态 | 说明 |
|---|---|---|
| MLP | 支持 | 为隐藏 Linear 层建立神经元缩放 |
| LeNet | 支持 | Conv1/Conv2 + FC1/FC2 隐藏神经元映射 |
| AlexCifarNet | 支持 | 2 个普通 Conv2d + 2 个隐藏 Linear 层 |
| CNN | 暂不支持 | 首版未为所有 CNN 变体建立显式层间通道映射 |
| ResNet / ResNet8 | 暂不支持 | 残差主分支与 shortcut 必须共享一致的通道缩放 |
| MobileNetV2 | 暂不支持 | 需要适配 grouped/depthwise convolution |
| VGG / BatchNorm 模型 | 暂不支持 | 需要显式处理 BN affine 参数及其通道坐标 |

未被适配器覆盖的可训练参数会在启动时触发错误，而不是静默跳过。不要为了让代码“跑起来”而移除完整覆盖检查。

## 6. 运行方式

在仓库的 `experiment/` 目录执行。

### 单元测试

```bash
python -m pytest tests/test_sapo.py -q
```

### 小规模 smoke test

```bash
python run_experiment.py \
  --config config/config_sapo_cifar10.yaml \
  --num-client 4 \
  --num-round 2
```

请先确认默认配置的 `system.data_dir` 指向实验机上的 CIFAR-10 数据目录，并按设备修改 `system.device`。

### SAPO 主实验

```bash
python run_experiment.py --config config/config_sapo_cifar10.yaml
```

### 同初始化的普通 DFL 对照

```bash
python run_experiment.py --config config/config_sapo_shared_init_baseline.yaml
```

### 参数建议

| 参数 | 首轮值 | 建议扫描 |
|---|---:|---|
| `strength` | 0.08 | 0、0.02、0.04、0.08、0.12、0.16 |
| `scale_min` | 0.80 | 0.85、0.80 |
| `scale_max` | 1.25 | 1.15、1.25 |
| `seed_offset` | 20261222 | 固定，不作为主要调参项 |
| `shared_init` | true | SAPO 主实验必须为 true |

先用 `strength=0` 做身份预条件器消融，再从小强度开始，避免一开始引入过大的优化器条件数变化。

## 7. 实验设计与必须报告的指标

### 7.1 最小对照组

1. **DFL-Dense-SharedInit：** 普通 DFL，`shared_init=true`。
2. **SAPO-(s=0)：** 验证实现退化性质及共同初始化控制。
3. **SAPO-(s>0)：** 主方法。
4. **DFL-Dense-IndependentInit：** 原仓库默认不同客户端初始化，用于外部参照，不作为 SAPO 主因果比较。
5. **TNA-PFN / PAN：** 与训练时对齐方法比较；不需要同时叠加使用。
6. **Random/Neuron-wise LR control：** 判断收益是否来自共享的、固定位置编码的优化几何，而不是任意学习率缩放。

主比较必须保证数据划分、拓扑、客户端数、local epoch、batch size、学习率、momentum、weight decay、初始化 seed、仿真停止条件一致。

### 7.2 核心指标

| 指标 | 目的 |
|---|---|
| 达到目标精度所需虚拟时间 / wall-clock | 直接验证训练速度 |
| 达到目标精度所需 DFL 事件数或每客户端通信轮数 | 直接验证通信轮次效率 |
| Accuracy vs. virtual time / events | 比较完整收敛曲线 |
| 神经元最优匹配的非对角比例或置换距离 | 量化训练后的排列错位；Hungarian 仅用于离线测量 |
| Linear Mode Connectivity loss barrier | 检查客户端模型能否直接线性插值 |
| 原始梯度聚合范数与 Oracle-permutation 后范数之差 | 分离置换引起的梯度抵消与一般 Non-IID 梯度冲突 |
| 最终准确率、方差、训练稳定性 | 确保加速不是以明显精度损失换来 |
| 额外本地计算时间 | 量化 SAPO 引入的预条件开销 |

建议至少使用 3 个随机种子，优先在 CIFAR-10、AlexCifarNet 上完成闭环；随后再测 CIFAR-100、LeNet/MLP 和不同拓扑。Dirichlet α 可先选 0.1、0.3、0.5；拓扑至少包含 ring、random/exp 中的两种。

### 7.3 必须做的消融

- `strength=0`：确认纯 identity preconditioner 不改变 vanilla SGD。
- 不同 `strength`：确认是否存在非单调的速度/精度权衡。
- 同一组 scale 对所有 peer vs. 每个 peer 独立 scale：验证“共享”是否是关键。
- 固定位置编码 vs. 每轮重采样：验证持续的坐标偏好是否必要。
- 仅 hidden output scaling vs. 输入/输出耦合 scaling：验证完整 (D_lG_lD_{l-1}) 映射的必要性。
- shared initialization vs. independent initialization：明确算法适用边界。
- 同步/异步强度、不同邻居度数：判断事件异步性是否会削弱共同优化偏好。

## 8. 落地指示与验收清单

### P0：先保证实现正确

- [ ] `pytest tests/test_sapo.py` 全部通过。
- [ ] MLP、LeNet、AlexCifarNet 的 adapter 对所有可训练参数实现覆盖。
- [ ] 相同 seed、相同模型、相同 layer key 的各客户端 (D_l) 完全一致。
- [ ] 不同隐藏神经元缩放值确实不同；非平凡置换矩阵与 (D_l) 不交换。
- [ ] `strength=0` 与普通 SGD 的参数更新逐步数值一致。
- [ ] SAPO 不新增 `state_dict` 键，不改变传输模型字节数。
- [ ] `shared_init=false` 时原有方法初始化行为不变。
- [ ] `method.name=sapo` + `shared_init=false`、不支持模型或 DFedSAM 组合均明确报错。

### P1：确认训练链路闭环

- [ ] 4 客户端、2 轮 smoke test 成功。
- [ ] 检查每个客户端日志的 SAPO seed / scale summary 一致。
- [ ] 检查 checkpoint 保存后恢复，配置 fingerprint 可校验。
- [ ] 同一配置重复运行能复现预条件系数与初始化。
- [ ] 对比普通 DFL 与 SAPO 的数据、拓扑和初始化完全一致。

### P2：证明研究假设

- [ ] 训练中按固定间隔离线测量客户端神经元匹配/置换距离。
- [ ] 报告 LMC barrier，而不仅是 test accuracy。
- [ ] 报告置换前后梯度聚合抵消指标。
- [ ] 报告达到相同目标准确率的时间与通信轮数。
- [ ] 做多个 seed、Non-IID 程度与拓扑的稳健性实验。
- [ ] 统计 SAPO 的额外计算开销，确认净收益。

## 9. 目前的限制与下一步

- 这是第一版可运行研究原型，不是已经证明有效的最终算法。
- 当前对 SGD momentum 路径做了接入；SAM/ASAM 被拒绝，Adam/AdamW 未适配。
- 首版架构适配只覆盖 MLP、LeNet、AlexCifarNet。扩展 ResNet 必须让残差相加两侧的通道预条件一致；扩展 MobileNet 必须显式适配 depthwise/grouped convolution；扩展 BN 模型还要为 BN affine 参数建立通道映射。
- 共同初始化是 SAPO 首轮研究的控制条件，不代表未来只能工作在共同初始化 DFL。独立初始化可作为后续压力测试。
- 若 SAPO 降低了置换错位却未加速收敛，应进一步检查优化器条件数、梯度尺度、Non-IID 梯度冲突与事件异步性，而不能仅凭置换度量判断方法成功。

**最终验收标准不是“预条件器能运行”，而是同初始化同设置下，SAPO 在统计显著性上降低置换相关聚合损失/抵消，并在目标精度下取得可重复的时间或通信轮数收益，同时不显著损害最终精度。**
