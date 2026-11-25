# PlanE 异步 DFL 仿真器：GPU 利用率与 IO 瓶颈分析、单卡优化与多客户端并行可行性方案

> 范围：单进程、单卡（`cuda:1`）、串行事件驱动的 PlanE 异步去中心化联邦学习仿真器。
> 目标：分析"显卡利用率偏低、多数时间处于等待"的根因；提出单卡利用率优化方案；评估多客户端并行加载与同时训练的可行性；并针对"信箱不落盘时的崩溃恢复"与"同构模型批处理的数据对应性与隔离"两项疑虑给出**可保证**的机制与结论。
> 约束（已与用户确认）：单卡内提利用率（不改事件驱动虚拟时间语义）；速度优先（允许关闭 cuDNN 确定性）；当前仅 `cuda:1` 单卡（多卡仅作可行性设计）；本次仅交付本分析+方案文档，**不改动现有代码**。

---

## 1. 现状与执行模型概览

PlanE 的核心是一个**单进程、单 GPU、严格串行**的事件驱动仿真器 `AsyncDFLSimulator`（`src/carry.py`）。其运行骨架：

- 启动时构建 `num_client`（默认 20）个 `Client` 对象，每个持有**独立**的 `nn.Module`、`optimizer`、数据 `Subset` 与信箱（`Mailbox`）。
- 主循环 `_run_event_loop` 通过 `heapq` 按**虚拟时间**（`sim_time`）逐个 `heappop` 事件执行；事件类型包括 `TRAIN_START`、`TRAIN_FINISH`、`MODEL_ARRIVE` 等。
- 任一时刻只有**一个**客户端在执行 `client.train()`，占用唯一的 `cuda:1`；其余 19 个客户端在 CPU 上处于空闲。

```673:743:src/carry.py
# _run_event_loop 关键结构（串行事件循环）
while self.event_queue and not self._stop:
    event = heapq.heappop(self.event_queue)
    ...
    if event.type == EventType.TRAIN_START:
        self._handle_train_start(event)
    elif event.type == EventType.TRAIN_FINISH:
        self._handle_train_finish(event)
    elif event.type == EventType.MODEL_ARRIVE:
        self._handle_model_arrive(event)
```

训练广播时，对**每个邻居**执行一次 `copy.deepcopy`，再交给信箱落盘：

```1174:1184:src/carry.py
# _handle_train_finish 中广播负载构造（CPU 深拷贝 × 邻居数）
for dst in neighbors:
    payload = Event(
        time=arrival_time, type=EventType.MODEL_ARRIVE,
        src=client_id, dst=dst,
        info=NeighborInfo(
            ...,
            model=copy.deepcopy(pruned_model),   # 每个邻居一份深拷贝
            ...
        ),
    )
```

模型到达后写入信箱（**落盘**）：

```164:193:src/communication.py
# Mailbox.receive：每次传输 torch.save 到磁盘
def receive(self, info: NeighborInfo) -> bool:
    ...
    filepath = os.path.join(self.cache_dir, filename)
    if info.model is not None:
        torch.save(info.model, filepath)   # 热路径磁盘写
        info.model_path = filepath
        info.model = None
```

聚合时再从磁盘**回读**：

```84:95:src/communication.py
# Mailbox.load_model：每次聚合 torch.load 回读
def load_model(self) -> nn.Module:
    model = torch.load(self.model_path, map_location="cpu", weights_only=False)
    return model
```

---

## 2. 根因分析（GPU 利用率低 / 等待时间长）

### 根因 A（结构性）：串行事件循环 + 单卡

`_run_event_loop` 串行处理事件，任一时刻仅 1/20 客户端在 GPU 上训练。即使 20 个客户端的训练时间之和被"无缝"串起来，**每个客户端内部**仍受两种拖慢：

1. **小 batch + 轻量模型的低 SM 占用**：默认 `batch_size=128`，模型 `AlexCifarNet` 为轻量卷积网络，单 batch 的计算量不足以打满 GPU 流多处理器（SM），出现"算得太少、启动开销占比高"。
2. **每轮的 CPU/GPU 内存抖动与强制同步**（见根因 E）。

> 说明：结构性串行是仿真语义决定的（异步 DFL 必须按虚拟时间推进），本方案**不改动**该语义；优化聚焦于"单客户端训练内部"与"客户端间切换开销"。

### 根因 B（GPU 空等）：`DataLoader(num_workers=0)`

`client.train()` 中全量训练与子集训练的 `DataLoader` 均使用默认的 `num_workers=0`，数据增强（`RandomCrop` / `RandomHorizontalFlip`）在主线程**同步**执行：

```1358:1360:src/client.py
# 全量训练 DataLoader（num_workers 缺省 = 0）
loader = DataLoader(
    self._trainset, batch_size=self._batch_size, shuffle=True,
)
```

```1327:1330:src/client.py
# 子集训练 DataLoader（num_workers 缺省 = 0）
loader = DataLoader(
    subset_dataset, batch_size=self._batch_size, shuffle=True,
    collate_fn=lambda batch: collate_subset(batch, self._trainset, self._device),
    num_workers=0)
```

后果：GPU 完成第 k 批后，必须**空等**主线程完成第 k+1 批的 CPU 增强 + 拷贝，CPU 与 GPU 计算无重叠 → GPU 利用率被数据管线卡住。

### 根因 C（磁盘 IO，最重）：信箱每轮 save/load + 检查点阻塞

- 信箱：每次 `MODEL_ARRIVE` → `torch.save`；每次 `dfed_avg` → `torch.load`。按 20 客户端 × 约 0.3 密度邻居 × 80000 轮估算，save/load 各达**千万级**次数。
- `DFL_MAILBOX_KEEP_FILES=1`（沙箱批量删除保护机制要求）使 `.pt` 在 `/mnt` 网络挂载上**持续累积**，既不删又反复读写，是最大非必要 IO。
- 检查点：`checkpoint.async_write=false`（默认），每 `interval_seconds=100` 秒**阻塞式** `torch.save` 全量状态（全部客户端模型 + 优化器 + 事件队列 + RNG）：

```159:239:src/checkpoint.py
# maybe_save / save：默认同步阻塞写
def save(self, simulator, force: bool = False):
    ...
    torch.save(state, tmp_path)   # 阻塞式全量序列化
    os.replace(tmp_path, final_path)
```

### 根因 D（确定性）：cuDNN deterministic + benchmark=False

`carry.py` 在 CUDA 下强制确定性，牺牲卷积吞吐：

```110:127:src/carry.py
if self.device.type == "cuda":
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
```

确定性卷积算法通常慢于非确定性算法（尤其 `AlexCifarNet` 这类 conv 密集小模型），属"为可复现性付费"。

### 根因 E（GPU 内存抖动）：每轮 `to(device)/.cpu()` + `empty_cache()`

每轮训练前后：

```1255:1255:src/client.py
self._model.to(self._device)        # 整模型 H2D
```

```1440:1442:src/client.py
self._model.cpu()
if self._device.type == "cuda":
    torch.cuda.empty_cache()        # 强制 CUDA 同步 + 缓存清空
```

`empty_cache()` 会触发一次设备同步并释放所有未用缓存，破坏内存池复用；每轮整模型在 CPU/GPU 间往返也引入可观尾延迟。在串行循环里，这些"客户端切换开销"被放大 20 倍。

---

## 3. 磁盘 IO 分类（直接回答用户子问题）

用户的两点直觉——"非增长数据（数据集）放内存、增长型缓存模型保持磁盘避免 OOM"——核对现状如下：

| 类别 | 现状 | 是否增长 | 结论与动作 |
|------|------|----------|------------|
| **数据集** | CIFAR 系列本就全量载入内存；TinyImageNet `preload_data=true` 内存常驻（`_PreloadedDataset`） | 否 | **已在内存，无需改动**。其瓶颈在 `num_workers=0`（根因 B），而非磁盘。 |
| **信箱模型缓存** | `get_valid_neighbor_info` 按邻居仅保留"已到达中最新一个" | 内存态**有界**（≤ 邻居数/客户端） | **适合内存化**，消除热路径 save/load；仅断点/检查点落盘。 |
| **检查点/断点** | `keep_generations=2` 限制历史代际 | 有界 | **保留磁盘合理**；改异步写避免主循环阻塞。 |

**关键结论**：

1. 数据已在内存 —— "多开 loader 加速数据加载"的答案是**肯定的**（见 §4.1），但加速的是**数据增强/预处理流水线**（让 CPU 增强与 GPU 重叠），而不是"把数据集从磁盘搬到内存"（数据集本就在内存）。
2. 真正"持续增长的磁盘占用"来自 `KEEP_FILES=1` 下未删除的信箱 `.pt`，而非数据集。正确落点是**内存工作信箱（有界）+ 仅检查点落盘 + 结束统一清理**，既消除最重 IO，又不会 OOM（内存态上界固定）。

---

## 4. 单卡利用率优化实现思路

> 所有改动均不改虚拟时间语义；GPU 仍按事件串行推进，但每个事件内部与事件间切换被加速。

### 4.1 多 worker 数据加载（消除 GPU 空等，根因 B）

- **改动点**：`client.py` 两处 `DataLoader`（全量 ~L1358、子集 ~L1327）。
- **做法**：
  ```python
  num_workers = max(1, min(os.cpu_count() // 2, 8))
  loader = DataLoader(
      dataset, batch_size=bs, shuffle=True,
      num_workers=num_workers,
      persistent_workers=True,
      prefetch_factor=2,        # 预取 2 批，掩盖增强延迟
      worker_init_fn=seed_worker,   # 见下方复现性注意
      pin_memory=(device.type == "cuda"),
  )
  ```
- **收益**：CPU 增强/解码在子进程并行，GPU 计算与下一批数据准备重叠，消除根因 B 的批间空等。
- **⚠ 复现性注意**：多 worker 下增强随机性默认使用全局 RNG，会被多进程切分导致非确定。必须实现 `worker_init_fn`，按 `torch.utils.data.get_worker_info().seed` 为**每个 worker 独立播种**（例如 `torch.manual_seed(worker_info.seed)` 后再置 NumPy/random），保证两次同 seed 运行增强序列一致。速度优先模式下可放宽，但建议保留该接口。

### 4.2 同构模型 CUDA stream / 微批并发（单卡内，根因 A-1）

- **核心约束（见 §5.2）**：**绝不共享参数**做单一前向。此处"并发"指"独立模块的调度并发与预取重叠"。
- **做法**：
  - **单客户端内预取流**：用独立 `copy_stream = torch.cuda.Stream()` 把下一批 `x/y` 的 H2D 拷贝与当前批计算重叠，以 `torch.cuda.Event` 同步，避免当前批等下批拷贝。
  - **客户端切换流水线**（进阶）：在客户端 `i` 的 GPU 计算进行的同时，提前把客户端 `i+1` 的模型权重 H2D 到另一块预留显存（仍串行执行 `train`，仅重叠搬运）。
- **收益**：提升 SM 占用率与内核启动/搬运重叠，缓解"小 batch 低占用 + 切换开销"。
- **注意**：单卡 stream 并发**不增加总算力**，仅提升利用率与重叠；需评估多份权重同驻 GPU 的显存峰值（见 §4.3 / 保障 G6）。

### 4.3 消除每轮 GPU 内存抖动（根因 E）

- **改动点**：`train()` / `test()` / `dfed_avg()`。
- **做法**：
  - 移除每轮 `torch.cuda.empty_cache()`（仅在确需释放大块显存时按需调用）。
  - 避免每轮整模型 `to(device)` / `.cpu()` 往返：AlexCifarNet 极小，可考虑"活跃客户端权重常驻 GPU"；ResNet/VGG 等较大模型采用"活跃客户端常驻 + 其余留 CPU + 训练前即时 H2D"策略，并用显存预算控制（保障 G6）。
- **收益**：消除每轮整模型拷贝与强制同步尾延迟（在 20 客户端串行中被放大）。

### 4.4 速度优先关闭确定性（根因 D）

- **改动点**：`carry.py` 确定性设置段（~L110–127）。
- **做法**：新增配置 `experiment.deterministic`（默认 `true` 保持可复现）；速度实验置 `false` →
  ```python
  if not deterministic:
      torch.backends.cudnn.deterministic = False
      torch.backends.cudnn.benchmark = True
      torch.use_deterministic_algorithms(False)
  ```
- **注意**：牺牲逐比特可复现（同 seed 两次曲线可能微偏）；仅用于速度对比实验，复现类实验保持 `true`。

### 4.5 信箱内存化（消除最重 IO，根因 C）

- **改动点**：`communication.py` `Mailbox`。
- **做法**：工作信箱改为在 CPU 内存持有 `nn.Module`（有界），**消除每轮 `torch.save/load`**；仅在断点/检查点 `save` 时物化到磁盘，运行结束 `clear_all` 统一清理（`KEEP_FILES` 仅作兜底）。
  - 复用/扩写现有 `snapshot_into` 使其在内存态下也能把模块 `torch.save` 到 `checkpoint/gen_<idx>/mailbox/`；复用 `get_state/load_state` 断点逻辑。
- **收益**：消除千万次级 `/mnt` 落盘/回读，是单项最大收益来源。
- **约束**：内存态有界（≤ 邻居数/客户端），不会 OOM（见 §5.1）。

### 4.6 异步检查点（根因 C-检查点）

- **改动点**：`checkpoint.py` + 配置 `checkpoint.async_write` 默认改 `true`。
- **做法**：默认后台线程序列化 + 原子替换（`tmp_path + os.replace`，已有逻辑复用），主循环不阻塞。
- **注意**：异步写须保证"正在写时不删旧代"，与 `keep_generations` 回收窗口协调（回收只删已确认完成的旧代）。

---

## 5. 两项必须保证的疑虑：机制与结论

### 5.1 疑虑一：信箱不落盘时，崩溃/断电后 checkpoint 恢复若缺邻居模型如何处理

#### 5.1.1 关键事实（来自现有代码）

- **检查点本就持久化信箱 + 在途模型**：`get_checkpoint_state`（`carry.py` ~L854–911）在每次周期保存时，经 `client.get_state(mailbox_snapshot_dir=...)` → `Mailbox.snapshot_into`（`communication.py` ~L291–329）把**被引用**的邻居 `.pt` 硬链/拷贝到 `checkpoint/gen_<idx>/mailbox/`；同时在途的 `MODEL_ARRIVE` 负载（`info.model` 本就驻内存）由 ~L874–883 落到 `inflight/` 的 `.pt`。即：**检查点已经把"信箱 + 在途"物化到磁盘**，与信箱热路径是否落盘无关。
- **恢复时缺失模型已 best-effort 降级**：`Mailbox.load_state`（`communication.py` ~L375–433）对每个 `NeighborInfo` 校验 `model_path` 是否存在；缺失则先 `_try_relink`（在同发送者最近文件中 best-effort 找替身），仍缺失则**丢弃并视为一次丢包**（记录 `dropped`，从去重集移除），仅告警不崩溃。
- **`dfed_avg` 对 0 有效邻居走"仅本地模型"**：`client.py` ~L1530–1546 对 `model_path` 再做存在性过滤，有效邻居为 0 时不聚合、仅用本地模型，不会抛错。

#### 5.1.2 保证机制

1. **检查点边界处的持久化保持不变**：把工作信箱从磁盘改为内存，只去掉"每轮传输的热路径 save/load"，但周期检查点仍通过 `snapshot_into` 把**有界**信箱快照落盘（扩写 `snapshot_into` 支持"从内存 `nn.Module` 直接 `torch.save`"）。在途事件负载本就是内存态，已由 `get_checkpoint_state` 落盘。
2. **信箱内存态有界 ⇒ 不会因信箱导致 OOM**：每客户端至多保留"每个邻居 1 个最新到达模型"，总量 = `num_client × 平均邻居数 × 单模型大小`（20 × ~6 × AlexCifarNet ≈ 数百 MB），**上界固定**，不可能无限增长。这比 `KEEP_FILES=1` 的磁盘无限累积反而更安全。
3. **恢复语义正确**：崩溃后 `--resume` 回退到**上一个原子检查点**，损失仅为"距上次检查点以来的工作量"（有界，受 `interval_seconds` 约束）。信箱恢复自检查点 `gen_<idx>/mailbox/` 的 `.pt`。
4. **缺失/损坏邻居模型 → 降级为丢包**（框架已容忍）：任何恢复时缺失的邻居模型，按 `_try_relink` 失败 → 丢弃 → 视为一次链路丢包处理，与 Gilbert-Elliott / DSpodFL 既有丢包语义**完全一致**，异步聚合在数学上仍自洽，绝不崩溃。
5. **原子性兜底断电**：检查点采用 `tmp_path + os.replace` 原子替换（`checkpoint.py` ~L236–239）。断电若发生在写中途，旧检查点完好，恢复用上一版；`mailbox .pt` 在状态字典交换前已写完，不会出现"状态引用了尚未落盘的模型"的悬空引用。
6. **hardening（建议）**：把"在途 `inflight` 模型文件缺失"当前 `load_checkpoint_state` 中的**硬抛 `FileNotFoundError`** 改为 best-effort 跳过该事件（与信箱一致），使"断电恰好落在检查点写入中途"也只丢一个在途事件而非整体失败。

#### 5.1.3 结论一（可保证）

**安全且 OOM 安全。** 内存工作信箱 + 检查点物化（复用 `snapshot_into`/`get_state`/`load_state`）+ 既有"丢包容忍"恢复，使崩溃恢复正确；信箱上界有界，不会引发内存溢出；最坏数据损失受检查点间隔约束。

> **根本原则**：信箱是"按虚拟时间 `t` 已到达的各邻居最新模型"的**有界前瞻缓冲**，而非历史档案。检查点只需持久化这个有界集合即足够正确；早于检查点到达的旧模型本就不应被依赖——它们若"缺失"，等价于对应链路在该轮发生丢包，异步 DFL 本就容忍。

---

### 5.2 疑虑二：同构模型批处理能否保证"数据→对应模型"且"各模型处理相互隔离"

#### 5.2.1 关键澄清（决定安全性）

**不可把多个客户端的参数合并进同一个模型做共享前向/反向**——那样梯度会在客户端间混淆，无法得到 per-client 隔离的梯度。因此本方案的"批处理/并发"被严格定义为：**每个客户端仍持有独立 `nn.Module` + 独立 `optimizer`，仅用 CUDA stream 做"独立模块的并发调度与预取重叠"**，而非参数共享。

#### 5.2.2 保证机制

1. **数据—模型对应性是结构性的**：客户端 `i` 的数据来自其专属 `Subset` 索引（指向共享内存数据集），只喂给客户端 `i` 的 `self._model`，经客户端 `i` 的 `DataLoader`。不存在跨客户端的数据混入。
2. **隔离性由张量所有权保证**：每个客户端的 `self._model` 参数是独立对象（各自 `init_model` 构造），`loss.backward()` 只填充该模块的 `.grad`，`optimizer.step()` 只更新该模块；不同客户端**不共享任何参数张量**，因此前向/反向/梯度天然隔离。CUDA stream 仅决定"内核何时并行执行"，每个内核只操作自己的张量，无交叉污染。
3. **批内预取（intra-client）**：用独立 `copy_stream` 把下一批 H2D 拷贝与当前批计算重叠（以 `torch.cuda.Event` 同步），预取的仍是**同一客户端**的下一批，不跨客户端。
4. **防呆断言**：初始化时校验所有客户端参数张量 `id()` 全局唯一（捕捉任何意外共享引用）；并为"活跃客户端 → 专属 stream"建立映射表，文档化"stream 仅重叠执行、所有权不变"的不变量。
5. **高阶风险显式排除**：若未来要做"参数打包向量化训练"，需手工改写 forward 并保留 per-client 梯度切片——该方案**明确不在本次范围内**，作为风险点单列。

#### 5.2.3 结论二（可保证）

**可保证。** 独立 per-client 模块 + 独立数据管线，从结构上保证"数据→对应模型"与"处理隔离"；stream 并发只重叠独立内核、不共享参数 ⇒ 不存在跨客户端梯度污染。事件循环的串行虚拟时间顺序完全不变。

---

## 6. 新计划执行方案（两项保证成立前提下）

### 6.1 整体流程（单卡 `cuda:1`，不改虚拟时间语义）

1. **初始化**：数据集内存常驻（共享）；构建 N 个客户端，每个持有独立 `nn.Module` + `optimizer` + **内存有界信箱**；构建拓扑/链路模型；设定 device。
2. **事件主循环（顺序与现有完全一致）**：
   - `TRAIN_START` → `dfed_avg` 从**内存信箱**聚合（无盘）→ 多 worker + 单客户端内 `copy_stream` 预取重叠训练 → 移除每轮 `empty_cache` → 速度模式关确定性；
   - `TRAIN_FINISH` → 深拷贝写入各邻居**内存信箱**（无盘 save）→ 调度到达；
   - 周期**异步**检查点：把全量状态 + 有界信箱 + 在途负载**原子**落盘；
   - 进度/采集（`_do_collect`、日志开关）维持现状。
3. **收尾**：正常结束删除断点；异常中断保留（缓存式续跑）。

### 6.2 关键保障措施

- **G1 信箱有界 + 内存（OOM 安全）**：内存态上界固定，不会引发内存溢出。
- **G2 检查点原子 + 异步**：`mailbox .pt` 在状态交换前写完；`keep_generations=2` 限制历史代际；默认异步写不阻塞主循环。
- **G3 模块/优化器隔离**：初始化 `id()` 唯一性断言 + 活跃客户端 → 专属 stream 映射。
- **G4 多 worker 可复现**：`worker_init_fn` 按 `get_worker_info().seed` 独立播种，避免增强随机性退化。
- **G5 速度开关**：`experiment.deterministic` 默认 `true` 保持可复现，速度实验置 `false`。
- **G6 GPU 常驻预算**：仅活跃客户端权重驻 GPU，其余留 CPU；上传前做显存预算检查，防止峰值超显存。
- **G7 环境回退**：保留 `DFL_MAILBOX_INMEM=0` 开关，内存紧张时回退磁盘信箱，保证环境兼容。

### 6.3 异常恢复策略

- **R1 崩溃/断电**：`--resume` 回退上一原子检查点；信箱自检查点恢复；缺失邻居模型 → 丢包降级（结论一）；损失 ≤ 检查点间隔。
- **R2 OOM**：有界信箱从根上排除信箱型 OOM；GPU 常驻预算（G6）防止上传超峰；触及上限回退"按需 H2D、不常驻"。
- **R3 检查点代际损坏**：best-effort 丢包 + 告警；整代不可读时回退上一保留代（`keep_generations=2`），仍失败则明确报错退出。
- **R4 在途负载缺失**：将现有硬抛改为 best-effort 跳过该事件（hardening 项），避免单点文件损坏导致整体失败。
- **R5 监控验证**：用 `nvidia-smi` / `torch.cuda.utilization()` 对比基线 vs 优化，量化利用率与 wall-time 收益。

---

## 7. 多客户端并行训练可行性设计（单卡内落地 + 多卡预留）

### 7.1 可行性结论

- **模型结构一致** → 可共享同一套算子/计算图，便于批量调度与 stream 并发；**参数与数据不同** → 每客户端独立 `state_dict` + 独立数据索引（已是 `Subset`，可复用内存数据集仅索引不同），权重不可共用，需 per-client 缓冲区。
- **可行**，但须区分"单卡内并发"（本次落地，不改语义）与"真多卡并行"（预留，当前仅 `cuda:1`）。

### 7.2 实现思路（供后续落地参考）

1. **并行加载**：每客户端独立 `DataLoader`（多 worker）；共享预载数据集 + 每客户端 `Subset` 索引，避免重复解码。
2. **权重分桶**：同构 `state_dict` 结构一致，可用连续张量缓冲（`[num_client, ...]`）批量 `to(device)`，减少 H2D 次数；聚合加权求和（`dfed_avg` 已做）可向量化。
3. **并发执行**：CUDA stream per client group，用 `torch.cuda.Event` 在聚合点同步。
4. **信箱**：内存化（见 §4.5）；多进程下改用共享内存 / mmap。
5. **真多卡并行（仅设计）**：将客户端划分为 GPU 分组，每组一个进程/流；需重设计事件调度以在"虚拟时间串行、真实执行并发"之间保持一致——**保持虚拟时钟串行、真实执行并发**（并发仅加速真实计算），避免改动异步仿真语义。

### 7.3 注意事项

- **虚拟时间语义**：`simulate_train_time` 仅用于事件排序（虚拟秒），真实 wall 与虚拟解耦；真并发会改变"谁先到达"的虚拟顺序。建议保持虚拟时钟串行、真实执行并发。
- **显存峰值**：多客户端权重同驻 GPU 需预算（模型大小 × 并发数）。
- **RNG 不串扰**：每客户端已有独立 `init_seed`；并发须保证各 worker/stream 使用独立生成器。
- **聚合一致性**：并发下信箱读取须加锁/原子保护。
- **可复现性**：速度优先可放宽；需复现时禁用 stream 并发的非确定性。

---

## 8. 落地优先级与预期收益

| 优先级 | 改动 | 风险 | 预期收益 |
|--------|------|------|----------|
| **P0** | 信箱内存化 + 多 worker 数据加载 + 异步检查点 | 低 | 消除最重 IO 与 GPU 空等，wall 时间大幅下降 |
| **P1** | 速度优先关确定性 + 消除每轮 `empty_cache`/GPU 抖动 | 低–中 | 提升卷积吞吐、消除切换尾延迟 |
| **P2** | 同构模型 CUDA stream/微批并发（单卡内） | 中 | 提升 SM 占用率与搬运重叠 |
| 预留 | 多卡并行 | 高 | 环境具备多卡后再落地 |

**预期**：IO 瓶颈（信箱 + 检查点）消除后 wall 时间显著下降；GPU 利用率由"批间空等 + 低占用"提升至较高占用。建议先用较小 `num_round` 跑"基线 vs 优化"对比，用 `nvidia-smi` 量化利用率与 wall-time，再推广到 `num_round=80000`、`deadline_hours=200` 的完整实验。

---

## 9. 涉及的关键代码位置速查

| 主题 | 文件 : 行号 |
|------|-------------|
| 串行事件主循环 | `src/carry.py` ~L673–743 |
| 广播深拷贝 × 邻居 | `src/carry.py` ~L1174–1184 |
| 模型到达落盘 | `src/carry.py` ~L1245–1262（调用 `Mailbox.receive`） |
| 确定性设置 | `src/carry.py` ~L110–127 |
| 检查点状态（信箱/在途物化） | `src/carry.py` ~L854–911（在途 ~L874–883） |
| 信箱落盘/回读 | `src/communication.py` `receive` ~L164–193 / `load_model` ~L84–95 |
| 信箱有界查询 | `src/communication.py` `get_valid_neighbor_info` ~L202–249 |
| 信箱快照/恢复 | `src/communication.py` `snapshot_into` ~L291–329 / `load_state` ~L375–433 |
| `KEEP_FILES` 开关 | `src/communication.py` ~L31 |
| 全量/子集 DataLoader（num_workers=0） | `src/client.py` ~L1358–1360 / ~L1327–1330 |
| 每轮 GPU 抖动 | `src/client.py` ~L1255 / ~L1440–1442 / ~L1468–1470 |
| 聚合缺失防御 | `src/client.py` ~L1530–1546 |
| 检查点阻塞写 | `src/checkpoint.py` `save` ~L159–239 |
| 数据集内存常驻 | `src/data_loader.py` `_PreloadedDataset`（`preload_data=true`） |
| 默认配置 | `config/config_default.yaml`（`device=cuda:1`、`num_client=20`、`num_local_epoch=5`、`batch_size=128`、`num_round=80000`、`checkpoint.interval_seconds=100`、`async_write=false`、`preload_data=true`） |
