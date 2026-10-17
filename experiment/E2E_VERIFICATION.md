# E2E_VERIFICATION — 多数据集/多模型支持验证记录

日期: 2026-10-17 | 环境: conda Py310 + cuda:1 | 框架: experiment/ (事件驱动异步 DFL)

## 1. 改动概览

参考 `past_code/` 的模型与数据集实现, 在 `experiment` 中补齐多数据集 + 多模型支持
(仅使用 `config_default.yaml` 已有字段, 未新增配置项):

| 文件 | 改动 |
|---|---|
| `src/models.py` | 新增 LeNet/CNN/generate_resnet(18-152)/generate_vgg(11-19_bn), 均按 (num_classes, in_channels) 参数化并提供 `forward_with_features`; AlexCifarNet(+PAN) 增加 `num_classes=10` 参数 (默认值保持历史 state_dict 不变); `init_model` 增加 `image_dim` 维度友好校验 |
| `src/data_loader.py` | 新增 `load_data` 统一分发器 (CIFAR10/CIFAR100/EMNIST/FashionMNIST/QMNIST/SVHN/MNIST), 含自动数据准备 (CIFAR100 解包 / QMNIST zip 解压 gunzip / EMNIST 标签 1-26→0-25 重映射 / SVHN 跳 MD5); `dirichlet_partition` 增加 `num_classes` 参数 (默认 10 兼容) |
| `src/utils.py` | `assign_dataset` 补 EMNIST(26,28,1)/QMNIST(10,28,1) |
| `src/carry.py` | 初始化期接线: `load_cifar10`→`load_data`, `dirichlet_partition` 传 `num_classes`; 事件循环零改动 |
| `src/time_estimator.py` | `MODEL_FLOPS` 补 CNN/ResNet18-152/VGG 系列具名键 (实测口径, 公式不变) |
| `config/config_default.yaml` | `system.dataset`/`system.model` 处补注释: 数据集-模型配套表、标准规模、切换方式、数据就绪状态 |
| `verify_datasets.py` | [NEW] 数据一致性验证脚本 (规模/类别/标签/形状/数值/划分/配套模型 7 类断言) |
| `config_e2e/` | [NEW] 端到端验证配置生成器 + 7 基础配置 + 3 子集配置 |
| `run_e2e.sh` / `run_e2e_subset.sh` | [NEW] 验证运行器 (并行 + 运行环境变量) |

## 2. 数据一致性验证 (verify_datasets.py) — 36/36 PASS

完整输出见 `verify_datasets_output.txt`。各数据集 (train/test 标准规模, 标签范围, 类别数,
形状, Dirichlet 划分总量守恒, 配套模型前向) 全部通过:

| 数据集 | 规模 train/test (标准) | 标签范围 | 形状 | 划分总量 |
|---|---|---|---|---|
| CIFAR10 | 50000/10000 ✓ | [0,9] ✓ | 3×32×32 ✓ | 50000 ✓ |
| CIFAR100 | 50000/10000 ✓ (tar 自动解包) | [0,99] ✓ | 3×32×32 ✓ | 50000 ✓ |
| EMNIST(letters) | 124800/20800 ✓ | [0,25] ✓ (1-26 重映射) | 1×28×28 ✓ | 124800 ✓ |
| FashionMNIST | 60000/10000 ✓ | [0,9] ✓ | 1×28×28 ✓ | 60000 ✓ |
| QMNIST | 60000/10000 ✓ (zip 自动准备, train 实为 60000) | [0,9] ✓ | 1×28×28 ✓ | 60000 ✓ |
| SVHN | 73257/26032 ✓ | [0,9] ✓ (10→0 由 torchvision 处理) | 3×32×32 ✓ | 73257 ✓ |

MNIST 数据未就绪 (代码已支持, 未验证)。

## 3. 端到端验证 (7 组, num_round=2, num_local_epoch=1, method=none, dfedavg)

全部完成且零 Traceback (结果目录名即运行身份):

| # | 数据集+模型 | 结果目录 | 事件数 | 最佳平均准确率 |
|---|---|---|---|---|
| 1 | CIFAR10 + AlexCifarNet | CIFAR10_AlexCifarNet_dfedavg_none_20261017_114612 | 355 | 0.2293 @ T=10.0s |
| 2 | CIFAR100 + AlexCifarNet(100) | CIFAR100_AlexCifarNet_dfedavg_none_20261017_114612 | 112 | 0.0549 @ T=11.4s |
| 3 | CIFAR10 + ResNet18 | CIFAR10_ResNet18_dfedavg_none_20261017_114612 | 197 | 0.2676 @ T=36.9s |
| 4 | EMNIST + LeNet | EMNIST_LeNet_dfedavg_none_20261017_115148 | 176 | 0.4974 @ T=0.4s |
| 5 | FashionMNIST + LeNet | FashionMNIST_LeNet_dfedavg_none_20261017_120148 | 382 | 0.4842 @ T=0.2s |
| 6 | QMNIST + LeNet | QMNIST_LeNet_dfedavg_none_20261017_120324 | 381 | 0.6445 @ T=0.2s |
| 7 | SVHN + AlexCifarNet | SVHN_AlexCifarNet_dfedavg_none_20261017_120328 | 343 | 0.3780 @ T=55.6s |

(2 轮 × 1 epoch 的短训练, 准确率处于合理学习区间; 验证目标是全流程跑通而非精度。)

## 4. 子集方法在新数据集上的验证 (用户补充的第 7 步)

3 组 `method.name="subset"` (PM 筛选, ρ₀ⁱ=0.6, T=100) 端到端运行, 全部完成且零错误;
PM 筛选在各新模型上正常工作 (依赖的 `forward_with_features` 已随模型扩展实现)。

**估计训练时间对比 (同客户端 Client00000, t=0 全量 vs t≥1 子集; 对照组为同数据集
无 subset 运行, 其每轮均为全量):**

| 数据集+模型 | 无subset: N_full / T_full | subset t=1: D(t) / T_subset | 时间降幅 |
|---|---|---|---|
| CIFAR100 + AlexCifarNet | 4897 / 6.6456s | 3218 (ρ=0.657, PM筛选) / 4.3671s | **-34.3%** |
| EMNIST + LeNet | 13884 / 0.2448s | 8847 (ρ=0.637, PM筛选) / 0.1560s | **-36.3%** |
| FashionMNIST + LeNet | 1776 / 0.0313s | 1062 (ρ=0.598, PM筛选) / 0.0187s | **-40.3%** |

结论: 子集筛选在新数据集/新模型上完整生效 (动态配比 + PM 两阶段筛选 + 真实样本训练),
且估计训练时间 (FLOPs 口径 T ∝ D(t)·E·C/f) 一致地低于不使用子集的对照 —
`D(t) = N·ρ(t) < N` 直接体现为耗时下降, 该正交方法有效。

## 5. 复现方式

```bash
cd experiment
# 数据一致性验证 (36 项断言)
python verify_datasets.py
# 端到端验证 (7 基础 + 3 子集)
python config_e2e/gen_e2e_configs.py && python config_e2e/gen_subset_e2e_configs.py
bash ../run_e2e.sh && bash ../run_e2e_subset.sh   # 需 DFL_MAILBOX_KEEP_FILES=1 (见脚本内)
```
