# tests/test_dimat.py
"""DIMAT (去中心化迭代合并-训练, CVPR 2024) 功能测试.

依据 DIMAT_DFL_Implementation.md, 覆盖:
  1. 配置层: DIMATConfig 默认值/校验/调度判定 (should_merge/should_aggregate_plain);
     resolve_method 的 dimat 分支 (参数回填/宿主算法校验/旧开关三向互斥/幂等)
  2. 合并器: 探针确定性缓存; align_for_merge 两种模式的锚点契约与可复现性;
     激活匹配的功能正确性 (置换等價模型对齐后输出逼近)
  3. BN 重校准: 含 BN 模型统计被重估, 无 BN 模型为 no-op
  4. 客户端集成: set_dimat_config 装配; dfed_avg 调度门控两分支 (无信箱依赖)

运行 (服务器 Py310 + torch + scipy 环境):
    cd experiment && python -m pytest tests/test_dimat.py -v
"""

import os
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config_loader import resolve_method
from src.dimat import DIMATConfig, DimatMerger, load_default_dimat_config
from src.models import AlexCifarNet, LeNet, ResNet8, init_model

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "config")


# ======================================================================
# 1. 配置层
# ======================================================================

def test_dimat_config_defaults():
    """默认值对齐文档 §4.2/§7 (config_dimat.yaml)."""
    cfg = load_default_dimat_config()
    assert cfg.merge_every == 1 and cfg.warmup_rounds == 20
    assert cfg.warmup_mode == "none" and cfg.finetune_rounds == 0
    assert cfg.align_target == "local" and cfg.probe_size == 256
    assert cfg.probe_shuffle is False and cfg.self_in_merge is True
    assert cfg.bn_recalibrate is True and cfg.bn_recalib_batches == 4
    assert cfg.sinkhorn_iters == 200 and cfg.sinkhorn_eps == 0.05

    # dataclass 缺省与文件一致
    assert DIMATConfig().merge_every == cfg.merge_every
    assert DIMATConfig.from_dict({}).align_target == "local"


def test_dimat_config_validation():
    """非法配置明确报错 (文档 §4.3 校验规则)."""
    bad_cases = [
        {"merge_every": 0},
        {"merge_every": -2},
        {"align_target": "invalid_mode"},  # bfs 现已合法 (与 local/random/medoid 并列)
        {"warmup_mode": "pretrain"},
        {"probe_size": 8},
        {"warmup_rounds": -1},
        {"finetune_rounds": -1},
        {"bn_recalib_batches": 0},
        {"sinkhorn_iters": 0},
        {"sinkhorn_eps": 0.0},
    ]
    for data in bad_cases:
        try:
            DIMATConfig.from_dict(data)
            raise AssertionError(f"{data} 应抛 ValueError")
        except ValueError:
            pass

    # 合法对齐目标 (含新增 medoid/bfs) 不报错
    for at in ("local", "random", "medoid", "bfs"):
        DIMATConfig.from_dict({"align_target": at})


def test_should_merge_scheduling():
    """调度三重门控: warmup / finetune / merge_every (单位=本地通信轮)."""
    N = 100
    # merge_every=1, warmup=0, finetune=0: 每轮合并
    c = DIMATConfig.from_dict({"warmup_rounds": 0})
    assert all(c.should_merge(r, N) for r in range(N))

    # warmup=10, merge_every=3: [10, N) 中 3 的倍数
    c = DIMATConfig.from_dict({"warmup_rounds": 10, "merge_every": 3})
    assert not c.should_merge(9, N)
    assert c.should_merge(12, N)
    expected = [r for r in range(N) if r >= 10 and r % 3 == 0]
    assert [r for r in range(N) if c.should_merge(r, N)] == expected

    # finetune=5: 最后 5 轮不合并
    c = DIMATConfig.from_dict({"finetune_rounds": 5})
    assert c.should_merge(N - 6, N) and not c.should_merge(N - 5, N)
    assert not c.should_merge(N - 1, N)

    # warmup >= finetune 起点时互不重叠 (warmup=0, finetune=0)
    c = DIMATConfig.from_dict({"warmup_rounds": 0, "finetune_rounds": 0,
                               "merge_every": 1})
    assert c.should_merge(0, N)


def test_should_aggregate_plain():
    """warmup 双模式: 仅 aggregate 模式在预训练期朴素聚合."""
    c_none = DIMATConfig.from_dict({"warmup_mode": "none", "warmup_rounds": 10})
    c_agg = DIMATConfig.from_dict({"warmup_mode": "aggregate", "warmup_rounds": 10})
    assert not c_none.should_aggregate_plain(5)
    assert c_agg.should_aggregate_plain(5)
    assert not c_agg.should_aggregate_plain(10)  # 预训练期结束


def test_resolve_method_dimat_branch():
    """resolve_method dimat 分支: 参数回填 + 幂等 + 与 pan/subset 互斥置位."""
    cfg = {"method": {"name": "dimat"}, "system": {"model": "ResNet8"},
           "algorithm": "dfedavg"}
    assert resolve_method(cfg) == "dimat"
    assert cfg["dimat"]["enabled"] is True
    assert cfg["pan"]["enabled"] is False
    assert cfg["subset_construct"]["enabled"] is False
    params = cfg["dimat"]["params"]
    assert params["merge_every"] == 1 and params["align_target"] == "local"
    # 幂等
    assert resolve_method(cfg) == "dimat"
    assert cfg["dimat"]["params"] == params


def test_resolve_method_dimat_algorithm_host():
    """宿主算法校验: 仅 dfedavg/dsgd, 其余明确报错 (文档 §3.2/§9)."""
    for alg in ("dfedavg", "dsgd"):
        cfg = {"method": {"name": "dimat"}, "system": {"model": "ResNet8"},
               "algorithm": alg}
        assert resolve_method(cfg) == "dimat"
    for alg in ("dfedsam", "dspodfl"):
        cfg = {"method": {"name": "dimat"}, "system": {"model": "ResNet8"},
               "algorithm": alg}
        try:
            resolve_method(cfg)
            raise AssertionError(f"algorithm={alg} 应抛 ValueError")
        except ValueError as e:
            assert "dfedavg" in str(e) and "dsgd" in str(e)


def test_resolve_method_dimat_override():
    """实验组在 dimat 段覆写单参数 (深合并习惯, 文档 §8.3)."""
    cfg = {"method": {"name": "dimat"}, "system": {"model": "ResNet8"},
           "algorithm": "dfedavg",
           "dimat": {"align_target": "random", "merge_every": 2,
                     "warmup_rounds": 5, "enabled": True}}
    assert resolve_method(cfg) == "dimat"
    p = cfg["dimat"]["params"]
    assert p["align_target"] == "random" and p["merge_every"] == 2
    assert p["warmup_rounds"] == 5
    # 未覆写字段保持默认
    assert p["probe_size"] == 256 and p["self_in_merge"] is True
    assert cfg["dimat"]["overrides"] == {"align_target": "random",
                                         "merge_every": 2, "warmup_rounds": 5}


def test_resolve_method_legacy_three_way_conflict():
    """旧开关三向互斥: 任意两个同开即报错; 单开可推断."""
    for a, b in (("pan", "subset"), ("pan", "dimat"), ("subset", "dimat")):
        cfg = {"system": {"model": "AlexCifarNet"}, "algorithm": "dfedavg"}
        if "pan" in (a, b):
            cfg["pan"] = {"enabled": True}
        if "subset" in (a, b):
            cfg["subset_construct"] = {"enabled": True}
        if "dimat" in (a, b):
            cfg["dimat"] = {"enabled": True}
        try:
            resolve_method(cfg)
            raise AssertionError(f"{a}+{b} 应抛 ValueError")
        except ValueError as e:
            assert "互斥" in str(e)

    cfg = {"dimat": {"enabled": True}, "system": {"model": "AlexCifarNet"},
           "algorithm": "dfedavg"}
    assert resolve_method(cfg) == "dimat"


def test_resolve_method_tna_implemented():
    """tna 已完整实现 (TNA-PFN / FedPFN): 正常解析不报错.

    TNA-PFN 实现见 src/fedpfn/ 与 TNA-PFN_DFL_Implementation.md.
    """
    cfg = {"method": {"name": "tna"}, "system": {"model": "AlexCifarNet"}}
    result = resolve_method(cfg)
    assert result == "tna"
    assert cfg["tna"]["enabled"] is True


# ======================================================================
# 2. 合并器
# ======================================================================

def _fake_client(client_id=3, trainset=None, i_seed=1114,
                 image_channel=3, image_dim=32):
    return SimpleNamespace(_client_id=client_id, _trainset=trainset,
                           _i_seed=i_seed, _image_channel=image_channel,
                           _image_dim=image_dim)


def test_probe_deterministic_and_cached():
    """探针按 (i_seed, client_id) 确定性生成并缓存复用 (probe_shuffle=false)."""
    device = torch.device("cpu")
    merger = DimatMerger(DIMATConfig.from_dict({"probe_size": 32}), device)
    trainset = [(torch.randn(3, 32, 32), i % 10) for i in range(100)]

    p1 = merger.get_probe(_fake_client(trainset=trainset))
    p2 = merger.get_probe(_fake_client(trainset=trainset))
    assert p1.shape == (32, 3, 32, 32)
    assert torch.equal(p1, p2), "缓存探针应逐元素一致"
    # 同一 merger 新实例同参数重建 → 一致 (可复现)
    merger2 = DimatMerger(DIMATConfig.from_dict({"probe_size": 32}), device)
    assert torch.equal(p1, merger2.get_probe(_fake_client(trainset=trainset)))
    # 不同客户端有各自 merger (每客户端独立实例): 探针按 client_id 分化
    merger_c7 = DimatMerger(DIMATConfig.from_dict({"probe_size": 32}), device)
    p3 = merger_c7.get_probe(_fake_client(client_id=7, trainset=trainset))
    assert not torch.equal(p1, p3)
    # probe_shuffle=true: 每次重采 (仍确定于调用序列)
    merger_s = DimatMerger(DIMATConfig.from_dict({"probe_size": 32,
                                                  "probe_shuffle": True}), device)
    q1 = merger_s.get_probe(_fake_client(trainset=trainset))
    q2 = merger_s.get_probe(_fake_client(trainset=trainset))
    assert not torch.equal(q1, q2)


def test_probe_fallback_without_trainset():
    """test_mode 无训练集: 退化为确定性随机张量, 不崩溃."""
    merger = DimatMerger(DIMATConfig.from_dict({"probe_size": 16}),
                         torch.device("cpu"))
    p = merger.get_probe(_fake_client(trainset=None))
    assert p.shape == (16, 3, 32, 32)
    assert torch.equal(p, merger.get_probe(_fake_client(trainset=None)))


def _permuted_lenet(base: LeNet, seed: int) -> LeNet:
    """构造与 base 功能等价的置换模型: conv1 输出通道置换 (同步 conv2 输入侧).

    用于验证激活匹配能把置换模型对齐回锚点排列 (功能输出逼近).
    """
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(base.conv1.out_channels, generator=g)
    clone = LeNet(num_classes=10)
    clone.load_state_dict(base.state_dict())
    with torch.no_grad():
        clone.conv1.weight.data = clone.conv1.weight.data[perm]
        clone.conv1.bias.data = clone.conv1.bias.data[perm]
        # conv2 输入侧同步置换, 保持函数等价
        clone.conv2.weight.data = clone.conv2.weight.data[:, perm]
    return clone


def test_align_for_merge_local_mode_functional():
    """local 模式: 置换等价模型对齐到本地锚点后功能输出逼近 (核心正确性)."""
    torch.manual_seed(0)
    device = torch.device("cpu")
    anchor = LeNet(num_classes=10).eval()
    permuted = _permuted_lenet(anchor, seed=42).eval()

    # 对齐前: 两模型功能等价 (置换不改变函数), 输出应接近
    x = torch.randn(8, 1, 28, 28)
    with torch.no_grad():
        out_anchor = anchor(x)
        out_perm = permuted(x)
    mse_before = (out_anchor - out_perm).pow(2).mean().item()

    merger = DimatMerger(DIMATConfig.from_dict({"probe_size": 128,
                                                "align_target": "local"}), device)
    probe = merger.get_probe(_fake_client(image_channel=1, image_dim=28))
    anchor_model, aligned_others, anchor_idx = merger.align_for_merge(
        local_model=anchor, neighbor_models=[permuted], probe_input=probe,
        local_round=5, i_seed=1114, logger=None)

    assert anchor_idx == -1
    assert anchor_model is anchor
    assert len(aligned_others) == 1
    aligned = aligned_others[0].eval()
    # state_dict 键与结构不变
    assert set(aligned.state_dict().keys()) == set(permuted.state_dict().keys())
    with torch.no_grad():
        out_aligned = aligned(x)
    mse_after = (out_anchor - out_aligned).pow(2).mean().item()
    assert mse_after < mse_before, \
        f"对齐后应更接近锚点: before={mse_before:.6f} after={mse_after:.6f}"
    assert mse_after < 1e-2, f"置换等价模型对齐后 MSE 应很小: {mse_after:.6f}"


def test_align_for_merge_random_mode_contract():
    """random 模式: 锚点可复现 (同种子同轮), 对齐次数恒为 deg, 末位为本地."""
    torch.manual_seed(1)
    device = torch.device("cpu")
    local = LeNet(num_classes=10).eval()
    nbs = [_permuted_lenet(local, seed=s).eval() for s in (7, 8, 9)]

    cfg = DIMATConfig.from_dict({"probe_size": 64, "align_target": "random"})
    merger = DimatMerger(cfg, device)
    probe = merger.get_probe(_fake_client(image_channel=1, image_dim=28))

    # 可复现性: 同 (i_seed, local_round) → 同锚点
    a1, o1, idx1 = merger.align_for_merge(local, nbs, probe, 3, 1114, None)
    merger._probe_cache = None
    a2, o2, idx2 = merger.align_for_merge(local, nbs, probe, 3, 1114, None)
    assert idx1 == idx2 and len(o1) == len(o2) == len(nbs)
    assert -1 <= idx1 <= len(nbs) - 1

    # 不同轮次允许不同锚点 (播种含 local_round); 至少锚点取值合法
    seen = set()
    for r in range(8):
        _, _, idx = merger.align_for_merge(local, nbs, probe, r, 1114, None)
        seen.add(idx)
        assert -1 <= idx <= len(nbs) - 1
    # 契约: 锚为邻居时, 对齐副本数 = deg (锚免对齐, 本地补位)
    if idx1 >= 0:
        assert a1 is nbs[idx1]
        assert len(o1) == len(nbs)


def test_bn_recalibrate():
    """BN 重校准: 含 BN 模型 running 统计被探针重估; 无 BN 模型 no-op."""
    device = torch.device("cpu")
    merger = DimatMerger(DIMATConfig.from_dict({"bn_recalibrate": True,
                                                "bn_recalib_batches": 2}), device)
    probe = torch.randn(16, 3, 32, 32)

    # 含 BN (ResNet8): 统计应偏离初始零均值 (被探针前向更新)
    model = ResNet8(num_classes=10)
    bn = model.bn1
    before = bn.running_mean.clone()
    merger.recalibrate_bn(model, probe)
    assert not torch.allclose(before, bn.running_mean), "BN 统计应被重估"
    assert not model.training, "重校准后应回到 eval"

    # 无 BN (AlexCifarNet): no-op 不崩溃
    plain = AlexCifarNet(num_classes=10)
    sd_before = {k: v.clone() for k, v in plain.state_dict().items()}
    merger.recalibrate_bn(plain, probe)
    for k, v in plain.state_dict().items():
        assert torch.equal(v, sd_before[k])

    # 关闭开关: 不重估
    merger_off = DimatMerger(DIMATConfig.from_dict({"bn_recalibrate": False}),
                             device)
    model2 = ResNet8(num_classes=10)
    before2 = model2.bn1.running_mean.clone()
    merger_off.recalibrate_bn(model2, probe)
    assert torch.equal(before2, model2.bn1.running_mean)


# ======================================================================
# 3. 客户端集成 (无信箱依赖的调度门控两分支)
# ======================================================================

def _make_client(tmpdir, dimat_cfg, algorithm="dfedavg", model="ResNet8",
                 dataset="CIFAR10"):
    from src.client import AsyncDFLClient
    config = {
        "system": {"num_round": 50, "dataset": dataset, "model": model},
        "client": {"batch_size": 32, "num_local_epoch": 1, "lr": 0.01,
                   "momentum": 0.9, "aggregation_weight": "total"},
        "algorithm": algorithm,
        "method": {"name": "dimat"},
        "dimat": {"enabled": True, "params": dimat_cfg},
    }
    return AsyncDFLClient(
        client_id=0, model_name=model, dataset_name=dataset,
        batch_size=32, num_local_epoch=1, lr=0.01, momentum=0.9,
        device=torch.device("cpu"), config=config, result_dir=tmpdir,
        init_seed=1114)


class _ClientTmpDir:
    """客户端临时目录: 关闭 logger 句柄后容忍清理失败 (Windows 句柄占用)."""

    def __enter__(self):
        import shutil
        import tempfile as _tf
        self._shutil = shutil
        self.path = _tf.mkdtemp(prefix="dimat_test_")
        return self.path

    def __exit__(self, *exc):
        self._shutil.rmtree(self.path, ignore_errors=True)
        return False


def test_client_dimat_assembly_and_gate():
    """set_dimat_config 装配 + dfed_avg 调度门控 (非合并轮早退 / 合并轮走信箱)."""
    with _ClientTmpDir() as tmpdir:
        # warmup=10: 第 0 轮为非合并轮 → dfed_avg 直接跳过聚合
        client = _make_client(tmpdir, DIMATConfig.from_dict(
            {"warmup_rounds": 10, "merge_every": 1}).to_dict())
        client.set_dimat_config(client._dimat_cfg, enabled=True)
        assert client._dimat_enabled is True
        assert client._dimat_merger is None  # 惰性构建
        assert client._communication_round == 0
        result = client.dfed_avg()
        assert result == [] and client._dimat_merger is None, \
            "非合并轮应跳过聚合且不构建合并器"

        # warmup=0, merge_every=1: 第 0 轮为合并轮 → 进入信箱流程
        # (信箱为空 → 走既有"无有效邻居"分支, 同样返回 [])
        client2 = _make_client(tmpdir, DIMATConfig.from_dict(
            {"warmup_rounds": 0, "merge_every": 1}).to_dict())
        client2.set_dimat_config(client2._dimat_cfg, enabled=True)
        assert client2._dimat_merge_now is False
        # 合并轮门控为真 (直接验证调度判定)
        from src.dimat import DIMATConfig as _DC
        assert _DC.from_dict(client2._dimat_cfg).should_merge(0, 50) is True
        result2 = client2.dfed_avg()
        assert result2 == []  # 空信箱: 仅用本地模型


def test_client_dimat_gate_finetune():
    """收尾微调期门控: 最后 finetune_rounds 轮跳过聚合."""
    with _ClientTmpDir() as tmpdir:
        cfg = DIMATConfig.from_dict({"finetune_rounds": 3, "merge_every": 1})
        client = _make_client(tmpdir, cfg.to_dict())
        client.set_dimat_config(client._dimat_cfg, enabled=True)
        client._communication_round = 47   # num_round=50, 最后 3 轮
        assert client.dfed_avg() == []
        client._communication_round = 46   # 微调期前一轮
        from src.dimat import DIMATConfig as _DC
        assert _DC.from_dict(client._dimat_cfg).should_merge(46, 50) is True


def test_init_model_pan_with_dimat_config_passthrough():
    """DIMAT 不改模型结构: init_model 行为与基线一致 (pan_cfg 透传不受影响)."""
    model = init_model("ResNet8", 10, 3, image_dim=32, pan_cfg=None)
    assert isinstance(model, ResNet8)
