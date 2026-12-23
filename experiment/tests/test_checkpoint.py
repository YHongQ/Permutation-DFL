"""断点保存/恢复状态一致性测试 (test_mode 模拟, 无 GPU 可跑).

覆盖:
  1. 保存 → 恢复后, 仿真器全量状态逐项一致:
     模型参数/优化器状态/轮次进度/事件队列/信箱/链路 GE 状态/记录器/
     DSpodFL 偶发性采样流/全局随机流;
  2. 恢复后可继续 run() 至正常完成, 且正常结束后断点目录被清理;
  3. 配置指纹不一致时拒绝恢复 (防止静默错配).

运行: conda run --no-capture-output -n Py310 python -m pytest tests/test_checkpoint.py -v
"""

import heapq
import logging
import math
import os
import random

import numpy as np
import torch

from src.carry import AsyncDFLSimulator, Event, EventType
from src.checkpoint import CheckpointManager
from src.config_loader import load_config, resolve_method

EXPERIMENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _build_config() -> dict:
    """基于验证配置构建短配置 (3 轮, 手动控制保存时机)."""
    default_path = os.path.join(EXPERIMENT_DIR, "config", "config_default.yaml")
    override_path = os.path.join(EXPERIMENT_DIR, "config_test",
                                 "config_checkpoint_verify.yaml")
    config = load_config(default_path, override_path)
    config["system"]["num_round"] = 3
    config["system"]["device"] = "cpu"
    config["checkpoint"]["interval_seconds"] = 0  # 关闭周期保存, 手动调用
    return config


def _drive_events(sim, n_events: int):
    """手动驱动 n 个事件 (复刻主循环的分发逻辑, 不进入完整 run())."""
    for _ in range(n_events):
        if not sim.event_queue:
            break
        event = heapq.heappop(sim.event_queue)
        sim.event_count += 1
        if event.etype == EventType.TRAIN_START:
            sim._handle_train_start(event)
        elif event.etype == EventType.TRAIN_FINISH:
            sim._handle_train_finish(event)
        elif event.etype == EventType.MODEL_ARRIVE:
            sim._handle_model_arrive(event)


def _event_signature(sim):
    return [(ev.time, ev.etype.name, ev.client_id, ev.src, ev.dst)
            for ev in sorted(sim.event_queue, key=lambda e: (e.time, e.seq))]


def _eq_nan(a, b) -> bool:
    """支持 NaN==NaN 的递归相等比较 (记录器的 T=0 损失序列含 NaN 占位).

    浮点采用近似比较: 恢复后记录器内存态以磁盘 Excel 为准重建,
    Excel 往返有 ~1e-15 量级的表示精度损失, 属预期行为.
    """
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b or math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_eq_nan(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq_nan(a[k], b[k]) for k in a)
    return a == b


def _close_loggers(*sims):
    """关闭并移除日志文件句柄 (Windows 下避免临时目录清理时报文件占用)."""
    for sim in sims:
        loggers = [sim.carry_logger, sim.record_logger] + list(sim.client_loggers)
        for client in sim.clients:
            loggers.append(client.logger)
        for lg in loggers:
            for h in list(lg.handlers):
                try:
                    h.close()
                except Exception:
                    pass
                lg.removeHandler(h)


def _close_loggers_in(result_dir: str):
    """关闭所有写入 result_dir 的日志文件句柄 (含初始化中途失败的实例)."""
    prefix = os.path.abspath(result_dir)
    for lg in list(logging.Logger.manager.loggerDict.values()):
        if not isinstance(lg, logging.Logger):
            continue
        for h in list(lg.handlers):
            base = getattr(h, "baseFilename", "")
            if base and os.path.abspath(base).startswith(prefix):
                try:
                    h.close()
                except Exception:
                    pass
                lg.removeHandler(h)


def _assert_states_equal(sim_a, sim_b, expected_rng: dict):
    """逐项断言两个仿真器状态一致 (expected_rng 为保存时刻的全局随机流)."""
    # 事件队列与计数器
    assert _event_signature(sim_a) == _event_signature(sim_b), "事件队列不一致"
    assert sim_a.event_count == sim_b.event_count
    assert sim_a.seq_counter == sim_b.seq_counter
    assert sim_a.stats == sim_b.stats
    assert sim_a._train_finish_count == sim_b._train_finish_count

    # 全局随机流 (恢复后进程随机流应与保存时刻一致)
    assert random.getstate() == expected_rng["python"], "python random 状态不一致"
    cur_np = np.random.get_state()
    assert cur_np[0] == expected_rng["numpy"][0]
    assert np.array_equal(cur_np[1], expected_rng["numpy"][1])
    assert cur_np[2:] == expected_rng["numpy"][2:]
    assert torch.equal(torch.get_rng_state(), expected_rng["torch"]), \
        "torch 随机流状态不一致"

    # 拓扑与链路
    assert np.array_equal(sim_a.cm.get_adjacency_matrix(),
                          sim_b.cm.get_adjacency_matrix())
    assert np.array_equal(sim_a.link_quality.get_states(),
                          sim_b.link_quality.get_states())
    assert sim_a.link_quality.rng.bit_generator.state == \
        sim_b.link_quality.rng.bit_generator.state
    assert sim_a._client_levels == sim_b._client_levels

    # 客户端
    for ca, cb in zip(sim_a.clients, sim_b.clients):
        assert ca.get_client_id() == cb.get_client_id()
        # 模型参数
        sa, sb = ca._model.state_dict(), cb._model.state_dict()
        assert sa.keys() == sb.keys()
        for k in sa:
            assert torch.equal(sa[k], sb[k]), f"模型参数不一致: {k}"
        # 优化器状态 (含动量缓冲区)
        oa = ca._optimizer.state_dict() if ca._optimizer else None
        ob = cb._optimizer.state_dict() if cb._optimizer else None
        assert (oa is None) == (ob is None)
        if oa is not None:
            assert oa["param_groups"] == ob["param_groups"]
            assert oa["state"].keys() == ob["state"].keys()
            for k in oa["state"]:
                for sk in oa["state"][k]:
                    va, vb = oa["state"][k][sk], ob["state"][k][sk]
                    if torch.is_tensor(va):
                        assert torch.equal(va, vb), f"优化器状态不一致: {k}.{sk}"
                    else:
                        assert va == vb
        # 轮次/进度
        assert ca.get_communication_round() == cb.get_communication_round()
        assert ca._sent_rounds == cb._sent_rounds
        assert ca._round_loss == cb._round_loss
        assert ca._total_bytes_sent == cb._total_bytes_sent
        assert ca._trainsetSize == cb._trainsetSize
        assert ca._compute_level == cb._compute_level
        assert ca._heterogeneity_factor == cb._heterogeneity_factor
        # DSpodFL 偶发性采样流与激活状态
        assert ca._sporadic_rng.bit_generator.state == \
            cb._sporadic_rng.bit_generator.state
        assert ca._v_i_k == cb._v_i_k
        assert ca._v_ij_k == cb._v_ij_k
        assert ca._dspodfl_lr == cb._dspodfl_lr
        assert ca._local_epochs_k == cb._local_epochs_k
        assert ca._dspodfl_d_i == cb._dspodfl_d_i
        assert ca._dspodfl_b_ij == cb._dspodfl_b_ij
        # 信箱
        assert ca.mailbox.get_storage_summary() == \
            cb.mailbox.get_storage_summary()
        assert ca.mailbox._received_rounds == cb.mailbox._received_rounds

    # 记录器 (损失序列含 NaN 占位, 用 NaN 感知比较)
    ra, rb = sim_a.recorder.get_state(), sim_b.recorder.get_state()
    assert _eq_nan(ra, rb), "记录器状态不一致"


def test_save_restore_state_consistency():
    """保存 → 恢复后全量状态一致, 且可继续跑完并清理断点."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        config = _build_config()
        result_dir = os.path.join(tmp, "run_ckpt")

        # --- 运行一段 (不跑完), 制造中间状态: 信箱有缓存/有在途事件 ---
        sim = AsyncDFLSimulator(config, result_dir)
        sim._do_collect_initial()  # 记录 T=0 初始指标 (与正常 run 一致)
        _drive_events(sim, 40)
        assert sim.event_count > 0

        # 保存时刻的全局随机流 (恢复后应一致)
        expected_rng = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        manager = CheckpointManager(result_dir, interval_seconds=0,
                                    enabled=True, logger=sim.carry_logger)
        path = manager.save(sim)
        assert os.path.exists(path)

        # --- 恢复: 新仿真器实例 (完整 __init__ 后灌入快照) ---
        sim2 = AsyncDFLSimulator(config, result_dir, resume=True)
        assert sim2._resumed is True

        _assert_states_equal(sim, sim2, expected_rng)

        # --- 恢复后可继续运行至正常完成, 且断点目录被清理 ---
        summary = sim2.run()
        assert summary["max_round_done"] >= config["system"]["num_round"]
        assert summary["min_round_done"] >= config["system"]["num_round"]
        assert not os.path.exists(os.path.join(result_dir, "checkpoint")), \
            "正常结束后断点目录应被清理"
        # 关闭日志文件句柄 (Windows 下避免临时目录清理时报文件占用)
        _close_loggers(sim, sim2)


def test_resume_rejects_config_mismatch():
    """配置指纹不一致时恢复应报错 (防止静默错配)."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        config = _build_config()
        result_dir = os.path.join(tmp, "run_ckpt")

        sim = AsyncDFLSimulator(config, result_dir)
        _drive_events(sim, 10)
        manager = CheckpointManager(result_dir, interval_seconds=0, enabled=True)
        manager.save(sim)

        # 篡改轮数后恢复 → 应拒绝
        bad_config = _build_config()
        bad_config["system"]["num_round"] = 999
        sim2 = AsyncDFLSimulator(bad_config, result_dir)
        try:
            manager.restore(sim2)
            raise AssertionError("配置不一致时 restore 应抛出 ValueError")
        except ValueError as e:
            assert "不一致" in str(e)
        finally:
            _close_loggers(sim, sim2)


def test_resume_without_checkpoint_raises():
    """--resume 但目录中无断点时应给出明确错误."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        config = _build_config()
        result_dir = os.path.join(tmp, "no_ckpt")
        try:
            AsyncDFLSimulator(config, result_dir, resume=True)
            raise AssertionError("无断点时 resume 应抛出 FileNotFoundError")
        except FileNotFoundError as e:
            assert "checkpoint.pt" in str(e) or "断点" in str(e)
        finally:
            _close_loggers_in(result_dir)
