# tests/test_mailbox_latest.py
"""Mailbox.get_latest_model 测试."""
import tempfile
import torch
from src.models import init_model
from src.communication import Mailbox, NeighborInfo


def test_get_latest_model():
    """应返回指定 sender 中 recv_time 最大的模型."""
    with tempfile.TemporaryDirectory() as tmp:
        mb = Mailbox(tmp)
        # 构造三个 NeighborInfo, sender=5, recv_time 和 comm_round 不同
        for t, r in [(1.0, 1), (3.0, 3), (2.0, 2)]:
            model = init_model("AlexCifarNet", 10, 3)
            nb = NeighborInfo(
                sender_id=5, data_num=100, recv_time=t, comm_round=r,
                model=model)
            mb.receive(nb)
        latest = mb.get_latest_model(5)
        assert latest is not None
        assert latest.recv_time == 3.0


def test_get_latest_model_not_found():
    """不存在的 sender 应返回 None."""
    with tempfile.TemporaryDirectory() as tmp:
        mb = Mailbox(tmp)
        assert mb.get_latest_model(99) is None


def test_get_latest_model_does_not_delete():
    """get_latest_model 不应删除其他模型."""
    with tempfile.TemporaryDirectory() as tmp:
        mb = Mailbox(tmp)
        for t, r in [(1.0, 1), (2.0, 2)]:
            model = init_model("AlexCifarNet", 10, 3)
            nb = NeighborInfo(
                sender_id=3, data_num=100, recv_time=t, comm_round=r,
                model=model)
            mb.receive(nb)
        # 调用 get_latest_model
        latest = mb.get_latest_model(3)
        assert latest.recv_time == 2.0
        # 存储中应仍有 2 个模型 (未被删除)
        assert len(mb._storage[3]) == 2
