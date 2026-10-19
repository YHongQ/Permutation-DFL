# src/link_quality.py
"""Gilbert-Elliott 链路质量模型 (分级客户端 + GE 两状态马尔可夫).

模型概述:
  1. 客户端静态分级 (Low/Medium/High), 初始化固定, 训练全程不变
  2. 每个客户端独立维护 GE 状态机 (Good/Bad)
  3. 基于当前 GE 状态 + 客户端等级, 采样带高斯扰动的实时传输速率
  4. 通信失败双重判定: 超时 OR 随机丢包
  5. 目标: 全局通信成功率 30%~70%
"""

import numpy as np
from typing import Tuple, Dict, List

# =====================================================================
# 内置固化参数 (请勿在配置文件中修改, 仅在程序此处调整)
# =====================================================================

# --- ① GE 马尔可夫转移概率 (三类链路独立 p, r) ---
# p: Good→Bad 转移概率, r: Bad→Good 转移概率
GE_TRANSITION_PROB: Dict[str, Tuple[float, float]] = {
    #  level:   (p,    r)    稳态 π_G = r/(p+r)
    "Low":    (0.12, 0.08),  # π_G ≈ 0.40
    "Medium": (0.08, 0.12),  # π_G ≈ 0.60
    "High":   (0.05, 0.18),  # π_G ≈ 0.78
}

# --- ② 传输速率基准 (MB/s, 按等级) ---
BASE_RATE_MBPS: Dict[str, float] = {
    "Low":    0.5,    # 0.5 MB/s
    "Medium": 2.0,    # 2.0 MB/s
    "High":   5.0,    # 5.0 MB/s
}

# --- ③ GE 状态缩放系数 ---
# Good: δ_G=1.0 (满速), Bad: δ_B=0.35 (降速到35%)
STATE_RATE_SCALE: Dict[str, float] = {
    "good": 1.0,
    "bad":  0.35,
}

# --- ④ 高斯噪声标准差 ---
RATE_NOISE_SIGMA = 0.12

# --- ⑤ 速率下限裁剪 (MB/s), 防止分母为0 ---
MIN_RATE_MBPS = 0.05

# --- ⑥ GE 状态下随机丢包概率 ---
DROP_PROB: Dict[str, float] = {
    "good": 0.06,
    "bad":  0.32,
}

# --- ⑦ 服务器最大等待超时阈值 (秒) ---
# 当 T_comm > 此阈值时判定通信失败
# 根据所有客户端传输时间的均值估算
SERVER_WAIT_THRESHOLD = 10.0

# =====================================================================


class LinkQualityModel:
    """Gilbert-Elliott 链路质量模型 (分级客户端).

    每个客户端有固定的等级 (Low/Medium/High), 独立维护 GE 状态机.
    通信时基于当前状态采样传输速率, 并执行超时+丢包双重判定.
    """

    def __init__(self, adj_matrix: np.ndarray, config: dict,
                 seed: int = 42, model_size_bytes: int = 0,
                 client_levels: List[str] = None):
        """
        Args:
            adj_matrix: 邻接矩阵 (n×n, 0/1)
            config: 链路质量配置 (本版本仅用于向后兼容, 实际参数从内置常量读取)
            seed: 随机种子
            model_size_bytes: 模型参数字节大小 (用于计算传输延迟)
            client_levels: 每个客户端的等级列表, 如 ["Low", "Medium", "High", "Low"]
                          若为 None 则全部默认 "Medium"
        """
        self.adj = adj_matrix.copy()
        self.n = adj_matrix.shape[0]
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.model_size = model_size_bytes
        self.model_size_mb = model_size_bytes / (1024 * 1024)

        # --- 客户端等级 ---
        if client_levels is None:
            client_levels = ["Medium"] * self.n
        self.client_levels = client_levels

        # --- 从内置参数获取每个客户端的 GE 参数 ---
        self._p = np.zeros((self.n, self.n))      # Good→Bad 概率
        self._r = np.zeros((self.n, self.n))      # Bad→Good 概率
        self._base_rate = np.zeros((self.n, self.n))  # 基准速率 (MB/s)

        for i in range(self.n):
            level_i = client_levels[i]
            p_i, r_i = GE_TRANSITION_PROB[level_i]
            rate_i = BASE_RATE_MBPS[level_i]
            for j in range(self.n):
                if adj_matrix[i, j] > 0:
                    # 使用发送方的等级参数
                    self._p[i, j] = p_i
                    self._r[i, j] = r_i
                    self._base_rate[i, j] = rate_i

        # --- 初始化链路状态 (按稳态概率采样) ---
        # π_G = r/(p+r), 以此概率初始化为 Good
        self._states = np.empty((self.n, self.n), dtype=object)
        for i in range(self.n):
            for j in range(self.n):
                if adj_matrix[i, j] > 0:
                    pi_g = self._r[i, j] / (self._p[i, j] + self._r[i, j] + 1e-12)
                    if self.rng.random() < pi_g:
                        self._states[i, j] = "good"
                    else:
                        self._states[i, j] = "bad"
                else:
                    self._states[i, j] = ""

    def _step_state(self, i: int, j: int):
        """GE 状态转移 (i->j), 使用发送方 i 的等级参数."""
        if self.adj[i, j] == 0:
            self._states[i, j] = ""
            return
        cur = self._states[i, j]
        if cur == "good":
            # Good → Bad with probability p
            if self.rng.random() < self._p[i, j]:
                self._states[i, j] = "bad"
        else:  # bad
            # Bad → Good with probability r
            if self.rng.random() < self._r[i, j]:
                self._states[i, j] = "good"

    def _sample_rate(self, i: int, j: int) -> float:
        """采样实时传输速率 (MB/s).

        rate_real = rate_base × δ_state × (1 + N(0, σ))
        """
        state = self._states[i, j]
        base = self._base_rate[i, j]
        delta = STATE_RATE_SCALE.get(state, 0.35)
        noise = 1.0 + self.rng.normal(0, RATE_NOISE_SIGMA)
        rate = base * delta * noise
        return max(rate, MIN_RATE_MBPS)

    def get_Q(self) -> np.ndarray:
        """返回当前链路质量矩阵 Q[i,j] = 当前状态对应的成功率."""
        Q = np.zeros((self.n, self.n))
        for i in range(self.n):
            for j in range(self.n):
                if self.adj[i, j] > 0:
                    state = self._states[i, j]
                    Q[i, j] = 1.0 - DROP_PROB.get(state, 0.32)
        return Q

    def get_states(self) -> np.ndarray:
        """返回当前链路状态矩阵."""
        return self._states.copy()

    def get_state(self) -> dict:
        """序列化链路模型状态 (断点保存用).

        保存: GE 随机流状态 (丢包/速率采样序列), 每条链路当前 Good/Bad 状态,
        客户端等级 (静态, 冗余保存供校验).
        """
        return {
            "rng_state": self.rng.bit_generator.state,
            "states": self._states.copy(),
            "client_levels": list(self.client_levels),
        }

    def load_state(self, state: dict):
        """从 get_state() 字典恢复链路模型状态 (断点恢复用)."""
        self.rng.bit_generator.state = state["rng_state"]
        self._states = state["states"].copy()
        if state.get("client_levels") is not None:
            self.client_levels = list(state["client_levels"])

    def transmit(self, src: int, dst: int) -> Tuple[bool, float]:
        """模拟一次传输: GE 转移 + 速率采样 + 超时判定 + 丢包判定.

        通信失败条件 (任一满足即失败):
          - 条件A: T_comm > SERVER_WAIT_THRESHOLD (超时)
          - 条件B: 按当前 GE 状态对应的 P_drop 随机丢包

        Args:
            src: 源客户端 ID
            dst: 目标客户端 ID

        Returns:
            (success, delay): success=False 时 delay=0
        """
        if self.adj[src, dst] == 0:
            return False, 0.0

        # 1. GE 状态转移
        self._step_state(src, dst)

        # 2. 采样实时传输速率
        rate = self._sample_rate(src, dst)

        # 3. 计算通信耗时
        if self.model_size_mb > 0 and rate > 0:
            delay = self.model_size_mb / rate
        else:
            delay = 0.0

        # 4a. 超时判定
        if delay > SERVER_WAIT_THRESHOLD:
            return False, 0.0

        # 4b. 随机丢包判定
        state = self._states[src, dst]
        drop_prob = DROP_PROB.get(state, 0.32)
        if self.rng.random() < drop_prob:
            return False, 0.0

        return True, delay

    def get_link_stats(self) -> dict:
        """返回链路质量统计 (用于日志)."""
        Q = self.get_Q()
        mask = self.adj > 0
        valid = Q[mask]
        if valid.size == 0:
            return {"mean_Q": 0.0, "min_Q": 0.0, "max_Q": 0.0, "good_ratio": 0.0}
        states_valid = self._states[mask]
        good_count = np.sum(states_valid == "good")
        return {
            "mean_Q": float(np.mean(valid)),
            "min_Q": float(np.min(valid)),
            "max_Q": float(np.max(valid)),
            "good_ratio": float(good_count / len(states_valid)),
        }
