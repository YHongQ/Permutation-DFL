"""掩码调度器: 虚拟时间 → 版本号 → 掩码. 客户端训练期间缓存当前版本."""
import math


class MaskScheduler:
    """无状态调度: version = floor(t_sim / delta_t).

    客户端每次 TRAIN_START 前由模拟器同步当前虚拟时间
    (沿用 subset_constructor.set_current_time 先例),
    本地训练全程使用该时刻版本对应的掩码.
    """

    def __init__(self, seed: int, rho: float, delta_t: float,
                 param_shapes: dict, anchor: str = "random",
                 magnitude_mask: dict = None):
        self.seed = seed
        self.rho = rho
        self.delta_t = delta_t
        self.param_shapes = param_shapes
        self.anchor = anchor
        self._magnitude_mask = magnitude_mask   # anchor="magnitude" 时预生成
        self._cache_version = -1
        self._cache_mask = None

    def version_at(self, t_sim: float) -> int:
        return int(math.floor(t_sim / self.delta_t))

    def mask_at(self, t_sim: float):
        """按当前虚拟时间取掩码 (带版本缓存, 同版本不重复生成)."""
        from .mask import generate_mask
        if self.anchor == "magnitude":
            return self._magnitude_mask
        v = self.version_at(t_sim)
        if v != self._cache_version:
            self._cache_mask = generate_mask(
                self.seed, v, self.rho, self.param_shapes)
            self._cache_version = v
        return self._cache_mask

    @staticmethod
    def reverse_mask(mask: dict) -> dict:
        """FedPNU 后半轮使用的反转掩码."""
        return {k: 1.0 - v for k, v in mask.items()}
