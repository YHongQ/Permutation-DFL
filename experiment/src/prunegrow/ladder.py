"""PruneGrow 的共享掩码阶梯、通道组掩码、扩张判定与参数来源。

所有客户端用同一份 ladder（alpha_l / pi_l），因此任意两客户端的支撑集嵌套，
交集恰为 S_min(l_i, l_j)。本模块只做张量/索引层面的构造，不触碰仿真时间。
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class LayerSpec:
    index: int
    prefix: str
    weight_key: str
    bias_key: Optional[str]
    out_features: int
    in_features: int
    M: int                 # 输出分支数（out_features // g），非参与层为 0
    in_groups: int         # 输入分支数（通常由上一层 M 推导）
    in_group_width: int    # 一个输入分支占用的列数
    participating: bool    # out_features >= g 才按分支阶梯解冻
    kind: str              # "conv" / "linear"


def scan_layer_specs(model: nn.Module, g: int) -> List[LayerSpec]:
    """按模块顺序扫描 Conv2d/Linear，推导每层输出/输入分支规格。

    输入分支由上一层输出分支映射而来：conv→conv 时一个分支=g 个输入通道；
    conv→flatten→linear 时一个分支=g*空间尺寸 个输入列。无法整除时退化为
    单一输入组，避免结构假设越界。
    """
    specs: List[LayerSpec] = []
    prev: Optional[LayerSpec] = None
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            continue
        is_conv = isinstance(module, nn.Conv2d)
        out_f = int(module.out_channels if is_conv else module.out_features)
        in_f = int(module.in_channels if is_conv else module.in_features)
        participating = out_f >= g
        M = out_f // g if participating else 0

        if prev is None:
            in_groups, width = 1, in_f
        else:
            prev_groups = prev.M if prev.participating else max(1, prev.in_groups)
            if prev_groups > 0 and in_f % prev_groups == 0:
                in_groups, width = prev_groups, in_f // prev_groups
            else:
                in_groups, width = 1, in_f

        specs.append(LayerSpec(
            index=len(specs), prefix=name, weight_key=name + ".weight",
            bias_key=(name + ".bias") if getattr(module, "bias", None) is not None else None,
            out_features=out_f, in_features=in_f, M=M,
            in_groups=in_groups, in_group_width=width,
            participating=participating, kind="conv" if is_conv else "linear",
        ))
        prev = specs[-1]
    return specs


class Ladder:
    """全网共享的嵌套阶梯 S_0 ⊂ ... ⊂ S_L。"""

    def __init__(self, cfg, specs: Sequence[LayerSpec], seed: int):
        self.cfg = cfg
        self.specs = list(specs)
        self.alphas = [float(cfg.alpha_min) ** (1.0 - l / int(cfg.L))
                       for l in range(int(cfg.L) + 1)]
        self.alphas[-1] = 1.0
        self.orders: Dict[int, List[int]] = {}
        for i, s in enumerate(self.specs):
            rng = np.random.RandomState(int(seed + cfg.order_seed_offset + i * 7919))
            self.orders[i] = rng.permutation(s.M).tolist() if s.M > 0 else []

    def b(self, spec_idx: int, level: int) -> int:
        s = self.specs[spec_idx]
        if s.M == 0:
            return 0
        level = max(0, min(int(level), int(self.cfg.L)))
        if level == int(self.cfg.L):
            return s.M
        return max(1, min(s.M, int(round(s.M * self.alphas[level]))))

    def active_groups(self, spec_idx: int, level: int) -> set:
        return set(self.orders[spec_idx][:self.b(spec_idx, level)])

    def new_groups(self, target_level: int) -> List[Tuple[int, int]]:
        """从 level-1 升到 target_level 时新增的 (层, 分支)。"""
        target_level = int(target_level)
        if target_level <= 0 or target_level > int(self.cfg.L):
            return []
        out = []
        for i, s in enumerate(self.specs):
            if not s.participating or s.M == 0:
                continue
            old = self.active_groups(i, target_level - 1)
            new = self.active_groups(i, target_level)
            for gidx in sorted(new - old):
                out.append((i, gidx))
        return out

    def initial_level(self, n_k: int) -> int:
        """数据量 n_k → 初始等级 l_k^0（对数刻度，clip 到 [alpha_min, alpha_max]）。"""
        cfg = self.cfg
        lo, hi = math.log1p(float(cfg.n_lo)), math.log1p(float(cfg.n_hi))
        ratio = (math.log1p(float(n_k)) - lo) / max(hi - lo, 1e-12)
        ratio = float(min(1.0, max(0.0, ratio)))
        alpha_0 = cfg.alpha_min + (cfg.alpha_max - cfg.alpha_min) * ratio
        alpha_0 = float(min(cfg.alpha_max, max(cfg.alpha_min, alpha_0)))
        return max(l for l, a in enumerate(self.alphas) if a <= alpha_0 + 1e-12)

    def window_for(self, n_k: int) -> int:
        cfg = self.cfg
        return max(1, int(round(float(cfg.W_0) * math.sqrt(float(cfg.n_hi) / max(1, int(n_k))))))


def branch_slices(specs: Sequence[LayerSpec], spec_idx: int, group: int, g: int
                  ) -> List[Tuple[str, Tuple[slice, ...], str]]:
    """一个分支对应的所有参数切片: 本层滤波器行 + 下一层输入列（含 bias）。"""
    s = specs[spec_idx]
    rows = slice(group * g, min((group + 1) * g, s.out_features))
    w_sl = ((rows, slice(None), slice(None), slice(None)) if s.kind == "conv"
            else (rows, slice(None)))
    out = [(s.weight_key, w_sl, "row")]
    if s.bias_key:
        out.append((s.bias_key, (rows,), "row"))
    if spec_idx + 1 < len(specs):
        nxt = specs[spec_idx + 1]
        cols = slice(group * nxt.in_group_width,
                     min((group + 1) * nxt.in_group_width, nxt.in_features))
        c_sl = ((slice(None), cols, slice(None), slice(None)) if nxt.kind == "conv"
                else (slice(None), cols))
        out.append((nxt.weight_key, c_sl, "col"))
    return out


def output_col_slice(specs: Sequence[LayerSpec], spec_idx: int, group: int, g: int
                     ) -> Optional[Tuple[str, Tuple[slice, ...]]]:
    """仅取出边（下一层输入列），用于渐进入场增益。"""
    for key, sl, role in branch_slices(specs, spec_idx, group, g):
        if role == "col":
            return key, sl
    return None


def build_branch_masks(model: nn.Module, ladder: Ladder, level: int) -> Dict[str, torch.Tensor]:
    """构造 level 对应的 0/1 掩码（CPU），作用于梯度与聚合参与坐标。

    - 本层权重: 行=输出分支（激活组置 1），列=上一层输入分支（激活组置 1）；
    - bias: 行掩码；末分类层等非参与层行全 1，但输入列仍受上一层激活组约束；
    - BN/running 统计等其他 key 保持全 1（AlexCifarNet 无 BN）。
    不做激活缩放；掩码不进 state_dict。
    """
    state = model.state_dict()
    masks = {k: torch.ones_like(v, dtype=torch.float32, device="cpu")
             for k, v in state.items()}
    specs, g = ladder.specs, int(ladder.cfg.g)
    active = {i: ladder.active_groups(i, level) for i in range(len(specs))}

    def col_mask(i: int) -> torch.Tensor:
        s = specs[i]
        if i == 0:
            return torch.ones(s.in_features, dtype=torch.float32)
        prev = specs[i - 1]
        groups = active[i - 1] if prev.participating else set(range(max(1, prev.in_groups)))
        m = torch.zeros(s.in_features, dtype=torch.float32)
        for gi in groups:
            lo = gi * s.in_group_width
            hi = min(s.in_features, lo + s.in_group_width)
            if lo < hi:
                m[lo:hi] = 1.0
        return m

    for i, s in enumerate(specs):
        rows = torch.zeros(s.out_features, dtype=torch.float32)
        if s.participating:
            for gi in active[i]:
                lo = gi * g
                hi = min(s.out_features, lo + g)
                if lo < hi:
                    rows[lo:hi] = 1.0
        else:
            rows.fill_(1.0)
        cols = col_mask(i)
        wm = rows[:, None] * cols[None, :]          # (out_features, in_features)
        key = s.weight_key
        if key in masks:
            target_shape = tuple(masks[key].shape)
            if len(target_shape) >= 2 and target_shape[:2] == tuple(wm.shape):
                wm_full = wm.reshape(tuple(wm.shape) + (1,) * (len(target_shape) - 2))
                masks[key] = wm_full.expand_as(masks[key]).contiguous()
        if s.bias_key and s.bias_key in masks:
            masks[s.bias_key] = rows.clone()
    return masks


def scaled_random_like(base: torch.Tensor, stats: torch.Tensor, rng: np.random.RandomState,
                       eps: float = 1e-6) -> torch.Tensor:
    """用同层已激活分支的权重统计量采样，截断到 [q05, q95]。"""
    flat = stats.detach().reshape(-1).float().cpu().numpy()
    if flat.size == 0:
        return torch.zeros_like(base, dtype=torch.float32)
    q_lo, q_hi = float(np.percentile(flat, 5)), float(np.percentile(flat, 95))
    if q_hi - q_lo < eps:
        q_lo, q_hi = float(flat.mean() - eps), float(flat.mean() + eps)
    vals = rng.uniform(q_lo, q_hi, size=tuple(base.shape)).astype(np.float32)
    return torch.from_numpy(vals)


def same_layer_stats(model: nn.Module, ladder: Ladder, spec_idx: int, level: int
                     ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """取本层已激活分支的权重/偏置作为同层采样分布。"""
    s = ladder.specs[spec_idx]
    state = model.state_dict()
    g = int(ladder.cfg.g)
    pieces = []
    for gi in ladder.active_groups(spec_idx, level):
        lo, hi = gi * g, min((gi + 1) * g, s.out_features)
        if lo < hi:
            pieces.append(state[s.weight_key][lo:hi].detach().float().cpu())
    w = torch.cat(pieces, dim=0) if pieces else state[s.weight_key].detach().float().cpu()
    b = None
    if s.bias_key and pieces:
        bp = []
        for gi in ladder.active_groups(spec_idx, level):
            lo, hi = gi * g, min((gi + 1) * g, s.out_features)
            if lo < hi:
                bp.append(state[s.bias_key][lo:hi].detach().float().cpu())
        b = torch.cat(bp, dim=0) if bp else None
    return w, b


def next_col_stats(model: nn.Module, ladder: Ladder, spec_idx: int, level: int
                   ) -> Optional[torch.Tensor]:
    if spec_idx + 1 >= len(ladder.specs):
        return None
    nxt = ladder.specs[spec_idx + 1]
    state = model.state_dict()
    prev = ladder.specs[spec_idx]
    groups = ladder.active_groups(spec_idx, level) if prev.participating else set(range(max(1, prev.in_groups)))
    pieces = []
    for gi in groups:
        lo = gi * nxt.in_group_width
        hi = min((gi + 1) * nxt.in_group_width, nxt.in_features)
        if lo < hi:
            pieces.append(state[nxt.weight_key][:, lo:hi].detach().float().cpu())
    if not pieces:
        return None
    return torch.cat(pieces, dim=1)


# ----------------------------------------------------------------------
# 扩张时的参数供给：预播种(D_k) → 邻居继承 / 混合 / 同层范围随机
# ----------------------------------------------------------------------

KeyRole = Tuple[str, str]  # (state_dict key, "row" / "col")


def nontrivial_slice_dim(slices: Tuple[slice, ...]) -> int:
    """返回真正做切片的维度（跳过 slice(None)）。"""
    for j, x in enumerate(slices):
        if isinstance(x, slice) and (x.start is not None or x.stop is not None):
            return j
    raise ValueError(f"切片中没有非空维度: {slices}")


def make_preseed_entries(model: nn.Module, ladder: Ladder, target_level: int,
                         source_id: int, data_num: int, iter_count: int
                         ) -> List[dict]:
    """从高阶邻居模型中摘取下一级新分支的参数切片，写入预播种缓冲 D_k。"""
    state = model.state_dict()
    g = int(ladder.cfg.g)
    entries = []
    for i, group in ladder.new_groups(target_level):
        tensors: Dict[KeyRole, torch.Tensor] = {}
        for key, sl, role in branch_slices(ladder.specs, i, group, g):
            tensors[(key, role)] = state[key][sl].detach().float().cpu().clone()
        entries.append({
            "spec_idx": i, "group": group, "source": int(source_id),
            "data_num": int(data_num), "iter": int(iter_count), "tensors": tensors,
        })
    return entries


def _weighted_average(entries: List[dict], kr: KeyRole) -> Optional[torch.Tensor]:
    usable = [e for e in entries if kr in e["tensors"]]
    if not usable:
        return None
    total = sum(max(1, int(e["data_num"])) for e in usable)
    out = None
    for e in usable:
        t = e["tensors"][kr].float()
        w = max(1, int(e["data_num"])) / total
        out = t * w if out is None else out + t * w
    return out


def plan_expansion(model: nn.Module, ladder: Ladder, target_level: int,
                   preseed: List[dict], seed: int) -> List[dict]:
    """为每个新分支决定参数来源，返回可直接写入模型的切片赋值计划。"""
    cfg = ladder.cfg
    g = int(cfg.g)
    current_level = target_level - 1
    state = model.state_dict()
    plan = []
    for i, group in ladder.new_groups(target_level):
        spec = ladder.specs[i]
        candidates = [e for e in preseed
                      if e["spec_idx"] == i and e["group"] == group
                      and int(e["iter"]) >= int(cfg.tau_min)]
        rng = np.random.RandomState(int(seed + 100003 * (i + 1) + 17 * group + 4099 * target_level))
        w_stats, b_stats = same_layer_stats(model, ladder, i, current_level)
        c_stats = next_col_stats(model, ladder, i, current_level)

        assignments: Dict[KeyRole, torch.Tensor] = {}
        roles = [(key, role) for key, _, role in branch_slices(ladder.specs, i, group, g)]
        inherited = 0
        for kr in roles:
            avg = _weighted_average(candidates, kr) if candidates else None
            if avg is not None:
                assignments[kr] = avg
                inherited += 1
            else:
                key, role = kr
                if role == "row" and key == spec.weight_key:
                    base = state[key][branch_slices(ladder.specs, i, group, g)[0][1]]
                    assignments[kr] = scaled_random_like(base, w_stats, rng)
                elif role == "row" and key == spec.bias_key:
                    sl = next(sl for k, sl, r in branch_slices(ladder.specs, i, group, g)
                              if k == key and r == "row")
                    base = state[key][sl]
                    assignments[kr] = scaled_random_like(base, b_stats if b_stats is not None else w_stats, rng)
                else:
                    sl = next(sl for k, sl, r in branch_slices(ladder.specs, i, group, g)
                              if k == key and r == "col")
                    base = state[key][sl]
                    assignments[kr] = scaled_random_like(base, c_stats if c_stats is not None else w_stats, rng)

        if inherited == len(roles) and len(candidates) >= int(cfg.c_min):
            prov = "inherit"
        elif inherited > 0:
            prov = "hybrid"
        else:
            prov = "random"
        plan.append({"spec_idx": i, "group": group, "prov": prov,
                     "assignments": assignments})
    return plan


def apply_expansion(model: nn.Module, ladder: Ladder, target_level: int,
                    plan: List[dict]) -> List[dict]:
    """写入扩张参数；随机/混合坐标的出边乘 gamma_0，随后按轮 ramp 到 1。"""
    cfg = ladder.cfg
    g = int(cfg.g)
    params = {n: p for n, p in model.named_parameters()}
    ramp = []
    for item in plan:
        i, group = int(item["spec_idx"]), int(item["group"])
        slices = {(key, role): sl for key, sl, role in branch_slices(ladder.specs, i, group, g)}
        for kr, tensor in item["assignments"].items():
            if kr not in slices:
                continue
            p = params.get(kr[0])
            if p is None:
                continue
            with torch.no_grad():
                p[slices[kr]].copy_(tensor.to(device=p.device, dtype=p.dtype))
        if item["prov"] != "inherit":
            col = output_col_slice(ladder.specs, i, group, g)
            if col is not None:
                key, sl = col
                p = params.get(key)
                if p is not None:
                    with torch.no_grad():
                        p[sl].mul_(float(cfg.gamma_0))
                    dim = nontrivial_slice_dim(sl)
                    ramp.append({"key": key, "dim": dim,
                                 "start": int(sl[dim].start or 0),
                                 "stop": int(sl[dim].stop),
                                 "gamma": float(cfg.gamma_0)})
    return ramp


def ramp_entry_gain(model: nn.Module, cfg, ramp: List[dict]) -> List[dict]:
    """每轮将渐进入场增益线性提升，返回仍未完成的 ramp 项。"""
    if not ramp:
        return []
    params = {n: p for n, p in model.named_parameters()}
    remain = []
    for item in ramp:
        gamma = float(item["gamma"])
        if gamma >= 1.0:
            continue
        new_gamma = min(1.0, gamma + (1.0 - float(cfg.gamma_0)) / max(1, int(cfg.T_ramp)))
        p = params.get(item["key"])
        if p is not None:
            sl = [slice(None)] * p.dim()
            sl[int(item["dim"])] = slice(int(item["start"]), int(item["stop"]))
            with torch.no_grad():
                p[tuple(sl)].mul_(new_gamma / gamma)
        item["gamma"] = new_gamma
        if new_gamma < 1.0:
            remain.append(item)
    return remain
