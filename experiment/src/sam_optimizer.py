# src/sam_optimizer.py
"""SAM (Sharpness Aware Minimization) 优化器实现.

基于 FedSAM 参考代码: https://github.com/FedSAM/FedSAM

SAM 核心思想:
  - 上升步 (Ascent): w' = w + ρ * ∇L(w) / ||∇L(w)||
  - 下降步 (Descent): 在 w' 处计算梯度, 用该梯度更新原始权重 w

ASAM (Adaptive SAM) 额外引入参数相关的自适应缩放:
  - 对权重参数乘以 |w| + η, 使扰动大小与参数本身的量级相关

论文参数参考 (DFedSAM / SAM):
  - rho: 0.05 ~ 0.5 (典型值: CIFAR=0.05, ImageNet=0.1~0.2)
  - eta: 0.0 ~ 0.01 (0 退化为标准 SAM, >0 启用自适应缩放)
"""

import torch
from collections import defaultdict


class ASAM:
    """ASAM (Adaptive SAM) Minimizer: 引入参数相关的自适应缩放.

    对权重参数乘以 |w| + η, 使扰动大小与参数本身的量级相关.
    当 eta=0 时退化为标准 SAM.

    论文参数:
      - rho: 扰动半径, 典型值 0.05 ~ 0.5
      - eta: 自适应参数, 典型值 0.0 ~ 0.01
    """

    def __init__(self, model, optimizer, rho=0.05, eta=0.0):
        self.model = model
        self.optimizer = optimizer
        self.rho = rho
        self.eta = eta
        self.state = defaultdict(dict)
        self._last_grad_norm = 0.0

    @torch.no_grad()
    def ascent_step(self):
        """执行上升步: 计算自适应扰动 epsilon 并添加到权重上.

        ASAM 自适应缩放:
          - 对权重参数乘以 |w| + eta
          - 偏置项 (bias) 不做缩放
        """
        wgrads = []
        for n, p in self.model.named_parameters():
            if p.grad is None:
                continue
            t_w = self.state[n].get("eps")
            if t_w is None:
                t_w = torch.clone(p).detach()
                self.state[n]["eps"] = t_w
            if "weight" in n:
                t_w[...] = p[...]
                t_w.abs_().add_(self.eta)
                p.grad.mul_(t_w)
            wgrads.append(torch.norm(p.grad, p=2))

        wgrad_norm = torch.norm(torch.stack(wgrads), p=2) + 1.e-16
        self._last_grad_norm = wgrad_norm.item()

        for n, p in self.model.named_parameters():
            if p.grad is None:
                continue
            t_w = self.state[n].get("eps")
            if "weight" in n:
                p.grad.mul_(t_w)
            eps = t_w
            eps[...] = p.grad[...]
            eps.mul_(self.rho / wgrad_norm)
            p.add_(eps)
        self.optimizer.zero_grad()

    @torch.no_grad()
    def descent_step(self):
        """执行下降步: 回退 eps 后使用扰动点的梯度更新原始权重.

        ASAM 算法要求:
          1. 回退: w + eps -> w (减去之前添加的 eps)
          2. 更新: w -> w - lr * grad(w+eps)
        """
        for n, p in self.model.named_parameters():
            if p.grad is None:
                continue
            eps = self.state[n].get("eps")
            if eps is not None:
                p.sub_(eps)
        self.optimizer.step()
        self.optimizer.zero_grad()

    def get_last_grad_norm(self):
        """获取第一轮梯度的 L2 范数 (用于日志)."""
        return self._last_grad_norm


class SAM(ASAM):
    """SAM Minimizer: 标准锐度感知最小化.

    继承 ASAM, 重写 ascent_step 为标准 SAM (不使用自适应缩放).
    """

    @torch.no_grad()
    def ascent_step(self):
        """执行上升步: 计算扰动 epsilon 并添加到权重上.

        标准 SAM:
          - 计算所有参数梯度的 L2 范数
          - epsilon = rho * gradient / ||gradient||
          - w -> w + epsilon
        """
        grads = []
        for n, p in self.model.named_parameters():
            if p.grad is None:
                continue
            grads.append(torch.norm(p.grad, p=2))
        grad_norm = torch.norm(torch.stack(grads), p=2) + 1.e-16
        self._last_grad_norm = grad_norm.item()

        for n, p in self.model.named_parameters():
            if p.grad is None:
                continue
            eps = self.state[n].get("eps")
            if eps is None:
                eps = torch.clone(p).detach()
                self.state[n]["eps"] = eps
            eps[...] = p.grad[...]
            eps.mul_(self.rho / grad_norm)
            p.add_(eps)
        self.optimizer.zero_grad()
