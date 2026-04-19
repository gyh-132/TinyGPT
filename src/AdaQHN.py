"""
带有解耦权重衰减的AdaQHN优化器，包括单节点和分布式版本

相较于Adam，AdaQHN使用前瞻梯度。
所以需要在训练中先调用opt.offset()偏移参数
然后使用偏移后的模型参数进行前向传播和反向传播来获取前瞻(look-ahead)梯度
最后在执行opt.step()更新前调用调用opt.unoffset()恢复模型参数
"""
import torch
import torch.distributed as dist
from torch import Tensor


class DistAdaQHN(torch.optim.Optimizer):
    """ 分布式 AdaQHN 优化器，分片优化器状态和梯度归约 """

    def __init__(self, param_groups, lr: float = 1e-3,
                 discount_factors: tuple[float, float, float, float] = [0.999, 0.999, 0.7, 0.7],
                 eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = dict(lr=lr, discount_factors=discount_factors, eps=eps, weight_decay=weight_decay)
        super().__init__(param_groups, defaults)
        self.update_norms = {}  # 存储每个参数的更新方向范数

    @torch.no_grad()
    def offset(self):
        """根据当前动量将参数向前偏移，用于计算前瞻梯度"""
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        gather_futures: list[torch.Future] = []
        for group in self.param_groups:
            beta1, _, v1, _ = group['discount_factors']
            wd = group['weight_decay']
            params: list[Tensor] = group["params"]
            lr_base = group['lr']
            for p in params:
                state = self.state[p]
                if state is None:
                    continue  # 尚未初始化，动量为零，偏移为零
                lr = lr_base * getattr(p, "lr_mul", 1.0)
                t = state['step'] + 1  # 此时步数未更新，实际步数为t+1
                exp_avg = state['exp_avg']  # 动量分片（与参数分片形状一致）

                # 确定要操作的参数分片（小参数用全量，大参数用本地分片）
                if p.numel() < 1024:  # 小参数：完整张量
                    is_small = True
                    p_slice = p
                else:  # 大参数：仅当前 rank 的分片
                    is_small = False
                    assert p.shape[0] % world_size == 0, f"参数第一维度{p.shape[0]}必须可以被全局进程数{world_size}整除"
                    rank_size = p.shape[0] // world_size
                    p_slice = p[rank * rank_size:(rank + 1) * rank_size]

                # 原地偏移（负方向）
                bias = 1 - beta1 ** t
                # 权重衰减
                if wd != 0:
                    eff_weight_decay = lr * wd * getattr(p, "wd_mul", 1.0)
                    p_slice.mul_(1 - eff_weight_decay)
                p_slice.add_(beta1 * v1 * exp_avg / bias, alpha=-lr)

                if not is_small:
                    gather_futures.append(dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future())

        if gather_futures:
            torch.futures.collect_all(gather_futures).wait()

    @torch.no_grad()
    def unoffset(self):
        """将参数恢复至偏移前的位置"""
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        gather_futures: list[torch.Future] = []
        for group in self.param_groups:
            beta1, _, v1, _ = group['discount_factors']
            lr_base = group['lr']
            for p in group['params']:
                state = self.state[p]
                if state is None:
                    continue
                lr = lr_base * getattr(p, "lr_mul", 1.0)
                t = state['step'] + 1
                exp_avg = state['exp_avg']

                if p.numel() < 1024:
                    is_small = True
                    p_slice = p
                else:
                    is_small = False
                    assert p.shape[0] % world_size == 0, f"参数第一维度{p.shape[0]}必须可以被全局进程数{world_size}整除"
                    rank_size = p.shape[0] // world_size
                    p_slice = p[rank * rank_size:(rank + 1) * rank_size]

                # 恢复：添加回偏移量
                bias = 1 - beta1 ** t
                p_slice.add_(beta1 * v1 * exp_avg / bias, alpha=lr)

                if not is_small:
                    gather_futures.append(dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future())

        if gather_futures:
            torch.futures.collect_all(gather_futures).wait()

    @torch.no_grad()
    def step(self):
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        reduce_futures: list[torch.Future] = []
        gather_futures: list[torch.Future] = []
        grad_slices = []
        is_small = []  # 跟踪哪些参数是小参数（使用 all_reduce）和大参数（使用 reduce_scatter）

        for group in self.param_groups:
            params: list[Tensor] = group["params"]
            for p in params:
                grad = p.grad
                # 小参数：使用 all_reduce（无需 scatter/gather）
                if p.numel() < 1024:
                    is_small.append(True)
                    reduce_futures.append(dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future())
                    grad_slices.append(grad)
                else:
                    is_small.append(False)
                    assert p.shape[
                               0] % world_size == 0, f"参数第一维度{p.shape[0]} 必须可以被全局进程数{world_size}整除"
                    rank_size = grad.shape[0] // world_size
                    grad_slice = torch.empty_like(grad[:rank_size])
                    reduce_futures.append(
                        dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future())
                    grad_slices.append(grad_slice)

        idx = 0
        for group in self.param_groups:
            beta1, beta2, v1, v2 = group['discount_factors']
            eps = group['eps']
            lr_base = group['lr']
            params = group['params']
            for p in params:
                reduce_futures[idx].wait()
                g_slice = grad_slices[idx]
                lr = lr_base * getattr(p, "lr_mul", 1.0)
                state = self.state[p]

                # 对于小参数，操作完整参数；对于大参数，操作分片
                if is_small[idx]:
                    p_slice = p
                else:
                    rank_size = p.shape[0] // world_size
                    p_slice = p[rank * rank_size:(rank + 1) * rank_size]

                # 状态初始化
                if not state:
                    state['step'] = torch.tensor(0, dtype=torch.int64, device=p.device)
                    state['exp_avg'] = torch.zeros_like(p_slice)
                    state['exp_avg_sq'] = torch.zeros_like(p_slice)
                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                state['step'] += 1
                t = state['step']

                # 偏差校正
                bias1 = 1 - beta1 ** t
                bias2 = 1 - beta2 ** t
                # 更新自适应统计量
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = exp_avg_sq.div(bias2).mul_(v2).addcmul_(grad, grad, value=1 - v2)
                # RMSProp风格的梯度归一化
                grad.div_(denom.sqrt().add_(eps))
                # 更新动量
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                # 更新参数
                update = exp_avg.div(bias1).mul_(v1).add_(grad, alpha=1 - v1)
                self.update_norms[p] = update.norm().item()  # 存储更新方向的范数
                p.add_(update, alpha=-lr)

                # 只有大参数需要 all_gather
                if not is_small[idx]:
                    gather_futures.append(dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future())
                idx += 1

        if gather_futures:
            torch.futures.collect_all(gather_futures).wait()


class AdaQHN(torch.optim.Optimizer):
    """ 单节点AdaQHN 优化器 """

    def __init__(self, param_groups, lr: float = 1e-3,
                 discount_factors: tuple[float, float, float, float] = [0.999, 0.999, 0.7, 0.7],
                 eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = dict(lr=lr, discount_factors=discount_factors, eps=eps, weight_decay=weight_decay)
        super().__init__(param_groups, defaults)
        self.update_norms = {}  # 存储每个参数的更新方向范数

    @torch.no_grad()
    def offset(self):
        """根据当前动量将参数向前偏移，用于计算前瞻梯度"""
        for group in self.param_groups:
            beta1, _, v1, _ = group['discount_factors']
            wd = group['weight_decay']
            params = group['params']
            for p in params:
                state = self.state[p]
                if not state:
                    continue  # 未初始化时，动量视为零，偏移量为零，跳过
                t = state['step'] + 1  # 此时步数未更新，实际步数为t+1
                exp_avg = state['exp_avg']
                lr = group['lr'] * getattr(p, "lr_mul", 1.0)
                bias = 1 - beta1 ** t
                # 权重衰减
                if wd != 0:
                    eff_weight_decay = lr * wd * getattr(p, "wd_mul", 1.0)
                    p.mul_(1 - eff_weight_decay)
                p.add_(beta1 * v1 * exp_avg / bias, alpha=-lr)

    @torch.no_grad()
    def unoffset(self):
        """将参数恢复至偏移前的位置"""
        for group in self.param_groups:
            beta1, _, v1, _ = group['discount_factors']
            params = group['params']
            for p in params:
                state = self.state[p]
                if not state:
                    continue
                t = state['step'] + 1
                exp_avg = state['exp_avg']
                lr = group['lr'] * getattr(p, "lr_mul", 1.0)
                bias = 1 - beta1 ** t
                p.add_(beta1 * v1 * exp_avg / bias, alpha=lr)

    @torch.no_grad()
    def step(self):

        for group in self.param_groups:
            beta1, beta2, v1, v2 = group['discount_factors']
            eps = group['eps']
            params = group['params']
            for p in params:
                grad = p.grad
                if grad is None:
                    self.update_norms[p] = 0
                    continue
                lr = group['lr'] * getattr(p, "lr_mul", 1.0)
                state = self.state[p]

                # 状态初始化
                if not state:
                    state['step'] = torch.tensor(0, dtype=torch.int64, device=p.device)
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)
                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                state['step'] += 1
                t = state['step']

                # 偏差校正
                bias1 = 1 - beta1 ** t
                bias2 = 1 - beta2 ** t
                # 更新自适应统计量
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = exp_avg_sq.div(bias2).mul_(v2).addcmul_(grad, grad, value=1 - v2)
                # RMSProp风格的梯度归一化
                grad.div_(denom.sqrt().add_(eps))
                # 更新动量
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                # 更新参数
                update = exp_avg.div(bias1).mul_(v1).add_(grad, alpha=1 - v1)
                self.update_norms[p] = update.norm().item()  # 存储更新方向的范数
                p.add_(update, alpha=-lr)
