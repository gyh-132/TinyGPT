"""
计算与词表编码方式无关的验证损失
"""
import math
import torch
import torch.distributed as dist

@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes):
    """
    该函数不采用简单的“平均损失”，而是返回每字节比特数（bits per byte，bpb），
    这是一个与标记化词汇表大小无关的指标，这意味着即使更改词汇表大小，
    你仍然可以进行同类比较。其原理是：不简单地像往常一样计算平均损失，
    而是分别计算损失总和以及目标标记的字节总和，然后相除。这样通过目标标记
    所代表的字节数对损失进行了归一化。

    增加的复杂性是为了：
    1) 所有“正常”标记按其标记的字节长度进行归一化
    2) 指标中不包含特殊标记（例如 <|bos|>），这些标记会被掩码掉
    3) 指标中不包含主动掩码的标记（使用 ignore_index 如 -1）

    除了 evaluate_loss 之外，我们还需要 token_bytes 张量：
    它是一个形状为 (vocab_size,) 的一维张量，表示每个标记 id 的字节数，
    如果标记不计入（例如特殊标记），则为 0。
    """
    # 记录损失
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y = next(batch_iter)
        loss2d = model(x, y, loss_reduction='none')  # (B, T)
        loss2d = loss2d.view(-1)  # 展平
        y = y.view(-1)  # 展平
        if (y.int() < 0).any():
            # 如果某些目标标记是 ignore_index（例如 -1），则走稍微复杂的代码路径
            # 任何目标标记 < 0 都应忽略：不要用负数索引 token_bytes
            valid = y >= 0
            y_safe = torch.where(valid, y, torch.zeros_like(y))
            # 将有效目标映射为其字节长度；被忽略的标记贡献 0 字节
            num_bytes2d = torch.where(
                valid,
                token_bytes[y_safe],
                torch.zeros_like(y, dtype=token_bytes.dtype)
            )
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
        else:
            # 快速路径：没有忽略的目标，可以直接索引
            num_bytes2d = token_bytes[y]
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
    # 在所有 ranks 上求和归约
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    # 将两者移动到 cpu，计算 bpb 并返回
    total_nats = total_nats.item()
    total_bytes = total_bytes.item()
    if total_bytes == 0:
        return float('inf')
    bpb = total_nats / (math.log(2) * total_bytes)
    return bpb
