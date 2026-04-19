"""
对模型进行中期训练。与预训练相同，仅替换了数据集。
"""

import argparse
from collections import deque
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time
import torch
from contextlib import nullcontext
from src.common import compute_init, compute_cleanup, print0, get_base_dir, autodetect_device_type, get_dist_info
from src.tokenizer import get_token_bytes
from src.checkpoint_manager import save_checkpoint
from src.loss_eval import evaluate_bpb
from src.checkpoint_manager import load_model
from src.AdaQHN import DistAdaQHN, AdaQHN
import torch.distributed as dist

from tasks.common import TaskMixture
from tasks.gsm8k import GSM8K
from tasks.mmlu import MMLU
from tasks.smoltalk import SmolTalk
from tasks.spellingbee import SimpleSpelling, SpellingBee

# -----------------------------------------------------------------------------
# 命令行参数
parser = argparse.ArgumentParser(description="中期训练")
# 运行时环境
parser.add_argument("--device_type", type=str, default="", help="cuda|cpu（留空则自动检测）")
parser.add_argument("--dtype", type=str, default="bfloat16", help="float32|bfloat16")
# 模型加载
parser.add_argument("--model_tag", type=str, default=None, help="要加载的模型标签")
parser.add_argument("--model_step", type=int, default=None, help="要加载的模型步数")
# 训练周期
parser.add_argument("--num_iterations", type=int, default=-1, help="优化步数（-1 表示完整遍历一个周期）")
# 批次大小
parser.add_argument("--max_seq_len", type=int, default=2048, help="最大上下文长度")
parser.add_argument("--device_batch_size", type=int, default=8, help="单rank的模型前向批次大小（以样本数计）")
parser.add_argument("--total_batch_size", type=int, default=524288, help="总批次大小（以token数计）")
# 优化器配置
parser.add_argument("--embedding_lr", type=float, default=0.01, help="输入层参数的学习率")
parser.add_argument("--unembedding_lr", type=float, default=0.001, help="输出层参数的学习率")
parser.add_argument("--matrix_lr", type=float, default=0.001, help="矩阵参数的学习率")
parser.add_argument("--scalar_lr", type=float, default=0.0, help="标量参数的学习率")
parser.add_argument("--weight_decay", type=float, default=0.0, help="权重衰减")
# 评估配置
parser.add_argument("--eval_every", type=int, default=150, help="每隔 N 步评估验证bpb（-1 表示禁用）")
parser.add_argument("--eval_tokens", type=int, default=20*524288, help="评估验证bpb时使用的 token 数量")

args = parser.parse_args()
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# 初始化训练环境
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
base_dir = get_base_dir()
pt_dtype = torch.float32 if args.dtype == 'float32' else torch.bfloat16
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=pt_dtype) if device_type == "cuda" else nullcontext()
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

# 加载预训练模型和tokenizer
model, tokenizer, meta = load_model("base", device, phase="train", model_tag=args.model_tag, step=args.model_step)
orig_model = model
model = torch.compile(model, dynamic=False)
token_bytes = get_token_bytes(device=device)
model_config_kwargs = meta["model_config"]

num_flops_per_token = model.estimate_flops()  # 用以计算模型的token吞吐量
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
assert args.total_batch_size % world_tokens_per_fwdbwd == 0
grad_accum_steps = args.total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

# 设置优化器
matrix_params = list(orig_model.transformer.parameters())
embedding_params = list(orig_model.embedding.parameters())
unembedding_params = list(orig_model.unembedding.parameters())
resid_params = [orig_model.resid_lambdas]
x0_params = [orig_model.x0_lambdas]
assert len(list(orig_model.parameters())) == len(matrix_params) + len(embedding_params) \
       + len(unembedding_params) + len(resid_params) + len(x0_params)

params_groups = [
    dict(params=embedding_params, lr=args.embedding_lr, weight_decay=0),
    dict(params=matrix_params, lr=args.matrix_lr, weight_decay=args.weight_decay),
    dict(params=unembedding_params, lr=args.unembedding_lr , weight_decay=0),
    dict(params=resid_params, lr=args.scalar_lr , weight_decay=0),
    dict(params=x0_params, lr=args.scalar_lr, weight_decay=0),
]
opt_kwargs = dict(discount_factors=[0.95, 0.95, 0.9, 1.0], eps=1e-8)
AdaQHNFactory = DistAdaQHN if ddp else AdaQHN
adaqhn_optimizer = AdaQHNFactory(params_groups, **opt_kwargs)
optimizers = [adaqhn_optimizer]
for group in adaqhn_optimizer.param_groups:
    group["initial_lr"] = group["lr"]
    group["initial_wd"] = group["weight_decay"]
    group["initial_momentum"] = group["discount_factors"][0]

# 中期训练的数据和数据加载器
train_dataset = TaskMixture([
    SmolTalk(split="train"),  # 46万条通用对话数据
    MMLU(subset="auxiliary_train", split="train"),  # 10万条来自 ARC、MC_TEST、OBQA、RACE 的多选题
    GSM8K(subset="main", split="train"),  # 8千条简单数学和（计算器）工具使用的教学数据
    SimpleSpelling(size=200000, split="train"),  # 20万条简单拼写数据（例如：拼写单词 'apple'）
    SpellingBee(size=80000, split="train"),  # 8万条拼写竞赛数据（例如：'strawberry' 中有多少个 'r'？）
])  # 总计：46万 + 10万 + 8千 + 20万 + 8万 = 84.8万条数据
val_dataset = TaskMixture([
    SmolTalk(split="test"),  # 测试集包含2.4万条数据
    MMLU(subset="all", split="test", stop=5200),  # 测试集包含1.4万条数据，仅使用5200条以匹配训练集比例
    GSM8K(subset="main", split="test", stop=420),  # 测试集包含1320条数据，仅使用420条以匹配训练集比例
])  # 总计：2.4万 + 1.4万 + 0.132万 ≈ 3.9万条数据
# 数据加载器在此定义，输出 inputs, targets：形状为 (device_batch_size, max_seq_len) 的2维张量
# 一个很大的问题是无法提前知道最终的 num_iterations，因为这里不是按总tokens而是epoch。因此创建下面两个全局变量，并在数据生成器内部更新它们。
last_step = False  # 当到达训练数据集的末尾时，将其设为 True
approx_progress = 0.0  # 在一个训练周期内从0逐渐增加到1
def mid_data_generator(split):
    global last_step, approx_progress
    assert split in {"train", "val"}, "split must be 'train' or 'val'"
    dataset = train_dataset if split == "train" else val_dataset
    dataset_size = len(dataset)
    assert dataset_size > 0
    needed_tokens = args.device_batch_size * args.max_seq_len + 1  # 用于构建一个训练批次的 inputs 和 targets
    token_buffer = deque()
    scratch = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=(device_type == "cuda"))
    cursor = ddp_rank  # 每次增加 ddp_world_size，确保每个进程处理不同的文档
    it = 0  # 迭代计数器
    while True:
        # 在产出数据之前，累积足够一个迭代使用的 token
        while len(token_buffer) < needed_tokens:
            conversation = dataset[cursor]
            ids, _ = tokenizer.render_conversation(conversation)
            token_buffer.extend(ids)
            cursor += ddp_world_size
            if cursor >= dataset_size:
                cursor -= dataset_size  # 回绕，开始下一个周期
                if split == "train":
                    last_step = True  # 将 last_step 设为 True，这将终止训练循环
        # 停止条件，用于遵守 num_iterations 参数（如果指定了的话）
        it += 1
        if 0 < args.num_iterations <= it and split == "train":
            last_step = True  # 将 last_step 设为 True，这将终止训练循环
        # 构建 inputs/targets 并产出
        for i in range(needed_tokens):
            scratch[i] = token_buffer.popleft()
        inputs_cpu = scratch[:-1].to(dtype=torch.int32)
        targets_cpu = scratch[1:]
        inputs = inputs_cpu.view(args.device_batch_size, args.max_seq_len).to(device=device, dtype=torch.int32, non_blocking=True)
        targets = targets_cpu.view(args.device_batch_size, args.max_seq_len).to(device=device, dtype=torch.int64, non_blocking=True)
        if split == "train":
            if args.num_iterations > 0:
                approx_progress = it / args.num_iterations  # 根据最大迭代次数计算进度
            else:
                approx_progress = cursor / dataset_size  # 使用数据集遍历比例近似进度
        yield inputs, targets

train_loader = mid_data_generator("train")
build_val_loader = lambda: mid_data_generator("val")
progress = 0  # 在一个训练周期内从0逐渐增加到1

# 学习率规划
def get_lr_multiplier(progress):
    # 前60%无衰减，后40%衰减至0
    return 1 if progress < 0.6 else 1 - (progress - 0.6) / 0.4

# -----------------------------------------------------------------------------
# 训练
x, y = next(train_loader)
# 训练轨迹数据
val_bpb_list = []
train_loss_list = []
min_val_bpb = float("inf")
smooth_train_loss = 0
ema_beta = 0.9
total_training_time = 0
step = 0
while True:
    flops_so_far = num_flops_per_token * args.total_batch_size * step

    # 在所有进程之间同步 last_step，以避免在分布式环境下出现挂起。具体原因如下：
    # 在 DDP 中，不同进程处理的数据分片长度可能略有差异（尤其当数据集大小不能被 world_size 整除时），可能导致不同进程的训练步数不一致，
    # 所以某些进程可能会先一步结束（last_step=True），而其他进程还认为自己有下一步。若不做同步，
    # 提前结束的进程不再参与后续的 all_reduce 通信（例如梯度同步），导致其他进程在通信集合处无限等待，训练挂起。
    if ddp:
        last_step_tensor = torch.tensor(last_step, dtype=torch.int32, device=device)
        dist.all_reduce(last_step_tensor, op=dist.ReduceOp.MAX)
        last_step = bool(last_step_tensor.item())

    # 评估验证集bpb。
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        with autocast_ctx:
            val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
        val_bpb_list.append(val_bpb)
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        model.train()

    # 保存检查点
    if last_step:
        depth = model_config_kwargs["n_layer"]
        output_dirname = args.model_tag if args.model_tag else f"d{depth}"
        checkpoint_dir = os.path.join(base_dir, "mid_checkpoints", output_dirname)
        save_checkpoint(
            checkpoint_dir=checkpoint_dir,
            step=step,
            model_data=orig_model.state_dict(),  # 模型参数
            optimizer_data=[opt.state_dict() for opt in optimizers],  # 优化器状态
            meta_data={
                "step": step,
                "total_training_time": total_training_time,
                "smooth_train_loss": smooth_train_loss,
                "val_bpb": val_bpb,
                "min_val_bpb": min_val_bpb,
                "model_config": model_config_kwargs,
                "user_config": user_config,
                "train_loss_list": train_loss_list,
                "val_bpb_list": val_bpb_list,
            },
            rank=ddp_rank,
        )

    if last_step:
        break

    # -------------------------------------------------------------------------
    # 单步更新
    train_loss = 0  # 计算单步平均训练损失
    synchronize()  # 阻塞CPU，准备计时
    t0 = time.time()
    # 更新超参数，AdaQHN的模型参数偏移需要当前步长
    lrm = get_lr_multiplier(progress)
    for group in adaqhn_optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm

    # 偏移模型参数
    adaqhn_optimizer.offset()

    # 计算梯度
    for micro_step in range(grad_accum_steps):
        with autocast_ctx:
            loss = model(x, y)
        loss = loss / grad_accum_steps
        train_loss += loss.item()
        loss.backward()
        x, y = next(train_loader)
        progress = max(progress, approx_progress)

    # 恢复模型参数
    adaqhn_optimizer.unoffset()
    # 更新模型参数
    adaqhn_optimizer.step()

    # 清除梯度
    model.zero_grad(set_to_none=True)
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    step += 1

    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1))
    train_loss_list.append(debiased_smooth_loss)
    pct_done = 100 * progress
    tok_per_sec = int(args.total_batch_size / dt)
    flops_per_sec = num_flops_per_token * args.total_batch_size / dt
    total_training_time += dt
    print0(f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} |"
           f" dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | total time: {total_training_time/60:.2f}m")

print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
print0(f"Minimum validation bpb: {min_val_bpb:.4f}")

compute_cleanup()
