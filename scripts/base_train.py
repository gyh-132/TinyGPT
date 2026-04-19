"""
预训练
"""

import os
# 设置 PyTorch 的内存分配配置，必须在import torch之前执行
# 作用是：允许 PyTorch 的 CUDA 内存分配器使用可扩展的内存段（expandable segments）。
# 启用后，分配器可以动态扩展已有的内存段，而不是频繁分配新的固定大小段，这有助于减少内存碎片，提高大张量分配的性能和内存利用率。
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import argparse
import time
import torch
from contextlib import nullcontext

from src.model import GPT, GPTConfig
from src.dataloader import tokenizing_distributed_data_loader, tokenizing_distributed_data_loader_with_state
from src.common import compute_init, compute_cleanup, print0, get_base_dir, get_dist_info, autodetect_device_type
from src.tokenizer import get_tokenizer, get_token_bytes
from src.AdaQHN import DistAdaQHN, AdaQHN
from src.checkpoint_manager import save_checkpoint, load_checkpoint
from src.loss_eval import evaluate_bpb
from src.engine import Engine
from scripts.base_eval import evaluate_model

# -----------------------------------------------------------------------------
# 命令行参数
parser = argparse.ArgumentParser(description="预训练基础模型")
# 运行时环境
parser.add_argument("--device_type", type=str, default="", help="cuda|cpu（留空表示自动检测）")
parser.add_argument("--dtype", type=str, default="bfloat16", help="float32|bfloat16")
# 模型架构
parser.add_argument("--depth", type=int, default=12, help="Transformer模型的深度（层数）")
parser.add_argument("--aspect_ratio", type=int, default=64,
                    help="Transformer模型的维度（宽度）与层数的比值，即model_dim = depth * aspect_ratio")
parser.add_argument("--head_dim", type=int, default=128, help="注意力机制的目标头维度")
parser.add_argument("--max_seq_len", type=int, default=2048, help="最大上下文长度")
# 训练周期（按优先级顺序仅使用其中一个，必须有一个不为-1）
parser.add_argument("--num_iterations", type=int, default=-1, help="显式指定优化步数（-1 表示禁用）")
parser.add_argument("--target_flops", type=float, default=-1.0,
                    help="根据目标浮点运算量计算迭代次数（-1 表示禁用）")
parser.add_argument("--target_param_data_ratio", type=int, default=8,
                    help="根据训练数据与参数量的比值计算迭代次数，-1 表示禁用）")
# 优化器配置
parser.add_argument("--device_batch_size", type=int, default=8, help="单rank的模型前向批次大小（以样本数计）")
parser.add_argument("--total_batch_size", type=int, default=524288, help="总批次大小（以Token计）")
parser.add_argument("--embedding_lr", type=float, default=0.05, help="输入层参数的学习率")
parser.add_argument("--unembedding_lr", type=float, default=0.005, help="输出层参数的学习率")
parser.add_argument("--matrix_lr", type=float, default=0.005, help="中间层矩阵参数的学习率")
parser.add_argument("--scalar_lr", type=float, default=0.1, help="标量参数的学习率（如残差 lambdas、x0 lambdas）")
parser.add_argument("--weight_decay", type=float, default=0.1, help="权重衰减系数（针对中间层的矩阵参数）")
parser.add_argument("--warmup_ratio", type=float, default=0.0, help="学习率预热的迭代步数占比")
parser.add_argument("--warmdown_ratio", type=float, default=0.4, help="学习率衰减的迭代步数占比")
parser.add_argument("--final_lr_frac", type=float, default=0.1, help="最终学习率占初始学习率的比例")
parser.add_argument("--resume_from_step", type=int, default=-1, help="从指定步数恢复训练（-1 表示禁用）")
# 评估配置
parser.add_argument("--eval_every", type=int, default=200, help="每隔 N 步在验证集上评估损失（-1 表示禁用）")
parser.add_argument("--eval_tokens", type=int, default=20*524288, help="用于计算验证损失值的 Token 数量")
parser.add_argument("--core_metric_every", type=int, default=-1, help="每隔 N 步评估 CORE 指标（-1 表示禁用）")
parser.add_argument("--core_metric_max_per_task", type=int, default=500, help="CORE 指标评估中每个任务的样本数量上限")
parser.add_argument("--sample_every", type=int, default=-1, help="每隔 N 步从模型中采样生成文本（-1 表示禁用）")
parser.add_argument("--save_every", type=int, default=-1, help="每隔 N 步保存检查点（-1 表示仅在训练结束时保存）")
# 输出配置
parser.add_argument("--model_tag", type=str, default=None, help="用于保存检查点的模型标识标签")
args = parser.parse_args()
user_config = vars(args).copy()  # 用于日志记录的配置快照
# -----------------------------------------------------------------------------

# 初始化训练环境
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0  # 仅在进程0打印信息
base_dir = get_base_dir()  # 基路径
# 如果是CUDA：创建一个autocast上下文管理器，启用bf16自动混合精度或float32。
pt_dtype = torch.float32 if args.dtype == 'float32' else torch.bfloat16
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=pt_dtype) if device_type == "cuda" else nullcontext()
# 如果是CUDA：赋值为torch.cuda.synchronize函数。调用它会阻塞 CPU直到所有 GPU 计算完成，用于精确计时。
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
# 如果是CUDA：赋值为torch.cuda.max_memory_allocated函数。调用它会返回当前进程为止的显存峰值占用（单位：字节）。
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

# 获取tokenizer、token_bytes和vocab_size
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size}")

# 获取模型形状信息
num_layers = args.depth
model_dim = args.depth * args.aspect_ratio
def find_num_heads(model_dim, target_head_dim):
    ideal = max(1, round(model_dim / target_head_dim))
    for offset in range(model_dim):
        for candidate in [ideal + offset, ideal - offset]:
            if candidate > 0 and model_dim % candidate == 0:
                return candidate
    return 1
num_heads = find_num_heads(model_dim, args.head_dim)  # 根据model_dim和args.head_dim判断需要多少头
num_kv_heads = num_heads  # 默认相同，不启用GQA
print0(f"num_layers: {num_layers}")
print0(f"model_dim: {model_dim}")
print0(f"num_heads: {num_heads}")
print0(f"num_kv_heads: {num_kv_heads}")

# 计算梯度累积步数
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len  # 单rank的模型每批次前向使用的token总数
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size  # 乘以ddp_world_size即为模型每批次前向使用的token总数
assert args.total_batch_size % world_tokens_per_fwdbwd == 0
grad_accum_steps = args.total_batch_size // world_tokens_per_fwdbwd  # 梯度累积步数，每grad_accum_steps个前向进行一次反向
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

# 根据全局batch（以token计）缩放学习率，正比
batch_lr_scale = 1.0
reference_batch_size = 2**19
batch_ratio = args.total_batch_size / reference_batch_size
if batch_ratio != 1.0:
    batch_lr_scale = batch_ratio ** 0.5
    print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {args.total_batch_size:,} (reference: {reference_batch_size:,})")

# 根据层数缩放权重衰减系数，反比
weight_decay_scaled = args.weight_decay * (12 / args.depth)**2
if args.depth != 12:
    print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

# -----------------------------------------------------------------------------
# 初始化模型
model_config_kwargs = dict(sequence_len=args.max_seq_len, vocab_size=vocab_size, n_layer=num_layers, n_head=num_heads,
                           n_kv_head=num_kv_heads, n_embd=model_dim)
with torch.device("meta"):
    # 记录张量的元信息（如形状、数据类型、设备），但不分配实际内存来存储数据。
    model_config = GPTConfig(**model_config_kwargs)
    model = GPT(model_config)
model.to_empty(device=device)  # 分配内存
model.init_weights()  # 正式初始化

# 如果是恢复训练，则加载检查点
output_dirname = args.model_tag if args.model_tag else f"d{args.depth}"  # 默认是d+模型深度，如d12
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
resuming = args.resume_from_step != -1
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank)
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data  # 释放内存

orig_model = model  # 原始未编译模型，但参数同步改变
model = torch.compile(model, dynamic=False)  # 编译模型以加速训练，dynamic=False表示不改变形状
num_params = sum(p.numel() for p in model.parameters())  # 获取编译后的模型参数总量
num_scaling_params = orig_model.num_scaling_params()  # 获取原始模型参数总量
print0(f"Number of parameters: {num_params:,} (scaling: {num_scaling_params:,})")
num_flops_per_token = model.estimate_flops()  # 估计单个token在前向过程所需的浮点运算次数
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# 计算迭代次数
assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
if args.num_iterations > 0:
    # 第一种，指定
    num_iterations = args.num_iterations
    print0(f"Using user-provided number of iterations: {num_iterations:,}")
elif args.target_flops > 0:
    # 第二种，根据目标浮点运算总次数计算
    num_iterations = round(args.target_flops / (num_flops_per_token * args.total_batch_size))
    print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
elif args.target_param_data_ratio > 0:
    # 第三种，根据目标token总数计算
    target_tokens = args.target_param_data_ratio * num_scaling_params
    num_iterations = target_tokens // args.total_batch_size
    print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
else:
    raise ValueError("No training horizon specified")
total_tokens = args.total_batch_size * num_iterations
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Tokens : Params ratio: {args.total_batch_size * num_iterations / num_scaling_params:.2f}")
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

# -----------------------------------------------------------------------------
# 设置优化器
# 模型的可学习参数共五部分： (matrix, embedding, lm_head, resid_lambdas, x0_lambdas)
matrix_params = list(orig_model.transformer.parameters())
embedding_params = list(orig_model.embedding.parameters())
unembedding_params = list(orig_model.unembedding.parameters())
resid_params = [orig_model.resid_lambdas]
x0_params = [orig_model.x0_lambdas]
assert len(list(orig_model.parameters())) == len(matrix_params) + len(embedding_params) \
       + len(unembedding_params) + len(resid_params) + len(x0_params)

params_groups = [
    dict(params=embedding_params, lr=args.embedding_lr * batch_lr_scale, weight_decay=0),
    dict(params=matrix_params, lr=args.matrix_lr * batch_lr_scale, weight_decay=args.weight_decay * weight_decay_scaled),
    dict(params=unembedding_params, lr=args.unembedding_lr * batch_lr_scale , weight_decay=0),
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

if resuming:
    for opt, dat in zip(optimizers, optimizer_data):
        opt.load_state_dict(dat)
    del optimizer_data

# -----------------------------------------------------------------------------
# 加载训练和验证数据
tokens_dir = os.path.join(base_dir, "tokenized_data")
dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
train_loader = tokenizing_distributed_data_loader_with_state(tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict)
build_val_loader = lambda: tokenizing_distributed_data_loader(tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device)
x, y, dataloader_state_dict = next(train_loader)

# 学习率规划，预热+退火，返回与原始学习率的比例
def get_lr_multiplier(it):
    warmup_iters = round(args.warmup_ratio * num_iterations)
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

# 权重衰减系数规划，线性减小，返回与原始权重衰减系数的比例
def get_weight_decay(it):
    return 1 - it / num_iterations

# 动量系数规划，线性增长，返回与原始动量系数的比例
def get_momentum(it):
    return it / num_iterations

# -----------------------------------------------------------------------------
# 加载训练状态
if not resuming:
    step = 0
    val_bpb = None
    min_val_bpb = float("inf")
    smooth_train_loss = 0
    total_training_time = 0
    # 训练轨迹数据
    val_bpb_list = []  # 验证bpb
    train_loss_list = []  # 训练损失
    update_norms = {}  # 更新方向二范数
    for name, _ in orig_model.named_parameters():
        update_norms[name] = {"value": 0, "list": []}
else:
    step = meta_data["step"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = meta_data["min_val_bpb"]
    smooth_train_loss = meta_data["smooth_train_loss"]
    total_training_time = meta_data["total_training_time"]
    # 训练轨迹数据
    val_bpb_list = meta_data["val_bpb_list"]
    train_loss_list = meta_data["train_loss_list"]
    update_norms = meta_data["update_norms"]

# -----------------------------------------------------------------------------
# 训练模型
while True:
    last_step = step == num_iterations  # 是否最后一步

    # 计算验证bpb
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        with autocast_ctx:
            # 分布式环境下，val_bpb的汇总平均已在 evaluate_bpb 函数内部完成
            val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
        val_bpb_list.append(val_bpb)  # 记录训练轨迹数据
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        model.train()

    # 评估核心指标
    results = {}
    if args.core_metric_every > 0 and (last_step or (step > 0 and step % args.core_metric_every == 0)):
        model.eval()
        with autocast_ctx:
            # 分布式环境下，results的汇总平均已在 evaluate_model —— evaluate_task 函数内部完成
            results = evaluate_model(orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task)
        print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
        model.train()

    # 查看模型输出，仅主进程打印
    if args.sample_every > 0 and master_process and (last_step or (step > 0 and step % args.sample_every == 0)):
        model.eval()
        prompts = [
            "The capital of France is",
            "The chemical symbol of gold is",
            "If yesterday was Friday, then tomorrow will be",
            "The opposite of hot is",
            "The planets of the solar system are:",
            "My favorite color is",
            "If 5*x + 3 = 13, then x is",
        ]
        engine = Engine(orig_model, tokenizer)  # 使用原始模型以避免重新编译
        for prompt in prompts:
            # 预训练的数据确定包含<|bos|>（文档开头或上一文档结束的标签），但不一定
            tokens = tokenizer(prompt, prepend="<|bos|>")
            with autocast_ctx:
                sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
            print0(tokenizer.decode(sample[0]))
        model.train()

    # 保存检查点，因为优化器状态optimizer_data切片，所以每个进程都保存。
    # save_checkpoint函数中有主进程判断条件来防止重复覆盖保存model_data和meta_data
    if last_step or (step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0):
        save_checkpoint(
            checkpoint_dir = checkpoint_dir,
            step = step,
            model_data = orig_model.state_dict(),  # 模型参数
            optimizer_data = [opt.state_dict() for opt in optimizers],  # 优化器状态
            meta_data = {
                "step": step,
                "total_training_time": total_training_time,  # 至今训练时间
                "smooth_train_loss": smooth_train_loss,  # 最后一步的训练损失（平滑）
                "val_bpb": val_bpb,  # 最后一步的验证bpb
                "min_val_bpb": min_val_bpb,  # 最低的验证bpb
                "model_config": model_config_kwargs,  # 模型配置
                "user_config": user_config,  # 训练配置
                "dataloader_state_dict": dataloader_state_dict,  # 数据批次加载状态
                "train_loss_list": train_loss_list,  # 主进程的训练损失轨迹
                "val_bpb_list": val_bpb_list,  # 验证bpb轨迹
                "update_norms": update_norms,  # 优化器在各层的更新方向二范数轨迹
            },
            rank = ddp_rank,
        )

    # 满足条件则终止训练
    if last_step:
        break

    # -------------------------------------------------------------------------
    # 单步更新
    train_loss = 0  # 计算单步平均训练损失
    synchronize()  # 阻塞CPU，准备计时
    t0 = time.time()

    # 更新超参数，AdaQHN的模型参数偏移需要当前步长
    lrm = get_lr_multiplier(step)
    wdm = get_weight_decay(step)
    cmm = get_momentum(step)
    for group in adaqhn_optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        group["weight_decay"] = group["initial_wd"] * wdm
        # 从 0.8*initial_momentum 线性增长到 1*initial_momentum
        group["discount_factors"][0] = (1 - cmm) * 0.85 * group["initial_momentum"] + cmm * group["initial_momentum"]

    # 偏移模型参数
    adaqhn_optimizer.offset()
    # 计算梯度
    for micro_step in range(grad_accum_steps):
        with autocast_ctx:
            loss = model(x, y)
        loss = loss / grad_accum_steps
        train_loss += loss.item()
        loss.backward()
        x, y, dataloader_state_dict = next(train_loader)
    # 恢复模型参数
    adaqhn_optimizer.unoffset()
    # 更新模型参数
    adaqhn_optimizer.step()

    # 获取更新方向2范数
    norms = adaqhn_optimizer.update_norms
    for name, param in orig_model.named_parameters():
        norm = norms.get(param, 0.0)  # 通过参数对象获取
        update_norms[name]['list'].append(norm)
    # 清除梯度
    model.zero_grad(set_to_none=True)
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    # 步数+1
    step += 1

    # 日志记录
    ema_beta = 0.9
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** step)  # 平滑训练损失
    train_loss_list.append(debiased_smooth_loss)  # 记录训练轨迹数据
    pct_done = 100 * step / num_iterations  # 训练进度
    tok_per_sec = int(args.total_batch_size / dt)  # token吞吐量/秒
    total_training_time += dt  # 当前总训练时间
    avg_time_per_step = total_training_time / step  # 平均每步训练时间/秒
    remaining_steps = num_iterations - step  # 剩余训练步数
    eta_seconds = remaining_steps * avg_time_per_step  # 预估剩余训练时间/秒
    eta_str = f" | eta: {eta_seconds / 60:.1f}m"  # 预估剩余训练时间/分钟
    print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} "
           f"| lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,}"
           f"| total time: {total_training_time / 60:.2f}m{eta_str}")

print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time / 60:.2f}m")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")

compute_cleanup()