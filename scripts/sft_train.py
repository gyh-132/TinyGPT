"""
对基座模型（base，mid）进行微调，使其成为对话模型。
"""

import argparse
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import time
import torch
from contextlib import nullcontext

from src.common import compute_init, compute_cleanup, get_base_dir, print0, autodetect_device_type, get_dist_info
from src.checkpoint_manager import load_model
from src.checkpoint_manager import save_checkpoint
from src.engine import Engine
from src.loss_eval import evaluate_bpb
from src.tokenizer import get_token_bytes
from src.AdaQHN import AdaQHN, DistAdaQHN

from tasks.common import TaskMixture
from tasks.arc import ARC
from tasks.gsm8k import GSM8K
from tasks.smoltalk import SmolTalk
from tasks.spellingbee import SimpleSpelling, SpellingBee

# -----------------------------------------------------------------------------
# 命令行参数
parser = argparse.ArgumentParser(description="用于对话模型的监督微调")
# 运行时配置
parser.add_argument("--device_type", type=str, default="", help="cuda|cpu（留空则自动检测）")
parser.add_argument("--dtype", type=str, default="bfloat16", help="float32|bfloat16")
# 模型加载
parser.add_argument("--source", type=str, default="mid", help="base|mid - 从哪个检查点加载模型")
parser.add_argument("--model_tag", type=str, default=None, help="要加载的模型标签")
parser.add_argument("--model_step", type=int, default=None, help="要加载的模型步数")
# 训练周期
parser.add_argument("--num_iterations", type=int, default=-1, help="覆盖迭代次数（-1 表示使用 num_epochs）")
parser.add_argument("--num_epochs", type=int, default=1, help="训练轮数")
# 批次大小
parser.add_argument("--device_batch_size", type=int, default=4, help="单rank的模型前向批次大小（以样本数计）")
parser.add_argument("--target_examples_per_step", type=int, default=32, help="每个优化步骤的目标样本数")
# 优化参数
parser.add_argument("--embedding_lr", type=float, default=0.0, help="输入层参数的学习率")
parser.add_argument("--unembedding_lr", type=float, default=0.0003, help="输出层参数的学习率")
parser.add_argument("--matrix_lr", type=float, default=0.0003, help="矩阵参数的学习率")
parser.add_argument("--scalar_lr", type=float, default=0.0, help="标量参数的学习率")
parser.add_argument("--weight_decay", type=float, default=0.0, help="权重衰减")
# 评估配置
parser.add_argument("--eval_every", type=int, default=100, help="每隔N步评估验证集损失")
parser.add_argument("--eval_steps", type=int, default=100, help="评估验证集损失时使用的批次数")
args = parser.parse_args()
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# 环境初始化
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
base_dir = get_base_dir()
ptdtype = torch.float32 if args.dtype == 'float32' else torch.bfloat16
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype) if device_type == "cuda" else nullcontext()
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

# 加载模型和tokenizer
model, tokenizer, meta = load_model(args.source, device, phase="train", model_tag=args.model_tag, step=args.model_step)
orig_model = model
model = torch.compile(model, dynamic=True)
engine = Engine(model, tokenizer)
token_bytes = get_token_bytes(device=device)
model_config_kwargs = meta["model_config"]

# -----------------------------------------------------------------------------
# 混合任务数据集，训练和验证
train_ds = TaskMixture([
    ARC(subset="ARC-Easy", split="train"),  # 2.3K 行
    ARC(subset="ARC-Challenge", split="train"), # 1.1K 行
    GSM8K(subset="main", split="train"), # 8K 行
    SmolTalk(split="train", stop=10_000), # 10K 行
    SimpleSpelling(size=300, split="train"), # 300 行
    SpellingBee(size=300, split="train"), # 300 行
])  # 2.3K + 1.1K + 8K + 10K + + 0.3K + 0.3K = 22K 行
val_ds = SmolTalk(split="test")  # 通用对话，共 24k 行

# -----------------------------------------------------------------------------
# 小批次数据加载器
def sft_data_generator(dataset, batch_size):
    pad_token_id = tokenizer.encode_special("<|assistant_end|>")
    def collate_and_yield(batch):
        nrows = len(batch)
        ncols = max(len(ids) for ids, mask in batch) - 1  # 长度为 n 的序列会生成 n-1 的输入/目标对
        # 首先全部填充pad_token_id和-1
        inputs = torch.full((nrows, ncols), pad_token_id, dtype=torch.long)
        targets = torch.full((nrows, ncols), -1, dtype=torch.long)  # -1 是忽略标签
        for i, (ids, mask) in enumerate(batch):
            n = len(ids)
            ids_tensor = torch.tensor(ids, dtype=torch.long)
            # 替换为ids和targets
            inputs[i, :n-1] = ids_tensor[:-1]
            row_targets = ids_tensor[1:]
            # 掩码为0的部分相应的targets也替换为-1，在模型前向中-1标签不参与计算损失
            mask_tensor = torch.tensor(mask[1:], dtype=torch.long)
            row_targets[mask_tensor == 0] = -1
            targets[i, :n-1] = row_targets
        inputs = inputs.to(device)
        targets = targets.to(device)
        return inputs, targets

    batch = []
    while True:
        for i in range(ddp_rank, len(dataset), ddp_world_size):
            doc = dataset[i]
            ids, mask = tokenizer.render_conversation(doc)
            batch.append((ids, mask))
            if len(batch) == batch_size:
                yield collate_and_yield(batch)
                batch = []

examples_per_step = args.device_batch_size * ddp_world_size
print0(f"Target examples per step: {args.target_examples_per_step}")
print0(f"Device batch size: {args.device_batch_size}")
print0(f"Examples per step is device_batch_size * ddp_world_size: {examples_per_step}")
assert args.target_examples_per_step % examples_per_step == 0, "Target examples per step must be divisible by examples per step"
grad_accum_steps = args.target_examples_per_step // examples_per_step
print0(f"=> Setting grad accum steps: {grad_accum_steps}")

if args.num_iterations == -1:
    assert args.num_epochs > 0, "num_epochs must be positive if num_iterations is -1"
    num_iterations = (len(train_ds) // args.target_examples_per_step) * args.num_epochs
else:
    num_iterations = args.num_iterations
train_loader = sft_data_generator(train_ds, batch_size=args.device_batch_size)
build_val_loader = lambda: sft_data_generator(val_ds, batch_size=args.device_batch_size)

# -----------------------------------------------------------------------------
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
opt_kwargs = dict(discount_factors=[0.999, 0.999, 0.7, 1.0], eps=1e-8)
AdaQHNFactory = DistAdaQHN if ddp else AdaQHN
adaqhn_optimizer = AdaQHNFactory(params_groups, **opt_kwargs)
optimizers = [adaqhn_optimizer]
for group in adaqhn_optimizer.param_groups:
    group["initial_lr"] = group["lr"]
    group["initial_wd"] = group["weight_decay"]
    group["initial_momentum"] = group["discount_factors"][0]

# -----------------------------------------------------------------------------
# 训练模型

# 学习率规划
def get_lr_multiplier(it):
    lrm = 1.0 - it / num_iterations
    return lrm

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

# Go!
for step in range(num_iterations):
    last_step = step == num_iterations - 1

    # 评估验证集bpb
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        with autocast_ctx:
            val_bpb = evaluate_bpb(model, val_loader, args.eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
        val_bpb_list.append(val_bpb)
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        model.train()

    # 保存检查点
    if last_step:
        depth = model_config_kwargs["n_layer"]
        output_dirname = args.model_tag if args.model_tag else f"d{depth}"
        checkpoint_dir = os.path.join(base_dir, "sft_checkpoints", output_dirname)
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
    lrm = get_lr_multiplier(step)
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

    # 恢复模型参数
    adaqhn_optimizer.unoffset()
    # 更新模型参数
    adaqhn_optimizer.step()

    # 清除梯度
    model.zero_grad(set_to_none=True)
    synchronize()
    t1 = time.time()
    dt = t1 - t0

    step += 1

    ema_beta = 0.9
    total_training_time = 0
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
    train_loss_list.append(debiased_smooth_loss)
    pct_done = 100 * step / num_iterations  # 训练进度
    total_training_time += dt
    print0(f"step {step:05d} ({pct_done:.2f}%)| loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} |"
           f" dt: {dt * 1000:.2f}ms | total time: {total_training_time / 60:.2f}m")

print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
print0(f"Minimum validation bpb: {min_val_bpb:.4f}")

compute_cleanup()
