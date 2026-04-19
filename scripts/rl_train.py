"""
在 GSM8K 数据集上通过“GRPO”进行强化学习。

这里给 GRPO 加上引号是因为最终得到的方案其实要简单得多，且更接近于 ReinForce：

1) 去掉信任区域，因此没有针对参考模型的 KL 正则化。
2) 在线策略，因此不需要 PPO 的比例项和裁剪。
3) 采用 GAPO 风格的归一化，即 token 级别的归一化，而非序列级别。
4) 优势函数不使用 (r - mu)/sigma 这样的 z 分数归一化，而是只使用 (r - mu)。
"""

import argparse
import os
import itertools
import torch
import torch.distributed as dist
from contextlib import nullcontext

from src.common import compute_init, compute_cleanup, print0, get_base_dir, autodetect_device_type, get_dist_info
from src.checkpoint_manager import save_checkpoint, load_model
from src.AdaQHN import AdaQHN, DistAdaQHN
from src.engine import Engine
from tasks.gsm8k import GSM8K

# -----------------------------------------------------------------------------
# 命令行参数
parser = argparse.ArgumentParser(description="在 GSM8K 数据集上进行强化学习")
# 运行环境
parser.add_argument("--device_type", type=str, default="", help="cuda|cpu（留空表示自动检测）")
parser.add_argument("--dtype", type=str, default="bfloat16", help="float32|bfloat16")
# 模型加载
parser.add_argument("--source", type=str, default="sft", help="mid|sft - 选择从哪个检查点加载模型")
parser.add_argument("--model_tag", type=str, default=None, help="要加载的模型标签")
parser.add_argument("--model_step", type=int, default=None, help="要加载的模型步数")
# 训练时长
parser.add_argument("--num_epochs", type=int, default=1, help="在 GSM8K 数据集上训练的轮数")
# 批次大小 / 采样
parser.add_argument("--device_batch_size", type=int, default=8, help="每次前向传播的单设备最大批次大小")
parser.add_argument("--examples_per_step", type=int, default=16, help="所有rank上每个优化步的总问题数")
parser.add_argument("--num_samples", type=int, default=16, help="每个问题的采样次数，数据迭代器的batch")
# 生成设置
parser.add_argument("--max_new_tokens", type=int, default=256, help="每个采样生成的最大 token 数")
parser.add_argument("--temperature", type=float, default=0.7, help="采样温度")
parser.add_argument("--top_k", type=int, default=50, help="top-k 采样（设为 0 表示禁用）")
# 优化参数
parser.add_argument("--embedding_lr", type=float, default=0.0, help="输入层参数的学习率")
parser.add_argument("--unembedding_lr", type=float, default=0.0003, help="输出层参数的学习率")
parser.add_argument("--matrix_lr", type=float, default=0.0003, help="矩阵参数的学习率")
parser.add_argument("--scalar_lr", type=float, default=0.0, help="标量参数的学习率")
parser.add_argument("--weight_decay", type=float, default=0.0, help="权重衰减")
# 评估/检查点保存
parser.add_argument("--eval_every", type=int, default=60, help="每隔 N 步评估一次 pass@k")
parser.add_argument("--eval_examples", type=int, default=400, help="用于 pass@k 评估的样本数（问题数）")
parser.add_argument("--save_every", type=int, default=60, help="每隔 N 步保存一次检查点")
args = parser.parse_args()
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# 初始化环境
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
base_dir = get_base_dir()
ptdtype = torch.float32 if args.dtype == 'float32' else torch.bfloat16
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype) if device_type == "cuda" else nullcontext()
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

# 加载模型和tokenizer
model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.model_step)
engine = Engine(model, tokenizer)
model_config_kwargs = meta["model_config"]

# -----------------------------------------------------------------------------

train_task = GSM8K(subset="main", split="train")
val_task = GSM8K(subset="main", split="test")
num_steps = (len(train_task) // args.examples_per_step) * args.num_epochs  # 训练args.num_epochs个epoch
print0(f"Calculated number of steps: {num_steps}")

@torch.no_grad()
def get_batch():
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    rank_indices = range(ddp_rank, len(train_task), ddp_world_size)
    for example_idx in itertools.cycle(rank_indices):  # itertools.cycle是无限循环迭代器，一次一个样本
        # 首先获取用户和助手消息的完整对话。
        conversation = train_task[example_idx]
        # 对对话进行分词，删除最后一条助手消息，并改为预备让助手生成补全内容。
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)

        # 使用批量生成方式生成 num_samples 个样本，通过循环来避免内存溢出（OOM）。
        model.eval()  # 确保模型是评估模式
        generated_token_sequences = []
        masks = []
        # 注意，因此该函数迭代器的batch是args.num_samples而不是args.device_batch_size
        num_sampling_steps = args.num_samples // args.device_batch_size
        for sampling_step in range(num_sampling_steps):
            seed = hash((step, example_idx, sampling_step)) & 0x7FFFFFFF  # 生成非负种子
            with autocast_ctx:
                generated_token_sequences_batch, masks_batch = engine.generate_batch(
                    tokens,
                    num_samples=args.device_batch_size,
                    max_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    seed=seed,  # 必须确保在每个采样步骤更改随机种子。
                )
            generated_token_sequences.extend(generated_token_sequences_batch)
            masks.extend(masks_batch)

        # 对每个采样的样本计算奖励
        rewards = []
        for sample_tokens in generated_token_sequences:
            # 仅获取生成的token
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            # 计算奖励
            reward = train_task.reward(conversation, generated_text)  # 答对为1.0，答错为0.0
            rewards.append(reward)  # (batch)

        # 填充
        max_length = max(len(seq) for seq in generated_token_sequences)
        padded_generated_token_sequences = [seq + [assistant_end] * (max_length - len(seq)) for seq in generated_token_sequences]
        padded_masks = [mask + [0] * (max_length - len(mask)) for mask in masks]
        # 将序列和掩码堆叠成 PyTorch 张量。
        ids = torch.tensor(padded_generated_token_sequences, dtype=torch.long, device=device)
        mask_ids = torch.tensor(padded_masks, dtype=torch.long, device=device)
        # 生成 Transformer 的自回归输入和目标。
        inputs = ids[:, :-1]
        targets = ids[:, 1:].clone()  # 克隆以避免原地修改targets
        targets[mask_ids[:, 1:] == 0] = -1
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        # 通过直接减去均值来计算优势（而非使用 z-score (x-mu)/sigma）。
        mu = rewards.mean()
        advantages = rewards - mu

        yield generated_token_sequences, inputs, targets, rewards, advantages

# -----------------------------------------------------------------------------
# 用于 GSM8K 数据集的简单评估循环，计算 pass@k 指标。
def run_gsm8k_eval(task, tokenizer, engine,
    max_examples=None, num_samples=1, max_completion_tokens=256, temperature=0.0, top_k=50):
    """
    评估 GSM8K 任务并返回一个包含评估结果记录的列表。
    在分布式环境下，所有 rank 会协同工作，但本函数不会跨 rank 进行归约操作，这由调用方负责。
    由于评估过程可能耗时较长，本函数会逐个 yield 记录。
    """
    max_examples = min(max_examples, len(task)) if max_examples is not None else len(task)
    for idx in range(ddp_rank, max_examples, ddp_world_size):
        conversation = task[idx]
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)
        assert num_samples <= args.device_batch_size  # 通常这是成立的。如果不是的话可以再加一个循环
        generated_token_sequences, masks = engine.generate_batch(
            tokens,
            num_samples=num_samples,
            max_tokens=max_completion_tokens,
            temperature=temperature,
            top_k=top_k
        )
        # 检查每个样本的正确性。
        outcomes = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            is_correct = task.evaluate(conversation, generated_text)  # 正确为1，错误为0
            outcomes.append({
                "is_correct": is_correct
            })
        record = {
            "idx": idx,  # 样本标签
            "outcomes": outcomes,  # num_samples个回答的is_correct
        }
        yield record

# -----------------------------------------------------------------------------
# Training loop

# 学习率规划，从1线性衰减到0。
def get_lr_multiplier(it):
    lrm = 1.0 - it / num_steps
    return lrm

# 设置优化器
matrix_params = list(model.transformer.parameters())
embedding_params = list(model.embedding.parameters())
unembedding_params = list(model.unembedding.parameters())
resid_params = [model.resid_lambdas]
x0_params = [model.x0_lambdas]
assert len(list(model.parameters())) == len(matrix_params) + len(embedding_params) \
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

print0(f"Total sequences per step: {args.examples_per_step * args.num_samples}")
assert args.examples_per_step % ddp_world_size == 0, "Desired examples per step must be divisible by the number of ranks"
# 计算每一rank需要处理的样本数，以达到所需的 examples_per_step。
examples_per_rank = args.examples_per_step // ddp_world_size
print0(f"Calculated examples per rank: {examples_per_rank}")

passk_list = []
mean_reward_list = []

# 启动训练循环。
batch_iterator = get_batch()
for step in range(num_steps):

    if step % args.eval_every == 0:
        model.eval()
        passk = torch.zeros(args.device_batch_size, device=device)  # pass@k for k=1..device_batch_size
        with autocast_ctx:
            records_iter = run_gsm8k_eval(val_task, tokenizer, engine, num_samples=args.device_batch_size,
                                          max_examples=args.eval_examples, temperature=1.0)
            records = list(records_iter)  # 约为（len(task), batch）
        for k in range(1, args.device_batch_size + 1):
            # 若对每个测试样本生成的k次回答中存在一次正确，那么
            # any(o["is_correct"] for o in r["outcomes"][:k])值为true，意为模型在该测试样本上正确
            # passk[k - 1]则表示模型（batch=k）在总测试样本集上回答正确的次数
            passk[k - 1] = sum(any(o["is_correct"] for o in r["outcomes"][:k]) for r in records)
        num_records = torch.tensor(len(records), dtype=torch.long, device=device)  # 测试样本总数
        if ddp:  # 分布式环境下，规约求和
            dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
            dist.all_reduce(passk, op=dist.ReduceOp.SUM)
        passk = passk / num_records.item()  # 回答正确的概率，形状为(batch)
        print_passk = [f"Pass@{k}: {passk[k - 1].item():.4f}" for k in range(1, args.device_batch_size + 1)]
        print0(f"Step {step} | {', '.join(print_passk)}")
        log_passk = {f"pass@{k}": passk[k - 1].item() for k in range(1, args.device_batch_size + 1)}
        passk_list.append({
            "step": step,
            **log_passk,
        })

    # 更新超参数，AdaQHN的模型参数偏移需要当前步长
    lrm = get_lr_multiplier(step)
    for group in adaqhn_optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    # 偏移模型参数
    adaqhn_optimizer.offset()

    # 对数据集中多个样本的 rollout 数据进行前向/反向传播。
    rewards_list = []
    sequence_lengths = []
    for example_step in range(examples_per_rank):
        # 获取训练数据集中与一个样本对应的一个批次。
        sequences_all, inputs_all, targets_all, rewards_all, advantages_all = next(batch_iterator)
        # 评估损失和梯度。
        model.train()  # 确保模型在训练状态
        # 还需要一个循环，因为无论如何都不能超过 device_batch_size。
        assert inputs_all.size(0) % args.device_batch_size == 0
        num_passes = inputs_all.size(0) // args.device_batch_size
        for pass_idx in range(num_passes):
            b0, b1 = pass_idx * args.device_batch_size, (pass_idx + 1) * args.device_batch_size
            inputs = inputs_all[b0:b1]
            targets = targets_all[b0:b1]
            rewards = rewards_all[b0:b1]
            advantages = advantages_all[b0:b1]
            # 计算对数概率。注意，损失函数计算的是负对数似然 NLL = -logp。
            with autocast_ctx:
                logp = -model(inputs, targets, loss_reduction='none').view_as(inputs)  # (B, T)
            # 计算策略梯度（PG）目标。注意，ignore_index=-1 可确保无效 token 的损失为 0。
            pg_obj = (logp * advantages.unsqueeze(-1)).sum()  # (B, T)*(B, 1)
            # 按有效 token 数、前向次数和每个 rank 的样本数进行归一化。
            num_valid = (targets >= 0).sum().clamp(min=1)  # .clamp(min=1)表示最小值为1，避免有效样本token总数为0导致的边界问题
            pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)  # 归一化
            # 注意，因为我们在在线策略下工作，所以无需添加 PPO 的比例项和裁剪。
            # 最后，构造出我们希望最小化的损失函数（而不是我们希望最大化的目标函数）。
            loss = -pg_obj
            loss.backward()
            print0(f"Step {step}/{num_steps} | Example step {example_step} | Pass {pass_idx} | loss: {loss.item():.6f} | Average reward: {rewards.mean().item()}")
        # 日志
        rewards_list.append(rewards_all.mean().item())  # 当前前向批次样本数据中模型回答正确的比例
        sequence_lengths.extend(len(seq) for seq in sequences_all)  # 每个样本的总token个数（包括提示）

    # 记录这一轮 rollout 过程中的各种日志信息。
    mean_reward = sum(rewards_list) / len(rewards_list)  # 平均比例
    mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)  # 平均token个数
    if ddp:  # 分布式归约
        mean_reward_tensor = torch.tensor(mean_reward, dtype=torch.float, device=device)
        mean_sequence_length_tensor = torch.tensor(mean_sequence_length, dtype=torch.float, device=device)
        dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(mean_sequence_length_tensor, op=dist.ReduceOp.AVG)
        mean_reward = mean_reward_tensor.item()
        mean_sequence_length = mean_sequence_length_tensor.item()
    print0(f"Step {step}/{num_steps} | Average reward: {mean_reward} | Average sequence length: {mean_sequence_length:.2f}")
    mean_reward_list.append({
        "step": step,
        "reward": mean_reward,
        "sequence_length": mean_sequence_length,
    })

    # 恢复模型参数
    adaqhn_optimizer.unoffset()
    # 更新模型参数
    adaqhn_optimizer.step()
    model.zero_grad(set_to_none=True)

    # 仅主进程在训练结束时保存
    if master_process and step == num_steps - 1:
        depth = model_config_kwargs["n_layer"]
        output_dirname = args.model_tag if args.model_tag else f"d{depth}"
        checkpoint_dir = os.path.join(base_dir, "rl_checkpoints", output_dirname)
        save_checkpoint(
            checkpoint_dir=checkpoint_dir,
            step=step,
            model_data=model.state_dict(),
            optimizer_data=None,  # 不再保存优化器状态
            meta_data={
                "model_config": model_config_kwargs,
                "user_config": user_config,
                "passk_list": passk_list,
                "mean_reward_list": mean_reward_list,
            },
            rank=ddp_rank,
        )
        print(f"✅ Saved model checkpoint to {checkpoint_dir}")

compute_cleanup()
