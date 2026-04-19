"""
评估聊天模型
"""

import argparse
from functools import partial
from contextlib import nullcontext

import torch
import torch.distributed as dist

from src.common import compute_init, compute_cleanup, get_dist_info, print0, autodetect_device_type
from src.checkpoint_manager import load_model
from src.engine import Engine

from tasks.humaneval import HumanEval
from tasks.mmlu import MMLU
from tasks.arc import ARC
from tasks.gsm8k import GSM8K
from tasks.spellingbee import SpellingBee

# -----------------------------------------------------------------------------
# 文本生成式评估循环（逐个处理问题，进行采样、评估）

def run_generative_eval(task_object, tokenizer, model, engine, num_samples, max_new_tokens, temperature, top_k, max_problems=None):

    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    device = model.get_device()

    num_problems = len(task_object) if max_problems is None else min(len(task_object), max_problems)

    num_passed, total = 0, 0
    for i in range(ddp_rank, num_problems, ddp_world_size):
        conversation = task_object[i]

        # 对提示进行分词
        encoded_prompt = tokenizer.render_for_completion(conversation)
        # 获取生成的补全结果
        results, _ = engine.generate_batch(
            encoded_prompt,
            num_samples=num_samples,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        # 将生成的结果解码回文本
        prefix_length = len(encoded_prompt)
        completions = [tokenizer.decode(result_tokens[prefix_length:]) for result_tokens in results]
        # 评估成功标准
        outcomes = [task_object.evaluate(conversation, completion) for completion in completions]
        passed = any(outcomes)

        total += 1
        num_passed += int(passed)

        # 日志记录（覆盖控制台中的同一行）
        print(f"\r\033[KRank {ddp_rank} | {num_passed}/{total} ({100*num_passed/total:.2f}%)", end='', flush=True)
    print()

    # 聚合所有进程上的结果
    if ddp:
        num_passed_tensor = torch.tensor([num_passed], dtype=torch.long, device=device)
        total_tensor = torch.tensor([total], dtype=torch.long, device=device)
        dist.all_reduce(num_passed_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
        num_passed = num_passed_tensor.item()
        total = total_tensor.item()

    print0("=" * 50)
    print0(f"Final: {num_passed}/{total} ({100*num_passed/total:.2f}%)")

    # 返回正确率
    return num_passed/total

# -----------------------------------------------------------------------------
# 分类评估循环。一次处理一个批次，只需检查对应正确答案选项的 logits 即可。

def run_categorical_eval(task_object, tokenizer, model, batch_size, max_problems=None):

    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    device = model.get_device()
    bos = tokenizer.get_bos_token_id()  # 使用 BOS 作为填充 token 是可以的，因为这些位置会被忽略。

    # 批次处理
    num_problems = len(task_object) if max_problems is None else min(len(task_object), max_problems)
    ceil_div = lambda x, y: -(-x // y)
    num_batches = ceil_div(num_problems, batch_size)

    # 进行评估
    letter_to_id_cache = {}  # 许多字母会频繁重复，我们让分词器少做一些工作。
    num_passed, total = 0, 0
    for i in range(ddp_rank, num_batches, ddp_world_size):
        i0, i1 = i * batch_size, min((i + 1) * batch_size, num_problems)

        # 因为长度可能各不相同，因此需要对它们进行 BOS 填充。
        conversations = [task_object[ii] for ii in range(i0, i1)]
        prompt_ids = [tokenizer.render_for_completion(conversation) for conversation in conversations] # TODO: remake the way this works
        max_length = max(len(ids) for ids in prompt_ids)
        answer_time_positions = [len(ids) - 1 for ids in prompt_ids]  # 最后一个token的位置（以及预测的答案）
        padded_prompt_ids = [ids + [bos] * (max_length - len(ids)) for ids in prompt_ids]
        prompt_ids = torch.tensor(padded_prompt_ids, dtype=torch.long, device=device)

        # 并行获取整批对话的 logits
        with torch.no_grad():
            logits = model(prompt_ids)  # (B, T, V)

        # 只关注与选项对应的字母上的可用答案
        # 注意，这极大地简化了评估，因为它将注意力专门集中在可用的字母上
        # 另一种更困难的方式是让助手直接生成回复，然后检查它是否回复了正确的字母（例如 A、B、C、D），但评估通常采用这种更简单的方式。
        for idx, conversation in enumerate(conversations):
            # 获取这道题所有可用选项字母对应的 token ID
            letters = conversation['letters']
            letter_ids = []
            for letter in letters:
                if not letter in letter_to_id_cache:
                    encoded_letter = tokenizer.encode(letter)
                    assert len(encoded_letter) == 1, "Each letter must be a single token"
                    letter_to_id_cache[letter] = encoded_letter[0]
                letter_ids.append(letter_to_id_cache[letter])
            # 将 logits 聚焦到答案位置以及答案所对应的可用字母上
            answer_pos = answer_time_positions[idx]
            focus_logits = logits[idx, answer_pos, letter_ids]
            # 获取 argmax 对应的字母（即预测的答案）
            argmax_letter_id = focus_logits.argmax(dim=-1).item()
            predicted_letter = letters[argmax_letter_id]
            # 评估结果
            outcome = task_object.evaluate(conversation, predicted_letter)
            num_passed += int(outcome)
            total += 1

    # 聚合所有进程上的结果
    if ddp:
        num_passed_tensor = torch.tensor([num_passed], dtype=torch.long, device=device)
        total_tensor = torch.tensor([total], dtype=torch.long, device=device)
        dist.all_reduce(num_passed_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
        num_passed = num_passed_tensor.item()
        total = total_tensor.item()

    average = num_passed/total
    print0(f"Final: {num_passed}/{total} ({100*average:.2f}%)")
    return average

# -----------------------------------------------------------------------------

def run_chat_eval(task_name, model, tokenizer, engine,
                   batch_size=1, num_samples=1, max_new_tokens=512, temperature=0.0, top_k=50,
                   max_problems=None):
    # 创建评估目标
    task_module = {
        'HumanEval': HumanEval,
        'MMLU': partial(MMLU, subset="all", split="test"),
        'ARC-Easy': partial(ARC, subset="ARC-Easy", split="test"),
        'ARC-Challenge': partial(ARC, subset="ARC-Challenge", split="test"),
        'GSM8K': partial(GSM8K, subset="main", split="test"),
        'SpellingBee': partial(SpellingBee, size=256, split="test"),
    }[task_name]
    task_object = task_module()
    # 进行评估
    if task_object.eval_type == 'generative':
        acc = run_generative_eval(task_object, tokenizer, model, engine, num_samples, max_new_tokens, temperature, top_k, max_problems=max_problems)
    elif task_object.eval_type == 'categorical':
        acc = run_categorical_eval(task_object, tokenizer, model, batch_size, max_problems=max_problems)
    else:
        raise ValueError(f"Unsupported task evaluation type: {task_object.eval_type}")
    return acc

# -----------------------------------------------------------------------------
if __name__ == "__main__":

    # 命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--source', type=str, required=True, help="模型来源：mid|sft|rl")
    parser.add_argument('-a', '--task-name', type=str, default=None,
                        help="任务名称。默认 = 所有任务。使用 | 分隔多个任务。")
    parser.add_argument('-d', '--dtype', type=str, default='bfloat16',
                        choices=['float32', 'bfloat16'], help="数据类型")
    parser.add_argument('-t', '--temperature', type=float, default=0.0, help="温度参数")
    parser.add_argument('-m', '--max-new-tokens', type=int, default=512, help="最大生成新 token 数量")
    parser.add_argument('-n', '--num-samples', type=int, default=1, help="采样次数")
    parser.add_argument('-k', '--top-k', type=int, default=50, help="Top-k 采样参数")
    parser.add_argument('-b', '--batch-size', type=int, default=8, help="分类评估时的批次大小")
    parser.add_argument('-g', '--model-tag', type=str, default=None, help="要加载的模型标签")
    parser.add_argument('-s', '--step', type=int, default=None, help="要加载的步数")
    parser.add_argument('-x', '--max-problems', type=int, default=None, help="最大评估问题数量")
    parser.add_argument('--device-type', type=str, default='', choices=['cuda', 'cpu'],
                        help="评估设备类型：cuda|cpu。留空则自动检测。")
    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    ptdtype = torch.float32 if args.dtype == 'float32' else torch.bfloat16
    autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype) if device_type == "cuda" else nullcontext()

    model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)
    engine = Engine(model, tokenizer)

    # 获取需要评估的任务
    all_tasks = ['ARC-Easy', 'ARC-Challenge', 'MMLU', 'GSM8K', 'HumanEval', 'SpellingBee']
    baseline_accuracies = {
        'ARC-Easy': 0.25,  # 四选一选择题 => 25% 随机基线准确率
        'ARC-Challenge': 0.25,  # 四选一选择题 => 25% 随机基线准确率
        'MMLU': 0.25,  # 四选一选择题 => 25% 随机基线准确率
        'GSM8K': 0.0,  # 开放回答问题 => 0% 随机基线准确率
        'HumanEval': 0.0,  # 开放回答问题 => 0% 随机基线准确率
        'SpellingBee': 0.0,  # 开放回答问题 => 0% 随机基线准确率
    }
    task_names = all_tasks if args.task_name is None else args.task_name.split('|')

    # 按顺序运行所有任务的评估
    results = {}
    for task_name in task_names:
        with autocast_ctx:
            acc = run_chat_eval(
                task_name,
                model, tokenizer, engine,
                batch_size=args.batch_size,
                num_samples=args.num_samples,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                max_problems=args.max_problems,
            )
            results[task_name] = acc
            print0(f"{task_name} accuracy: {100 * acc:.2f}%")

    all_tasks_were_evaluated = all(task_name in results for task_name in all_tasks)
    # 计算 ChatCORE 指标，其计算方式与 CORE 类似，即平均中心化准确率。
    chatcore_metric_dict = {}
    if all_tasks_were_evaluated:
        centered_mean = 0
        for task_name, acc in results.items():
            baseline_acc = baseline_accuracies.get(task_name, 0.0)
            centered_acc = (acc - baseline_acc) / (1.0 - baseline_acc)
            centered_mean += centered_acc
        chatcore_metric = centered_mean / len(results)
        print("ChatCORE metric :", {chatcore_metric})

    compute_cleanup()
