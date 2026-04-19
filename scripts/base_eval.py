"""
评估给定模型的 CORE 指标
"""
import os
import csv
import time
import json
import yaml
import shutil
import random
import zipfile
import tempfile
from contextlib import nullcontext

import torch
import argparse

from src.common import compute_init, compute_cleanup, print0, get_base_dir, autodetect_device_type, download_file_with_lock
from src.checkpoint_manager import load_model
from src.core_eval import evaluate_task
from src.dataloader import tokenizing_distributed_data_loader
from src.tokenizer import get_token_bytes
from src.loss_eval import evaluate_bpb
from src.engine import Engine



# 评估 CORE 指标需要大约 162MB 的数据。
EVAL_BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"

def place_eval_bundle(file_path):
    # 此处 file_path 指向 eval_bundle.zip 文件的路径，函数功能是将其解压放在指定路径
    base_dir = get_base_dir()
    eval_bundle_dir = os.path.join(base_dir, "eval_bundle")
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(file_path, 'r') as zip_ref:
            zip_ref.extractall(tmpdir)
        extracted_bundle_dir = os.path.join(tmpdir, "eval_bundle")
        shutil.move(extracted_bundle_dir, eval_bundle_dir)
    print0(f"Placed eval_bundle directory at {eval_bundle_dir}")

def evaluate_model(model, tokenizer, device, max_per_task=-1):
    """
    在 CORE 基准上评估基础模型。max_per_task：将每个任务的数据裁剪到这么多样本用于测试（-1 表示禁用此裁剪）
    """
    # 加载配置和任务元数据
    base_dir = get_base_dir()
    eval_bundle_dir = os.path.join(base_dir, "eval_bundle")
    if not os.path.exists(eval_bundle_dir):
        download_file_with_lock(EVAL_BUNDLE_URL, "eval_bundle.zip", postprocess_fn=place_eval_bundle)
    config_path = os.path.join(eval_bundle_dir, "core.yaml")
    data_base_path = os.path.join(eval_bundle_dir, "eval_data")
    eval_meta_data = os.path.join(eval_bundle_dir, "eval_meta_data.csv")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    tasks = config['icl_tasks']

    # 从评估元数据中加载随机基线值
    random_baselines = {}
    with open(eval_meta_data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            task_name = row['Eval Task']
            random_baseline = row['Random baseline']
            random_baselines[task_name] = float(random_baseline)

    # 评估每个任务
    results = {}
    centered_results = {}
    for task in tasks:
        start_time = time.time()
        label = task['label']
        task_meta = {
            'task_type': task['icl_task_type'],
            'dataset_uri': task['dataset_uri'],
            'num_fewshot': task['num_fewshot'][0],
            'continuation_delimiter': task.get('continuation_delimiter', ' ')
        }
        print0(f"Evaluating: {label} ({task_meta['num_fewshot']}-shot, type: {task_meta['task_type']})... ", end='')

        # 加载当前任务所需的数据
        data_path = os.path.join(data_base_path, task_meta['dataset_uri'])
        with open(data_path, 'r', encoding='utf-8') as f:
            data = [json.loads(line.strip()) for line in f]

        # 打乱数据
        shuffle_rng = random.Random(1337)
        shuffle_rng.shuffle(data)
        if max_per_task > 0:
            data = data[:max_per_task]

        # 评估任务
        accuracy = evaluate_task(model, tokenizer, data, device, task_meta)

        results[label] = accuracy
        random_baseline = random_baselines[label]
        centered_result = (accuracy - 0.01 * random_baseline) / (1.0 - 0.01 * random_baseline)
        centered_results[label] = centered_result
        end_time = time.time()
        print0(f"accuracy: {accuracy:.4f} | centered: {centered_result:.4f} | time: {end_time - start_time:.2f}s")

    core_metric = sum(centered_results.values()) / len(centered_results)
    out = {
        "results": results,
        "centered_results": centered_results,
        "core_metric": core_metric
    }
    return out


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--max-per-task', type=int, default=100, help='每个任务最多评估的样本数（-1 表示禁用）')
    parser.add_argument("--device_batch_size", type=int, default=8, help="每设备的批次大小")
    parser.add_argument("--split_tokens", type=int, default=20 * 524288, help="每个分片评估的 token 数量")
    parser.add_argument("--model_tag", type=str, default=None, help="检查点目录的模型标签")
    parser.add_argument("--model_step", type=int, default=None, help="要加载的模型步数")
    parser.add_argument("--device_type", type=str, default="", help="cuda|cpu（留空表示自动检测）")
    args = parser.parse_args()

    # 环境设置
    device_type = autodetect_device_type()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    autocast_ctx = torch.amp.autocast(device_type=device_type,
                                      dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()

    # 加载模型
    model, tokenizer, meta = load_model("base", device, phase="eval", model_tag=args.model_tag, step=args.model_step)
    sequence_len = meta["model_config"]["sequence_len"]
    token_bytes = get_token_bytes(device=device)
    model_name = f"base_model (step {meta['step']})"

    # （1）评估训练和验证集上的bpb
    tokens_per_step = args.device_batch_size * sequence_len * ddp_world_size
    assert args.split_tokens % tokens_per_step == 0, "split_tokens must be divisible by tokens_per_step"
    steps = args.split_tokens // tokens_per_step
    for split_name in ["train", "val"]:
        loader = tokenizing_distributed_data_loader(tokenizer, args.device_batch_size, sequence_len, split_name,
                                                    device=device)
        with autocast_ctx:
            bpb = evaluate_bpb(model, loader, steps, token_bytes)
        print0(f"Model: {model_name}, {split_name} bpb: {bpb:.6f}")


    # （2）评估模型
    with autocast_ctx:
        out = evaluate_model(model, tokenizer, device, max_per_task=args.max_per_task)
        print0(f"CORE metric: {out['core_metric']:.4f}")

    # （3）模型推理
    if ddp_rank == 0:
        prompts = [
            "The capital of France is",
            "The chemical symbol of gold is",
            "If yesterday was Friday, then tomorrow will be",
            "The opposite of hot is",
            "The planets of the solar system are:",
            "My favorite color is",
            "If 5*x + 3 = 13, then x is",
        ]
        engine = Engine(model, tokenizer)
        for prompt in prompts:
            tokens = tokenizer(prompt, prepend="<|bos|>")
            with autocast_ctx:
                sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
            sample_str = tokenizer.decode(sample[0])
            print0(sample_str)

    compute_cleanup()
