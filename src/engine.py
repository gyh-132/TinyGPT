"""
用于模型推理的引擎
"""

import torch
import torch.nn.functional as F
import signal
import warnings
from contextlib import contextmanager
from collections import deque
from src.common import compute_init, autodetect_device_type
from src.checkpoint_manager import load_model
from contextlib import nullcontext

# -----------------------------------------------------------------------------
# 模型可调用的Python工具
@contextmanager
def timeout(duration, formula):
    def timeout_handler(signum, frame):
        raise Exception(f"'{formula}': timed out after {duration} seconds")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(duration)
    yield
    signal.alarm(0)

def eval_with_timeout(formula, max_time=3):
    try:
        with timeout(max_time, formula):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return eval(formula, {"__builtins__": {}}, {})
    except Exception as e:
        signal.alarm(0)
        return None

def use_calculator(expr):
    """
    安全地计算一个 Python 表达式。支持数学表达式以及诸如 .count() 之类的字符串操作。
    """
    # 去除逗号
    expr = expr.replace(",", "")

    # 检查是否为纯数学表达式
    if all([x in "0123456789*+-/.() " for x in expr]):
        if "**" in expr:  # 禁止幂运算符
            return None
        return eval_with_timeout(expr)

    # 检查是否为支持的字符串操作。允许：字符串（单引号/双引号）、.count()、字母、数字、空格、括号
    allowed_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ "
    if not all([x in allowed_chars for x in expr]):
        return None

    # 禁止危险模式
    dangerous_patterns = ['__', 'import', 'exec', 'eval', 'compile', 'open', 'file',
                         'input', 'raw_input', 'globals', 'locals', 'vars', 'dir',
                         'getattr', 'setattr', 'delattr', 'hasattr']
    expr_lower = expr.lower()
    if any(pattern in expr_lower for pattern in dangerous_patterns):
        return None

    # 目前只允许使用 .count() 方法
    if '.count(' not in expr:
        return None

    # 使用超时机制进行评估
    return eval_with_timeout(expr)

# -----------------------------------------------------------------------------
class KVCache:

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype=torch.bfloat16):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # (n_layers, B, H, T, D)
        self.k_cache = torch.zeros(num_layers, batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
        self.v_cache = torch.zeros(num_layers, batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)

    def reset(self):
        """ 清空kv_cache """
        self.cache_seqlens.zero_()

    def get_pos(self):
        """ 获取当前位置（假定批次中所有元素均位于同一位置） """
        return self.cache_seqlens[0].item()

    def get_layer_cache(self, layer_idx):
        """ 返回指定层的k_cache和v_cache """
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens):
        """ 更新位置 """
        self.cache_seqlens += num_tokens

    def prefill(self, other):
        """ 将另一个缓存中的 KV 缓存复制到此缓存中。用于在执行 batch=1 的预填充后，想要并行生成多个样本的情况。 """
        assert self.get_pos() == 0, "Cannot prefill a non-empty KV cache"
        assert self.n_layers == other.n_layers and self.n_heads == other.n_heads and self.head_dim == other.head_dim
        assert self.max_seq_len >= other.max_seq_len
        other_pos = other.get_pos()
        self.k_cache[:, :, :, :other_pos, :] = other.k_cache[:, :, :, :other_pos, :]  # 广播到batch维度
        self.v_cache[:, :, :, :other_pos, :] = other.v_cache[:, :, :, :other_pos, :]
        self.cache_seqlens.fill_(other_pos)

# -----------------------------------------------------------------------------
@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """ 从给定的形状为 (B, vocab_size) 的 logits 中采样一个下一个 token。返回形状为 (B, 1) 的结果 """
    assert temperature >= 0.0, "temperature must be non-negative"
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k, dim=-1)
        vals = vals / temperature
        probs = F.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        return idx.gather(1, choice)
    else:
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=rng)

# -----------------------------------------------------------------------------

class RowState:
    # 推理过程中每行的状态跟踪
    def __init__(self, current_tokens=None):
        self.current_tokens = current_tokens or []  # 当前行的 token 序列
        self.forced_tokens = deque()  # 强制注入的 token 队列，工具输出token
        self.in_python_block = False  # 是否在 python 代码块内部
        self.python_expr_tokens = []  # 当前 python 表达式的 token
        self.completed = False  # 该行是否已完成生成

class Engine:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer # needed for tool use

    @torch.inference_mode()
    def generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42):
        """ 与 model 的 generate 相同，但会先执行单次预填充，然后克隆 KV 缓存"""
        assert isinstance(tokens, list) and isinstance(tokens[0], int), "expecting list of ints"
        device = self.model.get_device()
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)

        # 获取特殊token的id
        get_special = lambda s: self.tokenizer.encode_special(s)
        python_start = get_special("<|python_start|>")
        python_end = get_special("<|python_end|>")
        output_start = get_special("<|output_start|>")
        output_end = get_special("<|output_end|>")
        assistant_end = get_special("<|assistant_end|>")  # 助手推理结束标签
        bos = self.tokenizer.get_bos_token_id()  # 也是推理结束标签

        # （1） 对提示词 token 执行一次 batch=1 的预填充
        m = self.model.config
        kv_model_kwargs = {"num_heads": m.n_kv_head, "head_dim": m.n_embd // m.n_head, "num_layers": m.n_layer}
        kv_cache_prefill = KVCache(
            batch_size=1,
            seq_len=len(tokens),
            device=device,
            **kv_model_kwargs,
        )
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        logits = self.model.forward(ids, kv_cache=kv_cache_prefill)
        logits = logits[:, -1, :].expand(num_samples, -1)  # (num_samples, vocab_size)

        # （2） 复制预填充kv_cache到每一行
        kv_length_hint = (len(tokens) + max_tokens) if max_tokens is not None else self.model.config.sequence_len
        kv_cache_decode = KVCache(
            batch_size=num_samples,
            seq_len=kv_length_hint,
            device=device,
            **kv_model_kwargs,
        )
        kv_cache_decode.prefill(kv_cache_prefill)
        del kv_cache_prefill  # 释放预填充kv_cache的内存

        # （3） 初始化每行的状态
        row_states = [RowState(tokens.copy()) for _ in range(num_samples)]

        # （4） 推理过程
        num_generated = 0
        while True:
            # 停止条件：达到最大token
            if max_tokens is not None and num_generated >= max_tokens:
                break
            # 停止条件：所有行都完成
            if all(state.completed for state in row_states):
                break

            # 每行采样下一个token
            next_ids = sample_next_token(logits, rng, temperature, top_k)  # (B, 1)
            sampled_tokens = next_ids[:, 0].tolist()

            # 逐行处理：选择下一个token，更新状态，可选进行工具调用
            token_column = []  # 储存每行中下一个 token 的 id
            token_masks = []  # 储存每行中下一个token相应的掩码
            for i, state in enumerate(row_states):
                # 选择当前行的下一个token
                is_forced = len(state.forced_tokens) > 0  # 检查deque中是否有等待强制注入的token
                token_masks.append(0 if is_forced else 1)  # 对应掩码，强制token为0，采样得来为1
                next_token = state.forced_tokens.popleft() if is_forced else sampled_tokens[i]
                token_column.append(next_token)
                # 更新当前行的完整token列表
                state.current_tokens.append(next_token)
                # 如果下一个token是 <|assistant_end|> 或 <|bos|>, 标注该行推理完成
                if next_token == assistant_end or next_token == bos:
                    state.completed = True
                # 处理工具逻辑
                if next_token == python_start:
                    state.in_python_block = True
                    state.python_expr_tokens = []
                elif next_token == python_end and state.in_python_block:
                    state.in_python_block = False
                    if state.python_expr_tokens:
                        expr = self.tokenizer.decode(state.python_expr_tokens)
                        result = use_calculator(expr)
                        if result is not None:
                            result_tokens = self.tokenizer.encode(str(result))
                            state.forced_tokens.append(output_start)
                            state.forced_tokens.extend(result_tokens)
                            state.forced_tokens.append(output_end)
                    state.python_expr_tokens = []
                elif state.in_python_block:
                    state.python_expr_tokens.append(next_token)

            yield token_column, token_masks
            num_generated += 1

            # 为下一次迭代做准备
            ids = torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.model.forward(ids, kv_cache=kv_cache_decode)[:, -1, :]  # (B, vocab_size)

    def generate_batch(self, tokens, num_samples=1, **kwargs):
        """
        非流式生成
        """
        assistant_end = self.tokenizer.encode_special("<|assistant_end|>")
        bos = self.tokenizer.get_bos_token_id()
        results = [tokens.copy() for _ in range(num_samples)]
        masks = [[0] * len(tokens) for _ in range(num_samples)]
        completed = [False] * num_samples
        for token_column, token_masks in self.generate(tokens, num_samples, **kwargs):
            for i, (token, mask) in enumerate(zip(token_column, token_masks)):
                if not completed[i]:
                    if token == assistant_end or token == bos:
                        completed[i] = True
                    else:
                        results[i].append(token)
                        masks[i].append(mask)
            if all(completed):
                break
        return results, masks


if __name__ == "__main__":
    """ 快速测试 """
    import time
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init()
    device_type = autodetect_device_type()
    autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()

    # 加载模型和tokenizer
    model, tokenizer, meta = load_model("base", device, phase="eval")
    bos_token_id = tokenizer.get_bos_token_id()
    # 模型自带的简单推理函数与此处Engine的生成函数 共用的超参数，设置贪婪采样来测试
    kwargs = dict(max_tokens=64, temperature=0.0)
    # 提示词
    prompt_tokens = tokenizer.encode("The chemical formula of water is", prepend=bos_token_id)
    # 使用 model.generate() 生成回答
    generated_tokens = []
    torch.cuda.synchronize()
    t0 = time.time()
    stream = model.generate(prompt_tokens, **kwargs)
    with autocast_ctx:
        for token in stream:
            generated_tokens.append(token)
            chunk = tokenizer.decode([token])
            print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Reference time: {t1 - t0:.2f}s")
    reference_ids = generated_tokens
    # 使用Engine在相同提示下生成回答
    generated_tokens = []
    engine = Engine(model, tokenizer)
    stream = engine.generate(prompt_tokens, num_samples=1, **kwargs)
    torch.cuda.synchronize()
    t0 = time.time()
    with autocast_ctx:
        for token_column, token_masks in stream:
            token = token_column[0]  # 仅要第一组回答
            generated_tokens.append(token)
            chunk = tokenizer.decode([token])
            print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Engine time: {t1 - t0:.2f}s")
    # 对比两个回答，在贪婪采样下需要相同
    for i in range(len(reference_ids)):
        if reference_ids[i] != generated_tokens[i]:
            print(f"Mismatch at {i}: {reference_ids[i]} != {generated_tokens[i]}")
            break
    print(f"Match: {reference_ids == generated_tokens}")
