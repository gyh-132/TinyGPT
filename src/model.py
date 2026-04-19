"""
GPT模型，仿照nanochat
- 旋转位置编码
- QK 归一化，使用RMSNorm
- token 嵌入层与 lm_head 层不共享权重
- token 嵌入后添加归一化层
- RMSNorm 中不含可学习参数
- 线性层中无偏置项
- 支持GQA
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

from src.common import print0

@dataclass
class GPTConfig:
    sequence_len: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6  # 查询头个数
    n_kv_head: int = 6  # 键值对的头个数
    n_embd: int = 768


def norm(x):
    """ 均方根归一化 """
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary_emb(x, cos, sin):
    """ 与原版rope旋转位置编码有点区别，但理论完备且实现简洁 """
    assert x.ndim == 4  # (B, head, T, dim)
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0

        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

    def forward(self, x, cos_sin, kv_cache):
        B, T, C = x.size()

        # 映射得到q k v
        q = self.c_q(x).view(B, self.n_head, T, self.head_dim)
        k = self.c_k(x).view(B, self.n_kv_head, T, self.head_dim)
        v = self.c_v(x).view(B, self.n_kv_head, T, self.head_dim)

        # 应用旋转位置编码到q和k
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)  # QK norm

        if kv_cache is not None:  # 推理模式 + KV 缓存

            pos = kv_cache.get_pos()
            curr_len = pos + T
            kv_cache.k_cache[self.layer_idx, :, :, pos:curr_len, :] = k
            kv_cache.v_cache[self.layer_idx, :, :, pos:curr_len, :] = v

            k = kv_cache.k_cache[self.layer_idx, :, :, :curr_len, :]  # (B, kv_head, T_curr, head_dim)
            v = kv_cache.v_cache[self.layer_idx, :, :, :curr_len, :]

            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)

        if self.n_head != self.n_kv_head:  # 启用GQA
            repeat_factor = self.n_head // self.n_kv_head
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        # 使用PyTorch的SDPA计算注意力
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.contiguous().view(B, T, -1)  # 转回 (B, T, n_head * head_dim) 格式

        # 输出投影
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.leaky_relu(x, negative_slope=0.1)  # LeakyReLU激活函数
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, cos_sin, kv_cache):
        x = x + self.attn(norm(x), cos_sin, kv_cache)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        """
        此处初始化为假，真正的初始化在init_weights方法中完成
        """
        super().__init__()
        self.config = config
        # 优化手段，为效率（DDP、Tensor Cores）对词表进行填充。在 forward() 函数中会对输出进行裁剪。
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        # 模型参数
        self.embedding = nn.Embedding(padded_vocab_size, config.n_embd)
        self.transformer = nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)])
        self.unembedding = nn.Linear(config.n_embd, padded_vocab_size, bias=False)
        # 逐层可学习的标量参数
        # resid_lambdas：缩放每一层的残差流（初始值为 1.0，表示无缩放效果）
        # x0_lambdas：在每一层将初始嵌入重新混合进来（初始值为 0.0，表示禁用此混合）
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        # 旋转位置编码rotary_seq占用的内存非常小。
        # 20*1024的token长度差不多可以容纳一篇20页左右的科技论文，个人测试够用了
        self.rotary_seq_len = config.sequence_len * 20
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False) # persistent=False 表示不被检查点储存
        self.register_buffer("sin", sin, persistent=False)

    def init_weights(self):
        """
        模型初始化方法

        wte (embedding):     normal, std=1.0
        lm_head:             normal, std=0.001
        for each block:
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_proj:      zeros
        """

        # embedding（输入层）和 unembedding（输出层）
        # embedding大方差是为了让不同 Token 的向量初始区分度更大，有助于模型早期建立词义空间。
        # unembedding小方差在训练初期会让输出的Logits非常接近0。结合Softmax，这会导致初始预测概率近似均匀分布。
        # 作用是能显著降低初始 CrossEntropy Loss（接近 log(vocab_size) 的理论最小值），防止训练初期因梯度爆炸而崩溃。
        torch.nn.init.normal_(self.embedding.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.unembedding.weight, mean=0.0, std=0.001)

        # Transformer blocks
        # 投影层0初始化的作用：Transformer层定义为 x = x + Layer(x)。
        # 如果Layer(x)内部的最后一个投影矩阵c_proj初始化为全0，那么初始阶段Layer(x) = 0。
        # 可以使模型在训练第0步的表现完全等价于只有Embedding层的浅层网络。
        # 信号可以直接通过残差连接无损地流向深层，避免深层网络训练初期的梯度消失/爆炸等问题。
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5  # 标准正态分布 N(0, std^2) 和均匀分布 U(-a, a) 方差相等的关系是：a^2 / 3 = std^2。
        for block in self.transformer:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)  # 投影层0初始化
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)  # 投影层0初始化

        # 标量参数
        with torch.no_grad():
            self.resid_lambdas.fill_(1.0)   # 表示普通残差连接权重
            self.x0_lambdas.fill_(0.0)      # 表示输入跳跃连接的权重

        # 旋转位置编码
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

        # embedding使用bf16优化，unembedding保留 FP32以维持Softmax精度。
        if self.embedding.weight.device.type == "cuda":
            self.embedding.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.embedding.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16()  # 转化为bf16
        cos, sin = cos[None, None, :, :], sin[None, None, :, :]  # 添加batch和head维度
        return cos, sin

    def get_device(self):
        return self.embedding.weight.device

    def estimate_flops(self):
        """
        返回模型每个 token 的估计平均FLOPs（前向 + 后向）。

        每个矩阵权重参数在前向中贡献 2 FLOPs（乘法 * 和累加 +），在后向中则是前向的 2 倍，即 2+4=6。
        12 * L * D * T 用于计算注意力中 key 与 query 的矩阵乘 FLOPs。
        """
        nparams = sum(p.numel() for p in self.parameters())
        nparams_exclude = self.embedding.weight.numel() + self.resid_lambdas.numel() + self.x0_lambdas.numel()
        L, D, T = self.config.n_layer, self.config.n_embd, self.config.sequence_len
        num_flops_per_token = 6 * (nparams - nparams_exclude) + 12 * L * D * T
        return num_flops_per_token

    def num_scaling_params(self):
        """
        返回模型的所有参数
        """
        nparams = sum(p.numel() for p in self.parameters())
        return nparams

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        B, T = idx.size()

        assert T <= self.cos.size(2), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(2)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == torch.bfloat16, "Rotary embeddings must be in bfloat16"
        # 如果使用kv cache, 对应的旋转位置编码需要偏移
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = cos_sin = self.cos[:, :, T0:T0+T, :], self.sin[:, :, T0:T0+T, :]

        # 前向过程
        x = self.embedding(idx)
        x = norm(x)
        x0 = x  # x0 residual
        for i, block in enumerate(self.transformer):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            x = block(x, cos_sin, kv_cache)
        x = norm(x)

        logits = self.unembedding(x) # (B, T, padded_vocab_size)
        logits = logits[..., :self.config.vocab_size]
        logits = logits.float() # 转变会fp32用于计算损失
        softcap = 15
        logits = softcap * torch.tanh(logits / softcap) # 平滑logits

        if targets is not None:
            # targets中元素为-1的位置不计算损失
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            return logits

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """ 简单的推理函数，用来测试 """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device)  # add batch dim
        for _ in range(max_tokens):
            logits = self.forward(ids)  # (B, T, vocab_size)
            logits = logits[:, -1, :]  # (B, vocab_size)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token
