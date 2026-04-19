from collections import deque

import torch
import pyarrow.parquet as pq

from src.common import get_dist_info
from src.dataset import list_parquet_files

def tokenizing_distributed_data_loader_with_state(tokenizer, B, T, split, tokenizer_threads=4, tokenizer_batch_size=128, device="cuda", resume_state_dict=None):
    """
    从 parquet 文件中流式读取预训练文本，进行分词，并生成训练批次。通过传入resume_state_dict支持近似恢复训练
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"

    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()  # 获取分布式信息
    def document_batches():
        """ 分布式并支持近似恢复的 文档迭代器 """
        parquet_paths = list_parquet_files()  # 数据切片文件路径，列表形式
        assert len(parquet_paths) != 0, "No dataset parquet files found, did you run dataset.py?"
        parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
        resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
        resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
        first_pass = True
        while True:  # 无限迭代，终止部分由训练代码提供
            pq_idx = resume_pq_idx if first_pass else 0
            while pq_idx < len(parquet_paths):
                filepath = parquet_paths[pq_idx]
                pf = pq.ParquetFile(filepath)
                if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                    base_idx = resume_rg_idx // ddp_world_size # in units of ddp_world_size
                    base_idx += 1 # advance by 1 so that we definitely don't repeat data after resuming
                    rg_idx = base_idx * ddp_world_size + ddp_rank
                    if rg_idx >= pf.num_row_groups:
                        pq_idx += 1
                        continue
                    resume_rg_idx = None  # 只恢复一次，后续的while会从rg_idx开始将当前pq文件中属于该rank部分的行组读完
                else:
                    rg_idx = ddp_rank
                while rg_idx < pf.num_row_groups:
                    rg = pf.read_row_group(rg_idx)
                    batch = rg.column('text').to_pylist()  # 每个行组（完整batch）都有多个文档，比如1024个
                    for i in range(0, len(batch), tokenizer_batch_size):  # tokenizer可能需要更小的batch
                        yield batch[i:i+tokenizer_batch_size], (pq_idx, rg_idx)
                    rg_idx += ddp_world_size
                pq_idx += 1
            first_pass = False
    batches = document_batches()

    # 现在开始制作训练batch
    needed_tokens = B * T + 1  # +1 是因为标签需要
    bos_token = tokenizer.get_bos_token_id()
    token_buffer = deque()  # 使用队列管理token，先进先出
    while True:
        # 累积token_buffer中的token总数直到超过单个批次数据所需的token总数needed_tokens
        while len(token_buffer) < needed_tokens:
            doc_batch, (pq_idx, rg_idx) = next(batches)
            token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
            for tokens in token_lists:
                token_buffer.extend(tokens)
        # 将所需token从队列中移出
        tokens = [token_buffer.popleft() for _ in range(needed_tokens)]
        use_cuda_optimizations = device == "cuda"
        # pin_memory=True表示 锁定内存页（Page-Locked Memory），这样在向GPU拷贝数据时，GPU可以直接通过 DMA（直接内存访问）读取。
        # 如不这样做scratch可能以分页内存的形式进行储存，在执行DMA传输将数据拷贝到GPU之前
        # 还需要将数据复制到一个临时的、GPU可访问的“固定内存”区域。这会引入一次额外的内存复制和延迟。
        scratch = torch.tensor(tokens, dtype=torch.long, pin_memory=use_cuda_optimizations) # 在PyTorch中long=int64
        # 创建样本和标签
        inputs_cpu = scratch[:-1]
        targets_cpu = scratch[1:]
        # non_blocking=True表示异步数据传输。
        # 此时CPU执行.to("cuda")后会立即返回继续执行下一行代码（例如准备下一批数据、计算其他任务），而数据在后台通过DMA上传。
        # 若non_blocking=False，当执行.to("cuda") 时，CPU线程会阻塞，直到数据完全拷贝到GPU显存后才继续执行后续Python代码。
        inputs = inputs_cpu.view(B, T).to(device=device, non_blocking=use_cuda_optimizations)
        targets = targets_cpu.view(B, T).to(device=device, non_blocking=use_cuda_optimizations)
        state_dict = {"pq_idx": pq_idx, "rg_idx": rg_idx}  # 用于近似恢复
        yield inputs, targets, state_dict

def tokenizing_distributed_data_loader(*args, **kwargs):
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state(*args, **kwargs):
        yield inputs, targets
