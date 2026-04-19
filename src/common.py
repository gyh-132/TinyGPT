import os
import torch
import torch.distributed as dist
import urllib.request
from filelock import FileLock


def get_base_dir():
    if os.environ.get("BASE_DIR"):
        project_dir = os.environ.get("BASE_DIR")
    else:
        home_dir = os.path.expanduser("~")
        cache_dir = os.path.join(home_dir, ".cache")
        project_dir = os.path.join(cache_dir, "TinyGPT")
    os.makedirs(project_dir, exist_ok=True)
    return project_dir


def get_dist_info():
    if all(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):  # 若三个环境变量都存在，True，否则False
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        return True, ddp_rank, ddp_local_rank, ddp_world_size
    else:
        return False, 0, 0, 1


def print0(s="",**kwargs):
    ddp_rank = int(os.environ.get('RANK', 0))
    if ddp_rank == 0:
        print(s, **kwargs)


def autodetect_device_type():
    """ 检测可用设备 """
    if torch.cuda.is_available():
        device_type = "cuda"
    else:
        device_type = "cpu"
    print0(f"Autodetected device type: {device_type}")
    return device_type

def compute_init(device_type="cuda"): # cuda|cpu
    """ 训练环境初始化 """

    assert device_type in ["cuda", "cpu"], "Invalid device type atm"
    if device_type == "cuda":
        assert torch.cuda.is_available(), "Your PyTorch installation is not configured for CUDA but device_type is 'cuda'"

    # 此处设置全局种子，但绝大部分代码显式传递 rng 对象。
    # 全局随机状态仅可能影响 nn.Module 的权重初始化。
    torch.manual_seed(42)
    if device_type == "cuda":
        torch.cuda.manual_seed(42)
    if device_type == "cuda":
        torch.backends.cuda.matmul.fp32_precision = "tf32"  # 将 CUDA 矩阵乘法的内部计算精度设置为 TF32

    # 分布式设置
    is_ddp_requested, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    if is_ddp_requested and device_type == "cuda":
        device = torch.device("cuda", ddp_local_rank)
        torch.cuda.set_device(device)  # 设置当前进程默认使用的 CUDA 设备（GPU）
        dist.init_process_group(backend="nccl", device_id=device)  # 建立所有GPU进程之间的通信连接，并指定NCCL作为通信后端。
        dist.barrier()
    else:
        device = torch.device(device_type)  # cpu

    if ddp_rank == 0:
        print(f"Distributed world size: {ddp_world_size}")

    return is_ddp_requested, ddp_rank, ddp_local_rank, ddp_world_size, device

def compute_cleanup():
    """ 脚本退出前使用，目的是安全销毁分布式训练进程组，并释放相关资源 """
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def download_file_with_lock(url, filename, postprocess_fn=None):
    """
    将文件从 URL 下载到基础目录中的本地路径。使用锁文件防止多个 rank 之间并发下载。
    """
    base_dir = get_base_dir()
    file_path = os.path.join(base_dir, filename)
    lock_path = file_path + ".lock"

    if os.path.exists(file_path):
        return file_path

    with FileLock(lock_path):
        # 只有单个 rank 可以获取此锁
        # 所有其他 rank 会一直阻塞，直到锁被释放

        # 获取锁后重新检查
        if os.path.exists(file_path):
            return file_path

        # 以字节形式下载
        print(f"Downloading {url}...")
        with urllib.request.urlopen(url) as response:
            content = response.read() # bytes

        # 写入指定路径
        with open(file_path, 'wb') as f:
            f.write(content)
        print(f"Downloaded to {file_path}")

        # 如果提供了后处理函数，则运行它
        if postprocess_fn is not None:
            postprocess_fn(file_path)

    return file_path
