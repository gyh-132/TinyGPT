""" 数据下载文件"""

import os
import time
import requests
import argparse
import pyarrow.parquet as pq
from multiprocessing import Pool

from src.common import get_base_dir

# DATA_URL = "https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/main"
DATA_URL = "https://hf-mirror.com/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/main"  # 国内镜像
MAX_SHARD = 1822  # 最后一个数据切片 shard_01822.parquet
index_to_filename = lambda index: f"shard_{index:05d}.parquet"  # index到数据切片文件名的映射
base_dir = get_base_dir()
DATA_DIR = os.path.join(base_dir, "base_data")
os.makedirs(DATA_DIR, exist_ok=True)  # 检测并创建路径


def list_parquet_files(data_dir=None):
    """ 扫描指定目录（默认 DATA_DIR），以Python列表形式返回所有完整的 Parquet文件路径（不包括临时文件 .tmp）。 """
    data_dir = DATA_DIR if data_dir is None else data_dir
    parquet_files = sorted([
        f for f in os.listdir(data_dir)
        if f.endswith('.parquet') and not f.endswith('.tmp')
    ])
    parquet_paths = [os.path.join(data_dir, f) for f in parquet_files]
    return parquet_paths


def parquets_iter_batched(split, start=0, step=1):
    """
    按行组（row group）批次迭代数据集，每次返回一个行组中所有文本的列表。
    - "train"或"val"决定使用哪些 Parquet 文件（最后一个文件为验证集）。
    - start是起始行组索引（默认为 0），用于数据并行（DDP）中不同进程从不同行组开始。
    - step是步长（默认为 1），用于 DDP 中每个进程跳过 world_size-1 个行组。
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    parquet_paths = list_parquet_files()
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
    for filepath in parquet_paths:
        pf = pq.ParquetFile(filepath)
        for rg_idx in range(start, pf.num_row_groups, step):
            rg = pf.read_row_group(rg_idx)
            texts = rg.column('text').to_pylist()
            yield texts


def download_single_file(index):
    """ 接受一个整数index，下载对应的数据切片文件，带有重试机制"""

    # 创建本地数据路径，若存在则跳过
    filename = index_to_filename(index)
    filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(filepath):
        print(f"Skipping {filepath} (already exists)")
        return True

    # 下载对应数据切片文件
    url = f"{DATA_URL}/{filename}"  # 拼接待下载数据切片的远程URL
    print(f"Downloading {filename}...")
    max_attempts = 5  # 最多重试5次
    for attempt in range(1, max_attempts + 1):
        # 尝试下载
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            temp_path = filepath + f".tmp"  # 先写入临时文件
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                    if chunk:
                        f.write(chunk)
            os.rename(temp_path, filepath)  # 数据下载完毕再将临时文件重命名为正式文件名
            print(f"Successfully downloaded {filename}")
            return True

        # 若尝试下载失败，打印失败信息并以指数形式延迟重试
        except (requests.RequestException, IOError) as e:
            print(f"Attempt {attempt}/{max_attempts} failed for {filename}: {e}")
            # 清除可能残留的临时和正式文件
            for path in [filepath + f".tmp", filepath]:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except:  # 忽略删除过程中的任何异常
                        pass
            # 指数退避等待
            if attempt < max_attempts:
                wait_time = 2 ** attempt
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print(f"Failed to download {filename} after {max_attempts} attempts")
                return False

    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下载 FineWeb-Edu 100BT 数据集")
    parser.add_argument("-n", "--num-files", type=int, default=-1, help="下载数据切片文件的总数，-1代表全部")
    parser.add_argument("-w", "--num-workers", type=int, default=4, help="处理下载任务的cpu进程")
    args = parser.parse_args()

    num = MAX_SHARD + 1 if args.num_files == -1 else min(args.num_files, MAX_SHARD + 1)
    ids_to_download = list(range(num))
    print(f"Downloading {len(ids_to_download)} shards using {args.num_workers} workers...")
    print(f"Target directory: {DATA_DIR}")
    print()
    with Pool(processes=args.num_workers) as pool:
        results = pool.map(download_single_file, ids_to_download)

    # 报告下载结果
    successful = sum(1 for success in results if success)
    print(f"Done! Downloaded: {successful}/{len(ids_to_download)} shards to {DATA_DIR}")
