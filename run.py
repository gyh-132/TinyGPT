#!/usr/bin/env python3
"""
训练脚本

用法：python run.py
期望位置：项目根目录
功能:
- 环境设置
- 使用 uv 创建虚拟环境并安装依赖
- 下载预训练数据集分片
- 训练分词器
- 预训练（基座模型）、中期训练、SFT、RL
- 启动服务器

"""

import os
import subprocess
import sys
from pathlib import Path

# -----------------------------------------------------------------------------
# 环境设置
# -----------------------------------------------------------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
BASE_DIR = os.path.expanduser("~/.cache/TinyGPT")
os.environ["BASE_DIR"] = BASE_DIR
Path(BASE_DIR).mkdir(parents=True, exist_ok=True)
NPROC_PER_NODE = 1  # 要使用的 GPU 数量（根据具体硬件进行调整）

# -----------------------------------------------------------------------------
# 工具函数
# -----------------------------------------------------------------------------

def run_cmd(cmd, cwd=None, env=None, check=True, capture=False):
    """运行一条 shell 命令，并实时打印输出。"""
    print(f"\n>>> Running: {cmd}")
    if capture:
        result = subprocess.run(cmd, shell=True, cwd=cwd, env=env,
                                text=True, capture_output=True)
        if check and result.returncode != 0:
            print(f"Command failed with exit code {result.returncode}")
            print(f"STDERR: {result.stderr}")
            sys.exit(result.returncode)
        return result
    else:
        process = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env,
                                   stdout=sys.stdout, stderr=sys.stderr)
        returncode = process.wait()
        if check and returncode != 0:
            sys.exit(returncode)
        return None

def run_python_module(module, args="", use_torchrun=False, nproc=None, env=None):
    """使用虚拟环境的解释器运行一个 Python 模块。"""
    if use_torchrun:
        torchrun_path = VENV_BIN / "torchrun"
        cmd = f"{torchrun_path} --standalone --nproc_per_node={nproc or NPROC_PER_NODE} -m {module} {args}"
    else:
        python_path = VENV_PYTHON
        cmd = f"{python_path} -m {module} {args}"
    run_cmd(cmd, env=env)

# -----------------------------------------------------------------------------
# （1） 使用 uv 设置虚拟环境
# -----------------------------------------------------------------------------

# 如果 uv 尚未安装，则进行安装
try:
    subprocess.run("uv --version", shell=True, check=True, capture_output=True)
    print("uv already installed.")
except subprocess.CalledProcessError:
    print("Installing uv...")
    if sys.platform == "win32":
        # Windows 安装命令
        run_cmd(r'powershell -c "irm https://astral.sh/uv/install.ps1 | iex"')
    else:  # Linux
        run_cmd("curl -LsSf https://astral.sh/uv/install.sh | sh")

# 添加uv路径
uv_bin_dir = Path.home() / ".local" / "bin"
if uv_bin_dir.exists():
    os.environ["PATH"] = str(uv_bin_dir) + os.pathsep + os.environ.get("PATH", "")

# 如果虚拟环境不存在，则创建它
venv_dir = Path(".venv")
if not venv_dir.exists():
    run_cmd("uv venv")

# 安装依赖
run_cmd("uv sync")

# 获取虚拟环境二进制文件的路径
if sys.platform == "win32":
    VENV_PYTHON = venv_dir / "Scripts" / "python.exe"
    VENV_BIN = venv_dir / "Scripts"
else:
    VENV_PYTHON = venv_dir / "bin" / "python"
    VENV_BIN = venv_dir / "bin"
if not VENV_PYTHON.exists():
    print("ERROR: Virtual environment Python not found at", VENV_PYTHON)
    sys.exit(1)

# -----------------------------------------------------------------------------
# （2） 下载初始数据集分片，训练tokenizer，并等待后台下载更多分片
# -----------------------------------------------------------------------------
print("\n--- Downloading first 8 dataset shards ---")
run_python_module("src.dataset", "-n 8")

print("\n--- Starting background download of remaining shards ---")
# 启动后台进程以下载数据集
bg_proc = subprocess.Popen(
    f"{VENV_PYTHON} -m src.dataset -n 120",
    shell=True,
    stdout=sys.stdout,
    stderr=sys.stderr,
    env=os.environ.copy()
)
print("\n--- Training tokenizer ---")
run_python_module("src.tokenizer", "--max_chars=2000000000 --vocab_size=65536")

print("\n--- Waiting for background dataset download to complete ---")
bg_proc.wait()
if bg_proc.returncode != 0:
    print(f"Dataset download failed with exit code {bg_proc.returncode}")
    sys.exit(bg_proc.returncode)

# -----------------------------------------------------------------------------
# （3） 训练模型，包括预训练（base）、中期训练（mid）、SFT微调（sft）和对齐（rl）
# -----------------------------------------------------------------------------
print("\n--- Pretraining model ---")
run_python_module("scripts.base_train",
                  f"--depth=32 --aspect_ratio=32 --target_param_data_ratio=8")
print("\n--- Evaluating base model on CORE tasks ---")
run_python_module("scripts.base_eval")

print("\n--- Running mid training ---")
run_python_module("scripts.mid_train")
print("\n--- Evaluating mid training model ---")
run_python_module("scripts.chat_eval", "-i mid --max-problems=100")

print("\n--- Running SFT ---")
run_python_module("scripts.sft_train")
print("\n--- Evaluating SFT model ---")
run_python_module("scripts.chat_eval", "-i sft --max-problems=100")

print("\n--- Running Reinforcement Learning ---")
run_python_module("scripts.rl_train")
print("\n--- Evaluating RL model ---")
run_python_module("scripts.chat_eval", "-i rl --max-problems=100")


print("\n=== Run completed successfully ===")
