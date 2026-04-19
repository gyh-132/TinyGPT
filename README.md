# TinyGPT

本项目仿照 [NanoChat](https://github.com/karpathy/nanochat) 构建，是一个用于个人学习的全栈 LLM 训练项目。
旨在通过实践深入理解从数据准备、预训练、监督微调（SFT）到人类反馈强化学习（RL）对齐的完整 LLM 训练流程。

## 主要特性
*   **全流程覆盖**：实现了从分词器训练、预训练、中期训练、SFT 到 RL 对齐的全流程。
*   **模块化设计**：代码结构清晰，各组件（如模型、数据加载、评估）解耦，易于修改和实验。
*   **自定义优化器**：集成了 `AdaQHN` 优化器，一种自适应Nesterov动量算法，源自个人项目[AdaQHN](https://github.com/gyh-132/AdaQHN)。
*   **公平评估指标**：采用 Bits Per Byte (BPB) 作为评估指标，其优势在于与词表大小无关，能更公平地比较模型性能。

## 快速开始

### 环境要求
*   Python >= 3.11
*   PyTorch >= 2.4 (建议使用 CUDA 版本)
*   一个拥有至少 32 GB 显存的 GPU

### 一键运行
在项目根目录运行 run.py：
```bash
Python run.py
```
该脚本会：
- 根据系统下载uv并配置虚拟环境
- 下载预训练数据集并训练分词器tokenizer
- 训练模型，包括预训练（base）、中期训练（mid）、SFT微调（sft）和对齐（rl）

## 项目结构

├── scripts/  # 训练与评估脚本

│ ├── base_train.py  #  预训练

│ ├── base_eval.py  # 预训练模型评估

│ ├── mid_train.py  #  中期训练

│ ├── sft_train.py  #  监督微调SFT

│ ├── rl_train.py  #  RL微调

│ └── chat_eval.py  #  模型评估

├── src/

│ ├── AdaQHN.py  # 单节点和分布式优化器

│ ├── checkpoint_manager.py  # 模型的保存与加载

│ ├── core_eval.py  # 评估模型的CORE指标

│ ├── dataloader.py  # 预训练的批次数据加载器

│ ├── dataset.py  # 预训练数据集下载与处理

│ ├── engine.py  # 模型推理引擎

│ ├── execution.py  # 直接来自NanoChat，用于模型工具调用

│ ├── loss_eval.py  # 计算bpb—与词表大小无关的损失

│ ├── model.py  # Transformer模型架构

│ └── tokenizer.py # 分词器的训练与加载

├── tasks/  # 直接来自NanoChat，中期训练、SFT和RL的相关数据集下载与处理

├── pyproject.toml # 项目依赖（使用 uv 管理）

├── uv.lock # 依赖锁定文件

└── run.py # 一键运行脚本（环境配置 + 数据准备 + 训练）

## 🙏 致谢

*   本项目整体架构和部分代码源自Andrej karpathy的项目 [NanoChat](https://github.com/karpathy/nanochat)，特此感谢。
*   感谢开源社区提供的宝贵资源与灵感。

## 其它

- 未完事项：训练轨迹可视化与chat网页部署
- 联系方式(邮箱)：gyhgyh132@outlook.com