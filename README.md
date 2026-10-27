# EEG Memory Selection

独立的 EEG 历史记忆研究仓库。当前代码包含可运行的 Sleep-EDF 下游监督基线，后续记忆实验仍在设计阶段。

## 当前状态

**已实现：** 随机初始化 NeurDuo-Small 的 Sleep-EDF recording-bridge fold 0 训练与完整验证入口；每轮完成验证后，以验证 Cohen κ 严格提高选 best，同分保留较早轮。配置固定为 seed 0、FP32/noAMP/noTF32、micro-sequence 1、梯度累积 8、20 轮及 3+17 epoch warmup/cosine。完整预处理数据与冻结索引须由用户通过外部路径提供。

**未确认：** 作者预训练权重尚未确认收到。本基线不加载任何预训练权重，是随机初始化下游监督训练，不代表论文预训练微调复现。模型结构来自官方仓库快照，权重文件未包含。

**计划中，尚无可运行实现或结果：** A–E 记忆条件对照：A FIFO 8；B FIFO 16；C 4＋4 无外部库；D 4＋4 外部库内容选择；E 同库分龄随机选择。历史库、内容打分、压缩策略及前端改动都只属于研究计划；当前仓库没有对应的伪配置或占位运行器。

## 安装与检查

建议 Python 3.10、PyTorch 2.4.1、NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.7.2；Small 主干中的 Mamba CUDA 扩展须按官方安装说明另行准备。CPU 检查不要求 Mamba CUDA 扩展：

    python -m pip install -e '.[test]'
    python -m pytest -q
    python experiments/sleepedf_random_small/launch.py --help

以上是轻量工程检查，不等于科学复现通过。完整训练只在 WSL + 可用 NVIDIA GPU 的独立环境运行；本次整理没有启动训练或 GPU。

## 数据与运行

原始 Sleep-EDF 数据、处理缓存、冻结窗口索引及折名单不随仓库分发。使用者须先取得数据授权并按来源项目的说明准备数据；不同数据来源或预处理版本不能冒充同一输入。

在外部数据目录创建 memory_data.json，结构见 configs/memory_data.example.json。该目录还须包含索引文件、fold references 和符合 ND-028 sidecar 约定的缓存；数据/缓存绝不写进仓库。先查看 .env.example 的路径写法（它不会被启动器自动加载）；启动时用命令参数填写外部数据和本仓库 runs/ 下的新输出目录，然后运行：

    python experiments/sleepedf_random_small/launch.py --data-root /mnt/d/eeg-data/sleepedf --run-dir /mnt/d/EEG/code/eeg_memory_selection/runs/sleepedf_random_small/fold0

启动器会拒绝已存在的输出目录、只允许输出落在本仓库 runs/、检查外部清单及现有 GPU 计算进程。请在运行前确认输入目录、目标 GPU 和预算。它不会从旧仓库读取可变源码或写入旧实验目录。输出中的 checkpoint、日志、缓存和预测被 .gitignore 排除。

## 研究计划与结果边界

A–E 的定义和待决问题见 docs/research-plan.md。官方来源、迁入清单、项目已有改动及许可证见 docs/upstream-and-license.md 以及 LICENSE-STATUS.md。历史记录见 results/legacy-summary.md：其指标来自旧仓库 ND-036/ND-039 的有时间戳记录，不是此仓库运行结果；ND-039 摘录明确是部分批次快照，不是完整五折结论，也不代表当前运行状态。

## 输出安全

默认实验结果仅能写进本仓库 runs/ 下新目录。实际 EEG、缓存、权重、运行日志、checkpoints、环境和机器特定信息不得提交。提交前检查 git status --ignored 和 git diff --cached。
