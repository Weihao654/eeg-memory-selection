# 面向安全闭环深睡门控的严格因果在线校准与睡眠动力学预测

[English](README.md) | **中文**

[![Release](https://img.shields.io/badge/release-v0.2--unified--revision-blue)](https://github.com/Weihao654/eeg-memory-selection/releases/tag/v0.2-unified-revision)
[![Cohorts](https://img.shields.io/badge/evaluation-4%20%E9%98%9F%E5%88%97%20%7C%201%2C176%20%E5%8F%97%E8%AF%95%E8%80%85-009E73)](#封装核心指标速览)
[![Causality](https://img.shields.io/badge/protocol-%E4%B8%A5%E6%A0%BC%E5%9B%A0%E6%9E%9C%20%7C%20SHA--256%20%E5%B0%81%E8%A3%85-0072B2)](#快速验证仅需-cpu无需原始-eeg-数据)

面向连续整夜脑电（EEG）的**严格因果在线校准、显式整夜历史记忆管理与闭环深睡（N3）动态预测门控**研究仓库。

> **项目演进**：本仓库从早期 NeurDuo-EEG 历史记忆基线（[`v0.1-early-baseline`](https://github.com/Weihao654/eeg-memory-selection/tree/v0.1-early-baseline)）演进为跨 **4 队列、1,176 名受试者、1,273 整夜 PSG、1,199,249 个测试 30 s epochs** 的统一双主干闭环睡眠动力学框架（`v0.2-unified-revision`）。

---

## 审阅快速导航

| 文档 / 入口 | 内容说明 |
| :--- | :--- |
| [总评估报告（4 队列 · 1,176 受试者）](experiments/dynamics_gating/results/phase4/PHASE4_FINAL_MASTER_REPORT.md) | 封装终检主报告（含 PhysioNet 2018 MGH-994 跨院零样本微觉醒验证与 4 架构基准） |
| [跨主干与跨队列泛化报告](experiments/route2_generalization/ROUTE2_SUMMARY_REPORT.md) | `TinySleepNet` 与预训练 `CBraMod` 在 Sleep-EDF-78、ISRUC-S1、Sleep-EDF-ST 上的完整泛化结果 |
| [NeurDuo 5 折整夜记忆评估报告](docs/reports/FINAL_5FOLD_78SUB_REPORT.md) | Sleep-EDF 78 人完全不重叠 5 折留出测试封装报告 |
| [论文总体框架与图表清单](paper_unified/UNIFIED_PAPER_OUTLINE.md) | 统一学术叙事、方法结构与 6 表 6 图索引 |
| [图表一键复现脚本](paper_unified/generate_tables_and_figures.py) | 基于 SHA-256 校验后的封装 JSON 一键生成 6 份 LaTeX 表与 6 组 300-DPI 图 |

---

## 三支柱严格因果架构

在无未来信息泄露（strictly causal，仅依赖历史 30 s epoch）与低功耗单线程 CPU 约束下，本项目针对标准实时分期器在闭环神经调控中的两大失效模式（**跨被试/跨医院校准退化与低 N3 夜假阳性激增**、以及**只看当前状态而不预判即将发生觉醒的短视门控**），构建了三个严格因果模块：

1. **Pillar 1 — 守卫锚定在线校准（`V1_StaticAlign_Guard50`）**
   - 将因果滑动 Logit 中心化（$\beta=0.20, t \ge 20$）锚定至源域训练参考分布 $(\mu_{\text{train}}, \pi_{\text{train}})$（仅 40 B），并引入低深睡占比单侧阻尼保护（$\rho=0.50$）。
   - 有效抑制 `Fixed CLC` 在 `N3 < 5%` 临床夜的假阳性激增（`SC Tiny`: `2,382 → 1,462`；`ST Tiny`: `187 → 74`，`-60.4%`），并在跨院零样本 **PhysioNet 2018 MGH-994** 上显著提升分期表现（`Tiny`: `68.37% → 69.07%`, `+0.70 pp`；`CBraMod`: `62.58% → 63.36%`, `+0.78 pp`, $P = 1.0000$，交叉熵最优 `0.882 / 1.023`）。
2. **Pillar 2 — 冻结主干的模块化因果动态预测器（`CausalDynamicsForecasterV2 / T3_Bal32_Gated`）**
   - 冻结因果分期主干（保持当前分期零退化，验证集表现优于联合解冻微调），外挂 `77.6K` 参数的因果序列预测器（`CausalGRU` + 14 维因果超昼夜/稳态节律时钟 + 基于置信度调制 LayerScale 门控残差的 `Online Balanced-32` 自观测转移结果记忆库，**零真实标签**）。
   - 在 4 种参数匹配的因果序列架构（`CausalGRU` 77.6K、`CausalTCN` 108.5K、`CausalTransformer` 101.8K、`CausalSSM` 75.6K，预测头延迟 `0.685–1.110 ms`）与 3 个随机种子上完成验证。
   - **单线程桌面 CPU 端到端延迟与精确 MACs**：`TinySleepNet` 2-ch / 6-ch **`6.26 / 7.88 ms`**（`42.50M / 58.24M` MACs，`4,791× / 3,807×` 实时，fp32 权重 `4.86 / 5.33 MB`）；`CBraMod` 2-ch / 6-ch **`25.71 / 51.72 ms`**（`326.94M / 913.56M` MACs，`1,167× / 580×` 实时，fp32 权重 `25.76 / 26.54 MB`）；动态持久化运行状态仅 **`79,824 B`（`77.95 KB < 100 KB`）**。
3. **Pillar 3 — 外环安全门控与跨院真实微觉醒验证**
   - 通过联合校准概率（`Safe-N3` 与 `Sustained-N3`）门控刺激时机。
   - 在 **葡萄牙（`ISRUC-S1`, $N=82$）→ 波士顿 MGH（`PhysioNet 2018`, $N=994$, `887,621` epochs, `0` skipped）** 跨院零样本验证中（训练全程零微觉醒标签），显著降低**宏觉醒碰撞率（`Macro-ACR`）**、**真实 3–15 s AASM 皮层微觉醒碰撞率（`Micro-ACR`）**与**深睡失稳率（`Sustained-N3 Leave-N3`）**（`CBraMod` 全部 Bootstrap $P = 1.0000$）。

---

## 核心结果可视化

| 跨院零样本 MGH-994（`N = 994`，真实 3–15 s 微觉醒碰撞率） |
| :---: |
| ![Cross-Hospital MGH-994 Zero-Shot Micro-Arousal Safety](paper_unified/figures/fig3_mgh994_zeroshot_micro_acr.png) |

| Pillar 1 在线校准与低 N3 安全性 | 验证集敏感性扫描与域偏移校准诊断 |
| :---: | :---: |
| ![Online Calibration and Low-N3 Safety](paper_unified/figures/fig1_v1_calibration_and_low_n3_safety.png) | ![Validation Sensitivity and Domain-Shift Calibration Diagnostic](paper_unified/figures/fig6_m6_val_sensitivity_and_m2_shift.png) |

其余图像见 `paper_unified/figures/`：[`fig2_scenario_a_matched_recall_curves.png`](paper_unified/figures/fig2_scenario_a_matched_recall_curves.png)、[`fig4_subgroups_and_budgeted_nightly.png`](paper_unified/figures/fig4_subgroups_and_budgeted_nightly.png)、[`fig5_4arch_latency_pareto_and_3seed.png`](paper_unified/figures/fig5_4arch_latency_pareto_and_3seed.png)。

---

## 封装核心指标速览

| 队列 / 实验轨道 | 规模（受试者 / 夜 / Epochs） | `B2 Conf-Sweep` → `T3_Bal32_Gated_joint`（`R = 70%`） |
| :--- | :---: | :--- |
| **Sleep-EDF-78 (SC, 5-Fold)** | 78 / 153 / 195,469 | `Tiny`: Safe-ACR `7.78% → 5.85%`（$P=1.0000$）；Sust-LeaveN3 `34.59% → 24.94%`（`-9.65 pp`） |
| **ISRUC-S1 (6-Ch, 5-Fold)** | 82 / 82 / 73,692 | `CBraMod`: Safe-ACR `7.24% → 6.10%`（$P=1.0000$）；Sust-LeaveN3 `16.21% → 12.74%` |
| **Sleep-EDF-ST (0-Shot)** | 22 / 44 / 42,467 | `Tiny`: Safe-ACR `4.74% → 4.16%`；Sust-LeaveN3 `23.01% → 19.08%` |
| **PhysioNet 2018 MGH (0-Shot)** | 994 / 994 / 887,621 | `CBraMod`: Macro-ACR `4.82% → 4.43%`；**Real Micro-ACR `7.00% → 6.51%`**；Sust-LeaveN3 `31.42% → 27.99%` |

### 补充消融与边缘部署要点

- **MGH-994 完整 4 层边际归因（`Table 3` Panel B）**：跨院零样本安全增益主体来自 `T1_LocalSeq`（`CBraMod`: Safe Macro-ACR `4.38%` / Real Micro-ACR `6.46%` / Sust-LeaveN3 `27.08%`）；`T2` 累计夜间时钟引入轻度 Leave-N3 漂移（`+1.16 pp` Tiny / `+1.68 pp` CBraMod），`T3_Bal32_Gated` 在双主干上显著修正该漂移（$P = 1.0000$）并在 `CBraMod` 上优于 `T3_FIFO32`（$P = 0.9885$）。
- **Tiny vs CBraMod 域偏移校准诊断（`Table 3` & `Fig. 6`）**：`ISRUC-Tiny → MGH-994` 的 Leave-N3 校准误差较高（$ECE_{10} = 0.270$，$AUROC = 0.7787$ vs `CBraMod` `0.8137`），导致 Sust-N3 边界非 N3 假阳性略高（`17.92%` vs `B2` `16.56%`），解释了 Sustained Leave-N3 的 `+0.23 pp` 差异，但 Safe Macro/Micro-ACR 仍显著降低（$P \ge 0.9995$）。
- **零目标窥探夜间预算仿真（`B = 40, cd = 1`，`Table 4`）**：门控阈值严格冻结于源域训练折；低 N3（`N3 < 5%`）夜误触发在 `SC Tiny` 下降 **`88.1%`**（`16.48 → 1.96/night`），在 `MGH-994 CBraMod` 下降 **`53.7%`**（`31.61 → 14.62/night`），MGH 真实 Micro-ACR 从 `12.86%`（Naive）/ `8.40%`（B2-Cal）降至 **`7.25%`**。
- **嵌入式 ARM 估算（`Table 6`）**：基于精确 MACs 估算，`TinySleepNet` 在 Cortex-M55 int8 上约为 `242.9 / 332.8 ms`（`1.22–1.33 MB`），`CBraMod` 在 Cortex-A76 fp32 上约为 `136.2 / 380.6 ms`（`6.44–6.64 MB` int8 估算），均远低于 30 s 采样周期。
- **TTA 对比与验证集敏感性（`Table 1` & `Fig. 6`）**：`V1_Guard50` 在 `MGH-994` 双主干均取得最优交叉熵（`0.882 / 1.023`），避免 `Causal T3A` 的 NLL 退化（`1.245`）与低 N3 假阳性激增（`25,071` vs `V1 22,628`）；$(\rho, \beta)$ 敏感性扫描严格限定于验证集（`test_calls = 0`）。

---

## 快速验证（仅需 CPU，无需原始 EEG 数据）

已在 Python 3.11 环境验证（兼容 Python ≥ 3.10），无需 CUDA 扩展、原始 EDF 或预训练权重即可运行单元测试并一键复现全部图表：

```bash
python -m pip install -e ".[test,plotting]"

# 1. 运行基线契约测试与自包含记忆模块单元测试
python -m pytest -q tests/ experiments/m1_m2_neurduo/

# 2. 校验全部 SHA-256 回执并重新生成 6 份 IEEE LaTeX 表格与 6 组 300-DPI 图像
python paper_unified/generate_tables_and_figures.py
```

---

## 仓库结构

```text
eeg_memory_selection/
├── README.md / README_CN.md               # 中英双语展示主页
├── .gitattributes                         # 保护封装 JSON 原始字节（*.json -text）
├── pyproject.toml                         # 包元数据与可选依赖分组
├── configs/                               # 模型、基线与锁定 Phase 3 超参数配置
├── src/
│   ├── eeg_fm/                            # NeurDuo-EEG 上游主干 + 本地 M1/M2 记忆扩展
│   └── eeg_memory_selection/              # 包入口
├── experiments/
│   ├── sleepedf_random_small/             # 早期 Sleep-EDF fold 0 随机初始化基线
│   ├── m1_m2_neurduo/                     # 整夜记忆选择脚本、单元测试与 5 折封装 JSON
│   ├── route2_generalization/             # 跨主干/跨队列训练、TTA 与亚组流水线及封装 JSON
│   └── dynamics_gating/                   # 因果动态预测、Scenario A 门控与 MGH-994 验证及封装 JSON
├── paper_unified/
│   ├── UNIFIED_PAPER_OUTLINE.md           # 统一论文结构与资产清单
│   ├── generate_tables_and_figures.py     # 仓库相对路径图表生成与 SHA-256 校验脚本
│   ├── revision/                          # 补充消融、CPU/MAC 测算与封装 JSON
│   ├── tables/                            # 6 份 IEEE LaTeX 表格
│   └── figures/                           # 6 组 300-DPI 图像（PDF & PNG）
├── docs/
│   ├── upstream-and-license.md            # 上游来源、本地改动与许可账本
│   ├── upstream-manifest.sha256           # v0.1 基线上游文件 SHA-256 记录
│   └── reports/                           # M1/M2 与 78 人 5 折总结报告
└── tests/                                 # 基线契约单元测试
```

---

## 原创贡献与第三方代码归属

- **本人独立完成的工作（Weihao Chen）**：守卫锚定在线校准（`V1_StaticAlign_Guard50`）、`src/eeg_fm/` 本地记忆管理扩展（`memory_manager.py`、`four_plus_four.py`、`forecast_auxiliary.py`）、`CausalTinySleepNet` 复现、`CausalDynamicsForecasterV2`（4 种因果序列头 + `Online Balanced-32` 自观测结果记忆库）、4 队列 1,176 人封装评估与 MGH-994 零样本微觉醒验证管线、SHA-256 校验回执及全套自动化图表生成脚本。
- **第三方代码归属**：未修改的 NeurDuo-EEG 文件（[`src/eeg_fm/`](src/eeg_fm/)、`configs/neurduo_small.json`）遵循 MIT 协议（[LICENSE-UPSTREAM-MIT](LICENSE-UPSTREAM-MIT)）；CBraMod 相关适配代码（含 [`experiments/dynamics_gating/phase4/cbramod/`](experiments/dynamics_gating/phase4/cbramod/)）遵循 MIT 协议（[LICENSE-THIRD-PARTY](LICENSE-THIRD-PARTY)）。
- **数据边界与许可详情**：本仓库不包含原始 PSG/EDF 数据、特征缓存（`.npy`/`.npz`）、模型权重（`.pt`/`.pth`）或运行日志；详细说明见 [docs/upstream-and-license.md](docs/upstream-and-license.md) 与 [LICENSE-STATUS.md](LICENSE-STATUS.md)。
