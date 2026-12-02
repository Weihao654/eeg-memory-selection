# EEG Memory Selection & Causal Closed-Loop Sleep Dynamics

面向连续整夜脑电（EEG）的**严格因果在线校准、显式历史记忆管理与闭环深睡（N3）动态门控**研究仓库。早期基线版本已留存于 Git 标签 `v0.1-early-baseline`，统一三支柱架构与 Major Revision 完整封装版本对应标签 `v0.2-unified-revision`。当前仓库整合了从 **NeurDuo M1/M2 整夜记忆研发 → Route 2 跨架构/跨队列泛化 → 统一三支柱因果闭环框架（含 M1–M6 Major Revision 验证）** 的全部代码、单元测试、阶段报告、SHA-256 封装结果与旗舰论文图表生成脚本。

---

## 核心演进与三支柱架构（4 队列 · 1,176 受试者 · 1,273 整夜 PSG · 1,199,249 Epochs）

在无未来信息泄露（strictly causal，仅依赖历史 30 s epoch）与低功耗单线程 CPU 约束下，本项目构建了由三个因果模块组成的统一闭环框架：

1. **Pillar 1 — 守卫锚定在线校准（`V1_StaticAlign_Guard50`）**
   - 将因果滑动 Logit 中心化（$\beta=0.20, t \ge 20$）锚定至源域训练参考分布 $(\mu_{\text{train}}, \pi_{\text{train}})$，并引入低 N3 占比单侧阻尼保护（$\rho=0.50$）。
   - **效果**：消除 `Fixed CLC` 在临床低深睡夜（`N3 < 5%`）上的假阳性激增（`SC Tiny`: `2,382 → 1,462`；`ST Tiny`: `187 → 74`），同时在跨院零样本迁移 `PhysioNet 2018 MGH-994` 上实现显著分期提升（`Tiny`: `68.37% → 69.07%`, `+0.70 pp`；`CBraMod`: `62.58% → 63.36%`, `+0.78 pp`, $P = 1.0000$）。
2. **Pillar 2 — 冻结主干的模块化因果动态预测器（`CausalDynamicsForecasterV2 / T3_Bal32_Gated`）**
   - 冻结因果分期主干（保持当前 epoch 分期零退化），外挂 `77.6K` 参数的因果序列预测器（`CausalGRU` + 14 维因果超昼夜/稳态节律时钟 + 基于置信度调制 LayerScale 门控残差的 `Online Balanced-32` 自观测转移结果记忆库，零真实标签）。
   - 同时在 4 种参数匹配的因果序列架构（`CausalGRU` 77.6K、`CausalTCN` 108.5K、`CausalTransformer` 101.8K、`CausalSSM` 75.6K）与 3 个随机种子上完成验证，预测头纯单线程 CPU 延迟仅 **`0.685–1.110 ms / 30 s epoch`**；全流程端到端 1T CPU 推理在 `TinySleepNet`（2-ch / 6-ch）上为 **`6.26 / 7.88 ms`**（`42.50M / 58.24M` MACs，`4,791× / 3,807×` 实时，fp32 权重 `4.86 / 5.33 MB`），在 `CBraMod`（2-ch / 6-ch）上为 **`25.71 / 51.72 ms`**（`326.94M / 913.56M` MACs，`1,167× / 580×` 实时，fp32 权重 `25.76 / 26.54 MB`），动态持久化运行状态仅 **`79,824 B`（`77.95 KB < 100 KB`）**。
3. **Pillar 3 — Scenario A 外环安全门控与真实微觉醒（Micro-Arousal）跨院验证**
   - 通过联合校准概率（`Safe-N3` 与 `Sustained-N3`）门控刺激触发时机，大幅降低宏觉醒碰撞率（`Macro-ACR`）、深睡失稳率（`Sustained-N3 Leave-N3`）与低深睡夜误触发（`B=40, cd=1` 下 `SC Tiny` `N3 < 5%` 夜间误触发 `16.48 → 1.96/night`, `-88.1%`）。
   - 在 **Portugal (`ISRUC-S1`, $N=82$) → Boston MGH (`PhysioNet 2018`, $N=994$, `887,621` epochs, `0` skipped)** 的跨院零样本验证中，模型在训练阶段从未见过微觉醒标签的情况下，于 `R = 70%` 召回档位显著降低了 **真实 3–15 s AASM 皮层微觉醒碰撞率（`Micro-ACR`）** 与失稳率（`CBraMod + T3_Bal32_Gated`: `Macro-ACR 4.43%` vs `B2 4.82%`；`Micro-ACR 6.50%` vs `B2 7.00%`；`Sustained-N3 Leave-N3 27.99%` vs `B2 31.42%`，全部 Bootstrap $P = 1.0000$）。

---

## 封装核心指标速览（Sealed Evaluation）

| 队列 / 实验轨道 | 规模（受试者 / 夜 / Epochs） | 关键基线对比 (`B2 Conf-Sweep` → `T3_Bal32_Gated_joint`, `R=70%`) |
| :--- | :---: | :--- |
| **Sleep-EDF-78 (SC, 5-Fold)** | 78 / 153 / 195,469 | `Tiny`: Safe-ACR `7.78% → 5.85%` (`P=1.0000`)；Sust-LeaveN3 `34.59% → 24.94%` (`-9.65 pp`) |
| **ISRUC-S1 (6-Ch, 5-Fold)** | 82 / 82 / 73,692 | `CBraMod`: Safe-ACR `7.24% → 6.10%` (`P=1.0000`)；Sust-LeaveN3 `16.21% → 12.74%` |
| **Sleep-EDF-ST (0-Shot)** | 22 / 44 / 42,467 | `Tiny`: Safe-ACR `4.74% → 4.16%`；Sust-LeaveN3 `23.01% → 19.08%` |
| **PhysioNet 2018 MGH (0-Shot)** | 994 / 994 / 887,621 | `CBraMod`: Macro-ACR `4.82% → 4.43%`；**Real Micro-ACR `7.00% → 6.51%`**；Sust-LeaveN3 `31.42% → 27.99%` |

### Major Revision（`M1–M6`）补充验证汇总

- **M1（MGH-994 完整 4 层边际归因，`Table 3` Panel B）**：跨院零样本安全增益主要来自 `T1_LocalSeq`（`CBraMod`: Safe Macro-ACR `4.38%` / Real Micro-ACR `6.46%` / Sust-LeaveN3 `27.08%`）；`T2` 累计夜间节律时钟引入轻度 Leave-N3 漂移（`+1.16 pp` Tiny / `+1.68 pp` CBraMod），而 `T3_Bal32_Gated` 在双主干上显著修正 `T2` 漂移（Sust-LeaveN3 $P = 1.0000$）并在 `CBraMod` 上优于 `T3_FIFO32`（$P = 0.9885$）。
- **M2（Tiny vs CBraMod 域偏移校准诊断，`Table 3` & `Fig. 6`）**：`ISRUC-Tiny → MGH-994` 的 Leave-N3 校准误差较高（$ECE_{10} = 0.270$，$AUROC = 0.7787$ vs `CBraMod` $0.8137$），使 Sust-N3 边界非 N3 假阳性略高（`17.92%` vs `B2 16.56%`），解释了 Sustained Leave-N3 的 `+0.23 pp` 差异，但 Safe Macro/Micro-ACR 仍实现显著下降（$P \ge 0.9995$）。
- **M3（4 架构组合单线程 CPU 延迟与精确 MACs，`Table 6`）**：完整测算 2-ch / 6-ch `TinySleepNet`（`42.50M / 58.24M` MACs，`6.26 / 7.88 ms`，ARM Cortex-M55 int8 估算 `242.9 / 332.8 ms`）与 `CBraMod`（`326.94M / 913.56M` MACs，`25.71 / 51.72 ms`，ARM Cortex-A76 fp32 估算 `136.2 / 380.6 ms`），持久化动态运行状态恒为 `77.95 KB`。
- **M4（全 4 队列零目标窥探夜间预算仿真 `B=40, cd=1`，`Table 4`）**：门控阈值严格冻结在源域训练折上；在零样本 `Sleep-EDF-ST`（`Tiny` Macro-ACR `4.39% → 2.98%`，低 N3 误触发 `13.38 → 4.50/night`）与 `MGH-994`（`CBraMod` 真实 Micro-ACR `12.86% / 8.40% → 7.25%`，$n=218$ 低 N3 夜误触发 `31.61 → 14.62/night`，`-53.7%`）均保持稳健增益。
- **M5（零样本 `ST` 与 `MGH-994` 全量 TTA 与低 N3 假阳性对比，`Table 1`）**：`V1_Guard50` 在 `MGH-994` 双主干上均获得最优交叉熵（`0.882` Tiny / `1.023` CBraMod）并避免 `Causal T3A` 的 NLL 退化（`1.245`）与低 N3 假阳性激增（`25,071` vs `V1 22,628`）；在 `ST Tiny` 上较 `Fixed CLC` 削减 `60.4%` 低 N3 假阳性（`187 → 74`）。
- **M6（验证集 $\rho/\beta$ 敏感性扫描与 `Fig. 6`）**：`fig6_m6_val_sensitivity_and_m2_shift.{pdf,png}` 给出验证集 $(\rho, \beta)$ 敏感性曲面与 M2 域偏移校准诊断。

---

## 仓库目录结构

```text
eeg_memory_selection/
├── README.md
├── pyproject.toml
├── LICENSE-STATUS.md / LICENSE-UPSTREAM-MIT / LICENSE-THIRD-PARTY
├── configs/
│   ├── neurduo_small.json                 # NeurDuo-Small 架构配置
│   ├── sleepedf_random_small_fold0.json   # 早期 fold 0 基线配置
│   ├── memory_data.example.json           # 外部数据清单示例
│   └── phase3_locked_config.json          # Phase 3 锁定无调参超参数配置
├── docs/
│   ├── upstream-and-license.md            # 上游来源、本地修改与第三方许可说明
│   ├── upstream-manifest.sha256           # v0.1 基线阶段上游文件 SHA-256 记录
│   ├── research-plan.md                   # 早期研究规划归档
│   └── reports/                           # M1/M2 与 78 人 5 折封装阶段报告
├── src/
│   ├── eeg_fm/                            # NeurDuo-EEG 主干 + M1/M2 记忆管理扩展
│   └── eeg_memory_selection/              # 包入口
├── experiments/
│   ├── sleepedf_random_small/             # 早期 Sleep-EDF fold 0 随机初始化基线
│   ├── m1_m2_neurduo/                     # M1/M2 实验脚本、单元测试与 5 折封装结果
│   ├── route2_generalization/             # Route 2 (TinySleepNet/CBraMod + TTA/亚组) 脚本、报告与 12 份封装 JSON
│   └── dynamics_gating/                   # Phase 1A–4 + Colab C1/C2 因果预测与安全门控脚本、报告与封装 JSON
├── paper_unified/                         # 统一论文提纲、revision/ (M1–M6 Major Revision 封装实验)、6 份 LaTeX 表与 6 组 300-DPI 图
└── tests/                                 # 仓库契约单元测试
```

---

## 安装与快速验证（CPU 可运行）

建议 Python >= 3.10（已验证 Python 3.11 + PyTorch 2.4+/2.6）。本地安装与基础检查不依赖 `mamba-ssm` CUDA 扩展：

```bash
python -m pip install -e ".[test,plotting]"

# 1. 运行基线契约测试与 M1/M2 自包含单元测试
python -m pytest -q tests/ experiments/m1_m2_neurduo/

# 2. 从仓库内封装 JSON 复现全部 6 份 IEEE LaTeX 表格与 6 组 300-DPI 图像（含 SHA-256 校验）
python paper_unified/generate_tables_and_figures.py
```

---

## 数据边界与许可说明

- **不包含原始数据与权重**：仓库不分发原始 EDF/PSG 数据、预处理特征缓存（`.npy`/`.npz`）、模型权重（`.pt`/`.pth`）或实验运行日志；所有训练与评估流水线脚本需由使用者自行准备对应公开数据集授权及外部路径。
- **代码来源与许可边界**：未修改的上游 NeurDuo 文件遵循 [LICENSE-UPSTREAM-MIT](LICENSE-UPSTREAM-MIT)；CBraMod 相关适配代码遵循 [LICENSE-THIRD-PARTY](LICENSE-THIRD-PARTY)（MIT）；项目自研实验脚本、动态预测模块与本地扩展的归属与再分发边界见 [docs/upstream-and-license.md](docs/upstream-and-license.md) 与 [LICENSE-STATUS.md](LICENSE-STATUS.md)。
