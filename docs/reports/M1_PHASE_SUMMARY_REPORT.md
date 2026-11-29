# M1 阶段总结报告：Sleep-EDF 短期预测辅助、学习率归因与 FIFO 记忆容量缩放

**日期**：2026-11-24  
**实验范围**：Random-init NeurDuo-Small（无官方预训练权重）、Sleep-EDF recording-bridge 协议（`fold0` 与 `fold1`）、单卡 RTX 4070 Laptop 8 GB（WSL2 `nd001-py310-cu121`，UID 999 只读隔离 broker 执行）。  
**审计边界**：全阶段严格遵守 **`test_calls = 0`**、**`automatic_retries = 0`**，所有失败或中断回执均保留原样不覆盖，全部正式运行均完成 Step-0 共享参数 SHA-256、逐轮训练顺序与未见验证集一致性核验以及离线 W&B 归档。

---

## 1. 核心总结论

在当前 **Random-init NeurDuo-Small + 10 分钟独立窗（跨窗清空记忆）** 设定下，本阶段通过机制探针、单变量消融、跨折配对与 20 轮全周期收敛，得出四条确定性结论：

1. **优化瓶颈修复（`head_base_lr: 7.91e-4 → 2.0e-4`）是唯一确立的大幅、稳健硬收益**：
   - 原 `trainer.py` 硬编码 `head_lr = 7.91e-4`（主干 LR 的 7.9×），直接导致 `StreamContextHead` 在训练集受试者上过拟合（`OrigOut` N1 AP 训练-验证倒挂 `+0.1114`）及分类头 `w_N1 / w_REM` 余弦耦合（`+0.1386`）。
   - 将 `head_base_lr` 下调至 `2.0e-4`（2× 主干）后，训练-验证倒挂压至 `+0.0122`，`cos(w_N1, w_REM)` 减半至 `+0.0612`，纯 `FIFO8` 在 `fold0` 第 5 轮即大涨 **`+2.87 pp`**（`61.88% → 64.75%`），并在第 8 轮达到 **`68.56%` Macro-F1 / `0.6873` κ**。
2. **M1-2 短期预测辅助损失（`ForecastAuxiliary`）无净收益 — 正式结案**：
   - 尽管 H3 筛选证实冻结前端上小 MLP 可预测未来 2/8/32 s 表示，但在端到端训练中将 `head_base_lr = 2.0e-4` 公平匹配给 `FIFO8` 基线后，`M1-2` 在 **fold1**（e04 `-0.655 pp`，e05 **`-0.974 pp`**，仅 `1/6` 受试者胜出，`P(Δ>0) = 19.8%`）与 **fold0**（e05 **`-0.464 pp`**，`64.29%` vs `64.75%`）均未表现出净收益。
3. **H4 8 槽内单点淘汰动作上界极小 — 暂缓无条件投入**：
   - 9 动作（4+4 槽）单次淘汰相对 FIFO8 的事后最优交叉熵收益仅 **`0.000074 nats/单元`**，仅 `1/4` 受试者超过 `1e-4` 噪声阈值（未达 `3/4` 门槛），说明在 10 分钟独立窗的 8 槽内做局部淘汰缺乏足够动作杠杆。
4. **M1-5 纯 FIFO 容量扩容（`8 → 16 → 32`）呈清晰“甜点 + 收敛天花板”规律**：
   - 改变 `memory_bank_size` 为 **0 新增参数（`9,576,752`）、0 新增显存（`3.21 GB`）、`<1%` 耗时开销**。
   - **`FIFO16`（`32 s`，恰好跨越单个 30 s 睡眠期边界）为容量甜点**：相对 `FIFO8`（`16 s`）带来稳定、跨折跨轮次的 **N1 过渡识别收益**（`fold1` e05 Macro-F1 `+1.63 pp` / `P>0 = 100%`、N1 AP `P>0 = 99.9%`；两折 12 人合并 e05 Macro-F1 **`+0.553 pp`** / 95% CI `[+0.026, +1.237] pp` / `P>0 = 98.1%`；`fold0` 20 轮中 `18/19` 轮 N1 F1 胜出、e20 N1 AP `+0.0296` / `P>0 = 99.7%`）。继续扩至 `FIFO32`（`64 s`）则峰值回落且 N1 AP 在 `96.6%` 置信度上劣于 `FIFO16`。
   - **但 20 轮完整收敛暴露终局天花板**：`fold0` 上双臂均在 **第 8 轮触顶**（`FIFO8 68.56%` vs `FIFO16 68.80%`，`+0.24 pp`，CI 含零），随后 12 轮进入跨受试者过拟合（N1 AP 由 `0.41` 跌至 `0.29–0.32`），至 e20 终点 `FIFO16` 因 N3（`-2.88 pp`）与 REM（`-1.80 pp`）回撤，整体 Macro-F1 反低于 `FIFO8` `-0.743 pp`（CI 含零）。

---

## 2. 全阶段正式实验台账

| 阶段 | 实验内容 | Fold / Seed / 轮数 | 关键指标结果（未见验证集） | 结论 | 证据归档 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **筛选** | H3 预测筛选 & H4 4+4 动作先导 | `fold0` 开发侧 56 人 / 0 训练更新 | H3 小 MLP 优均值 `-0.4207`；H4 事后最优收益 `7.4e-5 nats/unit`（`1/4` 过线） | H3 通过；H4 未过扩大采样门槛 | [SCREENING_REVIEW.md](SCREENING_REVIEW.md) |
| **诊断** | 冻结表征分层 N1 探针（`r2`） | `fold0` 16 训 + 6 验 / 192 前向 | 共享前端 P0 未受损；`seed1` 存在 `OrigOut` N1 AP 倒挂 `+0.1114` 与 `cos(w_N1,w_REM)=+0.1386` | 定位主因：`head_base_lr = 7.91e-4` 过高 | [frozen-readout-n1-r2/REVIEW.md](evidence/frozen-readout-n1-r2/REVIEW.md) |
| **消融** | `head_base_lr = 2.0e-4` 单变量验证（M1-2） | `fold0` / `seed 1 & 0` / 5 轮 | `seed1`: `64.286%`（`+4.34 pp` vs 原版）；`seed0`: `65.169%`（`+1.39 pp`）；倒挂压至 `+0.0122`，余弦降至 `+0.0612` | `head_base_lr = 2.0e-4` 机制与指标双通过 | [formal-seed1-headlr2e4-epoch5-resume/REVIEW.md](evidence/formal-seed1-headlr2e4-epoch5-resume/REVIEW.md)<br>[formal-seed0-headlr2e4-epoch5/REVIEW.md](evidence/formal-seed0-headlr2e4-epoch5/REVIEW.md)<br>[frozen-readout-n1-headlr2e4/REVIEW.md](evidence/frozen-readout-n1-headlr2e4/REVIEW.md) |
| **配对** | M1-2 vs 同配方 `FIFO8`（`head_lr=2.0e-4`） | `fold1` / `seed 1` / 5 轮 | `FIFO8`: e04 `66.822%` / e05 `64.592%`；`M1-2`: e04 `66.167%`（`-0.66 pp`）/ e05 `63.618%`（`-0.97 pp`, `1/6` 胜） | **结案 M1-2**：`ForecastAuxiliary` 无净收益 | [formal-fold1-seed1-m1-2-headlr2e4-epoch5-r5/REVIEW.md](evidence/formal-fold1-seed1-m1-2-headlr2e4-epoch5-r5/REVIEW.md) |
| **扩容** | M1-5 `FIFO16` vs `FIFO8`（`head_lr=2.0e-4`） | `fold1` / `seed 1` / 5 轮 | `FIFO16`: e04 **`68.922%`**（`+2.10 pp`, `P>0=98.9%`）/ e05 **`66.223%`**（`+1.63 pp`, `P>0=100%`, `6/6` κ 胜, `6/6` N1-REM 胜） | 零成本强正向，进入容量上限与跨折验证 | [formal-fold1-seed1-fifo16-headlr2e4-epoch5-r1/REVIEW.md](evidence/formal-fold1-seed1-fifo16-headlr2e4-epoch5-r1/REVIEW.md) |
| **缩放** | M1-5 `FIFO32` vs `FIFO16/FIFO8` | `fold1` / `seed 1` / 5 轮 | `FIFO32`: e04 `68.241%`（`-0.68 pp` vs `FIFO16`）/ e05 `66.422%`（`+0.20 pp` 持平，但 N1 AP `P(F32>F16)=3.4%`） | 确认 **`FIFO16` 为窗内甜点**，`FIFO32` 稀释 N1 | [formal-fold1-seed1-fifo32-headlr2e4-epoch5-r1/REVIEW.md](evidence/formal-fold1-seed1-fifo32-headlr2e4-epoch5-r1/REVIEW.md) |
| **跨折** | `fold0` `FIFO16` vs `FIFO8` + 两折 12 人合并 | `fold0` / `seed 1` / 5 轮 | `fold0` e05 `64.616%` vs `64.750%`（`-0.14 pp`，N1 `+1.14 pp` / N3 `+2.32 pp` / REM `-4.01 pp`）；**12 人合并 e05 `+0.553 pp`**（95% CI `[+0.026, +1.237] pp`, `P>0=98.1%`, `8/12` 胜） | 12 人合并零成本正收益，进入 20 轮收敛核验 | [formal-fold0-seed1-fifo16-headlr2e4-epoch5-r1/REVIEW.md](evidence/formal-fold0-seed1-fifo16-headlr2e4-epoch5-r1/REVIEW.md) |
| **收敛** | `fold0` 20 轮全周期收敛（`FIFO16` vs `FIFO8`） | `fold0` / `seed 1` / 20 轮 (`17,380` 步) | 最佳轮 e08：`68.795%` vs `68.556%`（`+0.24 pp`, `4/6` 胜）；峰值 e10 `68.866%`；e01–e20 N1 F1 **`18/19` 轮胜**；e20 N1 AP `+0.0296`（`P>0=99.7%`）；但 e20 终局 Macro-F1 `67.542%` vs `68.285%`（`-0.74 pp`, N3 `-2.88 pp` / REM `-1.80 pp`） | 证实 **e08 见顶过拟合** 及均匀 FIFO 扩容量天花板 | [formal-fold0-seed1-fifo16-headlr2e4-epoch20-r4/REVIEW.md](evidence/formal-fold0-seed1-fifo16-headlr2e4-epoch20-r4/REVIEW.md) |

---

## 3. 机制解释与下一阶段转向依据（进入路线 2）

1. **为什么窗内短记忆（16–64 s）收益受限？**  
   下游 `StreamContextHead`（2 层因果 Mamba）本身已覆盖整段 10 分钟（20 个 30 s 单元），且每个 10 分钟窗开始时记忆全部清空。因此窗内 `MemoryBank` 的唯一独特作用是跨越单个 30 s 单元边界帮助短时过渡期 N1，却无法解决真正超出 10 分钟感受野的两类核心问题：
   - **跨受试者个体基线偏移**（不同受试者整夜 alpha/慢波幅值、频谱分布与通道阻抗差异极大）；
   - **整夜超长周期结构**（90 分钟 NREM–REM 睡眠周期演变与前半夜 N3 主导 / 后半夜 REM 主导的宏观节律）。
2. **下一阶段战略（路线 2：0 训练成本整夜跨窗信息上界探针）**：  
   在投入任何新的整夜记忆或外部历史库训练前，先复用已训好的 `fold0` e08 冻结模型，在完整整夜记录上定量测出 **“跨窗携带/整夜历史信息到底能提供多少可获收益（Oracle / 无标签自适应上界）”**，用数据决定是否立项 M2（整夜跨窗记忆选择）。
