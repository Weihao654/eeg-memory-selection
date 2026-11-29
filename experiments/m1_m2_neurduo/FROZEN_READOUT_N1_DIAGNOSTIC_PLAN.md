# fold0 冻结表征 N1 分层读出诊断计划（加固版）

状态：**待放行（尚未执行）**。本计划锁定 M1-2 第 5 轮冻结表征的分层线性读出诊断，用于定位 seed 1 验证集 N1 退化发生在哪一层，从而在恢复正式对比或开启 fold1 前只锁定**一项**候选改动。fold1、第 6 轮及以后训练、以及正式测试集均继续暂停，本诊断保持 `optimizer_updates=0`、`validation_calls=0`、`test_calls=0`。

关联依据：[seed 0 前五轮 Review](evidence/formal-epoch5/REVIEW.md) · [seed 1 前五轮 Review](evidence/formal-seed1-epoch5/REVIEW.md) · [seed 1 降权消融 Review](evidence/formal-seed1-lowweight-epoch5/REVIEW.md) · [逐人 N1 诊断](evidence/formal-seed1-lowweight-epoch5/N1_SUBJECT_DIAGNOSTIC_REVIEW.md) · [N1 梯度探针](evidence/n1-gradient-probe/REVIEW.md) · [REM 补充探针](evidence/rem-gradient-probe/REVIEW.md)

---

## 1. 诊断对象（3 份第 5 轮冻结检查点）

在两份 seed 1 检查点之外，纳入同为 fold0 第 5 轮（step 4,345）的 **seed 0 M1-2** 作为“同轮次、同架构、N1 表现健康”的硬参照锚点。已核对三份发布包中的 `source/`（43 文件）、`experiments/ND-029/`（3 文件）及核心索引文件 SHA-256 完全一致。FIFO8 seed 1 现有归档仅含第 10 轮和第 20 轮权重（无第 5 轮权重），继续作为验证表现背景参照（[FIFO8 基线接收记录](SEED1_BASELINE_INTAKE.md)）。

| 组别 | 角色 | fold0 验证第 5 轮 N1 状态（背景） | 冻结检查点 SHA-256 | 来源归档 |
| --- | --- | --- | --- | --- |
| `seed1_orig` | seed 1 原权重（`λ=0.0009896211377375067`） | 退化：N1 AP `0.2877`，对清醒 AP `0.6833`，召回 `13.23%` | `94998eebe7a74ec04d36ccf0c976254435c195909e7838004aa128e98266e045` | [formal-seed1-epoch5](evidence/formal-seed1-epoch5/latest.json) |
| `seed1_low` | seed 1 降权（`λ=0.0006560112`） | 退化：N1 AP `0.2870`，对清醒 AP `0.7046`，召回 `14.33%` | `9a6aa99af01c541c189df4ed4ba018686ac11d987c46075a219dadf1a63608d8` | [formal-seed1-lowweight-epoch5](evidence/formal-seed1-lowweight-epoch5/latest.json) |
| `seed0_anchor` | seed 0 原权重健康锚点（`λ=0.0009896211377375067`） | 改善：N1 AP `0.2999`（FIFO8 `0.2690`），召回 `18.43%` | `61a5acbf7b71c5cb0b982dbdfc332200feab9c751e9f5683fa8d666eddd1d071` | [formal-epoch5](evidence/formal-epoch5/latest.json) |

---

## 2. 样本清单与受试者划分（零新增标签扫描）

直接复用已归档的 256 窗训练标签摘要（[selection.json](evidence/n1-gradient-probe/selection.json)，SHA-256 `da293f1e50c558dcc249699c86a636d0e18a22b5789ddbad758b14a1d5dbd62d`），不扫描新受试者或验证/测试标签。从全部 **16 名已筛 fold0 训练受试者** 中，每人按以下纯确定性规则选 **4 个互不重叠的完整无缺口 10 分钟窗**（共 **64 窗、31 条独立记录、1,280 个 30 s 单元**）：

1. **窗 1（`n1_primary`）**：从 `n1_count > 0` 中选 `n1_count` 最大者（并列优先 `n1_context["W"]` 更高，再按归档 `priority` 升序）。
2. **窗 2（`n1_secondary`）**：从剩余 `n1_count > 0` 中优先选 `n1_context["REM"] > 0`，再选 `n1_count` 最大者（同分按 `priority`）。
3. **窗 3（`non_n1_wake`）**：从 `n1_count == 0` 中优先选含清醒与睡眠混合窗（`0 < wake_count < 20`），次选纯清醒窗（`wake_count == 20`），再按 `priority`。
4. **窗 4（`non_n1_sleep`）**：从剩余 `n1_count == 0` 中优先选纯睡眠窗（`wake_count == 0`），同分按 `priority`。

16 名受试者按 `SHA-256("m1-frozen-readout-v1|" + subject)` 升序固定划分为 **8 人拟合（FIT）** 与 **8 人主评估（EVAL）**，每侧 32 窗 = **640 个有效单元**（满足 `n = 640 > d = 256`，且 EVAL 侧 N1 占比 `14.4%` 接近 fold0 验证集真实占比 `12.4%`，每人均有 `N1 ≥ 5`、`Wake ≥ 7`、`non-N1 ≥ 60`）。

| 受试者 | 划分 | 4 个锁定窗 ID（记录） | N1 | Wake | 其他睡眠 | N1 邻接 W/REM |
| --- | --- | --- | ---: | ---: | ---: | :---: |
| SC17 | FIT | 1801(SC4171), 1789(SC4171), 1762(SC4171), 1772(SC4171) | 3 | 20 | 57 | 0/0 |
| SC22 | FIT | 2411(SC4221), 2378(SC4221), 2458(SC4222), 2382(SC4221) | 14 | 13 | 53 | 6/1 |
| SC45 | FIT | 4960(SC4451), 5037(SC4452), 5064(SC4452), 4975(SC4451) | 20 | 2 | 58 | 1/3 |
| SC54 | FIT | 6083(SC4541), 6138(SC4542), 6038(SC4541), 6070(SC4541) | 16 | 23 | 41 | 4/1 |
| SC57 | FIT | 6457(SC4571), 6423(SC4571), 6492(SC4572), 6491(SC4572) | 12 | 2 | 66 | 1/2 |
| SC58 | FIT | 6591(SC4582), 6563(SC4581), 6622(SC4582), 6608(SC4582) | 25 | 25 | 30 | 5/1 |
| SC77 | FIT | 9366(SC4771), 9352(SC4771), 9435(SC4772), 9425(SC4772) | 26 | 20 | 34 | 0/0 |
| SC82 | FIT | 9843(SC4822), 9805(SC4822), 9796(SC4822), 9749(SC4821) | 14 | 21 | 45 | 2/0 |
| **FIT 合计** | **8 人 / 32 窗** | **640 单元（non-N1 = 510）** | **130 (20.3%)** | **126 (19.7%)** | **384 (60.0%)** | **19/8** |
| SC14 | EVAL | 1419(SC4141), 1426(SC4141), 1440(SC4141), 1506(SC4142) | 5 | 11 | 64 | 1/0 |
| SC25 | EVAL | 2787(SC4251), 2837(SC4252), 2840(SC4252), 2799(SC4251) | 15 | 22 | 43 | 6/0 |
| SC28 | EVAL | 3175(SC4282), 3213(SC4282), 3114(SC4281), 3218(SC4282) | 14 | 28 | 38 | 5/0 |
| SC30 | EVAL | 3404(SC4301), 3439(SC4302), 3412(SC4302), 3423(SC4302) | 7 | 24 | 49 | 1/2 |
| SC35 | EVAL | 4032(SC4351), 4049(SC4351), 4093(SC4352), 4022(SC4351) | 7 | 20 | 53 | 0/2 |
| SC55 | EVAL | 6223(SC4551), 6262(SC4552), 6214(SC4551), 6251(SC4552) | 17 | 18 | 45 | 1/3 |
| SC62 | EVAL | 7182(SC4622), 7155(SC4621), 7102(SC4621), 7138(SC4621) | 20 | 9 | 51 | 9/1 |
| SC65 | EVAL | 7760(SC4652), 7633(SC4651), 7563(SC4651), 7623(SC4651) | 7 | 7 | 66 | 0/1 |
| **EVAL 合计** | **8 人 / 32 窗** | **640 单元（non-N1 = 548）** | **92 (14.4%)** | **139 (21.7%)** | **409 (63.9%)** | **23/9** |

> **口径边界声明**：上述 16 人均位于 fold0 的 56 名训练受试者内。按人 8/8 拆分可防止**线性探针**过拟合，但冻结主干已见过这 16 人 5 轮；因此本诊断定位为**训练池内的层间相对归因**，不能直接替代未见受试者泛化评估。

---

## 3. 特征切点、探针规格与输出层几何检查

模型全程置于 `eval()` 模式（关闭 `STHead` 与 `StreamContextHead` 的 `Dropout(0.1)`），在 `torch.no_grad()`、FP32、无 AMP/TF32 下执行**单次完整连续前向**，一次缓存全部 4 个层切点与原模型输出（对照 [net_seq.py](../../eeg_fm/finetune/net_seq.py)、[heads.py](../../eeg_fm/finetune/heads.py)）：

| 切点代号 | 抽取位置 | 单元级张量构造与维度 | 归因对象 |
| --- | --- | --- | --- |
| **P0** | `frontend`（共享前端，预归一化前） | `(20, 60, 2, 256)` 沿 60 chunk 求均值后拼接双通道 → **`512` 维** | `ForecastAuxiliary` 唯一直接注入梯度的共享前端 |
| **P1** | `backbone fused`（主干融合输出） | `(20, 2, 60, 448)` 沿 60 chunk 求均值后拼接双通道 → **`896` 维** | Fast/Slow Mamba + FIFO8 连续时序主干 |
| **P2** | `encoded = st_head.readout(tokens)` | 原案“时序模块前”，`StreamContextHead` 输入 → **`256` 维** | `STHead`（`12,000 → 256`）空间时间压缩瓶颈 |
| **P3** | `context.norm(x)` | 原案“最终分类层前”，`context.out` 输入 → **`256` 维** | 2 层因果 Mamba `StreamContextHead` |
| **OrigOut** | `context.out(context.norm(x))` | 检查点原 5 类 logits / softmax 概率（无拟合） | 最终 `Linear(256, 5)` 分类层与训练损失口径 |

### 线性探针规格（纯 CPU）
- **标准化**：每维特征仅用 FIT 侧（640 单元）的 FP64 均值与标准差（`ddof=0`，下限 `1e-6`）做 z-score，严禁使用 EVAL 侧统计。
- **主探针（`Probe5`，同构 5 类线性分类器）**：`LogisticRegression(penalty="l2", solver="lbfgs", max_iter=2000, class_weight=None, random_state=0)`，正则强度 `C ∈ {1e-3, 1e-2, 1e-1, 1.0, 10.0}` 仅在 8 名 FIT 受试者内按受试者分组 4 折交叉验证选优（最大化合并 5 类 macro-F1），选定后在全部 8 名 FIT 受试者上重拟合一次并在 EVAL 侧评测。与 `context.out` 保持严格同构（无类别重加权、5 类 softmax）。
- **辅助探针（`ProbeBin`，二分类 N1 线性上界）**：同规格二分类 L2 逻辑回归（N1 vs 其余，`class_weight=None`），同网格在 FIT 内按受试者分组 4 折 CV 选优（最大化 N1 AP），用于衡量该层特征的线性可分性上界，**不直接替代 `Probe5` 判定分期头归因**。
- **对称性复核（0 额外 GPU 前向）**：交换 FIT 与 EVAL 角色执行一次 2 折受试者交叉拟合，合并报告全部 16 人（1,280 单元、222 N1、1,058 non-N1）的跨受试者外推指标，检验结论不依赖于单次 8/8 划分。
- **输出层权重几何（0 额外前向）**：导出三份检查点 `context.out.weight`（`5×256`）与 `bias`（`5`）的逐类 L2 范数、偏置值及 N1 行向量与 W / N2 / N3 / REM 行向量的余弦相似度。

### 评测指标
主评估（8 名 EVAL 受试者合并 + 逐受试者）与 16 人对称复核均报告：
1. **核心排序指标**：`N1 对清醒 AP`、`整体 N1 AP`、`N1 对 REM AP`、`N1 对 N2 AP`（均沿用 [N1 逐人诊断](evidence/formal-seed1-lowweight-epoch5/N1_SUBJECT_DIAGNOSTIC_REVIEW.md) 口径）；
2. **先验无关对照指标**：`整体 N1 AUROC`、`N1 对清醒 AUROC`；
3. **固定误报率召回**：合并 `FPR ≤ 2%` 与 `FPR ≤ 5%` 时的 N1 召回（548 负例下分别对应最多 10 / 27 个误报），逐受试者报 `FPR ≤ 5%` 召回（每人 60–75 负例，最多 3 个误报）；
4. **整体分期指标**：5 类 `macro-F1` 与 `N1 F1`（用于确认 `Probe5` 在五类任务上未以牺牲他类为代价换取 N1）。

---

## 4. 预算、隔离与日志合同

| 资源项 | 硬上限 | 说明 |
| --- | ---: | --- |
| 锁定信号与标签窗 | **64 窗**（31 条记录） | 只读挂载，仅含上述 31 条记录的 `X.npy` 与 `y.npy` |
| 模型前向次数 | **192 次**（3 检查点 × 64 窗） | 全程 `torch.no_grad()`、`eval()`，0 反传 |
| 梯度求值 / 优化器更新 | **0 / 0** | 测量前后核对全部参数与缓冲区 SHA-256 不变 |
| 正式验证 / test 调用 | **0 / 0** | 不挂载任何 fold0 val 或 test 记录 |
| CPU 探针拟合 | **24 次主拟合 + 24 次对称复核** | 每切点 2 探针 × 4 切点 × 3 检查点（含 FIT 内部 CV） |
| 尝试次数 / 自动重试 | **1 次 / 0** | WSL UID 999 只读隔离服务，限时 600 s，单次 GPU 耗时预计 < 60 s |

- **W&B 离线记录**：仅在无外网隔离服务内记录纯标量汇总表（3 检查点 × 5 位置 [P0/P1/P2/P3/OrigOut] × 2 探针的 `n1_ap`、`n1_vs_wake_ap`、`n1_vs_rem_ap`、`n1_auroc`、`recall_fpr2`、`recall_fpr5`、`macro_f1` 及相对 `OrigOut` 和 `seed0_anchor` 的差值），不记录原始 EEG、标签或特征张量，结算后用 `wandb leet inspect` 读回复核。
- **归档目录**：新开独立归档 `experiments/m1/evidence/frozen-readout-n1/`，保存 `selection.json`、`checkpoint-contract.json`、`result.json`、`probe-metrics.json`、`head-geometry.json`、`host-exit.json`、`wandb-final.json`、`sha256.json` 与 `REVIEW.md`。

---

## 5. 预登记分层归因与唯一候选改动决策树

核心比较围绕两组量展开（以 `Probe5` 为主、以主 EVAL 8 人为主口径、16 人交叉拟合做方向复核）：
- **同模型头恢复量**：`Δ_head(m) = Probe5(m, P3) − OrigOut(m)`；
- **层间跨步变化**：`Δ_step(m, A→B) = Probe5(m, B) − Probe5(m, A)`；
- **相对健康锚点缺口**：`Gap(m, L) = Metric(seed0_anchor, L) − Metric(m, L)`（其中 `m ∈ {seed1_orig, seed1_low}`）。

| 情形 | 预登记触发条件（需在 `seed1_orig` 与 `seed1_low` 上方向一致，主 EVAL 至少 **6/8** 人同向且 16 人复核不反转） | 归因定位 | 锁定的唯一候选改动方向 |
| --- | --- | --- | --- |
| **A** | `Δ_head` 在 `N1 对清醒 AP` 与 `整体 N1 AP` 均 ≥ `+0.03` 且 `FPR≤5% 召回` ≥ `+3 pp`，**同时**该恢复量明显大于 `seed0_anchor` 的 `Δ_head`（差值 ≥ `+0.02`），且 `Probe5(P3)` 显著缩窄相对 `seed0_anchor` 的缺口 | 最终分类层 `context.out` / 输出损失校准问题 | **分期输出头或分类损失侧**（如消融 `label_smoothing=0.1` 或调整 `context.out` 学习率/正则），不改主干与辅助目标 |
| **B** | 不满足情形 A；但 `Δ_step(P2→P3)` 出现明显下降（`N1 AP` 或 `N1 对清醒 AP` ≤ `−0.03`），或相对 `seed0_anchor` 的缺口在 `P2→P3` 段骤增 ≥ `+0.03` | `StreamContextHead`（2 层因果 Mamba 时序头）退化 | **序列头侧**（如调整 `StreamContextHead` dropout / 残差尺度 / 学习率），不改前端与主干 |
| **C** | 不满足 A/B；`P0` 相对 `seed0_anchor` 缺口较小（`< 0.02`），但在 `P0→P1` 或 `P1→P2` 段缺口骤增 ≥ `+0.03` | 主干时序（`P0→P1`）或 `STHead` 压缩瓶颈（`P1→P2`）退化 | 按具体断崖二选一：断在 `P1→P2` 检查 `STHead` 瓶颈/dropout；断在 `P0→P1` 检查主干与辅助更新耦合 |
| **D** | `P0` 共享前端上 `Gap(m, P0)` 已 ≥ `+0.03`（`N1 对清醒 AP` 或 `整体 N1 AP`），且后续 P1/P2/P3 未继续放大缺口 | 共享前端表征本身受损（`ForecastAuxiliary` 直击层） | **辅助目标配方侧**（如独立投影/减弱对前端低层的回传或缩短预测跨度），再决定是否值得复验 |
| **E** | `OrigOut` 与 P0～P3 上，seed 1 与 `seed0_anchor` 在训练池 16 人内差异均 `< 0.02` 或跨人方向混杂 | 训练池内表征未崩塌，问题主要是**未见受试者跨人泛化波动** | **不强行改层**；先决定是否对已观察过的 fold0 验证 6 人做一次零调参只读特征回测（`test_calls=0`），或记为 M1-2 种子泛化不稳结论 |

---

## 6. 暂停边界与放行前核对清单

- **本计划尚未执行**，等待明确放行授权后才编写/挂载脚本并在 WSL 隔离服务中运行。
- 放行范围**严格限定为本文件第 1–4 节所述 192 次冻结前向诊断**；fold1 正式训练（8,650 步）、第 6–20 轮续跑及正式 test 均保持暂停。
