# DualRep_Dual 研究总纲

> **文档定位**：本文件是 DualRep 论文研究的**活态总纲（Living Research Charter）**，仅维护研究定位、竞品坐标、论文逻辑、分阶段路线与收束结论、以及科研红线与 Skills 协同准则。各版本详细方案、训练命令与完整实验结果归档于 `experiments_vN/`；通用工程操作归档于独立指南（[qualitative_viewer_guide.md](qualitative_viewer_guide.md)、[video_extraction.md](video_extraction.md)）；原理与指标科普沉淀于 `Notes/`。

**最后更新**：2026-12-10（V1 全面收束；合并旧 V2 进新版 V2 置信度主闭环；拆出 Viewer 操作指南）  
**命名约定**：**DualGS** = 仓库原版训练基线（根目录源码只读不动）；**DualRep** = 本文研究方案；**DualRep_Dual** = 基于 DualGS 底座的实验包；**ftgspp** = `FreeTimeGSPlusPlus` 自由时域基线。

---

## 1. 研究定位、核心故事与最新 Idea 评估

- **论文类型**：**Technical Paper — Novel Method**（目标投稿：**ACM MM 2027**）。Method 为全篇最重章节；V1 建立的独立 3D 几何评测协议作为实验严谨性亮点融入 Evaluation，不扩写为 Benchmark 论文（防范 F8 范围失焦）。
- **一句话核心故事**：面向稀疏多视角动态场景（4–8 机位），将持久化追踪的 Joints 运动骨架与跨帧共享的时域 Skins 外观层相结合，并引入基于**多视角光线投影几何信息矩阵 $H^{\text{geom}}$** 的统一观测置信度，在弱观测与遮挡区域同步抑制一阶段轨迹漂移、各向异性地松弛二阶段绑定约束并结合死槽位回收，实现稀疏 2D NVS 与 3D 几何一致性双优。
- **当前 Idea 评估结论（2026-12-10，基于 V1 全量实测重评）**：**Accept with Revisions**（底层双层表征已获实测强支撑，V2 方向性 $H^{\text{geom}}$ 置信度机制待受控归因消融与跨数据集验证）。
  - **五维雷达**：Higher **8/10**（实测 + V2 机理）、Stronger **8/10**（10/10 视角 3D 一致性与浮影优势 + V2 置信度）、Faster/紧凑性 **7/10**（76× 帧图元精简，待开启 Relocation 释放 45% 死槽位）、Cheaper **7/10**（71→8→4 视角采集成本骤降）、Broader **5/10**（当前仅单场景，V2 后期跨数据集补齐）。
  - **论文主推叙事**：聚焦 **Higher + Stronger** 讲扎实的方法故事，不硬拔高为“范式革命”。

---

## 2. 2026 竞品版图与差异化坐标

| 竞品方法 | 来源 / 年份 | 核心机制 | 与 DualRep 的精确差异轴 |
| :--- | :--- | :--- | :--- |
| **DualGS** | SIGGRAPH Asia 2024 (`arXiv:2409.08353`) | 密集多视角 Joints + 逐帧独立 Skins（面向压缩） | **稀疏设定 + 共享时域 Skins + 置信度**：用 120k 共享时域 Skins 替代逐帧 9.18M 帧图元，面向稀疏视角引入几何置信度。 |
| **FreeTimeGS++** | `arXiv:2605.03337` (2026.05) | 自由 4D 高斯 + 速度模型 + 边际门控 | **持久运动骨架**：无铰接运动先验（实测存活常驻门控仅 ~3.4%、约 6 帧接力）；DualRep 依托 Joints 实现 2.0–2.5× 单帧有效细图元与显著更低浮影。 |
| **4C4D** | CVPR 2026 (`arXiv:2604.04063`) | 4 相机稀疏 4DGS；不透明度神经衰减 + MASt3R 初始化 | **跨层方向性置信度**：4C4D 通过全局不透明度衰减平衡几何与外观梯度，无双层骨架与基于多视角光线秩亏方向 $H^{\text{geom}}$ 的局部绑定调控。 |
| **Multi4D** | `arXiv:2606.22197` (2026.06) | 静态 / 持久动态 / 瞬态三层竞争分配 | **显式运动图 + 置信度解耦**：非并行残差竞争，而是显式 Stage-1 运动骨架驱动 Stage-2 局部锚点并按方向性可观测度调控继承强度。 |
| **USplat4D** | `arXiv:2510.12768` (2025.10) | **单目** 4DGS 不确定性引导运动传播 | **多视角几何秩亏建模**：单目无多视角光线三角化几何；$H^{\text{geom}}$ 直接刻画稀疏标定多视角下的 3D 方向性观测强度。 |
| **D²-4DGS** (`2608.01588`) / **Fisher-GS** (`2606.20842`) / **Foresight** (`2611.05645`) | arXiv 2026 | 外部单目深度先验 / **静态**稀疏 Fisher 引导 / **训练后**误差估计 | **无外部深度域偏移 + 动态双层在线耦合**：将方向性几何 Fisher 信息从静态 3DGS 拓展至动态双层追踪与跨层绑定，在线指导优化。 |

---

## 3. 论文逻辑链与贡献成熟度

| 研究缺口与技术难点 | 方法模块与核心贡献 | 当前证据状态 |
| :--- | :--- | :---: |
| 稀疏动态 4DGS 中，自由时域基元因匀速假设碎片化（~6 帧接力、浮影多），而逐帧双层表示冗余大且易过拟合。 | **§3.1 持久化 Joints + 共享时域 Skins 双层表征**：由 Joints 承担非线性铰接运动，使固定预算共享 Skins 跨帧持久复用，单帧有效细图元倍增（2.0–2.5×）。 | **✅ V1 已实证**（`dense` / `ring8` / 缺口 2 `ring4`） |
| 稀疏视角下 Stage-1 在弱观测区易产生低秩漂浮与单视角飞点，拖累后续全部帧。 | **§3.2 Stage-1 几何观测置信度 $H^{\text{geom}}$ 稳健追踪**：利用 3×3 解析多视角光线 Fisher 矩阵门控速度外推、非对称 ARAP 与飞点抑制，降低对重型预训练初始化的依赖。 | **🟡 待 V2 验证**（V1 已定位精确痛点） |
| Stage-2 均匀硬位移约束在骨架误差区锁死纠偏（尾部深度与前景 PSNR 受损），且无回收机制浪费近半槽位。 | **§3.3 Stage-2 置信度解耦绑定、方向性残差松弛与死槽位回收**：高置信区强绑定保 3D 一致性，低置信区沿 $(I_3 - \hat{H}^{\text{geom}})$ 弱观测方向受控松弛，结合 Relocation 回收 ~45% 死亡预算。 | **🟡 待 V2 验证**（V1 已锁定 `FG PSNR -0.31 dB` 与 `P90` 靶心） |

---

## 4. 新版实验路线图与阶段收束记录（V1 → V2 → V3）

> **版本编号修订说明（2026-12-10）**：原 V2 的 `ftgspp` 稀疏对照已在 V1 + 缺口 1 + 缺口 2 中提前完成，原 V2 的 H2/H3 因果消融体量轻，直接收编进**新版 V2（原 V3 置信度主闭环）**；原可选拓展 V4（Skins → Joints 反向优化）顺延为**新版 V3**，并将原歧义的 `H4` 明确拆分为 **H4（置信度正向收益）** 与 **H5（反向优化拓展）**。

### V1 · 双层表征回归与稀疏基线闭环（**已收束 ✅**）
- **覆盖假设**：**H0**（密集映射回归）与 **H1**（稀疏 Joints 结构与双层表征潜力），叠加**缺口 1**（独立 3D 几何评测）与**缺口 2**（`ring4` 训练视角 RoMa 初始化对齐）。
- **核心收束结论**（完整数据与严谨性复核见 [experiment_execution_v1.md](experiments_v1/docs/experiment_execution_v1.md) 与 [eval/results.md](../../output/DualRep_Dual/actor4_bass_v1_074_115/eval/results.md)）：
  1. **H0 决定性通过**：`dense` 上 `A` 以 120k 共享图元追平逐帧 9.18M 图元 `DualGS`（`-0.006 dB`），同预算领先 `ftgspp_dense` `+0.90 dB`，且 3D 多视角自洽性全组最优（`Best-2 = 0.31 cm`、`Ghost = 0.18%`）。
  2. **H1 与缺口 1/2 坐实稀疏优势**：`ring8` 逆风冷启动下 `A_ring8` 在 **10/10 留出视角** `Best-2`（`0.55 vs 0.62 cm`）与 `Ghost%`（`0.26% vs 0.62%`）胜过 `ftgspp_ring8`；`ring4` 缺口 2 对齐训练视角 RoMa 初始化后，`A_roma_ring4`（仍无 LPIPS loss、无 relocation）在 PSNR（`+0.65 dB`, 10/10）、LPIPS（`-0.0042`, 8/10）、Sil IoU（`+1.49 pp`）、`Best-2`（`0.97 vs 1.17 cm`, 10/10）和 `vs 共识`（`1.64 vs 1.83 cm`, 8/10）上全面反超 `ftgspp_ring4`。
  3. **据此修订的关键认知与假设**：
     - **修正 Stage-1 角色定位**：裸 `joints` 点云（8.6k–15.4k）本身并非高精度表面，其价值在于提供跨帧运动与多视角结构锚点，驱动二阶段实现 2.0–2.5× 单帧有效容量与高 3D 一致性。
     - **明确 V2 三大定量靶心**：① Stage-1 弱观测单视角飞点（随机冷启动 `ring8` 4.8% / `ring4` 7.7%）；② Stage-2 全局硬半径 `0.25 * spacing` 锁死局部纠偏（导致 `A_roma_ring4` 仍有 `FG PSNR -0.31 dB` 与 `vs 共识 P90 9.36 vs 8.07 cm` 尾部差距）；③ 关闭 relocation 导致 43%–49% 槽位死亡浪费且拖慢训练。
     - **界定 `arc4` 边界**：79° 窄弧 + 头脚视锥裁切触发 `utils/graph_utils.py:39-40` float32 下溢 `NaN`，确立“均匀覆盖与完整共视优先于机位数量”的边界前提，不纳入主线优化（V2 在副本中顺手补除零护栏）。

### V2 · 统一几何置信度主方法与完整论文实验（**下一阶段主攻 🟡**）
- **核心目标**：完成面向 ACM MM 2027 投稿的主方法闭环与全部核心消融。
- **阶段一（在 `Actor4 Bass` 上跑通主方法闭环与归因消融）**：
  1. **方法模块**：Stage-1 $H^{\text{geom}}$ 置信度追踪与去飞点 + Stage-2 置信度解耦绑定/方向性残差松弛 + 死槽位 Relocation（同步在正式对照中对齐 `LPIPS` 感知损失口径）。
  2. **核心归因消融（H4，每次只改一个变量）**：在随机初始化与 RoMa 初始化两条线上，依次剥离 `V1 A` → `+ Relocation` → `+ LPIPS` → `+ 简单标量可见性/残差置信度` → **`+ 方向性 H^geom 置信度（Stage-1 / Stage-2）`**，确保核心增益严格归因于 $H^{\text{geom}}$。
  3. **配套因果消融（H3 与 H2，主方法跑通后收尾补齐，不阻塞主线研发）**：
     - **H3（防“仅初始化红利”质疑）**：同骨架同种子下对比 `Seed-only`（仅播种、训练期解绑自由优化）vs `A0`（固定邻居）vs `A`（动态邻居）vs `V2-Confidence`。
     - **H2（1 行开关对照）**：同架构 120k 共享 Skins 下对比 `w/o Temporal Opacity`（关闭整个时间窗模块、强制常驻）vs 保留时间窗模块（无需拆分门控与时间窗）。
- **阶段二（跨数据集泛化与 2026 SOTA 主表）**：
  - 冻结 V2 方法与超参后，扩展至 **1–2 个公开带背景多视角数据集**（首选 `Neural3DV / Plenoptic Video` 4/8 视角稀疏划分，直接对齐 `4C4D` / `FTGS++` 协议）+ **1 段大形变/强遮挡序列**（本地 `data/DanceSmash` 或 `HiFi4G`，充分检验 `A vs A0` 与遮挡解耦）。
  - 正式基线表覆盖至少 4–5 类代表方法：**DualGS**、**FreeTimeGS++**、**4C4D (CVPR 2026)**、**SC-GS / 4DGS**，并汇报单卡训练耗时、FPS、峰值 VRAM 与存储体积。

### V3 · 双向闭环拓展：Skins → Joints 反向置信度优化（**可选进阶 ⚪**）
- **覆盖假设**：**H5**（利用 Stage-2 高置信 Skins 残差与观测证据反向修正 Stage-1 Joints 轨迹与局部拓扑）。
- **策略**：在 V2 代码与归档接口中预留双向扩展钩子；仅当 V2 主方法已稳定达标 ACM MM 2027 投稿要求且有充足时间时再启动，不阻塞 V2 主闭环。

---

## 5. 科研纪律、评测红线与 Skills 协同路由

所有实验与代码工作无条件服从仓库根目录 [AGENTS.md](../../AGENTS.md) 中的 **6 条硬科研红线**（真实溯源禁造假、异常必报不掩盖、评测口径锁定禁刷分、严格归因披露变量、防泄漏防循环论证、原 DuoGS 源码只读隔离）。

### 本课题专项评测原则
- **统一光栅化与留出隔离**：同一对比表所有方法共享相同训练/留出机位、帧范围、分辨率与光栅化评测口径；`heldout` 机位严禁参与初始化（含 RoMa 匹配）或调参。
- **2D + 3D 联合举证**：固定报告留出视角 `PSNR`、`前景 PSNR`、`SSIM`、`LPIPS (AlexNet)`、`Silhouette IoU (Prec/Rec)`，并配独立 3D 几何指标（无参考多视角深度重投影 `Best-2 / Front >2 cm / Ghost%` + 跨架构密集共识参考 `vs 共识 med/P90 + 覆盖率`；指标原理与实现细节见 [Notes/3d_geometry_evaluation_metrics.md](../../Notes/3d_geometry_evaluation_metrics.md)）。
- **全量有效样本审查**：汇总表必须核验全量 `(frame, camera)` 完整无 `NaN`，参考行明确标注 `(ref)`，关键改进配逐机位胜率与误差可视化图。

### 推荐 Skills 协同分工
| 工作环节 | 推荐调用 Skills | 核心用途 |
| :--- | :--- | :--- |
| 选题定位、竞品差异与风险体检 | `idea-evaluator` · `3dgs-method-compare` · `3dgs-paper-reader` | 核查 2025–2026 新文献、五维强弱项与致命缺陷防御 |
| V2/V3 实验矩阵、基线与消融设计 | `3dgs-experiment-planner` · `research-expert-team` | 对齐顶会数据集/基线/效率口径与审稿人反驳预案 |
| 核心算法/评估代码实现与独立盲审 | `codex-collab` · `3dgs-code-reviewer` | 委托实现 + 2+1 独立审查，拦截静默几何/数值/梯度 bug |
| 训练发散、NaN、OOM 与浮影排查 | `3dgs-training-debugger` | 快速定位 3DGS/4DGS 运行时异常根因 |

---

## 6. 文档、脚本与操作指南索引

每轮实验统一按 `plans/DualRep_Dual/experiments_vN/{docs,scripts}/` 组织：

- **全局操作指南（`plans/DualRep_Dual/`）**：[qualitative_viewer_guide.md](qualitative_viewer_guide.md)（SuperSplat / Dynamic SIBR / ftgspp PLY 导出） · [video_extraction.md](video_extraction.md)（多机位视频抽帧与掩码）
- **知识科普与方法笔记（`Notes/`）**：[3d_geometry_evaluation_metrics.md](../../Notes/3d_geometry_evaluation_metrics.md)（3D 几何评测指标详解）
- **V1 归档（`experiments_v1/`）**：
  - 文档：[experiment_execution_v1.md](experiments_v1/docs/experiment_execution_v1.md)（真实执行与论文参考结论） · [actor4_bass_h0_h1_v1.md](experiments_v1/docs/actor4_bass_h0_h1_v1.md)（实验设定与命令） · [plan_train_v1.md](experiments_v1/docs/plan_train_v1.md)（两阶段训练设计） · [implementation_v1.md](experiments_v1/docs/implementation_v1.md)（代码改动与恢复索引 `V1-Cxxx`） · [review_v1.md](experiments_v1/docs/review_v1.md)
  - 脚本：[experiments_v1/scripts/](experiments_v1/scripts/)（`actor4_bass_v1.py`、`eval_v1_geometry.py`、`prepare_roma_stage1_init.py`、`export_ftgspp_ply.py`、`run_actor4_bass_v1.ps1`、`run_gap2_roma_init.ps1`）
  - 结果：[eval/results.md](../../output/DualRep_Dual/actor4_bass_v1_074_115/eval/results.md)
- **V2 规划（待建）**：`plans/DualRep_Dual/experiments_v2/{docs,scripts}/`
- **仓库约定**：[根目录 AGENTS.md](../../AGENTS.md) · [DualRep_Dual/AGENTS.md](../../DualRep_Dual/AGENTS.md) · [utils/AGENTS.md](../../utils/AGENTS.md)
