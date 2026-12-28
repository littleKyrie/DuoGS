# DualRep_Dual 研究总纲

> **2026-12-28 · V2-D011（Actor4 结果）**　[负责人报告与下一步优先级](experiments_v2/docs/results_v2.md)：已完成 6 组 Motion、7 组 Binding 的内部开发评分。方向干预实有触发，但未稳定胜过强标量和错向；真实 3D 与跨场景证据不足。不冻结为主方法，不进入 V3，也没有启动下一轮长训练。

**2026-12-16 修订**　目标为 ACM MM 2027 Technical Paper（Novel Method）。V1 已收束，V2 与 V3 尚待验证。本文维护科学问题、证据、版本边界与进度。详细推导、命令、改动记录及实验结果分别归档至 `experiments_vN/`。

**命名**　DualGS 指仓库原版基线，DualRep 指研究方案，DualRep_Dual 指本仓库实验包，ftgspp 指本地 FreeTimeGS++ 对照。Stage-1 Joints 与 Stage-2 Skins 是训练阶段，V2、V3、V4 是研究版本。

**V2-D004（2026-12-18）**：本轮先做 Actor4 ring4 内部开发。MV-Kubric 独立三维真值验证暂停作为前置条件，H4a 维持未验证；不降低评分门限。画质、局部位移和渲染敏感性不能替代真实轨迹与表面证据。

## 1. 研究定位与投稿目标

在 4–8 台同步标定相机下，同一局部沿不同方向的几何可靠性可能相差很大。研究首先检验能否据此改善运动外推和局部绑定，再检验持久运动对应能否把其他时刻的有效观测传递到当前欠约束方向。

**预期主稿为 V2 + V3，V2 单独保留完整证据链。** 追求新视角合成（NVS）与几何共同改善。若 NVS 满足预先确定的非劣标准，独立几何证据跨场景改善且方向贡献可归因，也支持独立成稿。V4 默认留到投稿后。没有实验证据时不预设投稿结论。

## 2. 相关工作与必要对照

| 工作 | 已有机制 | 本研究要回答的问题 |
|---|---|---|
| [DualGS](https://arxiv.org/abs/2409.08353) 与 [FreeTimeGS++](https://arxiv.org/abs/2605.03337) | 持久运动驱动与自由时域表达 | 共享 Skins 的持续驱动能否超越仅播种，何处会放大骨架误差？ |
| [4C4D](https://arxiv.org/abs/2604.04063) | 稀疏相机、学习式不透明度衰减与选择 | 在相同稀疏输入下，方向控制能否改善前景及几何尾部？ |
| [Multi4D](https://arxiv.org/abs/2606.22197) | 静态、持久动态与瞬态基元竞争解释残差 | 显式跨层运动绑定在稀疏设置下的收益和代价是什么？ |
| [USplat4D](https://arxiv.org/html/2510.12768v3) | 单目渲染贡献方差、相机轴各向异性与可信运动图 | 同图和同预算下，实际多视角光线布局能否超越相机轴先验与邻居传播？ |
| [4DSurf](https://arxiv.org/abs/2603.28064) 与 [GC-4DGS](https://arxiv.org/abs/2511.23044) | 动态表面约束、时空深度一致性 | 跨时刻校正的增益是否来自当前缺失方向上的互补观测？ |

已有工作包含混合表示、各向异性不确定性和时空几何传播。拟验证的贡献是利用同一多视角可观测性定义控制持久追踪、跨层纠偏和跨时观测选择。其他查新线索保留 [D²-4DGS](https://arxiv.org/abs/2608.01588)、[2606.20842](https://arxiv.org/abs/2606.20842)、[2611.05645](https://arxiv.org/abs/2611.05645)，投稿前复核版本和任务边界。

## 3. 论文逻辑与证据边界

| 假设 | 决定性证据 | 应当收缩结论的情形 |
|---|---|---|
| V1 · H0/H1 双层表示具有潜力 | 密集回归、稀疏对照、初始化核对及多种几何指标 | 单场景结果无法确认普适优势，不能证明置信度有效 |
| V2 · H4 真实方向有额外价值 | 固定可见数后弱轴预测误差，在同谱错向、等迹标量及强先验对照上有独立收益 | 若只有回收、感知损失或标量有效，撤回方向性主张 |
| V2 · H3/H2 持续绑定及时间窗有价值 | 分离播种、邻居、半径和时间激活 | 若收益仅来自初始化，明确披露 |
| V3 · H6 其他时刻补足弱观测方向 | 已知遮挡真值、真实重现区域以及错误对应负对照 | 若只改善时间平滑度，不能声称恢复几何 |
| V4 · H5 反向反馈 | 固定正向模型后独立验证 Skins 回写收益 | 当前只保留接口 |

## 4. 分版本路线与收束记录

沿用 2026-12-10 已归档的假设编号。原 V3 的反向反馈顺延至 V4，继续使用 H5。新增 V3 使用 H6。V1 记录保持封存。

### V1 · 已完成的回归与稀疏验证

见 [执行记录](experiments_v1/docs/experiment_execution_v1.md) 和 [全量表及原始 CSV 索引](../../output/DualRep_Dual/actor4_bass_v1_074_115/eval/results.md)。Actor4 Bass 第 74–115 帧，10 台留出机位共 420 个帧机位对。dense 支持共享时域表示的可行性，ring8 的自洽性与浮影表现支持继续研究。下表为 ring4 的本地结果，首帧训练机位 RoMa 点云已对齐，后续运动先验及训练配方仍须区分。

| 方法 | PSNR ↑ | 前景 PSNR ↑ | LPIPS ↓ | Best-2 cm ↓ | 共识中位 / P90 cm ↓ | 覆盖 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| A_roma_ring4 | 24.1348 | 18.3878 | 0.0722 | 0.97 | 1.64 / 9.36 | 98.17% |
| ftgspp_ring4 | 23.4843 | 18.6957 | 0.0764 | 1.17 | 1.83 / 8.07 | 98.77% |

全图 PSNR 与前景走势相反，共识深度中位数较好而尾部较差。Joints 是运动锚点，其渲染深度无法直接证明跟踪精度。前景差距可能涉及半径、尺度、错误绑定、遮挡或时间窗，需逐项检验。低活跃槽位比例也不能直接换算为加速比。arc4 的视锥裁切、窄弧及孤立邻域数值故障保留为失败案例。

### V2 · 单帧方向可观测性与正向双层优化

**边界。** 允许逐帧历史、速度、ARAP、持续 ID 和原有时域窗口。邻帧观测形成新纠偏目标归入 V3。禁止 Skins 回写 Joints。

**M1 观测与诊断。** 用训练机位有效贡献定义非负权重，单位光线为 $u_v$。分别保存观测总量 $S=\sum_v w_v$、有效机位数、残差和方向矩阵。有支持时定义

$$
H=\sum_v w_v(I-u_vu_v^\top),\quad M=H/S,\quad
F=M(M+\tau I)^{-1},\quad W=I-F,\quad \tau>0.
$$

该矩阵是几何可观测性代理。只有在明确角噪声与距离加权等条件后才解释为光线 Fisher 信息。空支持显式回退，不对原始秩亏矩阵求逆。按可见数分层，比较强弱轴误差和同谱错向。在训练内遮挡或合成数据中量化可能恢复区域承担的误差份额。

**M2 Joints。** 用 $\bar v+qrF(v-\bar v)$ 融合可信邻域与自身速度，$q,r$ 分别表示支持与残差可靠度。对比等迹门控，检验单视角保守回退、非对称 ARAP、飞点及速度尾部。位置观测只能近似运动精度，需排查前后帧误差和邻域跨物体传播。仅在实验包副本修复孤立图行下溢，单列安全基线。

**M3 Skins。** 固定 Joints 归档，保留局部锚点与共享偏移。对比原半径、均匀放宽、标量绑定、方向性正则和受支持的方向松弛。候选 $B=W_JF_SW_J$ 在两层归一化信息相同时最大特征响应为 $4/27$。记录真实触发率、饱和轴、位移及梯度。若骨架和外观均无支持，限制漂移。先查尺度与遮挡，再判断是否需要增加自由度。

**M4 工程与归因。** 固定槽位预算，逐项引入局部锚点 Relocation 和训练 LPIPS。核验重定位后 owner、局部参数、时间窗、优化器状态与恢复一致性。死亡判定跨时间窗统计，避免误回收暂时不可见的槽位。

- **H4** 从 V1 A、安全修复、回收、LPIPS、简单可见性与残差标量逐级推进。几何谱标量记 G，真方向记 D，按 Joints/Skins 顺序组成 GG、DG、GD、DD。逐边成对比较，加入同谱错向。另设 USplat4D 启发的贡献方差、相机轴先验与多机位精度融合，明确标注适配版。若退化后与光线投影等价，报告等价条件。
- **H3** 同骨架同种子比较 Seed-only、A0 固定邻居、A 动态邻居、A-Unbounded 去硬界和 V2-Confidence。**H2** 关闭整个时间不透明度窗，强制常驻并冻结无效参数和相关正则。
- **进入 V3 的条件** 至少一层方向机制在开发集优于强标量和错向，公开数据流程可用，且邻帧有可信补充的区域承担可观误差。若未满足，优先巩固 V2，保留负结果。

### V3 · H6 跨时刻互补观测与局部几何恢复

先冻结 V2，在独立副本做解析恢复。以持久局部对应和相对旋转近似运动雅可比 $J_{t\to k}$。估计其他时刻对当前弱子空间的补充

$$
H_{\mathrm{add},t}=\sum_{k\ne t}\omega_{tk}J_{t\to k}^{\top}H_kJ_{t\to k}.
$$

信息量增加不直接给出位置。令 $P_t$ 投影到当前弱方向，$r_k$ 为邻帧训练观测残差，$A_k$ 为其位置导数。以可信度和运动传递误差调整权重，求解有界修正 $P_t\Delta x$。

$$
\min_{\Delta x}\sum_{k\ne t}\omega_{tk}
\|r_k+A_kJ_{t\to k}P_t\Delta x\|_{\Omega_k}^2+\lambda\|\Delta x\|^2.
$$

优先使用独立邻域估计运动，避免错误点回投自身。先比较已知运动与估计运动，再分开验证 Joints 修正和固定骨架下的 Skins 纠偏。全窗均弱、错配、拓扑突变时回退。使用未来帧的版本称为离线恢复，预测结论须另做仅历史输入的实验。

依次对比冻结 V2、普通平滑、可信邻居传播、等强度跨帧融合、真方向融合及可信度筛选。以重复当前帧、错误对应和打乱方向作负对照。分别报告可靠区、可恢复区和持续不可见区。仅在真实恢复误差降低、可靠区域稳定且跨场景可重复时纳入主稿。

### V4 · H5 可选反馈

预留帧号、稳定 ID、坐标系、局部映射、观测矩阵、残差、版本和来源字段。Skins 反向修正 Joints 需独立立项验证，默认投稿后启动。

### 数据、评测与大致进度

| 时段 | 主要成果 |
|---|---|
| 2026 年 12 月至 2027 年 1 月底 | Actor4 Bass dense / ring8 / ring4，区分随机与训练相机 RoMa 初始化。完成 V2 核心归因，启动公开基线并诊断跨时互补性 |
| 2 月 | 冻结 V2，推进公开多场景验证及 V3 解析恢复。若 V2 证据不足，优先修复并缩减 V3 |
| 3 月上旬 | 锁定方法与评测协议，完成主表、复验、效率统计及失败分析 |
| 3 月中下旬 | 完成论文、图表和补充材料。内部节奏随官方日期调整 |

公开带背景主表优先 Neural 3D Video（DyNeRF / Plenoptic Video，同一数据只计一次），对齐 [4C4D 官方划分](https://github.com/yangzf-1023/4C4D) 的四视角任务，八视角为自定义扩展。追加 DanceSmash 或 HiFi4G 检验大形变与遮挡。优先对比 DualGS、FreeTimeGS++、4C4D、Multi4D，按资源补 SC-GS 或 4DGS。区分原生训练配方与共同初始化，审计首帧和逐帧点云、背景、颜色校正、图元预算、训练损失与预处理成本。

开发仅用训练内拆分，重新计算初始化和归一化。冻结前写明 NVS 非劣界、几何主指标与覆盖保护条件，按场景配对报告不确定性。Best-2 和密集共识是代理指标，另用合成真值或独立标注轨迹检验。无前景标注时明确不可用。统一硬件记录预处理、两阶段和端到端耗时、FPS、峰值 VRAM、部署体积与训练归档体积。

---

## 5. 科研纪律、评测红线与 Skills 协同路由

所有实验与代码工作无条件服从仓库根目录 [AGENTS.md](../../AGENTS.md) 中的 **6 条硬科研红线**（真实溯源禁造假、异常必报不掩盖、评测口径锁定禁刷分、严格归因披露变量、防泄漏防循环论证、原 DuoGS 源码只读隔离）。

### 跨版本实验执行方式

2026-12-22 决定，本轮 V2 结束后，后续测试脚本和各版本实验统一执行[仓库工程准则](../../AGENTS.md#experiment-workflow)。批处理从固定提交的独立 Git worktree 加载实验代码和配置，直接共用本机主仓库的 `.venv`。算法提供可独立执行和续训的单项入口，评测负责判断结果是否可比。开发分支可继续演进，失败项可单独补跑。各版本在实施记录中列出该轮的批量入口、单项命令和恢复方法。

2026-12-23 补充，后续正式实验按[固定输出与原地续训约定](../../AGENTS.md#experiment-output)写入主仓库 `./output/DualRep_Dual/vN/`。同一分组多次恢复共用一个目录，分次保留日志，汇总只计一次。本轮已启动的 V2 实验继续使用原路径。见 [V2 目录示例与适用范围](experiments_v2/docs/implementation_v2.md#fixed-output)。

后续长训练由批处理在运行期间监测子进程，异常中断后自动调用单项续训入口。保留手动补跑，不要求系统重启后自动恢复。见 [V2-D008](experiments_v2/docs/implementation_v2.md#batch-auto-resume)。

### 本课题专项评测原则
- **统一光栅化与留出隔离**：同一对比表所有方法共享相同训练/留出机位、帧范围、分辨率与光栅化评测口径；`heldout` 机位严禁参与初始化（含 RoMa 匹配）或调参。
- **2D + 3D 联合举证**：固定报告留出视角 `PSNR`、`前景 PSNR`、`SSIM`、`LPIPS (AlexNet)`、`Silhouette IoU (Prec/Rec)`，并配独立 3D 几何指标（无参考多视角深度重投影 `Best-2 / Front >2 cm / Ghost%` + 跨架构密集共识参考 `vs 共识 med/P90 + 覆盖率`；指标原理与实现细节见 [Notes/3d_geometry_evaluation_metrics.md](../../Notes/3d_geometry_evaluation_metrics.md)）。
- **全量有效样本审查**：汇总表必须核验全量 `(frame, camera)` 完整无 `NaN`，参考行明确标注 `(ref)`，关键改进配逐机位胜率与误差可视化图。

### 推荐 Skills 协同分工
| 工作环节 | 推荐调用 Skills | 核心用途 |
| :--- | :--- | :--- |
| 选题定位、竞品差异与风险体检 | `idea-evaluator` · `3dgs-method-compare` · `3dgs-paper-reader` | 核查 2025–2026 新文献、五维强弱项与致命缺陷防御 |
| V2/V3 实验矩阵、基线与消融设计 | `3dgs-experiment-planner` · `research-expert-team` | 对齐顶会数据集/基线/效率口径与审稿人反驳预案 |
| 核心算法/评估代码实现与独立盲审 | `codex-collab` · `dot-collab` · `3dgs-code-reviewer` | 委托实现 + 2+1 独立审查，拦截静默几何/数值/梯度 bug |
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
- **V2 文档**　项目负责人可先读[实验总览](experiments_v2/docs/overview_v2.md)，了解实验路线、当前进度、假设验证状态与重大决策依据。专项入口为[研究计划](experiments_v2/docs/plan_v2.md)、[数学方法](experiments_v2/docs/method_v2.md)、[实验协议](experiments_v2/docs/experiments_v2.md)和[实现索引](experiments_v2/docs/implementation_v2.md)。
- **V3 归档计划** 在 `experiments_v3/` 单列 H6 的数据划分、对应来源、运动误差与恢复实验。V4 暂不建训练分支。
- **仓库约定**：[根目录 AGENTS.md](../../AGENTS.md) · [DualRep_Dual/AGENTS.md](../../DualRep_Dual/AGENTS.md) · [utils/AGENTS.md](../../utils/AGENTS.md)
