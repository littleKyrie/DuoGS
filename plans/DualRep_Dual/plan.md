# DualRep_Dual 研究总纲

> **2026-12-28 · V3-D001（V2 封版收官与 V3 五天多设备筛选立项）**　[V2 终点报告](experiments_v2/docs/results_v2.md) 已确认单帧几何方向干预（M2/M3）互补覆盖低、未稳定胜过强标量与错向对照，离线跨帧旋转补盲（原 H6）亦因随机错配旋转优于真刚体旋转而暂停重训。基于冻结模型球谐截阶探针（`A↓1` 开发前景 `+0.4222 dB`、56 号 `+0.8909 dB`）、尺度正上界饱和（占 `33.16%` $T\alpha$）及非单调邻边应变分析，正式立项 **V3**：[V3 实验总览](experiments_v3/docs/overview_v3.md) · [V3 研究计划](experiments_v3/docs/plan_v3.md) · [V3 方法设计](experiments_v3/docs/method_v3.md) · [V3 实验方案](experiments_v3/docs/experiments_v3.md) · [V3 实现与验收](experiments_v3/docs/implementation_v3.md)。当前仅完成计划定稿，尚未修改训练代码或启动训练。

**2026-12-28 修订（承接 2026-12-16 总纲）**　目标为 ACM MM 2027 Technical Paper（Novel Method）。V1 与 V2 已收束归档，V3 进入实施前准备，V4 按 V3 筛选结果条件触发。本文维护科学问题、证据、版本边界与进度。详细推导、命令、改动记录及实验结果分别归档至 `experiments_vN/`。

**命名**　DualGS 指仓库原版基线，DualRep 指研究方案，DualRep_Dual 指本仓库实验包，ftgspp 指本地 FreeTimeGS++ 对照。Stage-1 Joints 与 Stage-2 Skins 是训练阶段，V1–V5 是研究版本。

## 1. 研究定位与投稿目标

在 4–8 台同步标定相机下，动态场景重建同时面临两重挑战：一是极稀疏视角下高阶方向外观（SH3）极易记忆训练视角误差并截留几何修正梯度；二是持久骨架局部坐标系内的紧空间硬界与单一静态偏移难以覆盖表面空洞及往复非刚体形变。

**当前主稿路线聚焦 V1 双层底座 + V3（低阶外观梯度重分配 + 受控空间解锁 + 锚点局部连续时间/姿态应变蒙皮）**，V1 与 V2 的实测及负结果独立成链完整保留。追求新视角合成（NVS）与三维几何共同改善；若 V3 筛选暴露零贡献死槽浪费或 Stage-1 骨架尾部错轨仍是主要瓶颈，再按预注册门槛在 V4 单点引入离散互斥死槽回收或不确定度路由跨帧匹配。原反向反馈（H5）顺延至 V5，默认投稿后再议。没有实验证据时不预设投稿结论。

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
| V1 · H0/H1 双层表示具有潜力 | 密集回归、稀疏对照、初始化核对及多种几何指标（已验证基础可行性） | 单场景结果无法确认普适优势，不能证明置信度有效 |
| V2 · H4 真实方向有额外价值 | 固定可见数后弱轴预测误差，在同谱错向、等迹标量及强先验对照上有独立收益 | **V2-D011 已收束**：单帧同源互补仅 `0.327%`，未胜标量与错向，已撤回单帧方向主方法主张 |
| V2 · H3/H2 持续绑定及时间窗有价值 | 分离播种、邻居、半径和时间激活 | 若收益仅来自初始化，明确披露（V3 `G` 组继续检验常驻门正则） |
| 历史候选 · H6 跨帧几何谱旋转补盲 | 已知遮挡真值、真实重现区域以及错误对应负对照 | **V3-D001 前置离线否决**：弱点仅 `0.579%` 且随机错配旋转优于真刚体旋转，暂停整窗谱补盲 |
| **V3 · H7a–H7d 低阶外观去过拟合与锚点局部时空/应变蒙皮** | `H` 优于 `A` 及免费截阶 `A↓1`（含 3D 几何尾部）；`HS` 不引起外环膨胀；`T2/HST2/T_psd` 优于静态 `Tstat` 与乱序 `Tperm`，且在真实背景 N3DV 同向成立 | 若 `H ≤ A↓1` 只作低成本颜色基准；若 `T2/T_psd ≤ Tstat` 撤回局部动态机制主张 |
| V4（条件触发）· H8a/H8b 死槽互斥回收与跨帧匹配骨架路由 | 仅当 V3 证实零贡献槽/跨时梯度冲突集中，或离线 RoMa 留一重投影误差降 `≥10%` 且 Stage-1 错轨主导时立项 | 若普通均匀分段或纯匹配置信度已等效，撤回选择/路由创新 |
| V5 · H5 反向反馈 | 固定正向模型后独立验证 Skins 回写收益 | 当前只保留接口，顺延至投稿后 |

## 4. 分版本路线与收束记录

沿用 2026-12-10 已归档的假设编号。原 V3 的反向反馈顺延至 V4，继续使用 H5。新增 V3 使用 H6。V1 记录保持封存。

### V1 · 已完成的回归与稀疏验证

见 [执行记录](experiments_v1/docs/experiment_execution_v1.md) 和 [全量表及原始 CSV 索引](../../output/DualRep_Dual/actor4_bass_v1_074_115/eval/results.md)。Actor4 Bass 第 74–115 帧，10 台留出机位共 420 个帧机位对。dense 支持共享时域表示的可行性，ring8 的自洽性与浮影表现支持继续研究。下表为 ring4 的本地结果，首帧训练机位 RoMa 点云已对齐，后续运动先验及训练配方仍须区分。

| 方法 | PSNR ↑ | 前景 PSNR ↑ | LPIPS ↓ | Best-2 cm ↓ | 共识中位 / P90 cm ↓ | 覆盖 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| A_roma_ring4 | 24.1348 | 18.3878 | 0.0722 | 0.97 | 1.64 / 9.36 | 98.17% |
| ftgspp_ring4 | 23.4843 | 18.6957 | 0.0764 | 1.17 | 1.83 / 8.07 | 98.77% |

全图 PSNR 与前景走势相反，共识深度中位数较好而尾部较差。Joints 是运动锚点，其渲染深度无法直接证明跟踪精度。前景差距可能涉及半径、尺度、错误绑定、遮挡或时间窗，需逐项检验。低活跃槽位比例也不能直接换算为加速比。arc4 的视锥裁切、窄弧及孤立邻域数值故障保留为失败案例。

### V2 · 单帧方向可观测性与正向双层优化（已收尾封版，截至 V2-D011 / V2-C014）

> **V2 归档结论（2026-12-28）**：详见 [results_v2.md](experiments_v2/docs/results_v2.md)、[d010_metrics.md](experiments_v2/docs/d010_metrics.md) 与 [d010_mechanisms.md](experiments_v2/docs/d010_mechanisms.md)。Actor4 13 组终点统一评分表明：M2 初值方向修正仅占后续拟合修正的 `0.292%`，全图微升来自近白区而前景反降；M3 同源四视角下“Joint 弱、Skin 强且门开”仅占 `0.327%`，局部梯度相对总梯度改变量中位仅 `1.76×10⁻⁵`。保留 `A-safe` 与缓存/恢复工程设施，不冻结单帧方向算子为主方法。以下保留 V2 原始设计记录。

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

### V3 · H7 稀疏视角外观去过拟合、公平空间解锁与锚点局部非刚性蒙皮（当前阶段，V3-D001）

详见 [overview_v3.md](experiments_v3/docs/overview_v3.md)、[plan_v3.md](experiments_v3/docs/plan_v3.md)、[method_v3.md](experiments_v3/docs/method_v3.md)、[experiments_v3.md](experiments_v3/docs/experiments_v3.md) 与 [implementation_v3.md](experiments_v3/docs/implementation_v3.md)。

**前置转向依据（2026-12-28 只读诊断）**：
1. **原 H6 跨帧几何谱旋转补盲离线否决**：对 `A-safe` 42 帧共 `620,508` 个关节点帧实测，弱轴响应 `<0.3` 仅 `3,591` 个（`0.579%`）；跨其余 41 帧搬运提至 `≥0.6` 时，随机错配旋转（`2,366–2,397`）高于八邻域 SVD 刚体旋转（`1,946`），暂停纯几何谱滑窗重训。
2. **新瓶颈锁定**：冻结 `A-safe→A` 仅在渲染输出将 `SH3` 截为 `SH1`（`A↓1`），训练前景降 `3.1282 dB`，开发四机前景升 **`+0.4222 dB`**、56 号机升 **`+0.8909 dB`**（168/168 图改善）；同时原模型存在 `0.5×2.0=1.0` 尺度隐式封顶（正饱和槽占训练 $T\alpha$ 的 `33.16%`）、`43.98%` 槽位全训练图零 $T\alpha$ 贡献，且固定八邻边对数长度变化需一二次非单调基才能解释 `71.55%` 的时间方差。

**V3 五天多设备筛选核心设计**：
- **H7a（外观去过拟合与梯度重分配）**：Stage-1 保持 SH3，Stage-2 训练期锁定活跃球谐上限为 `SH1`（`H`），同父同预热对比原版 `A` 与零成本渲染截阶 `A↓1`，跨 Actor4 与 N3DV（`cook_spinach`、`flame_steak` 前 50 帧，四机 `1/10/13/20`）检验画质与 3D 几何尾部变化。
- **H7b（斜率匹配空间解锁与门控释放）**：用 $b_c(x)=c\tanh(x/c)$ 在匹配零点斜率与物理正则代价下放宽正向尺度上限至 `4×`（`S / HS`）、位置至 `1.0×spacing`（`P / PS`），并在 `G` 组撤除 `1 - gate` 常驻正则；以轮廓内外 `5 px` 窄带 MSE 与 3D 共识 P90 严防虚胖刷分。
- **H7c（锚点局部连续时间与姿态应变蒙皮）**：在固定 120k 预算与单槽零换槽风险下，公平对决同参数量（每槽 6 标量零初始化）的**正交一二次时间基（`T2 / HST2`）**与 **stop-grad 稳健骨架邻域应变驱动蒙皮（`T_psd`）**，配齐 `Tstat`（静态同参数）、`Tperm`（时间乱序）与 `Tlin` 反证对照。
- **H7d（真实背景公开基准与先验离线摸底）**：剥离 V2 冻结场谱分解开销并开启原生 `SkinTrainer` 内存缓存，调度 Linux `3×3090`（Actor4）、Windows `5090D`（N3DV 双场景）与本地 `5080`（同划分 `FTGS++` 外部靶标 + 离线 12 帧对训练机留一 RoMa 重投影验证）。

### V4 · H8 条件触发的容量回收与跨帧匹配骨架纠偏（待 V3 筛选后裁决）

本轮不在线执行带时间窗的多图元 MCMC 换槽（避免 $b^2 u(1-u)$ 透射率失配与无人值守恢复风险），也不默认重训 Stage-1 匹配分支。仅当 V3 终点统计证实零贡献死槽与跨时段梯度冲突集中时，在 V4 单点测试离散帧互斥锚点分裂；仅当 N3DV 暴露 Stage-1 严重错轨且离线 RoMa 留一重投影误差中位降幅 `≥ 10%` 时，在 V4 启动不确定度路由跨帧匹配骨架纠偏。

### V5 · H5 可选反向反馈

预留帧号、稳定 ID、坐标系、局部映射、观测矩阵、残差、版本和来源字段。Skins 反向修正 Joints 需独立立项验证，默认投稿后启动。

### 数据、评测与大致进度

| 时段 | 主要成果 |
|---|---|
| 2026 年 12 月底至 2027 年 1 月上旬 | 完成 V1/V2 归档；完成 `V3-C001` 编码验收与五天三机（`3×3090 + 5090D + 5080`）双域筛选，按预注册门槛锁定唯一论文主方法 |
| 1 月中下旬 | 围绕锁定主方法冻结全部超参数（如有必要完成单点 V4 补充与合成几何真值核验），打通 N3DV 300 帧全长与 `4C4D / FTGS++` 同协议评测 |
| 2 月 | 完成 N3DV 六场景×300 帧四视角主表、八视角鲁棒性扩展、Actor4 正式留出十机与 DanceSmash 验证，核心消融跑满 17/41/73 三独立根种子 |
| 3 月上旬 | 锁定主表协议、效率开销统计（耗时、显存、活跃图元、FPS）及失败案例/窄带分解图 |
| 3 月中下旬 | 完成论文、图表和补充材料，执行投稿前格式与数据溯源审计 |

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
- **V2 归档（`experiments_v2/`，已封版）**：项目负责人结论见 [results_v2.md](experiments_v2/docs/results_v2.md)（配套 [指标分层](experiments_v2/docs/d010_metrics.md) · [机制证据](experiments_v2/docs/d010_mechanisms.md) · [缓存性能](experiments_v2/docs/d010_performance.md) · [断点恢复](experiments_v2/docs/d010_resume.md) · [任务调度](experiments_v2/docs/d010_scheduling.md)）；设计历程见 [实验总览](experiments_v2/docs/overview_v2.md)、[研究计划](experiments_v2/docs/plan_v2.md)、[数学方法](experiments_v2/docs/method_v2.md)、[实验协议](experiments_v2/docs/experiments_v2.md) 和 [实现索引](experiments_v2/docs/implementation_v2.md)。
- **V3 当前主线（`experiments_v3/`，V3-D001 立项）**：负责人先读 [V3 实验总览](experiments_v3/docs/overview_v3.md)；专项文档为 [V3 研究计划](experiments_v3/docs/plan_v3.md)、[V3 方法说明](experiments_v3/docs/method_v3.md)、[V3 实验方案](experiments_v3/docs/experiments_v3.md) 与 [V3 实现蓝图及出发前验收单](experiments_v3/docs/implementation_v3.md)；多机队列清单为 [priority_v3.csv](experiments_v3/docs/priority_v3.csv) 与 [matrix_v3.csv](experiments_v3/docs/matrix_v3.csv)。
- **V4 / V5 预留**：视 V3 五天筛选结果按需建立 `experiments_v4/`（容量回收或 Stage-1 跨帧匹配路由）；H5 反向反馈顺延至 V5，暂不建训练分支。
- **仓库约定**：[根目录 AGENTS.md](../../AGENTS.md) · [DualRep_Dual/AGENTS.md](../../DualRep_Dual/AGENTS.md) · [utils/AGENTS.md](../../utils/AGENTS.md)
