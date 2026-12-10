# DualRep_Dual 实验总计划

更新于 2026-12-03。本文记录研究假设、阶段划分、对照和判据。数据选段、配置、命令和结果按版本记录。

**命名约定。** 本项目中的 **DualGS = DuoGS 原版训练流程**。`DuoGS` 是 GitHub fork 的仓库名，DualGS 是本计划对原版基线的简称。**DualRep** 指研究方案，`DualRep_Dual` 指以 DualGS 为基础的实验实现。FreeTimeGSPlusPlus（FreeTimeGS++，本地简称 `ftgspp`）可在 V1 做稀疏先导，并作为 V2 的正式对照。

## 研究定位与 idea 评估

这是一个面向稀疏多视角动态重建的**方法研究**。核心问题是，当当前帧的图像约束较弱时，怎么让短时 Skins 继承有用的跨帧运动，并在遮挡、错绑或局部形变不匹配时减少误传。成功证据应来自留出视角的新视角合成（NVS）和对应的独立几何观测。[Idea 评估原文](https://chatgpt.com/s/t_6b068733b8288191b95e88820de0d559)

前期 idea 评估的结论是 **Accept with Revisions**。五维判断为效果 8/10、稳健性 8/10、采集成本 6/10、速度 5/10、适用范围 5/10，属于研究潜力判断。两项主要风险是等预算的「仅播种」方案可能已能解释收益，以及用图像指标推断三维几何改善。原讨论以 ACM MM 2027 为论文目标，投稿层面的判断取决于后续证据。[Idea 评估原文](https://chatgpt.com/s/t_6b068733b8288191b95e88820de0d559)

最接近的已有机制包括 DualGS 的 Joints–Skins 双层结构、Multi4D 的持久结构与短时外观，以及 USplat4D 的不确定性引导运动传播。DualRep 待验证的区别是，在完成播种后，逐区域判断某条 Joints 轨迹是否适用于某个短时 Skin，以及应该继承多少运动。评估时分开观察**轨迹本身的误差、绑定对应的误差、Skin 自身可用的图像证据**。轨迹准确也可能错绑到相邻表面，观测不足时放松约束也可能引发深度漂移。[DualGS](https://arxiv.org/abs/2409.08353) · [Multi4D](https://arxiv.org/abs/2606.22197) · [USplat4D](https://arxiv.org/abs/2510.12768)

## 论文逻辑与待验证贡献

**核心思路。** 以持续追踪的 Joints 为短时 Skins 提供局部运动，并根据绑定可靠性和局部图像证据调节运动约束。

| 研究缺口与技术难点 | 方法模块与待验证贡献 |
| --- | --- |
| 稀疏视角的当帧深度约束不足，Joints 可能在遮挡时稳定地跟错，也可能在重新显露后继续偏移。 | §3.1 **稀疏结构支撑**。测量第一阶段的结构、形变和局部搬运质量，定位其可用条件。沿用 DualGS 跟踪时，这部分承担方法前提与实证分析。 |
| 短时基元能处理局部细节，但持续绑定可能限制其适应性。 | §3.2 **短时激活与持续映射**。分别消融时间激活和播种后的运动约束，验证外观收益及漂移变化。 |
| 可靠轨迹也可能传到错误表面，所有候选都弱时，归一化的邻居权重仍会用满约束。 | §3.3 **跨层绑定置信度**。分别控制邻居选择与整体绑定强度，检验置信度对误传的预测和干预效果。 |

论文实验节用相同稀疏协议验证 NVS，并用独立几何参考核查相同区域。V1 的实现是整段训练 Joints，冻结后训练共享时域 Skins。A 按帧重选邻居，A0 固定邻居身份，两者都按帧更新权重和变换。[Tech-paper-template 讨论](https://chatgpt.com/s/t_6b0688d742408191abb84e94a9f15816) · [V1 实现说明](experiments_v1/docs/implementation_v1.md)

## 版本路线与假设

假设编号采用 **tech-paper-template 聊天中的 H0–H4**，实验版本按本次确认的路线安排。Idea 评估曾用 H4 指 Skins 反向修正 Joints。该设想在本计划中记为后续方向，等独立轨迹误差显示第一阶段是瓶颈时再讨论。

| 版本 | 研究问题 | 主要对照 |
| --- | --- | --- |
| **V1 · H0、H1** | 建立 DualRep 与 DualGS 的对照，检查密集映射是否可用，定位稀疏 Joints 的形变失效。 | 密集原版 Skins、A、A0。Joints-only 密集、8 视角、4 视角。 |
| **V2 · H2、H3** | 分别检验短时时间支撑和持续绑定的增益，并与 FreeTimeGSPlusPlus 比较。 | 固定内部消融条件，外部对照使用相同稀疏协议。H4 可按证据成熟度在本阶段开展诊断或完整验证。 |
| **V3 · 置信度** | 研究绑定可靠性的估计、使用方式和跨布局表现。 | 固定绑定强度、简单置信度、候选置信度。完整 H4 可在本阶段完成。 |

### V1 · DualRep 与 DualGS

- **H0 · 密集映射回归。** 在共享冻结 Joints 上比较原版 DualGS Skins、A、A0。A/A0 保持种子、候选池、预算、时间表示和优化设定一致，差异对应邻居身份的选择规则。配对检查留出视角的前景画质、手–琴边界、切换帧抖动和 owner 回退。A/A0 接近也可以通过映射回归。若二者共同落后于原版，结合 Joints 质量、映射诊断、Skins 预算和训练调度定位差距。
- **H1 · 稀疏 Joints 的结构与形变。** V1 先用 Actor4 Bass 原始 74–115 帧训练 **71／8／4** 机位的 Joints，固定 **10** 个留出机位，记录轮廓（拆报 `Sil_Prec` 与 `Sil_Rec`）、可见地标位移及弯身与回正时的失效。可选 `arc4` 仅用于验证固定机位数下覆盖均匀性与完整共视的边界条件，不作为主线优化目标。完整的 H1 及跨方法 3D 几何对比**不得仅以同源 `joints_dense` 单一点云作为参考**（避免与 DualGS 一阶段正则共享同源偏置），必须补充**模型无关几何测试**（10 留出机位多视角渲染深度重投影一致性与深度图可视化）、**跨架构交叉密集参考**（同时在 `DualGS dense` 与干净版 `ftgspp_dense` 上交叉核对）及 **$\ge 3$ 标定机位三角化 3D 地标参考**。

- **V1 附加实验 · ftgspp 稀疏先导。** 先在 Actor4 Bass 的 `ring8` 上测 FreeTimeGSPlusPlus，沿用原始 74–115 帧和固定 10 个留出机位，观察初始化、最终渲染和弯身／回正时的失效；再补跑 `ring4` 与干净版 `dense`（统一启用白底前景适配、去除训练期 `[0,1]` 截断与重定位大球护栏，并在论文中透明披露）。需要配对比较时，在同一份稀疏 Joints 上补训 A/A0，再比较两套完整渲染与模型无关几何。H1 的 Joints-only 继续用于诊断结构，H2/H3 的因果消融按 V2 计划进行。[V1 ftgspp 先导方案](experiments_v1/docs/actor4_bass_h0_h1_v1.md#ftgspp-v1-pilot)

### V3 前收口门槛（H0/H1 → V3 置信度与映射优化前必过）

在正式修改一阶段追踪与二阶段映射／置信度代码之前，先用几乎零额外训练成本的两道收口测试把基线与证据链钉实：

1. **H0 与稀疏 `A`/`A0` 映射诊断收口。** 完成 `dense`（`DualGS` / `A` / `A0`）回归闭环，并结合 `ring8`/`ring4` 的 `A`/`A0` 留出评分及 `diagnostics.json`（`offset_radius_ratio`、`mapping_fallback_fraction`、是否继承 `cam 0` 单视角飞点），精确定位当前 `local_anchor` 映射的真实瓶颈（半径卡死 vs 错绑邻居 vs 一阶段浮漂），作为 V3 改动基线。
2. **独立／模型无关 3D 几何证据与稀疏退化曲线补全。** 补齐干净版 `ftgspp_ring4` 与 `ftgspp_dense`（形成 `71 → 8 → 4` 稀疏退化斜率对比），并对 `DualRep`、`DualGS`、`ftgspp` 统一执行三项去同源偏置测试：① **10 留出机位多视角渲染深度重投影一致性**（基于统一 DuoGS 光栅化器 `override_color` 渲染期望深度，零外部真值依赖）；② **跨架构交叉密集参考**（同时相对 `DualGS dense` 与 `ftgspp_dense` 测双向 Chamfer／深度误差）；③ **多视角标定三角化 3D 物理地标误差**（关键帧 $\ge 3$ 大夹角原图三角化，重投影 `< 2 px`），并附连续帧时序稳定性与 Skins 有效寿命／门控分布对比。[V1 独立几何补充与收口清单](experiments_v1/docs/actor4_bass_h0_h1_v1.md#v3-pre-gate)

**三方法完整重建。** `run_actor4_bass_v1.ps1 -Task Train -Split dense` 默认在后台串行训练三种方法并导出 ftgspp PLY，日志和退出状态保存在 `batch_logs/`。同一布局和输出目录下重跑会跳过已完成的模型，DualRep 有检查点时续训。密集组保留 A/A0。换成 `ring8`、`ring4` 或 `arc4` 可训练对应布局的 DualGS、DualRep A 和 ftgspp。训练成功后用同样的 `-Split` 执行 `-Task Evaluate`。H1 的第一阶段 Joints 仍可单独训练和评估。[V1 批量命令和重跑规则](experiments_v1/docs/actor4_bass_h0_h1_v1.md#run-by-split)

训练产物存到 `output/<方法>/actor4_bass_v1_074_115/<布局>/`。方法目录分别为 `DualGS`、`DualRep_Dual` 和 `FreeTimeGSPlusPlus`。DualRep 的布局目录下再分 `Joints/`、`A/` 和 `A0/`。统一评分和批次日志保留在 `output/DualRep_Dual/actor4_bass_v1_074_115/` 下。[V1 目录对照](experiments_v1/docs/actor4_bass_h0_h1_v1.md#run-by-split)

[V1 Actor4 Bass 方案与命令](experiments_v1/docs/actor4_bass_h0_h1_v1.md) · [V1 实验执行与结果汇总](experiments_v1/docs/experiment_execution_v1.md) · [PowerShell 入口](experiments_v1/scripts/run_actor4_bass_v1.ps1) · [V1 训练设计](experiments_v1/docs/plan_train_v1.md) · [V1 评审记录](experiments_v1/docs/review_v1.md)

### V2 · FreeTimeGSPlusPlus 对照

- **H2 · 短时 Skins 的独立收益。** 固定 Joints、同一批多时刻种子、运动映射、SH、步数及总基元预算，对比持续激活和短时激活。记录每帧活跃基元数、动态前景的留出视角指标，以及快速运动、重新显露时的连续画面。收益随基元数增加时，报告容量因素。
- **H3 · 持续绑定超出播种的价值。** 固定稀疏 Joints、初始位置和局部运动初值、时间支撑及残差容量，对比仅播种、A0 和 A。在稳定运动及明显遮挡片段检查漂移、独立几何和 NVS。可用少量独立标注做理想候选选择，估计现有候选或整体降权的改善空间。若理想选择也难改善，检查候选中是否存在可用运动，以及局部模型是否已经能解释该区域。
- **外部比较。** FreeTimeGSPlusPlus 对应自由时域表示，使用相同序列、帧、训练机位、分辨率和留出集，记录初始化来源和模型预算。降低 ftgspp 的显存需求是为了在可用硬件上运行对照，记录实际采用的模式和预算。V2 的内部消融回答时间支撑和绑定各自的作用。正式公开实验可再用 4C4D 检验稀疏 NVS 竞争力、用 Multi4D 核查最接近的持久–短时表示。若加入 USplat4D，应沿其单目协议单列结果。[V1 中对本地 FreeTimeGSPlusPlus 实现的核对](experiments_v1/docs/plan_train_v1.md) · [4C4D](https://arxiv.org/abs/2604.04063) · [Multi4D](https://arxiv.org/abs/2606.22197) · [USplat4D](https://arxiv.org/abs/2510.12768)

### H4 · 置信度证据，可放 V2 或 V3

先测置信度能否在独立参考上区分低误差和高误差的运动传递，再测干预能否改善结果。固定 Joints、候选池、Skins 和优化预算，比较验证集调好的固定强度、可见性或重投影／轨迹一致性的简单分数，以及加上候选信号的分数。阈值只在验证集选择，留出片段用于最终评分。分别消融邻居重加权和整体降权，检查错误传播减少后是否仍保留可靠运动，以及弱图像约束处是否出现漂移。

Hessian 是可选信号。优先测试局部观测项的小块 \(J^\top WJ\) 能否补充简单信号对约束方向性的判断，单独记录 ARAP 曲率。若简单分数已能解释收益，保留简单方案。V2 可借 H3 的独立标注做诊断，V3 聚焦置信度机制及跨遮挡、机位布局的稳定性。[Idea 评估](https://chatgpt.com/s/t_6b068733b8288191b95e88820de0d559) · [H4 实验判据](https://chatgpt.com/s/t_6b0688d742408191abb84e94a9f15816)

## 共同实验协议与证据边界

- **稀疏协议。** 主表固定训练机位、时间段、分辨率和留出集。初始化、前景几何和置信度信号遵循同一可用输入范围，标定作为共同输入。密集 Joints 用于诊断性能上限，单列报告。先用 Actor4 Bass 做消融，再按需用 Neural3DV、Mobile-Stage 和自采舞台分别检验公开稀疏协议、多人遮挡和高位外推。
- **证据口径。** NVS 用留出机位上的逐帧配对指标和动态前景片段。几何结论不得仅依赖同源 `joints_dense` 单一点云（避免与 DualGS 一阶段正则共享同源偏置），须结合**留出机位多视角渲染深度一致性（模型无关）**、**跨架构交叉密集参考（DualGS dense 与干净版 ftgspp_dense）**以及**独立标定三角化 3D 地标／扫描参考**，报告覆盖范围，并分别报告 Joints 轨迹与最终 Skins 表面。冻结版若获得几何收益，对应最终重建。需要声称 Joints 轨迹改善时，单独验证轨迹误差。
- **复现口径。** 记录机位 ID、归档和配置、种子、实际步数、总 GS 数与每帧活跃 GS 数。显存和训练耗时作为可选的运行诊断，按设备适配或 OOM 排查需要记录。V1 显存采样默认关闭，需要时在 PowerShell 训练入口加 `-RecordVram`，或在 ftgspp 命令块中打开 `$recordVram`。实验结论以留出画质、结构和形变为依据。正式结果预先确定主指标和实质差异，按序列或动作事件做配对比较，关键对照重复训练以检查波动。[V1 显存诊断与命令](experiments_v1/docs/actor4_bass_h0_h1_v1.md#optional-vram)

### 逻辑自查

| 对照环节 | 当前判断 |
| --- | --- |
| 研究缺口 → 核心思路 | 跨帧运动提供额外结构支撑，短时 Skins 负责局部细节，置信度处理错误传播。 |
| 核心思路 → 技术难点 | 所用轨迹可能有偏差，持续约束可能过强，正确轨迹也可能被错配。 |
| 技术难点 → 方法模块 | 给每个难点安排了对应的测量或消融。 |
| 方法模块 → 论文贡献 | 待实验证据。先验证稀疏结构的可用性及持续绑定超出仅播种的价值，再判断置信度预测与干预的增益。H0 的工程回归和 H1 的 Joints-only 结果为后续实验建立前提。 |

[Tech-paper-template 讨论](https://chatgpt.com/s/t_6b0688d742408191abb84e94a9f15816)

## 通用评测与渲染流程

每轮先用少量共同机位和关键帧核对模型、图像与姿态，再按固定留出集批量评分。定量结果使用标定相机，同屏截图或自由视角播放用于定位几何和时序问题。两类结果都记录所用 checkpoint、Joints 归档、原始帧号及相机 ID。

### 1. 定量分析 · 留出机位配对评测

1. **固定输入与目标。** 各方法用相同的训练与留出机位、帧范围、标定和图像分辨率。用原始帧号与机位文件名匹配预测和真值，核对缺帧、重名、裁剪、背景、颜色范围及前景掩码。评估同一时刻的新视角时，训练与测试可共享帧号。若另测未观测时间，则单独定义时间划分。
2. **统一指标实现。** 可以用各方法的原生渲染器生成留出视角的图像，再用同一实现及相同预处理打分。记录 PSNR、SSIM、LPIPS 的设置，例如 LPIPS 使用 AlexNet。附前景结果以免大片背景掩盖局部退化，并按机位、动作阶段和序列报告配对差值。评估前固定关键帧、区域和有效像素。若跨方法只能从 PNG 评分，则各组都从同口径 PNG 计算。
3. **留存检查材料。** 每组保存机位清单、checkpoint 与评分参数、逐帧／逐机位结果、汇总表、关键帧预测与 GT。按同一机位导出连续帧，检查遮挡前后是否出现突跳、残留或细节丢失。对照表记录实际步数和总／活跃 GS 数。

| 评测目标 | 主证据与可视化 |
| --- | --- |
| **外观与 NVS** | 留出机位 PSNR↑、SSIM↑、LPIPS↓，辅以前景 PSNR、固定范围的局部放大图和同机位连续渲染。V1 的近白阈值掩码可用于白底 Actor4 Bass，其他数据沿用各自核对过的前景掩码。 |
| **几何与形变** | 先对单层与完整模型做轮廓 IoU（拆报 `Sil_Prec`/`Sil_Rec`）和可见地标重投影。三维几何结论避免仅用同源 `joints_dense` 单一参考，须补充：① 统一 DuoGS 光栅化器渲染的 10 留出机位期望深度图及**多视角深度重投影一致性**（模型无关）；② 相对 `DualGS dense` 与干净版 `ftgspp_dense` 的**跨架构交叉表面／深度误差**；③ $\ge 3$ 标定机位三角化的独立 3D 物理地标轨迹。报告有效覆盖、误差单位和距离阈值。同一物理地标的误差可以跨方法比较，各组内部的 GS 行号仅用于该组的轨迹。 |
| **绑定与置信度** | 同一位置对照 Joints、Skins、同屏和原图，记录邻居切换、owner 回退和位置残差。H4 分开报告置信度与独立搬运误差的排序关系，以及开启干预后的配对误差变化。 |

**Actor4 Bass V1。** 当前已落地的实验脚本覆盖 H0、H1 及 ftgspp 先导。用 PowerShell 入口的 `-Task Evaluate` 在统一的 10 个 `heldout` 机位上评分，再用 `-Task Report` 从已有分数生成 `eval/results.md`。汇总包含全段和各动作阶段的指标均值与样本数，分别列出 H0 密集重建、H1 Joints-only 和已评估的稀疏完整重建。用 `-Task Compare` 可在终端查看 Markdown 配对差值表，包括全段、动作阶段和机位。V2/V3 的采样、消融和评分入口随对应实验另配。[V1 评测与汇总命令](experiments_v1/docs/actor4_bass_h0_h1_v1.md#markdown-results) · [V1 评估脚本](experiments_v1/scripts/actor4_bass_v1.py)

每个评估组保留 `scores.csv`，供逐帧／逐机位复查与复算。评估器在 `rgb/<帧号>/` 保存选定观察帧的 `pred_*.png`、`gt_*.png` 和 `mask_*.png`。A/A0 的 `diagnostics.json` 还包含映射诊断。要看连续变化，在 Python 评估命令中传入连续的 `--save-frames`，各组使用相同帧列表。

**原生 Skins 评估。** `DualRep_Dual.evaluate` 从 checkpoint 和对应 Joints 归档还原 Skins。加 `--render --device cuda:0` 输出 `rgb/<帧号>/<相机>.png` 和 `metrics.json`。配置已有内部划分时用 `--split eval`。若评估机位放在独立数据根目录，则用 `--source <留出数据根目录> --split all`，确认该根目录的标定只包含预定评估机位。渲染分辨率沿用 checkpoint 配置，做跨方法正式比较时先核对这一项。若有与 Joints ID 对齐的独立轨迹，可传 `--reference-trajectories`。若有按同一方法提取并对齐的表面点，可成对传 `--surface-prediction` 与 `--surface-reference`。当前轨迹与表面参考均用 NPZ，字段和统计见评估器参数。[原生评估入口](../../DualRep_Dual/evaluate.py)

**三类模型用同一评分器。** Actor4 Bass 的正式对照使用同一个 `actor4_bass_v1.py evaluate`。DualGS 传最终 Skins 的 `--ply <run>/ckt`，DualRep_Dual 传 `--checkpoint` 与对应 `--joints`，ftgspp 先按第 4 节烘焙训练结果，再传 `--ply <导出的帧目录>`。这三条路径共用留出标定、白底光栅化、目标图和指标。Joints-only 可用 `--ply` 单层评估并单列为几何诊断。跨方法主表使用同一训练机位条件，ftgspp 的原生 `ftgspp.eval` 适合内部快检。这里比较的是 **统一光栅化口径下的重建质量**。

已按 V1 文档加载变量且导出 ftgspp 的 74–115 帧后，可以直接评分。省略 `--lpips` 时，所有参与对照的组统一省略。

~~~powershell
& $py $tool evaluate --source "$data\heldout" --ply (Get-Actor4LayoutPaths 'ring8').FtgsPly --output "$scores\ftgspp_ring8" --lpips
~~~

**两种定性视图。** 用 SuperSplat Editor 检查关键帧的高斯分布、分层和对应关系，用 DuoGS 的 Dynamic SIBR 固定观察视角播放帧序列，检查遮挡、重新显露、漂移和闪烁。两者都能播放已导出的离散帧。DualGS 与 DualRep_Dual 的最终重建使用其 Skins，两层同屏用于诊断。DualRep_Dual 的时域 Skins 由 Joints 驱动，ftgspp 用一套自由时空高斯，二者分别由各自的导出命令求值。

| 方法 | SuperSplat | Dynamic SIBR |
| --- | --- | --- |
| **DualGS** | Joints 来自 `track/ckt`，Skins 来自运行目录的 `ckt`。同帧导入可分别显示或同屏。 | 两个目录可分别打包播放。两层同屏时先逐帧合成再播放。 |
| **DualRep_Dual** | Joints 来自 `stage1/track/ckt`，Skins 用 `--export-ply`。同帧导入可分别显示或同屏。 | Joints 单层可从 `stage1/track` 打包，Skins 用 `--export-legacy`。两层同屏时先逐帧合成。 |
| **FreeTimeGSPlusPlus** | 先用第 4 节的导出入口生成最终模型在各时刻的 PLY，再查看单帧或序列。 | 把这些 PLY 和同坐标系的相机及启动文件打包后播放。 |

### 2. 定性分析 · SuperSplat 单帧、分层与同屏

Joints 已保存为 `stage1/track/ckt/point_cloud_<frame>.ply`。Skins 用 `--export-ply` 在 CPU 上按帧导出标准 3DGS PLY，默认包含该帧由 Joints 驱动后的空间参数与时间不透明度。下例用本地 **0–49 帧旧实验**的第 20 帧演示，观察新 V1 的弯身时把模型、共享归档与帧号换成该组的实际值，例如 92。

~~~powershell
Set-Location 'E:\3dgs-exp\DuoGS'
$py = '.\.venv\Scripts\python.exe'
$run = '.\output\DualRep_Dual\4K_Actor4_Bass'
$checkpoint = "$run\stage2\checkpoints\step_030000.pt"
$joints = "$run\stage1\joints"
$still = "$run\inspect_skins_20"
& $py -m DualRep_Dual.evaluate --checkpoint $checkpoint --joints $joints --output $still --device cpu --export-ply --frames 20
~~~

分两次导入 `$run\stage1\track\ckt\point_cloud_20.ply` 和 `$still\ply\point_cloud_20.ply`，在 Scene Manager 命名为 Joints、Skins，保留原始坐标和变换。用可见性或 Solo 切换两层，用 Centers 看中心、Rings 看投影足迹，两层同屏可核查对应位置。正式 NVS 的最终画面仍用第二阶段 Skins 的原生渲染。要播放一小段，导出连续帧，再按层将各自的连续 PLY 导入为 Sequence，用 Timeline 对齐帧，逐帧或播放查看。[PlayCanvas 导入与序列](https://developer.playcanvas.com/user-manual/supersplat/editor/import-export/#importing-ply-sequences) · [图层可见性](https://developer.playcanvas.com/user-manual/supersplat/editor/scene-management/) · [Centers 与 Rings](https://developer.playcanvas.com/user-manual/supersplat/editor/editing-splats/)

### 3. 定性分析 · Dynamic SIBR 交互播放

#### Windows 构建

已有 DuoGS 的 `DynamicGaussianViewer` Windows 构建时，可直接使用对应的可执行文件。仅有源码时，使用 Visual Studio C++ 工具链、CUDA Toolkit、CMake 和 7-Zip，从仓库根目录构建并安装一次。

~~~powershell
cmake -S .\DynamicGaussianViewer -B .\DynamicGaussianViewer\build
cmake --build .\DynamicGaussianViewer\build --target install --config RelWithDebInfo
~~~

安装后从 `DynamicGaussianViewer/install/bin` 找到动态 Viewer 的可执行文件。已有构建时，把下面的 `$viewer` 改为实际路径。[DuoGS Viewer 构建与启动](../../README.md#viewer) · [SIBR Windows 构建依赖](https://github.com/graphdeco-inria/gaussian-splatting#installation-from-source)

#### 打包已有帧，再启动 Viewer

`utils/pack_sibr_viewer.py` 负责准备目录。它从 `--model` 复制 `cfg_args`、`cameras.json` 和 `input.ply`，把 `--ply` 中选定的帧放进 `--output` 下的 `ckt/`，并将首帧复制为 Viewer 启动用的 `point_cloud/iteration_0/point_cloud.ply`。打包脚本打印帧范围，随后单独执行 Viewer 命令。

以下用旧实验的第 18–22 帧查看 DualRep_Dual Joints，也可把路径和帧号替换为 H1 的阶段一输出。`--output` 必须是新目录。

~~~powershell
Set-Location 'E:\3dgs-exp\DuoGS'
$py = '.\.venv\Scripts\python.exe'
$viewer = '.\DynamicGaussianViewer\install\bin\SIBR_gaussianViewer_app_rwdi.exe'
$run = 'E:\3dgs-exp\DuoGS\output\DualRep_Dual\4K_Actor4_Bass'
$track = "$run\stage1\track"
$frames = @(18, 19, 20, 21, 22)
$packed = "$run\inspect_sibr_joints_18_22"

& $py .\utils\pack_sibr_viewer.py --model $track --ply "$track\ckt" --output $packed --frames @frames
& $viewer -m $packed -s $packed -d "$packed/ckt/" -start 18 -end 23 --step 1
~~~

启动参数里，`-m` 指向打包目录，`-s` 显式使用其中的相机，`-d` 指向逐帧 PLY 目录并保留结尾的斜杠。换帧段时，用打包器打印的 `-start`、`-end` 和 `--step`，其中 `-end` 为右开边界。可先加载一小段，再扩大范围。

打包器可跨数据集和方法复用。输入须是与 `cfg_args` 的 SH 布局匹配的 3DGS PLY，文件命名为 `point_cloud_<frame>.ply`，帧号等步长。DualGS 的 Joints 用 `track/ckt`，最终 Skins 用 `ckt`，相机元数据选对应的运行目录。ftgspp 用第 4 节导出的 SH 3 PLY，并提供同坐标系的相机及匹配的启动元数据。[SIBR 打包脚本](../../utils/pack_sibr_viewer.py)

#### 查看 Skins 或 Joints + Skins

DualRep_Dual 的 `--export-legacy` 会直接生成完整的 Viewer 目录，可启动查看 Skins。换帧段时可按导出的 `sequence.json` 核对起止和步长。需要看 Joints 和 Skins 的相对位置时，用打包器的 `--overlay` 将两层逐帧合在一起。两层需要相同的坐标系、帧号和 PLY 属性布局。从同一个 `-d` 目录播放合成后的序列。

~~~powershell
$checkpoint = "$run\stage2\checkpoints\step_030000.pt"
$joints = "$run\stage1\joints"
$legacy = "$run\inspect_sibr_18_22"
& $py -m DualRep_Dual.evaluate --checkpoint $checkpoint --joints $joints --output $legacy --device cpu --export-legacy --frames @frames
& $viewer -m $legacy -s $legacy -d "$legacy/ckt/" -start 18 -end 23 --step 1

# Optional overlay of Joints and Skins for the same frames.
$combined = "$run\inspect_sibr_combined_18_22"
& $py .\utils\pack_sibr_viewer.py --model $track --ply "$track\ckt" --overlay "$legacy\ckt" --output $combined --frames @frames
& $viewer -m $combined -s $combined -d "$combined/ckt/" -start 18 -end 23 --step 1
~~~

#### 在 Viewer 中运镜和逐帧查看

- **相机。** 在 `Mode` 中选择 `FPS`、`Orbit` 或 `Trackball` 自由移动。打包的相机用于初始化和定位，`Snap to` 可跳到指定标定机位。
- **时间。** 关掉 `Play` 后，拖动 `Frame Id` 或点击 `prev`、`next` 逐帧查看。`Frame Id` 是从 0 起算的序列索引，本例的 0 对应原始第 18 帧。打开 `Play` 会循环播放已加载的帧。
- **检查遮挡或形变。** 停在某帧绕看，可检查局部结构。从选定的观察位置播放，可检查遮挡、重新显露和闪烁。相机也可以在播放时继续移动。

[相机控制源码](../../DynamicGaussianViewer/src/core/view/InteractiveCameraHandler.cpp#L531) · [帧播放源码](../../DynamicGaussianViewer/src/projects/gaussianviewer/renderer/GaussianView.cpp#L601) · [V1 导出说明](experiments_v1/docs/implementation_v1.md)

### 4. ftgspp · 导出一次，复用到评测与查看

在 FreeTimeGSPlusPlus 的运行环境中执行导出。指定训练结果目录，里面应有 `gaussians.pt`、`config.toml`，且配置中的训练 memmap 可访问。导出器用实际存储的时间戳求值高斯位置和不透明度，保留原帧号。下例用默认的全部训练帧，试看片段时可以加 `--frames 90 91 92`。

~~~powershell
Set-Location 'E:\3dgs-exp\FreeTimeGSPlusPlus'
$exporter = 'E:\3dgs-exp\DuoGS\plans\DualRep_Dual\experiments_v1\scripts\export_ftgspp_ply.py'
$trained = '<包含 gaussians.pt 和 config.toml 的 ftgspp 训练目录>'
$ftgsPly = 'E:\3dgs-exp\DuoGS\output\FreeTimeGSPlusPlus\actor4_bass_v1_074_115\ring8\ply'
uv run --with plyfile python $exporter --run $trained --output $ftgsPly
~~~

输出 `point_cloud_<frame>.ply` 和帧号／时间戳清单 `export.json`。导出目录可用于第 1 节评测、第 2 节直接导入，或第 3 节打包。保存原始 Actor4 Bass 帧号时，评测能直接配对 74–115 帧。若外部数据曾重编号，先按映射还原帧号和坐标，再评估。当前 ftgspp 稀疏训练仍按 V1 先导的初始化隔离条件准备。[ftgspp 导出脚本](experiments_v1/scripts/export_ftgspp_ply.py) · [V1 稀疏先导](experiments_v1/docs/actor4_bass_h0_h1_v1.md#ftgspp-v1-pilot)

## 文档与脚本管理

总计划放在 `plans/DualRep_Dual/plan.md`。每轮按已有 V1 结构管理，`experiments_vN/docs/` 放方案、实现记录、评审和结果说明，`experiments_vN/scripts/` 放数据准备、训练入口与评估辅助脚本。实验代码位于仓库根目录的 `DualRep_Dual/`，具体命令和数据划分以各版本的实验文档为准。[V1 H0/H1 原始设置讨论](https://chatgpt.com/s/t_6b0689147a888191b7c9598adc357422)

