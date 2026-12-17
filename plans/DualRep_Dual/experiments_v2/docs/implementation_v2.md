# DualRep_Dual V2 实现蓝图与变更索引

## 0. 改动索引与恢复入口

| 编号 | 日期 | 范围 | 影响、证据与恢复 |
|---|---|---|---|
| V2-D001 | 2026-12-16 | 新建本目录 [研究计划](plan_v2.md)、[方法推导](method_v2.md)、[实验协议](experiments_v2.md) 与本文 | 文档设计和静态审查。未修改训练源码、配置、损失、梯度或 checkpoint，未执行测试、训练或评测。源码参照 `e1328ff367fa98ed3a69bdfe1f5dfa3d79b1ec40`；文档以实际 Git diff / 后续提交追踪。 |
| V2-D002 | 2026-12-17 | 修订本目录四份 V2 文档 | 加入 H4a 旋转补偿、两版滤波、M2 收敛与异常播种、M3 门与替换正则、换代刷新、种子与资源分级。仅文档，沿用 D001 代码基点，无配置或 checkpoint 变化。未执行项目测试或训练。回退按四文件补丁反向校验，保留 D001。 |
| V2-D003 | 2026-12-17 | 新增[实验总览](overview_v2.md)，更新两级 AGENTS 与总纲导航 | 统一跨版本文档分工及进度、假设、决策同步规则。按实验协议核对内验划分、证据边界与归档入口。仅文档，无源码、配置或 checkpoint 变化。现有 CPU 合成单测 `python -m DualRep_Dual.tests` 57 项通过，不计作 V2 里程碑验收。未训练或评测。按本批差异回退，保留既有记录。 |

**代码记录为空。** `V2-C001` 留给首个实际完成的代码、配置或测试里程碑。下文的 M0–M4 是计划，不代表已交付。修改前先查本表及对应章节；后续按验收批次追加，不覆盖旧结论。独立文档另用 `V2-Dxxx`，均与方案编号、文件格式版本和 Git 提交分开。

### 首批交付范围

1. 从 M0 开始。先输出依赖与签名清单，再做隔离输入、实际 RNG、颜色与缓存的最小验证。维持全关行为，禁止改写 V1 存档。
2. M1 先交不依赖 CUDA 的矩阵和评分器夹具，再交冻结快照取证器。评分器放在实验脚本侧，训练模块不得导入评分真值。缺少独立轨迹时只报告合成验证。
3. 交付变更文件、测试命令与结果、未覆盖分支、异常复现入口和下一步判断。此批不实现 M2–M4 的训练干预。核对当前两级 AGENTS 已按 V2 记账，不重复更改规则。

下表中的路径为职责建议。优先复用可测试的公共函数及显式策略注入。只有签名、依赖或状态不兼容时新增薄适配层，禁止为不同消融复制整套循环。

> 新记录模板：编号、日期、关联或替代编号、目的与假设、涉及路径和符号、数据/坐标/配置变化、损失与梯度影响、旧档读取与续训边界、测试命令和环境、实际结果与证据路径、未覆盖项、独立审查意见及处置、Git diff/commit 与回退步骤。失败亦登记。

依据：[仓库约定](../../../../AGENTS.md)、[实验包约定](../../../../DualRep_Dual/AGENTS.md)、[研究总纲](../../plan.md)。V1 封存于 [实现索引](../../experiments_v1/docs/implementation_v1.md)（V1-C026 / V1-D009）。[训练设计](../../experiments_v1/docs/plan_train_v1.md)、[历史审查](../../experiments_v1/docs/review_v1.md)用于解释意图；以当前源文件判断现有行为，以[执行记录](../../experiments_v1/docs/experiment_execution_v1.md)和[结果与原始表索引](../../../../output/DualRep_Dual/actor4_bass_v1_074_115/eval/results.md)判断实际跑过的条件。ring4 对齐首帧后仍有前景与几何尾部问题，因此须能区分安全修复、训练配方和方向机制。

## 1. 先隔离 V1，再接 V2

保留 [训练入口](../../../../DualRep_Dual/train.py) 的 `all / stage1 / prepare / stage2`、`--dry-run`、`--joints` 与 `--resume` 语义，以及 `DualRep_Dual.joints.trainer.train_joints`、`DualRep_Dual.skins.trainer.train_skins`。下表左栏为已核实实现，右栏均为**拟建**，相对 `DualRep_Dual/`。根目录 DuoGS 的训练、scene、renderer、utils、子模块和基线配置一律只读。实验驱动和评测脚本另放 `plans/DualRep_Dual/experiments_v2/scripts/`，不回写 V1。

| 现状及限制 | 建议接入点与职责 |
|---|---|
| [配置](../../../../DualRep_Dual/utils/config.py) 与 [Joints 启动器](../../../../DualRep_Dual/joints/trainer.py)：`build_joint_training_command` 管理关键参数，Joints SH 来自 `skins.sh_degree`，V1 第一阶段要求白底 | `v2/config.py` 严格解析独立实验清单；记录展开后的有效配置与 `joint_training_command`，拒绝用 `joints.extra_args` 覆盖受控键。新增背景适配必须另做两阶段一致性回归，不能只改 Skins。 |
| [训练副本](../../../../DualRep_Dual/joints/training_loop.py) 的 `train_joint_frame` 调用原 Scene 和图 | `joints/v2/` 内隔离受控循环、继承检查、稳定图和运动策略。保留许可头、真实来源映射及 `joints/training_provenance.json`，签名覆盖真正运行的依赖。 |
| [轨迹读取](../../../../DualRep_Dual/joints/joint_trajectory.py) 与 [输入检查](../../../../DualRep_Dual/skins/joint_input.py) 校验冻结帧及属性 | `observability/{render_stats,field,archive}.py` 分开负责渲染取证、矩阵运算及只读伴随归档；不扩写旧 JointFrame。 |
| [位置工厂](../../../../DualRep_Dual/skins/positions/factory.py) 当前仅识别 `local_anchor`；[Skins 训练](../../../../DualRep_Dual/skins/trainer.py) 组织抽样、监督、优化 | 新增 `skins/positions/directional_anchor/`，按策略 ID 惰性构造和恢复；`skins/v2/relocation.py` 独立管理换槽。公共训练器不解释 owner 私有几何。 |

**运行前置检查。** 每组绑定原始帧号、帧步、fps、图像/相机清单及哈希、训练/开发/最终留出划分、标定与尺度来源、初始化具体文件和生成视图、背景、掩膜、分辨率、随机流、预算与硬件。`prepare_joint_initial_ply` 可优先命中已有点云或 COLMAP 转换；正式对照必须验证**实际使用**的 PLY 哈希及来源，不能只检查 YAML 或随机种子。[StreamingDataset](../../../../DualRep_Dual/utils/data.py) 的 COLMAP 自动留出规则不能替代显式机位清单。按清单生成训练专用输入，重新计算初始化和归一化，分别核查 Scene 实际相机名与 `dataset.train_names`；[训练副本](../../../../DualRep_Dual/joints/training_loop.py) 的 `report_joint_training` 会在指定步（默认 15000、30000）调用 `scene.getTestCameras()`；正式训练前断言测试相机列表为空并停用该测试分支，必要诊断只用训练内开发集。最终评测单向读取冻结结果，开发指标不进入训练统计。

### 1.1 M0 的四项验收

- **随机流。** Joints 调用的 `utils.general_utils.safe_state` 会将 Python、NumPy、Torch 重设为 0。V2 在此后、任何随机抽样前注入已签名的真实种子，核查子进程实参、随机 PLY、相机栈、Skins 初始化与采样。用根种子和阶段名经固定 SHA-256 分派独立子流，归档映射。配对方法共用对应流，取证、换槽、LPIPS 初始化不消耗相机流。恢复时先构造依赖再恢复 RNG，验证同种子可重放、异种子实际变化。
- **背景。** 根目录 arguments 的白底布尔默认 True 且使用 store_true。在实验包适配入口显式解析 bg_mode（white/black），解析后、构造 Scene 前同步 dataset.white_background、渲染底色与两阶段监督。带真实背景的 RGB 原样保留，渲染清屏色不等于抠除真实背景。黑白差分夹具验证输出，原 CLI 不改。
- **缓存。** 默认 mapping_cache_frames=1、joint_cache_frames=2。先测当前帧加相邻帧与跨参考帧随机读取。V2 在 CPU 预算内常驻已核验的不可变参考帧，映射缓存至少容纳同时求值的两帧，超限用有界淘汰。磁盘重新读取必须验哈希，禁止以跳过校验提速。记录读盘次数、散列耗时、命中率、峰值和前后输出一致性。改变 keyframe_stride 会改变播种，另列实验。
- **输入。** 记录加载器实际消费的训练相机、初始化与归一化来源。缺号、重复、拆分交叉、错误来源的共享缓存均须在开训前失败。

拟把 `joints_mode / skins_mode / graph_safety / relocation / perceptual / temporal_window / binding / observation_spec` 作为独立签名轴。未声明 V2 的旧配置走旧路径，不注入改变旧哈希的默认字段。V2 显式拒绝未知键、无效尺度、非正步长、非正阻尼、冲突模式、过期归档和被占用的输出目录。预览只打印解析结果，不加载 CUDA、图像或创建运行目录；真实运行另做输入核验。

## 2. M1：只读观测，不先改优化器

**接口草案。** `collect_view(snapshot, frame, train_camera) → ViewEvidence`；`reduce_frame(evidence, spec) → FrameField`；`write_shard(field, provenance) → shard_hash`。输入是该帧同一参数快照，不是训练中不同迭代拼成的多视角记录。逐机位流式处理，一机一票，拒绝重名、缺机、缺帧或混入其他快照；无观测是有效状态，读取失败不是无观测。全程 `no_grad`、与训练 RNG 隔离，不触发参数投影、学习率步进或优化器更新。

### 2.1 光栅器接口必须先验真

- [render](../../../../gaussian_renderer/__init__.py) 返回的 `visibility_filter` 是 `(radii > 0).nonzero()` 索引，不能当布尔可见掩码；`gaussian_depths` 不是逐像素期望深度。按 [C++ 分配分支](../../../../submodules/diff-gaussian-rasterization/rasterize_points.cu) 与 [CUDA 累加分支](../../../../submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu)，传同设备连续 CUDA FP32 全一图 `pixel_weights[H,W]`（首维须大于 1），检查 `accum_blend[N]` 存在且有限非负。它在通过截断的像素累加 $C=\sum_p T_{ip}\alpha_{ip}$；`accum_count` 是贡献次数，`accum_weights` 只是像素权值之和，不能冒充混合贡献或带混合权的残差。
- 记录实际加载的扩展二进制哈希，先用遮挡小场景验证前后层的贡献与整图 alpha 总和吻合。接口缺失或运行二进制不一致立即阻断主组；近似可见性只能另命名、另评估。RGB 残差按[方法](method_v2.md)从训练 RGB 渲染与对应目标的投影中心小窗独立计算，不取留出图或伪真值。跨边界、空窗、遮挡、像素支持面积及尺度分别记数；保留原始贡献以排查大图元偏置。
- 深度诊断复用 [V1 公式与坐标约定](../../experiments_v1/scripts/eval_v1_geometry.py) 的 `render_depth / sample_view`，不导入留出评测执行流。齐次行向量 `[xyz,1] @ world_view_transform` 取相机 z；另设黑底、`separate_sh=False`、`convert_SHs_python=False`，传 `override_color=[clip(z,0,Zmax)/Zmax,1,0]`。不能照搬 Skins 的 `separate_sh=True`，否则覆盖颜色分支未定义 `dc`。取第二通道为 $A$，第一通道乘 $Z_{\max}$ 为 $AD$，先插值 $AD,A$ 再在有效域相除；近零 alpha 标无效，另计深度截断，不能填成正确的零误差。评测前景阈值与训练贡献门限独立。见[几何指标说明](../../../../Notes/3d_geometry_evaluation_metrics.md)。

### 2.2 矩阵、坐标与归档

`xyz[N,3]` 和光心统一世界系；先检查有限性、正深度、光心距离及采样域，再归一化光线。按方法定义以 $w=C/(C+C_0)$ 聚合 $S,H$、有效机位数 $n$、有效样本量 $n_{\rm eff}$ 和残差。$S>S_{\min}$ 时求 $M=H/S$，分别解归一化和累计两版，记录滤波器 ID、阻尼、支持门与实际启用的 $F$，$W=I-F$；不显式逆秩亏矩阵。总权不足时原样留存 $H,S$ 作诊断，$M$ 仅以零占位且 `valid=false`，$F=0,W=I,q=r=0$。单机仍保存方向谱，M2 自身门及单机 Skin 门关闭。单机 Joint 仅在 M3 valid 或混合门且 Skin 证据通过时允许参与。有效权重分母、间距、残差尺度、窗口长度均须在除法前检查；禁止先对全量做 `0/0` 再用 `where` 遮盖。输入异常报帧、视图、层和 ID，不能用 `nan_to_num` 修补。

按图元分块，矩阵在关闭混合精度的 FP32 或更高精度下处理，FP64 作 CPU 对照。保留对称化前误差、特征值范围、迹、残差、有效比例、求解失败和回退原因。存矩阵而非只存一条弱轴；重根只比较子空间投影。相机流式释放 RGB 与深度，精确加权中位数可分块暂存每机标量，不把全序列的像素、邻接表和矩阵常驻 GPU。报告帧耗时、CPU/GPU 峰值、缓存命中率和归档字节数。

**伴随档（建议 `observability/<stage>/<snapshot>/`）**：独立清单 + 分帧 CPU 分片，先写临时文件、回读校验、最后发布完整清单。既有 `DualRep_Dual-joints` v1 仍只读。

| 层级 | 最少保存项 |
|---|---|
| 清单 | 格式版本、代码/配置/二进制/源快照/轨迹 index 哈希、训练机位白名单及顺序、标定哈希、帧列表、fps、坐标与旋转约定、世界单位和米制换算依据、阈值、统计定义、分片哈希。未知米制不换算 cm。 |
| 帧与身份 | `frame_id`、秒时间 `(frame_id−first_id)/fps`、stage、快照步、持久 joint ID；Skin 用 `(slot_id,generation)`，另存父代、owner、参考帧、映射版本和有效期。位置、旋转、spacing、邻居与权重可用不可变哈希索引回取；保留 fallback、遮挡/出界原因和时间激活。 |
| 观测 | `S,n,n_eff,e,q,r,valid`，`H,M,F,W` 的六个独立分量（顺序 xx,xy,xz,yy,yz,zz），谱与间隙、逐机贡献/可见标记、残差有效标记；另记实际位移、约束响应、饱和率和梯度统计的采样步与分母。字段分清世界距离、秒、像素及无量纲量。 |

V3/H6 将来可在**独立只读分析**中按身份连接不同帧，统计再出现率、对应可用率与弱方向误差占比。只预留数据，不跨帧累加信息、不生成邻帧监督或优化目标。独立真值或留出误差只能在冻结后另表关联，训练读取器不接收该表。V4/H5 仅预留带身份与版本的 Skins 诊断导出，不提供 Joints 写接口。

## 3. M2：Joints 只替换一次帧间预测

1. **安全对照先行。** [原图](../../../../utils/graph_utils.py) 的 `graph_init` 直接用指数除以行和，远邻行可能全部下溢。实验副本按 ID 排除自身，限制 $k\le N-1$，有有效边时按行减最大有限 logit 后归一化。无边行独立跳过邻域项并记录，不能把无穷距离变成均匀邻居。区分数值下溢与真实孤立：对很远的有限最近邻即使归一成功也记录距离，拒绝跨物体传播的物理门限另做消融。保留原图行和异常计数。首帧 `graph_init(k=8)` 与归档 `graph_k` 不是同一个旋钮。
2. **固定身份后再取证。** 首帧保留原增密、剪枝与按步长抽取，记录实际点数，不假设恰好等于 `joint_gs_num`。末次拓扑变化后确定行 ID。后续保持冻结的 SH、尺度、opacity 与原位置/旋转优化；首帧 L1+SSIM、后续 L1、原图项、SH 调度与 `iteration < opt.iterations` 的更新边界不顺手改动。 首帧在固定身份后记录各 ID 的 $n,S$、残差、最近邻距离、孤立原因；沿 ID 追踪后续误差及所有播种帧的 owner 分布。A-safe 只修数值，保留原播种。独立 seed-filter 对照仅在当前播种帧剔除无支持或单机且空间孤立的候选，距离阈值训练内锁定。使用相同帧配额与独立可重放的排列补足预算。空候选整帧退回原采样并记录，禁止偷偷删 Joint、重排行或使用未来信息。
3. **时序与单位。** 已完成帧 $t$ 的 `regular_term_setup` 给出本处理间隔的原始位移 $v_t$，不是米/秒。用本帧训练视图冻结的 $F_t,q_t,r_t$ 与可信邻域 $\bar v_t$ 计算下一帧增量 $\hat v_t=\mathrm{cap}_L[\bar v_t+q_tr_tF_t(v_t-\bar v_t)]$，在 `regular_term_setup` 之后、`complete_frame` 之前仅生成并保存一次下一帧预测，原值和预测值分存。首帧无历史，起始增量为零；无支持、单视角、无可信邻居按方法回退并分别计数。非等时间步不得直接复用旧位移。当前未完成帧和未来帧的图像不得参与该预测。
4. **防止重复外推。** [Scene](../../../../scene/__init__.py) 加载上一 PLY 后已执行 `_xyz += warpDQB.xyz_velocity`，异常还可能退回初始点云。V2 在进入 Scene **之前**替换传入的速度，不在返回后再次加。加载前核对上一处理帧 ID、时间戳、行 ID 和张量形状；加载后验证实际路径、哈希、点数、行序、冻结属性与 `xyz_prev + predicted_delta`，非首帧任何回退直接失败。帧内恢复以保存的模型为准，不对已恢复参数再加速度；帧末保存下一帧待用增量及产生它的帧号。
5. **隔离 ARAP。** 原 `compute_rigid_loss` 用有向边、中心相对旋转和全局求和，梯度仍能到邻居。主组保持不变；附加项默认冻结整个目标 $x_j+R_i^{\rm rel}(x_i^--x_j^-)$，仅更新中心位置。只冻结邻居位置且保留中心旋转梯度是另一独立对照。用非零残差夹具对新增项单独求导，再查总梯度。分别测中心与邻居梯度、跨物体错误传播、飞点与速度尾部，不把正则归一化变化算作方向收益。

## 4. M3：冻结 Joints，按帧计算 Skins 响应

`build_joint_archive → FrozenJointTrajectory → validate_joint_input` 后绑定 `index_hash`、逐帧校验和与持久 ID。相同 Joints 分支内，Skins 各组复用同一初始化及 A 的 warmup 终点完整快照；跨 Joints 变体按各自归档配对重建，不能偷用另一轨迹的场。由该快照一次遍历每帧训练机位，固定 owner 的 $F_J$ 和本槽实际 $F_S$。取证在候选机制打开前完成，不能用最终模型重造训练门控。无换槽主对照固定快照。换槽与方向并用时按第 5 节刷新，同日程无换槽刷新另列。

**拟议策略接口。** `evaluate(frame) → SpatialState` 保持现有返回结构；新增显式 `directional_terms(frame, state, field)`，不能依赖“最近一次 evaluate”全局缓存，因为原训练循环还会查询相邻帧。[LocalMapping.get](../../../../DualRep_Dual/skins/positions/local_anchor/mapping.py) 返回 `baseline / offset_transform / owner_rotations / indices / weights / fallback`；[LocalAnchor.evaluate](../../../../DualRep_Dual/skins/positions/local_anchor/model.py) 的 `offset_transform` 是线性混合后的传输 $T$，不保证是正交矩阵。不得用 $T^\top$ 充当逆或改成投影后的高斯旋转。

- 保留共享参数 `offset[N,3]`。每帧先算 $R=\text{spacing}\times\text{offset_radius}$、$\delta=R\tanh(\text{offset})/\sqrt3$、$u=T\delta$。按该帧、该 owner 与该槽在世界系组装 $B=W_JF_SW_J$，按方法 4.2 显式选择 strict、valid 或仅单机切换的门。字段、映射及门停止梯度；$u$ 保持可微。无效映射、空支持或新代未取证不放宽，记录原因。禁止对共享参数作逐帧原地投影。
- **一次只改一个因素。** 分开配置原始、附加、替换和放宽模式。附加正则按方法逐槽计算 $\lambda g\,u^\top(I-B)u/R^2$ 并按预注册分母归约；`weighted_loss` 对 `position/` 项直接相加，系数只施加一次。放宽组用 $(I+\beta gB)u$，对照共享相同预算与安全上界。`xyz` 和 owner 局部 `local_residual` 必须从同一个实际位移生成；旧的邻帧正则仅比较已有局部修正，不接入新邻帧观测目标。记录实际世界位移、相对原半径、每轴响应与梯度；当两层信息相同，核验最大响应不超过 $4/27$，不因低触发事后改阈值。
- **替换路径。** 使用当前帧的 $d=\tanh(z)/\sqrt3$ 和已停止梯度的 $K=\alpha gT^\top BT$。在位置策略返回前将 position/local 这一键替换为 $\lambda_0\,\mathrm{mean}_i[d_i^\top(I-K_i)d_i]$。保持 position/shape 与原时域项，禁止重复加 local。G/X 在局部 $K$ 上生成。检查 $\alpha=0$、门关闭、秩亏 $T$、不同帧累积到同一 offset 的梯度以及同一帧多次求值不串状态。
- 对 H4，在各层明确替换的**作用算子**，为 G、D、同谱错向及简单标量保存有效门、迹、谱和轴向对齐误差。先构造被比较的算子，再做等迹或同谱控制；不把独立旋转两个因子造成的乘积谱变化当纯方向差异。GG/DG/GD/DD 每条边只变一层。H3 的 Seed-only、A0、A、A-Unbounded 与 V2-Confidence 分别记录播种、绑定、邻居和实际边界；A0 固定邻居身份不等于冻结每帧权重。
- H2 在 [TemporalAppearance](../../../../DualRep_Dual/skins/temporal.py) 使 `temporal_opacity(time)≡1`，保留空间 opacity，冻结 `times/durations/gates`，移出优化器和相关正则，禁用无效投影；只关闭 `marginal_gating` 仍有高斯时间窗。保留 V1 warmup 的空间梯度置空与 scheduler 前进顺序，除非另立对照。

## 5. M4：回收和训练 LPIPS 是两个独立开关

**固定预算换槽事务。** 不改变槽数，不以单个随机帧的低 opacity 判死。按训练时间窗记录每槽的有效采样覆盖、峰值与累计混合贡献、时间窗激活、连续低贡献轮次、出生步与冷却期。覆盖不足、仅暂时遮挡、尚未覆盖自身有效时间段或刚换代，均不得回收。死亡门限、检查频率、单轮上限、供体策略及随机流预先锁定。候选排序和并列裁决可重放；没有合法供体就报告空操作，不复制异常值。

**M4a 第一版可复现规则。** 先在冻结 A 开发。按预定检查步对所有训练帧统计，要求连续两次完整覆盖且每次峰值、累计贡献均低于预登记阈值，冷却至少两个检查周期。未能区分持续遮挡与死亡的单独标未知并保护。按累计贡献升序、槽号破同分选目标，单次上限、阈值和检查步列入清单。候选供体需非目标、冷却结束、映射合法、有效多视且有贡献。按累计贡献降序取互异供体，数量不足则缩减本轮。先无扰动复制局部锚点和时间状态作确定性对照，子代与供体均重置优化器行。对基础不透明度 $a$ 在概率域各取 $1-\sqrt{1-a}$ 再转 logits。只在中心且时间因子为 1 时保证合成透射一致，非中心、时窗与排序可能引入误差。报告分拆前后训练图差、重合率与后续分离程度。完全对称可使双槽长期重合，因此独立比较局部反向小扰动，幅度按 spacing 预定，检查硬界、确定性和恢复。

1. 在 `optimizer.step → scheduler.step → project_parameters` 后、保存 checkpoint 前设事务边界。只读构造 `RelocationPlan(step, transaction_id, old_generation, targets, donors, new_state)`。目标互异、供体与目标不交叉，所有行按旧快照取值；校验 owner、参考帧、spacing、时间域、有限性和总数。
2. 在暂存区同步重建种子 xyz/旋转/尺度/外观、`owners/ref_frames`、半径与基础 log-scale、局部 offset/scale/rotation、SH、opacity、时间中心/宽度/gate、谱场有效位、贡献历史和谱系。供体若被分拆也列入受影响集合。换代后 `generation += 1`，旧观测不能复用。新代进入 pending，绝不继承旧代或供体的方向矩阵。
3. 保留参数对象和优化器参数组引用。按行清零被重置参数的 Adam 一阶、二阶矩及存在的 AMSGrad 状态，清除残余梯度；未触碰行逐位不变。V1 Adam 的 `step` 可能是整张参数共享的标量，不能为新行把所有历史计数清零。主方案保留组步数，说明偏差修正差异；逐槽步数属于新优化器对照。
4. `LocalMapping` 构造时已生成 owner 候选池，且只按 frame 缓存。换代必须同时重建池、种子引用、所有受影响帧缓存、伴随场索引和设备镜像。首版选择全量失效；若后续做局部优化，以归档哈希、映射配置、代次摘要、帧号和快照版本为键，对照全量重建。
   - 同时启用回收与方向时，在暂存区关闭新门，基于换代后的共同 A 位置规则，用 no_grad 在各帧训练机位重新取证所有受遮挡排序影响的槽。首版全帧全槽刷新，Joints 仍冻结。新代在统计提交前不能进入下一训练步。区分完成取证但支持不足与统计缺失，后者阻断发布。仅刷新对照用相同检查步和位置规则。记录版本、刷新耗时、额外前向数、有效槽占比和贡献份额。
5. 先验证完整新状态，再一次发布，记事件、前后哈希、供体/目标、原因与 RNG。未完成事务不得对外可见；中途失败停止并回到最后完整 checkpoint，从已存游标和随机流重放，不双重回收。事件日志只认已提交游标，不能拿半写入日志推进模型。 同步保存字段哈希、最后刷新步、下次检查步、冷却与低贡献计数。恢复后核对第一笔事件及渲染，禁止漏刷或二次升代。

**LPIPS。** `skins/trainer.py` 的 `reconstruction_losses` 已支持 `train.losses.perceptual`，非零时构造冻结的 AlexNet LPIPS。复核预测裁剪和双方 $[-1,1]$ 归一化、背景、权重版本及梯度只传回预测；额外记录首步初始化成本和显存。训练 LPIPS 开/关与评测 LPIPS 分离。对照组使用相同相机/帧抽样序列，避免可选网络初始化消耗 RNG 导致假差异。回收 × LPIPS 至少可重建四种组合，方向比较不得同时更换这两项。

## 6. 恢复、兼容与证据输出

- [dispatch.identify_resume](../../../../DualRep_Dual/training_resume/dispatch.py) 现仅接受两个已知 format 且整数 `version=1`；[JointTrainingResume](../../../../DualRep_Dual/training_resume/joint_resume.py) 对源文件字节做签名，连改动分派器也可能使旧档失配。优先在旧分派前按显式实验模式路由至独立 `training_resume/v2/`，不改旧签名输入、不放宽检查。若必要修改命中签名，旧训练续跑须回到匹配的原提交和环境；不得仅因模型可渲染就称可续训。
- [SkinTrainingResume](../../../../DualRep_Dual/training_resume/skin_resume.py) 现有 `training_signature` 只覆盖 data、skins 及筛选后的 train，不能自动保护新增顶层项。V2 单独声明格式、版本、位置策略 schema、算法清单及依赖哈希。区分纯推理、指定 V1 快照初始化新实验和完整续训；前两者不继承错误的训练游标。缺状态、错阶段、配置或轨迹不匹配、乱序 ID、损坏分片、未知版本均明确拒绝，不静默迁移或覆盖原档。
- 完整状态除模型、优化器、scheduler、CPU/CUDA 与采样 RNG 外，Joints 保存当前帧、迭代、相机栈、图、前帧、原始与待用增量、是否已继承、已完成 PLY 哈希；Skins 保存 seed construction、代次、槽位历史、事务游标、warmup 快照和观测档哈希。映射缓存可由已签名输入确定性重建；**影响渲染的场不可缺失**。先加载并校验依赖，再恢复随机流。比较连续与断点后的下一相机、帧、损失、事件和参数。
- 每次运行独立产出有效清单、分阶段日志、检查点、观测索引、回收事件及资源表。评测另存逐帧逐机原始表与汇总脚本版本，记录缺失、无定义分母、掩膜、有效数和覆盖。时间拆分预处理、Joints、建档、Skins、回收和评测；记录同步计时方法、额外渲染数、峰值 VRAM、FPS、部署必需字节与完整训练归档字节。任何推理必需的旁路文件都计入部署，不将槽位有效率换算为加速比。

## 7. 测试与放行条件（均待执行）

本地用 `DualRep_Dual/tests/test_*.py` 与 `python -m DualRep_Dual.tests`，测试目录保持忽略，不强制提交。运行包不得导入测试包，导入训练模块不运行训练。四空格、语义分段、必要的简短英文注释写明形状、坐标、单位、设备和梯度。核心依赖惰性导入，CPU mock 不替代 GPU 验证。

| 验证面 | 最小构造及必须断言 |
|---|---|
| M1 数值与坐标 | 零支持、单光线、反向共线、正交、均匀球面、重复机位、极端权重。非空 `tr(M)=2`，特征值在 $[0,1]$，正交换基后 $F'=QFQ^\top$；同谱错向不改变谱。FP64 解析例误差目标 $10^{-9}$，正常条件 FP32 与参考绝对误差目标 $10^{-5}$；病态条件另报条件数与求解残差。 |
| H4a 评分器 | 用离心查询绕固定点旋转 90°，已知刚体和正确 Joint 旋转应给零误差，纯位移产生解析偏差。平移时两式一致。近共线局部拟合、错误 ID、缺失位姿分开记数。 |
| M1 光栅与数据隔离 | 单点、前后两层、黑白背景差分、空 alpha、越界和亚像素平移，比较解析合成、预乘插值与真实 CUDA。替换隔离测试夹具的留出图和真值、阻断其读取，训练输入哈希与观测张量不变；故意插入测试相机须拒绝。 |
| M2 图与恢复 | 单点、重复坐标、极远孤点、跨物体边、常速平移和刚体旋转；无 NaN，非空行和为 1，空行有记录。验证首帧零增量、后续只加一次、损坏 PLY 拒绝、帧内及帧末断点一致，比较原 ARAP 与新增项两端梯度。 |
| M3 映射与梯度 | 非正交混合、非交换矩阵、重根、不同 owner、同槽不同帧与逆序访问；比较显式矩阵乘法、双精度有限差分和自动微分。固定映射与门，避开离散切换点，检查共享 offset 收到梯度，冻结 Joints/观测无梯度；替换零系数复现 A 的 local 值和梯度，单机 Joint 与单机 Skin 回退不同，H2 全时常驻且无无效梯度。 |
| M4 事务与兼容 | 短暂不可见不回收；强制换 owner 和参考帧后，对比缓存与全量重建；断电注入覆盖准备、写入和发布，验证不漏不重、总预算固定、未变行及状态不变。旧配置/归档/检查点正反例，LPIPS 开关与采样序列一致性。 |
| 评测回归 | 对固定小样本手算前景、空掩膜、Best-2、Front、Ghost、共识覆盖及分母；按 [V1 评测](../../experiments_v1/scripts/eval_v1_geometry.py) 核对口径。只有相同 Actor4 Bass 划分才以 42×10 检查完整性，不将 420 套用其他场景。复算原始表，异常行和负结果保留。 |

每批先跑 CPU 合成与兼容测试；涉及真实损失、CUDA、投影或换槽时，再于临时目录用 5–50 步真实前反向和保存恢复冒烟，专门构造可触发目标分支的短日程。日志区分未触发、预期零梯度和异常零梯度，检查梯度有限、显存及重复恢复漂移；清理临时产物，不占用正式输出。高风险变更按总纲做 2+1 独立审查：两份不互看结论的数值/梯度与工程/恢复审查，再逐项核对需求、结果与争议。未通过则停止对应分支，记录复现条件和修复编号。**测试通过只表示实现符合定义，不代表 H4 成立。正式训练须由用户手动启动或另行明确授权。**
