# DualRep_Tao 两阶段训练整合方案 v1

## 0. 文档状态与源码基线

2026-11-20 建立 v1 规划，后续将源码 review、实现计划和预处理说明合并到本文件，同时补充动态重建的源码参数对照。训练代码、环境构建和实测结果待实施。后续修改训练行为或持久化格式时，在本计划记录实际变更、源码依据、兼容影响与验证结果。

| 对象 | 本地位置 | 核对 revision |
| --- | --- | --- |
| TaoGS | `E:/3dgs-exp/TaoGS` | `4f7bb76b49bb45947f65d23a39d7efcef5e60337` |
| 原版 DuoGS 和 DualRep_Dual v1 | `E:/3dgs-exp/DuoGS` | `b0e90a48904bbeb722733a9042e643b80990cbc3` |
| FreeTimeGSPlusPlus | `E:/3dgs-exp/FreeTimeGSPlusPlus` | `e5d5342c9ae07d27dc48644e3819a72a005e9030` |

本文的「原版 DuoGS」指本仓库根目录的训练实现。它 fork 自官方 DualGS。默认值与生效行为以表中的本地 revision 为准。来源见 [DuoGS README](../../README.md)、[DualGS 论文](https://arxiv.org/abs/2409.08353)、[TaoGS 论文](https://arxiv.org/html/2509.07653v1#S3) 和 [DualRep_Dual v1 对照方案](../DualRep_Dual/plan_train_v1.md)。

## 1. 目标与设计

第一阶段以 TaoGS `motion` 为 joints 训练底座，逐帧跟踪稀疏运动高斯，按可见性、光度误差和前景约束吸收新点、裁剪旧点并更新变形图。整段序列完成后，冻结变长的 joints 轨迹。第二阶段沿用 DualRep_Dual v1 的总体做法，从若干帧的 joints 派生 skins，以冻结的运动轨迹约束几何，通过 ftgspp 风格的时间边缘化表示外观，在整段序列上联合训练共享 skins。算法来源见 [TaoGS §3](https://arxiv.org/html/2509.07653v1#S3) 和 [FreeTimeGS++ §3 和 §5](https://arxiv.org/html/2605.03337v3)。

| 层级 | v1 的职责与可变状态 |
| --- | --- |
| 阶段一 joints | 延续 TaoGS 逐帧 motion 算法。活动集合、点位姿、外观属性和局部图都可随帧变化。 |
| 阶段交接 | 以 TaoGS 相邻帧 survivor 映射恢复全局稳定 ID，归档活动区间和逐帧属性。二阶段只读使用。 |
| 阶段二 skins | 固定全序列参数槽位与 owner。活动集合随 owner 的存在区间变化，区间内学习时间可见性与有界局部几何修正。 |

首版采用独立的 `DualRep_Tao` 入口。阶段一运行指定版本的 TaoGS `--stage motion`。阶段二继续使用本仓库 DuoGS renderer 和已有 DualRep_Dual 时间公式。原生 TaoGS `appearance` 作为对照。ftgspp 的自由速度场、UFM 初始化、颜色校正和 relocation 留作独立实验。

## 2. 与原版 DuoGS、DualRep_Dual 和 TaoGS 的对比

| 环节 | 原版 DuoGS | DualRep_Dual v1 | 原生 TaoGS | DualRep_Tao v1 |
| --- | --- | --- | --- | --- |
| 调度 | 默认同一帧依次训练 joints、skins，再进入下一帧 | 首先完成整段 joints，再训练共享 skins | 首先跑完整段 motion，再逐帧训练 appearance | 延续整段两阶段调度，第一阶段调用 TaoGS motion |
| joints 身份 | 首帧增密并抽稀，后续复用固定行身份 | 归档检查固定行身份、数量和冻结属性 | motion 点可随帧增删，`aval_indices` 记录相邻帧存活点的行对应 | 新旧点集合滚动变化，使用 survivor 映射恢复稳定 ID |
| skins 驱动 | 用固定的首帧映射和 DQB，逐帧优化 skins | 稳定 owner、受限候选池、逐帧局部映射 | 沿 motion 图边派生 appearance，随锚点增删并由存活锚点驱动变形 | owner 使用全局 joint ID，候选先按参考帧和当前帧的共同活动集合筛选 |
| skins 时间 | 保存逐帧的 skins | 一套共享 skins 参数，使用时间中心、时宽和门控 | 用上一帧变形结果及新派生点初始化当前帧，逐帧拟合并保存 appearance PLY | 共享时间参数，同时用 owner 生命周期限定渲染与损失参与范围 |

### 2.1 拓扑、跨帧匹配与训练顺序

1. **拓扑变化是运动层最主要的结构变化。** DuoGS 首帧照常增密、裁剪和抽稀。后续帧保留首帧定型后的 joints 行身份、数量与 SH、opacity、尺度，以位置和旋转追踪变形。TaoGS 仍对存活的旧点做速度初始化和图约束优化，同时允许每帧加入新的候选点、裁剪部分点并更新邻接图。算法改变的是高斯及其图的表示拓扑，候选落在新显露的表面、漏拟合区域，或由遮挡、匹配误差产生。它没有执行物体级识别。候选补入已有点集后共同优化。来源见 [DuoGS joints 循环](../../train.py#L134)、[TaoGS motion 循环](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/train.py#L424) 和 [TaoGS §3.1](https://arxiv.org/html/2509.07653v1#S3.SS1)。
2. **跨帧对应先有相邻帧索引，再能恢复全局轨迹。** TaoGS 论文描述全局 GLUT，为高斯分配统一索引并记录活动期。本地公开训练路径保存逐帧 PLY 与 `aval_indices_<f>.npy`。该数组指出上一帧的哪些行存活到当前帧，并按顺序与当前帧的存活前缀配对。当前帧尾部是当帧新增并存活的高斯。沿相邻帧索引串接，即可在离线归档中恢复全局 ID。公开训练路径没有用全局列表去搜索已裁剪高斯或物体身份。来源见 [TaoGS §3.2](https://arxiv.org/html/2509.07653v1#S3.SS2)、[motion 落盘](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/train.py#L540) 和 [相邻帧配对](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/warp.py#L110)。
3. **重现后的 ID 取决于旧点是否已裁剪。** 遮挡期间仍保留的点可以沿 `aval_indices` 延续身份。若原点已被裁剪，且表面重现后通过候选筛选，新点会取得新的身份。一件物体通常由多个高斯近似，跨时间重建也允许数量和分布变化。只对同一套高斯及绑定一致地重编号，图像和几何保持相同。如果重关联会复用旧外观、改变初始化、局部邻居、优化约束或参数预算，就可能改变几何、局部闪烁或新视角 PSNR，幅度要靠重现窗口的对照确定。v1 沿用相邻帧存活身份，允许裁剪后的同一表面重新播种，避免引入长时重关联依赖。
4. **默认调度理解正确。** 原版 DuoGS 的 `--training_mode 0` 在同一帧先优化 joints，再优化 skins，然后进入下一帧，另有单阶段模式。TaoGS 的 `--stage all` 先完成整段 motion，再逐帧优化 appearance。后续帧的 appearance 通过 motion 的存活索引决定哪些外观点继承和变形、哪些移除，并从新增 motion 点派生外观。DualRep_Tao v1 继承 TaoGS motion 与这套身份来源，第二阶段改为整段共享的一套 ftgspp 风格 skins。来源见 [DuoGS 调度](../../train.py#L385)、[TaoGS 调度](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/train.py#L960) 和 [TaoGS appearance 交接](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/train.py#L777)。

### 2.2 运动层参数与实际生效行为

以下为原生训练入口的默认值。每帧迭代数、点数目标、位置 LR 等是不同维度。位置 LR 为乘 `spatial_lr_scale` 前的系数，数值区间表示初值到终值。

| 参数或行为 | 原版 DuoGS joints | 原生 TaoGS motion |
| --- | --- | --- |
| 首帧 / 后续每帧预算 | `iterations=30000`，无 `--subseq_iters` 时后续每帧 `15000`，该参数同时作用于两阶段 | `iterations=30000`，`--motion_rest_iters=6000`，与 appearance 后续预算分开 |
| 帧范围与读取分辨率 | 默认 `[110,200)`，支持 `--frame_step=1` 及跳帧，`-r -1` 自动读取分辨率 | 默认 `[0,500)`，训练循环连续步进，`-r 1`。motion reader 先把图像统一到最接近的 3840/1920/960 宽及对应 16:9 尺寸 |
| 首帧初始化与数量目标 | 优先 PLY，缺失时 reader 有随机点云分支。`joint_gs_num=15000` 仅控制第 15,000 步的按行抽稀步长 | 默认 EDGS/RoMa 多视角匹配与三角化，`--edgs_fps_target_points=20000`。`--densify_target_points=20000` 是首帧优化的独立目标，第 15,000 步按低 opacity 裁剪超出部分，已低于目标时检查报错。支持显式 `--first_frame_init ply` |
| 首帧增密区间 / 检查间隔 | `500 < step < 15000`，每 `150` 步检查，`densify_grad_threshold=2e-4`，`percent_dense=0.01` | `500 ≤ step < 15000`，每 `300` 步检查，首个默认触发为 `600`。梯度阈值 `1.5e-4`，`percent_dense=0.002` |
| 首帧裁剪与 opacity reset | `min_opacity=0.1`，第 `4000` 步之后启用屏幕半径阈值 `20`。每 `4000` 步重置 opacity，白底模式在增密起始步也重置 | `--densify_min_opacity=0.2`，受数量保护约束。`--densify_max_screen_size=0` 默认禁用，设为正值才在第 `3000` 步后启用。motion 循环并未调用周期性 `reset_opacity()` |
| 位置 LR 与公共属性 LR | `3.2e-5 → 3.2e-7`。DC SH `0.0025`，其余 SH `0.0025/20`，opacity `0.025`，尺度 `0.005`，旋转 `0.001` | `6.4e-5 → 3.2e-7`。公共属性 LR 与 DuoGS 相同，后续帧另按旧点梯度规则处理 |
| 后续帧可优化的旧点属性 | 锁 SH、opacity 与尺度梯度，主要更新位置和旋转 | 更新位置、旋转、SH 与 opacity。仅旧点前缀尺度梯度默认乘 `0.001`，新点全属性优化。该系数作用于梯度，实际 Adam 更新量由优化器状态决定 |
| 图像损失 | 首帧 `(1−0.2)L1 + 0.2(1−SSIM)`，其他帧 L1 | 同样区分首帧与后续帧，使用 Taming rasterizer |
| 刚性与图权重 | `k=8`，首帧建立固定的 KNN 图。归一化高斯核 `exp(−d²/l²)`，`l=0.02`，后续 `alpha_rigid=0.05` | `k=8`，归一化逆距离权重，随生灭局部更新。后续 `alpha_rigid=0.025`，当前调用 `weight_scale=1` |
| 尺度、各向同性与 Laplacian | 尺度 `alpha_scaling=1`，按点最大轴处罚高于均值 `×5` 和低于均值 `×0.2` 的情形。默认全帧各向同性 `0.002`，joints 属性正则默认关闭 | 尺度 `alpha_scaling=1`，对各轴超均值 `×6` 部分惩罚。首帧各向同性 `0.001`、Laplacian `2`，repulsion 默认关闭。后续属性时序正则默认开启，SH `5e-4`、opacity 与 log-scale `5e-4 × 0.004 = 2e-6` |
| 拓扑候选与增删周期 | 后续帧沿固定点集优化 | 第 `3000` 步插入。首次后续拓扑增密/裁剪为第 `3600` 步，之后每 `300` 步可触发。候选在两视角中都需反向 visibility 为 `0`，且像素 RGB 平均 L1 误差的两视角之和 `≥0.46` |
| 后续裁剪与图更新 | 复用首帧图的索引 | 当前仍有当帧新增点时才执行，梯度驱动 clone/split 只作用于当帧新点。裁剪条件含 opacity `<0.1`、世界尺度 `>0.1 × extent` 和多视角前景外判断。代码还传屏幕半径阈值 `20`，但增密辅助函数先清零半径统计。旧点每轮最多裁剪当前旧点数的 `1%`（向下取整）。默认更新新点两跳邻域及受裁剪影响的边 |

来源见 [DuoGS 默认参数](../../arguments/__init__.py#L72)、[DuoGS 训练与增密](../../train.py#L49)、[DuoGS 图损失](../../utils/graph_utils.py#L66)、[TaoGS motion 参数](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/arguments/__init__.py#L70)、[TaoGS CLI](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/train.py#L839)、[TaoGS 图损失](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/utils/graph_utils.py#L456) 和 [TaoGS 拓扑裁剪](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scene/gaussian_model.py#L1077)。

两套 motion 优化器都对各属性建立 Adam 参数组，训练循环使用首帧和后续帧各自的图像目标。TaoGS 后续帧从 `cpc` 载入由前一帧位置加位移生成的预测，默认路径用一阶速度。代码有独立的加速度辅助函数。DuoGS 从上一帧拟合 PLY 载入并应用上一帧的显式速度。速度预测提供初值，最终点集仍由当前帧图像和正则共同拟合。来源见 [DuoGS Scene](../../scene/__init__.py#L87)、[TaoGS Scene](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scene/__init__.py#L81) 和 [TaoGS 速度预测](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/utils/graph_utils.py#L758)。

TaoGS 用 RoMa 多视角匹配和三角化提出三维候选，用 CoTracker 的当前帧到前一帧可见性和当前 motion 渲染的误差过滤。`TopoParams` 默认 `num_refs=180`、`nns_per_ref=1`、`matches_per_ref=8000`、`proj_err_tolerance=0.002`，首帧 EDGS 的 `--edgs_init_matches_per_ref` 默认 `16000`。后续前景外检查使用 `kernel_size=15` 和 `view_num_threshold=10`。没有新点时，拓扑裁剪提前返回，纯删除事件的效果需要单独验证。`--no_topo` 直接跳过候选插入，入口仍构造 `TopoHandler`，后续裁剪检查仍在。来源见 [候选参数](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/arguments/__init__.py#L139)、[条件筛选](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/utils/topo_utils.py#L22)、[后续裁剪](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scene/gaussian_model.py#L1077) 和 [训练入口和开关](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/train.py#L907)。

### 2.3 外观层参数与实际生效行为

| 参数或行为 | 原版 DuoGS skins | 原生 TaoGS appearance |
| --- | --- | --- |
| 首帧 / 后续每帧预算 | `30000 / 15000`，可用 `--subseq_iters` 同时调整 joints 和 skins 的后续预算 | `30000 / 10000`，后续用 `--appearance_rest_iters`。论文 §3.2 写为 `6000`，本地源码默认 `10000` |
| 派生与点数控制 | 首帧从 joints 初始化，按每 `150` 步执行增密/裁剪，`min_opacity=0.015`，沿用 opacity reset。后续复用首帧 skins 集合 | `--k=9` 默认每个 motion 点从局部图边派生约 9 个 appearance，默认在距锚点 `1/3` 至 `1/2` 的边段采样，支持 `--random`。后续新点由新增锚点派生，旧锚点裁剪时删除对应 appearance |
| 首帧与逐帧驱动 | 首帧对 skins 本身优化。后续固定首帧 skin-to-joint 映射，KNN 默认 `k=8`、高斯核 `l=0.02`，混合多个 joint 的局部变换驱动 skins | 先按存活映射裁剪旧 appearance，再用存活 motion 点预测非刚性变形。传播时对当前存活 motion 重新查询近邻，默认 `k=8`、归一化逆距离权重。派生时 `--k=9` 是另一参数 |
| 位置 / 变换优化与 LR | 首帧直接优化 skin `xyz`，位置系数 `1.6e-4 → 1.6e-6`。后续优化 `warpDQB.rel_trans`，位置组构造时 `/10`，逐步 scheduler 使用上述系数覆盖组 LR。后续 DC SH、opacity 与尺度 LR 各为首帧的 `/10`，其余 SH 仍为 `feature_lr/20` | 每帧直接优化 appearance 的 `xyz`、旋转、尺度、opacity 和 SH。首帧位置系数 `1.6e-5 → 1.6e-7`，后续 `1.6e-6 → 1.6e-8`。DC SH、opacity、尺度和旋转 LR 后续各为首帧的 `/10`，其余 SH 同为 `feature_lr/20`，另有 `--appearance_dc_lr_scale` |
| 图像损失 | 所有帧 L1+DSSIM，`λ=0.2` | 首帧 L1+DSSIM，`λ=0.2`，后续默认 L1，显式 `--ssim` 时加入 SSIM |
| 后续刚性与属性时序正则 | `alpha_rigid=0.001`，SH `1e-5`，opacity 与 log-scale `3e-8`。尺度控制默认关闭 | `alpha_rigid=1e-4`，SH `1e-5`，opacity 与 log-scale `1e-6`。尺度控制默认打开，权重 `0.05`。独立 father rigid loss 默认关闭 |

TaoGS 首帧沿边播种时继承 owner 的 SH、旋转与 opacity。后续新增外观点调用 `sanitize_new_points=True`，SH 和 opacity 沿边插值，opacity 按派生数量分配并限幅，旋转仍来自 owner。公开循环首帧的 `densify_until_iter` 分支收集统计量，appearance 增删实际由锚点和帧间传播路径触发。两套实现的图权重、参数分组与 renderer 均不同，单个 loss 系数或迭代数无法代表等效监督强度和训练成本。来源见 [DuoGS skins 训练](../../train.py#L173)、[DuoGS skins 变换权重](../../utils/warp_utils.py#L75)、[DuoGS 优化器与调度](../../scene/gaussian_model.py#L220)、[TaoGS appearance 训练](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/train.py#L568)、[TaoGS appearance 学习率](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scene/gaussian_model.py#L384)、[沿边派生](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scene/gaussian_model.py#L1170)、[TaoGS loss 参数](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/arguments/__init__.py#L150) 和 [TaoGS §3.2](https://arxiv.org/html/2509.07653v1#S3.SS2)。

## 3. 训练流程与数据约定

```mermaid
flowchart TD
    A[白底多视角图像、标定与原始帧号] --> B[生成 TaoGS 输入与反向可见性]
    B --> C[TaoGS motion 逐帧跟踪和更新拓扑]
    C --> D[逐帧 PLY 与 aval_indices]
    D --> E[冻结变长 joints 并归档稳定 ID 与活动区间]
    E --> F[从关键帧和新增事件帧派生 skins]
    F --> G[按 owner 活动集合筛选 skins 并计算局部映射]
    G --> H[应用 ftgspp 时间 opacity 并训练共享 skins]
    A --> H
```

- `[frame_st, frame_ed)` 为连续处理区间。v1 的 TaoGS motion 入口固定 `frame_step=1`。保留源帧号，时间统一为 `(frame - frame_st) / fps` 秒，`fps` 使用源时间基准。预处理可见性按 `{当前帧 → 前一帧}` 编排，在原生 `visibility.npz` 中由 `frame_id - 1` 索引。若输入经过重编号，清单必须保存原始帧号及映射，两个阶段使用同一份映射。
- 先使用 TaoGS 官方准备链支持的白底、去畸变、中心主点、数字机位文件名和固定标定。v1 默认采用预处理输出的 1920×1080 和 `resolution=1`；两个阶段共享已核对的投影与图像几何。用显式机位清单区分训练和留出视角。数据准备见本章各节。
- 研究对照使用相同帧、机位、图像分辨率、背景和时基。对比 TaoGS 阶段一时单独记录 EDGS 匹配和 visibility 预处理时间。

### 3.1 视频抽帧、输入和机位清单

视频抽帧、机位排除和白底合成沿用仓库工具。复用方法见 [DualRep_Dual 抽帧说明](../DualRep_Dual/video_extraction.md)。

- 从已同步、去畸变的多视角图像开始。数据应提供固定标定、原始帧率、源帧编号和机位名。`frame_st` 包含，`frame_ed` 排除，训练帧连续。抽帧和白底合成产生的外部掩码不能直接作为 TaoGS 的时间可见性。
- v1 采用白底 RGB PNG 与中心主点。TaoGS stage 1 reader 根据图像做 `any(RGB < 250)` 的前景估计，纯白主体边缘可能被低估。源分辨率、去畸变和缩放统一记录，保留内外参与图像的投影一致性。
- 显式相机清单记录原机位 ID、数字槽位、文件名及 `train`/`holdout` 用途。TaoGS 从传入的标定生成全部训练视角，当前动态 transforms reader 的 `test_cam_infos` 为空。阶段一用仅包含训练视角的标定视图副本，阶段二读共享图像和显式相机清单。留出视角不参与 CoTracker、EDGS、运动筛选或二阶段优化。对照分组统一具体机位集合，避免两套 reader 的排序规则造成相机串位。

来源见 [TaoGS 动态数据 reader](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scene/dataset_readers.py#L215)、[相机元数据读取](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/utils/sequence_utils.py#L30) 和 [本仓库相机适配](../../DualRep_Dual/utils/data.py#L55)。

### 3.2 CoTracker 反向可见性

优先用 TaoGS checkout 的 `scripts/prepare_processed_sequence.py`。已核对的脚本可接收带 `transforms.json` 的连续数字帧目录，或带已完成 `manifest.json` 的特定 COLMAP 预处理布局。普通 DuoGS 帧目录可先用只读标定转换生成独立的 `transforms.json` 暂存入口，保证相机条目含 `w/h/fl_x/fl_y/cx/cy/transform_matrix/file_path`，文件名 stem 为非负数字，帧 `0` 有匹配图像。脚本 COLMAP 专用分支查找 `sparse/0` 下的二进制标定和特定内层图像路径。实施时先判别源布局，再代入命令。来源见 [准备脚本](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scripts/prepare_processed_sequence.py#L52)。

```bash
python scripts/prepare_processed_sequence.py \
  --source <staged_source> --output <prepared> --frame-ed <exclusive_end> \
  --camera-selection <train_views_json> \
  --cotracker-root <co_tracker_checkout> --checkpoint <scaled_offline.pth>
```

上游脚本输出 `image_white/<frame>/<camera>.png`，统一为 1920×1080，并写出相应 `transforms.json`。处理相邻帧 `f` 和 `f−1` 时，CoTracker 从当前图像前景查询并向前一帧跟踪。其输出聚合为 `visibility.npz` 的 `arr_0[transition, camera_slot, H, W]`。默认栅格为 `81×144`，`0` 是候选筛选所需的无前帧可见对应标记，`255` 是默认值。槽位用数字相机 ID，允许 ID 中间有空槽。训练在聚合图中取 `arr_0[f−1, camera_id]`，按实际误差图分辨率换算行列。v1 优先准备自帧 0 起的数据；训练子范围 `frame_st>0` 继续使用覆盖绝对帧编号的可见性文件。来源见 [反向序对与槽位](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scripts/prepare_processed_sequence.py#L190)、[mask 聚合](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scripts/aggregate_flow_masks.py#L157)、[训练查询](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/utils/topo_utils.py#L170)。

### 3.3 训练前核对

| 检查 | 产物约定 |
| --- | --- |
| 帧与机位 | 每个要处理的时间点包含所有训练机位。若重编号，写入双向的源帧和机位映射。保持名义 FPS 与源帧间隔一致。 |
| 可见性 | 校验 shape、dtype、`0/255` 值域、相邻帧方向、绝对索引和训练槽位。核对少量反向对应及光度误差图，以发现交换帧或者机位串位。 |
| RGB 与标定 | 训练和留出图像使用相同缩放约定及白底合成，通过两阶段 reader 对同一三维测试点检查投影误差和坐标轴方向。 |
| 权重与来源 | 记录输入标定及产物指纹、TaoGS/CoTracker revision、本地 CoTracker/RoMa 权重、尺寸、mask 定义和机位列表。复用产物前验证清单与所选 run 一致。 |
| 阶段一输入 | 可用 `scripts/check_inputs.py` 先做格式与覆盖率检查，另行核对标定、mask 和配对语义。EDGS 模式按上游默认，显式选择 PLY 初始化时记录初始点云来源及其坐标系。 |

## 4. 阶段一与归档

### 4.1 训练底座

默认跟随 TaoGS 当前 checkout 的首帧 EDGS + FPS 以及后续拓扑调度。PLY 初始化作为显式实验设置。EDGS 生成点数少于正数 FPS 目标时会直接报错。训练记录首帧点数、运动优化参数、候选筛选条件、图更新方式、visibility/标定/权重与源码签名。短迭代冒烟测试可以验证进程和产物格式，越过默认插入和裁剪迭代才可覆盖拓扑分支。

`ckt/` 保存拟合结果，`cpc/` 保存预测给下一帧的初值，`graph_<f>.obj` 保存运动图。按 `load_ply`、`prune_points` 与追加操作的顺序，`cpc` 与上一帧 `ckt` 保持行序，`_aval_indices` 初始化为输入行号并随旧点裁剪同步缩短，新增点追加至尾部。上游保存 `aval_indices` 时宽泛捕获异常，必需数组可能缺失，即使进程成功也逐帧检查后再归档。来源见 [EDGS FPS](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/train.py#L138)、[运动层落盘](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/train.py#L540)、[PLY 读取](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scene/gaussian_model.py#L510) 和 [点裁剪](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/scene/gaussian_model.py#L628)。

### 4.2 身份恢复与归档契约

对首个归档帧分配从 0 递增的稳定 `joint_id`。对任意后续帧 `f`，记 `a_f` 为 `aval_indices_f.npy`，`S_f = len(a_f)`，`N_f` 为当前 PLY 行数。当前帧前 `S_f` 行的 ID 取自前一帧 `ids_prev[a_f]`，剩余 `N_f-S_f` 行按顺序分配新 ID。上一帧未被引用的 ID 结束活动。新 ID 单调递增，已结束的 ID 永久保留其历史含义。对从中段开始的归档，记录首个归档帧是观察边界，已有点的更早出生时间未知。

例如 `ids_prev=[10,11,12,13]`、`a_f=[0,2,3]`、`N_f=5`，且下一个可分配 ID 为 14 时，当前帧 `ids=[10,12,13,14,15]`。11 在上一帧后结束活动，14 和 15 在当前帧首次活动。`a_f` 的元素是上一帧行号，`joint_id` 在当前帧可能位于不同的行。即使 `N_f=N_prev`，出生和死亡仍可能同时发生。实现需验证 sidecar 的整数类型、维度、单调性、唯一性和范围，以及 `S_f <= N_f`。非首归档帧要求映射文件，缺失、损坏或来源不明时停止归档。

| 归档记录 | 字段与约束 |
| --- | --- |
| `index.json` | 独立 `DualRep_Tao-joints` 格式，`version=1`。记录帧序、源帧号、FPS、时间、坐标/四元数/SH 约定、DuoGS/TaoGS 来源标识、输入及分片哈希。 |
| `frames/frame_<frame>.pt` | CPU 分片。`ids` 为 `int64[N_f]`，与 `xyz[N_f,3]`、`rotations[N_f,4]`、`log_scales[N_f,3]`、`opacity_logits[N_f,1]`、`features[N_f,C,3]` 逐行对齐。活动 ID 到行索引按帧建立。 |
| `lifetimes.pt` | 记录每个 ID 在归档覆盖范围内首次与末次活动的处理帧。记录边界截断，索引保存此文件的哈希。 |

位置、旋转和属性来自各帧的最终结果，逐帧校验数量、形状、有限性和统一 SH 布局。以归一化 `wxyz` 四元数、对数尺度、opacity logits 和 `[N_f,C,3]` SH 交接。归档提交后对阶段二只读。逐帧分片与有界缓存避免载入完整轨迹张量。TaoGS 图快照可随原始产物保留作为诊断依据，v1 skins 使用独立的参考帧空间图。

`DualRep_Dual` 的 PLY reader 默认按本帧行号构造 ID。其归档检查固定行数及近似冻结的 SH、log-scale、opacity logits，轨迹读取器也按固定行数验分片。DualRep_Tao 可复用 PLY 属性解析及 I/O 原语，身份和变长分片使用本节定义的独立 schema。来源见 [PLY reader](../../DualRep_Dual/utils/io.py#L60)、[归档检查](../../DualRep_Dual/joints/joint_archive.py#L11) 和 [冻结轨迹](../../DualRep_Dual/joints/joint_trajectory.py#L14)。

## 5. 阶段二的活动集合、几何与外观

### 5.1 播种与候选邻居

播种帧取首尾帧、按 `keyframe_stride` 选择的常规关键帧和归档中的新增事件帧。预算维持整段共享的 `skins.budget`。按播种帧均分预算，余数按时间排序优先分给较早帧。在新增事件帧优先将槽位分给当帧新生 owner，每个优先分到一个槽位，剩余槽位从当帧活动 owner 采样。若预算小于播种帧数，显式报错。新增 owner 数过多时，v1 允许部分 owner 未分配到 skin，记录新增 owner 覆盖率及每帧活动 skin 数。首帧活动集合按普通关键帧处理。局部间距、球形播种、SH/opacity/旋转继承沿用 DualRep_Dual，间距使用播种帧自己的图。

每个 skin 的 `(owner_id, ref_frame)` 在初始化时固定。先从参考帧上 owner 的局部 KNN 图扩展候选池，以参考距离和 ID 稳定排序截断。当前帧仅当 owner 活动时求值，候选 ID 必须有参考帧和当前帧的两个位姿，取交集后做时变局部排序和一致性筛选。有效邻居不足 `k` 时按实际有效数归一化，owner 保留作有效候选与回退。图缓存和候选池至少按 `ref_frame` 索引，同一 owner 在不同播种帧可以有不同候选。参考帧后才出生的邻居由其活动后播种的 skins 覆盖。

### 5.2 空间变形与时间可见性

对共同活动的候选 `j`，使用其参考帧 `r` 与当前帧 `f` 的位姿传输种子 `x₀`，得到 `x_j(f) = p_j(f) + R_j(f) R_j(r)ᵀ (x₀ - p_j(r))`。沿用 DualRep_Dual 的加权传输、SO(3) 旋转投影及有界局部位置、尺度与旋转修正。邻接时间正则仅为两帧共同活动的 skins 比较 owner 局部残差。

对 skin `i`，记 `a_i(f)` 为 owner `joint_id` 在归档帧 `f` 活动的布尔值，`g_i = sigmoid(20 m_i)`，其渲染 opacity 由下式给出。

```text
α_i(f) = a_i(f) · sigmoid(logit_i) · [g_i + (1 - g_i) exp(-0.5 ((t_f - μ_i) / σ_i)²)]
```

有限时长设 `σ_i = max(min_sigma, max_duration/6 × sigmoid(η_i))`，无上限时用 `exp(η_i)` 后应用 `min_sigma`。`μ_i` 初始为播种帧的秒数，训练后投影到 owner 在归档内的活动时间区间。`g≈1` 表示 owner 活动区间内接近常驻。所有 render/export 入口应在 gather 阶段按 `a_i(f)` 剔除 inactive skins，使失效 owner 与邻居完全退出空间映射。阶段一属性只用于初始化或只读驱动，渲染梯度到 skins 和时间参数为止。公式来源及本地适配见 [ftgspp 模型](https://github.com/SNU-VGILab/FreeTimeGSPlusPlus/blob/main/ftgspp/models/gaussians.py)、[DualRep_Dual 时间模块](../../DualRep_Dual/skins/temporal.py)。

### 5.3 训练和诊断

沿用 DualRep_Dual 的全局迭代数，从归档训练帧随机采样，再选训练机位。重建使用 L1、SSIM 和配置中的可选感知损失。沿用 opacity 正则对时间权重 `detach` 的处理。scale、gate 和空间修正正则取当前活动 skins，相邻帧正则取双帧活动交集。空交集的对应 loss 为零。若某帧有有效 joints 却无活动 skin，记录为播种覆盖失败并在 stage2 启动前提示，预算与播种配置修正后重新建模。评估区分全序列、拓扑事件窗及与其相邻的稳定帧，对出生与删除前后分别统计覆盖、误激活和闪烁。

已有 `LocalMapping` 用首帧图建候选池，并在参考帧及当前帧直接复用行索引。其有界修正可复用，候选池和索引改用本方案的参考帧图与稳定 ID。ftgspp 的原生 `means_t` 使用速度模型，DualRep_Tao 的位置由 joints 驱动。ftgspp 的 `scripts/convert_dualgs.py` 用于转换数据和初始化点，阶段交接以第 4 章的身份和生命周期契约为准。来源见 [DualRep_Dual 初始化](../../DualRep_Dual/skins/initialization.py#L12)、[LocalMapping](../../DualRep_Dual/skins/positions/local_anchor/mapping.py#L23)、[LocalAnchor](../../DualRep_Dual/skins/positions/local_anchor/model.py#L16) 和 [二阶段训练](../../DualRep_Dual/skins/trainer.py#L104)。

## 6. 实施顺序与验收

### 6.1 实现顺序与模块职责

| 顺序 | 拟新增入口或模块 | 实施内容与完成条件 |
| --- | --- | --- |
| P1 | `DualRep_Tao/train.py`、`configs/`、`joints/trainer.py` | 配置、dry run 和 `stage1` 调度。以显式 Python、checkout、绝对输入路径和独立输出运行 TaoGS `--stage motion`。校验子进程环境和完整产物。 |
| P2 | `joints/joint_archive.py`、`joints/joint_trajectory.py` | 拟合 PLY + survivor map 导入、稳定 ID、活动区间、分片提交、归档验证与懒加载。`prepare` 接受已有 TaoGS motion 目录并生成相同格式。 |
| P3 | `skins/initialization.py`、`skins/positions/local_anchor/`、`skins/temporal.py` | 播种预算与出生覆盖，按稳定 ID 校验、筛选和 gather，参考帧局部映射，生命周期约束与光度公式。纯 CPU 合成验证先于 CUDA 接通。 |
| P4 | `skins/trainer.py`、渲染/评估入口、`training_resume/` 的 skins 路径 | 全序列随机采样训练、渲染和事件窗口诊断；完整二阶段 checkpoint 与恢复；原生 CUDA smoke 和固定拓扑对照。 |
| P5 | 运动状态恢复适配 | 在端到端基线稳定后补阶段一完整恢复。保持上游 checkout 只读，把实际需要的 motion 状态注入放进有来源记录的 `DualRep_Tao` 适配层。 |

`TemporalAppearance` 的公式、几何纯函数、归档 I/O 原语、DuoGS `GaussianView` 与渲染入口优先复用。依赖固定点数、首帧图、连续行索引或 `DualRep_Dual` checkpoint schema 的行为由 `DualRep_Tao` 接管。阶段一由 TaoGS 进程单独导入 `scene`、`utils` 和 Taming 扩展，阶段二由 DuoGS 环境运行。二者通过 PLY、NPY、JSON 和 CPU 分片交接。

TaoGS 上游 README 给出的验证环境是 Linux、Python 3.10 与 CUDA 11.8。本仓库 DuoGS 文档还覆盖 Windows 上的 Python 3.12 与 CUDA 12.8。阶段一优先按受支持环境验证，Windows 原生运行单独核验 Taming、simple-knn、fused-ssim 与当前 GPU 的兼容性。子进程无法在阶段二宿主环境直接启动时，可用相同的 `prepare` 契约离线交接。来源见 [TaoGS 环境](https://github.com/HiFi-Human/TaoGS/blob/4f7bb76/README.md#setup) 和 [DuoGS 环境](../../README.md#L36)。

### 6.2 配置与阶段调用

| 配置域 | v1 拟支持的字段 |
| --- | --- |
| `data` | `source_path` 为准备后的共同图像根，`camera_manifest` 记录标定和训练/留出集合。提供 `frame_st`、`frame_ed`、`frame_step=1`、`fps`、`resolution=1`、`white_background=true`。 |
| `joints` | `taogs_root`、`python`、`revision`、`visibility_path`、`first_frame_init`、`iterations`、`subseq_iters`、`topology`。按 **首帧/后续** 分开记录迭代、目标点数与裁剪阈值。默认基线使用 EDGS/FPS 和上游拓扑调度。 |
| `skins` | `budget`、`keyframe_stride`、`sigma_init`、`max_duration`、`position` 等。默认延续 DualRep_Dual `local_anchor` 参数和局部半径定义，候选池改按参考帧。 |
| `train`、`memory` | 二阶段总迭代、优化器分组、loss 权重、检查点频率、设备和分片/映射 LRU 缓存。点数随帧变化时报告峰值活动点数和峰值内存。 |

建议先核对计划中的原生执行形态。以下为阶段一的 TaoGS CLI 示例，在匹配其扩展的环境和 TaoGS 工作目录运行。帧 0–7 只用来展示连续区间语义，实际 smoke 时长和迭代数由对应验证项目决定。

```bash
python train.py -s <prepared>/image_white -m <new_run>/stage1/taogs \
  --stage motion --flow_path <prepared>/visibility.npz \
  --frame_st 0 --frame_ed 8 --parallel_load -r 1
```

拟对齐 `DualRep_Dual` 的调用关系和参数命名。下列为接口草案，待开发后验证。

```bash
python -m DualRep_Tao.train --config DualRep_Tao/configs/example.yaml -m <new_run> --dry-run
python -m DualRep_Tao.train --config DualRep_Tao/configs/example.yaml -m <new_run> --stage all
python -m DualRep_Tao.train --config DualRep_Tao/configs/example.yaml -m <new_run> --stage stage1
python -m DualRep_Tao.train --config DualRep_Tao/configs/example.yaml -m <import_run> --stage prepare --motion-folder <old_run>/motion/track
python -m DualRep_Tao.train --config DualRep_Tao/configs/example.yaml -m <skins_run> --stage stage2 --joints <joint_run>/stage1/joints
```

`all` 仅在 motion 进程成功、归档校验通过并提交后启动 skins。`prepare` 接收含 `ckt/` 和 `aval_indices/` 的 motion 根。阶段二默认从同一 run 的 `stage1/joints` 读取，也可复用另一 run 的归档。dry run 只解析配置、阶段、路径、预期帧和命令。可重用归档以已提交索引、签名和分片校验为准。遇到不完整结果保留现有产物供排查，重试明确指向新的 run 或经校验的恢复入口。

### 6.3 产物与恢复

```text
run/
├── config.json
├── stage1/
│   ├── manifest.json
│   ├── taogs/motion/track/
│   │   ├── ckt/point_cloud_<frame>.ply
│   │   ├── aval_indices/aval_indices_<frame>.npy
│   │   ├── cpc/point_cloud_<next_frame>.ply
│   │   └── graph_<frame>.obj
│   └── joints/
│       ├── index.json
│       ├── lifetimes.pt
│       └── frames/frame_<frame>.pt
└── stage2/
    ├── init_skins.pt
    ├── train_log.jsonl
    └── checkpoints/step_<iteration>.pt
```

- 阶段一留存命令、源仓库 revision、环境版本、有效配置和输入指纹。检查每个 `ckt`、非首帧 `aval_indices` 的配对，完成后在同一文件系统提交归档索引。提交后写入归档摘要，包括逐帧 active/born/removed、历史 ID 总数和区间截断情况。归档绑定原始 PLY、sidecar、帧范围、标定及预处理清单的指纹。
- 阶段二使用独立 `DualRep_Tao-stage2-skins`、`version=1` 检查点。保存归档指纹、采样/随机数状态、模型和优化器、步数/调度状态、策略签名、skin 的 owner 和参考帧、播种构造状态。各缓存可由已验证归档重建。归档和相机清单应在采样前复核；输入变化需重新建立明确的 run。
- 首次集成支持离线归档、stage2 重训或 resume。阶段一 `--skip_frame` 属于上游帧跳过路径。P5 验证并实现 motion 恢复时，帧间状态需含已完成 `ckt` 和映射、下帧 `cpc`、活动行身份、局部图及参考和速度、随机数和参数；帧内状态还需当前帧优化器、LR/迭代、增密累积量、采样队列及拓扑事件进度。实验须在插入/裁剪前后各验证一次中断恢复并与连续运行比较。
- 渲染/评估共用 stage2 的活动筛选，按帧输出 `skin_id` 和 `joint_id` 诊断。若需要逐帧 PLY，可导出各帧有效 skins 并保留相机及帧清单。当前 DuoGS 固定点数 viewer 的兼容性待独立验证。

### 6.4 本地验证与训练验收

本地合成检查按根目录约定放在 `DualRep_Tao/tests/`，用 `test_*.py` 与独立入口组织，并由 `.gitignore` 忽略。训练入口不依赖该目录。真实训练及画质验证由用户执行。

| 检查 | 必须覆盖的场景和通过条件 |
| --- | --- |
| 变长归档 | 连续三帧分别测试出生/死亡、同点数同时生灭、仅存活子集，验证全局 ID、活动区间、非零起始帧时基。拒绝缺失、越界、重复、错序、长度与 PLY 不符的 sidecar。拒绝错误 SH 布局、破损分片和重复提交。验证源文件未改、只读加载和有界缓存。 |
| 空间映射 | 同一 owner 在参考帧和当前帧行号不同仍对齐；同一 owner 在不同参考帧可对应不同池；owner 死亡或尚未出生时无求值；邻居死亡、邻居参考帧不存在、有效候选不足 `k` 时保持有定义。刚体运动样例对比解析结果，验证 `wxyz` 和 SO(3)，核对有界残差。 |
| 时间与梯度 | 出生前、死亡后强制无渲染贡献，即使时间门控接近 1。活动帧内的 `α` 匹配公式，只对选中的 skin 参数形成当前渲染梯度。边界处邻帧交集空时 loss 为零。核对优化器对已积累动量的处理，区分当步无梯度贡献和参数数值是否完全不动。归档数据全程只读。 |
| CUDA smoke | 两套环境分别实际加载对应 rasterizer，验证单帧前向和二阶段反向。各测一个短序列通道、源帧与投影。低迭代验证连通性；使用能越过插入/裁剪步数的参数验证拓扑路径、sidecar 和出生/死亡传递。 |
| 恢复与发布产物 | stage2 中断后恢复到同一采样轨迹，检查权重、active IDs 和渲染匹配。归档损坏、配置/策略签名或摄像机变更时明确报错。P5 到位后再验证 motion 中途恢复。 |

### 6.5 对照实验

| 实验 | 用途 |
| --- | --- |
| 原版 DuoGS 与原生 TaoGS 两阶段 | 建立原方法的训练方式、运动层效果与逐帧外观参考。记录各实现的迭代预算和实际用时。 |
| 同一 TaoGS motion，原生 appearance 与 DualRep_Tao skins | 固定同一组已完成的运动 PLY、存活映射、相机和图像，直接比较逐帧外观与共享时域外观在同一运动底座上的效果。 |
| DualRep_Dual v1 与 DualRep_Tao v1 | 在固定拓扑片段和明确的拓扑事件片段各做一组，固定二阶段预算、损失、采样、渲染机位和数据。用于比较更换 joints 底座的完整效果。 |
| DualRep_Tao 拓扑开/关 | 用相同的 TaoGS 初始化与 stage2 设置，显式记录候选插入与拓扑 densify/prune 的开关语义。用于区分初始化和优化差异与动态拓扑的贡献。 |

对照固定数据、机位、分辨率、背景与时基。运动层记录逐帧存活/出生/删除、候选通过率、局部点位或可用跟踪真值。外观层报告留出视角 PSNR、SSIM、LPIPS，分开统计稳定窗、拓扑事件窗和长遮挡后的重现窗，检查新增区域恢复、移除区域残留及帧间闪烁。PSNR 用于衡量视图重建，几何另用可用的点位、深度或跟踪真值。记录 visibility 预处理、EDGS 初始化、运动优化和外观训练各自的用时、峰值显存，以及共享参数槽位与逐帧活动数。对明显差异联合检查渲染样图和 ID 生命周期。

### 6.6 本轮验证范围

已核对三套本地源码的训练入口、默认参数及实际分支、数据读写、运动索引、局部映射和时间公式。CUDA 扩展、CoTracker 产物、真实点数变化、训练效率和画质均待验证。
