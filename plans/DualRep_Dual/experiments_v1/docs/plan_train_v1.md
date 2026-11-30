# DualRep_Dual 两阶段训练整合方案

日期：2026-10-26  
方案补充：2026-11-09，第 10.5 节定义训练恢复基础设施，第 10.6 节区分训练恢复、阶段一归档和阶段二验证与读取；已按 V1-C018 实施模块迁移；2026-11-10 V1-C019 统一检查点 format 并移除旧格式/旧签名兼容，55 项 CPU 合成检查通过，真实训练由用户验证。
状态：v1 设计方案；2026-10-27 已按后续授权实现 `DualRep_Dual/` 的 A 方案及合成逻辑检查，并增加阶段一完整 checkpoint 恢复和 `-s/--source_path`、`-m/--model_path` 入口。运行与实现边界见 [implementation_v1.md](implementation_v1.md)。下文“本轮只更新文档”等语句保留为方案制定时的历史范围；当前执行范围以用户后续代码实现授权为准，真实训练仍由用户手动完成。
文档位置：`plans/DualRep_Dual/plan_train_v1.md`；实验代码工作区：项目根目录下的 `DualRep_Dual/`。  
Baseline：当前工作区 DuoGS，参考提交 `dd22624`。  
参考实现：`E:/3dgs-exp/FreeTimeGSPlusPlus`，简称 ftgspp，参考提交 `825498e`。

## 1. 目标与已确认的设计

保留 DuoGS 的 joints / skins 双重表示，将训练调度调整为：先完成整段序列的 joints 训练并固化轨迹，再训练由这些轨迹约束的时域 skins。joints 负责运动与主体几何，skins 负责外观和受限的局部几何细节。

用户已确认以下两项选择：

1. 二阶段完全冻结 joints，允许 skins 在局部小范围调整位置、尺度和旋转。
2. 每个 skin 保留稳定所属 joint；逐帧重新计算局部邻居与权重，形成时变映射。

“joints 初始化后后续不改”在本文中明确为：首帧训练及其增密、剪枝完成后，固定 joints 的数量、身份和 ARAP 图连接；后续帧仍优化位置和旋转来完成跟踪。若把所有位置也冻结，就无法捕获运动。这一解释与当前 DuoGS 的实现一致。

“二阶段不扰乱一阶段几何”明确为两个可检查的约束：joints 的轨迹和属性完全冻结；skins 相对 joints 驱动的初始轨迹只能产生有界的局部调整。后者仍会改变最终渲染的微观几何，符合已确认的细节优化范围。仅冻结 joints，不能自动保证 skins 的渲染几何不漂移，因此还需要位置、尺度、旋转和映射约束。

当前版本沿用固定拓扑的 joints 跟踪。时变 skin-to-joint 映射与 skins 的时间可见性，不等同于已经支持 joints 的出生、消失和真实拓扑变化。

本轮补充的执行约定：保留首帧随机点云初始化作为备用；第一阶段直接沿用当前 DuoGS loss；原有 loss、Warpper 等函数完整保留；relocation 暂时关闭，依据用户实验再决定如何引入。后续实现由助手完成必要的代码逻辑检查，实际训练、数据准备和效果实验由用户手动执行。整体设计以显存占用优先于训练速度。

## 2. 已核对的现有实现

### 2.1 DuoGS

| 位置 | 当前行为 | 整合时的处理 |
| --- | --- | --- |
| `train.py:49`，`training_joint()` | 逐帧训练 joints；首帧允许增密与剪枝；后续帧锁定 opacity、scale、SH，优化位置和旋转 | 直接复用，保持 baseline 的跟踪逻辑 |
| `train.py:173`，`training_skin()` | 首帧由 joints 初始化 skins；后续逐帧进行 skins 优化 | 新增独立的时域 skins 训练路径 |
| `train.py:357`、`train.py:396` | 已有 `--training_mode 1` 仅训练 joints；默认循环为同一帧先 joints 再 skins | 通过新调度器调用 joints-only 路径，整段完成后再进入二阶段 |
| `scene/__init__.py` 的 stage 2 分支 | 在第二个处理帧计算一次首帧 skins 与 joints 的 KNN，后续复用该映射 | 在新模块中构造每帧映射，不直接替换原分支 |
| `utils/warp_utils.py:75` | KNN 距离经高斯核归一化，默认 `k=8`、`l=0.02` | 复用其思想，半径按场景/局部尺度配置 |
| `utils/warp_utils.py:33`、`:108` | 由对应 joints 的位置、四元数计算相对变换，再加权变形 skins | 参考变换与坐标约定；新路径使用冻结的 joints 变换 |
| `scene/gaussian_model.py:242` | `training_setup_t2_control()` 把 `warpDQB.rel_trans` 加入 optimizer | 原函数完整保留；新二阶段另建参数组，排除该变换 |
| `utils/graph_utils.py:31`、`:96` | joints 图初始化一次，ARAP 使用前一帧几何及相对旋转 | 第一阶段保持这一行为 |
| `scene/dataset_readers.py:163` | 优先读取已有 `points3d.ply`；文件不存在时先生成随机点云；`fetchPly()` 失败则令 `pcd=None` | 保留首帧随机初始化备用，记录实际来源；相机和图像校验仍严格执行 |
| `gaussian_renderer/__init__.py:18` | 渲染器读取 `get_xyz/get_rotation/get_scaling/get_opacity/get_features/get_covariance` 等接口 | 通过时刻切片适配器复用现有渲染器 |

代码中的对象名 `warpDQB` 不代表当前变形公式就是严格的 dual quaternion blending。已查看的 `warping()` 实际使用加权位置变换和旋转矩阵混合；后续实现应以实际公式为准。

### 2.2 ftgspp

| 位置 | 当前行为 | 本方案的使用方式 |
| --- | --- | --- |
| `ftgspp/models/gaussians.py` | 空间参数之外具有 `times`、`durations`、`marginal_gates`，并支持显式速度或神经速度场 | 采用时间表示；空间运动由 joints 约束替代自由运动 |
| 同上，`means_t()` | `means + (t - times) * velocities_t(t)` | 不直接叠加到 joints 变形上，避免重复计算运动 |
| 同上，`temporal_opacity()` | 时间高斯与常驻门控混合，再乘基础 opacity | 保留公式与参数激活方式 |
| `ftgspp/train/train.py`、`ftgspp/data/utils/loader.py` | 全序列随机采样一个时间帧，再采样该时间的相机，训练共享的时域高斯集合 | 二阶段采用这一训练组织方式 |
| `ftgspp/init/__init__.py` | 从关键帧点云初始化位置、时间、时宽、速度等 | 输入改为第一阶段 joints 及其局部派生点 |
| `ftgspp/init/matcher.py`、`ftgspp/init/temporal.py` | RoMa 空间匹配，以及可选的时间匹配/速度初始化 | 当前版本由 joints 身份对应及轨迹替代 |
| `ftgspp/train/relocation.py` | 复用低贡献高斯槽位，按所选评分/模式迁移；与 `gsplat==1.5.3` 的内部接口耦合 | 首版关闭；先统计跨时间冗余，再比较适合各位置策略的 relocation |
| `ftgspp/train/__init__.py` | 可选速度场、颜色校正、hard separation | 首版不引入自由速度场，其他功能按需独立增加 |
| `ftgspp/data/utils/multiview.py` | 时间写为 `frame / fps`，单位是秒 | 本方案使用秒，并统一减去序列起始时间 |

ftgspp 支持显式速度与神经速度场两种模式，具体配置需要检查继承关系。例如已查看的 `configs/selfcap/ftgspp/dance1.toml` 继承的配置仍使用显式速度，不能仅凭配置目录名认定启用了速度场。

### 2.3 TaoGS 的借鉴边界

依据用户提供的本地论文第 3.1、3.2 节及第 4-6 页：TaoGS 包含运动层的候选插入、筛选和局部图更新，以及由运动锚点派生、激活和变形的外观高斯；外观高斯还受到锚点与时序约束。详见 [TaoGS 原文](https://arxiv.org/html/2509.07653v1#S3)。

本文借鉴“局部运动锚定、局部派生外观高斯、随时间使用当前几何约束”的思想。**稳定所属 joint + 逐帧局部 KNN** 是针对当前需求提出的适配设计，不能表述为 TaoGS 原论文直接采用了“每帧对所有外观高斯做全局 KNN 重绑定”。

首版只改 skins 的跨层映射；第一阶段 joints-joints 的 ARAP 图仍沿用 DuoGS。运动层候选生成、增删和图更新放到后续拓扑扩展。

## 3. 总体流程

```mermaid
flowchart TD
    A[同步多视角序列] --> B[严格准备相机图像，优先真实点云，可用随机点云备用]
    B --> C[阶段一：DuoGS joints-only 逐帧跟踪]
    C --> D[整段 joints 轨迹与身份校验]
    D --> E[冻结 joints，构造轨迹存档]
    E --> F[从多个选定初始化帧的 joints 派生时域 skins 种子]
    F --> G[稳定所属 joint + 每帧局部 KNN 与权重]
    G --> H[阶段二：全序列随机时间与视角训练]
    H --> I[时域 skins checkpoint 与逐帧渲染导出]
```

两阶段之间设为明确的数据交接边界。阶段一未完成全部目标帧，或某帧 joints 缺失/身份不一致时，阶段二应报告错误并停止，不重新随机初始化、不静默截断 joints。

图中 `F` 不是“仅从首帧产生 skins”，也不表示初始化后冻结全部 skins 参数。首版固定的是 skin 身份及 owner 元数据；局部位置、尺度、旋转、SH、opacity、时间中心和时宽等仍可学习。`G` 的邻居集合与权重均可随帧变化。随机首帧初始化的备用仅适用于阶段一起点，不能替代丢失的中间跟踪结果。

## 4. 数据准备和统一约定

### 4.1 相机、图片与点云

首帧指起始时刻的同步多视角图像集合。相机标定、图像去畸变及帧/视角对应必须准备完成；优先通过 COLMAP 准备 DuoGS 可读取的真实 `points3d.ply`。缺少点云时保留原随机点云备用初始化，后续仍由相同的多视角监督优化首帧 joints。

目前默认固定多相机阵列：后续帧沿用同一组相机内外参，只有图像与 joints 状态随帧变化。若数据包含移动相机，需要逐帧位姿，这是数据适配的额外前提，不应继续套用固定标定。

具体准备要求：

- 训练图像按 DuoGS 的帧目录、相机文件名组织；保持原 train/eval 相机划分。
- 严格检查 `sparse/0` 或 `colmap/sparse/0` 的相机参数以及每帧对应图像；随机点云不能弥补相机、图像缺失或标定错误。
- 点云存在时检查其非空、有效且与相机处于同一坐标系。若只有 COLMAP `points3D.bin/txt`，优先转换成 PLY，以使用已有真实几何。
- 缺少首帧 PLY 时允许进入保留的随机初始化分支，记录随机种子、采样范围、点数和 `initialization_source=real_ply/random`。原采样范围是预设范围，需与场景尺度匹配；不把“允许备用”理解成任意场景都适用同一包围盒。
- 已有 PLY 损坏时不能宣称当前 `try/except` 一定提供可用随机回退：当前 `fetchPly()` 异常后是 `pcd=None`。新入口应给出明确诊断；若需要按备用策略重试，生成独立的随机初始化产物并记录来源，不覆盖损坏的用户输入。
- 当前 `Scene` 优先识别 `transforms.json`。若输入同时包含该文件与 COLMAP 目录，新入口应明确选择数据格式或报告歧义，避免误走另一条加载路径。
- 二阶段直接适配现有相机/图像数据，避免再运行 ftgspp 的 SfM、RoMa 或光流初始化流水线。

### 4.2 时间、坐标与身份

用 `f` 表示原始帧号，用 `t_f = (f - f_start) / fps` 表示相对起始时刻的秒数。若 `frame_step > 1`，相邻处理帧的时间间隔仍为原始帧号差除以原始 `fps`，不能把步长当作一帧。

所有 `times`、`duration` 的激活值、速度估计及时间窗口使用同一秒单位。若未来改为归一化时间，必须同时转换全部时间和速度，不能只改输入时间。

第一阶段结束后统一 `joint_id`。首帧最终存活 joints 的顺序作为固定身份，后续帧使用同样顺序。数量相同只是必要条件，轨迹存档还需要保存身份/排序约定，导入外部 PLY 时不得自行重排。skins 另有 `skin_id`，不得把 skin 所属 joint 与 KNN 列槽位混为同一身份。

四元数顺序、相机矩阵方向、SH 排布、场景尺度、背景颜色都以 DuoGS 当前约定为基准。

## 5. 阶段一：完整序列 joints 跟踪

### 5.1 执行策略

按最新约定，原 DuoGS 文件保持不变。将原 `training_joint()` 和必要辅助函数复制到 `DualRep_Dual/joints/training_loop.py`，由 DualRep_Dual 的独立进程调用本地副本，完成整个 `[frame_st, frame_ed)` 序列。checkpoint、模块级 `warpDQB/joint_graph` 上下文和恢复调度全部在 DualRep_Dual 内处理；无需执行或修改根目录 `train.py`。

建议输出到 `<run>/stage1/track/ckt/point_cloud_<f>.ply`，原始训练入口的输出目录和 `--motion_folder` 显式传入。这里仅定义未来入口的行为，本次不新增执行脚本。

### 5.2 保持的训练行为

1. 首帧优先从已准备的真实 COLMAP PLY 初始化近似 3DGS 的 joints；缺失时使用保留的随机点云备用。
2. 首帧训练继续使用 DuoGS 的图像损失、各向同性/尺度约束、增密与剪枝；结束后确定最终 joints 集合。
3. 后续帧使用上一处理帧 joints 与现有速度预测进行初始化。
4. 使用当前帧多视角图像监督与原 ARAP 等正则优化位置和旋转，锁定颜色、尺度和 opacity，保持当前默认配置。
5. 完成并保存全部帧之后，再启动 skins 训练。

不要求 joints 本身拟合最终的高频纹理。它们提供运动和几何底座，其跟踪误差也是二阶段能力的上限：局部受限 skins 无法修复大范围的轨迹错误。

### 5.3 第一阶段 loss 直接沿用 baseline

首版不重新设计第一阶段 loss、权重和阶段开关。当前 `training_joint()` 在首帧使用 L1 与 SSIM 的混合图像损失，后续帧使用 L1，再由 `joint_graph.compute_loss()` 按原配置加入 ARAP、尺度、各向同性等适用项。继续调用现有计算函数，保留未来调整它们的能力。

图像损失在这一阶段承担运动和几何配准的观测约束；ARAP 等提供局部结构先验。因此外观重建只是优化手段之一，最终评价应包含 track、geometry 和 deformation。仅凭这些损失形式不能证明运动几何已准确，首版保留它们作为可控 baseline，再根据用户实验决定是否新增几何/轨迹监督。

### 5.4 交接数据

逐帧 PLY 继续作为 baseline 兼容输出；新增轨迹存档作为二阶段的直接输入，至少包含：

- 原始帧号、秒时间、`fps`、处理步长、`joint_id`。
- 每帧 joints 的位置、归一化旋转及初始化 skins 所需属性。
- 首帧最终 joints 图与局部尺度估计。
- 坐标/四元数约定、数据划分、baseline 版本、源文件校验值。

固定身份依赖下发现缺帧、数量变化、无效旋转或非有限参数，应直接报告错误。原 `Warpper.loadMotion()` 以两帧数量的最小值截断的处理不能用于新轨迹导入。

若支持中断续训，除了 PLY，还需保存用于恢复的 RNG、前一帧位置/旋转、速度预测和图状态；逐帧 PLY 本身不代表完整训练 checkpoint。

完整序列是逻辑上的完整交付，不要求把整个序列放到显存。轨迹按帧分片保存在 CPU/磁盘，读取策略见第 9.4 节。

## 6. 阶段二 skins 表示

### 6.1 参数组成

| 参数 | 含义 | 首版优化策略 |
| --- | --- | --- |
| `skin_id` | skin 的稳定身份 | 固定 |
| `owner_joint_id` | 稳定所属 joint | 固定；逐帧变化的是局部影响集合 |
| `ref_frame` | 产生该 skin 的初始化帧 | 固定，与可学习时间中心分开存储 |
| `local_offset` | 相对局部初始化中心的空间修正 | 在局部尺度限定的范围内优化 |
| `sh_dc/sh_rest` | 外观系数 | 优化，沿用 SH 阶数渐进策略 |
| `opacity_logit` | 基础 opacity | 优化 |
| `scale_delta/rotation_delta` | 相对初始尺度、旋转的修正 | 有界优化 |
| `times` | 可学习时间中心 | 在序列时间范围内优化 |
| `durations` | 时间宽度的未激活参数 | 优化，显式转换为正的时间标准差 |
| `marginal_gates` | 时间高斯与常驻可见性的混合门控 | 按 ftgspp 公式优化，保留关闭开关 |

首版 `local_anchor` 位置策略下，所有主体运动来自冻结的 joints 轨迹，不同时优化无约束的世界坐标中心、自由速度或自由神经形变场。这是当前可替换的位置策略，不是所有后续 skins 模型都必须遵守的永久接口限制。

若未来需要速度字段用于诊断或兼容导出，可从 joints/skins 驱动轨迹求导得到；在 A 方案内引入可学习速度场时，将其限定为有界残差。若要恢复自由速度学习，应显式切换到第 8.6 节的 C 方案，不将两种几何保护强度混为一谈。

时域外观参数与位置策略分开组织。`owner_joint_id/ref_frame/local_offset` 属于 `local_anchor` 的私有状态；通用时间表示和训练数据接口不强制要求 owner。这样可以保留相同的初始化、时间参数和渲染接口，单独替换空间学习方式。

### 6.2 ftgspp 时间可见性

记时间中心为 `tau_i`，未激活时宽为 `eta_i`，门控参数为 `m_i`：

```text
g_i = sigmoid(20 * m_i)

sigma_i = exp(eta_i)                              # max_duration = inf
sigma_i = (max_duration / 6) * sigmoid(eta_i)     # max_duration 有限

a_time_i(t) = g_i + (1 - g_i) * exp(-0.5 * ((t - tau_i) / sigma_i)^2)
alpha_i(t) = sigmoid(opacity_logit_i) * a_time_i(t)
```

这里 `sigma_i` 是时间标准差；有限的 `max_duration` 对应约 `6 sigma` 的最大宽度约束。两者都不是硬性的起止帧或生命周期。初始化时必须满足 `0 < 6 * sigma_init < max_duration`，并设置数值下限，避免极小时宽导致数值不稳定或退化为单帧记忆。

保留 `tau_i` 可学习时，`ref_frame` 不随它移动；否则参考姿态变化会产生额外的不连续。时间中心移动仍需限制在序列范围，并观察相邻初始化时间窗之间的覆盖。

较大的 `g_i` 只表示时间 opacity 更接近常驻，不能在本方案中解释为物体在世界坐标静止。其空间运动仍由 joints 驱动。因此不直接复用 ftgspp hard separation 中对部分高斯速度清零的处理。

基于时间窗口加速渲染时，必须使用完整 `alpha_i(t)` 判断活跃程度；存在常驻门控时，不能简单只保留 `|t-tau_i| < 3*sigma_i` 的高斯。

## 7. 从 joints 构造 skins 初始化

所有目标帧的 joints 都参与提供几何与运动约束。用于派生 skin 种子的初始化帧可以按 `skin_keyframe_stride` 选择，首帧与末帧必须覆盖；短序列首版可令步长为 1。

这里的“关键帧”指 skins 的种子参考帧，不表示重新估计相机或重新运行运动重建。每个种子必须记录来源帧和来源 joint。

这一种子策略在流水线中的角色，类似 ftgspp 将重建的关键帧点云作为初始化输入：用已跟踪 joints 的局部派生点替代 RoMa 等产生的点云。**初始化来源与初始化后的运动约束是两个独立选择**；从 joints 播种并不必然要求终身绑定 joints。首版选择持续局部驱动，其他选择见第 8.6 节。

推荐步骤：

1. 在初始化帧读取冻结的 joints，构造当前局部空间邻域。
2. 在 joint 近邻范围内派生多个 skins。首版优先采用小范围局部采样；沿可信局部图边采样可作为 TaoGS 启发的初始化选项。
3. 继承所属 joint 的 SH、opacity 和旋转，尺度按局部点间距及派生倍率缩小，避免完整复制多个粗大高斯造成重叠。
4. 设置固定 `ref_frame`、`owner_joint_id`，初始 `times` 对应参考帧时间；初始时宽覆盖相邻种子时间窗并保持适度重叠。
5. 需要速度估计时，直接使用同一 `joint_id` 的时间差分，按真实秒间隔计算；不再对两帧无身份点云做 KNN 速度匹配。
6. 按全局 skins 预算在初始化帧间分配数量，对同一 owner、相近时间及相近局部位置的冗余种子做合并或抽样。

不能直接令总点数为“帧数 × joints 数 × 固定高倍率”而不加预算，这会迅速引起显存和重复覆盖问题。派生时也应过滤跨物体、跨肢体的接触边；空间近邻不自动代表同一局部表面。

## 8. 稳定所属 joint 与逐帧时变映射

### 8.1 两种图分开处理

- `G_JJ`：第一阶段 joints-joints 的 ARAP 图，首版沿用 baseline 的固定连接。
- `M_f`：第 `f` 帧 skins-joints 的影响索引与权重，逐帧单独构造。

保留 stable owner 不意味着映射固定。某 skin 始终属于一个运动局部，但在不同帧可以使用不同的邻居 joint 及不同权重。重新计算后相邻帧恰好得到相同邻居也是正常结果，不应强制每帧改变连接。

这里分清三层概念：`owner` 是确定参考局部坐标和回退位置的稳定身份；`candidate_pool` 是允许参与映射的候选池；`M_f(i)` 是当前帧真正参与变形的邻居子集及权重。它们不是同一个集合。

例如 skin 的 owner 一直是 `J10`；候选池包含 `{J10,J11,J12,J13,J14}`。一帧使用 `{J10,J11,J12}`，另一帧可以使用 `{J10,J13,J14}`。owner 不变而局部影响集合变化，两者不冲突。

候选池必须比最终 KNN 集合更大，首版可从 owner 的可信局部图中扩展一至两跳后再筛选。若直接把某次查询的恰好 k 个邻居作为永久候选池，再始终选 k 个，就确实只剩权重变化；该情形应标记为 `fixed_neighbors` 对照，而不是宣称邻居已动态更新。

### 8.2 建图过程与更新时机

1. 先仅使用所属 joint 的冻结轨迹，把该 skin 的初始位置从 `ref_frame` 传输到目标帧，得到粗预测位置。
2. 以该位置查询目标帧 joints 的 KNN；候选集合限制在 owner 的可信局部图邻域，并保证 owner 参与映射。
3. 使用距离权重，并增加对参考局部连接/运动一致性的筛选，抑制接触时错误绑定到另一只手、身体或道具。
4. 按 `exp(-distance^2 / local_radius^2)` 归一化权重，加入数值保护。没有足够有效邻居时回退到 owner，而非连接远处对象。
5. 保存 `joint_ids[f, skin, k]`、归一化权重与有效性信息；离散 KNN 索引和建图权重不参与反向传播。

首版在初始化后，以冻结轨迹和未优化的 skin 种子位置为依据，确定性地生成各帧 `M_f`，训练时按所采样帧读取/计算并缓存。每帧独立建图不要求每次 optimizer step 都重建图。这样既符合逐帧映射，又避免随机时间采样时的状态依赖和 KNN 跳变反馈。

映射可以确定性地从轨迹与元数据重建，不必把完整 `frames × skins × k` 常驻显存。使用按帧惰性缓存或分块缓存；需要时在 CPU/磁盘保留索引。

### 8.3 变形公式与局部有界优化

沿用 DuoGS“邻居 joint 相对刚性变换加权”的结构。令 skin `i` 的参考帧为 `r`，初始中心为 `x_i^0`，所属 joint 为 `a`；`p_j(f), R_j(f)` 来自冻结 joints。

```text
delta_i = rho_i / sqrt(3) * tanh(u_i)
x_i(r) = x_i^0 + R_a(r) * delta_i

T_j(r -> f, x) = p_j(f) + R_j(f) * R_j(r)^T * (x - p_j(r))

mu_i(f) = sum_{j in M_f(i)} w_ij(f) * T_j(r -> f, x_i(r))
```

`rho_i` 由局部 joints 间距确定，作为位置修正半径；初始化 `u_i=0`。权重非负、归一化且建图独立于 `u_i` 时，优化后的中心相对同一映射下的初始驱动中心，位移范数不会超过 `rho_i`。这是限制 skins 几何调整的直接约束。

另需检查映射混合本身相对 owner 粗预测的偏移。若某候选映射导致超出局部支撑或出现异常跳变，则拒绝异常邻居/回退 owner，防止“局部残差很小，但绑定已经跨到别处”的情况。

尺度采用受限的 log-scale 修正；旋转采用小角度局部修正，并随 joints 运动传输。混合旋转必须归一化或投影回合法旋转后再构造四元数/协方差，不能把任意矩阵加权和直接当作有效旋转。

新模块需要实现这一有界参数化，不能直接照搬旧 `warping()` 中对 `raw_xyz` 的 `detach()`，否则会切断可学习局部偏移的梯度。冻结的是 joints，不是所有 skins 空间参数。

### 8.4 时序稳定性

邻居替换和权重变化可能引起位置/朝向跳变，应监测相邻帧的驱动轨迹以及局部偏移。必要时在相邻映射的 joint 身份并集上平滑权重；不能按 KNN 列号直接平滑，因为同一列可能已换成另一个 joint。

训练中的相邻帧正则必须显式采样相邻时间，与“上一次随机抽到的帧”无关。若提供连续时间渲染，先插值冻结 joints 的位置/旋转，再用身份对齐且连续过渡的映射；首版验收先覆盖观测帧，不能仅因 skins 带时间参数就宣称具有可靠的连续时间重建能力。

### 8.5 当前 skins 原理与自由度取舍

当前原理可以分为三步：joints 给出可跟踪的几何运动底座；由多个时刻的 joints 生成局部 skins 种子；每个种子通过时变局部映射跟随底座，并学习有界空间修正、外观和时间可见性。

它可以理解为“跟着运动底座走的局部时空支撑”，但不是固定在世界空间的一只盒子。owner 使该支撑随对象运动；参考时间窗不等于硬生命周期；窗口以外是否有效取决于时间 opacity 和门控。参与插值的邻居可以在可信局部范围内更换，owner 本身在 v1 中固定。

因此它确实比 ftgspp 的自由位置/速度学习更受约束，尤其难以离开初始局部去修复严重跟踪错误、迁移到新表面，或表达首阶段未覆盖的结构。这种限制正是当前双层设计用于把主体运动留在 joints、把细节留在 skins 的归纳约束。是否限制过强，需要由用户实验判断，不能预先认定效果更好。

时间中心、时宽、门控、多时刻种子与全序列随机监督仍保留了 ftgspp 的部分特点；自由运动场、自由 relocation 及无锚点空间再分配没有完整保留。因此本方案应称为“参考 ftgspp 的受约束时域 skins”，而不是原版 ftgspp 的等价迁移。

### 8.6 可替换的 skins 位置学习方案

| 方案 | 初始化 | 初始化后的位置学习 | 主要取舍 | 建议顺序 |
| --- | --- | --- | --- | --- |
| A0：固定邻居对照 | 多时刻 joints 种子 | owner 与邻居固定，按帧更新权重/变形 | 最容易隔离动态邻居的影响，适应性较弱 | 对照配置 |
| A：局部锚定 `local_anchor` | 同上 | 固定 owner；可信候选池中逐帧换邻居；有界局部位置/形状修正 | 几何约束最清楚，运动表达上限受底座限制 | v1 主方案 |
| B：动态软局部场 `soft_local` | 同上，owner 仅可作初始化信息 | 查询当前局部 joints 并软插值，允许重新选择参考局部；学习残差/权重 | 更接近“附近 joints 推导位置”，但需解决换参考局部的连续性及跨物体误吸附 | 优先的下一实验 |
| C：自由时域运动 + 软几何先验 `free_prior` | joints 替代 RoMa 点云并提供初速度 | 保留 ftgspp 式自由位置/速度学习，增加距局部几何、运动一致性等软约束 | 更保留原自由度，也可能以错误位置换取更好图像拟合 | 再下一实验 |
| D：受约束主体 + 自由补充层 | 主体由 joints 播种，补充层按误差/覆盖初始化 | 主体采用 A/B；无支撑区域用独立残差高斯 | 可表达新结构，预算、遮挡和职责重叠更复杂 | 确认存在覆盖瓶颈后考虑 |

B 可概括为 `mu_i(t) = Phi_J(local_reference_i, t) + residual_i(t)`；`Phi_J` 由当前附近 joints 决定，不要求固定 owner 永远进入最终混合。重新选择参考局部时必须重表达局部参数，保持重绑定前后的世界位置连续；不能只替换 joint ID 后复用旧 offset。软权重可学习，候选检索与其梯度边界需单独设计。

C 可概括为 `mu_i(t) = x_i + (t - tau_i) * v_i(t)`，再施加与冻结 joints 局部几何/速度的一致性损失。它能直接利用 ftgspp 的运动表示，但几何约束变为软偏好，不具有 A 的局部位移上界保证。只惩罚到最近 joint 的距离会产生向稀疏中心塌缩或跨接触面的风险，需要局部表面/相对结构设计。

当前推荐先实现 A，并用 A0 对照，再以 B 检验“稳定 owner 是否限制过强”。如果主要诉求变为尽量保留 ftgspp 的原始运动自由度，则 C 更贴近该诉求，但需要接受几何保护程度降低。避免在第一轮同时引入 B/C/D、relocation 和新的一阶段 loss，否则难以判断收益或问题来自哪一项。

本次只完善这些策略边界和接口，不实现多套代码。初始化方式、位置策略、时间 opacity、冗余管理作为独立实验轴配置。

### 8.7 向 TaoGS 运动层迁移的条件

A 可以继续用于具有拓扑变化的 joints，但需要升级 joint provider 的能力：持久 ID、逐帧有效掩码、出生/消失时刻和局部图版本。新 joint 出生后可以在其有效参考帧播种 skins；失效 owner 对应的 skins 要显式停用，或通过独立的 reanchor 策略重绑定。

原公式依赖 `R_j(r), p_j(r)`；若候选 joint 在 skin 的旧参考帧尚未出生，就不能直接代入。需改用双方共同有效的局部参考帧、连续重锚定，或拒绝该候选。生命周期失效也不能仅依赖 ftgspp 的时间门控去处理，因为常驻门控可能跨越 owner 的有效区间。

因此可迁移的是“joints 提供局部运动场、skins 学细节”的分层设计；固定数量矩阵、永久 owner 及完整参考帧可用性并不能自动迁移。B 的多参考局部设计可能更适合后续拓扑变化，但仍需要这些生命周期规则。

## 9. 阶段二训练组织与损失

### 9.1 训练循环

训练一个共享的时域 skins 集合。每次迭代随机采样时间帧及该时间的相机，查取冻结 joints 与该帧映射，计算当前 skins 的空间状态与时间 opacity，再交给现有 DuoGS 渲染器。

建议在同一阶段内采用短暂外观 warmup，再开放有界空间细化；这是 skins 阶段内部的优化日程，不额外增加一个独立训练阶段。

v1 的任何二阶段 optimizer 参数组都不包含 joints 参数、`warpDQB.rel_trans`、相机位姿或无约束世界坐标速度。冻结 joints 以不可训练张量提供，优化前后保存其校验信息。未来 C 的自由速度是显式替代配置，不应混入 A 的默认参数组。

### 9.2 损失组成

```text
L_skin = lambda_rgb * L1 + lambda_ssim * (1 - SSIM)
       + lambda_perceptual * L_perceptual
       + lambda_local * L_local_offset
       + lambda_shape * L_scale_rotation
       + lambda_temporal * L_temporal_local
       + lambda_opacity * L_opacity_reg
       + lambda_scale * L_scale_reg
       + lambda_gate * L_gate
```

| 项 | 目的与使用约定 |
| --- | --- |
| 图像 L1 / SSIM | 沿用 baseline 与 ftgspp 都具有的多视角重建监督 |
| 感知损失 | 可选；先确认输入归一化、现有库接口及具体权重，再开启 |
| 局部偏移损失 | 惩罚相对于局部半径归一化的修正，同时以有界参数化限制最大位移 |
| 尺度/旋转损失 | 限制相对初始化的膨胀与旋转，避免通过大高斯掩盖错误 |
| 局部时序损失 | 在 owner/局部坐标系中约束相邻帧的残差和属性变化，避免惩罚正常的主体运动 |
| opacity / scale 正则 | 参考 ftgspp 抑制冗余覆盖与大尺度漂浮点，按当前模型尺度重新标定 |
| gate 正则 | 启用门控时参考 ftgspp 的 `mean(1 - gate)`；需观察是否导致过多跨时间重复覆盖 |

不直接惩罚 skins 世界坐标位置在相邻帧保持不动，也不将粗 joints 渲染当成最终 RGB 教师，否则会抹去希望恢复的细节。若需额外几何监督，优先约束局部相对结构；粗深度/轮廓只能作为有容差的辅助项，并先确认现有渲染器能否提供相应输出。

所有新约束权重、空间半径及时间宽度都是待调参配置，不把论文经验常数直接当作已经适合当前数据的结论。

### 9.3 增密、剪枝和 relocation

首版优先通过有预算的局部初始化提供足够 skins，关闭 relocation 和训练中的全局空间重采样。当前只预留统计与策略边界，不提前实现或选择改造方式；等用户比较各方案的冗余情况后再讨论。

relocation 的直接作用通常是复用已分配的低贡献槽位，让固定预算中的高斯更有效，并不等于每次调用都会减少总 GS 数。总量由初始预算及增密/剪枝规则共同决定，应分别记录总数、当前时间活跃数和跨时间有效数。

低 opacity 点若在其他时间仍有效，不能仅根据当前一帧就删除。冗余统计应覆盖抽样时间/视角，结合可见性、累计渲染贡献及重复覆盖，避免把遮挡点或短生命周期点误判为无用。

后续允许局部增密时，子 skin 必须继承 owner、参考帧和时间参数，局部偏移保持在支撑内，同时更新映射缓存、点身份和 optimizer 状态。允许 relocation 时也必须同步这些元数据；不能只复制 ftgspp 的高斯张量而留下旧 anchor。

### 9.4 显存优先的执行约定

默认 `memory_priority=true`，优先控制 GPU 峰值，接受重复读取、重复建图和 CPU 计算带来的速度损失。

1. **图像逐帧/逐视角上 GPU。** 全序列 RGB 留在磁盘/CPU；随机访问一个帧，再选一个相机，处理后释放该图及渲染图的引用。CPU 缓存也设上限，不要求所有图像预加载。
2. **第一阶段优先复用已有开关。** 原 `data_device` 支持 CPU 图像驻留，新入口优先显式传 `--data_device cpu`；现有训练循环已对选中的图像调用 `.cuda()`。相机矩阵仍按原实现驻留 GPU，不能把该开关表述为整个 Camera 都在 CPU。
3. **轨迹分片读取。** joints 保存为逐帧 CPU/磁盘分片；GPU 只保留当前所需帧、局部参考数据及小规模相邻帧。避免一次加载 `T × N_joint` 到显存。
4. **映射按需计算。** CPU KD-tree/分块查询优先使用已有依赖；不构造完整 `N_skin × N_joint` 距离矩阵。映射和参考帧查表采用有容量上限的 CPU LRU/磁盘缓存。
5. **冻结变换不留计算图。** joints 和建图过程在 no-grad 下处理；只为 skins 的可学习量保留梯度。必要时在 CPU 分块合成每个 skin 的混合变换，再将当前有效条目传入 GPU，避免长期保存每帧所有邻居中间张量。
6. **一个时间/一个视角为默认批次。** 需要多视角聚合时顺序前向/反向并正确归一化，再统一 optimizer step；相邻时间正则也按有限帧顺序计算。该设置不等价于所有 batch 情况下的相同优化轨迹，需要保持各项损失缩放定义一致。
7. **限制渲染临时内存。** 当前时刻依据完整时间 opacity 筛选可忽略项，按需使用分辨率、预算和 rasterizer 已支持的设置；推理/指标在 no-grad 下逐帧执行。不把“分块准备高斯”宣称为可以无条件独立渲染并相加，透明度合成仍需正确排序/后端支持。
8. **所有缓存可释放。** checkpoint、日志和导出只保存 detach 后的 CPU 数据；中间图不跨迭代积累。`empty_cache()` 不能解决仍被引用的张量或训练状态占用。

显存限制的另一部分是 skins 参数、梯度和 Adam 状态，规模大致随总 skins 数增长。ftgspp 的逐帧数据采样也不意味着其模型/optimizer 自动逐帧卸载。首版先用 GS 总预算控制这一部分；若仍不满足，才另行设计 CPU optimizer offload 或时间分区参数管理，尤其要处理门控为常驻的 GS，不能承诺只改 loader 就解决所有 OOM。

## 10. 实验工作区、最小改动与可替换模块

### 10.1 目录组织

Markdown 方案统一放在 `plans/DualRep_Dual/`。当前实际存在的文件为 `plans/DualRep_Dual/plan_train_v1.md`，不在 `plan/` 或实验代码目录再维护副本。以下目录记录原始实施组织；恢复代码的后续目标结构以第 10.5 节为准，阶段交接的命名与职责以第 10.6 节为准，当前接口见 implementation_v1.md 第 9.13 节，检查点命名和严格读取规则见 V1-C019 与第 9.14 节。

```text
plans/
  DualRep_Dual/
    plan_train_v1.md             # 当前方案；以后确认新版本再另建文档

DualRep_Dual/
  __init__.py
  train.py                      # 新入口：stage1 / stage2 / all
  evaluate.py                   # 用户手动评估入口
  configs/
    base.yaml                   # 公共时间、内存及数据约定
    local_anchor.yaml           # A 的配置，归属 A 模块
    fixed_neighbors.yaml        # A0 对照，实施时按需增加
  core/
    types.py                    # 少量公共数据结构及必要接口约定
  joints/
    trainer.py                  # train_joints：整段 joints 训练调度
    training_loop.py            # train_joint_frame：从 DuoGS 复制的逐帧循环
    training_provenance.json    # 原始版本、hash、复制范围与本地函数名映射
    stage1.py                   # 本地训练副本的进程包装器
    resume.py                   # 旧阶段一恢复 API 的兼容转发
    sequence.py                 # 旧 JointSequence API 的兼容转发
    joint_trajectory.py         # FrozenJointTrajectory、load_joint_trajectory
    storage.py                  # 旧归档 API 的兼容转发
    joint_archive.py            # build_joint_archive 与显式归档策略
  training_resume/
    base.py                     # TrainingResume 抽象基类
    dispatch.py                 # 阶段识别与惰性分发
    state_utils.py              # CPU 快照与 RNG
    joint_resume.py             # JointTrainingResume
    skin_resume.py              # SkinTrainingResume
  skins/
    joint_input.py              # validate_joint_input
    temporal.py                 # 公共时间 opacity 与外观参数
    initialization.py           # joints 生成通用种子记录
    trainer.py                  # 调用位置策略，不读取其私有字段
    render_adapter.py           # 当前时刻的 renderer 兼容视图
    positions/
      base.py                   # 位置策略的最小契约
      factory.py                # 显式、惰性构造已选择的策略
      local_anchor/
        model.py                # owner/ref_frame/有界偏移
        mapping.py              # A 的局部候选及逐帧关联
        losses.py               # A 专属几何约束
        checks.py               # A 专属合成数据检查
        manifest.json           # 模块所属文件、配置、状态版本
  evaluation/
    geometry.py                 # 有参考几何时的评估
    trajectories.py             # 有参考轨迹时的评估
    diagnostics.py              # 无真值的约束/稳定性/冗余诊断
  utils/
    config.py                   # 现有 YAML 依赖即可满足的配置读取
    checkpoint.py               # 旧 skins checkpoint API 的惰性兼容转发
    memory.py                   # 容量受限缓存、设备统计
    io.py                       # 新工作区特有的 IO 辅助
  tests/                        # 本地合成测试，由 .gitignore 忽略
    __main__.py                 # 禁止真实训练/参数更新的执行入口
    support.py                  # 合成 fixture
    test_contracts.py           # 与具体位置策略无关的逻辑检查
    test_imports.py             # 可选策略缺席时的依赖检查
```

只实现当前实验需要的文件，不提前建立空的 B/C/D 目录或完整插件框架。将来增加 `soft_local/`、`free_prior/` 时，与 `local_anchor/` 并列。公共结构保持少量、明确，避免为了可替换性重构整个 baseline。

建议从项目根目录以 `python -m DualRep_Dual.train ...` 导入新工作区。这样能只读访问项目根目录下的 `scene/utils/gaussian_renderer` 等包，也能通过 `DualRep_Dual.utils` 使用实验工具，避免同名 `utils` 导入混淆。joints 子进程显式使用项目根工作目录，执行 DualRep_Dual 内的训练副本。

2026-11-12 C020：公共测试包已统一为 `DualRep_Dual/tests/`，本地入口为 `python -m DualRep_Dual.tests`，由 `.gitignore` 忽略，发布源码不依赖该目录。测试目录命名规则见根目录 [AGENTS.md](../../AGENTS.md) 和 [DualRep_Dual/AGENTS.md](../../DualRep_Dual/AGENTS.md)。运行代码不导入测试包；新增测试子目录统一使用 `tests/`，现有模块私有单文件检查继续由本地入口收集。

### 10.2 现有实现的复用原则

1. 第一阶段使用原 joints 训练函数的本地副本，保持 loss、图约束、初始化与跟踪算法；恢复和调度改动全部放在 DualRep_Dual 内，原入口保持不变。
2. 原 `Warpper` 完整定义、`training_skin()`、`training_setup_t2_control()` 等即使新主路径暂时不用，也保留原实现，供 baseline 和后续实验调用。
3. 优先直接导入已有纯计算函数；需要调整梯度、设备或返回结构时，用新模块适配，避免另写一套几乎相同的数学函数。旧函数行为不适用时才新增实现，并说明差异，例如旧 `warping()` 对输入位置的 detach。
4. 二阶段通过轻量状态视图提供现有渲染器所需接口；默认不改 rasterizer、根目录模型或损失文件。
5. 若实验需要改写共享函数，在 DualRep_Dual 内建立对应副本或适配器，并记录来源与差异；原版共享文件及“暂时未使用”的函数和依赖保持不变。
6. 依赖方向保持 `DualRep_Dual -> 原项目`。原 `train.py/scene/utils` 不反向导入实验模块，保证移除实验工作区不破坏 baseline。

不直接整体移植 ftgspp 的运行环境。当前 ftgspp 声明 Python 3.12、Torch 2.6/CUDA 12.4、NumPy 2.x，并对 relocation 的 gsplat 版本有要求；DuoGS 当前 requirements 使用 NumPy 1.26.4。优先在 DuoGS 环境移植所需时间公式、采样和损失组织，保留既有 rasterizer，逐项评估新增依赖。

### 10.3 可替换的位置策略契约

位置策略至少负责：从通用种子初始化自己的状态；在时间 `t` 求值并返回空间中心/旋转/尺度及必要有效性掩码；提供自身正则与诊断；导出/恢复带版本的私有状态。外观、时间 opacity、图像采样、通用渲染结果结构不应绑定某一位置策略。

依赖按以下方向组织：

```text
train -> skins.trainer -> 已选择的位置策略 -> joints provider
                      -> 公共时间/外观参数
                      -> render_adapter -> 原 renderer
```

`owner_joint_id/ref_frame/local_offset` 只存在于 A 的私有状态。训练器不直接访问这些字段，也不通过 `if local_anchor` 在各处插入策略专属行为。A 的 loss、KNN、缓存键、有效性规则都由 A 自己提供。将来 C 不需要 owner 时，不传假的 owner、不强迫其继承 A 的数据结构。

工厂只惰性导入选中的策略。未选择策略的依赖缺失或代码已移除时，不妨碍其他策略导入；选择一个不存在的策略则明确报错，不静默切换实验方法。

### 10.4 某一子模块的完整移除与替换

可移除性在实现时由边界和检查保证，而不是删除目录后猜测是否还有引用。以移除 A 为例：

1. 先实现/选择替代策略，或将入口显式配置为该策略不可用；已有 baseline 路径仍独立工作。
2. 按模块 manifest 核对所属文件：`positions/local_anchor/` 的实现、专属 loss/checks、专属配置和文档中的有效引用。公共文件仅列为依赖，不作为该模块拥有的删除对象。
3. 清除工厂中 A 的惰性导入分支及默认配置对 A 的引用；trainer/render/checkpoint 公共代码因不依赖 A 私有状态，原则上无需逐处改写。
4. 旧 checkpoint 明确保留 `position_strategy_id/schema_version`。替代策略不假装能读取 A 的私有状态；按需从同一 joints/通用种子重新初始化，或另写显式、经检查的转换器。
5. 缓存按 `run/strategy_id/version/source_hash` 隔离，只清理确定属于被移除策略的生成缓存。数据集、共享轨迹、其他策略缓存与用户实验结果不随代码删除。
6. 对当前工作树执行引用搜索、未选择策略缺席时的导入检查、公共契约检查，并复查文件变更清单，确认未连带修改根目录 baseline。

以上清理目标是当前可运行工作树没有失效依赖或隐藏配置引用。Git 历史和用户保留的旧实验记录继续记录旧方案，不要求抹去历史。每轮替换前保存清晰的版本变更，以便独立回退；后续若重构到根目录，也应继续维护这一依赖方向。

<a id="training-resume-design"></a>

### 10.5 训练恢复基础设施重构方案（2026-11-09，V1-C018 已实施）

本节源于对重构前 `DualRep_Dual/train.py`、`joints/resume.py`、`utils/checkpoint.py` 和 `skins/trainer.py` 的 review。以下设计已按 V1-C018 实施；旧 Python API 模块保留转发，CLI 不变；C019 已统一磁盘 format 且不兼容旧格式。55 项 CPU 合成检查通过，C018 的状态/归档等价核对保留为历史证据；未执行真实训练。实现细节及源码证据见 implementation_v1.md 第 9.13 节。

#### 10.5.1 当前问题与重构目标

重构前 `joints/resume.py::read_resume()` 同时识别两个阶段，却位于 joints 私有目录；`utils/checkpoint.py` 同时拥有 RNG/CPU 状态工具与 skins 专用模型构造、保存和加载逻辑。joints 导入该工具模块时会间接导入 skins 模型，公共工具与阶段实现的依赖边界不清晰。

检查点 format 统一采用 `DualRep_Dual-{stage}-{representation}`：`DualRep_Dual-stage1-joints` 与 `DualRep_Dual-stage2-skins`。它们表示磁盘格式，入口仍用独立的 resume_stage 选择训练阶段；公共恢复契约和阶段专用顺序保持分离。C019 按用户要求直接替换旧格式，不提供别名或自动转换。

本文的 resume 指完整训练状态恢复；完整训练流程中的阶段一到阶段二交接，以及其他 skins 实验读取冻结 joints 归档，均属于阶段结果使用，由归档与轨迹读取模块管理，不并入恢复类。归档写入、已有归档处理、阶段二输入验证和读取的命名细则见第 10.6 节。仅加载模型用于评估也需要与恢复 optimizer、训练游标和 RNG 的续训操作区分。

#### 10.5.2 目录、文件与类命名

建议将代码目录命名为 `DualRep_Dual/training_resume/`，显式表达训练恢复职责。`checkpoints/` 继续用于 `<run>/stage1/checkpoints/`、`<run>/stage2/checkpoints/` 等产物目录。具体实现文件与类名均保留 `resume`，避免单独使用 `joints.py/skins.py` 被理解成模型定义。

```text
DualRep_Dual/
  training_resume/
    __init__.py                 # 轻量包入口，不提前导入两阶段实现
    base.py                     # TrainingResume 抽象基类
    dispatch.py                 # ResumeInfo、格式到阶段映射、read_resume、create_training_resume
    state_utils.py              # cpu_state、capture_rng、restore_rng
    joint_resume.py             # JointTrainingResume：stage1 / joints
    skin_resume.py              # SkinTrainingResume：stage2 / skins
```

| 对象 | 建议命名 | 含义与边界 |
| --- | --- | --- |
| 公共基类 | `TrainingResume` | 统一训练状态保存、读取与校验契约；不定义模型或训练算法 |
| 第一阶段子类 | `JointTrainingResume` | joints 帧内、帧间状态及已完成结果前缀管理 |
| 第二阶段子类 | `SkinTrainingResume` | skins 模型重建、状态保存与完整续训管理 |
| 阶段标识 | `stage1` / `stage2` | 与现有 CLI、输出目录一致；`all/prepare` 是执行模式，不是检查点所属阶段 |
| 表示名称 | `joints` / `skins` | 用于说明模型职责，不额外构造另一套阶段编码 |
| 入口变量 | `resume_stage` | 识别出的训练阶段；未指定恢复时为 `None` |
| 格式与版本 | `checkpoint_format` / `schema_version` | 代码层名称；磁盘现有 `format/version` 字段保持原样 |
| 识别结果 | `ResumeInfo` | 只含 stage、checkpoint_format、schema_version 等元数据，不长期持有模型张量 |

`JointTrainingResume`、`SkinTrainingResume` 使用与现有 `JointSequence/SkinSystem` 相近的单数类型命名；文件与变量使用 snake_case。公共读取仍可叫 `read_resume()`，但从通用调度模块导入；推荐返回 `(ResumeInfo, payload)`，将识别结果与完整状态分开。原来的 `resume_format` 预览字段可以保留，另补 `resume_stage`，不要把原字段静默改成另一种含义。

#### 10.5.3 基类与子类的职责

采用一层抽象基类和两个具体子类。基类承载确实共用的检查与保存流程，阶段状态通过子类实现；不为统一接口引入大量不适用参数或空实现。

| 层次 | 负责内容 | 具体约束 |
| --- | --- | --- |
| `dispatch.py` | CPU 读取、dict/format/version 检查、格式映射、按 stage 惰性选择子类 | 读取阶段不构造模型、不加载 renderer、不初始化 CUDA；结构可读不代表满足完整续训条件 |
| `TrainingResume` | 公共阶段/版本核对、保存模板、阶段状态校验及恢复的抽象契约 | 复用现有 `atomic_torch()`；不在基类中统一恢复 RNG，不接管训练循环 |
| `state_utils.py` | CPU 状态副本与 RNG 捕获/恢复等无阶段语义的函数 | 不导入 joints/skins 模型；不强制把纯函数变成基类方法 |
| `JointTrainingResume` | GaussianModel/Adam、增密统计、图/warp、相机栈、帧与迭代游标、已完成 PLY、签名校验 | 保留当前帧内/帧完成边界及分支复制规则；不引入第二阶段的 scheduler 假设 |
| `SkinTrainingResume` | 位置策略及时间/外观模型重建、optimizer/scheduler、step、来源与训练签名、RNG | 保留先构造参数组、后加载优化器状态、最后在正确位置恢复 RNG 的顺序 |

建议最小契约为：基类提供 `save(path, context)` 与公共头部校验；子类实现 `capture_state(context)`、`validate_state(payload, context)`、`restore_state(payload, context)`。`save()` 在训练器确认的安全边界调用子类捕获状态，生成 detach 后的 CPU 快照，再原子写入。`context` 表示各阶段明确声明的运行上下文类型，具体字段在实施时随调用点确定；不要求两阶段传入相同模型或填充大量 `None`，也不做任意 `**kwargs` 参数转发。

`restore_state()` 的含义是恢复调用边界允许恢复的状态，不承诺一次调用恢复全部对象。第一阶段继续保留 `skip_frame/restore_context/begin_frame/after_iteration/complete_frame` 等阶段生命周期方法；第二阶段可区分模型重建与训练状态恢复。基类不强迫两阶段采用同一生命周期。子类需要的模型依赖在选中阶段后加载，`dispatch.py` 不依赖阶段私有结构。

评估入口继续支持仅重建 skins 模型；可由 `SkinTrainingResume.load_model()` 提供，不要求存在 optimizer/scheduler，也不恢复全局 RNG。完整续训入口必须额外校验训练状态是否齐全。二者共享模型重建代码，但保留不同的校验要求，避免重构破坏 `DualRep_Dual.evaluate`。

#### 10.5.4 入口调度、恢复顺序与依赖方向

`train.py` 读取 `ResumeInfo.stage` 后，只做 CLI 冲突检查、阶段开关计算及恢复路径分发。`read_resume()` 校验文件格式；各阶段恢复器再校验算法、数据、完整状态和来源，不把这两层检查混为一谈。

| 指定恢复来源 | `--stage all` | `--stage stage1` | `--stage stage2` | `--stage prepare` |
| --- | --- | --- | --- | --- |
| 未指定 `--resume` | 正常执行两阶段 | 正常执行第一阶段 | 从已有 joints 归档启动第二阶段 | 按现有导入规则准备归档 |
| joints / stage1 checkpoint | 恢复第一阶段，完成归档后新建第二阶段训练 | 恢复第一阶段 | 拒绝阶段冲突 | 拒绝 |
| skins / stage2 checkpoint | 跳过第一阶段并恢复第二阶段 | 拒绝阶段冲突 | 恢复第二阶段 | 拒绝 |

第二阶段恢复仍依赖匹配的冻结 joints 归档；识别出 stage2 不等于检查点能替代该归档。第一阶段完成后新建第二阶段时，不把第一阶段恢复路径继续传给 skins。

依赖方向保持：`train -> training_resume.dispatch`；各阶段 runner/trainer 按需使用对应子类；`JointTrainingResume/SkinTrainingResume -> TrainingResume + state_utils + 各自模型依赖`。基础设施不反向导入训练入口或启动训练循环，原 DuoGS 源码不导入新恢复模块。

RNG 恢复由子类与训练器在原有生命周期位置协作完成：第一阶段帧内恢复在当前 Scene/模型构造后恢复相机栈及 RNG；帧完成恢复在下一帧 Scene 构造前恢复 RNG。第二阶段完成模型、优化器、scheduler 及可选 LPIPS 等构造后才恢复 RNG。不能用基类的一次自动恢复替代这些不同时间点。

`train.py` 仅识别阶段后及时释放完整 payload，避免与后续阶段加载同时持有两份大快照。第一阶段存在父进程与训练子进程，允许分别读取；本次不以跨进程共享 payload 或通用缓存扩大重构范围。

#### 10.5.5 统一检查点命名与严格读取边界（C019）

自 2026-11-10 起，仅写入并接受以下两种训练检查点格式，不保留新旧两套命名模式：

| format | version | resume_stage |
| --- | --- | --- |
| `DualRep_Dual-stage1-joints` | `1` | `stage1` |
| `DualRep_Dual-stage2-skins` | `1` | `stage2` |

命名结构统一为项目、阶段、表示。version=1 的状态字段和张量布局不变，但 format 是严格协议的一部分；旧名称、未知格式/版本、旧模型 tuple 均直接报错，训练恢复及评估模型加载使用同一规则。不提供旧名称别名、回退分支、批量改写或自动转换。已有用户文件保留原样，旧格式文件无法直接由当前版本恢复或评估。

第一阶段源码签名由当前 20 个受校验源码文件的实际 hash 生成，只接受与当前摘要完全一致的 code_signature。C018 的旧签名迁移映射、相关 JSON 和读取逻辑已移除；即使手动替换旧文件的 format，也不能借此绕过第一阶段源码检查。参数、数据、初始与已完成 PLY、PyTorch、RNG 布局等其他校验继续执行。

旧 Python 函数/模块名保留的转发仅用于调用接口兼容，不代表支持旧磁盘 format；其保存与读取同样遵守上述唯一的新格式。冻结 joints 归档 format 仍为 `DualRep_Dual-joints`，它是阶段间数据产物，不属于训练检查点的两种格式，索引和分片不需要重写。

#### 10.5.6 后续实施顺序与验收

1. 保存实施前相关源码、真实 diff 和阶段一签名基线；核对已有用户修改、调用者及需要保留的 checkpoint 来源。
2. 建立 `training_resume` 包、阶段/格式映射与无模型依赖的状态工具；引入最小基类，保持 CPU 识别与阶段惰性导入。
3. 迁移第一阶段控制器与第二阶段保存/重建逻辑，保留各自生命周期；接入 runner、wrapper、trainer、evaluate 和现有检查入口。
4. 将 `train.py` 中格式字符串分支改为 `resume_stage`，保持上表的执行语义、CLI 参数及输出目录。
5. 同步签名覆盖与第 10.5.5 节的严格读取规则；更新实现文档、模块导读、调用图和对应的新 `V1-Cxxx`，本次文档记录使用 `V1-D007`，不提前消耗代码变更编号。

验收使用静态检查与小规模 CPU 合成状态，不启动训练或执行 `optimizer.step()`：

- 基类不可直接实例化，两个子类满足保存/校验/恢复契约；无关阶段缺席时，公共识别及另一阶段的导入不受影响。
- 两种新格式可识别且写入名称一致，旧格式、未知格式/版本、阶段冲突、缺失续训状态可诊断；覆盖上表的 CLI 调度与 dry-run 输出。
- 合成状态往返保留模型形状、optimizer/scheduler 状态、RNG、相机栈、游标与冻结来源；覆盖第一阶段帧内、末迭代仅提交和帧间恢复，以及第二阶段构造后恢复 RNG 的顺序。
- 保留完成 PLY 校验、分支复制、归档续接、原子保存失败保护、配置/数据/源码签名拒绝规则；只接受当前源码签名，不设置历史签名兼容名单。
- 评估可仅加载模型而不恢复全局 RNG；检查入口、导出及现有恢复相关回归检查通过。真实 CUDA 恢复、训练收敛及质量验证继续由用户手动完成。

C018 已执行 54 项 CPU 合成检查，并验证两阶段新旧快照字段/张量等价、旧 stage1/skins 快照可加载、归档索引字节及分片 hash 一致、9 个 stage1 状态辅助函数 AST 一致。这是 C018 的历史结果；当前 C019 共 55 项检查通过，旧检查点接受规则已被第 10.5.5 节替代。源码依据和当前限制见 implementation_v1.md 的 C019 与第 9.14 节。

<a id="stage-handoff-design"></a>

### 10.6 训练恢复与两阶段结果交接的语义和命名（2026-11-09，V1-C018 已实施）

本节补充第 10.5 节：用户要求把训练中断恢复与正常训练中阶段二使用阶段一结果明确区分，并进一步区分阶段一归档产出、已有归档处理、阶段二验证及读取。此设计由 `V1-D008` 记录，并按 `V1-C018` 完成模块及参数迁移；旧 API 保留为兼容转发。

#### 10.6.1 术语与对象边界

正常 `all` 流程中的阶段交接不称为 resume：阶段一完成跟踪后，将模型输出固化为冻结 joints 轨迹；阶段二以该轨迹为输入，初始化新的 skins 模型并开始训练。这里使用的是阶段一的轨迹结果和必要属性，不是把第一阶段的可训练模型、Adam 或训练游标恢复成第二阶段模型。显式指定已有归档开展另一组 skins 实验，使用同一数据契约。

| 行为 | 中文表述 | 代码用词 | 状态边界 |
| --- | --- | --- | --- |
| 从 checkpoint 继续原阶段训练 | 训练中断恢复、恢复训练 | `resume`、`resume_checkpoint`、`restore_training_state` | 恢复模型、优化器、进度、采样/RNG 及阶段私有上下文 |
| 将完成的 joints PLY 转为冻结轨迹产物 | 阶段一轨迹归档 | `build_joint_archive`、`joints_archive` | 校验源结果，写入帧分片和最终索引；不代表可恢复训练的 checkpoint |
| 处理已经存在的归档目标 | 归档复用或未完成归档重建 | `existing_archive_policy`、`reuse_or_rebuild` | 按归档完整性与来源匹配决定行为，不恢复训练模型 |
| 检查归档自身是否完整、未变化 | 归档完整性验证 | `verify_integrity` | schema、索引、分片与校验值；属于数据层职责 |
| 检查轨迹是否适用于本次 skins 训练 | 阶段二输入验证 | `validate_joint_input` | 帧范围、FPS/时间约定、身份及所需属性等输入契约 |
| 按需读取冻结轨迹以驱动 skins | 冻结轨迹加载与使用 | `load_joint_trajectory`、`joint_trajectory` | 有限 CPU 缓存与按帧访问，不启动第一阶段优化 |

`resume` 仅用于训练中断恢复；`reuse` 仅用于使用已存在且通过验证的产物；`archive/build` 表示产物构建；`validate/verify` 表示检查；`load` 表示数据读取。文档不再用“训练复用”泛指恢复训练。使用既有轨迹不需要额外的 `reuse=True` 开关，来源路径和阶段选择已经表达意图。

#### 10.6.2 目标模块和接口命名

阶段交接的数据模块留在 `joints/`，不继承 `TrainingResume`，不为归档与读取另建恢复子类。建议以明确文件名区分产物写入与运行期轨迹读取；阶段二特有的输入要求由 skins 侧管理：

```text
DualRep_Dual/
  training_resume/              # 第 10.5 节：仅管理训练中断恢复
  joints/
    joint_archive.py            # build_joint_archive、已有归档处理与源 PLY 匹配
    joint_trajectory.py         # FrozenJointTrajectory、load_joint_trajectory
  skins/
    joint_input.py              # validate_joint_input：阶段二输入契约
    trainer.py                 # 使用已验证的 joint_trajectory；独立接收 resume_checkpoint
```

`FrozenJointTrajectory` 表达不可训练的轨迹读取对象，不是第一阶段模型或归档写入器。它继续拥有有界 CPU 缓存、按帧访问、参考图及间距的惰性构造能力；`verify_integrity()` 属于其数据完整性接口。`validate_joint_input(joint_trajectory, data_config)` 先调用归档完整性验证，再检查阶段二所需的数据契约，不写归档、不启动训练、不改变 RNG。

`load_joint_trajectory()` 负责打开索引和建立读取对象，不能只因加载成功就宣称全归档通过验证；阶段二在模型初始化或 checkpoint 恢复前显式完成输入验证。归档写入模块也可以使用该读取对象验证已提交归档，但不导入 skins 的输入规则，保持依赖方向清晰。

| 当前名称或位置 | 目标名称或位置 | 迁移含义 |
| --- | --- | --- |
| `joints/storage.py::archive_joint_plys()` | `joints/joint_archive.py::build_joint_archive()` | 明确从源 PLY 构建并提交轨迹产物 |
| 归档函数中的 `resume` 布尔值 | `existing_archive_policy` | 明确目标已存在时的处理策略，解除与训练恢复的语义混用 |
| `joints/sequence.py::JointSequence` | `joints/joint_trajectory.py::FrozenJointTrajectory` | 明确冻结轨迹读取对象，保留已有行为与缓存约束 |
| `JointSequence.verify()` | `FrozenJointTrajectory.verify_integrity()` | 明确数据完整性检查，区别于训练参数和来源匹配 |
| trainer 内分散的轨迹输入检查 | `skins/joint_input.py::validate_joint_input()` | 汇集阶段二输入要求，不把数据集图像检查或 checkpoint 配置检查混入其中 |
| `archive`、作为冻结输入的 `sequence` | `joints_archive`、`joint_trajectory` | 分别表示磁盘归档路径与运行期读取对象 |
| 训练函数/runner 中的恢复路径 `resume` | `resume_checkpoint` | 明确恢复状态的来源；CLI 仍保留 `--resume` |
| `joint_resume` | `joint_resume_checkpoint` | 与 `skin_resume_checkpoint` 对称，仅表示各阶段恢复路径 |

CLI 保留 `--joints` 与 `--resume`，可通过 argparse 的 `dest` 分别映射为 `joints_archive`、`resume_checkpoint`，不要求用户修改已有命令。日志和帮助文字分别描述“冻结 joints 轨迹输入”与“完整训练状态恢复”。`prepare` 继续表示从已有跟踪 PLY 构建归档，`motion_folder` 可在内部局部变量中解释为 `joint_ply_directory`；不借此次整理批量重命名原 baseline 的兼容参数。

第 10.5 节对 `TrainingResume` 的最小恢复契约仍然有效；本节的 `restore_training_state` 是训练恢复职责的用词，是否将原 `restore_state()` 进一步细化命名应随各阶段调用边界确定，不与数据加载接口混用。

#### 10.6.3 归档创建、复用与重建策略

重构前 `archive_joint_plys(..., resume=True)` 同时覆盖两条路径：有完整 `index.json` 时验证并复用；没有提交索引时从源 PLY 重新构建分片。后者不是已经实现的按分片断点续写，不能仅改名为 `resume_archive` 或宣称跳过了此前完成的分片。

目标接口使用显式的 `existing_archive_policy`，第一轮只需两种策略：

| 策略 | 目标不存在或为空 | 已存在完整索引 | 已有部分文件但未提交索引 |
| --- | --- | --- | --- |
| `error`（默认） | 构建归档 | 拒绝覆盖 | 拒绝覆盖 |
| `reuse_or_rebuild` | 构建归档 | 完整性、帧/FPS/图设置及源 PLY 校验值全部匹配后复用，否则报错 | 从完整源 PLY 重新构建所属分片，成功后提交索引 |

重建继续要求全部源帧可用，保留固定身份、冻结属性和有限 CPU 内存约束。只有本归档拥有的目标分片可以重写；无法识别的已有文件应报错，不按“恢复”名义递归清理目录。完整归档匹配失败不自动降级为重建，不替换成另一条轨迹；最终索引仍须在全部分片完成后原子提交。

训练恢复状态与归档策略分开传递。为保持原行为，调度器可以在明确恢复 stage1 时选择 `reuse_or_rebuild`，正常新建归档选择 `error`；归档函数自身不读取训练 checkpoint，也不判断是否恢复训练。此处定义内部策略，不新增必须由用户填写的 CLI 开关。

#### 10.6.4 阶段二验证与 checkpoint 来源匹配

阶段二存在三项不同检查，命名与所有权需要分开：

1. **归档完整性：** `FrozenJointTrajectory.verify_integrity()` 核对索引与分片的完整性；按帧加载继续执行张量、身份与数量等数据校验，不能因入口验证而删除这些保护。
2. **训练输入适用性：** `validate_joint_input()` 核对本次帧列表、FPS/时间和所需轨迹属性等；新 skins 训练和恢复 skins 训练都必须执行。图像及相机数据检查仍由数据集层负责。
3. **恢复来源一致性：** 仅恢复 skins 时，由 `SkinTrainingResume` 检查 checkpoint 中的 `source_index_hash` 与当前轨迹索引是否一致，并执行原有训练配置、策略版本及状态完整性校验。

第二项通过不等于第三项通过：同样帧数/FPS 的不同 joints 结果，不能用于恢复原 skins 训练。全新训练从初始 step 建立新的模型、optimizer 和随机状态；恢复训练继续加载已保存的这些状态。二者可以使用同一条冻结轨迹，但生命周期不同。

#### 10.6.5 调用流程与典型组合

```text
正常 all：
  训练 joints -> build_joint_archive -> load_joint_trajectory
             -> validate_joint_input -> 初始化并训练新的 skins

已有 joints 结果上的新实验：
  --stage stage2 --joints <archive>
  load_joint_trajectory -> validate_joint_input -> 初始化并训练新的 skins

恢复 stage1：
  --resume <stage1_checkpoint>
  JointTrainingResume -> 完成 joints -> build_joint_archive（reuse_or_rebuild）
  若选择 all，再验证轨迹并启动新的 skins 训练

恢复 stage2：
  --stage stage2 --joints <archive> --resume <stage2_checkpoint>
  load_joint_trajectory -> validate_joint_input
  -> SkinTrainingResume 校验来源并恢复训练状态 -> 继续 skins 训练
```

示意接口为 `train_skins(config, joint_trajectory, run, resume_checkpoint=None)`：`joint_trajectory` 始终是冻结输入，`resume_checkpoint` 可选且只表示阶段二完整状态。同一 run 内可以使用默认的 `stage1/joints` 路径，外部实验可以通过 `--joints` 指定来源；不要求为了使用轨迹同时提供 checkpoint。恢复 stage2 也不自动启动 stage1 或重建归档，输入缺失或不匹配时明确报错。实际命令仍需保留原有 config、数据、输出等必要参数，上述仅展示相关选项。

#### 10.6.6 兼容、实施与验收补充

本节实施时与第 10.5 节联动更新调用者、导入、日志、帮助和检查代码，保留阶段调度语义、磁盘布局、归档 `format/version`、checkpoint 状态字段和 `source_index_hash` 的计算方式；训练 checkpoint 的 format 按 C019 统一，旧命名不兼容。单纯命名整理不得重写已有归档索引：索引字节变化会影响 skins checkpoint 的来源校验。旧导入或参数如需过渡兼容，使用明确转发并标注映射，不能把旧归档 `resume` 继续当作训练恢复参数向下传递。

静态检查与 CPU 合成验收补充：新 `all` 交接无需 checkpoint；同一归档可支持多次新的 skins 初始化；stage2 恢复同时要求归档和匹配 checkpoint；缺失/损坏归档、输入配置不匹配、checkpoint 来源不匹配分别诊断；两种归档策略及完整/未提交状态分支符合上表；正常输入验证不恢复 RNG、不写归档；原子提交失败保护、缓存上限、模型冻结及原 CLI 命令保持有效。源码签名兼容继续遵循第 10.5.5 节，不因改名自动放行。

C018 已实施上述接口、归档策略、输入验证及调用流程，并通过对应 CPU 合成检查；完整测试共 54 项，无训练迭代或参数更新。磁盘索引与快照兼容验证结果见 implementation_v1.md 第 9.13 节。

### 10.7 两阶段训练接口命名（2026-11-12，C021 已实施）

joints 和 skins 的整段训练入口统一放在各自包的 trainer.py 中，分别为 `DualRep_Dual.joints.trainer.train_joints()`、`DualRep_Dual.skins.trainer.train_skins()`。完整包名区分两个模块，不导入或覆盖原版根目录 train.py，也不修改原版 training_joint/training_skin；同名 trainer.py 不会造成冲突。

| 职责 | joints 当前命名 | skins 对应入口或职责 |
| --- | --- | --- |
| 整段训练调度 | `joints/trainer.py::train_joints()` | `skins/trainer.py::train_skins()` |
| 子进程命令构造 | `build_joint_training_command()` | skins 在当前进程直接调用训练器，无额外子进程命令 |
| 逐帧优化 | `joints/training_loop.py::train_joint_frame()` | skins 训练器中的全序列迭代循环 |
| 初始点云准备 | `prepare_joint_initial_ply()` | skins 的 initialize_skins/build_system |
| 完整状态恢复 | `JointTrainingResume` | `SkinTrainingResume` |
| 训练源码溯源 | `training_provenance.json` | 阶段专用构造/策略 schema 校验 |

复制代码的本地日志与评估辅助函数分别命名为 prepare_joint_output_and_logger、report_joint_training，来源 JSON 保留原函数名及 local_function_names 映射。公共 COLMAP 解析器入口为 load_colmap_parser，不再以训练阶段的历史 baseline 称呼工具。

配置额外 CLI 参数使用 `joints.extra_args`；dry-run 输出字段为 `joint_training_command`；stage1 checkpoint 的参数记录为 `joint_args`；manifest 的种子记录为 `joint_rng_seed`；新归档 metadata 的训练来源记录为 `joint_training`。几何计算中的 baseline_xyz 等参考量不属于阶段名称，保持原义。

这是命名与接口调整，训练数学、梯度、采样、原 CLI 选项、阶段顺序和输出目录不变；不保留旧训练模块或函数的别名。已有配置须更新 joints 的旧额外参数键。源码签名路径和内容随重命名改变，按 C019 的严格策略，之前的 stage1 checkpoint 不会自动接受；旧 skins checkpoint 中保存的配置若仍包含旧键，也会被严格配置加载拒绝。状态 format/version 不变，不自动改写已有 config、checkpoint 或归档。

本地 `python -m DualRep_Dual.tests` 共 56 项 CPU 合成测试通过，包含复制函数命名还原后的原版 AST 等价检查、原版训练文件内容检查和无根 train 模块导入检查。未运行真实训练或参数更新。具体源码证据及兼容影响见实现文档 C021 和第 9.16 节。

### 10.8 joints 的显式训练状态参数（2026-11-13，C022 已实施）

`joints/training_loop.py::main()` 局部创建 joint_graph、warpDQB 和 joint_checkpoint，并通过关键字参数传给 train_joint_frame。图和 warp 必须提供，恢复控制器默认 None；删除这三个对象的 global 声明及模块级 checkpoint 默认值。各帧仍共用同一次 main 调用创建的实例，不重复初始化图或恢复控制器。

本轮只调整依赖传递，不引入上下文类或修改子进程/runpy 工厂注入机制。逐帧函数体、恢复边界和原始训练数学不变，原版 DuoGS 文件保留。provenance 记录本地参数适配；测试在去除明确列出的参数和既有适配后继续核对原版 AST。

57 项 CPU 合成测试通过，包括替身 main 调度、多次调用隔离、有/无 checkpoint 和恢复顺序；不执行真实训练或参数优化。源码签名随本地修改改变，之前的 stage1 checkpoint 按严格规则拒绝，不做兼容放行。完整影响和源码证据见 implementation_v1.md 的 C022 及第 9.17 节。

## 11. 输出、恢复和渲染

建议逻辑输出结构：

```text
<run>/
  config.json
  stage1/
    track/ckt/point_cloud_<frame>.ply
    joints/frames/frame_<frame>.pt
    joints/index.json            # 身份、帧号、时间和分片索引
    manifest.json                # 真实/随机初始化及来源记录
  stage2/
    init_skins.pt
    checkpoints/step_<iteration>.pt
    mapping_cache/<strategy_id>/<version>/
    metrics/
    export/point_cloud_<frame>.ply
```

二阶段 checkpoint 分开保存公共 `temporal/appearance_state` 和 `position_state={strategy_id,schema_version,state}`。A 的私有 state 包含 owner/ref_frame、局部初始状态及映射重建配置。共同元数据包含时间单位、joints 分片索引与来源校验值、optimizer/scheduler、迭代数和 RNG。

分片归档是默认格式；可选的单文件便携打包只作为导出方式，加载后也不要求整段轨迹上 GPU。不同位置策略的 checkpoint 不能仅更改配置名后混用。阶段一归档可被多种 skins 实验共同读取，以减少重复训练和控制比较变量。

标准 3DGS PLY 可以导出某一时刻的渲染切片，以兼容现有逐帧工具；它不能完整保存 `times/durations/gates/owner` 等信息，不能替代新模型 checkpoint。现有压缩与查看器对新增时间参数的支持单独评估，不作为首版训练整合的前置条件。

## 12. 实施顺序、逻辑检查与用户评估计划

### 12.1 执行职责

后续代码实现由助手完成必要的逻辑正确性检查，**不启动真实训练、不准备或消费实际训练数据、不以训练效果作为助手交付的前置条件**。数据准备、完整训练及实验结果由用户手动完成。此次仍只更新本文，不实现检查脚本或训练代码。

助手可以执行语法、静态引用/导入检查，以及小规模合成数据的契约与数学检查。梯度检查仅对合成张量进行前向和 `autograd.grad` 等求导，不调用 `optimizer.step()`、不启动训练循环。依赖或 GPU 扩展不可用时，说明未覆盖的路径，不能把 CPU 逻辑检查表述为完整 CUDA 训练验证。

### 12.2 分步交付

| 步骤 | 交付目标 | 助手负责的逻辑检查 | 用户负责的实际验证 |
| --- | --- | --- | --- |
| P0：数据与轨迹契约 | 标定/图片/点云备用、时间与身份接口 | 合成输入的 real/random 分支、无效输入诊断、时间步长换算 | 实际数据标定、初始点云与图像对应 |
| P1：joints 调度 | 执行保持原算法的 DualRep_Dual joints 副本 | mock 子进程、源函数 AST 一致性、原文件 hash、完整交接与失败处理；不执行真实训练 | 完整阶段一运行、baseline 跟踪效果 |
| P2：skins 初始化 | 多帧种子、预算及时间参数 | 小样本 owner/ref_frame 合法性、数量上限、时宽激活和序列覆盖 | 实际密度及初始化覆盖 |
| P3：映射与空间求值 | 局部 KNN、变形和 renderer 视图 | 单位/平移/旋转变换，访问次序无关，候选切换，权重和旋转有效性 | 接触、遮挡及大运动场景的稳定性 |
| P4：受限优化逻辑 | 参数组、loss 和梯度通路 | joints 无梯度、局部修正非零梯度、位移上界、正确损失缩放；不更新模型 | 阶段二训练是否收敛及细节质量 |
| P5：状态与模块边界 | 序列化、策略选择和缓存 | 合成状态往返、策略版本不兼容诊断、无关策略缺席仍可导入、缓存容量 | 用户 checkpoint 恢复及真实显存峰值 |
| P6：评估接口 | 逐帧图像/几何/轨迹/冗余统计 | 已知合成位移/几何的指标数值和无真值时输出 N/A | 实际数据评估、消融与方案选择 |

### 12.3 几何、轨迹和形变评估

评估划分为“有独立参考的准确性指标”和“无真值的诊断指标”。joints/skins 的自一致性、低 ARAP loss、较平滑轨迹不能单独证明几何或运动准确。

| 评价对象 | 指标建议 | 所需参考/适用条件 | 解读限制 |
| --- | --- | --- | --- |
| 渲染外观 | 留出视角 PSNR、SSIM、LPIPS | 对齐的 GT 图像与相同背景/掩码约定 | 图像好不代表轨迹对 |
| 2D 跟踪 | 标定相机中投影的平均/中位像素误差、阈值 PCK、长时间漂移 | 可独立获得的可见 2D 点轨迹及首帧身份关联 | 阈值按像素或图像对角线归一化，声明是否包含遮挡 |
| 3D 跟踪 | 对应点的 3D 端点误差、时间平均误差及末帧漂移 | 独立 3D 轨迹/已知对应；统一尺度坐标 | 稀疏 joint 不一定等于标注表面点，需要明确绑定与误差传播 |
| 几何表面 | 双向 Chamfer 距离、给定距离阈值的 precision/recall/F-score | GT 点云/扫描/网格；统一提取和采样方法 | 稀疏 joints 中心直接与稠密表面比较会混入表示密度差异 |
| 深度/轮廓 | 深度 MAE/RMSE、轮廓 IoU；有可靠法线时再加法线一致性 | 独立深度/掩码/法线，且输出接口可获得 | 若深度来自同一模型，只能用作诊断，不能视为真值 |
| 形变准确性 | 对应轨迹的位移/速度误差、参考局部边长或变形变化误差 | 独立对应、轨迹或参考几何序列 | 分离刚性运动与局部形变，避免惩罚真实快速运动 |
| 局部几何保护 | skins 相对初始驱动轨迹的归一化位移分布、尺度比与角度修正、支撑越界率 | 本模型的冻结 joints 与局部尺度 | 证明约束是否执行，不证明底座本身正确 |
| 时序/映射稳定性 | 同身份轨迹的速度/加速度异常、跳变率、邻居集合切换率、按 joint ID 对齐的权重变化 | 可计算的时间轨迹、有效性掩码 | 速度/加速度用真实秒间隔；真实急剧运动也会产生大值 |
| 外观时序一致性 | 独立可靠 flow/点轨迹补偿后的光度残差、可见区域闪烁 | 用户已有的独立对应与遮挡信息 | 新 flow 工具不作为当前必须依赖；不直接比较相邻未对齐图像 |

几何误差统一报告世界单位及可选的场景尺度归一化值；PCK/F-score 的阈值、可见性过滤、均值/中位数/分位数及有效样本数需随结果保存。坐标对齐遵循数据预先确定的标定；不能每帧单独对齐来掩盖长期漂移。

首版没有 GT 深度、3D 轨迹或扫描时，相应指标记为 N/A。优先输出可计算的约束/稳定性诊断；用户将来提供独立参考后再运行准确性评估，不把伪真值混入同一结论。

### 12.4 GS 冗余与显存统计

为后续 relocation 决策记录：总分配 GS 数；每个时间的有效 opacity 数；跨抽样时间/视角的有效贡献比例；持续低贡献比例；时间宽度/门控分布；同一局部时空区域的重复覆盖。单帧 low opacity 不足以判定冗余，应同时看是否可见、累计遮挡/贡献，以及时间覆盖。所有阈值与抽样范围写入结果。

比较实际 GPU 峰值 allocated/reserved、CPU/磁盘缓存上限、渲染临时内存和参数/梯度/optimizer 状态占用。模型逐帧访问的显存收益和全局 Adam 状态开销分别报告。真实硬件数据由用户手动运行产生，助手不通过训练获取这些数值。

### 12.5 建议的消融顺序

1. 固定第一阶段 baseline、loss 和数据划分，比较原 DuoGS 与新训练调度。
2. 同一 joints 归档上比较 A0 与 A，观察动态邻居的收益和跳变。
3. 固定位置策略，分别比较时间门控及局部修正强度，避免同时修改多个设计轴。
4. 根据用户结果再比较 B/C，最后决定是否加入 relocation、运动层拓扑或额外 loss。

尽量控制 GS 预算、训练预算和初始化来源；真实/随机初始化分别记录，不混在同一组对比。每组保留相同的 baseline joints 结果，可区分“第一阶段误差”与“skins 约束过强”。

## 13. 当前边界与后续实验扩展

### 13.1 按实验问题逐项扩展

| 问题/实验轴 | 首版处理 | 用户实验后的可选扩展与观察依据 |
| --- | --- | --- |
| 首帧初始化 | 真实 PLY 优先，随机点云备用，标定/图像必须正确 | 比较固定 joints 预算下的覆盖、轨迹和后续 skins 效果；随机初始化不是缺相机时的替代 |
| 一阶段 track/geometry/deformation | 保留 DuoGS 的逐帧 loss、数量和身份规则 | 若有独立误差证据，再加轨迹/几何监督、遮挡置信度或 ARAP 局部更新；与 skins 改动分别消融 |
| skins 运动自由度 | A 的稳定 owner、时变局部影响及有界修正 | 比较 A0/A/B/C，判断限制来自固定候选池、owner 还是残差范围 |
| GS 冗余与 relocation | relocation 关闭，先统计时空贡献与重复覆盖 | 比较局部/时间兼容 relocation、全局自由 relocation、剪枝或调整种子预算；分别观察几何与外观 |
| 首阶段未覆盖的区域 | A 不具有脱离局部支撑恢复新结构的保证 | 运动层候选插入，或 D 的自由补充层；先区分遮挡与真实新结构 |
| 接触处误关联 | owner、可信候选与异常回退 | 运动/部件置信度、软局部场、可控重锚定；检查跨物体绑定率及轨迹跳变 |
| 时间可见性 | 学习中心、时宽和门控，监测有效时间覆盖 | 可见性先验、门控/时宽限制、增减种子；避免靠越来越窄的时宽记忆单帧 |
| joints 拓扑增删 | 保持固定集合，复用原 Warpper/图代码 | 借鉴 TaoGS 的候选与光度/时空筛选，局部图更新、持久 ID 与生命周期 |
| 全序列显存 | 单帧/单视角、小缓存、分片轨迹、全局 GS 预算 | CPU optimizer offload、受控时间分区、重叠窗口；分别检查状态同步和常驻门控高斯 |
| 速度场/颜色校正/分离 | 首版不引入额外自由场或 hard separation | 独立实验启用；不把时间门控常驻直接解释成空间静态 |
| 连续时间渲染 | 先覆盖观测帧 | joints/旋转插值、身份对齐的连续映射及独立插值评估 |
| 工作区迁移/重构 | 实验代码留在 `DualRep_Dual/`，保留原项目实现 | 用户确定沿用后再整理到根目录；重构单独进行，不与算法变更混合 |

### 13.2 拓扑扩展的必需数据契约

未来 joints 支持拓扑变化时，将固定数组身份扩展为“持久 `joint_id` + 每帧有效掩码/生命周期 + 局部图版本”。新增元素不能假定在所有过去帧都有参考姿态；处理双方共同有效的参考时刻、owner 失效与 skin 重锚定，参见第 8.7 节。

skins 在 owner 不存在时的停用/重绑定规则独立于时间 opacity。首版结构应让 joint provider 提供这些元数据的扩展位置，但不在本轮实现完整 TaoGS 候选系统，也不删除现有固定图/变形函数。不能仅移除数量一致性检查后继续按数组下标绑定。

### 13.3 方案选择由用户实验驱动

A 作为最小、可解释的第一轮方案；B 优先用于检验“附近 joints 推导位置但不永久绑定一个 owner”的设想；C 用于更完整保留 ftgspp 的自由位置学习。若某方案不满意，按第 10.4 节替换策略及其私有状态，而不是在公共训练器中累计废弃分支。

上述方案均是待验证假设。本轮不预先承诺哪种图像/几何指标最好，不自动开启训练；用户提供实验发现后再决定下一项设计改动。

## 14. 决策记录与参考

### 已确认

- [x] DuoGS 为表示与运动训练 baseline，ftgspp 为 skins 时间表示及全序列训练方式的参考。
- [x] 先训练完整 joints 序列，再训练时域 skins。
- [x] 二阶段冻结 joints，允许 skins 有界地调整位置、尺度和旋转。
- [x] 保留稳定所属 joint，逐帧更新局部邻居与权重。
- [x] 当前版本保留原固定拓扑 joints 跟踪，不引入 RoMa 等重新初始化。
- [x] 首阶段 loss 和原有函数保留；缺少首帧点云时可用原随机初始化备用。
- [x] relocation 当前关闭，先由用户比较各方案的 GS 冗余。
- [x] 方案文档统一放在 `plans/`，代码在 `DualRep_Dual/` 实验工作区按 configs/joints/skins/utils 组织。
- [x] 空间位置策略与时间/外观、训练器解耦，支持完整移除与替换某个实验子模块。
- [x] 显存优先于训练速度，逐帧/视角读取，轨迹和映射按需缓存。
- [x] 助手后续只做必要逻辑检查，不跑训练；真实数据、训练和效果实验由用户手动完成。
- [x] 几何/轨迹准确性与无真值诊断分开评估。
- [x] 训练恢复采用通用基础设施与阶段专用实现分离的方向；基类、子类、命名及兼容细则见第 10.5 节，已按 C018 实施。
- [x] 训练中断恢复与阶段结果使用分别命名；阶段一归档、已有归档处理和阶段二验证/读取的职责细则见第 10.6 节，已按 C018 实施。
- [x] 当前交付只更新本方案文档，不修改代码。

### 实施时采用的初始建议

全局 skins 预算、种子帧步长、位置修正半径、尺度/角度上限、时间宽度及损失权重作为显式配置。首版以 A 为主方案，关闭自由速度场、relocation 和 hard separation；下一轮用户实验优先比较 A0/A，再决定 B/C、relocation 和拓扑扩展。这些是工程建议，不是已经通过实验验证的最优设置。

### 参考来源

1. 当前 DuoGS 工作区源码：`train.py`、`scene/gaussian_model.py`、`scene/__init__.py`、`scene/dataset_readers.py`、`scene/cameras.py`、`arguments/__init__.py`、`utils/warp_utils.py`、`utils/graph_utils.py`、`gaussian_renderer/__init__.py`。
2. 本地 ftgspp 源码：`E:/3dgs-exp/FreeTimeGSPlusPlus/ftgspp/` 中 models、train、init 和 data 的相关实现，及其配置、README、pyproject。
3. 用户提供的 TaoGS PDF：`E:/3dgs-paper/4d-gs/codex_paper1/sist/Topology-Aware Optimization of Gaussian Primitives for Human-CentricVolumetric Videos.pdf`，重点阅读第 4-6 页，第 3.1、3.2 节。
4. [TaoGS 论文在线原文](https://arxiv.org/html/2509.07653v1)；[FreeTimeGS++ 论文](https://arxiv.org/abs/2605.03337)。

论文与参考代码仅提供技术依据。本文中的约束和范围以用户需求及已确认的决策为准。
